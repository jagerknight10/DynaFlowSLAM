"""Predict shared motion constraints from appearance and geometric residuals."""

import math
from dataclasses import replace

import torch
from torch import nn

from ..geometry.camera import project_camera
from ..geometry.lie import transform_points


class AxialBlock(nn.Module):
    """Attend through time, then between points in each frame."""

    def __init__(self, width, heads):
        super().__init__()
        self.temporal = nn.TransformerEncoderLayer(
            width, heads, width * 2, dropout=0, batch_first=True, norm_first=True
        )
        self.spatial = nn.TransformerEncoderLayer(
            width, heads, width * 2, dropout=0, batch_first=True, norm_first=True
        )

    def forward(self, tokens):
        tokens = self.temporal(tokens.transpose(0, 1)).transpose(0, 1)
        return self.spatial(tokens)


class MotionGraphDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_dim
        self.input = nn.Linear(config.feature_dim + 20, width)
        self.blocks = nn.ModuleList([AxialBlock(width, config.heads) for _ in range(config.blocks)])
        self.norm = nn.LayerNorm(width)
        self.point_query = nn.Linear(width, width)
        self.node_key = nn.Linear(width, width)
        self.static_head = nn.Linear(width, 1)
        self.reliability_head = nn.Linear(width, 1)
        self.uncertainty_head = nn.Linear(width, 1) if config.observation_uncertainty else None
        self.map_head = nn.Linear(width, 1) if config.map_gate else None
        self.edge_head = nn.Linear(width, width)
        self.motion_head = nn.Linear(width, 6)
        nn.init.zeros_(self.static_head.weight)
        nn.init.zeros_(self.static_head.bias)
        nn.init.zeros_(self.motion_head.weight)
        nn.init.zeros_(self.motion_head.bias)
        if self.uncertainty_head is not None:
            nn.init.zeros_(self.uncertainty_head.weight)
            nn.init.constant_(self.uncertainty_head.bias, -2.4)

    def forward(self, obs, base_graph, points, poses):
        t, n, _ = points.shape
        if obs.features.shape[-1] != self.config.feature_dim:
            raise ValueError("Cache feature size does not match model.feature_dim.")
        camera = transform_points(poses, points)
        pixels, depth = project_camera(camera, obs.intrinsics)
        focal = obs.intrinsics[:, [0, 1], [0, 1]][:, None]
        centre = obs.intrinsics[:, :2, 2][:, None]
        residual = ((pixels - obs.tracks2d) / focal).clamp(-2, 2)
        normalized_uv = (obs.tracks2d - centre) / focal
        time = torch.linspace(0, 1, t, dtype=points.dtype, device=points.device)
        time = torch.stack(
            (time, time.square(), torch.sin(math.pi * time), torch.cos(math.pi * time)), -1
        )[:, None].expand(t, n, 4)
        geometry = torch.cat(
            (
                obs.points,
                points - obs.points,
                camera,
                normalized_uv,
                residual,
                obs.visibility[..., None].to(points.dtype),
                (depth - obs.depth)[..., None],
                obs.confidence[..., None],
                time,
            ),
            -1,
        )
        tokens = self.input(torch.cat((obs.features, geometry), -1))
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        visible = obs.visibility.to(tokens.dtype)[..., None]
        pooled = (tokens * visible).sum(0) / visible.sum(0).clamp_min(1)
        node_tokens = pooled[base_graph.indices]
        scores = self.point_query(pooled) @ self.node_key(node_tokens).T
        prior = base_graph.assignments[:, 1:]
        prior = prior / prior.sum(-1, keepdim=True).clamp_min(1e-8)
        assignment = torch.softmax(
            scores / math.sqrt(tokens.shape[-1]) + prior.clamp_min(1e-8).log(), -1
        )
        base_static = base_graph.assignments[:, 0].clamp(0.01, 0.99)
        static = torch.sigmoid(torch.logit(base_static) + self.static_head(pooled).squeeze(-1))
        assignment = torch.cat((static[:, None], assignment * (1 - static[:, None])), -1)
        edge_tokens = self.edge_head(node_tokens)
        edge_logits = edge_tokens @ edge_tokens.T / math.sqrt(tokens.shape[-1])
        edges = base_graph.edges * torch.sigmoid(edge_logits)
        reliability = self.config.reliability_floor + (1 - self.config.reliability_floor) * (
            self.reliability_head(tokens).squeeze(-1).sigmoid()
        )
        map_reliability = self.map_head(tokens).squeeze(-1).sigmoid() if self.map_head else None
        sigma = None
        if self.uncertainty_head is not None:
            sigma = 0.5 + 29.5 * self.uncertainty_head(tokens).squeeze(-1).sigmoid()
        weights = assignment[:, 1:]
        node_time = torch.einsum("nk,tnc->tkc", weights, tokens)
        node_time = node_time / weights.sum(0).clamp_min(1e-6)[None, :, None]
        increments = self.motion_head(node_time).tanh() * self.config.max_node_correction
        return replace(
            base_graph,
            assignments=assignment,
            edges=edges,
            reliability=reliability,
            map_reliability=map_reliability,
            observation_sigma=sigma,
            increments=increments,
        )
