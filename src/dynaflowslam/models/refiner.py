"""Frozen input predictions, learned constraints, and geometric correction."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn

from ..data.types import Observations
from ..geometry.graph import (
    apply_node_increments,
    calibrate_graph,
    deform,
    fixed_graph,
    initialize_state,
)
from ..geometry.lie import invert_transform, transform_points
from ..solver.gauss_newton import GeometricSolver
from .motion_graph import MotionGraphDecoder


@dataclass
class Prediction:
    points: Tensor
    poses: Tensor
    assignments: Tensor
    nodes: Tensor
    edges: Tensor
    reliability: Tensor
    history: list
    map_reliability: Tensor | None = None
    observation_sigma: Tensor | None = None


def normalize_observations(obs: Observations):
    first = obs.poses[0]
    local_points = transform_points(first[None].expand(len(obs.points), 4, 4), obs.points)
    scale = local_points[0, :, 2].abs().median().clamp_min(1e-3).detach()
    poses = obs.poses @ invert_transform(first)
    poses = poses.clone()
    poses[:, :3, 3] = poses[:, :3, 3] / scale
    normalized = replace(obs, points=local_points / scale, poses=poses, depth=obs.depth / scale)
    return normalized, first, scale


class DynaFlowSLAM(nn.Module):
    """A windowed dynamic SLAM backend. Ground truth is never an input."""

    def __init__(self, config):
        super().__init__()
        self.config = config.validate()
        self.decoder = MotionGraphDecoder(config.model)
        self.solver = GeometricSolver(config.solver)

    def forward(
        self, observations: Observations, mode="learned", anchor_indices=None, local_map=None
    ) -> Prediction:
        if mode not in {"learned", "graph_only", "fixed", "static", "prior"}:
            raise ValueError(f"Unknown refinement mode: {mode}")
        obs, first, scale = normalize_observations(observations)
        cfg = self.config.model
        base_graph = fixed_graph(
            obs, cfg.nodes, cfg.temperature, cfg.static_threshold, anchor_indices
        )
        if local_map is not None and self.config.solver.map_weight:
            map_points = transform_points(first, local_map.points) / scale
            base_graph = replace(
                base_graph, map_points=map_points, map_support=local_map.support > 0
            )
        if mode == "prior":
            return Prediction(
                observations.points,
                observations.poses,
                base_graph.assignments,
                observations.points[:, base_graph.indices],
                base_graph.edges,
                torch.ones_like(obs.depth),
                [],
            )
        state = initialize_state(obs, base_graph, cfg.temperature)
        initial_state = state
        base_graph = calibrate_graph(obs, base_graph, initial_state)
        graph = base_graph
        history = []
        for _ in range(cfg.rounds):
            points, _, _ = deform(obs.points[0], graph, state)
            if mode in {"learned", "graph_only"}:
                graph = self.decoder(obs, base_graph, points, state.poses)
                graph = calibrate_graph(obs, graph, initial_state)
                if mode == "graph_only":
                    graph = replace(
                        graph,
                        reliability=torch.ones_like(graph.reliability),
                        map_reliability=None,
                        observation_sigma=None,
                        increments=torch.zeros_like(graph.increments),
                    )
                state = apply_node_increments(state, graph.increments)
            state, costs = self.solver(obs, graph, state, static_only=mode == "static")
            history.append(costs)
        points, _, _ = deform(obs.points[0], graph, state)
        inverse = invert_transform(first)
        world_points = transform_points(inverse[None].expand(len(points), 4, 4), points * scale)
        local_poses = state.poses.clone()
        local_poses[:, :3, 3] = local_poses[:, :3, 3] * scale
        poses = local_poses @ first
        nodes = (graph.anchors[None] + state.translations) * scale
        nodes = transform_points(inverse[None].expand(len(points), 4, 4), nodes)
        return Prediction(
            world_points,
            poses,
            graph.assignments,
            nodes,
            graph.edges,
            graph.reliability,
            history,
            graph.map_reliability,
            graph.observation_sigma,
        )
