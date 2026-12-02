"""Local rigid motion nodes with a shared identity component."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .lie import so3_exp


@dataclass
class MotionGraph:
    anchors: Tensor
    indices: Tensor
    assignments: Tensor  # N, K+1; column zero is static
    edges: Tensor  # K, K; symmetric, with zero diagonal
    reliability: Tensor  # T, N
    increments: Tensor  # T, K, 6
    residual: Tensor | None = None
    arap_reference: Tensor | None = None
    temporal_reference: Tensor | None = None
    map_points: Tensor | None = None
    map_support: Tensor | None = None
    map_reliability: Tensor | None = None
    observation_sigma: Tensor | None = None


@dataclass
class State:
    poses: Tensor
    rotations: Tensor  # T, K, 3, 3
    translations: Tensor  # T, K, 3; offsets from rest anchors
    log_depth: Tensor  # N; scale of each reference ray

    def detach(self):
        return State(
            *(x.detach() for x in (self.poses, self.rotations, self.translations, self.log_depth))
        )


@torch.no_grad()
def select_anchors(points: Tensor, count: int) -> Tensor:
    """Select distinct points by farthest-point sampling."""
    count = min(count, len(points))
    selected = []
    distances = torch.full((len(points),), torch.inf, device=points.device)
    index = int((points - points.mean(0)).square().sum(-1).argmin())
    for _ in range(count):
        selected.append(index)
        distances = torch.minimum(distances, (points - points[index]).square().sum(-1))
        distances[selected] = -1
        index = int(distances.argmax())
    return torch.tensor(selected, dtype=torch.long, device=points.device)


def spatial_assignments(points: Tensor, anchors: Tensor, temperature: float) -> Tensor:
    distances = torch.cdist(points, anchors).square()
    return torch.softmax(-distances / max(temperature**2, 1e-6), -1)


def fixed_graph(
    obs, count: int, temperature: float, static_threshold: float, indices=None
) -> MotionGraph:
    indices = select_anchors(obs.points[0], count) if indices is None else indices
    anchors = obs.points[0, indices]
    local = spatial_assignments(obs.points[0], anchors, temperature)
    motion = (obs.points - obs.points[:1]).norm(dim=-1).amax(0)
    static = torch.sigmoid((static_threshold - motion) / max(static_threshold / 3, 1e-4))
    assignments = torch.cat((static[:, None], (1 - static[:, None]) * local), -1)
    distances = torch.cdist(anchors, anchors).square()
    edges = torch.exp(-distances / max(temperature**2, 1e-6))
    edges = edges * (1 - torch.eye(len(anchors), device=edges.device, dtype=edges.dtype))
    return MotionGraph(
        anchors,
        indices,
        assignments,
        edges,
        torch.ones_like(obs.depth),
        obs.points.new_zeros(len(obs.points), len(anchors), 6),
    )


@torch.no_grad()
def initialize_state(obs, graph: MotionGraph, temperature: float) -> State:
    """Fit local rigid motions to the frozen initial trajectories."""
    t, n, _ = obs.points.shape
    k = len(graph.anchors)
    weights = spatial_assignments(obs.points[0], graph.anchors, temperature).T
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
    source_mean = weights @ obs.points[0]
    target_mean = torch.einsum("kn,tnc->tkc", weights, obs.points)
    source = obs.points[0][None] - source_mean[:, None]
    target = obs.points[:, None] - target_mean[:, :, None]
    covariance = torch.einsum("kn,knc,tknd->tkcd", weights, source, target)
    u, singular, vh = torch.linalg.svd(covariance)
    correction = torch.ones(t, k, 3, dtype=obs.points.dtype, device=obs.points.device)
    correction[..., -1] = torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2))
    rotation = vh.transpose(-1, -2) @ torch.diag_embed(correction) @ u.transpose(-1, -2)
    eye = torch.eye(3, dtype=rotation.dtype, device=rotation.device).expand_as(rotation)
    rotation = torch.where((singular[..., 1] > 1e-8)[..., None, None], rotation, eye)
    translation = (
        target_mean
        - graph.anchors
        - torch.einsum("tkij,kj->tki", rotation, source_mean - graph.anchors)
    )
    rotation = torch.cat((eye[:1], rotation[1:]), 0)
    translation = torch.cat((torch.zeros_like(translation[:1]), translation[1:]), 0)
    return State(obs.poses.clone(), rotation, translation, obs.points.new_zeros(n))


def deform(reference: Tensor, graph: MotionGraph, state: State):
    rest = reference * state.log_depth.exp()[:, None]
    offsets = rest[:, None] - graph.anchors[None]
    local = torch.einsum("tkij,nkj->tnki", state.rotations, offsets)
    moved = local + graph.anchors[None, None] + state.translations[:, None]
    points = (moved * graph.assignments[None, :, 1:, None]).sum(2)
    points = points + graph.assignments[None, :, :1] * rest[None]
    if graph.residual is not None:
        points = points + graph.residual
    return points, local, rest


def calibrate_graph(obs, graph: MotionGraph, initial_state: State) -> MotionGraph:
    """Retain fine motion that a small rigid graph cannot represent."""
    graph = replace(graph, residual=None)
    represented, _, _ = deform(obs.points[0], graph, initial_state)
    offsets = graph.anchors[None, :] - graph.anchors[:, None]
    rotated = torch.einsum("tkij,klj->tkli", initial_state.rotations, offsets)
    arap = (
        rotated
        - offsets[None]
        + (initial_state.translations[:, :, None] - initial_state.translations[:, None, :])
    )
    temporal = torch.zeros_like(initial_state.translations)
    if len(obs.points) > 2:
        middle = (
            initial_state.translations[1:-1]
            - (initial_state.translations[:-2] + initial_state.translations[2:]) / 2
        )
        temporal = torch.cat((temporal[:1], middle, temporal[-1:]), 0)
    return replace(
        graph, residual=obs.points - represented, arap_reference=arap, temporal_reference=temporal
    )


def apply_node_increments(state: State, increments: Tensor) -> State:
    increments = torch.cat((torch.zeros_like(increments[:1]), increments[1:]), 0)
    return replace(
        state,
        rotations=so3_exp(increments[..., :3]) @ state.rotations,
        translations=state.translations + increments[..., 3:],
    )
