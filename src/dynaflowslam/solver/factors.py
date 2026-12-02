"""Residuals and analytic Jacobians for a frame block."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..geometry.camera import project_camera, projection_jacobian
from ..geometry.graph import deform
from ..geometry.lie import invert_transform, skew, transform_points


def image_precision(graph, cfg):
    if graph.observation_sigma is None:
        return 1.0
    return (cfg.pixel_sigma / graph.observation_sigma).square().clamp(max=4.0)


@dataclass
class Terms:
    points: Tensor
    camera_points: Tensor
    local: Tensor
    pixel: Tensor
    depth: Tensor
    motion: Tensor
    arap: Tensor
    temporal: Tensor
    image_weight: Tensor
    depth_weight: Tensor
    motion_weight: Tensor
    edge_weight: Tensor
    map_residual: Tensor | None = None
    map_factor: Tensor | None = None
    map_pixel: Tensor | None = None
    map_pixel_weight: Tensor | None = None
    map_camera: Tensor | None = None


def camera_prior(obs, state, cfg):
    """Residual and Jacobian for camera centre and orientation relative to the input."""
    current = invert_transform(state.poses)
    initial = invert_transform(obs.poses)
    t = len(state.poses)
    rotation = state.poses[:, :3, :3]
    translation_weight = cfg.camera_translation_prior_weight**0.5
    rotation_weight = cfg.camera_rotation_prior_weight**0.5
    centre_residual = (current[:, :3, 3] - initial[:, :3, 3]) * translation_weight
    rotation_residual = (rotation - obs.poses[:, :3, :3]).reshape(t, 9) * rotation_weight
    zeros = rotation.new_zeros
    centre_jac = torch.cat((zeros(t, 3, 3), -rotation.transpose(-1, -2)), -1)
    rotation_jac = -skew(rotation.transpose(-1, -2)).permute(0, 2, 1, 3)
    rotation_jac = torch.cat((rotation_jac.reshape(t, 9, 3), zeros(t, 9, 3)), -1)
    residual = torch.cat((centre_residual, rotation_residual), -1)
    jacobian = torch.cat((centre_jac * translation_weight, rotation_jac * rotation_weight), 1)
    return residual, jacobian


def terms(obs, graph, state, cfg, static_only=False) -> Terms:
    points, local, _ = deform(obs.points[0], graph, state)
    camera = transform_points(state.poses, points)
    uv, depth = project_camera(camera, obs.intrinsics)
    pixel = (uv - obs.tracks2d) / cfg.pixel_sigma
    visible = obs.visibility.to(points.dtype)
    if static_only:
        visible = visible * (graph.assignments[:, 0] > 0.5)[None]
    base_weight = visible * graph.reliability
    length = pixel.detach().norm(dim=-1).clamp_min(1e-6)
    robust = (cfg.huber_delta / length).clamp_max(1)
    image_base = base_weight * image_precision(graph, cfg) * robust * (depth > 1e-4)
    image_weight = image_base.clamp_min(1e-12).sqrt() * (image_base > 0)
    depth_weight = base_weight.clamp_min(1e-12).sqrt() * (base_weight > 0)
    motion_weight = obs.confidence.clamp_min(0.05).sqrt()
    edge_base = graph.edges * cfg.arap_weight
    edge_weight = edge_base.clamp_min(1e-12).sqrt() * (edge_base > 0)
    offsets = graph.anchors[None, :] - graph.anchors[:, None]
    rotated = torch.einsum("tkij,klj->tkli", state.rotations, offsets)
    arap = (
        rotated - offsets[None] + (state.translations[:, :, None] - state.translations[:, None, :])
    )
    if graph.arap_reference is not None:
        arap = arap - graph.arap_reference
    temporal = torch.zeros_like(state.translations)
    if len(points) > 2:
        middle = state.translations[1:-1] - (state.translations[:-2] + state.translations[2:]) / 2
        temporal = torch.cat((temporal[:1], middle, temporal[-1:]), 0)
    if graph.temporal_reference is not None:
        temporal = temporal - graph.temporal_reference
    map_residual = map_factor = map_pixel = map_pixel_weight = map_camera = None
    if graph.map_points is not None and cfg.map_weight:
        map_weight = (
            visible
            * graph.reliability
            * graph.assignments[:, 0][None]
            * graph.map_support[None]
            * cfg.map_weight
        )
        if graph.map_reliability is not None:
            map_weight = map_weight * graph.map_reliability
        map_factor = map_weight.clamp_min(1e-12).sqrt() * (map_weight > 0)
        map_residual = (points - graph.map_points[None]) * map_factor[..., None]
        map_camera = transform_points(
            state.poses, graph.map_points[None].expand(len(points), -1, -1)
        )
        map_uv, map_depth = project_camera(map_camera, obs.intrinsics)
        pixel_error = (map_uv - obs.tracks2d) / cfg.pixel_sigma
        pixel_length = pixel_error.detach().norm(dim=-1).clamp_min(1e-6)
        pixel_weight = map_weight * image_precision(graph, cfg)
        pixel_weight = pixel_weight * (cfg.huber_delta / pixel_length).clamp_max(1)
        pixel_weight = pixel_weight * (map_depth > 1e-4)
        map_pixel_weight = pixel_weight.clamp_min(1e-12).sqrt() * (pixel_weight > 0)
        map_pixel = pixel_error * map_pixel_weight[..., None]
    return Terms(
        points,
        camera,
        local,
        pixel * image_weight[..., None],
        (depth - obs.depth) / cfg.depth_sigma * depth_weight,
        (points - obs.points) / cfg.motion_sigma * motion_weight[..., None],
        arap * edge_weight[None, :, :, None],
        temporal * cfg.temporal_weight**0.5,
        image_weight,
        depth_weight,
        motion_weight,
        edge_weight,
        map_residual,
        map_factor,
        map_pixel,
        map_pixel_weight,
        map_camera,
    )


def objective(obs, graph, state, cfg, static_only=False):
    bundle = terms(obs, graph, state, cfg, static_only)
    # Use the Huber energy, rather than its local quadratic surrogate.
    uv, depth = project_camera(bundle.camera_points, obs.intrinsics)
    norm = ((uv - obs.tracks2d) / cfg.pixel_sigma).norm(dim=-1)
    delta = cfg.huber_delta
    huber = torch.where(norm <= delta, norm.square(), 2 * delta * norm - delta**2)
    mask = obs.visibility.to(norm.dtype) * graph.reliability * image_precision(graph, cfg)
    mask = mask * (depth > 1e-4)
    if static_only:
        mask = mask * (graph.assignments[:, 0] > 0.5)[None]
    value = (huber * mask).sum()
    for residual in (bundle.depth, bundle.motion, bundle.arap, bundle.temporal):
        value = value + residual.square().sum()
    if bundle.map_residual is not None:
        value = value + bundle.map_residual.square().sum()
        map_uv, map_depth = project_camera(bundle.map_camera, obs.intrinsics)
        map_norm = ((map_uv - obs.tracks2d) / cfg.pixel_sigma).norm(dim=-1)
        map_huber = torch.where(
            map_norm <= delta, map_norm.square(), 2 * delta * map_norm - delta**2
        )
        map_mask = (
            obs.visibility.to(norm.dtype)
            * graph.reliability
            * graph.assignments[:, 0][None]
            * graph.map_support[None]
            * cfg.map_weight
        )
        if graph.map_reliability is not None:
            map_mask = map_mask * graph.map_reliability
        map_mask = map_mask * image_precision(graph, cfg)
        if static_only:
            map_mask = map_mask * (graph.assignments[:, 0] > 0.5)[None]
        value = value + (map_huber * map_mask * (map_depth > 1e-4)).sum()
    prior, _ = camera_prior(obs, state, cfg)
    value = value + prior.square().sum()
    return value + cfg.depth_prior_weight * state.log_depth.square().sum()


def frame_system(obs, graph, state, cfg, static_only=False):
    """Joint camera and node increments; each frame has 6 + 6K variables."""
    bundle = terms(obs, graph, state, cfg, static_only)
    t, n, _ = bundle.points.shape
    k = len(graph.anchors)
    size = 6 + 6 * k
    eye = torch.eye(3, dtype=bundle.points.dtype, device=bundle.points.device)
    node_jac = torch.cat((-skew(bundle.local), eye.expand(t, n, k, 3, 3)), -1)
    node_jac = node_jac * graph.assignments[None, :, 1:, None, None]
    node_jac = node_jac.permute(0, 1, 3, 2, 4).reshape(t, n, 3, 6 * k)
    zeros = node_jac.new_zeros(t, n, 3, 6)
    world_jac = torch.cat((zeros, node_jac), -1)
    pose_jac = torch.cat((-skew(bundle.camera_points), eye.expand(t, n, 3, 3)), -1)
    camera_nodes = torch.einsum("tij,tnjd->tnid", state.poses[:, :3, :3], node_jac)
    camera_jac = torch.cat((pose_jac, camera_nodes), -1)
    pixel_jac = (
        torch.einsum(
            "tnij,tnjd->tnid", projection_jacobian(bundle.camera_points, obs.intrinsics), camera_jac
        )
        * (bundle.image_weight / cfg.pixel_sigma)[..., None, None]
    )
    depth_jac = camera_jac[:, :, 2] * (bundle.depth_weight / cfg.depth_sigma)[..., None]
    motion_jac = world_jac * (bundle.motion_weight / cfg.motion_sigma)[..., None, None]

    node_eye = torch.eye(k, dtype=eye.dtype, device=eye.device)
    offsets = graph.anchors[None, :] - graph.anchors[:, None]
    rotated = torch.einsum("tkij,klj->tkli", state.rotations, offsets)
    arap_rotation = -skew(rotated)
    # Select the source rotation and both endpoint translations.
    jr = torch.einsum("tklic,km->tklimc", arap_rotation, node_eye)
    jt = torch.einsum("klm,ic->klimc", node_eye[:, None] - node_eye[None, :], eye)
    jt = jt[None].expand(t, k, k, 3, k, 3)
    arap_nodes = torch.cat((jr, jt), -1).reshape(t, k, k, 3, 6 * k)
    arap_jac = torch.cat((arap_nodes.new_zeros(t, k, k, 3, 6), arap_nodes), -1)
    arap_jac = arap_jac * bundle.edge_weight[None, :, :, None, None]

    temporal_nodes = torch.cat(
        (
            torch.zeros(k, 3, k, 3, device=eye.device, dtype=eye.dtype),
            torch.einsum("km,ij->kimj", node_eye, eye),
        ),
        -1,
    )
    temporal_jac = torch.cat(
        (temporal_nodes.new_zeros(k, 3, 6), temporal_nodes.reshape(k, 3, 6 * k)), -1
    )
    time_mask = bundle.points.new_ones(t)
    time_mask[0] = time_mask[-1] = 0
    temporal_jac = temporal_jac[None] * time_mask[:, None, None, None]
    temporal_jac = temporal_jac * cfg.temporal_weight**0.5

    residual = torch.cat(
        (
            bundle.pixel.reshape(t, -1),
            bundle.depth.reshape(t, -1),
            bundle.motion.reshape(t, -1),
            bundle.arap.reshape(t, -1),
            bundle.temporal.reshape(t, -1),
        ),
        -1,
    )
    jacobian = torch.cat(
        (
            pixel_jac.reshape(t, -1, size),
            depth_jac.reshape(t, -1, size),
            motion_jac.reshape(t, -1, size),
            arap_jac.reshape(t, -1, size),
            temporal_jac.reshape(t, -1, size),
        ),
        1,
    )
    if bundle.map_residual is not None:
        map_jac = world_jac * bundle.map_factor[..., None, None]
        residual = torch.cat((residual, bundle.map_residual.reshape(t, -1)), -1)
        jacobian = torch.cat((jacobian, map_jac.reshape(t, -1, size)), 1)
        map_pose = torch.cat((-skew(bundle.map_camera), eye.expand(t, n, 3, 3)), -1)
        map_pixel_jac = (
            torch.einsum(
                "tnij,tnjd->tnid", projection_jacobian(bundle.map_camera, obs.intrinsics), map_pose
            )
            * (bundle.map_pixel_weight / cfg.pixel_sigma)[..., None, None]
        )
        map_pixel_jac = torch.cat((map_pixel_jac, map_pixel_jac.new_zeros(t, n, 2, 6 * k)), -1)
        residual = torch.cat((residual, bundle.map_pixel.reshape(t, -1)), -1)
        jacobian = torch.cat((jacobian, map_pixel_jac.reshape(t, -1, size)), 1)
    if cfg.camera_translation_prior_weight or cfg.camera_rotation_prior_weight:
        prior_residual, prior_jac = camera_prior(obs, state, cfg)
        prior_jac = torch.cat((prior_jac, prior_jac.new_zeros(t, 12, 6 * k)), -1)
        residual = torch.cat((residual, prior_residual), -1)
        jacobian = torch.cat((jacobian, prior_jac), 1)
    return residual, jacobian


def depth_system(obs, graph, state, cfg, static_only=False):
    bundle = terms(obs, graph, state, cfg, static_only)
    ray = obs.points[0] * state.log_depth.exp()[:, None]
    moved_ray = torch.einsum("tkij,nj->tnki", state.rotations, ray)
    world_jac = (moved_ray * graph.assignments[None, :, 1:, None]).sum(2)
    world_jac = world_jac + graph.assignments[None, :, :1] * ray[None]
    camera_jac = torch.einsum("tij,tnj->tni", state.poses[:, :3, :3], world_jac)
    pixel_jac = (
        torch.einsum(
            "tnij,tnj->tni", projection_jacobian(bundle.camera_points, obs.intrinsics), camera_jac
        )
        * (bundle.image_weight / cfg.pixel_sigma)[..., None]
    )
    depth_jac = camera_jac[..., 2] * bundle.depth_weight / cfg.depth_sigma
    motion_jac = world_jac * (bundle.motion_weight / cfg.motion_sigma)[..., None]
    hessian = (pixel_jac.square().sum(-1) + depth_jac.square() + motion_jac.square().sum(-1)).sum(
        0
    ) + cfg.depth_prior_weight
    gradient = (
        (pixel_jac * bundle.pixel).sum(-1)
        + depth_jac * bundle.depth
        + (motion_jac * bundle.motion).sum(-1)
    ).sum(0)
    gradient = gradient + cfg.depth_prior_weight * state.log_depth
    if bundle.map_residual is not None:
        map_jac = world_jac * bundle.map_factor[..., None]
        hessian = hessian + map_jac.square().sum(-1).sum(0)
        gradient = gradient + (map_jac * bundle.map_residual).sum(-1).sum(0)
    return gradient, hessian
