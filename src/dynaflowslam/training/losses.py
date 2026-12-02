"""Supervise final geometry, not just an uncertainty mask."""

import torch
from torch.nn import functional as F

from ..evaluation.metrics import target_in_prediction_frame
from ..geometry.camera import project
from ..geometry.lie import invert_transform


def training_loss(prediction, observations, targets, aligned=None):
    target_points, target_poses, scale = (
        target_in_prediction_frame(observations, targets) if aligned is None else aligned
    )
    valid = targets.valid.bool()
    if not valid.any():
        raise ValueError("The training window has no valid targets.")
    point_error = F.smooth_l1_loss(
        prediction.points / scale, target_points / scale, beta=0.05, reduction="none"
    ).sum(-1)
    weights = torch.where(targets.visibility.bool(), 1.0, 0.25) * valid
    trajectory = (point_error * weights).sum() / weights.sum().clamp_min(1)
    pred_camera = invert_transform(prediction.poses)
    gt_camera = invert_transform(target_poses)
    camera_translation = F.smooth_l1_loss(
        pred_camera[:, :3, 3] / scale, gt_camera[:, :3, 3] / scale, beta=0.05
    )
    camera_rotation = (pred_camera[:, :3, :3] - gt_camera[:, :3, :3]).square().mean()
    first_valid = valid.to(torch.int64).argmax(0)
    reference = targets.points[first_valid, torch.arange(valid.shape[1], device=valid.device)]
    displacement = (targets.points - reference[None]).norm(dim=-1)
    motion = torch.where(valid, displacement, torch.zeros_like(displacement)).amax(0)
    static_target = (motion < 0.05).to(prediction.points.dtype)
    point_valid = valid.sum(0) >= 2
    static_loss = (
        F.binary_cross_entropy(
            prediction.assignments[:, 0].clamp(1e-5, 1 - 1e-5)[point_valid],
            static_target[point_valid],
        )
        if point_valid.any()
        else trajectory * 0
    )
    # A weak term prevents the reliability head from hiding every observation.
    reliability = (1 - prediction.reliability).square().mean()
    map_loss = trajectory * 0
    if prediction.map_reliability is not None:
        mask = valid & targets.visibility.bool() & observations.visibility.bool()
        if mask.any():
            labels = static_target[None].expand_as(mask)
            map_loss = F.binary_cross_entropy(prediction.map_reliability[mask], labels[mask])
    uncertainty_loss = trajectory * 0
    if prediction.observation_sigma is not None:
        gt_uv, gt_depth = project(targets.points, targets.poses, observations.intrinsics)
        mask = valid & targets.visibility.bool() & observations.visibility.bool() & (gt_depth > 0)
        if mask.any():
            error = (observations.tracks2d - gt_uv).square().sum(-1)
            sigma = prediction.observation_sigma
            # A Student-t loss limits the effect of extreme tracking errors.
            uncertainty_loss = (2 * sigma.log() + 2 * torch.log1p(error / (2 * sigma.square())))[
                mask
            ].mean()
    total = (
        trajectory
        + 2 * camera_translation
        + camera_rotation
        + 0.01 * static_loss
        + 0.001 * reliability
        + 0.01 * map_loss
        + 0.02 * uncertainty_loss
    )
    return total, {
        "trajectory": float(trajectory.detach()),
        "camera_translation": float(camera_translation.detach()),
        "camera_rotation": float(camera_rotation.detach()),
        "static": float(static_loss.detach()),
        "map_gate": float(map_loss.detach()),
        "uncertainty": float(uncertainty_loss.detach()),
        "total": float(total.detach()),
    }
