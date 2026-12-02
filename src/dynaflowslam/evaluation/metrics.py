"""One alignment for cameras and points. No per-track or per-frame rescaling."""

import math

import torch

from ..geometry.camera import project
from ..geometry.lie import invert_transform, make_transform, transform_points


def target_in_prediction_frame(obs, targets):
    """Use first-camera orientation and one input-derived scale for all methods."""
    gt_local = transform_points(targets.poses[:1], targets.points[:1])[0]
    initial_local = transform_points(obs.poses[:1], obs.points[:1])[0]
    valid = targets.valid[0].bool() & (gt_local[:, 2] > 1e-4) & (initial_local[:, 2] > 1e-4)
    if valid.sum() < 3:
        raise ValueError("Alignment needs three valid reference depths.")
    scale = (initial_local[valid, 2] / gt_local[valid, 2]).median().detach()
    gt_camera0 = transform_points(
        targets.poses[:1].expand(len(targets.points), 4, 4), targets.points
    )
    world = transform_points(
        invert_transform(obs.poses[:1]).expand(len(targets.points), 4, 4), gt_camera0 * scale
    )
    poses = targets.poses @ invert_transform(targets.poses[0])
    poses = make_transform(poses[:, :3, :3], poses[:, :3, 3] * scale) @ obs.poses[0]
    return world, poses, scale


def masked_mean(value, mask):
    selected = value[mask.bool()]
    return float(selected.mean()) if selected.numel() else None


@torch.no_grad()
def evaluate_prediction(prediction, sample):
    if sample.targets is None:
        return {"has_ground_truth": False}
    obs, gt = sample.observations, sample.targets
    target_points, target_poses, scale = target_in_prediction_frame(obs, gt)
    valid = gt.valid.bool()
    visible = valid & gt.visibility.bool()
    # Thresholds use the dataset's metric world coordinates.
    displacement = (gt.points - gt.points[:1]).norm(dim=-1)
    dynamic = torch.where(valid, displacement, torch.zeros_like(displacement)).amax(0) > 0.05
    errors = (prediction.points - target_points).norm(dim=-1) / scale
    pred_c2w, gt_c2w = invert_transform(prediction.poses), invert_transform(target_poses)
    camera_errors = (pred_c2w[:, :3, 3] - gt_c2w[:, :3, 3]).norm(dim=-1) / scale
    pred_relative = prediction.poses[1:] @ invert_transform(prediction.poses[:-1])
    gt_relative = target_poses[1:] @ invert_transform(target_poses[:-1])
    rotation_error = pred_relative[:, :3, :3] @ gt_relative[:, :3, :3].transpose(-1, -2)
    cos_angle = ((rotation_error.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    translation_error = (pred_relative[:, :3, 3] - gt_relative[:, :3, 3]).norm(dim=-1) / scale
    reappeared = torch.zeros_like(visible)
    missing = torch.zeros(visible.shape[1], dtype=torch.long, device=visible.device)
    seen = visible[0].clone()
    for frame in range(1, len(visible)):
        reappeared[frame] = visible[frame] & seen & (missing >= 4)
        missing = torch.where(visible[frame], torch.zeros_like(missing), missing + 1)
        seen |= visible[frame]
    result = {
        "has_ground_truth": True,
        "alignment": "first_camera_and_one_scale_from_input_reference_depths",
        "camera_ate_rmse_m": float(camera_errors.square().mean().sqrt()),
        "camera_rpe_translation_m": float(translation_error.mean()),
        "camera_rpe_rotation_deg": float(torch.acos(cos_angle).mean() * 180 / math.pi),
        "visible_epe_m": masked_mean(errors, visible),
        "dynamic_visible_epe_m": masked_mean(errors, visible & dynamic[None]),
        "static_visible_epe_m": masked_mean(errors, visible & ~dynamic[None]),
        "invisible_epe_m": masked_mean(errors, valid & ~gt.visibility.bool()),
        "reappearance_epe_m": masked_mean(errors, reappeared),
        "dynamic_point_count": int(dynamic.sum()),
        "static_point_count": int((~dynamic).sum()),
        "visible_observation_count": int(visible.sum()),
    }
    if prediction.observation_sigma is not None:
        uv, depth = project(gt.points, gt.poses, obs.intrinsics)
        mask = visible & obs.visibility.bool() & (depth > 0)
        error = (obs.tracks2d - uv).norm(dim=-1)
        sigma = prediction.observation_sigma
        result["uncertainty_sigma_px"] = masked_mean(sigma, mask)
        result["uncertainty_50_percent_coverage"] = masked_mean(
            (error <= 2**0.5 * sigma).float(), mask
        )
        result["uncertainty_90_percent_coverage"] = masked_mean(
            (error <= 18**0.5 * sigma).float(), mask
        )
    return result
