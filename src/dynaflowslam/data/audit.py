"""Measure data support before selecting experiments."""

import torch

from ..geometry.lie import invert_transform


def audit_sample(sample):
    obs, target = sample.observations, sample.targets
    result = {
        "sequence_id": sample.metadata.get("sequence_id"),
        "frames": len(obs.points),
        "points": obs.points.shape[1],
        "feature_dim": obs.features.shape[-1],
        "predicted_visible_fraction": float(obs.visibility.float().mean()),
        "synthetic": sample.metadata.get("synthetic", False),
    }
    if target is None:
        return result
    result.update(audit_targets(target))
    return result


def audit_targets(target):
    result = {}
    valid = target.valid.bool()
    displacement = (target.points - target.points[:1]).norm(dim=-1)
    dynamic = torch.where(valid, displacement, torch.zeros_like(displacement)).amax(0) > 0.05
    cameras = invert_transform(target.poses)[:, :3, 3]
    result["dynamic_points_over_5cm"] = int(dynamic.sum())
    result["camera_path_m"] = float((cameras[1:] - cameras[:-1]).norm(dim=-1).sum())
    result["valid_fraction"] = float(valid.float().mean())
    result["dynamic_visible_fraction"] = float((target.visibility & dynamic[None]).float().mean())
    visible = target.visibility & valid
    missing = torch.zeros(visible.shape[1], dtype=torch.long, device=visible.device)
    seen = visible[0].clone()
    gaps = 0
    for frame in range(1, len(visible)):
        gaps += int((visible[frame] & seen & (missing >= 4) & dynamic).sum())
        missing = torch.where(visible[frame], torch.zeros_like(missing), missing + 1)
        seen |= visible[frame]
    result["dynamic_reappearance_intervals_ge4_frames"] = gaps
    return result
