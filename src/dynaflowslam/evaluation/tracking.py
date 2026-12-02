"""Measure visibility and 2D accuracy against dataset annotations."""

import torch

from ..geometry.camera import project


@torch.no_grad()
def tracking_metrics(sample, pixel_threshold=8.0):
    if sample.targets is None:
        raise ValueError("Tracking evaluation requires ground truth.")
    obs, gt = sample.observations, sample.targets
    true_uv, depth = project(gt.points, gt.poses, obs.intrinsics)
    valid = gt.valid.bool() & (depth > 0)
    visible = valid & gt.visibility.bool()
    predicted = valid & obs.visibility.bool()
    matched = visible & predicted
    error = (obs.tracks2d - true_uv).norm(dim=-1)
    displacement = (gt.points - gt.points[:1]).norm(dim=-1)
    dynamic = torch.where(valid, displacement, torch.zeros_like(displacement)).amax(0) > 0.05

    def ratio(numerator, denominator):
        count = int(denominator.sum())
        return float(numerator.sum()) / count if count else None

    correct = matched & (error <= pixel_threshold)
    return {
        "visible_observations": int(visible.sum()),
        "predicted_visible_observations": int(predicted.sum()),
        "visibility_recall": ratio(matched, visible),
        "visibility_precision": ratio(matched, predicted),
        "correct_2d_recall": ratio(correct, visible),
        "dynamic_correct_2d_recall": ratio(correct & dynamic[None], visible & dynamic[None]),
        "median_visible_error_px": float(error[matched].median()) if matched.any() else None,
        "pixel_threshold": pixel_threshold,
        "recovered_observations": int(obs.recovered_visibility.sum())
        if obs.recovered_visibility is not None
        else None,
    }
