"""Re-query lost tracks using predicted geometry and appearance."""

import torch
from torch.nn import functional as F

from ..geometry.camera import project


def sample_features(maps, xy, height, width):
    grid = torch.stack(
        (2 * (xy[..., 0] + 0.5) / width - 1, 2 * (xy[..., 1] + 0.5) / height - 1), -1
    )
    return F.grid_sample(maps, grid[:, None], align_corners=False, padding_mode="border")[
        :, :, 0
    ].transpose(1, 2)


@torch.no_grad()
def recover_tracks(
    video,
    tracker,
    tracks,
    visible,
    points,
    poses,
    intrinsics,
    feature_maps,
    interval=16,
    min_missing=3,
    min_similarity=0.85,
    max_distance=24.0,
    diagnostics=None,
):
    """Keep existing IDs and accept re-queries with matching appearance and geometry."""
    tracks = tracks.clone()
    visible = visible.bool().clone()
    original_visibility = visible.clone()
    recovered = torch.zeros_like(visible)
    frames, _, height, width = video.shape
    prior_uv, prior_depth = project(points, poses, intrinsics)
    reference = sample_features(feature_maps[:1], tracks[:1], height, width)[0]
    for start in range(interval, frames - 1, interval):
        end = min(start + interval, frames)
        missing = ~original_visibility[max(0, start - min_missing) : start + 1].any(0)
        uv = prior_uv[start]
        inside = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
            & (prior_depth[start] > 0)
        )
        candidate_features = sample_features(
            feature_maps[start : start + 1], uv[None], height, width
        )[0]
        similarity = F.cosine_similarity(reference, candidate_features, dim=-1)
        indices = torch.where(missing & inside & (similarity >= min_similarity))[0]
        if diagnostics is not None:
            counts = {
                "frame": start,
                "missing": int(missing.sum()),
                "missing_in_view": int((missing & inside).sum()),
                "matched_appearance": int(len(indices)),
                "visible_proposals": 0,
                "proposals_in_view": 0,
                "proposals_matching_appearance": 0,
                "recovered": 0,
            }
            diagnostics.append(counts)
        if not len(indices):
            continue
        queries = torch.cat((uv.new_zeros(len(indices), 1), uv[indices]), -1)
        proposed, proposed_visible = tracker(video[None, start:end], queries=queries[None])
        proposed, proposed_visible = proposed[0], proposed_visible[0].bool()
        appearance = sample_features(feature_maps[start:end], proposed, height, width)
        similarity = F.cosine_similarity(appearance, reference[indices][None], dim=-1)
        distance = (proposed - prior_uv[start:end, indices]).norm(dim=-1)
        bounds = (
            (proposed[..., 0] >= 0)
            & (proposed[..., 0] < width)
            & (proposed[..., 1] >= 0)
            & (proposed[..., 1] < height)
        )
        eligible = proposed_visible & ~visible[start:end, indices]
        in_view = eligible & bounds & (prior_depth[start:end, indices] > 0)
        matching = in_view & (similarity >= min_similarity)
        accept = matching & (distance <= max_distance)
        if diagnostics is not None:
            counts["visible_proposals"] = int(eligible.sum())
            counts["proposals_in_view"] = int(in_view.sum())
            counts["proposals_matching_appearance"] = int(matching.sum())
            counts["recovered"] = int(accept.sum())
        tracks[start:end, indices] = torch.where(
            accept[..., None], proposed, tracks[start:end, indices]
        )
        visible[start:end, indices] |= accept
        recovered[start:end, indices] |= accept
    return tracks, visible, recovered
