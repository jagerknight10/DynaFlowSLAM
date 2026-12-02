"""Train across overlapping windows with the same map used at inference."""

from ..evaluation.metrics import target_in_prediction_frame
from ..geometry.graph import select_anchors
from ..geometry.local_map import LocalMap
from ..inference import window_starts
from .losses import training_loss


def windowed_loss(model, sample):
    obs, targets = sample.observations, sample.targets
    cfg = model.config.train
    window = cfg.window or len(obs.points)
    starts = window_starts(len(obs.points), window, cfg.overlap if cfg.window else 0)
    indices = select_anchors(obs.points[0], model.config.model.nodes)
    local_map = LocalMap.empty(obs.points[0]) if model.config.solver.map_weight else None
    target_points, target_poses, scale = target_in_prediction_frame(obs, targets)
    losses, metrics = [], {}
    for index, start in enumerate(starts):
        end = min(start + window, len(obs.points))
        prediction = model(obs.slice(start, end), anchor_indices=indices, local_map=local_map)
        if targets.valid[start:end].bool().any():
            aligned = (target_points[start:end], target_poses[start:end], scale)
            loss, values = training_loss(
                prediction, obs.slice(start, end), targets.slice(start, end), aligned=aligned
            )
            losses.append(loss)
            for name, value in values.items():
                metrics[name] = metrics.get(name, 0) + value
        if local_map is not None and index + 1 < len(starts):
            local_map = local_map.update(
                prediction, obs.visibility[start:end], end=starts[index + 1] - start
            )
    if not losses:
        raise ValueError("The clip has no valid training targets.")
    return sum(losses) / len(losses), {name: value / len(losses) for name, value in metrics.items()}
