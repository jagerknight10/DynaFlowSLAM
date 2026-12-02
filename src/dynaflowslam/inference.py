"""Refine cached predictions and save portable outputs."""

import json
from pathlib import Path

import numpy as np
import torch

from .config import config_from_dict
from .geometry.graph import select_anchors
from .geometry.lie import invert_transform, make_transform
from .geometry.local_map import LocalMap
from .models.refiner import DynaFlowSLAM, Prediction


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format.")
    model = DynaFlowSLAM(config_from_dict(saved["config"])).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def window_starts(length, window, overlap):
    if window < 2 or not 0 <= overlap < window:
        raise ValueError("Require window >= 2 and 0 <= overlap < window.")
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, window - overlap))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


@torch.no_grad()
def refine_sequence(model, obs, mode="learned", window=16, overlap=4):
    starts = window_starts(len(obs.points), window, overlap)
    if len(starts) == 1:
        return model(obs, mode)
    t, n, _ = obs.points.shape
    indices = select_anchors(obs.points[0], model.config.model.nodes)
    k = len(indices)
    points = torch.zeros_like(obs.points)
    rotations = obs.points.new_zeros(t, 3, 3)
    centres = obs.points.new_zeros(t, 3)
    nodes = obs.points.new_zeros(t, k, 3)
    counts = obs.points.new_zeros(t)
    reliability = torch.zeros_like(obs.depth)
    map_reliability = None
    observation_sigma = None
    assignments = obs.points.new_zeros(n, k + 1)
    edges = obs.points.new_zeros(k, k)
    histories = []
    local_map = LocalMap.empty(obs.points[0]) if model.config.solver.map_weight else None
    for index, start in enumerate(starts):
        end = min(start + window, t)
        prediction = model(obs.slice(start, end), mode, anchor_indices=indices, local_map=local_map)
        if local_map is not None and index + 1 < len(starts):
            local_map = local_map.update(
                prediction, obs.visibility[start:end], end=starts[index + 1] - start
            )
        length = end - start
        weight = torch.minimum(
            torch.arange(1, length + 1, device=points.device),
            torch.arange(length, 0, -1, device=points.device),
        ).to(points.dtype)
        weight = weight / weight.max()
        camera = invert_transform(prediction.poses)
        points[start:end] += prediction.points * weight[:, None, None]
        rotations[start:end] += camera[:, :3, :3] * weight[:, None, None]
        centres[start:end] += camera[:, :3, 3] * weight[:, None]
        nodes[start:end] += prediction.nodes * weight[:, None, None]
        reliability[start:end] += prediction.reliability * weight[:, None]
        if prediction.map_reliability is not None:
            if map_reliability is None:
                map_reliability = torch.zeros_like(obs.depth)
            map_reliability[start:end] += prediction.map_reliability * weight[:, None]
        if prediction.observation_sigma is not None:
            if observation_sigma is None:
                observation_sigma = torch.zeros_like(obs.depth)
            observation_sigma[start:end] += prediction.observation_sigma * weight[:, None]
        counts[start:end] += weight
        assignments += prediction.assignments / len(starts)
        edges += prediction.edges / len(starts)
        histories.append({"start": start, "end": end, "costs": prediction.history})
    u, _, vh = torch.linalg.svd(rotations / counts[:, None, None])
    signs = torch.ones(t, 3, dtype=points.dtype, device=points.device)
    signs[:, -1] = torch.linalg.det(u @ vh)
    camera = make_transform(u @ torch.diag_embed(signs) @ vh, centres / counts[:, None])
    return Prediction(
        points / counts[:, None, None],
        invert_transform(camera),
        assignments,
        nodes / counts[:, None, None],
        edges,
        reliability / counts[:, None],
        histories,
        map_reliability / counts[:, None] if map_reliability is not None else None,
        observation_sigma / counts[:, None] if observation_sigma is not None else None,
    )


def save_prediction(path, prediction, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        name: getattr(prediction, name).detach().cpu().numpy()
        for name in ("points", "poses", "assignments", "nodes", "edges", "reliability")
    }
    if prediction.map_reliability is not None:
        arrays["map_reliability"] = prediction.map_reliability.detach().cpu().numpy()
    if prediction.observation_sigma is not None:
        arrays["observation_sigma"] = prediction.observation_sigma.detach().cpu().numpy()
    arrays["metadata"] = np.array(json.dumps({**metadata, "history": prediction.history}))
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".tmp").replace(path)
