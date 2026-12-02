"""Numeric NPZ caches with a versioned schema and no pickle payloads."""

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from .types import Observations, Sample, Targets

SCHEMA_VERSION = 1


def save_sample(path, sample: Sample):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.observations.validate()
    if sample.targets is not None:
        sample.targets.validate(*sample.observations.points.shape[:2])
    arrays = {
        f.name: getattr(sample.observations, f.name).detach().cpu().numpy()
        for f in fields(Observations)
        if getattr(sample.observations, f.name) is not None
    }
    if sample.targets is not None:
        arrays.update(
            {
                "gt_" + f.name: getattr(sample.targets, f.name).detach().cpu().numpy()
                for f in fields(Targets)
            }
        )
    for name in ("colors", "images", "dense_points"):
        value = getattr(sample, name)
        if value is not None:
            arrays[name] = value.detach().cpu().numpy()
    arrays["metadata"] = np.array(json.dumps({**sample.metadata, "schema_version": SCHEMA_VERSION}))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load_sample(path, device="cpu") -> Sample:
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata"]))
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported cache schema. Rebuild this prediction cache.")

        def tensor(name):
            value = torch.from_numpy(np.array(arrays[name], copy=True)).to(device)
            return value.float() if value.is_floating_point() else value

        obs = Observations(
            **{f.name: tensor(f.name) for f in fields(Observations) if f.name in arrays}
        ).validate()
        gt_fields = ["gt_" + f.name for f in fields(Targets)]
        if any(name in arrays for name in gt_fields) and not all(
            name in arrays for name in gt_fields
        ):
            raise ValueError("The target fields are incomplete.")
        targets = (
            Targets(**{f.name: tensor("gt_" + f.name) for f in fields(Targets)})
            if (all(name in arrays for name in gt_fields))
            else None
        )
        if targets is not None:
            targets.validate(*obs.points.shape[:2])
        return Sample(
            obs,
            targets,
            metadata,
            tensor("colors") if "colors" in arrays else None,
            tensor("images") if "images" in arrays else None,
            tensor("dense_points") if "dense_points" in arrays else None,
        )


def read_index(path):
    path = Path(path).resolve()
    with path.open() as stream:
        entries = json.load(stream)
    if not isinstance(entries, list) or not entries:
        raise ValueError("A cache index must be a non-empty list of paths.")
    resolved = [(path.parent / item).resolve() for item in entries]
    if len(resolved) != len(set(resolved)):
        raise ValueError("The cache index contains duplicate files.")
    for item in resolved:
        if not item.is_file():
            raise FileNotFoundError(item)
    return resolved


def check_split_disjoint(train_paths, validation_paths):
    def sequences(paths, expected):
        result = set()
        for path in paths:
            with np.load(path, allow_pickle=False) as arrays:
                metadata = json.loads(str(arrays["metadata"]))
            if metadata.get("split") != expected:
                raise ValueError(f"Expected {expected} data, got {metadata.get('split')}: {path}")
            if not metadata.get("sequence_id"):
                raise ValueError(f"Cache has no sequence_id: {path}")
            result.add(metadata["sequence_id"])
        return result

    overlap = sequences(train_paths, "train") & sequences(validation_paths, "val")
    if overlap:
        raise ValueError(f"Train/validation sequence leakage: {sorted(overlap)}")
