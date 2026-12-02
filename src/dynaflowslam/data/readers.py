"""Read local PointOdyssey and TAPVid-3D files without network access."""

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..geometry.camera import project
from ..geometry.lie import invert_transform, transform_points
from .types import Targets


@dataclass
class RawClip:
    images: np.ndarray
    queries: np.ndarray
    intrinsics: np.ndarray
    targets: Targets | None
    metadata: dict


def homogeneous(poses):
    poses = np.asarray(poses, dtype=np.float32)
    if poses.shape[-2:] == (4, 4):
        return poses
    if poses.shape[-2:] != (3, 4):
        raise ValueError("Extrinsics must be 3x4 or 4x4 matrices.")
    bottom = np.broadcast_to(np.array([0, 0, 0, 1], np.float32), (*poses.shape[:-2], 1, 4))
    return np.concatenate((poses, bottom), -2)


def _indices(valid, count, seed):
    indices = np.flatnonzero(valid)
    if len(indices) < 4:
        raise ValueError("This clip has fewer than four valid query points.")
    if len(indices) > count:
        indices = np.sort(np.random.default_rng(seed).choice(indices, count, replace=False))
    return indices


def read_pointodyssey(path, split, start, length, stride, count, corrections, seed=0):
    path = Path(path)
    if corrections is None:
        raise ValueError("PointOdyssey requires --corrections. See docs/cluster.md.")
    with open(corrections) as stream:
        fixes = json.load(stream)
    key = f"{split}/{path.name}"
    if key in fixes.get("excluded_sequences", {}):
        raise ValueError(f"Excluded PointOdyssey sequence: {key}")
    fix = fixes.get("sequences", {}).get(key, {})
    frame_ids = start + np.arange(length) * stride
    with np.load(path / "anno.npz", allow_pickle=False) as annotation:
        camera_ids = frame_ids + fix.get("cam_offset", 0)
        if camera_ids.max() >= len(annotation["extrinsics"]) or frame_ids.max() >= len(
            annotation["trajs_3d"]
        ):
            raise ValueError("The clip extends past its valid annotations.")
        points = np.asarray(annotation["trajs_3d"][frame_ids], np.float32)
        poses = homogeneous(annotation["extrinsics"][camera_ids])
        intrinsics = np.asarray(annotation["intrinsics"][camera_ids], np.float32)
        visible = np.asarray(annotation["visibs"][frame_ids] == 1)
        valid = np.isfinite(points).all(-1)
        if "valids" in annotation:
            valid &= annotation["valids"][frame_ids].astype(bool)
        else:
            valid &= annotation["visibs"][frame_ids] < 2
    for begin, end in fix.get("invalidate_frames", []) + fix.get(
        "visibility_unreliable_frames", []
    ):
        valid[(frame_ids >= begin) & (frame_ids <= end)] = False
    points = np.nan_to_num(points)
    pixels, depths = project(
        torch.from_numpy(points), torch.from_numpy(poses), torch.from_numpy(intrinsics)
    )
    images = np.stack(
        [
            np.asarray(Image.open(path / "rgbs" / f"rgb_{index:05d}.jpg").convert("RGB"))
            for index in frame_ids
        ]
    )
    height, width = images.shape[1:3]
    inside = (
        (pixels[..., 0] >= 0)
        & (pixels[..., 0] < width)
        & (pixels[..., 1] >= 0)
        & (pixels[..., 1] < height)
        & (depths > 0)
    ).numpy()
    visible &= inside & valid
    selected = _indices(visible[0] & (valid.sum(0) >= 2), count, seed)
    targets = Targets(
        torch.from_numpy(points[:, selected]),
        torch.from_numpy(poses),
        torch.from_numpy(visible[:, selected]),
        torch.from_numpy(valid[:, selected]),
    )
    return RawClip(
        images,
        pixels[0, selected].numpy(),
        intrinsics,
        targets,
        {
            "sequence_id": path.name,
            "split": split,
            "dataset": "pointodyssey",
            "start": start,
            "stride": stride,
            "query_ids": selected.tolist(),
            "camera_offset": fix.get("cam_offset", 0),
            "correction_file": Path(corrections).name,
        },
    )


def read_tapvid3d(
    path, subset, start, length, stride, count, seed=0, query_protocol="visible_at_start"
):
    path = Path(path)
    if subset not in {"adt", "pstudio"}:
        raise ValueError("This reader supports ADT and Panoptic Studio only.")
    frame_ids = start + np.arange(length) * stride
    # Official TAPVid-3D stores JPEG bytes in an object array. Use trusted release files only.
    with np.load(path, allow_pickle=True) as arrays:
        if frame_ids.max() >= len(arrays["images_jpeg_bytes"]):
            raise ValueError("The clip extends past the video.")
        images = np.stack(
            [
                np.asarray(
                    Image.open(io.BytesIO(bytes(arrays["images_jpeg_bytes"][index]))).convert("RGB")
                )
                for index in frame_ids
            ]
        )
        xyz = torch.from_numpy(np.asarray(arrays["tracks_XYZ"][frame_ids], np.float32))
        visible = arrays["visibility"][frame_ids].astype(bool)
        queries = np.asarray(arrays["queries_xyt"], np.float32)
        if subset == "adt":
            if "extrinsics_w2c" not in arrays:
                raise ValueError("ADT camera extrinsics are missing.")
            poses = torch.from_numpy(homogeneous(arrays["extrinsics_w2c"][frame_ids]))
        else:
            poses = torch.eye(4)[None].repeat(length, 1, 1)
        world = transform_points(invert_transform(poses), xyz)
        packed = np.asarray(arrays["fx_fy_cx_cy"], np.float32)
        packed = np.broadcast_to(packed, (length, 4)) if packed.ndim == 1 else packed[frame_ids]
        intrinsics = np.tile(np.eye(3, dtype=np.float32), (length, 1, 1))
        intrinsics[:, 0, 0], intrinsics[:, 1, 1] = packed[:, 0], packed[:, 1]
        intrinsics[:, 0, 2], intrinsics[:, 1, 2] = packed[:, 2], packed[:, 3]
    valid = torch.isfinite(world).all(-1).numpy()
    if query_protocol == "official_at_start":
        eligible = (queries[:, 2].round().astype(int) == start) & visible[0] & valid[0]
        query_pixels = queries[:, :2]
    elif query_protocol == "visible_at_start":
        eligible = visible[0] & valid[0]
        # A documented first-frame protocol, not the official mixed-time benchmark.
        query_pixels = project(world, poses, torch.from_numpy(intrinsics))[0][0].numpy()
    else:
        raise ValueError("Unknown TAPVid-3D query protocol.")
    selected = _indices(eligible, count, seed)
    targets = Targets(
        torch.nan_to_num(world[:, selected]),
        poses,
        torch.from_numpy(visible[:, selected]),
        torch.from_numpy(valid[:, selected]),
    )
    return RawClip(
        images,
        query_pixels[selected],
        intrinsics,
        targets,
        {
            "sequence_id": path.stem,
            "split": "test",
            "dataset": "tapvid3d",
            "subset": subset,
            "start": start,
            "stride": stride,
            "query_ids": selected.tolist(),
            "query_protocol": query_protocol,
        },
    )


def read_rgb_folder(path, start, length, stride, count, intrinsics):
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    indices = start + np.arange(length) * stride
    if indices.max() >= len(files):
        raise ValueError("The clip extends past the image folder.")
    images = np.stack([np.asarray(Image.open(files[index]).convert("RGB")) for index in indices])
    height, width = images.shape[1:3]
    side = max(2, int(np.sqrt(count)))
    x, y = np.meshgrid(np.linspace(8, width - 9, side), np.linspace(8, height - 9, side))
    queries = np.stack((x.ravel(), y.ravel()), -1).astype(np.float32)
    matrix = np.asarray(intrinsics, np.float32)
    if matrix.shape != (3, 3):
        raise ValueError("RGB folder intrinsics must be a 3x3 matrix.")
    return RawClip(
        images,
        queries,
        np.broadcast_to(matrix, (length, 3, 3)).copy(),
        None,
        {
            "sequence_id": Path(path).name,
            "split": "demo",
            "dataset": "rgb_folder",
            "start": start,
            "stride": stride,
        },
    )
