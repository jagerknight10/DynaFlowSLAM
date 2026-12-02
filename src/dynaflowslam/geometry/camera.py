"""Pinhole cameras. Poses always map world coordinates to camera coordinates."""

import torch
from torch import Tensor

from .lie import transform_points


def project_camera(points: Tensor, intrinsics: Tensor) -> tuple[Tensor, Tensor]:
    depth = points[..., 2]
    uvw = torch.einsum("...ij,...nj->...ni", intrinsics, points)
    return uvw[..., :2] / depth.clamp_min(1e-4)[..., None], depth


def project(points: Tensor, poses: Tensor, intrinsics: Tensor) -> tuple[Tensor, Tensor]:
    return project_camera(transform_points(poses, points), intrinsics)


def projection_jacobian(points: Tensor, intrinsics: Tensor) -> Tensor:
    """Derivative of pixel position with respect to camera-space position."""
    z = points[..., 2].clamp_min(1e-4)
    uv, _ = project_camera(points, intrinsics)
    first = intrinsics[..., None, :2, :].expand(*points.shape[:-1], 2, 3)
    third = intrinsics[..., None, 2:3, :].expand(*points.shape[:-1], 1, 3)
    return (first - uv[..., :, None] * third) / z[..., None, None]


def resize_intrinsics(intrinsics: Tensor, old_hw: tuple, new_hw: tuple) -> Tensor:
    """Match the pixel-centre convention of image resizing."""
    sy, sx = new_hw[0] / old_hw[0], new_hw[1] / old_hw[1]
    affine = intrinsics.new_tensor([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return affine @ intrinsics
