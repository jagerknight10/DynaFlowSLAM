"""Small, differentiable rotation and rigid-transform operations."""

import torch
from torch import Tensor


def skew(vector: Tensor) -> Tensor:
    """Return matrices that compute cross products."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *vector.shape[:-1], 3, 3
    )


def so3_exp(omega: Tensor) -> Tensor:
    """Use stable Rodrigues coefficients, including at zero rotation."""
    theta2 = omega.square().sum(-1, keepdim=True)
    theta = theta2.clamp_min(1e-12).sqrt()
    a = torch.where(theta2 < 1e-6, 1 - theta2 / 6 + theta2.square() / 120, torch.sin(theta) / theta)
    b = torch.where(
        theta2 < 1e-6,
        0.5 - theta2 / 24 + theta2.square() / 720,
        (1 - torch.cos(theta)) / theta2.clamp_min(1e-12),
    )
    cross = skew(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + a[..., None] * cross + b[..., None] * (cross @ cross)


def make_transform(rotation: Tensor, translation: Tensor) -> Tensor:
    top = torch.cat((rotation, translation[..., None]), -1)
    bottom = torch.zeros(*top.shape[:-2], 1, 4, dtype=top.dtype, device=top.device)
    bottom[..., 0, 3] = 1
    return torch.cat((top, bottom), -2)


def invert_transform(transform: Tensor) -> Tensor:
    rotation = transform[..., :3, :3].transpose(-1, -2)
    translation = -(rotation @ transform[..., :3, 3, None]).squeeze(-1)
    return make_transform(rotation, translation)


def transform_points(transform: Tensor, points: Tensor) -> Tensor:
    return (
        torch.einsum("...ij,...nj->...ni", transform[..., :3, :3], points)
        + (transform[..., None, :3, 3])
    )


def retract_pose(poses: Tensor, step: Tensor) -> Tensor:
    """Apply a left rotation and a camera-frame translation increment."""
    rotation = so3_exp(step[..., :3])
    return make_transform(
        rotation @ poses[..., :3, :3],
        (rotation @ poses[..., :3, 3, None]).squeeze(-1) + step[..., 3:],
    )
