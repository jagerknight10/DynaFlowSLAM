"""Keep observations separate from training and evaluation targets."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor


@dataclass
class Observations:
    points: Tensor  # T, N, 3; initial world trajectories
    poses: Tensor  # T, 4, 4; world to camera
    intrinsics: Tensor  # T, 3, 3; pixels
    tracks2d: Tensor  # T, N, 2; independent image tracks
    visibility: Tensor  # T, N; predicted visibility
    depth: Tensor  # T, N; camera-axis depth prior
    confidence: Tensor  # T, N; prior reliability in [0, 1]
    features: Tensor  # T, N, F; frozen appearance features
    tracker_visibility: Tensor | None = None
    in_frame: Tensor | None = None
    depth_valid: Tensor | None = None
    point_score: Tensor | None = None
    frontend_intrinsics: Tensor | None = None
    recovered_visibility: Tensor | None = None
    original_visibility: Tensor | None = None
    original_tracks2d: Tensor | None = None

    def to(self, device=None, dtype=None):
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                values[field.name] = None
                continue
            values[field.name] = value.to(
                device=device, dtype=dtype if value.is_floating_point() else None
            )
        return replace(self, **values)

    def slice(self, start: int, end: int):
        return replace(
            self,
            **{
                f.name: None if getattr(self, f.name) is None else getattr(self, f.name)[start:end]
                for f in fields(self)
            },
        )

    def validate(self):
        t, n, xyz = self.points.shape
        if t < 2 or n < 4 or xyz != 3:
            raise ValueError("A window needs at least two frames and four 3D points.")
        shapes = {
            "poses": (t, 4, 4),
            "intrinsics": (t, 3, 3),
            "tracks2d": (t, n, 2),
            "visibility": (t, n),
            "depth": (t, n),
            "confidence": (t, n),
        }
        for name, shape in shapes.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"{name} must have shape {shape}.")
        for name in (
            "tracker_visibility",
            "in_frame",
            "depth_valid",
            "point_score",
            "recovered_visibility",
            "original_visibility",
        ):
            value = getattr(self, name)
            if value is not None and tuple(value.shape) != (t, n):
                raise ValueError(f"{name} must have shape {(t, n)}.")
        if self.original_tracks2d is not None and self.original_tracks2d.shape != (t, n, 2):
            raise ValueError("original_tracks2d must have shape T, N, 2.")
        if self.frontend_intrinsics is not None and self.frontend_intrinsics.shape != (t, 3, 3):
            raise ValueError("frontend_intrinsics must have shape T, 3, 3.")
        if self.features.ndim != 3 or self.features.shape[:2] != (t, n):
            raise ValueError("features must have shape T, N, F.")
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"{field.name} contains non-finite values.")
        if not ((self.confidence >= 0) & (self.confidence <= 1)).all():
            raise ValueError("confidence must be in [0, 1].")
        if (self.depth[self.visibility.bool()] <= 0).any():
            raise ValueError("Visible depth priors must be positive.")
        rotation = self.poses[:, :3, :3]
        identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
        if not torch.allclose(
            rotation @ rotation.transpose(-1, -2), identity.expand(t, 3, 3), atol=2e-3, rtol=2e-3
        ):
            raise ValueError("Camera rotations are not orthonormal.")
        if (torch.linalg.det(rotation) < 0.99).any():
            raise ValueError("Camera rotations must be right-handed.")
        bottom = self.poses.new_tensor([0, 0, 0, 1]).expand(t, 4)
        if not torch.allclose(self.poses[:, 3], bottom, atol=1e-5):
            raise ValueError("Camera poses need homogeneous bottom rows.")
        if (self.intrinsics[:, [0, 1], [0, 1]] <= 0).any():
            raise ValueError("Focal lengths must be positive.")
        if not self.visibility.bool().any():
            raise ValueError("The window has no visible observations.")
        return self


@dataclass
class Targets:
    points: Tensor
    poses: Tensor
    visibility: Tensor
    valid: Tensor

    def slice(self, start: int, end: int):
        return replace(self, **{f.name: getattr(self, f.name)[start:end] for f in fields(self)})

    def validate(self, frames, points):
        shapes = {
            "points": (frames, points, 3),
            "poses": (frames, 4, 4),
            "visibility": (frames, points),
            "valid": (frames, points),
        }
        for name, shape in shapes.items():
            value = getattr(self, name)
            if tuple(value.shape) != shape:
                raise ValueError(f"Target {name} must have shape {shape}.")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Target {name} contains non-finite values.")
        if not self.valid.bool().any():
            raise ValueError("Targets contain no valid observations.")
        return self

    def to(self, device=None, dtype=None):
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(
                    device=device,
                    dtype=dtype if getattr(self, f.name).is_floating_point() else None,
                )
                for f in fields(self)
            },
        )


@dataclass
class Sample:
    observations: Observations
    targets: Targets | None
    metadata: dict
    colors: Tensor | None = None
    images: Tensor | None = None
    dense_points: Tensor | None = None
