"""Maintain static landmarks for tracks shared by successive windows."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class LocalMap:
    points: Tensor
    support: Tensor

    @classmethod
    def empty(cls, points: Tensor):
        return cls(torch.zeros_like(points), points.new_zeros(len(points)))

    def update(self, prediction, visibility, end=None):
        # The track IDs are the point indices supplied by the frontend.
        points = prediction.points[:end]
        weight = visibility[:end].to(points.dtype) * prediction.reliability[:end]
        weight = weight * prediction.assignments[:, 0][None]
        if prediction.map_reliability is not None:
            weight = weight * prediction.map_reliability[:end]
        added = weight.sum(0)
        total = self.support + added
        points = self.points * self.support[:, None] + (points * weight[..., None]).sum(0)
        points = points / total.clamp_min(1e-8)[:, None]
        return LocalMap(points.detach(), total.detach())
