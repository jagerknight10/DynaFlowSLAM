"""Thin adapters to the inspected public model interfaces."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..data.types import Observations, Sample
from ..geometry.camera import resize_intrinsics
from ..geometry.lie import invert_transform, make_transform, transform_points
from .recovery import recover_tracks, sample_features


def checkpoint_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {path}. Download it on the cluster first.")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenFrontend:
    recover = True

    def __init__(
        self,
        point4d_checkpoint,
        cotracker_checkpoint,
        dino_checkpoint,
        dino_repo,
        device="cuda",
        image_hw=(294, 518),
        chunk_size=32,
        overlap=8,
    ):
        paths = [
            checkpoint_file(path)
            for path in (point4d_checkpoint, cotracker_checkpoint, dino_checkpoint)
        ]
        if not Path(dino_repo, "hubconf.py").is_file():
            raise FileNotFoundError(
                "DINOv2 source is missing. Set --dino-repo to its local checkout."
            )
        if chunk_size < 2 or not 0 <= overlap < chunk_size:
            raise ValueError("Point4D requires 0 <= overlap < chunk_size and chunk_size >= 2.")
        if any(size % 14 for size in image_hw):
            raise ValueError("Frontend image dimensions must be multiples of 14.")
        from cotracker.predictor import CoTrackerPredictor
        from point4d.inference import LongTrackConfig, track_long_video
        from point4d.loader import load_model

        self.device = torch.device(device)
        self.hw = image_hw
        self.point4d = load_model(checkpoint_path=str(paths[0]), device=device).eval()
        self.cotracker = (
            CoTrackerPredictor(checkpoint=str(paths[1]), offline=True).to(device).eval()
        )
        self.dino = (
            torch.hub.load(
                str(Path(dino_repo).resolve()), "dinov2_vits14", source="local", pretrained=False
            )
            .to(device)
            .eval()
        )
        self.dino.load_state_dict(
            torch.load(paths[2], map_location="cpu", weights_only=True), strict=True
        )
        for model in (self.point4d, self.cotracker, self.dino):
            model.requires_grad_(False)
        self.track = track_long_video
        self.track_config = LongTrackConfig(
            image_hw=image_hw,
            chunk_size=chunk_size,
            overlap=overlap,
            geometry_stride=1,
            bf16=self.device.type == "cuda",
        )
        self.provenance = {
            name: {"file": path.name, "sha256": file_hash(path)}
            for name, path in zip(("point4d", "cotracker", "dinov2"), paths, strict=False)
        }

    def _dino_features(self, video):
        height, width = self.hw
        mean = video.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = video.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        features = []
        for start in range(0, len(video), 4):
            end = min(start + 4, len(video))
            tokens = self.dino.forward_features((video[start:end] / 255 - mean) / std)[
                "x_norm_patchtokens"
            ]
            maps = tokens.transpose(1, 2).reshape(end - start, -1, height // 14, width // 14)
            features.append(maps)
        return torch.cat(features)

    @torch.no_grad()
    def __call__(self, clip, keep_dense=False):
        old_hw = clip.images.shape[1:3]
        images = np.stack(
            [
                np.asarray(
                    Image.fromarray(frame).resize(
                        (self.hw[1], self.hw[0]), Image.Resampling.BILINEAR
                    )
                )
                for frame in clip.images
            ]
        )
        query_uv = (clip.queries + 0.5) * np.array(
            [self.hw[1] / old_hw[1], self.hw[0] / old_hw[0]], np.float32
        ) - 0.5
        trajectories, scores, geometry = self.track(
            self.point4d, images, query_uv, self.track_config, return_geometry=True
        )
        video = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().to(self.device)
        queries = torch.cat((torch.zeros(len(query_uv), 1), torch.from_numpy(query_uv)), -1)
        tracks, visible = self.cotracker(video[None], queries=queries[None].to(self.device))
        tracks, visible = tracks[0], visible[0]
        original_tracks = tracks.clone()
        height, width = self.hw
        tracker_visibility = visible.clone()
        c2w = make_transform(
            torch.from_numpy(geometry["cam_R"]), torch.from_numpy(geometry["cam_t"])
        )
        poses = invert_transform(c2w)
        intrinsics = resize_intrinsics(torch.from_numpy(clip.intrinsics.copy()), old_hw, self.hw)
        points = torch.from_numpy(np.asarray(trajectories, np.float32))
        recovery_diagnostics = []
        maps = self._dino_features(video)
        point4d_k = torch.from_numpy(np.asarray(geometry.get("intrinsics", intrinsics), np.float32))
        tracks, visible, recovered = recover_tracks(
            video,
            self.cotracker,
            tracks,
            visible,
            points.to(self.device),
            poses.to(self.device),
            point4d_k.to(self.device),
            maps,
            diagnostics=recovery_diagnostics,
        )
        grid = torch.stack(
            (2 * (tracks[..., 0] + 0.5) / width - 1, 2 * (tracks[..., 1] + 0.5) / height - 1), -1
        )
        inside = (grid.abs() <= 1).all(-1)
        clouds = torch.from_numpy(geometry["points"]).reshape(len(images), -1, 3)
        depth_maps = transform_points(poses, clouds)[..., 2].reshape(len(images), 1, height, width)
        depth_maps = depth_maps.to(self.device)
        depth = (
            F.grid_sample(
                depth_maps,
                grid[:, None],
                align_corners=False,
                padding_mode="border",
            )
            .squeeze(1)
            .squeeze(1)
        )
        original_grid = torch.stack(
            (
                2 * (original_tracks[..., 0] + 0.5) / width - 1,
                2 * (original_tracks[..., 1] + 0.5) / height - 1,
            ),
            -1,
        )
        original_depth = (
            F.grid_sample(
                depth_maps, original_grid[:, None], align_corners=False, padding_mode="border"
            )
            .squeeze(1)
            .squeeze(1)
        )
        original_visibility = tracker_visibility & (original_grid.abs() <= 1).all(-1)
        original_visibility &= original_depth > 1e-4
        features = sample_features(maps, tracks, height, width).cpu()
        colors = F.grid_sample(
            video[:1] / 255, grid[:1, None], align_corners=False, padding_mode="border"
        )[0, :, 0].T.cpu()
        # Scores are used as bounded priors, not calibrated visibility probabilities.
        confidence = torch.from_numpy(np.asarray(scores, np.float32)).sigmoid()
        depth_valid = depth > 1e-4
        visibility = (visible & inside & depth_valid).cpu()
        obs = Observations(
            points,
            poses,
            intrinsics,
            tracks.cpu(),
            visibility,
            depth.cpu(),
            confidence,
            features,
            tracker_visibility=tracker_visibility.cpu(),
            in_frame=inside.cpu(),
            depth_valid=depth_valid.cpu(),
            point_score=torch.from_numpy(np.asarray(scores, np.float32)),
            frontend_intrinsics=torch.from_numpy(np.asarray(geometry["intrinsics"], np.float32))
            if "intrinsics" in geometry
            else None,
            recovered_visibility=recovered.cpu(),
            original_visibility=original_visibility.cpu(),
            original_tracks2d=original_tracks.cpu(),
        ).validate()
        return Sample(
            obs,
            clip.targets,
            {
                **clip.metadata,
                "frontend": self.provenance,
                "image_hw": list(self.hw),
                "known_intrinsics": True,
                "recover_tracks": True,
                "recovery_diagnostics": recovery_diagnostics,
            },
            (colors * 255).round().to(torch.uint8),
            torch.from_numpy(images.copy()),
            torch.from_numpy(geometry["points"][..., ::2, ::2, :].copy()) if keep_dense else None,
        )
