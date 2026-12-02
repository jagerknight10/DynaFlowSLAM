"""Small typed configurations. Unknown options are errors."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    feature_dim: int = 384
    hidden_dim: int = 256
    heads: int = 4
    blocks: int = 4
    nodes: int = 8
    rounds: int = 2
    temperature: float = 0.2
    static_threshold: float = 0.02
    reliability_floor: float = 0.1
    max_node_correction: float = 0.02
    map_gate: bool = False
    observation_uncertainty: bool = False


@dataclass
class SolverConfig:
    iterations: int = 2
    damping: float = 0.01
    pixel_sigma: float = 3.0
    depth_sigma: float = 0.08
    motion_sigma: float = 0.08
    huber_delta: float = 3.0
    arap_weight: float = 0.5
    temporal_weight: float = 0.1
    depth_prior_weight: float = 1.0
    camera_translation_prior_weight: float = 0.0
    camera_rotation_prior_weight: float = 0.0
    map_weight: float = 0.0
    max_rotation_step: float = 0.1
    max_translation_step: float = 0.05
    max_depth_step: float = 0.1
    backtracking: bool = True


@dataclass
class TrainConfig:
    steps: int = 10000
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    accumulation: int = 1
    gradient_clip: float = 1.0
    validate_every: int = 250
    checkpoint_every: int = 250
    warmup_steps: int = 200
    max_hours: float = 12.0
    seed: int = 7
    window: int = 0
    overlap: int = 4


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self):
        m, s, t = self.model, self.solver, self.train
        if m.hidden_dim < 8 or m.heads < 1 or m.hidden_dim % m.heads:
            raise ValueError("hidden_dim must be a positive multiple of heads.")
        if min(m.feature_dim, m.blocks, m.nodes, m.rounds, s.iterations) < 1:
            raise ValueError("Model sizes and solver iterations must be positive.")
        if m.nodes > 32:
            raise ValueError("This block solver supports at most 32 motion nodes.")
        if not 0 < m.reliability_floor <= 1:
            raise ValueError("reliability_floor must be in (0, 1].")
        for name in ("temperature", "static_threshold", "max_node_correction"):
            if getattr(m, name) <= 0:
                raise ValueError(f"model.{name} must be positive.")
        for name in (
            "damping",
            "pixel_sigma",
            "depth_sigma",
            "motion_sigma",
            "huber_delta",
            "max_rotation_step",
            "max_translation_step",
            "max_depth_step",
        ):
            if getattr(s, name) <= 0:
                raise ValueError(f"solver.{name} must be positive.")
        for name in (
            "arap_weight",
            "temporal_weight",
            "depth_prior_weight",
            "camera_translation_prior_weight",
            "camera_rotation_prior_weight",
            "map_weight",
        ):
            if getattr(s, name) < 0:
                raise ValueError(f"solver.{name} must be non-negative.")
        if min(t.steps, t.accumulation, t.validate_every, t.checkpoint_every) < 1:
            raise ValueError("Training counts must be positive.")
        if t.learning_rate <= 0 or t.max_hours <= 0 or t.gradient_clip <= 0:
            raise ValueError("Training rates, limits, and gradient_clip must be positive.")
        if t.window < 0 or t.window == 1 or t.overlap < 0:
            raise ValueError("Invalid training window or overlap.")
        if t.window and t.overlap >= t.window:
            raise ValueError("Training overlap must be smaller than the window.")
        return self

    def as_dict(self):
        return asdict(self)


def config_from_dict(raw: dict) -> Config:
    allowed = {f.name for f in fields(Config)}
    if set(raw) - allowed:
        raise ValueError(f"Unknown config sections: {sorted(set(raw) - allowed)}")
    constructors = {"model": ModelConfig, "solver": SolverConfig, "train": TrainConfig}
    try:
        return Config(
            **{name: constructors[name](**value) for name, value in raw.items()}
        ).validate()
    except TypeError as error:
        raise ValueError(f"Invalid config: {error}") from error


def load_config(path: str | Path) -> Config:
    with open(path) as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("The config must contain a YAML mapping.")
    return config_from_dict(raw)
