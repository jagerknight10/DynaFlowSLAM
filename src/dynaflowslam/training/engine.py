"""Reproducible single-GPU training with atomic checkpoints."""

import json
import platform
import shutil
import time
from pathlib import Path

import torch

from ..data.cache import check_split_disjoint, load_sample, read_index
from ..models.refiner import DynaFlowSLAM
from .losses import training_loss
from .signals import StopRequest
from .windows import windowed_loss


def save_checkpoint(path, model, optimizer, step, generator, best):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "format_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": model.config.as_dict(),
            "step": step,
            "sampler_rng": generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "best_validation": best,
        },
        temporary,
    )
    if path.name == "last.pt" and path.exists():
        previous = path.with_name("last.previous.pt")
        previous_temporary = previous.with_suffix(".tmp")
        shutil.copyfile(path, previous_temporary)
        previous_temporary.replace(previous)
    temporary.replace(path)


@torch.no_grad()
def validate(model, paths, device):
    model.eval()
    values = []
    for path in paths:
        sample = load_sample(path, device)
        if sample.targets is None:
            raise ValueError(f"Validation targets are missing: {path}")
        if model.config.train.window:
            loss, _ = windowed_loss(model, sample)
        else:
            prediction = model(sample.observations)
            loss, _ = training_loss(prediction, sample.observations, sample.targets)
        values.append(float(loss))
    model.train()
    return sum(values) / len(values)


def train(config, train_index, val_index, output, device="cpu", resume=None):
    config.validate()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    train_paths, val_paths = read_index(train_index), read_index(val_index)
    check_split_disjoint(train_paths, val_paths)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and resume is None:
        raise FileExistsError(
            "The run already has a checkpoint. Use --resume or a new output path."
        )
    torch.manual_seed(config.train.seed)
    generator = torch.Generator().manual_seed(config.train.seed)
    model = DynaFlowSLAM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay
    )
    start_step, best = 0, float("inf")
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format.")
        for section in ("model", "solver"):
            if checkpoint["config"][section] != config.as_dict()[section]:
                raise ValueError(f"Resume {section} configuration differs from the checkpoint.")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value):
                    state[name] = value.to(device)
        generator.set_state(checkpoint["sampler_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.startswith("cuda") and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        start_step, best = checkpoint["step"], checkpoint["best_validation"]
    metadata = {
        "config": config.as_dict(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": device,
        "train_index": str(Path(train_index).resolve()),
        "validation_index": str(Path(val_index).resolve()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "resume": str(resume) if resume else None,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.monotonic()
    model.train()
    step = start_step
    last_saved_step = None
    with StopRequest() as stop, (output / "metrics.jsonl").open("a") as log:
        for step in range(start_step + 1, config.train.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            totals = {}
            for _ in range(config.train.accumulation):
                index = int(torch.randint(len(train_paths), (1,), generator=generator))
                sample = load_sample(train_paths[index], device)
                if sample.targets is None:
                    raise ValueError(f"Training targets are missing: {train_paths[index]}")
                if config.train.window:
                    loss, values = windowed_loss(model, sample)
                else:
                    prediction = model(sample.observations)
                    loss, values = training_loss(prediction, sample.observations, sample.targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at step {step}: {train_paths[index]}"
                    )
                (loss / config.train.accumulation).backward()
                for name, value in values.items():
                    totals[name] = totals.get(name, 0) + value / config.train.accumulation
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.train.gradient_clip, error_if_nonfinite=True
            )
            warmup = min(1, step / max(config.train.warmup_steps, 1))
            for group in optimizer.param_groups:
                group["lr"] = config.train.learning_rate * warmup
            optimizer.step()
            record = {
                "step": step,
                "elapsed_seconds": time.monotonic() - started,
                "gradient_norm": float(gradient_norm),
                **totals,
            }
            if step % config.train.validate_every == 0 or step == config.train.steps:
                record["validation_loss"] = validate(model, val_paths, device)
                if record["validation_loss"] < best:
                    best = record["validation_loss"]
                    save_checkpoint(output / "best.pt", model, optimizer, step, generator, best)
            if step % config.train.checkpoint_every == 0:
                save_checkpoint(output / "last.pt", model, optimizer, step, generator, best)
                last_saved_step = step
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if step == start_step + 1 or step % 10 == 0 or "validation_loss" in record:
                print(json.dumps(record), flush=True)
            if stop.requested or time.monotonic() - started >= config.train.max_hours * 3600:
                print(
                    "A stop was requested or the time limit was reached. Saving checkpoint.",
                    flush=True,
                )
                break
    if last_saved_step != step:
        save_checkpoint(output / "last.pt", model, optimizer, step, generator, best)
    return output / "last.pt"
