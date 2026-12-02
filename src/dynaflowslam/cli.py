"""Command-line entry points. Heavy model imports are deferred."""

import argparse
import importlib.util
import json
import platform
import time
from pathlib import Path

import torch

from .config import load_config
from .data.cache import load_sample, read_index
from .inference import load_model, refine_sequence, save_prediction
from .models.refiner import DynaFlowSLAM


def _model(args, learned):
    if getattr(args, "checkpoint", None):
        return load_model(args.checkpoint, args.device)
    if learned:
        raise ValueError(
            "Learned inference requires --checkpoint. Use --mode fixed for an offline test."
        )
    if not getattr(args, "config", None):
        raise ValueError(
            "Supply --config for geometric baselines or --checkpoint for a trained model."
        )
    return DynaFlowSLAM(load_config(args.config)).to(args.device).eval()


def run_train(args):
    from .training.engine import train

    config = load_config(args.config)
    if args.steps is not None:
        config.train.steps = args.steps
    if args.max_hours is not None:
        config.train.max_hours = args.max_hours
    print(train(config, args.train_index, args.val_index, args.output, args.device, args.resume))


def run_infer(args):
    from .evaluation.metrics import evaluate_prediction

    model = _model(args, args.mode in {"learned", "graph_only"})
    sample = load_sample(args.cache, args.device)
    prediction = refine_sequence(model, sample.observations, args.mode, args.window, args.overlap)
    metrics = evaluate_prediction(prediction, sample)
    metadata = {
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "sequence_id": sample.metadata.get("sequence_id"),
        "metrics": metrics,
    }
    save_prediction(args.output, prediction, metadata)
    print(json.dumps(metrics, indent=2, allow_nan=False))


def run_evaluate(args):
    from .evaluation.runner import evaluate

    model = _model(args, bool({"learned", "graph_only"} & set(args.modes)))
    report = evaluate(
        model, args.index, args.output, args.modes, args.device, args.window, args.overlap
    )
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


def run_prepare(args):
    from .data.prepare import prepare_manifest
    from .frontends.pretrained import FrozenFrontend

    frontend = FrozenFrontend(
        args.point4d_checkpoint,
        args.cotracker_checkpoint,
        args.dino_checkpoint,
        args.dino_repo,
        args.device,
        tuple(args.image_hw),
        args.chunk_size,
        args.chunk_overlap,
    )
    prepare_manifest(
        args.manifest, args.output, frontend, args.corrections, args.keep_dense, args.resume
    )


def run_audit(args):
    from .data.audit import audit_sample

    rows = [audit_sample(load_sample(path)) for path in read_index(args.index)]
    result = {
        "clips": rows,
        "clip_count": len(rows),
        "sequence_count": len({row["sequence_id"] for row in rows}),
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def run_audit_raw(args):
    from .data.audit import audit_targets
    from .data.prepare import iter_raw_clips

    rows = []
    for name, _, clip in iter_raw_clips(args.manifest, args.corrections):
        row = {
            "clip": name,
            "frames": len(clip.images),
            "queries": len(clip.queries),
            "metadata": clip.metadata,
        }
        if clip.targets is not None:
            row.update(audit_targets(clip.targets))
        rows.append(row)
    result = {"clips": rows, "clip_count": len(rows)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Audited {len(rows)} clips. Report: {args.output}")


def run_doctor(args):
    result = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "frontends": {
            name: importlib.util.find_spec(name) is not None
            for name in ("point4d", "cotracker", "dinov2")
        },
        "network_used": False,
    }
    print(json.dumps(result, indent=2))
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("The cluster check requires a visible CUDA device.")


def run_profile(args):
    from .training.losses import training_loss
    from .training.windows import windowed_loss

    config = load_config(args.config)
    model = DynaFlowSLAM(config).to(args.device).train()
    sample = load_sample(args.cache, args.device)
    if sample.targets is None:
        raise ValueError("Training profiling requires a cache with targets.")
    times = []
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for _ in range(args.steps + 1):
        model.zero_grad(set_to_none=True)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        if config.train.window:
            loss, _ = windowed_loss(model, sample)
        else:
            prediction = model(sample.observations)
            loss, _ = training_loss(prediction, sample.observations, sample.targets)
        loss.backward()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    seconds = sum(times[1:]) / len(times[1:])
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds_per_step": seconds,
        "estimated_training_hours_excluding_validation": seconds
        * config.train.steps
        * config.train.accumulation
        / 3600,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated()
        if args.device.startswith("cuda")
        else None,
        "device": args.device,
        "steps_measured": args.steps,
        "warmup_steps_excluded": 1,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dfslam", description="DynaFlowSLAM research pipeline")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads used by PyTorch")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser(
        "train", help="Train the correction model from cached predictions"
    )
    training.add_argument("--config", required=True)
    training.add_argument("--train-index", required=True)
    training.add_argument("--val-index", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--device", default="cpu")
    training.add_argument("--resume")
    training.add_argument("--steps", type=int)
    training.add_argument("--max-hours", type=float)
    training.set_defaults(run=run_train)

    for name, function in (("infer", run_infer), ("evaluate", run_evaluate)):
        command = commands.add_parser(name)
        command.add_argument("--config")
        command.add_argument("--checkpoint")
        command.add_argument("--device", default="cpu")
        command.add_argument("--output", required=True)
        command.add_argument("--window", type=int, default=16)
        command.add_argument("--overlap", type=int, default=4)
        if name == "infer":
            command.add_argument("--cache", required=True)
            command.add_argument(
                "--mode",
                choices=["prior", "static", "fixed", "learned", "graph_only"],
                default="learned",
            )
        else:
            command.add_argument("--index", required=True)
            command.add_argument(
                "--modes",
                nargs="+",
                choices=["prior", "static", "fixed", "learned", "graph_only"],
                default=["prior", "static", "fixed", "learned", "graph_only"],
            )
        command.set_defaults(run=function)

    prepare = commands.add_parser(
        "prepare", help="Cache local videos with local pretrained weights"
    )
    for name in (
        "manifest",
        "output",
        "point4d-checkpoint",
        "cotracker-checkpoint",
        "dino-checkpoint",
        "dino-repo",
    ):
        prepare.add_argument("--" + name, required=True)
    prepare.add_argument("--corrections")
    prepare.add_argument("--device", default="cuda")
    prepare.add_argument("--image-hw", type=int, nargs=2, default=[294, 518])
    prepare.add_argument("--chunk-size", type=int, default=32)
    prepare.add_argument("--chunk-overlap", type=int, default=8)
    prepare.add_argument("--keep-dense", action="store_true", help="Save dense geometry for video")
    prepare.add_argument("--resume", action="store_true", help="Resume the same preparation run")
    prepare.set_defaults(run=run_prepare)

    audit = commands.add_parser("audit", help="Measure motion and visibility support in caches")
    audit.add_argument("--index", required=True)
    audit.add_argument("--output")
    audit.set_defaults(run=run_audit)
    raw_audit = commands.add_parser(
        "audit-raw", help="Check local raw clips before model inference"
    )
    raw_audit.add_argument("--manifest", required=True)
    raw_audit.add_argument("--corrections")
    raw_audit.add_argument("--output", required=True)
    raw_audit.set_defaults(run=run_audit_raw)
    doctor = commands.add_parser("doctor", help="Inspect the local software and GPU environment")
    doctor.add_argument("--require-cuda", action="store_true")
    doctor.set_defaults(run=run_doctor)
    profile = commands.add_parser("profile", help="Measure a training step before a long job")
    profile.add_argument("--config", required=True)
    profile.add_argument("--cache", required=True)
    profile.add_argument("--device", default="cpu")
    profile.add_argument("--steps", type=int, default=3)
    profile.add_argument("--output")
    profile.set_defaults(run=run_profile)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "profile" and args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(args.threads)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
