"""Evaluate every mode on the same cached inputs."""

import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from ..data.cache import load_sample, read_index
from ..inference import refine_sequence
from .metrics import evaluate_prediction


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["mode"], row["sequence_id"])].append(row)
    sequences = []
    for (mode, sequence), group in sorted(groups.items()):
        record = {"mode": mode, "sequence_id": sequence, "windows": len(group)}
        for key in group[0]:
            values = [r[key] for r in group if type(r.get(key)) in (float, int)]
            if values:
                record[key] = sum(values) / len(values)
        sequences.append(record)
    summary = {}
    for mode in sorted({row["mode"] for row in rows}):
        group = [row for row in sequences if row["mode"] == mode]
        summary[mode] = {}
        for key in group[0]:
            values = [r[key] for r in group if type(r.get(key)) in (float, int)]
            if values:
                summary[mode][key] = sum(values) / len(values)
    return sequences, summary


@torch.no_grad()
def evaluate(model, index, output, modes, device="cpu", window=16, overlap=4):
    model.eval()
    rows = []
    for path in read_index(index):
        sample = load_sample(path, device)
        for mode in modes:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            prediction = refine_sequence(model, sample.observations, mode, window, overlap)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            row = {
                "cache": str(path),
                "sequence_id": sample.metadata["sequence_id"],
                "mode": mode,
                "seconds": time.perf_counter() - started,
                "query_protocol": sample.metadata.get("query_protocol", "first_frame"),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated()
                if device.startswith("cuda")
                else 0,
                **evaluate_prediction(prediction, sample),
            }
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    sequences, summary = summarize(rows)
    report = {
        "protocol": "One first-camera alignment and one scale fixed from input reference depths.",
        "aggregation": "Mean within each sequence, then equal mean across sequences.",
        "scope": "Cached clips; not official TAPVid-3D leaderboard metrics.",
        "rows": rows,
        "sequences": sequences,
        "summary": summary,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
