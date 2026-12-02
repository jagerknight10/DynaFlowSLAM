"""Select clips from checked PointOdyssey sequences, with no sequence limit."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def make_manifest(
    root, reports, corrections, clips_per_sequence=24, length=16, stride=2, points=256, seed=7
):
    if clips_per_sequence < 1 or length < 2 or stride < 1 or points < 4:
        raise ValueError("Invalid clip selection settings.")
    root, reports = Path(root).resolve(), Path(reports)
    fixes = json.loads(Path(corrections).read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    entries, selected, skipped = [], {}, []
    identities = {}
    for split in ("train", "val", "test"):
        report = (reports / f"{split}-extraction-check.txt").read_text(encoding="utf-8")
        scenes = re.findall(r"^(.+): READY \((\d+) frames\)$", report, re.MULTILINE)
        if not scenes:
            raise ValueError(f"No ready sequences found for {split}.")
        selected[split] = []
        for name, frame_count in sorted(scenes):
            key = f"{split}/{name}"
            if name in identities and identities[name] != split:
                raise ValueError(f"Sequence appears in both {identities[name]} and {split}: {name}")
            identities[name] = split
            if key in fixes.get("excluded_sequences", {}):
                skipped.append({"sequence": key, "reason": "excluded by correction file"})
                continue
            path = root / split / name
            if not (path / "anno.npz").is_file():
                raise FileNotFoundError(path / "anno.npz")
            fix = fixes.get("sequences", {}).get(key, {})
            offset = fix.get("cam_offset", 0)
            frame_count = int(frame_count)
            last = min(frame_count - 1, frame_count - 1 - offset) - (length - 1) * stride
            first = max(0, -offset)
            intervals = fix.get("invalidate_frames", []) + fix.get(
                "visibility_unreliable_frames", []
            )
            image_names = {image.name for image in (path / "rgbs").glob("rgb_*.jpg")}
            candidates = []
            for start in range(first, last + 1):
                frames = [start + i * stride for i in range(length)]
                if any(begin <= frame <= end for frame in frames for begin, end in intervals):
                    continue
                if all(f"rgb_{frame:05d}.jpg" in image_names for frame in frames):
                    candidates.append(start)
            if not candidates:
                skipped.append({"sequence": key, "reason": "no valid clip windows"})
                continue
            starts = sorted(
                rng.choice(
                    candidates, min(len(candidates), clips_per_sequence), replace=False
                ).tolist()
            )
            selected[split].append({"sequence": name, "clips": len(starts)})
            for start in starts:
                entries.append(
                    {
                        "dataset": "pointodyssey",
                        "path": str(path),
                        "split": split,
                        "start": int(start),
                        "length": length,
                        "stride": stride,
                        "points": points,
                        "seed": seed,
                    }
                )
        if not selected[split]:
            raise ValueError(f"No sequences selected for {split}.")
    return entries, {"selected": selected, "skipped": skipped, "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--reports", required=True)
    parser.add_argument("--corrections", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--windows-per-sequence", type=int, default=24)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    output = Path(args.output)
    summary_path = output.with_name(output.stem + "-selection.json")
    if output.exists() or summary_path.exists():
        raise FileExistsError(
            "Manifest or selection report already exists; choose a new output path."
        )
    entries, summary = make_manifest(
        args.root,
        args.reports,
        args.corrections,
        args.windows_per_sequence,
        args.length,
        args.stride,
        args.points,
        args.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for split, scenes in summary["selected"].items():
        print(f"{split}: {len(scenes)} sequences, {sum(s['clips'] for s in scenes)} clips")
    print(f"Skipped {len(summary['skipped'])} sequences; details: {summary_path}")


if __name__ == "__main__":
    main()
