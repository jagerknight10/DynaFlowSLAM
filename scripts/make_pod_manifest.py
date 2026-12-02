"""Choose deterministic, disjoint clips from local official dataset splits."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--corrections", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-sequences", type=int, default=20)
    parser.add_argument("--val-sequences", type=int, default=5)
    parser.add_argument("--test-sequences", type=int, default=5)
    parser.add_argument("--windows-per-sequence", type=int, default=24)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.length, args.stride, args.windows_per_sequence) < 1 or args.points < 4:
        parser.error("Clip sizes must be positive, with at least four points.")
    root = Path(args.root).resolve()
    fixes = json.loads(Path(args.corrections).read_text())
    rng = np.random.default_rng(args.seed)
    entries = []
    for split, count in (
        ("train", args.train_sequences),
        ("val", args.val_sequences),
        ("test", args.test_sequences),
    ):
        if count == 0:
            continue
        sequences = sorted(p for p in (root / split).iterdir() if (p / "anno.npz").is_file())
        sequences = [
            p for p in sequences if f"{split}/{p.name}" not in fixes.get("excluded_sequences", {})
        ]
        rng.shuffle(sequences)
        if len(sequences) < count:
            parser.error(f"Requested {count} {split} sequences, but found {len(sequences)}.")
        for path in sequences[:count]:
            frames = len(list((path / "rgbs").glob("rgb_*.jpg")))
            fix = fixes.get("sequences", {}).get(f"{split}/{path.name}", {})
            last = frames - 1 - fix.get("cam_offset", 0) - (args.length - 1) * args.stride
            candidates = np.arange(max(last + 1, 0))
            for begin, end in fix.get("invalidate_frames", []) + fix.get(
                "visibility_unreliable_frames", []
            ):
                candidates = candidates[(candidates < begin) | (candidates > end)]
            if len(candidates) == 0:
                parser.error(f"No valid clip starts in {path}")
            starts = np.sort(
                rng.choice(
                    candidates, min(len(candidates), args.windows_per_sequence), replace=False
                )
            )
            for start in starts:
                entries.append(
                    {
                        "dataset": "pointodyssey",
                        "path": str(path),
                        "split": split,
                        "start": int(start),
                        "length": args.length,
                        "stride": args.stride,
                        "points": args.points,
                        "seed": args.seed,
                    }
                )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(entries, indent=2) + "\n")
    print(f"Wrote {len(entries)} clips to {output}. Run the data audit before training.")


if __name__ == "__main__":
    main()
