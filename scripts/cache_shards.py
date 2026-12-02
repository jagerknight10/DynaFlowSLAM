"""Split a manifest across independent cache jobs and combine their indexes."""

import argparse
import hashlib
import json
from pathlib import Path

from dynaflowslam.data.prepare import manifest_entries, write_json_atomic


def split_manifest(manifest, directory):
    entries = manifest_entries(manifest)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"shard-{i}.json" for i in range(2)]
    if any(path.exists() for path in paths):
        raise FileExistsError("Shard manifest already exists; choose a new directory.")
    groups = [[], []]
    counts = {}
    for name, entry, path, _ in entries:
        split = name.split("/", 1)[0]
        index = counts.get(split, 0) % 2
        counts[split] = counts.get(split, 0) + 1
        groups[index].append({**entry, "path": str(path)})
    if any(not group for group in groups):
        raise ValueError("Need at least one clip in each shard.")
    for path, group in zip(paths, groups, strict=True):
        write_json_atomic(path, group)
        print(f"{path}: {len(group)} clips")


def merge(manifest_dir, cache_root):
    manifest_dir, cache_root = Path(manifest_dir), Path(cache_root)
    outputs = [cache_root / f"{split}.json" for split in ("train", "val", "test")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Combined indexes already exist; do not overwrite an existing run.")
    indexes = {split: [] for split in ("train", "val", "test")}
    seen = set()
    reference = None
    for i in range(2):
        manifest_path = (manifest_dir / f"shard-{i}.json").resolve()
        shard = cache_root / f"shard-{i}"
        run = json.loads((shard / "preparation.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if run["manifest_sha256"] != digest or run["manifest_path"] != str(manifest_path):
            raise ValueError(f"Shard {i} does not match its manifest.")
        settings = {
            key: value
            for key, value in run.items()
            if key not in {"manifest_sha256", "manifest_path"}
        }
        if reference is None:
            reference = settings
        elif reference != settings:
            raise ValueError("Shard frontend settings or weights differ.")
        entries = manifest_entries(manifest_path)
        expected = {name for name, _, _, _ in entries}
        if seen & expected:
            raise ValueError("The shards contain duplicate output clips.")
        seen |= expected
        failed = json.loads((shard / "failures.json").read_text(encoding="utf-8"))
        failed_names = [item["clip"] for item in failed]
        if len(failed_names) != len(set(failed_names)) or not set(failed_names) <= expected:
            raise ValueError(f"Invalid failure report in shard {i}.")
        successful = set()
        for split in indexes:
            index_file = shard / f"{split}.json"
            if not index_file.exists():
                continue
            names = json.loads(index_file.read_text(encoding="utf-8"))
            for name in names:
                if name not in expected or not name.startswith(split + "/") or name in successful:
                    raise ValueError(f"Invalid index entry in shard {i}: {name}")
                if not (shard / name).is_file():
                    raise FileNotFoundError(shard / name)
                successful.add(name)
                indexes[split].append(f"shard-{i}/{name}")
        if successful & set(failed_names) or successful | set(failed_names) != expected:
            raise ValueError(f"Shard {i} is incomplete. Resume it before merging.")
        print(f"Shard {i}: {len(successful)} cached, {len(failed_names)} failed")
    if any(not values for values in indexes.values()):
        raise ValueError("Every split must contain at least one successfully cached clip.")
    for split, paths in indexes.items():
        write_json_atomic(cache_root / f"{split}.json", paths)
        print(f"{split}: {len(paths)} clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("split")
    make.add_argument("--manifest", required=True)
    make.add_argument("--output", required=True)
    combine = commands.add_parser("merge")
    combine.add_argument("--manifests", required=True)
    combine.add_argument("--cache-root", required=True)
    args = parser.parse_args()
    if args.command == "split":
        split_manifest(args.manifest, args.output)
    else:
        merge(args.manifests, args.cache_root)


if __name__ == "__main__":
    main()
