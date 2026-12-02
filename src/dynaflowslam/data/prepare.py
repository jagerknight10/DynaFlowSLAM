"""Build prediction caches from an explicit local-data manifest."""

import hashlib
import json
import zipfile
from pathlib import Path

from PIL import UnidentifiedImageError

from .cache import load_sample, save_sample
from .readers import read_pointodyssey, read_rgb_folder, read_tapvid3d

ALLOWED_KEYS = {
    "dataset",
    "path",
    "split",
    "subset",
    "start",
    "length",
    "stride",
    "points",
    "seed",
    "intrinsics",
    "query_protocol",
}


def manifest_entries(manifest):
    manifest = Path(manifest).resolve()
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The raw-data manifest must be a non-empty list.")
    prepared = []
    names = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - ALLOWED_KEYS:
            raise ValueError("Manifest entry has unknown keys or is not an object.")
        dataset = entry.get("dataset")
        required = {"pointodyssey": "split", "tapvid3d": "subset", "rgb_folder": "intrinsics"}
        if dataset not in required or "path" not in entry or required[dataset] not in entry:
            raise ValueError(f"Invalid manifest entry: {entry}")
        if dataset == "pointodyssey" and entry["split"] not in {"train", "val", "test"}:
            raise ValueError("PointOdyssey split must be train, val or test.")
        path = (manifest.parent / entry["path"]).resolve()
        start, length, stride, count = (
            entry.get(k, default)
            for k, default in (("start", 0), ("length", 16), ("stride", 1), ("points", 256))
        )
        if not all(
            isinstance(x, int) and not isinstance(x, bool) for x in (start, length, stride, count)
        ):
            raise ValueError("Clip sizes must be integers.")
        if start < 0 or length < 2 or stride < 1 or count < 4:
            raise ValueError("Invalid clip size, start, stride, or point count.")
        split = (
            entry["split"]
            if dataset == "pointodyssey"
            else ("test" if dataset == "tapvid3d" else "demo")
        )
        stem = path.stem if dataset == "tapvid3d" else path.name
        name = f"{split}/{stem}_{start:06d}_s{stride}_l{length}.npz"
        if name in names:
            raise ValueError(f"Duplicate output clip: {name}")
        names.add(name)
        prepared.append(
            (
                name,
                entry,
                path,
                {"start": start, "length": length, "stride": stride, "count": count},
            )
        )
    return prepared


def read_entry(entry, path, common, corrections):
    dataset = entry["dataset"]
    if dataset == "pointodyssey":
        return read_pointodyssey(
            path, entry["split"], corrections=corrections, seed=entry.get("seed", 0), **common
        )
    if dataset == "tapvid3d":
        return read_tapvid3d(
            path,
            entry["subset"],
            seed=entry.get("seed", 0),
            query_protocol=entry.get("query_protocol", "visible_at_start"),
            **common,
        )
    return read_rgb_folder(path, intrinsics=entry["intrinsics"], **common)


def iter_raw_clips(manifest, corrections=None):
    for name, entry, path, common in manifest_entries(manifest):
        yield name, entry, read_entry(entry, path, common, corrections)


def write_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_manifest(manifest, output, frontend, corrections=None, keep_dense=False, resume=False):
    entries = manifest_entries(manifest)
    if any(entry["dataset"] == "pointodyssey" for _, entry, _, _ in entries):
        if corrections is None or not Path(corrections).is_file():
            raise FileNotFoundError("PointOdyssey corrections file is required.")
        json.loads(Path(corrections).read_text(encoding="utf-8"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_path = output / "preparation.json"
    corrections_hash = (
        hashlib.sha256(Path(corrections).read_bytes()).hexdigest() if corrections else None
    )
    identity = {
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "manifest_path": str(Path(manifest).resolve()),
        "corrections_sha256": corrections_hash,
        "frontend": getattr(frontend, "provenance", None),
        "image_hw": list(frontend.hw) if hasattr(frontend, "hw") else None,
        "track_config": repr(frontend.track_config) if hasattr(frontend, "track_config") else None,
        "keep_dense": keep_dense,
        "recover_tracks": getattr(frontend, "recover", False),
    }
    if run_path.exists():
        if not resume:
            raise FileExistsError("Cache already exists. Use --resume or a new output folder.")
        saved_identity = json.loads(run_path.read_text(encoding="utf-8"))
        saved_identity.setdefault("recover_tracks", False)
        if saved_identity != identity:
            raise ValueError("Cannot resume: manifest, corrections, or frontend settings changed.")
    else:
        if any(output.iterdir()):
            raise FileExistsError("Output folder is not empty. Use a new folder.")
        if resume:
            raise ValueError("Cannot resume: preparation record is missing.")
        write_json_atomic(run_path, identity)

    indices = {}
    failures = []
    failure_path = output / "failures.json"
    for name, entry, path, common in entries:
        split = name.split("/", 1)[0]
        destination = output / name
        if destination.exists():
            sample = load_sample(destination)
            if sample.metadata.get("raw_manifest_entry") != entry:
                raise ValueError(f"Existing cache does not match its manifest entry: {destination}")
        else:
            try:
                clip = read_entry(entry, path, common, corrections)
                if clip.targets is not None:
                    clip.targets.validate(len(clip.images), len(clip.queries))
            except (
                ValueError,
                IndexError,
                KeyError,
                FileNotFoundError,
                EOFError,
                zipfile.BadZipFile,
                UnidentifiedImageError,
            ) as error:
                failures.append(
                    {
                        "clip": name,
                        "entry": entry,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                write_json_atomic(failure_path, failures)
                print(f"Skipping {name}: {type(error).__name__}: {error}", flush=True)
                continue
            print(f"Preparing {name}", flush=True)
            sample = frontend(clip, keep_dense=True) if keep_dense else frontend(clip)
            sample.metadata["raw_manifest_entry"] = entry
            save_sample(destination, sample)
        indices.setdefault(split, []).append(name)
        write_json_atomic(output / f"{split}.json", indices[split])
    write_json_atomic(failure_path, failures)
    print(
        f"Prepared {sum(map(len, indices.values()))} clips; {len(failures)} data errors.",
        flush=True,
    )
    if not indices:
        raise ValueError("No clips were prepared. Review failures.json.")
    return indices
