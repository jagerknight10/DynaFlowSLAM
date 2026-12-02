"""Explicit cluster-only downloads. This script is never called by inference."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ASSETS = {
    "point4d_final.pt": "https://huggingface.co/minsikj/point4d/resolve/main/point4d_final.pt",
    "scaled_offline.pth": "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",
    "dinov2_vits14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "pod_corrections.json": "https://raw.githubusercontent.com/ayushjain1144/trackeverything/main/datasets/utils/pod_corrections_data/pod_corrections.json",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-downloads", action="store_true")
    args = parser.parse_args()
    if not args.allow_downloads:
        parser.error("Run on the cluster with --allow-downloads. Model files exceed 200 MB.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, url in ASSETS.items():
        path = output / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            print(f"Downloading {name}", flush=True)
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                temporary.open("wb") as stream,
            ):
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
            temporary.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        records[name] = {"url": url, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    (output / "download_manifest.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
