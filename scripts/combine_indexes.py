"""Combine cache indexes without copying the cached clips."""

import argparse
import json
from pathlib import Path

from dynaflowslam.data.cache import read_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexes", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Index already exists: {output}")
    paths = [path for index in args.indexes for path in read_index(index)]
    if len(paths) != len(set(paths)):
        raise ValueError("Cache indexes contain duplicate files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([str(path) for path in paths], indent=2) + "\n")
    print(f"{output}: {len(paths)} clips")


if __name__ == "__main__":
    main()
