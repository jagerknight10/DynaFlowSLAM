#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--allow-downloads" ]]; then
  echo "Run this on the cluster with --allow-downloads. It installs code and packages."
  exit 2
fi
DYNAFLOW_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$DYNAFLOW_ROOT"
DYNAFLOW_PYTHON=${DYNAFLOW_PYTHON:-python3}
"$DYNAFLOW_PYTHON" -m venv .venv
DYNAFLOW_PYTHON="$DYNAFLOW_ROOT/.venv/bin/python"
"$DYNAFLOW_PYTHON" -m pip install --upgrade pip
"$DYNAFLOW_PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url "${DYNAFLOW_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
"$DYNAFLOW_PYTHON" -m pip install -c requirements/cluster-constraints.txt -e '.[dev,frontend]'

mkdir -p third_party outputs/slurm
clone_at() {
  local repository="$1" revision="$2" directory="$3"
  if [[ -e "$directory" ]]; then
    if [[ "$(git -C "$directory" rev-parse HEAD)" != "$revision" ]]; then
      echo "Existing checkout differs from the pinned revision: $directory"
      exit 2
    fi
    return
  fi
  git init "$directory"
  git -C "$directory" remote add origin "https://github.com/$repository.git"
  git -C "$directory" fetch --depth 1 origin "$revision"
  git -C "$directory" checkout --detach FETCH_HEAD
}
clone_at point-4d/Point4D 4da8153711a4d37afbdea9cdc789db20ac9d3f4a third_party/Point4D
clone_at facebookresearch/co-tracker 82e02e8029753ad4ef13cf06be7f4fc5facdda4d third_party/co-tracker
clone_at facebookresearch/dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8 third_party/dinov2
"$DYNAFLOW_PYTHON" -m pip install --no-deps -e third_party/Point4D -e third_party/co-tracker
"$DYNAFLOW_PYTHON" -m dynaflowslam doctor
echo "Setup is complete. No model weights or datasets were downloaded by this script."
