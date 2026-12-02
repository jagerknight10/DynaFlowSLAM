# DynaFlowSLAM

DynaFlowSLAM jointly refines camera poses and dynamic point trajectories using pretrained 3D reconstruction, a learned motion graph, and differentiable bundle adjustment.

Point4D supplies initial 3D geometry and camera poses, CoTracker3 supplies image-space tracks, and DINOv2 supplies appearance features. A transformer predicts motion constraints, observation uncertainty and map weights. A sparse local map connects overlapping windows.

## Project page

Head to  [DynaFlowSLAM](https://jagerknight10.github.io/DynaFlowSLAM/) to view the method, validation results and video demonstrations.

## Setup

Install the package and frontend dependencies on the compute cluster:

```bash
DYNAFLOW_PYTHON=python3 bash scripts/setup_cluster.sh --allow-downloads
```

Download pretrained weights and correction metadata separately:

```bash
.venv/bin/python scripts/download_models.py --output assets --allow-downloads
```

Prepare dataset clips using an explicit manifest. The sample format is in [configs/manifest.example.json](configs/manifest.example.json). The CLI lists the available data preparation, training and evaluation commands:

```bash
.venv/bin/python -m dynaflowslam --help
```

[docs/data.md](docs/data.md) describes the input and cache formats. [docs/method.md](docs/method.md) describes the model and solver. The frontend dependencies and their revisions are documented in [docs/upstream.md](docs/upstream.md).

Datasets, weights and training outputs are not included.
