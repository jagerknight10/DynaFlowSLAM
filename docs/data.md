# Data and cache contract

All data preparation uses existing local files. The manifest lists the exact clips to use.
The code never discovers a test split and uses it for training automatically.

## Raw inputs

### PointOdyssey v1.2

Expected layout:

```text
pointodyssey/
  train/SEQUENCE/anno.npz
  train/SEQUENCE/rgbs/rgb_00000.jpg
  val/SEQUENCE/...
  test/SEQUENCE/...
```

The reader uses `trajs_3d`, `extrinsics`, `intrinsics`, `visibs`, and `valids` when present.
Extrinsics map world to camera. Visibility value 1 means visible. Invalid trajectories are
excluded from losses. Image coordinates are recomputed from corrected cameras and 3D tracks.

The correction manifest is required. Camera offsets are applied before projection.
Known invalid and unreliable-visibility frame ranges are masked. Explicitly excluded
sequences are rejected. This conservative masking does not claim to repair every dataset error.

### TAPVid-3D

Supported subsets are ADT and Panoptic Studio. ADT requires `extrinsics_w2c`. Panoptic
uses a fixed camera frame. The reader converts camera-relative `tracks_XYZ` to world tracks.
It decodes the official JPEG byte arrays. Only use trusted official NPZ files, because these
JPEG arrays require NumPy object-array loading. Our own prediction caches never use pickle.

There are two explicit query protocols:

- `visible_at_start`: initialise all selected visible tracks at the clip start, using their
  ground-truth 2D locations as query points. This supports a useful first-frame experiment.
- `official_at_start`: retain only official queries whose original timestamp equals the clip
  start. Many clips have too few such points for a joint geometry solve.

The first protocol is not the official mixed-time TAPVid-3D benchmark. Neither protocol in
this repository implements the official AJ3D scoring pipeline. Report the query protocol,
the subset, and the shared-coordinate errors. Do not label them as leaderboard scores.

Ground-truth 3D coordinates and poses are targets only. The model receives the 2D query
locations, known intrinsics, images, and pretrained predictions. Pseudo-ground-truth errors
in the real benchmark remain a limit on interpretation.

### RGB image folders

Provide a folder of sorted JPG/PNG frames and a known 3x3 intrinsic matrix in the manifest.
The reader creates an image grid of queries. No evaluation targets are fabricated.

## Prediction cache

Each numeric `.npz` has schema version 1:

| Array | Shape | Meaning |
|---|---|---|
| `points` | T,N,3 | Initial world trajectories |
| `poses` | T,4,4 | World-to-camera transforms |
| `intrinsics` | T,3,3 | Pixel intrinsics at cached resolution |
| `tracks2d` | T,N,2 | Independent CoTracker observations |
| `visibility` | T,N | Predicted visibility and image/depth validity |
| `depth` | T,N | Sampled camera-Z depth priors |
| `confidence` | T,N | Bounded prior scores, not calibrated probabilities |
| `features` | T,N,F | Frozen DINOv2 appearance features |
| `colors` | N,3 | Optional RGB colours |
| `images` | T,H,W,3 | Optional RGB frames for the viewer |
| `gt_points`, `gt_poses` | Corresponding shapes | Optional targets |
| `gt_visibility`, `gt_valid` | T,N | Optional target masks |
| `metadata` | Scalar JSON string | Source, split, query IDs, asset hashes, and schema |

Indices such as `train.json` contain relative cache paths. Training checks both split labels
and sequence IDs to reject leakage. Do not create validation data by moving adjacent windows
from one training sequence into a second folder.

## Audit before training

```bash
python -m dynaflowslam audit-raw --manifest data/pod-manifest.json \
  --corrections /cluster/assets/pod_corrections.json --output outputs/raw-audit.json
python -m dynaflowslam audit --index /cluster/cache/train.json \
  --output outputs/cache-audit.json
```

Check moving-point counts, camera path length, valid fractions, and reappearance intervals.
Dynamic means more than 5 cm maximum displacement within the clip. Reappearance counts
refer to point-level intervals of at least four invisible sampled frames. They are not
independent object events. Occlusion and out-of-view intervals are not separated.
