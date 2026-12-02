# Method and implementation decisions

## Research claim

Test whether learned multi-frame motion constraints improve joint camera and scene
correction over a fixed graph, with the same frozen predictions and geometric solver.
Improvement is not assumed. Report both camera and dynamic-point errors.

The system operates on tracked points. Camera intrinsics are fixed. Local nodes have full
3D rotation and translation. A temporal transformer predicts constraints from appearance,
motion, visibility, and solver residuals. Training differentiates through the linear solves.

## Coordinate contract

- Points use a right-handed world frame.
- Every `poses[t]` maps world coordinates to camera coordinates: `x_cam = R @ x_world + t`.
- Depth is camera-axis Z, not distance to the camera centre.
- Pixel coordinates are `(x, y)`. Intrinsics are in pixels at the cached image resolution.
- Each solver window is transformed into its first camera frame and divided by its median
  initial reference depth. Outputs are transformed back to the input world frame.
- The first camera pose, first-frame node motions, and first reference log-depth are fixed.

Point4D supplies camera-to-world rotations and translations. The adapter explicitly inverts
them. CoTracker supplies pixel tracks independently of Point4D's predicted 3D trajectories.

## Deformation representation

Let `a[i,0]` be a static weight and `a[i,k]` be the weight of motion node `k`.
Weights are non-negative and sum to one. Each node has a rest anchor `g[k]`, rotation
`R[t,k]`, and translation offset `b[t,k]`.

For a reference point `p[i]` and log-depth correction `d[i]`, define:

```text
rest[i] = exp(d[i]) * p[i]
warp[t,i] = a[i,0] * rest[i]
          + sum_k a[i,k] * (R[t,k] @ (rest[i] - g[k]) + g[k] + b[t,k])
```

A small graph cannot express all fine motion in a foundation model's output. To preserve
that motion, calibrate a residual for each new set of assignments:

```text
residual[t,i] = initial_trajectory[t,i] - warp(initial_node_state, d=0)[t,i]
corrected_trajectory[t,i] = warp(current_node_state, d)[t,i] + residual[t,i]
```

Thus, zero correction reproduces the initial trajectories exactly, even when the graph is
coarse. The residual is fixed with respect to solver state, but gradients through the learned
assignments remain intact. Local shape and temporal penalties also act relative to the
initial fitted node motions. They do not force an already deforming object to become rigid.

Initial node motions come from weighted rigid fits to the initial trajectories. Farthest-point
sampling selects distinct anchor identities. Across overlapping inference windows, those
identities are shared. Each window still fits its own local reference state.

## Neural decoder

The research config has four blocks. Each block attends across time for each point, then
across points in each frame. Input channels include frozen DINOv2 features, initial world
positions, current correction, camera-space positions, normalised image coordinates,
reprojection residuals, visibility, depth residuals, confidence, and time features.

The heads predict:

- Point-to-node assignments with a spatial prior and an identity component.
- Symmetric edge weights between motion nodes.
- Per-observation reliability with a positive lower bound.
- Bounded node rotation and translation increments.

At each outer round, the decoder sees the current solver residuals. The geometric solver
then refines the resulting state. Frozen frontend features are cached; the foundation models
are not in the training graph.

## Solver

The optional local-map backend keeps one landmark per frontend track ID. It uses
visible observations, the learned static assignment, observation reliability, and a
learned map gate to update each landmark. Successive windows use the map in two
additional factors: landmark reprojection constrains camera pose, and landmark
consistency constrains the point trajectory. Both factors are visibility-gated.
The map stores only frames before the next window starts. Its update is detached;
gradients pass through the current window's factors and linear solves, not through
previous map updates. Track IDs come from the frontend. The map backend does not
create new track IDs.

`configs/local-map.yaml` trains the gate with overlapping windows and a static-point
target from the training labels. The same cache format and dataset remain supported.
The map is enabled by `solver.map_weight` and the gate by `model.map_gate`. For
evaluation on 16-frame caches, use `--window 12 --overlap 8` to exercise the map.
The setting is experimental and must be evaluated against the prior and old model.

`configs/uncertainty-map.yaml` adds a separate observation uncertainty head. It predicts
the scale of 2D tracking error in pixels, which weights image reprojection factors.
Training uses a robust Student-t likelihood against annotated 2D positions. Dynamic
classification, map eligibility, and measurement uncertainty are separate. Evaluation
reports error coverage for the predicted uncertainty. Check its calibration on held-out
sequences.

The objective contains robust pixel reprojection, camera-axis depth priors, world-trajectory
priors, local graph shape, temporal translation correction, and reference-depth priors.

Each sweep has two blocks:

1. Solve camera and node increments jointly within each frame. The normal matrix has
   `6 + 6K` variables. Temporal neighbours are held at the current iterate for that block.
2. Solve the shared reference log-depths using all frames. Each point has one depth variable.

This is block Gauss-Newton with a block-Jacobi treatment of temporal coupling, not a single
global sparse factorisation. It uses analytic Jacobians, diagonal damping, bounded steps,
and objective-based backtracking. The accepted solve remains differentiable. The discrete
backtracking choice is not differentiated.

The core uses standard PyTorch operations. It does not require a custom CUDA extension.
Unit tests compare the analytic frame Jacobian and depth gradient against automatic
differentiation, including non-zero rotations.

`configs/camera-prior.yaml` adds camera-centre and orientation penalties relative to the
frozen input poses. Translation is measured in the window's normalised coordinates. Both
weights are initial experimental settings, not calibrated uncertainties. The default
configuration keeps these penalties at zero so older checkpoints retain their behaviour.

## Training

Use corrected PointOdyssey annotations. The loss supervises final trajectories, camera
centres, and camera rotations. Auxiliary terms supervise within-window stationarity and
discourage reliability collapse. Invisible valid trajectories have reduced weight.

Ground-truth alignment and labels occur in the loss and evaluator only. They never enter
the refinement model. The first camera orientation and one scale align targets to the input
prediction frame. The alignment does not change between baseline modes.

The initial research run uses 256 points, 16-frame clips, eight nodes, two outer rounds,
and two solver iterations per round. Profile this configuration before a long job. The
12-hour setting is a training time ceiling, not a measured runtime or convergence claim.

## Evaluation and limits

Report `prior`, `static`, `fixed`, `learned`, and `graph_only` on identical caches. The final
mode isolates learned graph structure from reliability and direct motion increments.

Camera ATE here uses the shared first-camera alignment, not independently optimised
camera-trajectory Sim(3) alignment. Point errors use that same coordinate frame and scale.
Separate static and dynamic points. Aggregate clips within sequences, then sequences equally.

Long videos are refined in overlapping windows. Points and camera centres are blended in
their shared input world frame; rotation means are projected onto SO(3). This is not global
bundle adjustment, relocalisation, or loop closure. The implementation supports points
queried in the first frame of each prepared clip. New point births require a new clip.
Each window uses future frames within that window, so it is not a causal online system.

New caches also store the separate tracker,
image-boundary and depth-validity masks, plus Point4D's raw score and intrinsics when
available. Older caches remain readable but do not contain these diagnostics.

The frontend tries to reconnect lost 2D tracks. At fixed intervals, it projects
Point4D's 3D tracks into the image, checks their DINO features
against the original features, and re-queries CoTracker. It keeps proposals only when
their appearance, location, and tracker visibility pass the checks. The method is
experimental and does not guarantee correct identity. It uses Point4D's predicted
intrinsics for its projection when available. The solver continues to use the input
intrinsics; this difference needs measurement. Recovery requires a new cache.

Windowed training aligns all windows to the same first-frame reference. Its map update
uses detached estimates from earlier windows. The attention model still sees all frames
within each window, so this is offline windowed processing.

If scene motion has no static support, camera and object motion can be ambiguous. The
world-trajectory prior supplies a learned reference, but cannot establish physical
observability. Results must be stratified by available static support.

Gaussian appearance optimisation, physical simulation, and future-motion prediction are
outside this implementation. The project page includes video demonstrations.
