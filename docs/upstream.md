# Upstream review and attribution

Reviewed on 2026-11-29. No upstream implementation is copied into this repository.
The frontend calls separately installed public APIs. The solver and decoder are original code.

| Project | Inspected revision | Files or patterns used |
|---|---|---|
| [Point4D](https://github.com/point-4d/Point4D) | `4da8153711a4d37afbdea9cdc789db20ac9d3f4a` | `loader.py`, `inference/longtrack.py`, `inference/geometry.py`, model constructor; explicit checkpoint loading, chunk interfaces, camera conversion |
| [CoTracker](https://github.com/facebookresearch/co-tracker) | `82e02e8029753ad4ef13cf06be7f4fc5facdda4d` | `predictor.py`; local offline checkpoint, `(t,x,y)` queries, image-space output |
| [DINOv2](https://github.com/facebookresearch/dinov2) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Local hub construction, `forward_features`, normalised patch tokens |
| [BA-Track](https://github.com/wrchen530/batrack) | `456e094ee3ca7fbd9884ba18e68e7c0717d49a67` | Separation of learned tracking, sparse geometric refinement, and dense processing |
| [MoSca](https://github.com/JiahuiLei/MoSca) | `02404d2841b4e0dc2d9074860950bce5da579656` | Explicit motion-node state, skinning, topology, and geometric regularisation |
| [RAFT-3D](https://github.com/princeton-vl/RAFT-3D) | Public source reviewed; not an installed dependency | Learned motion structure and iterative geometric update pattern |

The setup script pins the three model dependencies. Data correction metadata comes from
[TrackEverything](https://github.com/ayushjain1144/trackeverything/blob/main/datasets/utils/pod_corrections_data/pod_corrections.json).
The download script records its hash. Keep that file fixed within an experiment.

These dependencies have their own source and model licences. Consult the upstream licence
files and checkpoint terms before redistribution or use outside the research project.

Relevant papers:

- [BA-Track](https://arxiv.org/abs/2504.14516): dynamic observations in bundle adjustment.
- [DynaSLAM II](https://arxiv.org/abs/2010.07820): joint camera and rigid-object estimation.
- [D³FlowSLAM](https://arxiv.org/abs/2207.08794): iterative flow decomposition and BA.
- [RAFT-3D](https://arxiv.org/abs/2012.00726): learned rigidity and differentiable motion solving.
- [MoSca](https://arxiv.org/abs/2405.17421): motion scaffolds and dynamic Gaussian reconstruction.
- [Point4D](https://arxiv.org/abs/2609.09145): long-range 4D queries and geometry.

The project does not claim that joint optimisation, learned rigidity, or deformation graphs
are new individually. The experiment tests learned graph constraints for correction of a
frozen 4D prediction under a matched solver and input protocol.
