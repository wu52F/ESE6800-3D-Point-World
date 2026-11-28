# Experiment code

Project-owned Python implementations; high-level architecture lives in [`../docs/overview.ipynb`](../docs/overview.ipynb), and per-stage control workbooks live in [`../notebooks/`](../notebooks/).

## Foundation & Planned Stage Modules

| Module | Stage | Responsibility |
| --- | --- | --- |
| `pointworld_adapter.py` | Stage 0 | Leak-free $t=0$ scene filtering, strict checkpoint loading (`small-droid`, $D=128$), and isolated model inputs |
| `query_points.py` | Stage 0 | Stratified 256-point shared query selection $\mathcal{Q}$ and chunked 3D point-to-robot distance helper |
| `sparse_coalesce.py` | Stage 0 | Mean-coalesced `SubMConv3d` wrapper eliminating duplicate-voxel GPU hash races during deterministic evaluation |
| `feature_cache.py` | Stage 0 / D | Scoped observation-level `DINOv3` intermediate patch-token cache for $K$-candidate evaluation |
| `evaluate.py` | Stage 0 | Shared-query $L_2$ error metrics and paired episode summaries |
| `instrumentation.py` | Stage 0 | Diagnostic hooks for sparse rows, unique voxels, and `PTv3` windows |
| `notebook_utils.py` | Shared | Stdlib-only root discovery, formatted tables, timestamp formatting, config sync summary, and `.venv` CLI runner |
| `multichunk_advection.py` | **Stage A** | World-frame coordinate un-shifting/re-centering, $t=0$ `DINOv3` advection, `dist2robot` recomputation, stitched GT tracking, bidirectional 3D Chamfer, and boundary cosine auditing |
| `contact_kinematic_adapter.py` | **Stage B** | Rigid-RMSE-gated $k$-NN Kabsch SVD normals (CPU LAPACK), persistent `ContactLatchState`, physical-scale descriptors (`ContactHistory` vs `ConstantVelocity`), and Zero-Linear `BoundaryStateAdapter` |
| `recurrent_rollout.py` | **Stage C-v1 (Champion)** | `128-D` additive `GRU`-gated latent carry-over (`padded_scene_feat`), rank-8 `PTv3` LoRA + Norm/FiLM + `L2-SP`, detached-coord snap-back training, and `Single-Chunk FT` control |
| `object_slot_se3.py` | **Stage C-v2 (Ablation)** | Persistent $t=0$ DINO-3D object-part slots ($K=32$), canonical gripper-frame $SO(2)_z$-equivariant `Slot-GRU`, future `EE` trajectory cross-attention, piecewise-$SE(3)$ LBS, and control parameter parity solver |
| `diffusion_reranker.py` | **Stage D v2** | 6-frame proprioception + 3D spatial scene/goal-change cross-attention `1D-UNet` Diffusion Policy (`SpatialGoalCrossAttnUNet1D`), leak-free `(P_0, P_goal)` physical scorer (`compute_leakfree_goal_trajectory_cost`), batched GPU URDF FK (`PerBatchGridCoordHook`), 2-round CEM (`8+8=16`), and multi-chunk world-model reranker |
