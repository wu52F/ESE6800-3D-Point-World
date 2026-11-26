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
| `contact_kinematics.py` *(planned)* | **Stage B** | Local $k$-NN SVD normal rotation + `ContactHistoryEncoder` (gripper proximity, co-motion consistency, latch indicator) |
| `recurrent_rollout.py` *(planned)* | **Stage C** | 128-D `GRU`-gated latent carry-over (`padded_scene_feat`), detached-coordinate unrolled snap-back training, and `Single-Chunk FT` control |
| `diffusion_reranker.py` *(planned)* | **Stage D** | Multi-view external `DINOv3` + proprioception `1D-UNet` Conditional Diffusion Policy and 3-chunk `Best-of-K` rollout reranker |
