# Experiment code

Project-owned Python implementations; high-level architecture lives in [`../docs/overview.ipynb`](../docs/overview.ipynb), and per-stage control workbooks live in [`../notebooks/`](../notebooks/).

## Implemented Modules

| Module | Stage | Responsibility |
| --- | --- | --- |
| `pointworld_adapter.py` | Stage 0 | Leak-free $t=0$ scene filtering, strict checkpoint loading, and isolated model inputs |
| `query_points.py` | Stage 0 | Select and preserve the 256-point shared evaluation query set $\mathcal{Q}$ per clip |
| `point_budget_allocator.py` | Stage 0 | Heuristic point-dropping baselines (`uniform`, `action_hard`, `action_soft_exp`) |
| `sparse_coalesce.py` | Stage 0 | Mean-coalesced `SubMConv3d` wrapper eliminating duplicate-voxel GPU hash races |
| `feature_cache.py` | Stage 0 | Diagnostic observation-level DINOv3 intermediate token cache |
| `evaluate.py` | Stage 0 | Shared-query L2 error metrics and paired episode summaries |
| `instrumentation.py` | Stage 0 | Separate diagnostic hooks for sparse rows, unique voxels, and PTv3 windows (disable during timing) |
| `notebook_utils.py` | Shared | Stdlib-only root discovery, formatted tables, timestamp formatting, config sync summary, and `.venv` CLI runner for notebooks |
| `factorized_inference.py` | **Stage A / C** | One-time visual/static projection cache (`ObservationCache`, plus silhouette-imputed $O(1)$ `DINOv3` affinity graph & stratified voxel map) and `BF16` batched $K$-action rollout with aligned per-candidate voxel grids |
| `token_merger.py` | **Stage B** | Zero-shot multi-resolution foreground retention + coarse background Super-Token pooling/unpooling with origin-locked `grid_coord` |
| `salience_router.py` | **Stage C** | Calibrated `14.3K`-param bottlenecked residual scorer `SalienceRouterMLP` + parameter-free `DINOv3` cosine affinity propagation + `8.5 cm` voxel-stratified foreground allocation |
| `distillation.py` | **Stage D** | Zero-latency mixed-resolution Teacher–Student `PTv3` self-distillation (`DifferentiableSparseCoalesce` + L2-SP anchoring over `0.37%` of `PTv3` params) |
