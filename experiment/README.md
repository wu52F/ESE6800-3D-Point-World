# Experiment code

Project-owned Python implementations; high-level architecture lives in [`../docs/overview.ipynb`](../docs/overview.ipynb), and per-stage guides live in [`../notebooks/`](../notebooks/).

## Current Modules (Foundation & Heuristic Baselines)

| Module | Responsibility |
| --- | --- |
| `pointworld_adapter.py` | Leak-free $t=0$ scene filtering, strict checkpoint loading, and isolated model inputs |
| `query_points.py` | Select and preserve the 256-point shared evaluation query set $\mathcal{Q}$ per clip |
| `point_budget_allocator.py` | Heuristic point-dropping baselines (`uniform`, `action_hard`, `action_soft_exp`) |
| `sparse_coalesce.py` | Mean-coalesced `SubMConv3d` wrapper eliminating duplicate-voxel GPU hash races |
| `feature_cache.py` | Diagnostic observation-level DINOv3 intermediate token cache |
| `evaluate.py` | Shared-query L2 error metrics and paired episode summaries |
| `instrumentation.py` | Separate diagnostic hooks for sparse rows, unique voxels, and PTv3 windows (never enable during latency timing) |

## Planned Modules (Stages A–D)

- `factorized_inference.py` (Stage A): One-time visual/static encoding cache + BF16 batched $K$-action rollout.
- `token_merger.py` (Stage B): Multi-resolution foreground preservation + coarse background Super-Token pooling and unpooling.
- `salience_router.py` (Stage C): Lightweight point MLP scorer $g_\phi(\mathbf{h}_i)$ + 1-hop DINOv3 cosine affinity propagation.
- `distillation.py` (Stage D): Teacher–student mixed-resolution PTv3 adaptation on the local training split.
