# Experiment code

Project-owned implementations; setup, commands, measured results and the remaining protocol live in the [overview notebook](../docs/overview.ipynb).

| Module | Responsibility |
| --- | --- |
| `query_points.py` | Select and preserve the shared query set for each clip |
| `point_budget_allocator.py` | Uniform, hard action-region, and soft exponential sampling |
| `pointworld_adapter.py` | Initial-only scene filtering, strict checkpoint loading and model input isolation |
| `feature_cache.py` | Cache observation-dependent image features with explicit invalidation |
| `evaluate.py` | Compute shared-query metrics and paired episode comparisons |
| `instrumentation.py` | Diagnose actual sparse rows, unique voxels and attention windows |
| `sparse_coalesce.py` | Optional mean-voxel convolution variant with original point-row expansion |

The development entry point is [run_budget_dev.py](../scripts/run_budget_dev.py). Future ground-truth scene motion is for scoring only, never input selection. Generated point identities, queries and outputs stay in the phase directories.

The sparse variant is enabled only with `--coalesce-sparse`; it changes the model's spatial feature aggregation and is awaiting baseline review. The original path remains available. See the notebook for the repeatability finding and both validation records.

Formal latency profiling, four distinct action candidates and matched-view exports remain subsequent work. Geometry instrumentation performs CPU transfers and must be disabled during timing.
