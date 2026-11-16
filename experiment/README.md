# Experiment code

Place reusable project code here as each phase is implemented. The following are planned module responsibilities, not existing implementations:

| Module | Responsibility |
| --- | --- |
| `point_pool.py` | Construct initial-observation point pools and stable point IDs |
| `query_points.py` | Select and preserve the shared query set for each clip |
| `point_budget_allocator.py` | Uniform, hard action-region, and soft exponential sampling |
| `pointworld_adapter.py` | Connect project logic to a verified upstream model interface |
| `feature_cache.py` | Cache observation-dependent image features with explicit invalidation |
| `evaluate.py` | Compute shared-query metrics and paired episode comparisons |
| `profile_inference.py` | Measure stage latency, memory, and sparse geometry statistics |
| `visualize.py` | Export comparable point clouds, flows, and figure inputs |

Keep command-line wrappers in `scripts/`. Validate coordinate units and whether robot trajectories represent positions or displacements at the adapter boundary. Future ground-truth scene motion is for scoring only, never input selection.

Avoid naming the project package `pointworld`, which would conflict with the upstream package. Add packaging and dependency pins once the working upstream environment is established.
