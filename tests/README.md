# Validation plan

Add tests alongside the implementations they validate. Current setup checks live in `scripts/check_environment.py`, `scripts/check_model.py`, and `scripts/run_baseline.py`; their evidence is linked from the setup guides.

Run the CPU viewer shutdown regression checks with the pinned environment:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_viewer_shutdown.py' -v
```

These tests require loopback socket access, but no GPU, checkpoint, or dataset.
They start real Viser servers in child processes and inspect stderr as well as
exit status: Python's `atexit` exceptions alone do not cause a nonzero exit code.
They cover repeated explicit cleanup, process-exit cleanup, separate servers,
and propagation of underlying stop failures. The real interactive GPU check is
`scripts/run_baseline.py --visualize`; press Enter after the viewer opens and
verify that metrics finish without a shutdown traceback.

Prioritize CPU checks for deterministic sampling, unique selected point IDs, exact feasible budgets, mandatory query retention, empty strata, insufficient pools, and rejection of future labels from input selection. Metric tests should check shared-query alignment, units, and clips with no valid moving queries.

Keep GPU integration checks separate: verify upstream loading, real forward execution, cached versus uncached numerical agreement, and cache invalidation when the observation changes. Document their environment and fixture requirements so they are not mistaken for lightweight CPU checks.
