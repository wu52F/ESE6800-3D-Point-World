# Validation

Run the CPU regression suite with the pinned environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Tests cover exact budgets, query retention, shortages, deterministic selection,
initial-only model inputs, metric units and empty masks, cache invalidation,
geometry accounting and viewer cleanup. Viewer tests require loopback socket
access and inspect child-process stderr because `atexit` errors can return zero.
The initial-pipeline integration test also uses the pinned upstream checkout.

GPU checks need local checkpoints and development data. Their commands and
recorded evidence are collected in the [overview notebook](../docs/overview.ipynb).
