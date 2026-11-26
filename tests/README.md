# Validation

Run the CPU regression suite with the pinned environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Tests cover query retention, stratified sampling shortages, deterministic selection,
leak-free initial-only model inputs, metric units and empty masks, `DINOv3` feature
cache invalidation, sparse-convolution coalescing, geometry accounting, and viewer
cleanup. Viewer tests inspect child-process stderr because `atexit` errors can still
exit with code zero.

GPU checks need local checkpoints and restored DROID shards. Their commands and
recorded evidence are collected in the [overview notebook](../docs/overview.ipynb).
