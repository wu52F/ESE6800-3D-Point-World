# Efficient PointWorld Inference

ESE 6800 course project investigating action-aware spatial point budgets and visual feature caching for a pretrained 3D world model. The planned study compares full-scene inference, uniform sampling, hard action-region sampling, and soft distance-weighted sampling, without retraining the model.

The research question is whether allocating more of a fixed point budget near a planned robot action can improve the prediction-quality versus latency tradeoff. Quality improvements, speedups, and changes in active voxel counts are hypotheses to measure.

**Status:** the pinned environment, both pretrained checkpoints, CUDA kernels, a complete synthetic forward, and the official real-data evaluator on two development clips are verified on the RTX 5090. See the [setup checklist](docs/setup.md) and [data setup and viewer review](docs/data_setup.md). Point-budget experiments remain pending.

## Start here

1. Recreate local runtime folders on the WSL compute machine:

   ```bash
   cd ~/projects/ese6800-3DPointWorld
   bash scripts/init_workspace.sh
   ```

   The helper requires Bash and creates directories only. It can be run repeatedly from any working directory.

2. Follow the [WSL setup checklist](docs/setup.md), [data and baseline procedure](docs/data_setup.md), and five-phase [experiment plan](docs/experiment_plan.md).
3. Review the [configuration conventions](configs/README.md) and [proposed experiment settings](configs/experiment.example.json) before implementation.

## Repository layout

```text
configs/                     Versioned experiment settings and frozen split manifests
  splits/                    Selected episode/clip identities for reproducibility
docs/                        Setup and experiment protocol documentation
experiment/                  Project-owned sampling, model adapters, and profiling code
scripts/                     Workspace and future execution helpers
patches/                     Versioned changes required in upstream code
tests/                       Future CPU checks and explicitly marked GPU integration tests
results/                     Selected small metrics, figures, and provenance records
  figures/
  tables/
report/                      Report source, bibliography, and selected final deliverables
PointWorld/                  Separate upstream model checkout (ignored)
PointWorld-data/             Separate upstream data worktree (ignored)
data/                        Local datasets and derived inputs (ignored)
  phase2/{raw,metadata,processed,manifests}/
  phase3/{point_pools,queries}/
outputs/                     Generated run artifacts (ignored)
  phase2/baseline/
  phase3/budgeting/
  phase4/profiling/
  phase5/visualization/
logs/phase1/ ... phase5/      Setup and execution records (ignored)
checkpoints/                 Downloaded model weights (ignored)
cache/                       Disposable dependency and model caches (ignored)
```

Keep reusable implementations in `experiment/`, entry points in `scripts/`, and generated artifacts under their phase. Use a unique run directory such as `outputs/phase4/profiling/uniform25_seed0_run01/` and save the effective configuration and run metadata alongside its outputs. Empty runtime folders are recreated by the helper rather than tracked by Git.

Promote selected small results and the settings needed to reproduce them into `results/` and `configs/`. These directories remain eligible for Git, including JSON, CSV, images, and final PDFs. See [results conventions](results/README.md).

## Upstream integration

`PointWorld/` contains the model checkout and `PointWorld-data/` its data branch worktree. Recreate or verify their pinned revisions with `python3 scripts/bootstrap_pointworld.py`. The [setup guide](docs/setup.md) documents the isolated environment, weight preparation, and verification commands.

Keep project code outside those ignored checkouts. Preserve any necessary upstream edits as reviewed patches with their base revision; see [patch conventions](patches/README.md).
