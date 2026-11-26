# Stage Notebooks

Interactive stage-by-stage workbooks pairing method summaries, post-implementation engineering notes, self-explanatory control panels (`Config`, `Train` where applicable, `Evaluation`), quantitative tables, and visual comparison charts. Reusable Python modules live in [`../experiment/`](../experiment/) and CLI scripts live in [`../scripts/`](../scripts/).

| Notebook | Stage | Status |
| --- | --- | --- |
| [`00_foundation_and_baselines.ipynb`](00_foundation_and_baselines.ipynb) | Stage 0: Foundation, Baselines & Roofline | **Verified** |
| [`01_stageA_system_factorization.ipynb`](01_stageA_system_factorization.ipynb) | Stage A: Observation–Action Factorization & $K$-Batching | **Completed** (`8.56x` at $K=16$, `+0.0006 cm` L2 delta) |
| [`02_stageB_multires_merging.ipynb`](02_stageB_multires_merging.ipynb) | Stage B: Zero-Shot Multi-Resolution Super-Token Merging | **Completed** (`4.51–4.77 cm`, `9.40x–9.87x` at $K=16$) |
| [`03_stageC_learnable_router.ipynb`](03_stageC_learnable_router.ipynb) | Stage C: Learnable Salience Router $g_\phi$ + DINO Affinity | **Completed** (`4.557 cm` @ 4 cm / `4.510 cm` @ 3 cm, `66.4%` recall, `8.42x` at $K=16$) |
| [`04_stageD_distillation_and_eval.ipynb`](04_stageD_distillation_and_eval.ipynb) | Stage D: Mixed-Res Self-Distillation & 20-Ep Eval | **Completed** (`4.021 cm` @ 6 cm / `3.992 cm` @ 3 cm on 20 held-out eps vs. `4.049 cm` Full, `32.8%` tokens, `0.00 ms` adapter overhead) |

Each stage notebook (`01`–`04`) starts with a compact 6-line setup import from [`../experiment/notebook_utils.py`](../experiment/notebook_utils.py) and uses safe boolean switches (`SAVE_CONFIG = False`, `RUN_TRAIN = False`, `RUN_STAGE_EVAL = False`) so `Run All` safely renders saved outcomes without triggering accidental training or GPU runs. Zero-training stages omit unnecessary training code cells and move directly to evaluation.
