# Stage Notebooks

Interactive stage-by-stage workbooks pairing architecture summaries, engineering notes, self-explanatory control panels (`Config`, `Train` where applicable, `Evaluation`), quantitative tables, and visual comparison charts. Reusable Python modules live in [`../experiment/`](../experiment/) and CLI scripts live in [`../scripts/`](../scripts/).

| Notebook | Stage | Status |
| --- | --- | --- |
| [`00_foundation_and_baselines.ipynb`](00_foundation_and_baselines.ipynb) | Stage 0: Foundation, Checkpoint Verification & Multi-Lab DROID Setup | **Verified Foundation** |
| [`01_stageA_multichunk_diagnosis.ipynb`](01_stageA_multichunk_diagnosis.ipynb) | Stage A: Multi-Chunk Benchmark (`10–40` Steps) & Zero-Shot Drift Diagnosis | **Planned** |
| [`02_stageB_contact_kinematic_state.ipynb`](02_stageB_contact_kinematic_state.ipynb) | Stage B: Kinematic Geometry & Contact-Coupling History Adapter | **Planned** |
| [`03_stageC_recurrent_unrolled_rollout.ipynb`](03_stageC_recurrent_unrolled_rollout.ipynb) | Stage C: Gated Latent Carry-Over, Unrolled Training & `Single-Chunk FT` Control | **Planned** |
| [`04_stageD_diffusion_policy_reranking.ipynb`](04_stageD_diffusion_policy_reranking.ipynb) | Stage D: Conditional `1D-UNet` Diffusion Policy & `Best-of-K` 3D Rollout Reranking | **Planned** |

Each stage notebook (`01`–`04`) starts with a compact setup import from [`../experiment/notebook_utils.py`](../experiment/notebook_utils.py) and uses safe boolean switches (`SAVE_CONFIG = False`, `RUN_TRAIN = False`, `RUN_STAGE_EVAL = False`) so `Run All` safely renders saved outcomes or planned specifications without triggering accidental GPU jobs. Zero-training stages omit unnecessary training code cells and move directly to evaluation.
