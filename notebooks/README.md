# Stage Notebooks

Interactive stage-by-stage workbooks pairing architecture summaries, engineering notes, self-explanatory control panels (`Config`, `Train` where applicable, `Evaluation`), quantitative tables, and visual comparison charts. Reusable Python modules live in [`../experiment/`](../experiment/) and CLI scripts live in [`../scripts/`](../scripts/).

| Notebook | Stage | Status |
| --- | --- | --- |
| [`00_foundation_and_baselines.ipynb`](00_foundation_and_baselines.ipynb) | Stage 0: Foundation, Checkpoint Verification & Multi-Lab DROID Setup | **Verified Foundation** |
| [`01_stageA_multichunk_diagnosis.ipynb`](01_stageA_multichunk_diagnosis.ipynb) | Stage A: Multi-Chunk Benchmark (`10–40` Steps) & Zero-Shot Drift Diagnosis | **Completed** (`n=32` across 8 labs: `5.29 -> 7.37 cm` Mover L2, `1.16 -> 3.64 cm` Workspace Chamfer vs. `1.02 cm` Oracle; `cos(v_{10m}, dX) = -0.186`) |
| [`02_stageB_contact_kinematic_state.ipynb`](02_stageB_contact_kinematic_state.ipynb) | Stage B: Kinematic Geometry & Contact-Coupling History Adapter | **Completed** (`n=32`, frozen `PTv3`: `Workspace Chamfer 3.52 -> 2.17 cm`, `Static Drift 5.67 -> 1.37 cm`, `True Mover @40 12.04 cm` vs. `Naive Vel 12.19 cm`) |
| [`03_stageC_recurrent_unrolled_rollout.ipynb`](03_stageC_recurrent_unrolled_rollout.ipynb) | Stage C: Gated Latent Carry-Over, `Single-Chunk FT` Control & `Object-Slot SE(3)` Ablation | **Completed** (`n=32`: Champion `C-v1` `4.20->5.96->7.76->11.91 cm` vs. `Single-Chunk FT 8.37/12.35`, `Stage B 7.93/12.23`, `Stage A 8.45/12.52 cm`; matches `FreshCam Cum Ref* 7.81* @30`; includes `C-v2 Object-Slot SE(3)` study `7.83/12.17 cm`) |
| [`04_stageD_diffusion_policy_reranking.ipynb`](04_stageD_diffusion_policy_reranking.ipynb) | Stage D: Conditional `1D-UNet` Diffusion Policy & `Best-of-K` 3D Rollout Reranking | **Planned** |

Each stage notebook (`01`–`04`) starts with a compact setup import from [`../experiment/notebook_utils.py`](../experiment/notebook_utils.py) and uses safe boolean switches (`SAVE_CONFIG = False`, `RUN_TRAIN = False`, `RUN_STAGE_EVAL = False`) so `Run All` safely renders saved outcomes or planned specifications without triggering accidental GPU jobs. Zero-training stages omit unnecessary training code cells and move directly to evaluation.
