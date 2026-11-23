# Stage Notebooks

Stage-by-stage guidelines, implementation checklists, CLI commands, and recorded outcomes. Keep reusable Python modules in [`../experiment/`](../experiment/) and CLI scripts in [`../scripts/`](../scripts/).

| Notebook | Stage | Scope |
| --- | --- | --- |
| [`00_foundation_and_baselines.ipynb`](00_foundation_and_baselines.ipynb) | Foundation & Baselines | Verified RTX 5090 setup, frozen 5-dev / 20-eval split, official baseline, `--coalesce-sparse` determinism, heuristic drop baselines, and hardware roofline diagnosis |
| [`01_stageA_system_factorization.ipynb`](01_stageA_system_factorization.ipynb) | Stage A | Observation–action algebraic factorization ($O(1)$ visual cache), BF16 mixed precision, and batched $K$-action rollout |
| [`02_stageB_multires_merging.ipynb`](02_stageB_multires_merging.ipynb) | Stage B | Zero-shot multi-resolution Super-Token background merging (eliminating blind vacuum holes) + unpooling |
| [`03_stageC_learnable_router.ipynb`](03_stageC_learnable_router.ipynb) | Stage C | Lightweight learnable salience router $g_\phi$ on $\mathbf{h}_i$ + 1-hop DINOv3 cosine affinity propagation across rigid objects and tools |
| [`04_stageD_distillation_and_eval.ipynb`](04_stageD_distillation_and_eval.ipynb) | Stage D | Teacher–student mixed-resolution PTv3 self-distillation, progressive ablation comparison, final 20-episode evaluation, and 3D visualizations |

All notebook code cells read compact JSON records from [`../configs/`](../configs/) and [`../results/`](../results/) using the Python standard library only.
