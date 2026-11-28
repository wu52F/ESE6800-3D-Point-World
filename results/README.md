# Selected results

The [overview notebook](../docs/overview.ipynb#artifacts) and [stage notebooks](../notebooks/) index all promoted evidence. Records describe their exact validation scope and hardware environment.

| Record | Scope |
| --- | --- |
| [Environment](setup/environment.json) · [model](setup/model_check.json) | RTX 5090 CUDA kernels and strict full-model synthetic forward |
| [Subset preparation](phase2/subset_preparation.json) · [conversion](phase2/dev_conversion.json) | Initial `shard-000282` integrity and WebDataset conversion verification |
| [Baseline](phase2/baseline_smoke.json) · [metrics](phase2/baseline_metrics.json) | Official single-chunk PointWorld evaluation on two development clips |
| [Viewer regression](phase2/viewer_smoke.json) | Viser lifecycle tests and interactive serving/shutdown check |
| [Original repeatability](phase3/repeatability_original.json) · [coalesced repeatability](phase3/repeatability_coalesced.json) | One-clip original-path hash race diagnosis vs. deterministic coalesced outputs |
| [Stage A dev](stageA/multichunk_dev.json) · [Stage A diagnosis](stageA/multichunk_diagnosis.json) | 8-dev / 32-eval unseen multi-lab 4-chunk (`10–40` steps) benchmark, `strict_official` subsets, and quasi-static velocity cosine audit |
| [Stage B train](stageB/train_summary.json) · [Stage B dev](stageB/contact_kinematic_dev.json) · [Stage B eval](stageB/contact_kinematic_eval.json) | Frozen-`PTv3` Stage B training (`171` `pure_train` chains across 13 labs) & `10–40` step ablation benchmark (`SVD+Contact`, `ContactOnly`, `NaiveVelocity`, `SVDOnly`) |
| [Stage C train](stageC/train_summary.json) · [Stage C dev](stageC/recurrent_rollout_dev.json) · [Stage C eval](stageC/recurrent_rollout_eval.json) · [Stage C-v1 archive](stageC/pointwise_gru_v1_eval.json) | `Stage C-v1` Champion (`518k` vs `521k` Control, `0.50%` diff) + `Stage C-v2 Object-Slot SE(3)` study (`790k`, `0.0009%` diff) + `FreshCam Cumulative Ref*` ceiling across `10–40` steps (`n=32`) |
| [Stage D train](stageD/train_summary.json) · [Stage D dev](stageD/policy_reranking_dev.json) · [Stage D eval](stageD/policy_reranking_eval.json) · [Closed-Loop eval](stageD/closed_loop_comparison.json) | Stage D Policies + 9-row goal-conditioned open-loop benchmark + fair Original PW vs Ours closed-loop Setup A & B comparisons (`n=32` + 95% CIs) |
| [Figures](figures/) · [visuals](visuals/) · [tables](tables/) | Experiment plots (`stageA`–`stageD`, `closed_loop_system_comparison.png`, `pointworld_style_sceneflow_trails.png`), dual-camera showcase videos (`dualcam_*.mp4`), 3D URDF renders (`sim3d_*`), and `interactive_3d_simulator.html` |

Keep heavy prediction arrays, intermediate renders, and raw logs under `outputs/` and `logs/`. Promote compact, traceable JSON summaries (with seeds, revisions, hashes, and evaluation metrics) into `results/`.
