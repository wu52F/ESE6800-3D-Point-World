# Selected results

The [overview notebook](../docs/overview.ipynb#artifacts) and [stage notebooks](../notebooks/) index all promoted evidence. Records describe their exact validation scope and hardware environment.

| Record | Scope |
| --- | --- |
| [Environment](setup/environment.json) · [model](setup/model_check.json) | RTX 5090 CUDA kernels and strict full-model synthetic forward |
| [Subset preparation](phase2/subset_preparation.json) · [conversion](phase2/dev_conversion.json) | DROID `shard-000282` integrity, disjoint 5-dev / 20-eval splits, and dev WDS keys |
| [Baseline](phase2/baseline_smoke.json) · [metrics](phase2/baseline_metrics.json) | Official PointWorld evaluation on two development clips |
| [Viewer regression](phase2/viewer_smoke.json) | Viser lifecycle tests and interactive serving/shutdown check |
| [Development candidate](phase3/dev_smoke.json) | Five-clip heuristic drop baselines with mean-coalesced sparse convolution |
| [Original repeatability](phase3/repeatability_original.json) · [coalesced repeatability](phase3/repeatability_coalesced.json) | One-clip original-path hash race diagnosis vs. deterministic coalesced outputs |
| [Roofline diagnosis](phase3/roofline_diagnosis.json) | RTX 5090 stage/operator timing breakdown, $K$-action batching scaling, and mover distance stats |
| [Stage A factorization](stageA/factorization_dev.json) | 5-clip numerical equivalence (`1.07e-5 m` FP32 mean diff, `+0.0006 cm` BF16 L2 delta) and $K \in \{1, 4, 8, 16\}$ profiling (`8.56x` speedup at $K=16$) |
| [Figures](figures/) · [tables](tables/) | Selected experiment plots and summary tables |

Keep heavy prediction arrays, intermediate renders, and raw logs under `outputs/` and `logs/`. Promote compact, traceable JSON summaries (with seeds, revisions, hashes, and explicit timing boundaries) into `results/`.
