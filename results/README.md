# Selected results

The [overview notebook](../docs/overview.ipynb#artifacts) collects recorded outputs, their interpretation, and provenance conventions. Records describe their original validation scope; later records establish subsequent progress.

| Record | Scope |
| --- | --- |
| [Environment](setup/environment.json) · [model](setup/model_check.json) | CUDA kernels and strict full-model synthetic forward |
| [Subset preparation](phase2/subset_preparation.json) · [conversion](phase2/dev_conversion.json) | Data integrity, selection, and exact development WDS keys |
| [Baseline](phase2/baseline_smoke.json) · [metrics](phase2/baseline_metrics.json) | Official evaluation on two development clips |
| [Viewer regression](phase2/viewer_smoke.json) | Lifecycle tests and interactive serving/shutdown |
| [Development candidate](phase3/dev_smoke.json) | Five-clip shared-query study with optional mean-coalesced sparse convolution; baseline review pending |
| [Original repeatability](phase3/repeatability_original.json) · [coalesced repeatability](phase3/repeatability_coalesced.json) | One-clip original-path variation and exact repeated candidate outputs |
| [Figures](figures/) · [tables](tables/) | Selected experiment deliverables |

Keep full predictions, interactive exports, and temporary plots under `outputs/`, and execution logs under `logs/`. Promote compact reproducibility records here with effective settings, splits, seeds, revisions, checkpoint hashes, counts, units, and timing boundaries. Passing setup or viewer checks does not establish prediction quality or optimization gains.
