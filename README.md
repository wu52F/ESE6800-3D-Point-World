# Efficient PointWorld Inference

ESE 6800 course project studying action-aware scene-point budgets and visual-feature reuse for pretrained PointWorld, without retraining. Quality improvements and speedups are hypotheses to measure.

**Start with the [project overview notebook](docs/overview.ipynb).** It consolidates setup commands, saved verification outputs, the experiment protocol, and artifact links. It opens with recorded summaries; its executable cells only read small local JSON files and require no GPU or downloads.

The RTX 5090 setup, official development baseline, and viewer lifecycle are verified. Point-budget code passes 43 CPU checks and a five-clip GPU run using an optional mean-coalesced sparse variant. That baseline change requires review before formal evaluation; all twenty held-out episodes remain unused. See the notebook's [status and evidence](docs/overview.ipynb#status).

| Location | Purpose |
| --- | --- |
| [Overview notebook](docs/overview.ipynb) | Setup record, workflow, results collection, and phase plan |
| [Configurations](configs/) · [splits](configs/splits/) | Source/weight/package pins, experiment settings, frozen episode identities |
| [Experiment code](experiment/) · [scripts](scripts/) · [tests](tests/) | Methods, entry points, and focused validation |
| [Results](results/) · [report](report/) | Selected evidence, figures, tables, and report source |
| [Patches](patches/) | Reviewed changes required in upstream code |

`PointWorld/`, `PointWorld-data/`, environments, datasets, weights, caches, logs, and generated runs are local and ignored. `bash scripts/init_workspace.sh` recreates runtime directories. The notebook's [artifact index](docs/overview.ipynb#artifacts) documents their locations and reproducibility conventions.
