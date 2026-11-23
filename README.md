# Efficient PointWorld Inference

Research repository studying inference-time optimization for pretrained [**PointWorld**](https://github.com/NVlabs/PointWorld) without degrading manipulation contact dynamics.

**Start with the [project overview notebook](docs/overview.ipynb).** It presents the system comparison and module topology diagrams, summarizes verified baselines and hardware roofline findings, and links to stage-by-stage execution notebooks under [`notebooks/`](notebooks/). All notebook code cells are read-only and rely solely on the Python standard library to display saved records from [`configs/`](configs/) and [`results/`](results/).

## Project Structure

| Location | Purpose |
| --- | --- |
| [Overview notebook](docs/overview.ipynb) | System topology, verified evidence summary, and stage navigation hub |
| [Stage notebooks](notebooks/) | Detailed per-stage guides, implementation checklists, and outcome tables (`00`–`04`) |
| [Experiment code](experiment/) · [scripts](scripts/) · [tests](tests/) | Core Python modules, CLI runners, plotting tools, and validation tests |
| [Configurations](configs/) · [splits](configs/splits/) | Pinned upstream revisions, checkpoint hashes, DROID subset lock, and disjoint episode splits |
| [Results](results/) · [report](report/) | Promoted JSON summaries, figures, tables, and technical writeup assets |
| [Patches](patches/) | Reviewed patches if upstream checkout edits are ever required |

## Local Runtime Directories

`PointWorld/`, `PointWorld-data/`, `.venv/`, `checkpoints/`, `data/`, `outputs/`, `logs/`, and `cache/` are local and git-ignored. Run `bash scripts/init_workspace.sh` to recreate empty runtime directories, and follow [Setup](docs/overview.ipynb#setup) in the overview notebook to populate upstream checkouts and verified weights.
