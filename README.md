# Long-Horizon 3D World Modeling & Policy Reranking with PointWorld

Research repository investigating **multi-chunk autoregressive 3D point-flow rollout (`10–40` steps)**, **3D articulated robot simulator comparisons**, and **goal-conditioned `Best-of-K` Diffusion Policy planning** on top of pretrained [**PointWorld**](https://github.com/NVlabs/PointWorld).

**Start with the [project overview notebook](docs/overview.ipynb).** It presents the system comparison and module topology diagrams, explains the root causes of open-loop autoregressive rollout drift in quasi-static manipulation, details the de-confounded scientific controls, links to stage-by-stage workbooks under [`notebooks/`](notebooks/), and showcases [3D simulator videos & interactive HTML](results/visuals/interactive_3d_simulator.html). All notebook display cells rely solely on the Python standard library to inspect saved records under [`configs/`](configs/) and [`results/`](results/).

## Project Structure

| Location | Purpose |
| --- | --- |
| [Overview notebook](docs/overview.ipynb) | System topology, physical problem formulation, scientific controls, and stage roadmap |
| [Stage notebooks](notebooks/) | Interactive per-stage guides, configuration/training/evaluation panels, and outcome tables (`00`–`04`) |
| [Experiment code](experiment/) · [scripts](scripts/) · [tests](tests/) | Python modules, dataset & training CLI runners, topology plotting tools, and unit tests |
| [Configurations](configs/) · [splits](configs/splits/) | Pinned upstream revisions, checkpoint hashes, 8-shard multi-lab DROID lock, and episode-disjoint splits |
| [Results](results/) · [report](report/) | Promoted JSON summaries, figures, tables, and technical writeup assets |
| [Patches](patches/) | Reviewed patches if upstream checkout edits are ever required |

## Local Runtime Directories

`PointWorld/`, `PointWorld-data/`, `.venv/`, `checkpoints/`, `data/`, `outputs/`, `logs/`, and `cache/` are local and git-ignored. Run `bash scripts/init_workspace.sh` to create empty runtime directories, and follow [Setup](docs/overview.ipynb#setup) in the overview notebook to populate upstream checkouts, verified weights, and multi-lab DROID data shards.
