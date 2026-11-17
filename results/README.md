# Selected results

This directory is versioned. The [environment verification](setup/environment.json) records CUDA kernel checks and initial checkpoint integrity. The later [model verification](setup/model_check.json) records strict pretrained loading and a full synthetic forward. The [development baseline](phase2/baseline_smoke.json) and [upstream metrics](phase2/baseline_metrics.json) record successful evaluation on two real clips; formal prediction-quality and performance experiments remain pending. Save compact, reviewed experiment artifacts here as they become available:

- `tables/`: per-episode metrics, aggregates, and profiling summaries in CSV or JSON.
- `figures/`: selected plots and rendered comparisons used in the report.
- A run manifest linking each published artifact to its effective configuration, split manifests, random seeds, project commit, upstream commits, checkpoint checksum, and environment record.

Keep full predictions, interactive exports, videos, and temporary plots under `outputs/`. Keep execution logs under `logs/`. Copy the small records needed to reproduce a reported result into this directory before relying on it in the report.

Include sample counts, skipped clips, actual scene/robot point counts, timing boundaries, cache state, and measurement units. Report unsuccessful or inconclusive comparisons as such; the planned gains are not acceptance requirements for an experiment.
