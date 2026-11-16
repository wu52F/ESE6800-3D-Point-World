# Selected results

This directory is versioned and currently contains no measured results. Save compact, reviewed artifacts here when experiments are complete:

- `tables/`: per-episode metrics, aggregates, and profiling summaries in CSV or JSON.
- `figures/`: selected plots and rendered comparisons used in the report.
- A run manifest linking each published artifact to its effective configuration, split manifests, random seeds, project commit, upstream commits, checkpoint checksum, and environment record.

Keep full predictions, interactive exports, videos, and temporary plots under `outputs/`. Keep execution logs under `logs/`. Copy the small records needed to reproduce a reported result into this directory before relying on it in the report.

Include sample counts, skipped clips, actual scene/robot point counts, timing boundaries, cache state, and measurement units. Report unsuccessful or inconclusive comparisons as such; the planned gains are not acceptance requirements for an experiment.
