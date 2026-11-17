# Configuration conventions

The [overview notebook](../docs/overview.ipynb) explains setup, experiment choices, and recorded evidence. [`experiment.example.json`](experiment.example.json) is a planning template, not an executable upstream configuration or a frozen final protocol.

[`phase3_dev.json`](phase3_dev.json) contains the provisional settings consumed by [`run_budget_dev.py`](../scripts/run_budget_dev.py) for the five development episodes. These settings are not yet frozen for held-out evaluation.

Source revisions are pinned in [`upstream.lock.json`](upstream.lock.json), checkpoint provenance in [`checkpoints.lock.json`](checkpoints.lock.json), and the tested package snapshot in [`requirements-resolved-cu128.txt`](requirements-resolved-cu128.txt). Dataset packages are pinned in [`droid_subset.lock.json`](droid_subset.lock.json); episode identities are in [`splits/`](splits/README.md).

Paths are relative to the project root. Store shareable settings as named JSON or YAML files here. Use `*.local.json`, `*.local.yaml`, or `*.local.yml` for machine-specific overrides; these are ignored. Keep credentials in the environment.

Keep split identities fixed during development. Tune parameters only on development episodes, freeze the chosen configuration before final evaluation, and record seeds and source revisions with every run. The notebook documents shared-query and budget conventions.
