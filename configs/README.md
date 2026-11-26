# Configuration conventions

The [overview notebook](../docs/overview.ipynb) explains setup, architectural design choices, scientific controls, and evaluation protocols.

Source revisions are pinned in [`upstream.lock.json`](upstream.lock.json), checkpoint provenance in [`checkpoints.lock.json`](checkpoints.lock.json), and the tested package snapshot in [`requirements-resolved-cu128.txt`](requirements-resolved-cu128.txt). The single-shard smoke lock is in [`droid_subset.lock.json`](droid_subset.lock.json), and the expanded 8-shard multi-lab dataset (`483` episodes across all 13 DROID robotics labs) is pinned with SHA-256 digests in [`multichunk_dataset.lock.json`](multichunk_dataset.lock.json). Episode split identities live under [`splits/`](splits/README.md).

Paths are relative to the project root. Store shareable stage configurations (`stageA_multichunk.json` through `stageD_reranker.json`) as named JSON files here. Use `*.local.json`, `*.local.yaml`, or `*.local.yml` for machine-specific overrides; these are git-ignored.

Keep episode split identities strictly disjoint between training (`pure-train` episodes with zero official test clips), development tuning, and held-out official test evaluation (`expert_confidence-seed=42.h5` verified). Record random seeds and source revisions with every run.
