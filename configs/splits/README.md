# Frozen split manifests

[`dev_episodes.json`](dev_episodes.json) freezes five development episodes, and [`eval_episodes.json`](eval_episodes.json) freezes twenty separate evaluation episodes. Each contains one eligible official-test clip per episode with released confidence coverage. Selection uses seed 42 and the pinned DROID shard described in the [overview notebook](../../docs/overview.ipynb#data-baseline).

The two `droid_*_conversion_manifest.json` files preserve original clip split assignments and the exact `_flows` keys consumed by the upstream converter. Each includes one genuine original-train clip from an unselected episode to satisfy conversion; no training is performed. Only the development WDS has been converted and used for the baseline smoke test.

Keep these manifests fixed during method development. Record the dataset revision, original split, episode IDs, clip start indices, source shard names, selection rule, seed, and source-metadata checksums when creating any future split. Use project-relative paths and preserve episode separation.

Store downloaded indexes and intermediate manifests under `data/phase2/`. Promote only the small frozen manifests needed to reproduce the study into this directory.
