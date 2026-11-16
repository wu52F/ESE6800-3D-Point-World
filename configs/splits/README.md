# Frozen split manifests

Save the final `dev_episodes.json` and `eval_episodes.json` here after checking the upstream split and available dataset shards. No episode identities have been selected yet.

Each manifest should identify the dataset revision, original split, episode IDs, chosen clip start indices, source shard names, selection rule, and selection seed. Keep episodes disjoint between development and evaluation. Record checksums for the source metadata when available, and use dataset-relative paths.

Store downloaded indexes and intermediate manifests under `data/phase2/`. Promote only the small frozen manifests needed to reproduce the study into this directory.
