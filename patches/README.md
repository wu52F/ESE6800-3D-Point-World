# Upstream patches

Store any required changes to the separate upstream checkouts here as small reviewed `.patch` files. This directory starts with no patches.

For every patch, record its purpose, target checkout, exact base commit, application order, and validation commands. Keep new experiment logic in `experiment/` where possible; use patches for the integration points that must change upstream. The [overview notebook](../docs/overview.ipynb#artifacts) documents source and artifact conventions.

Before committing a patch, inspect it for machine-specific paths, credentials, generated files, and unrelated changes. Record the applied patch list and upstream revisions with each experiment so that ignored checkout changes do not become the only copy of an implementation.
