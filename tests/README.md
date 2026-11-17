# Validation plan

Add tests alongside the implementations they validate. There are no unit tests in this directory yet. Current setup checks live in `scripts/check_environment.py`, `scripts/check_model.py`, and `scripts/run_baseline.py`; their evidence is linked from the setup guides.

Prioritize CPU checks for deterministic sampling, unique selected point IDs, exact feasible budgets, mandatory query retention, empty strata, insufficient pools, and rejection of future labels from input selection. Metric tests should check shared-query alignment, units, and clips with no valid moving queries.

Keep GPU integration checks separate: verify upstream loading, real forward execution, cached versus uncached numerical agreement, and cache invalidation when the observation changes. Document their environment and fixture requirements so they are not mistaken for lightweight CPU checks.
