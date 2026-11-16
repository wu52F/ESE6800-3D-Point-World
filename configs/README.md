# Configuration conventions

[`experiment.example.json`](experiment.example.json) records proposed study settings. It is a planning template, not an upstream PointWorld configuration or an executable experiment runner. Verify the model horizon, dataset fields, coordinate conventions, and dependency revisions during setup.

Paths are relative to the project root. Store shareable settings as named JSON or YAML files here. Use `*.local.json`, `*.local.yaml`, or `*.local.yml` for machine-specific overrides; these are ignored. Keep credentials in the environment.

Freeze development and evaluation episode/clip identities in [`splits/`](splits/README.md) once data availability is verified. Tune sampling parameters on the development subset, then save the chosen settings before final evaluation. Record random seeds and upstream revisions with every run.

The proposed 256-point shared query set counts toward the total scene-point budget. Keep query selection identical across compared methods for each clip. Redistribute a query stratum's shortfall to the other stratum without replacement. If the available point pool or nominal budget cannot contain the complete query set, skip and report that case rather than silently changing the budget.
