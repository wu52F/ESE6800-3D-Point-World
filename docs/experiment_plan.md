# Experiment plan

Study how inference-time scene-point allocation and image-feature reuse affect
the latency, memory use, and prediction quality of pretrained PointWorld.
The project does not require retraining. Better contact-region predictions,
fewer active voxels, and faster inference are hypotheses to measure.

This is a planned workflow, not a record of completed experiments. Numerical
settings are provisional until checked against the selected upstream revision,
checkpoint, and dataset. Record final choices in `configs/` before evaluation.

## Phase 1: Environment and model setup

See the [setup checklist and commands](setup.md) for completed steps and pending prerequisites.

- Keep upstream inference code in `PointWorld/` and its data tooling worktree in
  `PointWorld-data/`. Record exact revisions and preserve any required changes
  as reviewed files in `patches/`.
- Create a separate environment. Verify the installed GPU, driver, PyTorch,
  CUDA, and sparse-operator compatibility before selecting dependency versions.
- Obtain the intended `small-droid` checkpoint and associated normalization
  metadata; record their provenance and checksums. Confirm visual-encoder access.
- Acceptance: required imports and a representative GPU forward pass succeed;
  save versions, commands, and observed memory use in `logs/phase1/`.

## Phase 2: Data subset and official baseline

The [data setup and review checklist](data_setup.md) records completed preparation
and a two-clip development baseline. Interactive 3D review remains pending.

- Inspect official split and confidence metadata before choosing downloads.
  Keep original assets, metadata, converted data, and local manifests under
  `data/phase2/`; verify sample identities through conversion.
- Tentatively reserve five development episodes and twenty evaluation episodes
  from the official test split, without overlap. Freeze episode IDs and the
  clip-selection rule in `configs/splits/`; document any size adjustment.
- Run the upstream evaluation on a small subset before adding custom sampling.
  Confirm finite outputs, coordinate units, masks, and a readable 3D rendering.
- Acceptance: reproduce an official baseline with recorded inputs and commands.
  Store baseline artifacts in `outputs/phase2/baseline/` and execution records in
  `logs/phase2/`. Successful execution alone does not establish model quality.

## Phase 3: Point allocation and feature reuse

- Implement project code in `experiment/`. Define the initial point pool using
  only the initial observation, finite coordinates, and permitted workspace
  bounds. Audit upstream transforms for access to future scene ground truth.
- Assign stable point IDs. Select one shared query set per clip using initial
  geometry and known candidate actions, and retain it in every model input.
  Cache point pools and query identities under `data/phase3/`.
- Start with a provisional 256 queries: 192 near the action trajectory and
  64 farther away, with a fixed seed. Specify deterministic shortage handling.
  Do not silently exceed a point budget when mandatory queries cannot fit.
- Compare Full, Uniform, Action-Hard, and Action-SoftExp at proposed scene-point
  budgets of 100%, 50%, and 25%. Apply each sampler to non-query context points;
  keep action inputs consistent and report actual retained counts.
- Choose hard-region and soft-decay parameters on development episodes only.
  Keep future validity, confidence, and movement labels exclusively for scoring.
- Cache only image features verified to be action independent. Key reuse by the
  observation and relevant encoder/preprocessing settings; invalidate on change.
- Acceptance: budgets, unique IDs, query retention, reproducibility, and cached
  versus uncached outputs pass focused checks. Save examples in
  `outputs/phase3/budgeting/` before freezing the evaluation configuration.

## Phase 4: Evaluation and systems profiling

- Score the same queries and masks for every method, including a No-Motion
  reference. The pinned model predicts ten future steps. Reuse the released
  expert-confidence mask with valid moving targets for paired comparisons.
  Upstream `confidence_thres=0.8` is a keep fraction for its uncertainty metrics,
  not a fixed probability cutoff; avoid method-dependent masks in shared-query scoring.
- Report mover L2 mean and final-step error in centimeters, paired differences
  from Full, eligible-query counts, and episodes with no eligible movers.
  Define temporal and episode aggregation explicitly; do not treat missing
  eligible points as zero error.
- Measure sampling, visual encoding/feature construction, and 3D backbone stages.
  Separate GPU-stage timing from synchronized wall-clock observation-to-prediction
  timing, stating whether loading, transfers, and preprocessing are included.
- Begin with five warmups and thirty measured repetitions; report median and
  P95 latency. Record allocated/reserved peak memory, actual scene-point counts,
  active voxels, and attention-window counts where verified instrumentation permits.
- For a proposed four candidate actions sharing one observation, compare cached
  and uncached execution with identical inputs. Include the initial cache fill
  in the candidate-group total and verify numerical agreement.
- Acceptance: configurations, revisions, seeds, raw timing samples, and masks
  accompany each run in `outputs/phase4/profiling/` and `logs/phase4/`.

## Phase 5: Figures, demonstration, and report

- Produce quality-versus-latency plots, a stage-timing and memory breakdown,
  and matched-view 3D comparisons of Full, Uniform, and action-aware sampling.
  Include failure cases and measured uncertainty where available.
- Keep rendering intermediates in `outputs/phase5/visualization/`; promote small
  final figures and tables to `results/figures/` and `results/tables/`.
- Write report source in `report/`. Distinguish observed results from mechanism
  hypotheses and discuss subset size, hardware dependence, and distant contacts.
- Acceptance: every reported result identifies its frozen configuration, split,
  source revisions, and generating run. Claims follow the measurements even when
  an optimization does not improve prediction quality or speed.
