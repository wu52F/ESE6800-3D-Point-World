# DROID development subset and baseline

This setup uses the released DROID data and the unchanged PointWorld evaluator.
It establishes real-data execution before implementing point-budget experiments.

## Progress

- [x] Pin the dataset revision, package hashes, and official test manifest.
- [x] Download one flow shard and the released confidence annotations.
- [x] Restore 60 H5 files and pass upstream integrity validation for all 884 clips.
- [x] Verify 76 official test clips across 34 episodes have compatible confidence annotations.
- [x] Freeze five development episodes and twenty evaluation episodes, with no episode overlap.
- [x] Convert the five development clips to WebDataset and audit their exact identities.
- [x] Run the official evaluator on two development clips with filtered mover metrics.
- [ ] Review a real-data prediction in the interactive 3D viewer.

The twenty evaluation episodes remain frozen and have not been evaluated.
Point-budget methods, visual-feature caching, and formal quality/latency experiments
are subsequent work.

## Dataset choice and identity rules

The [dataset lock](../configs/droid_subset.lock.json) selects shard `000282` from
revision `dd9aaeec94bb14e27ab6b16b6e4aa0dbcf3ef56f`. The flow package is about
3.16 GB compressed, and the confidence package is about 1.64 GB. Restored files
occupy about 7.47 GB, in addition to the downloaded packages.

Initial RGB-D images and calibration are already in the flow H5 files. Separate
camera/depth archives are unnecessary for this conversion.

Selection intersects local valid clips with the official test manifest and the
released confidence annotations, then chooses the earliest eligible clip in each
episode. Seed 42 selects and partitions episodes into the fixed 5/20 groups.
The data filenames contain `_flows`, whereas official clip IDs omit it; both
identities are retained in the [frozen split manifests](../configs/splits/README.md).

Each conversion manifest also contains one genuine original-train clip from a
different episode because the upstream converter requires both splits. This
clip is a conversion prerequisite and is never used for training or scoring.
The development and evaluation conversion inputs are separate.

## Recreate preparation

Complete the [environment and model setup](setup.md) first. From the WSL project root:

```bash
.venv/bin/python scripts/prepare_droid_subset.py --download --restore --select --full-integrity
.venv/bin/python scripts/prepare_droid_subset.py --convert-dev
.venv/bin/python scripts/run_baseline.py
```

Downloads are pinned and verified before extraction. Restoration permits only
the expected regular files and preserves conflicting local content. Selection
refuses to replace different frozen manifests. `--full-integrity` uses the
upstream default validator, including its episode-complete shortcuts.

The converter uses exact selected input indexes so that unused official test
clips cannot become training clips through a newly generated random split.
The released confidence H5 is linked into the development WDS test directory.

Data and generated files live under:

```text
data/phase2/raw/packages/        Pinned downloaded packages and index
data/phase2/raw/restored/        Restored flow H5 and confidence H5 files
data/phase2/manifests/           Integrity results and conversion input indexes
data/phase2/processed/wds_dev/   Five development clips plus the train prerequisite
logs/phase2/                    Preparation and conversion evidence
outputs/phase2/baseline/        Unique evaluator runs, console logs, and metrics
```

The baseline uses batch size 1, two batches, zero workers, eager inference, and
the required released confidence masks. It preserves the checkpoint's input
limits and model settings. The [saved smoke result](../results/phase2/baseline_smoke.json)
records the actual counts and metric; it is not a formal comparison of methods.

## Interactive review on the WSL compute machine

Run this in a normal interactive WSL terminal:

```bash
cd ~/projects/ese6800-3DPointWorld
.venv/bin/python scripts/run_baseline.py --visualize
```

When the terminal reports that the viewer is ready, open `http://localhost:8080`
in the Windows browser. Inspect the scene geometry, robot
trajectory, predicted motion, and ground-truth motion. Keep the terminal open;
press Enter or type `q` there when finished. This runner shows one sample, so
either closes the viewer and proceeds to the two-batch metric evaluation;
`q` exits visualization, not the whole evaluation. Use `--viewer-port 8081` if
port 8080 is occupied.

This review is the remaining Phase 2 checkpoint before implementing the sampling
methods. No claim about action-aware sampling quality follows from this baseline.

### Viewer shutdown and dependency warnings

The runner uses [eval_pointworld.py](../scripts/eval_pointworld.py) to make
Viser 1.0.10 shutdown safe when called more than once. PointWorld explicitly
closes the viewer, then Python exit handlers stop it again. Without the adapter,
those later calls can print `RuntimeError: Event loop is closed` after metrics
have already been saved. The adapter preserves the first cleanup operation and
skips duplicate calls for the same event loop. It leaves the upstream checkout,
installed packages, inference, and metric calculation unchanged. Its hash is
recorded in each new `run.json`. Run through `scripts/run_baseline.py` to use it.

The [viewer smoke result](../results/phase2/viewer_smoke.json) records the
2026-11-17 validation: three CPU lifecycle tests passed; the GPU viewer served
HTTP 200, closed after Enter, and completed two sequences / 22 frames with no
shutdown traceback. This verifies operation; prediction quality still needs
human review.

Two benign warnings remain visible with the pinned environment:

- Pydantic's `UnsupportedFieldAttributeWarning` for `repr=False` and `frozen=True`
  comes from W&B's optional GraphQL ID definitions. Those metadata attributes are
  ignored; W&B logging is disabled in this runner.
- WebDataset's `.with_length()` notice explains that the declared loader length
  does not truncate iteration. PointWorld separately enforces `eval_num_batches`,
  and this runner checks the actual scored batch, sequence, and frame counts.

Neither warning requires a dependency change for this baseline. They are not
suppressed, so unexpected warnings remain visible too.

## Metric interpretation

`filtered_l2_moved/mean` is measured in meters using the fixed released expert
voxel mask, valid supervision, and moving-point mask. The upstream
`confidence_thres=0.8` argument separately controls a confidence keep fraction
for its uncertainty metrics; it is not a probability cutoff of 0.8.
Shared-query experiments should keep scoring masks identical across methods.
