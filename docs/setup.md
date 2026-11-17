# WSL compute-machine setup

Use the RTX 5090 WSL machine for these commands. The environment lives in the
project's `.venv`; downloads and caches stay under the project root.

## Setup checklist

- [x] Create the workspace directories and standalone course repository.
- [x] Clone and pin the PointWorld model checkout, data worktree, and DINOv3 submodule.
- [x] Verify the NVIDIA GPU and create a separate Python 3.10 environment.
- [x] Install the CUDA 12.8 PyTorch stack and pinned PointWorld dependencies.
- [x] Verify the downloaded public `small-droid` checkpoint against its published SHA-256.
- [x] Pass actual CUDA kernel and upstream-import checks.
- [x] Obtain the native DINOv3 ViT-L/16 checkpoint through Meta's access process.
- [x] Load the complete pretrained model and run a synthetic full forward pass.
- [x] Prepare a verified dataset subset and run the official evaluator on two development clips.
- [ ] Review the interactive 3D prediction using the [data setup guide](data_setup.md).

The source revisions are recorded in [upstream.lock.json](../configs/upstream.lock.json).
Checkpoint provenance and expected locations are recorded in
[checkpoints.lock.json](../configs/checkpoints.lock.json).

Verified on 2026-11-15 with an RTX 5090 Laptop GPU (compute capability 12.0,
24463 MiB), Python 3.10.22, and the package versions below. FP32/FP16 sparse
convolution and FP16/BF16 variable-length attention passed numerical comparisons.
These are small kernel checks. A subsequent [full-model check](../results/setup/model_check.json)
loaded all 858 PointWorld state entries strictly and confirmed that all 368 native
DINO state entries match the released model. Its synthetic input used 256 scene
points, 32 robot points, and two RGB-D views; all output tensors were finite across
the initial frame and ten future steps. This validates execution, not prediction
quality. The subsequent [development baseline](data_setup.md) verifies the real-data pipeline on two clips.
The portable [verification record](../results/setup/environment.json) preserves
the measured checks and the public checkpoint checksum.

## Recreate the independent setup

Prerequisites: Linux x86_64 / WSL, Git, Bash, Python 3, `uv`, internet access, and
a working NVIDIA driver. These commands do not install or change system drivers.

```bash
cd ~/projects/ese6800-3DPointWorld
bash scripts/init_workspace.sh
python3 scripts/bootstrap_pointworld.py
bash scripts/setup_environment.sh
.venv/bin/python scripts/prepare_checkpoints.py --download-pointworld
.venv/bin/python scripts/check_environment.py
# After the native DINO checkpoint is present:
.venv/bin/python scripts/check_model.py
```

The source helper checks the locked commits and refuses to replace a modified or
mismatched checkout. The checkpoint helper verifies the public weight's size and
SHA-256 before making a relative link into the upstream checkout. An existing
valid checkpoint can be checked and linked offline by omitting `--download-pointworld`.

The GPU check records actual forward kernels for torch, scatter, sparse
convolutions, and FP16/BF16 FlashAttention. It also checks upstream imports.
It does not load the full model or validate dataset prediction quality. Run it
where the WSL GPU is accessible; a restricted process may report CUDA unavailable
even when `nvidia-smi` succeeds in the normal terminal.

Local evidence is saved in `logs/phase1/environment_check.json`,
`logs/phase1/checkpoints.json`, and `logs/phase1/installed-packages.txt`.
The full synthetic forward is recorded in `logs/phase1/model_check.json`.
The installer constrains transitive dependencies using the verified
[package snapshot](../configs/requirements-resolved-cu128.txt).

## DINOv3 checkpoint on a new machine

1. Request access using the [official Meta DINOv3 form](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/).
2. Use the access email to download the native **ViT-L/16 LVD-1689M** checkpoint:
   `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`.
3. Place that file in `checkpoints/dinov3/` in this project. If downloading through
   Windows, copy it from your Downloads folder into the WSL project directory.
4. From the project root, run:

   ```bash
   .venv/bin/python scripts/prepare_checkpoints.py
   ```

The helper records its checksum and creates the path expected by PointWorld:
`PointWorld/third_party/dinov3/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`.
On this machine, the checkpoint's file integrity and full-model loading have passed.
On another machine, run `scripts/check_model.py` after preparation to verify them.

PointWorld's pinned [scene loader](https://github.com/NVlabs/PointWorld/blob/05484826dfef74cbe278a3974179a5a16705d35d/scene_featurizer.py)
uses the native DINO repository through `torch.hub`. A Hugging Face Transformers
checkpoint is a different format and is not a drop-in replacement for this file.

## Dependency decisions

The upstream baseline uses PyTorch 2.5.1/CUDA 12.4. This machine uses
PyTorch 2.8.0/CUDA 12.8, torchvision 0.23.0, the corresponding PyG scatter wheel,
and the official FlashAttention 2.8.3.post2 wheel built for torch 2.8 and CXX11 ABI.
The sparse-convolution packages are `spconv-cu126==2.3.8` and `cumm-cu126==0.7.11`;
the tested FP32/FP16 forward kernels passed on this GPU.

The pinned [upstream setup](https://github.com/NVlabs/PointWorld/blob/05484826dfef74cbe278a3974179a5a16705d35d/README.md#setup)
explicitly replaces `urdfpy`'s obsolete `networkx==2.2` pin with 3.4.2. The installer
implements this through [dependency-overrides.txt](../configs/dependency-overrides.txt).
`uv pip check` consequently reports that one metadata conflict. Runtime imports,
the real DROID URDF/mesh sampler, and two real-data evaluator batches passed on
this machine. This exception does not waive any other dependency conflict.

DROID normalization statistics are already versioned at
`PointWorld/stats/droid/norm_stats.json`; they do not need a separate weight download.
The [data setup guide](data_setup.md) records the verified official test identities,
confidence coverage, and remaining interactive review. See the [experiment plan](experiment_plan.md)
for subsequent methods and measurements.
