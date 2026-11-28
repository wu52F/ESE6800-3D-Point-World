# Contact-Aware Long-Horizon 3D Point-Flow World Modeling & Closed-Loop Diffusion Planning

Stabilizing **multi-chunk autoregressive 3D point-flow rollouts (`10–40` steps)** and pairing them with a **goal-conditioned `1D-UNet` Diffusion Policy** for open-loop and closed-loop robotic manipulation on top of pretrained [**PointWorld**](https://github.com/NVlabs/PointWorld).

<p align="center">
  <img src="docs/C_Topology_1.png" width="98%" alt="System Architecture"/>
</p>

## Overview

> **Reading the Architecture Diagram (`docs/C_Topology_1.png`):** The center slate band is the frozen pretrained `PointWorld` backbone (`t=0` RGB-D + robot geometry -> cached `DINOv3` -> voxel fusion -> `PTv3` 3D U-Net -> 10-step flow head). The three numbered callouts highlight our additions: **①** rotates surface normals with rigid 3D motion (blue arrows) and holds gripper attachment until the jaws open (`Latch ON/OFF`); **②** passes cross-chunk latent gates `(h_{i-1}, z_{i-1}) -> Reset/Update -> (h_i, z_i)` and pulls lagging object points back onto the robot path (red arrows); **③** diffs initial vs. goal scenes (yellow source vs. green target), samples `K=16` diffusion trajectories, rolls them out in parallel chunks, and selects the best trajectory in open- or closed-loop `MPC*`.

Pretrained `PointWorld` accurately predicts 10-step (`~1.33 s`) 3D scene point flows from a single initial RGB-D capture and future robot geometry, yet chaining chunks autoregressively without intermediate camera images causes severe compounding drift (`0.25 m` workspace Chamfer grows `3.6×` to `3.64 cm @40` vs. the single-chunk floor `1.02 cm*`). Auditing `n = 32` unseen multi-lab DROID episodes reveals that tabletop manipulation is **quasi-static and gripper-driven** ($\cos(\mathbf{v}_{10}, \Delta\mathbf{X}^{\mathrm{GT}}_{10\to 20}) = -0.173$), so Naive velocity extrapolation fails while stateless handoffs lose gripper-object contact attachment, surface normal orientation, and `PTv3` interaction latents.

We resolve these bottlenecks with three tightly coupled components:
1. **Deterministic Batched Sparse Inference:** Voxel mean-coalescing eliminates GPU hash write races (`4.02 cm -> 0.00 cm` repeatability variance), per-candidate grid origin isolation guarantees $B=K$ batch parity (`< 3 mm`), and single-pass `DINOv3` feature caching evaluates $K=16$ 30-step rollouts in `3.59 GB` VRAM.
2. **Contact-Kinematic Memory & Cross-Chunk `GRU` (`Ours`):** Combines rigid-RMSE-gated local 3D rotation (`Kabsch SVD`) normal transport, a hysteresis `ContactLatchState`, and a `128-D` gated `GRU` carrying `PTv3` decoder latents across chunks under detached-coordinate snap-back supervision.
3. **Goal-Conditioned Diffusion Policy & Closed-Loop `MPC*`:** Fuses 6-frame proprioception with spatial scene and `(P_0, P_goal)` set-difference change tokens to generate `K=16` on-manifold proposals ranked by physical world-model imagination.

---

## Visual Demonstrations & 3D Scene Flow

### 1. Dual-Camera 40-Step World Model Drift Heatmap (Open-Loop from `t = 0`)
<p align="center">
  <a href="results/visuals/dualcam_world_model_showcase.mp4">
    <img src="results/visuals/dualcam_world_model_showcase.gif" width="98%" alt="Dual-Camera 40-Step World Model Drift Heatmap Showcase"/>
  </a>
</p>
<p align="center">
  <a href="results/visuals/dualcam_world_model_showcase.mp4">Full 24 fps MP4 Video</a> · <a href="results/figures/dualcam_world_model_comparison.png">Static Comparison Grid</a>
</p>

### 2. Dual-Camera 40-Step Closed-Loop MPC Comparison (`Direct` vs. `Original PW` vs. `Ours`)
<p align="center">
  <a href="results/visuals/dualcam_closedloop_planner_showcase.mp4">
    <img src="results/visuals/dualcam_closedloop_planner_showcase.gif" width="98%" alt="Dual-Camera 40-Step Closed-Loop Planner Showcase"/>
  </a>
</p>
<p align="center">
  <a href="results/visuals/dualcam_closedloop_planner_showcase.mp4">Full 24 fps MP4 Video</a> · <a href="results/figures/dualcam_closedloop_planner_comparison.png">Static Comparison Grid</a>
</p>

### 3. Projected 3D Point-Flow Trails (`t = 0 -> 40`, Unseen `REAL Lab` Towel Folding)
> Magenta hairlines trace continuous robot gripper surface motion; rainbow trails (`turbo`) draw scene points moving `>= 4.0 cm` over 40 open-loop steps, exposing spurious background table drift in `Original PointWorld` vs. clean cloth tracking in `Ours`.

<p align="center">
  <a href="results/figures/pointworld_style_sceneflow_trails.png">
    <img src="results/figures/pointworld_style_sceneflow_trails.png" width="82%" alt="Projected 3D Point-Flow Trails"/>
  </a>
</p>

### 4. 3D Articulated Robot Simulator — 40-Step World Model Rollout
<p align="center">
  <a href="results/visuals/sim3d_world_model_40step.mp4">
    <img src="results/visuals/sim3d_world_model_40step.gif" width="98%" alt="3D Simulator 40-Step World Model Rollout"/>
  </a>
</p>
<p align="center">
  <a href="results/visuals/sim3d_world_model_40step.mp4">Full 24 fps MP4 Video</a>
</p>

### 5. 3D Articulated Robot Simulator — 30-Step Planner Trajectory Selection
<p align="center">
  <a href="results/visuals/sim3d_planner_30step.mp4">
    <img src="results/visuals/sim3d_planner_30step.gif" width="98%" alt="3D Simulator 30-Step Planner Trajectory Selection"/>
  </a>
</p>
<p align="center">
  <a href="results/visuals/sim3d_planner_30step.mp4">Full 24 fps MP4 Video</a>
</p>

- **Interactive Rotatable 3D Trajectory Viewer:** [`results/visuals/interactive_3d_simulator.html`](results/visuals/interactive_3d_simulator.html)

---

## Key Standardized Results (`n = 32` Unseen 8-Lab DROID Chains)

**How to Read the Metrics:**
- **Static Drift / Workspace 3D Chamfer / Moved-Object L2 (`↓` lower is better):** Average 3D position error (`cm`) on stationary background surfaces, bidirectional nearest-neighbor 3D surface geometry error within `0.25 m` of the robot path (Workspace 3D Chamfer), and 3D tracking error on objects that moved `> 5 cm`.
- **Excess Drift Rejected (`↑` higher is better):** Percentage of extra multi-chunk drift (above the 1-chunk fresh-camera error floor) eliminated relative to Original PointWorld (`100%` = zero extra compounding drift).
- **Optimality Gap Closed (`↑`) & `<15 cm` Success (`↑`):** Share of planning error closed between Direct Diffusion (`0%`) and the candidate pool's Best-of-16 hindsight minimum (`100%*`), plus the fraction of episodes with mean end-effector (`EE`) path error `< 15 cm`.
- **Gain vs. Baseline (`Paired 95% CI`) & Head-to-Head Count:** Negative `cm` values mean *lower error than the paired baseline* (a `95% CI` strictly below `0` confirms statistical significance). Head-to-head counts (`beats baseline on X/32 clips`) measure how often `Ours` has strictly lower error than that baseline on the same scene—distinct from `<15 cm` task success rate.

| Evaluation Track | Baseline / Control | Ours (`Contact-Memory GRU`) | Gain vs. Baseline (Paired 95% CI & Head-to-Head) |
| --- | --- | --- | --- |
| **Open-Loop World Model (`@40`, `no mid cam`)** | Zero-Shot AR `5.52 cm` static / `3.49 cm` Workspace 3D Chamfer | **`1.90 cm`** static / **`2.37 cm`** Workspace 3D Chamfer | **`80.9%`** excess static drift rejected (`-3.62 cm` static drift vs. Orig. PW) |
| **Periodic Closed-Loop (`Camera @t=0,20`, Setup A)** | Original PW `1.99 cm` static (`78.8%` rejected) | **`1.28 cm`** static (**`94.7%`** rejected) | **`-0.71 [-0.97, -0.49] cm`** static drift (beats Orig. PW on `31/32` = `96.9%` clips) |
| **Matched Single-Chunk Control (`@30`, `518k vs 521k`)** | 1-Chunk FT Control `2.58 cm` Workspace 3D Chamfer | **`2.15 cm`** Workspace 3D Chamfer (`7.76 cm` moved-obj L2) | **`-0.42 [-0.62, -0.25] cm`** Workspace Chamfer (beats 1-Chunk FT on `31/32` = `96.9%` clips) |
| **Open-Loop Planning (`Best-of-16`, `no mid cam`)** | History+Goal Direct `19.38 cm` EE error (`0.0%` gap closed) | **`17.59 cm`** EE error (**`43.0%`** gap closed, `37.5%` Top-3 recall) | **`-1.79 [-2.82, -0.80] cm`** EE error (beats Direct on `25/32` = `78.1%` clips) |
| **Closed-Loop Planning (`MPC* @t=0,10,20`, Setup B)** | Direct `21.9%` `<15 cm` (`0.0%` gap); Orig. PW MPC* `47.4%` gap | **`55.5%`** gap closed (**`43.8%`** `<15 cm` success) | **`-2.31 [-3.76, -0.96] cm`** EE error vs. Direct (`2×` `<15 cm` success; beats Direct on `24/32` = `75.0%` clips) |

---

## Reproducing All Outcomes

Start with the [**Project Overview Notebook**](docs/overview.ipynb) and detailed [**Module Architecture Diagrams**](docs/C_Topology_Details.png).

### Option A — Fast CPU Inspection & Unit Test Verification (`< 1 min`)
1. Every stage notebook under [`notebooks/`](notebooks/) (`00` through `04`) ships with safe toggles (`SAVE_CONFIG = False`, `RUN_TRAIN = False`, `RUN_STAGE_EVAL = False`), so running **Run All** across notebooks immediately displays all pinned configurations, saved JSON metrics, paired 95% CIs, and generated figures without launching GPU training.
2. Run the CPU/GPU regression suite:
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```

### Option B — Full End-to-End GPU Reproduction from Scratch
1. **Environment, Pinned Pretrained Checkpoints & 8-Shard Multi-Lab DROID Setup:**
   ```bash
   bash scripts/init_workspace.sh && bash scripts/setup_environment.sh
   .venv/bin/python scripts/bootstrap_pointworld.py
   .venv/bin/python scripts/prepare_checkpoints.py
   .venv/bin/python scripts/prepare_multichunk_dataset.py --download
   .venv/bin/python scripts/prepare_multichunk_dataset.py --restore
   ```
2. **Execute Stages A → D (Interactive Notebooks OR CLI Scripts):**
   You can reproduce every stage **either** by opening [`notebooks/01`–`04`](notebooks/) in order and setting `RUN_TRAIN = True` / `RUN_STAGE_EVAL = True`, **or** by running the underlying CLI pipeline directly:
   ```bash
   .venv/bin/python scripts/run_stageA_multichunk.py --config configs/stageA_multichunk.json
   .venv/bin/python scripts/train_stageB_contact.py --config configs/stageB_contact.json
   .venv/bin/python scripts/eval_stageB_contact.py  --config configs/stageB_contact.json
   .venv/bin/python scripts/train_stageC_recurrent.py --config configs/stageC_recurrent.json
   .venv/bin/python scripts/eval_stageC_recurrent.py  --config configs/stageC_recurrent.json
   .venv/bin/python scripts/train_stageD_policy.py    --config configs/stageD_reranker.json
   .venv/bin/python scripts/eval_stageD_reranking.py  --config configs/stageD_reranker.json
   .venv/bin/python scripts/eval_closed_loop_comparison.py
   PYOPENGL_PLATFORM=egl .venv/bin/python scripts/render_dualcam_comparison_video.py
   PYOPENGL_PLATFORM=egl .venv/bin/python scripts/render_3d_simulator_demo.py
   .venv/bin/python scripts/render_sceneflow_rainbow_figure.py
   ```

## Repository Structure

| Location | Purpose |
| --- | --- |
| [Overview & Diagrams](docs/overview.ipynb) | Architecture diagrams ([comparison](docs/C_Topology_1.png), [module details](docs/C_Topology_Details.png)) & roadmap |
| [Stage Notebooks (`00`–`04`)](notebooks/) | Interactive per-stage configuration, training, evaluation, and quantitative panels |
| [Experiment Code](experiment/) · [Scripts](scripts/) · [Tests](tests/) | Core PyTorch/PTv3/Diffusion modules, training/eval runners, visualization, and `46` unit tests |
| [Configurations](configs/) · [Splits](configs/splits/) | Pinned upstream commits, checkpoint hashes, 8-shard DROID lock, and episode-disjoint splits |
| [Results](results/) · [Figures](results/figures/) · [Visuals](results/visuals/) | Promoted JSON summaries, 95% CIs, figures, rainbow flow trails, MP4/GIF demos, and 3D HTML viewer |

`PointWorld/`, `PointWorld-data/`, `.venv/`, `checkpoints/`, `data/`, `outputs/`, `logs/`, and `cache/` are local and git-ignored.
