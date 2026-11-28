#!/usr/bin/env python3
"""Generate mainstream robotics-paper style architecture diagrams under docs/.

Outputs:
    docs/topology_comparison.png      -- Unified PointWorld backbone with magnifying callouts (1)(2)(3)
    docs/topology_modules_detail.png  -- Three-panel intuitive explanation of Stage B, C, and D mechanisms
"""

from __future__ import annotations

import io
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_COMP = ROOT / "docs" / "topology_comparison.png"
OUT_DETAIL = ROOT / "docs" / "topology_modules_detail.png"
H5_DIR = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"


def _load_h5_thumb(ep: str, start: int, size: tuple[int, int] = (220, 124)) -> np.ndarray | None:
    p = H5_DIR / f"{ep}_flows.h5"
    if not p.exists():
        return None
    try:
        with h5py.File(p, "r") as f:
            ck = f"{start}:{start + 11}"
            cams = sorted([k for k in f[ck].keys() if k.startswith("camera_")])
            im = Image.open(io.BytesIO(bytes(f[ck][cams[0]]["initial_rgb"][0]))).convert("RGB")
            return np.asarray(im.resize(size, Image.Resampling.BICUBIC), dtype=np.uint8)
    except Exception:
        return None


def _add_thumb(ax, img_arr: np.ndarray | None, x: float, y: float, zoom: float = 0.38, border: str = "#CBD5E1") -> None:
    if img_arr is None:
        return
    ib = OffsetImage(img_arr, zoom=zoom)
    ab = AnnotationBbox(
        ib, (x, y), frameon=True, pad=0.14,
        bboxprops=dict(edgecolor=border, linewidth=1.3, facecolor="#FFFFFF", boxstyle="round,pad=0.06"),
        zorder=7,
    )
    ax.add_artist(ab)


def _rbox(
    ax, x: float, y: float, w: float, h: float,
    fc: str = "#FFFFFF", ec: str = "#CBD5E1", lw: float = 1.6, ls: str = "-", r: float = 0.16, zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)


def _pill(ax, x: float, y: float, text: str, bg: str, fg: str = "#FFFFFF", fs: float = 8.4, w_pad: float = 0.18) -> None:
    w = max(0.75, 0.105 * len(text) + w_pad)
    h = 0.30
    _rbox(ax, x, y, w, h, fc=bg, ec="none", lw=0.0, r=0.12, zorder=8)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=fg, zorder=9)


def _num_circle(ax, cx: float, cy: float, num: str, bg: str, r: float = 0.19) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=bg, edgecolor="#FFFFFF", linewidth=1.6, zorder=9))
    ax.text(cx, cy, num, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF", zorder=10)


def _arrow(
    ax, p1: tuple[float, float], p2: tuple[float, float], color: str = "#475569",
    lw: float = 1.8, rad: float = 0.0, ls: str = "-", label: str | None = None,
    l_off: tuple[float, float] = (0.0, 0.16), ls_fs: float = 8.2, zorder: int = 6,
) -> None:
    ax.add_patch(FancyArrowPatch(
        p1, p2, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, linestyle=ls, color=color, zorder=zorder,
    ))
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + l_off[0]
        my = 0.5 * (p1[1] + p2[1]) + l_off[1]
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=ls_fs, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=10,
        )


def build_comparison_figure() -> None:
    """Option (a): Original PointWorld Backbone in center with zoom-in callout boxes (1)(2)(3)."""
    fig, ax = plt.subplots(figsize=(16.5, 9.2), dpi=240)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    thumb_obs = _load_h5_thumb("REAL+4f8ca688+2023-05-31-11h-21m-41s", 55, (230, 129))
    thumb_goal = _load_h5_thumb("REAL+4f8ca688+2023-05-31-11h-21m-41s", 95, (230, 129))

    # Top Title Banner
    ax.text(
        8.25, 8.85,
        "System Architecture: Pretrained PointWorld Backbone + Long-Horizon & Closed-Loop Upgrades",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color="#0F172A",
    )
    ax.text(
        8.25, 8.50,
        "Preserves pretrained weights while resolving cross-chunk forgetting via (1) Contact Latch + Normal Transport, (2) Gated GRU Memory, and (3) Goal-Conditioned Diffusion MPC",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    # ---- TOP LEFT CALLOUT (1): Contact Latch & Rigid Normal Transport ----
    _rbox(ax, 0.35, 5.75, 7.65, 2.38, fc="#FFFBEB", ec="#D97706", lw=1.8, r=0.18, zorder=2)
    _num_circle(ax, 0.72, 7.82, "1", "#D97706")
    ax.text(1.02, 7.82, "Contact-Kinematic Boundary (Stage B)", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#92400E")
    _pill(ax, 6.22, 7.66, "Zero-Init Residual", "#B45309", fs=7.8, w_pad=0.14)

    _rbox(ax, 0.58, 6.00, 3.45, 1.45, fc="#FFFFFF", ec="#F59E0B", lw=1.3, r=0.12, zorder=3)
    ax.text(2.30, 7.18, "Gated Rigid Normal Transport", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#78350F", zorder=4)
    ax.text(2.30, 6.55, "Rotates local surface normals via k-NN SVD\nonly where motion near arm is low-RMSE rigid\n(protects static background tables)", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.3, zorder=4)

    _rbox(ax, 4.28, 6.00, 3.50, 1.45, fc="#FFFFFF", ec="#F59E0B", lw=1.3, r=0.12, zorder=3)
    ax.text(6.03, 7.18, "Hysteresis Contact Latch", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#78350F", zorder=4)
    ax.text(6.03, 6.55, "Latches points grasped with gripper closed\nand holds link-attachment lag across chunks\nRejects 81-95% excess static drift", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.3, zorder=4)

    # ---- TOP RIGHT CALLOUT (2): Cross-Chunk Gated GRU & Snap-Back ----
    _rbox(ax, 8.50, 5.75, 7.65, 2.38, fc="#ECFDF5", ec="#059669", lw=1.8, r=0.18, zorder=2)
    _num_circle(ax, 8.87, 7.82, "2", "#059669")
    ax.text(9.17, 7.82, "Gated GRU & Snap-Back (Stage C)", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#065F46")
    _pill(ax, 14.32, 7.66, "LoRA r=8 + GRU", "#047857", fs=7.8, w_pad=0.14)

    _rbox(ax, 8.75, 6.00, 3.45, 1.45, fc="#FFFFFF", ec="#10B981", lw=1.3, r=0.12, zorder=3)
    ax.text(10.47, 7.18, "128-D Latent Carry-Over", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#064E3B", zorder=4)
    ax.text(10.47, 6.55, "Carries decoder features across chunk walls\nReset/Update gates filter stale traces\n(no full memory reset at step 10, 20, 30)", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.3, zorder=4)

    _rbox(ax, 12.45, 6.00, 3.48, 1.45, fc="#FFFFFF", ec="#10B981", lw=1.3, r=0.12, zorder=3)
    ax.text(14.19, 7.18, "Detached-Coord Snap-Back", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#064E3B", zorder=4)
    ax.text(14.19, 6.55, "Stops gradients across discrete voxel grid;\nbackprops latents & pulls lagged points\nMatches 4-chunk FreshCam* mover", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.3, zorder=4)

    # ---- CENTER MAIN PIPELINE: Original PointWorld Backbone ----
    _rbox(ax, 0.35, 3.15, 15.80, 2.08, fc="#F8FAFC", ec="#64748B", lw=1.8, r=0.18, zorder=2)
    ax.text(0.58, 4.98, "Pretrained PointWorld World-Model Backbone (3D Point-Flow Predictor)", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#1E293B")
    _pill(ax, 13.70, 4.82, "Single-Chunk T=10 Prior", "#475569", fs=7.8, w_pad=0.14)

    # 5 Backbone blocks left -> right (clean thumbnail on left, zero text overlap!)
    _rbox(ax, 0.58, 3.40, 2.85, 1.32, fc="#FFFFFF", ec="#94A3B8", lw=1.4, r=0.12, zorder=3)
    _add_thumb(ax, thumb_obs, 1.15, 4.06, zoom=0.25, border="#94A3B8")
    ax.text(2.58, 4.32, "t=0 Obs\n+ Actions", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(2.58, 3.74, "RGB-D P0\n+ Robot R", ha="center", va="center", fontsize=7.9, color="#475569", zorder=4)

    _rbox(ax, 3.80, 3.40, 2.45, 1.32, fc="#EFF6FF", ec="#60A5FA", lw=1.4, r=0.12, zorder=3)
    ax.text(5.02, 4.36, "DINOv3 ViT-L/16", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(5.02, 3.82, "Frozen, cached once\nat t=0 (128-D semantics)", ha="center", va="center", fontsize=8.0, color="#3B82F6", zorder=4)

    _rbox(ax, 6.65, 3.40, 2.75, 1.32, fc="#FFFFFF", ec="#475569", lw=1.5, r=0.12, zorder=3)
    ax.text(8.02, 4.36, "Boundary Advection\n& State Fusion", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(8.02, 3.74, "Re-center P + dist2robot\n+ (1) Latch & (2) GRU", ha="center", va="center", fontsize=8.0, color="#475569", zorder=4)

    _rbox(ax, 9.85, 3.40, 2.95, 1.32, fc="#F1F5F9", ec="#334155", lw=1.5, r=0.12, zorder=3)
    ax.text(11.32, 4.36, "PTv3 Sparse 3D U-Net", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(11.32, 3.80, "1.5 cm Deterministic Voxels\nFrozen Base + Rank-8 LoRA", ha="center", va="center", fontsize=8.0, color="#334155", zorder=4)

    _rbox(ax, 13.25, 3.40, 2.65, 1.32, fc="#FFFFFF", ec="#475569", lw=1.5, r=0.12, zorder=3)
    ax.text(14.57, 4.36, "10-Step 3D Flow Head", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(14.57, 3.78, "Predicts dX_{1:10} + log_var\n128-D Latent to next chunk", ha="center", va="center", fontsize=8.0, color="#475569", zorder=4)

    _arrow(ax, (3.43, 4.06), (3.80, 4.06), "#475569")
    _arrow(ax, (6.25, 4.06), (6.65, 4.06), "#475569")
    _arrow(ax, (9.40, 4.06), (9.85, 4.06), "#475569")
    _arrow(ax, (12.80, 4.06), (13.25, 4.06), "#475569")

    # Dotted callout connectors from (1) & (2) down to exact insertion points on Backbone
    _arrow(ax, (4.30, 5.75), (7.60, 4.74), "#D97706", lw=1.8, ls="--", rad=-0.08, label="Injected @ chunk start")
    _arrow(ax, (14.40, 4.74), (12.30, 5.75), "#059669", lw=1.8, ls="--", rad=0.10, label="Extract h_lat")
    _arrow(ax, (10.50, 5.75), (8.45, 4.74), "#059669", lw=1.8, ls="-", rad=0.08, label="GRU-gated fusion", l_off=(-0.45, 0.16))

    # ---- BOTTOM CALLOUT (3): Goal-Conditioned Diffusion Policy & Physical Reranker ----
    _rbox(ax, 0.35, 0.35, 15.80, 2.25, fc="#EEF2FF", ec="#4F46E5", lw=1.8, r=0.18, zorder=2)
    _num_circle(ax, 0.72, 2.28, "3", "#4F46E5")
    ax.text(1.02, 2.28, "Goal-Conditioned Diffusion Policy & Closed-Loop Physical Reranker (Stage D)", ha="left", va="center", fontsize=10.8, fontweight="bold", color="#312E81")
    _pill(ax, 13.15, 2.13, "On-Manifold K=16 + MPC*", "#4338CA", fs=7.8, w_pad=0.14)

    _rbox(ax, 0.58, 0.56, 3.80, 1.42, fc="#FFFFFF", ec="#818CF8", lw=1.3, r=0.12, zorder=3)
    _add_thumb(ax, thumb_goal, 1.15, 1.24, zoom=0.25, border="#818CF8")
    ax.text(3.04, 1.66, "Goal & History Tokens", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#312E81", zorder=4)
    ax.text(3.04, 1.06, "P_goal vs P_0 -> M_src, M_tgt\n+ 6-frame proprio history", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.28, zorder=4)

    _rbox(ax, 4.78, 0.56, 3.45, 1.42, fc="#FFFFFF", ec="#6366F1", lw=1.4, r=0.12, zorder=3)
    ax.text(6.50, 1.66, "1D-UNet Diffusion Proposals", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#312E81", zorder=4)
    ax.text(6.50, 1.06, "Spatial + Goal Cross-Attention\nSamples K=16 multimodal\n30-step candidate trajectories", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.28, zorder=4)

    _rbox(ax, 8.70, 0.56, 3.40, 1.42, fc="#FFFFFF", ec="#4F46E5", lw=1.4, r=0.12, zorder=3)
    ax.text(10.40, 1.66, "Batched 3-Chunk Imagination", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#312E81", zorder=4)
    ax.text(10.40, 1.06, "Evaluates all K=16 rollouts\nin parallel (3.59 GB VRAM)\nPer-sample grid isolation", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.28, zorder=4)

    _rbox(ax, 12.50, 0.56, 3.42, 1.42, fc="#E0E7FF", ec="#4338CA", lw=1.5, r=0.12, zorder=3)
    ax.text(14.21, 1.66, "Goal Cost Selection & MPC*", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1E1B4B", zorder=4)
    ax.text(14.21, 1.06, "Pre-contact + Goal Coverage\n55.5% Gap Closure | 43.8% Succ@15\nRe-plans on new camera @ t=10,20", ha="center", va="center", fontsize=8.0, color="#312E81", linespacing=1.28, zorder=4)

    _arrow(ax, (4.38, 1.27), (4.78, 1.27), "#4F46E5")
    _arrow(ax, (8.23, 1.27), (8.70, 1.27), "#4F46E5", label="K=16", l_off=(0.0, 0.24))
    _arrow(ax, (12.10, 1.27), (12.50, 1.27), "#4338CA")

    # Connect Stage D <-> World Model Backbone cleanly without crossing boxes
    _arrow(ax, (6.00, 1.98), (2.40, 3.40), "#4F46E5", lw=1.7, ls="-", rad=0.06, label="K candidate actions R", l_off=(-0.2, 0.16))
    _arrow(ax, (14.40, 3.40), (10.75, 1.98), "#4F46E5", lw=1.7, ls="-", rad=-0.06, label="30-step predicted clouds P_30", l_off=(0.25, 0.16))

    OUT_COMP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_COMP, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_detail_figure() -> None:
    """Three-panel intuitive mechanism figure translating core techniques without dense equations."""
    fig, ax = plt.subplots(figsize=(16.5, 10.0), dpi=240)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 10.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        8.25, 9.65,
        "Module Mechanics: Physical Intuition Behind Long-Horizon Memory & Goal-Conditioned Planning",
        ha="center", va="center", fontsize=13.8, fontweight="bold", color="#0F172A",
    )
    ax.text(
        8.25, 9.30,
        "How each component solves a concrete physical failure mode observed across unseen DROID tabletop manipulation tasks",
        ha="center", va="center", fontsize=9.6, color="#475569",
    )

    # ---- PANEL A (Left Top): Contact Latch Hysteresis & Rigid Normal Transport ----
    _rbox(ax, 0.35, 5.10, 7.70, 3.85, fc="#FFFBEB", ec="#D97706", lw=1.8, r=0.18)
    _num_circle(ax, 0.72, 8.64, "1", "#D97706")
    ax.text(1.02, 8.64, "Panel A — Quasi-Static Physics & Contact Latch (Stage B)", ha="left", va="center", fontsize=10.8, fontweight="bold", color="#92400E")

    # 3 Clean intuitive cards inside Panel A
    _rbox(ax, 0.58, 6.72, 3.52, 1.62, fc="#FFFFFF", ec="#F59E0B", lw=1.3, r=0.12)
    ax.text(2.34, 8.05, "Why Velocity Extrapolation Fails", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#78350F")
    ax.text(2.34, 7.36, "7.5 Hz tabletop manipulation is friction-\ndominated (cos = -0.173 < 0 at boundaries).\nObjects follow the NEXT gripper move,\nnot past inertial momentum.", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.28)

    _rbox(ax, 4.30, 6.72, 3.52, 1.62, fc="#FFFFFF", ec="#F59E0B", lw=1.3, r=0.12)
    ax.text(6.06, 8.05, "3-Gate Rigid Normal Rotation", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#78350F")
    ax.text(6.06, 7.36, "Rotate point normal via 16-NN Kabsch SVD\nONLY when: (i) within 12 cm of arm,\n(ii) moved >= 2.5 cm, (iii) rigid fit < 1 cm.\nBlocks noisy drift corruption on tables.", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.28)

    _rbox(ax, 0.58, 5.30, 7.24, 1.22, fc="#FEF3C7", ec="#D97706", lw=1.4, r=0.12)
    ax.text(4.20, 6.26, "Schmitt-Trigger Contact Latch State Machine", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#78350F")
    # Mini state boxes inside Latch
    _rbox(ax, 0.80, 5.46, 1.95, 0.56, fc="#FFFFFF", ec="#B45309", lw=1.2, r=0.08)
    ax.text(1.77, 5.74, "Close + Co-Moving\n-> Latch ON", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
    _rbox(ax, 3.22, 5.46, 2.05, 0.56, fc="#FFFFFF", ec="#B45309", lw=1.2, r=0.08)
    ax.text(4.24, 5.74, "Gripper Closed:\nHold Link Lag (0.95x)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E")
    _rbox(ax, 5.75, 5.46, 1.85, 0.56, fc="#FFFFFF", ec="#B45309", lw=1.2, r=0.08)
    ax.text(6.67, 5.74, "Gripper Opens:\nFast Release (0.15x)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
    _arrow(ax, (2.75, 5.74), (3.22, 5.74), "#B45309", lw=1.5)
    _arrow(ax, (5.27, 5.74), (5.75, 5.74), "#B45309", lw=1.5)

    # ---- PANEL B (Right Top): Cross-Chunk Gated GRU & Snap-Back ----
    _rbox(ax, 8.45, 5.10, 7.70, 3.85, fc="#ECFDF5", ec="#059669", lw=1.8, r=0.18)
    _num_circle(ax, 8.82, 8.64, "2", "#059669")
    ax.text(9.12, 8.64, "Panel B — Cross-Chunk GRU Memory & Snap-Back (Stage C)", ha="left", va="center", fontsize=10.8, fontweight="bold", color="#065F46")

    # Flow boxes in Panel B
    _rbox(ax, 8.68, 7.05, 2.05, 1.25, fc="#FFFFFF", ec="#10B981", lw=1.3, r=0.12)
    ax.text(9.70, 7.98, "Chunk m-1 PTv3", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#064E3B")
    ax.text(9.70, 7.45, "128-D Interaction\nLatent h_lat + X_hat", ha="center", va="center", fontsize=8.1, color="#475569")

    _rbox(ax, 11.20, 7.05, 2.35, 1.25, fc="#D1FAE5", ec="#059669", lw=1.4, r=0.12)
    ax.text(12.37, 7.98, "Gated GRU Bridge", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065F46")
    ax.text(12.37, 7.45, "Reset Gate (forget old)\nUpdate Gate (bias=-3.0\n-> safe 4.7% start)", ha="center", va="center", fontsize=7.9, color="#064E3B")

    _rbox(ax, 14.00, 7.05, 1.92, 1.25, fc="#FFFFFF", ec="#10B981", lw=1.3, r=0.12)
    ax.text(14.96, 7.98, "Chunk m PTv3", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#064E3B")
    ax.text(14.96, 7.45, "LoRA r=8 + L2-SP\nContinues rollout", ha="center", va="center", fontsize=8.1, color="#475569")

    _arrow(ax, (10.73, 7.67), (11.20, 7.67), "#059669", lw=1.6)
    _arrow(ax, (13.55, 7.67), (14.00, 7.67), "#059669", lw=1.6)

    _rbox(ax, 8.68, 5.30, 3.55, 1.48, fc="#FFFFFF", ec="#10B981", lw=1.3, r=0.12)
    ax.text(10.45, 6.48, "Detached-Coord Snap-Back", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#064E3B")
    ax.text(10.45, 5.82, "Voxel discretization makes XYZ grad noisy;\nstop_grad(X_hat) + supervise X_GT - X_hat\nteaches model to pull lagged points back.", ha="center", va="center", fontsize=8.2, color="#475569", linespacing=1.28)

    _rbox(ax, 12.45, 5.30, 3.47, 1.48, fc="#FFFFFF", ec="#059669", lw=1.5, r=0.12)
    _pill(ax, 13.78, 6.56, "SCIENTIFIC CONTROL", "#047857", fs=6.8, w_pad=0.14)
    ax.text(14.18, 6.24, "Matched 1-Chunk FT Check", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#064E3B")
    ax.text(14.18, 5.66, "518k vs 521k params, identical DROID steps.\nGRU outperforms control on 96.9% chains\n(-0.42 [-0.62, -0.25] cm WS Chamfer).", ha="center", va="center", fontsize=8.0, color="#475569", linespacing=1.28)

    # ---- PANEL C (Bottom Full Width): Goal-Conditioned Diffusion & Set-Difference Physical Reranking ----
    _rbox(ax, 0.35, 0.35, 15.80, 4.35, fc="#EEF2FF", ec="#4F46E5", lw=1.8, r=0.18)
    _num_circle(ax, 0.72, 4.38, "3", "#4F46E5")
    ax.text(1.02, 4.38, "Panel C — Goal-Conditioned Diffusion Policy & Set-Difference Closed-Loop MPC (Stage D)", ha="left", va="center", fontsize=10.8, fontweight="bold", color="#312E81")

    # Four intuitive boxes + lessons learned callout inside Panel C
    _rbox(ax, 0.58, 1.65, 3.55, 2.38, fc="#FFFFFF", ec="#6366F1", lw=1.4, r=0.12)
    ax.text(2.35, 3.74, "1. Set-Difference Goal Extraction", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#312E81")
    ax.text(2.35, 2.75, "Compare initial P_0 vs goal P_goal\nwithout ground-truth tracking:\n\n- M_src: objects present in P_0, gone\n  in P_goal (where to grasp first!)\n- M_tgt: newly occupied goal region\n  (where object must end up)", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.28)

    _rbox(ax, 4.48, 1.65, 3.60, 2.38, fc="#FFFFFF", ec="#6366F1", lw=1.4, r=0.12)
    ax.text(6.28, 3.74, "2. Multimodal Diffusion Proposals", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#312E81")
    ax.text(6.28, 2.75, "1D-UNet Diffusion (DDIM 16 steps):\n\n- Fuses 6-frame past proprioception\n- Cross-attends to 64 scene tokens +\n  64 (M_src, M_tgt) change tokens\n- Generates K=16 on-manifold paths\n  (k=0 is Direct Diffusion baseline)", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.28)

    _rbox(ax, 8.43, 1.65, 3.60, 2.38, fc="#FFFFFF", ec="#4F46E5", lw=1.4, r=0.12)
    ax.text(10.23, 3.74, "3. Physical Goal Cost Scoring", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#312E81")
    ax.text(10.23, 2.75, "Unrolls K=16 paths in 3-chunk WM\nand ranks physical consequences:\n\n- M_tgt coverage & mid-chunk progress\n- Confidence-weighted mover alignment\n- Pre-contact affordance (visit M_src)\n- Static table stability & smoothness", ha="center", va="center", fontsize=8.3, color="#475569", linespacing=1.28)

    _rbox(ax, 12.38, 1.65, 3.55, 2.38, fc="#E0E7FF", ec="#4338CA", lw=1.5, r=0.12)
    ax.text(14.15, 3.74, "4. Closed-Loop Receding MPC*", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1E1B4B")
    ax.text(14.15, 2.75, "Re-observes camera at t=10, 20\nwhile keeping own executed joints\n(no oracle joint reset):\n\n- Open-Loop Gap Closure: 43.0%\n- Closed-Loop Gap Closure: 55.5%\n- Success <15 cm: 43.8% (2x Direct)", ha="center", va="center", fontsize=8.3, color="#312E81", linespacing=1.28)

    _arrow(ax, (4.13, 2.84), (4.48, 2.84), "#4F46E5", lw=1.6)
    _arrow(ax, (8.08, 2.84), (8.43, 2.84), "#4F46E5", lw=1.6)
    _arrow(ax, (12.03, 2.84), (12.38, 2.84), "#4338CA", lw=1.6)

    # Bottom takeaway strip wrapped cleanly across two lines inside the box!
    _rbox(ax, 0.58, 0.52, 15.35, 0.94, fc="#FFFFFF", ec="#A5B4FC", lw=1.3, r=0.10)
    ax.text(
        8.25, 0.99,
        "Key Design Takeaways:  (i) 30-step foresight (rho=0.261, 37.5% Top-3 recall) strongly beats 10-step short-horizon (rho=0.045, 9.4% recall).\n"
        "(ii) On-manifold Best-of-16 (43.0% gap closure) beats off-manifold CEM (25.9%) by avoiding surrogate exploitation;  (iii) Dense 1.5 cm GRU beats K=32 Object-Slot skinning.",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#312E81", linespacing=1.45,
    )

    OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DETAIL, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> int:
    build_comparison_figure()
    build_detail_figure()
    print(f"Generated mainstream architecture diagrams: {OUT_COMP} and {OUT_DETAIL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
