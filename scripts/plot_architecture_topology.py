#!/usr/bin/env python3
"""Generate publication-grade PNG architecture topology figures under docs/.

Outputs:
    docs/topology_comparison.png      -- Original Zero-Shot Multi-Chunk AR vs. Our Recurrent Contact-Aware Rollout & Reranker
    docs/topology_modules_detail.png  -- Detailed data flow across Stages A, B, C, and D

Usage:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/plot_architecture_topology.py
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_COMP = ROOT / "docs" / "topology_comparison.png"
OUT_DETAIL = ROOT / "docs" / "topology_modules_detail.png"


def draw_zone(ax, x, y, w, h, title, subtitle, bg, border, title_size=10.5, sub_size=8.4):
    zone = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=bg,
        edgecolor=border,
        linewidth=1.6,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(zone)
    ax.text(
        x + 0.24,
        y + h - 0.27,
        title,
        ha="left",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=border,
        zorder=2,
    )
    if subtitle:
        ax.text(
            x + 0.24,
            y + h - 0.56,
            subtitle,
            ha="left",
            va="center",
            fontsize=sub_size,
            color="#475569",
            zorder=2,
        )


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body="",
    facecolor="#FFFFFF",
    edgecolor="#334155",
    title_color="#0F172A",
    body_color="#334155",
    lw=1.5,
    badge=None,
    badge_bg="#1E293B",
    title_size=9.2,
    body_size=7.9,
    title_y_frac=0.70,
    body_y_frac=0.31,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.13",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2,
            y + h * title_y_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * body_y_frac,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.28,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
    if badge:
        bw = max(0.82, 0.11 * len(badge) + 0.24)
        bh = 0.27
        bx = x + w - bw - 0.08
        by = y + h - bh / 2
        bpatch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=badge_bg,
            edgecolor="none",
            zorder=5,
        )
        ax.add_patch(bpatch)
        ax.text(
            bx + bw / 2,
            by + bh / 2,
            badge,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#FFFFFF",
            zorder=6,
        )


def draw_arrow(
    ax,
    p1,
    p2,
    color="#334155",
    lw=1.6,
    style="-|>",
    rad=0.0,
    linestyle="-",
    label=None,
    label_offset=(0.0, 0.16),
    label_size=7.7,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        linestyle=linestyle,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + label_offset[0]
        my = 0.5 * (p1[1] + p2[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=label_size,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=6,
        )


def build_comparison_figure() -> None:
    fig, ax = plt.subplots(figsize=(16.5, 9.4), dpi=220)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    ax.text(
        8.25,
        9.08,
        "System Topology: Original Zero-Shot Autoregressive PointWorld vs. Recurrent Contact-Aware Rollout & Reranking",
        ha="center",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color="#0F172A",
    )

    # Top Zone: Original PointWorld Zero-Shot Multi-Chunk AR
    draw_zone(
        ax,
        0.25,
        5.15,
        16.0,
        3.55,
        "A. Original Pretrained PointWorld — Memoryless Zero-Shot Multi-Chunk Rollout (Trained Single-Chunk T = 10)",
        "Chains 10-step chunks without recurrent state or contact history; drift snowballs across 20 -> 30 -> 40 steps when no intermediate RGB-D exists.",
        bg="#FFF8F6",
        border="#B91C1C",
    )

    draw_box(
        ax,
        0.55,
        5.55,
        2.55,
        2.15,
        "Initial Capture ($t = 0$)",
        "External RGB-D $I_0, D_0$\n3D Scene Cloud $\\mathcal{P}_0$\n30-Step Actions $\\mathcal{R}_{0:30}$",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
    )
    draw_box(
        ax,
        3.50,
        5.55,
        2.65,
        2.15,
        "Chunk 1 ($t = 0 \\to 10$)",
        "DINOv3 $\\mathbf{h}^{\\mathrm{vis}}_0$ + Raw $\\mathbf{f}_0$\nPTv3 Backbone ($D = 128$)\nPred $\\hat{\\mathcal{P}}_{10}$ (Err $\\approx 5.2$ cm)",
        facecolor="#FFFFFF",
        edgecolor="#475569",
    )
    draw_box(
        ax,
        6.55,
        5.55,
        2.95,
        2.15,
        "Memoryless Handoff",
        "Drops Latent State $\\mathbf{h}^{\\mathrm{lat}}_{10}$\nNo Contact/Latch Memory\nStale Normals $\\mathbf{n}_0$ & Drift $\\mathbf{e}_{10}$",
        facecolor="#FEE2E2",
        edgecolor="#DC2626",
        title_color="#991B1B",
        badge="BOTTLENECK",
        badge_bg="#DC2626",
    )
    draw_box(
        ax,
        9.90,
        5.55,
        2.80,
        2.15,
        "Chunks 2–3 ($t = 10 \\to 30$)",
        "Re-runs Stateless PTv3\nGripper-Object Desync\n$\\hat{\\mathcal{P}}_{20}$ ($9.5$ cm) $\\to \\hat{\\mathcal{P}}_{30}$ ($12.4$ cm)",
        facecolor="#FEF2F2",
        edgecolor="#DC2626",
    )
    draw_box(
        ax,
        13.10,
        5.55,
        2.90,
        2.15,
        "Long-Horizon Planning",
        "30-Step Error $\\approx$ Zero-Motion\nNoisy Candidate Scoring\nDegrades Multi-Stage Ranking",
        facecolor="#FEE2E2",
        edgecolor="#991B1B",
        title_color="#7F1D1D",
    )

    draw_arrow(ax, (3.10, 6.62), (3.50, 6.62))
    draw_arrow(ax, (6.15, 6.62), (6.55, 6.62), color="#DC2626", label="$\\hat{\\mathcal{P}}_{10}$ only")
    draw_arrow(ax, (9.50, 6.62), (9.90, 6.62), color="#DC2626")
    draw_arrow(ax, (12.70, 6.62), (13.10, 6.62), color="#991B1B")

    # Bottom Zone: Our Co-Designed System
    draw_zone(
        ax,
        0.25,
        0.35,
        16.0,
        4.45,
        "B. Proposed System — Contact-Aware Recurrent Multi-Chunk Rollout + Conditional Diffusion Policy Reranker",
        "Preserves frozen DINOv3 visual semantics while carrying kinematic contact history & 128-D PTv3 latents across chunks for Best-of-K planning.",
        bg="#F0FDF4",
        border="#15803D",
    )

    draw_box(
        ax,
        0.55,
        1.15,
        2.55,
        2.65,
        "Scene & Action Proposals",
        "External RGB-D $I_0$ (Once)\nDINOv3 $\\mathbf{h}^{\\mathrm{vis}}_0$ Cached\nDiffusion Policy ($K = 16$)\n$\\mathcal{A}^{(k)}_{0:30} \\rightarrow \\mathrm{FK}(\\mathcal{R}^{(k)}_{0:30})$",
        facecolor="#EFF6FF",
        edgecolor="#1D4ED8",
        badge="STAGE D",
        badge_bg="#1D4ED8",
    )
    draw_box(
        ax,
        3.50,
        1.15,
        2.75,
        2.65,
        "World-Frame Advection",
        "Un-shift $\\mathcal{P}^{\\mathrm{w}} = \\mathcal{P}^{\\mathrm{c}} - \\mathbf{s}_m$\nAdvect $\\mathbf{h}^{\\mathrm{vis}}_0$ Without Camera\nRecompute $\\mathrm{dist2robot}_{10m}$\n$k$-NN SVD Normal $R_m \\mathbf{n}_{m-1}$",
        facecolor="#ECFEFF",
        edgecolor="#0E7490",
        badge="STAGE A/B",
        badge_bg="#0E7490",
    )
    draw_box(
        ax,
        6.65,
        1.15,
        2.85,
        2.65,
        "Contact-Coupling State",
        "Trailing Robot Proximity $d^{\\min}_i$\nCo-Motion $\\|\\Delta\\hat{\\mathbf{x}}_i - \\Delta\\mathbf{r}_{\\mathrm{nn}}\\|_2$\nGripper Latch Indicator $g_i$\nZero-Init Residual $\\mathbf{c}_{10m}$",
        facecolor="#FEFCE8",
        edgecolor="#B45309",
        badge="STAGE B",
        badge_bg="#B45309",
    )
    draw_box(
        ax,
        9.90,
        1.15,
        2.95,
        2.65,
        "Recurrent Unrolled PTv3",
        "Carry $\\mathbf{h}^{\\mathrm{lat}}_{10m} \\in \\mathbb{R}^{N_s \\times 128}$\nGRU Gate + Lightweight LoRA/FiLM\nDetached-Coord Rollout Loss\nSnap-Back $\\mathbf{X}^{\\mathrm{GT}}_{20} - \\mathrm{sg}(\\hat{\\mathbf{X}}_{10})$",
        facecolor="#DCFCE7",
        edgecolor="#15803D",
        badge="STAGE C",
        badge_bg="#15803D",
    )
    draw_box(
        ax,
        13.25,
        1.15,
        2.75,
        2.65,
        "Best-of-$K$ 3D Reranker",
        "Rollout $K = 16$ Candidates\nto $H = 20 / 30 / 40$ Steps\n3D Goal Cost $\\mathcal{J}(\\hat{\\mathcal{P}}^{(k)}_H, \\mathcal{G})$\nSelect Optimal Action $k^*$",
        facecolor="#EEF2FF",
        edgecolor="#4338CA",
        badge="STAGE D",
        badge_bg="#4338CA",
    )

    draw_arrow(ax, (3.10, 2.48), (3.50, 2.48), color="#1D4ED8", label="$K$ trajs")
    draw_arrow(ax, (6.25, 2.48), (6.65, 2.48), color="#0E7490")
    draw_arrow(ax, (9.50, 2.48), (9.90, 2.48), color="#B45309", label="$+\\mathbf{c}_{10m}$")
    draw_arrow(ax, (12.85, 2.48), (13.25, 2.48), color="#15803D", label="$\\hat{\\mathcal{P}}^{(k)}_{30}$")
    # Recurrent loop arrow from Recurrent PTv3 back to Advection for next chunk m -> m+1
    draw_arrow(
        ax,
        (11.35, 1.15),
        (4.85, 1.15),
        color="#15803D",
        lw=1.8,
        rad=-0.16,
        label="Autoregressive Chunk Loop ($m = 1 \\to 2 \\to 3 \\to 4$): Advect $\\hat{\\mathcal{P}}_{10m}$ + Carry Latent $\\mathbf{h}^{\\mathrm{lat}}_{10m}$",
        label_offset=(0.0, -0.46),
        label_size=8.0,
    )

    OUT_COMP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_COMP, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def build_detail_figure() -> None:
    fig, ax = plt.subplots(figsize=(16.5, 10.6), dpi=220)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    ax.text(
        8.25,
        10.28,
        "Detailed Stage-by-Stage Module Architecture & Scientific Control Design (Stages A–D)",
        ha="center",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color="#0F172A",
    )

    # Quadrant 1 (Top-Left): Stage A
    draw_zone(
        ax,
        0.25,
        5.45,
        7.85,
        4.50,
        "Stage A — Multi-Lab Benchmark & Zero-Shot Advection Diagnosis",
        "8 DROID shards (13 labs) | Official test split + expert_confidence + 3D Chamfer",
        bg="#F8FAFC",
        border="#0E7490",
    )
    draw_box(
        ax,
        0.50,
        7.45,
        3.45,
        1.65,
        "Coordinate & Visual Persistence",
        "World frame $\\mathbf{X}^{\\mathrm{w}}_t = \\mathbf{X}^{\\mathrm{c}}_t - \\mathbf{s}_m$\nCache $t=0$ DINOv3 $\\mathbf{h}^{\\mathrm{vis}}_0 \\in \\mathbb{R}^{N_s \\times 128}$\nRe-center with $\\mathcal{R}_{10m}$ at each chunk",
        facecolor="#FFFFFF",
        edgecolor="#0E7490",
    )
    draw_box(
        ax,
        4.35,
        7.45,
        3.50,
        1.65,
        "Drift & Quasi-Static Audit",
        "Measure $H \\in \\{10, 20, 30, 40\\}$ drift\nVerify $\\cos(\\mathbf{v}_{10}, \\Delta\\mathbf{X}^{\\mathrm{GT}}_{10\\to 20}) < 0$\nCompare vs. Fresh-Camera Ceiling",
        facecolor="#ECFEFF",
        edgecolor="#0E7490",
    )
    draw_box(
        ax,
        0.50,
        5.70,
        7.35,
        1.35,
        "Dual Leak-Free Evaluation Protocol (Unseen Official Test Episodes)",
        "1) Stitched Mover $L_2$ Error (cm) on confidence-verified active tracks ($\\|\\Delta\\mathbf{X}\\|_2 > 1.5$ cm)\n2) Full-Cloud Bidirectional 3D Chamfer Distance (cm) against ground-truth chunk point clouds",
        facecolor="#F1F5F9",
        edgecolor="#475569",
    )
    draw_arrow(ax, (3.95, 8.28), (4.35, 8.28), color="#0E7490")

    # Quadrant 2 (Top-Right): Stage B
    draw_zone(
        ax,
        8.40,
        5.45,
        7.85,
        4.50,
        "Stage B — Kinematic Geometry & Contact-Coupling History Adapter",
        "Replaces naive Newton velocity with quasi-static gripper-object attachment cues",
        bg="#FFFBEB",
        border="#B45309",
    )
    draw_box(
        ax,
        8.65,
        7.45,
        3.45,
        1.65,
        "Exact Kinematic Transport",
        "Local $k$-NN Kabsch SVD Rotation\n$\\mathbf{n}^{(m)}_i = R^{\\mathrm{SVD}}_i \\mathbf{n}^{(m-1)}_i$\nExact $\\mathrm{dist2robot}(\\hat{\\mathcal{P}}_{10m}, \\mathcal{R}_{10m:10(m+1)})$",
        facecolor="#FFFFFF",
        edgecolor="#B45309",
    )
    draw_box(
        ax,
        12.50,
        7.45,
        3.50,
        1.65,
        "ContactHistoryEncoder ($\\mathbf{c}_{10m}$)",
        "Min dist $\\min_{t \\in [7..10]} d^{\\mathrm{rob}}_i(t)$\nCo-motion $\\exp(-\\|\\Delta\\hat{\\mathbf{x}}_i - \\Delta\\mathbf{r}_{\\mathrm{nn}}\\|_2 / \\tau)$\nGripper close-latch & displacement",
        facecolor="#FEF3C7",
        edgecolor="#B45309",
    )
    draw_box(
        ax,
        8.65,
        5.70,
        7.35,
        1.35,
        "Zero-Initialized Residual Injection (Frozen PTv3 & DINOv3)",
        "$\\tilde{\\mathbf{h}}^{\\mathrm{in}}_{10m} = \\mathrm{SceneProj}(\\mathbf{h}^{\\mathrm{vis}}_0, \\mathbf{f}^{\\mathrm{kin}}_{10m}) + \\alpha \\cdot \\mathrm{MLP}_{\\mathrm{contact}}(\\mathbf{c}_{10m}), \\quad \\alpha_{\\mathrm{init}} = 0$\nIsolates explicit physical contact-state gain vs. naive velocity ablation ($\\mathbf{v}_{10}$)",
        facecolor="#FFFFFF",
        edgecolor="#92400E",
    )
    draw_arrow(ax, (12.10, 8.28), (12.50, 8.28), color="#B45309")

    # Quadrant 3 (Bottom-Left): Stage C
    draw_zone(
        ax,
        0.25,
        0.45,
        7.85,
        4.65,
        "Stage C — Gated Latent Carry-Over & Unrolled Rollout Training",
        "Backpropagates through 128-D PTv3 latents while detaching non-differentiable voxel coords",
        bg="#F0FDF4",
        border="#15803D",
        title_size=9.9,
    )
    draw_box(
        ax,
        0.50,
        2.55,
        3.45,
        1.70,
        "GRU-Gated Latent Carry-Over",
        "Extract PTv3 $\\mathbf{h}^{\\mathrm{lat}}_{10m} \\in \\mathbb{R}^{N_s \\times 128}$\nGate $\\mathbf{z}_m = \\sigma(W_z [\\tilde{\\mathbf{h}}^{\\mathrm{in}}_{10m}, \\mathbf{h}^{\\mathrm{lat}}_{10m}])$\nFuse $(1 - \\mathbf{z}_m)\\tilde{\\mathbf{h}}^{\\mathrm{in}} + \\mathbf{z}_m \\mathrm{MLP}(\\mathbf{h}^{\\mathrm{lat}})$",
        facecolor="#DCFCE7",
        edgecolor="#15803D",
    )
    draw_box(
        ax,
        4.35,
        2.55,
        3.50,
        1.70,
        "2/3-Chunk Unrolled Snap-Back",
        "Coords $\\hat{\\mathbf{X}}_{10m} \\leftarrow \\mathrm{sg}(\\hat{\\mathbf{X}}_{10m})$ (Sched. Samp.)\nTarget $\\Delta\\mathbf{X}^* = \\mathbf{X}^{\\mathrm{GT}}_{10(m+1)} - \\mathrm{sg}(\\hat{\\mathbf{X}}_{10m})$\nPulls lagging grasped points back",
        facecolor="#FFFFFF",
        edgecolor="#15803D",
    )
    draw_box(
        ax,
        0.50,
        0.70,
        7.35,
        1.50,
        "De-Confounded Scientific Control: Single-Chunk FT vs. Multi-Chunk Unrolled",
        "Control trains the EXACT same PTv3 Norm/FiLM/LoRA budget solely on 1-chunk ($T=10$) DROID loss.\nComparing Stage C against Single-Chunk FT + Zero-Shot AR isolates true multi-chunk state gain.",
        facecolor="#ECFDF5",
        edgecolor="#047857",
        badge="CRITICAL CONTROL",
        badge_bg="#047857",
    )
    draw_arrow(ax, (3.95, 3.40), (4.35, 3.40), color="#15803D")

    # Quadrant 4 (Bottom-Right): Stage D
    draw_zone(
        ax,
        8.40,
        0.45,
        7.85,
        4.65,
        "Stage D — Conditional Diffusion Policy & Best-of-K Reranking",
        "External-camera visuomotor policy generates multimodal 30-step actions; WM selects Top-1",
        bg="#EEF2FF",
        border="#4338CA",
        title_size=9.9,
    )
    draw_box(
        ax,
        8.65,
        2.55,
        3.45,
        1.70,
        "1D-UNet Diffusion Policy",
        "Obs: Pooled DINOv3 + $\\mathcal{P}_0$ + $(\\mathbf{q}_0, g_0)$\nDDIM samples $K = 16$ trajectories\n$\\hat{\\mathbf{A}}^{(k)}_{0:30} \\in \\mathbb{R}^{31 \\times 8}$ (7 joints + grip)",
        facecolor="#FFFFFF",
        edgecolor="#4338CA",
    )
    draw_box(
        ax,
        12.50,
        2.55,
        3.50,
        1.70,
        "FK + 3-Chunk WM Scoring",
        "TorchRobotSampler $\\to \\mathcal{R}^{(k)}_{0:30}$\n3-Chunk Rollout $\\to \\hat{\\mathcal{P}}^{(k)}_{30}$\nScore $\\mathcal{J}_k = \\mathrm{Chamfer} / L_2(\\hat{\\mathcal{P}}^{(k)}_{30}, \\mathcal{G}_{30})$",
        facecolor="#E0E7FF",
        edgecolor="#4338CA",
    )
    draw_box(
        ax,
        8.65,
        0.70,
        7.35,
        1.50,
        "Downstream Planning Comparison on Unseen Official Test Episodes",
        "Compare Pass@1 (Policy Only) vs. Single-Chunk Myopic ($H=10$) vs. Vanilla 3-Chunk AR ($H=30$)\nvs. Single-Chunk FT AR vs. Ours (Recurrent 3-Chunk AR) on Top-1 Joint/EE Error & Spearman $\\rho$",
        facecolor="#FFFFFF",
        edgecolor="#3730A3",
    )
    draw_arrow(ax, (12.10, 3.40), (12.50, 3.40), color="#4338CA")

    OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DETAIL, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


if __name__ == "__main__":
    build_comparison_figure()
    build_detail_figure()
    print(f"Saved {OUT_COMP}")
    print(f"Saved {OUT_DETAIL}")
