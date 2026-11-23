#!/usr/bin/env python3
"""Generate clean, math-formatted PNG architecture topology figures under docs/.

Outputs:
    docs/topology_comparison.png      -- High-level side-by-side comparison (Original vs. Co-Designed)
    docs/topology_modules_detail.png  -- Detailed data flow inside Stages A, B, C, and D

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


def draw_zone(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    bg: str,
    border: str,
    title_size: float = 10.0,
    sub_size: float = 8.1,
):
    zone = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=bg,
        edgecolor=border,
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(zone)
    ax.text(
        x + 0.22,
        y + h - 0.26,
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
            x + 0.22,
            y + h - 0.54,
            subtitle,
            ha="left",
            va="center",
            fontsize=sub_size,
            color="#475569",
            zorder=2,
        )


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#334155",
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    lw: float = 1.5,
    linestyle: str = "-",
    badge: str | None = None,
    badge_bg: str = "#1E293B",
    title_size: float = 9.4,
    body_size: float = 8.0,
    title_y_frac: float = 0.72,
    body_y_frac: float = 0.32,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(patch)

    if title and body:
        ax.text(
            x + w / 2,
            y + h * title_y_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.18,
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
    elif body:
        ax.text(
            x + w / 2,
            y + h / 2,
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
            linespacing=1.2,
            zorder=4,
        )

    if badge:
        # Strip math delimiters for approximate width calculation
        plain = badge.replace("$", "").replace("\\mathbf{", "").replace("\\mathrm{", "").replace("}", "")
        bw = max(len(plain) * 0.10 + 0.30, 1.05)
        bh = 0.25
        bx = x + w - bw - 0.10
        by = y + h - bh * 0.52
        bpatch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.01,rounding_size=0.07",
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
            fontsize=6.9,
            fontweight="bold",
            color="white",
            zorder=6,
        )


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.6,
    rad: float = 0.0,
    linestyle: str = "-",
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_size: float = 7.6,
):
    arrow = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.0,head_width=3.8",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=6,
    )
    ax.add_patch(arrow)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.16)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=label_size,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=color, linewidth=0.6, alpha=0.97),
            zorder=7,
        )


def draw_polyline_arrow(
    ax,
    pts: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.6,
    linestyle: str = "-",
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_size: float = 7.6,
):
    for i in range(len(pts) - 2):
        ax.plot(
            [pts[i][0], pts[i + 1][0]],
            [pts[i][1], pts[i + 1][1]],
            color=color,
            linewidth=lw,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=5,
        )
    draw_arrow(
        ax,
        pts[-2],
        pts[-1],
        color=color,
        lw=lw,
        linestyle=linestyle,
        label=label,
        label_pos=label_pos,
        label_size=label_size,
    )


def build_comparison_diagram():
    """Figure 1: High-level comparison — Original PointWorld vs. Our Co-Designed Architecture."""
    fig, ax = plt.subplots(figsize=(18.0, 9.6), dpi=300)
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header
    ax.text(
        9.0,
        9.22,
        "PointWorld Inference Architecture: Original Baseline vs. Our Co-Designed System",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        9.0,
        8.84,
        r"Evaluating $K$ candidate actions from one $t=0$ observation: neutral gray blocks stay untouched; colored blocks show our replacements",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#475569",
    )

    # =========================================================================
    # TOP ROW: ORIGINAL PRETRAINED POINTWORLD (y = 5.10 .. 8.35)
    # =========================================================================
    draw_zone(
        ax, 0.30, 5.15, 17.40, 3.25,
        r"ORIGINAL PRETRAINED POINTWORLD  (Sequential Rollout: $K$ Separate Passes, Batch = 1)",
        r"Bottleneck 1: Re-runs 303M DINOv3 $K$ times on identical RGB frames   |   Bottleneck 2: Runs 3D U-Net one action at a time over all $\sim$10k fine points",
        bg="#F8FAFC", border="#64748B",
    )

    # Box 1: Inputs (x=0.55..3.35)
    draw_box(
        ax, 0.55, 5.50, 2.85, 1.95,
        r"Inputs at $t=0$",
        r"• RGB-D views + $\mathbf{S}_0$ ($M_0$ pts)" + "\n"
        r"• $K$ candidate robot" + "\n"
        r"  trajectories $\mathbf{A}^{(1 \dots K)}$" + "\n"
        r"  (full arm, ~2,100 pts/action)",
        facecolor="#F1F5F9", edgecolor="#64748B",
        title_y_frac=0.80, body_y_frac=0.38,
    )

    # Box 2: DINOv3 x K (x=3.85..7.10)
    draw_box(
        ax, 3.85, 5.50, 3.30, 1.95,
        r"2D Visual Encoder ($\times K$)",
        r"Frozen DINOv3 ViT-L/16 (85.6%)" + "\n"
        r"+ 3D-to-2D projection" + "\n"
        r"Repeated $K$ times sequentially" + "\n"
        r"Cost: $O(K)$ redundant passes",
        facecolor="#FEE2E2", edgecolor="#DC2626",
        badge=r"WASTED $\times K$", badge_bg="#DC2626",
        title_y_frac=0.78, body_y_frac=0.36,
    )

    # Box 3: Uncompressed Scene Cloud (x=7.60..10.95)
    draw_box(
        ax, 7.60, 5.50, 3.35, 1.95,
        "Scene Point Representation",
        r"All $\sim$10,000 fine ($1.5\,\mathrm{cm}$) pts" + "\n"
        r"(95%–99% static tabletop/BG)" + "\n\n"
        r"Naive distance drop creates holes",
        facecolor="#FEF2F2", edgecolor="#DC2626",
        badge="95% STATIC", badge_bg="#B91C1C",
        title_y_frac=0.78, body_y_frac=0.36,
    )

    # Box 4: PTv3 x K (x=11.40..14.95)
    draw_box(
        ax, 11.40, 5.50, 3.55, 1.95,
        r"3D Dynamics Backbone ($\times K$)",
        r"PTv3 + SparseConv U-Net ($B=1$)" + "\n"
        r"Called $K$ times in FP32/sequential" + "\n"
        r"(Duplicate voxel hash jitter $\sim$4 cm)" + "\n"
        r"Launch-bound: ~125 ms/action",
        facecolor="#FEE2E2", edgecolor="#DC2626",
        badge=r"SLOW $B=1$", badge_bg="#DC2626",
        title_y_frac=0.78, body_y_frac=0.36,
    )

    # Box 5: Outputs (x=15.40..17.45)
    draw_box(
        ax, 15.40, 5.50, 2.05, 1.95,
        "Predicted Flow",
        r"10-step 3D flow" + "\n"
        r"$\Delta \widehat{\mathbf{X}}_{1:10}$" + "\n\n"
        r"$K=8$: 864 ms" + "\n"
        r"$K=16$: 1,974 ms",
        facecolor="#F1F5F9", edgecolor="#64748B",
        title_y_frac=0.78, body_y_frac=0.36,
    )

    draw_arrow(ax, (3.40, 6.48), (3.85, 6.48), color="#64748B")
    draw_arrow(ax, (7.15, 6.48), (7.60, 6.48), color="#DC2626")
    draw_arrow(ax, (10.95, 6.48), (11.40, 6.48), color="#DC2626")
    draw_arrow(ax, (14.95, 6.48), (15.40, 6.48), color="#64748B")

    # =========================================================================
    # VERTICAL REPLACEMENT ARROWS IN MIDDLE CORRIDOR (y = 4.45 .. 5.15)
    # =========================================================================
    draw_arrow(
        ax, (5.50, 5.15), (5.50, 4.40),
        color="#1D4ED8", lw=1.8, linestyle="--",
        label="Stage A replaces", label_pos=(5.50, 4.78),
    )
    draw_arrow(
        ax, (9.28, 5.15), (9.28, 4.40),
        color="#047857", lw=1.8, linestyle="--",
        label="Stages B & C replace", label_pos=(9.28, 4.78),
    )
    draw_arrow(
        ax, (13.18, 5.15), (13.18, 4.40),
        color="#B45309", lw=1.8, linestyle="--",
        label="Stages A & D upgrade", label_pos=(13.18, 4.78),
    )

    # =========================================================================
    # BOTTOM ROW: OUR CO-DESIGNED ARCHITECTURE (y = 1.05 .. 4.40)
    # =========================================================================
    draw_zone(
        ax, 0.30, 1.05, 17.40, 3.35,
        r"OUR CO-DESIGNED ARCHITECTURE  (Stage A: $O(1)$ Visual Cache + $K$-Batching  |  Stages B–D: Router + Super-Token Merging + Distillation)",
        r"Full-arm robot tokens stay 100% unpruned; only redundant 2D vision passes & dense static background points are compressed",
        bg="#F0FDF4", border="#15803D",
    )

    # Box 1: Same Inputs (gray = unchanged!)
    draw_box(
        ax, 0.55, 1.40, 2.85, 2.00,
        r"Same Inputs at $t=0$",
        r"• Same RGB-D & $\mathbf{S}_0$" + "\n"
        r"• Same $K$ trajectories" + "\n"
        r"  $\mathbf{A}^{(1 \dots K)}$ (100% of" + "\n"
        r"  full arm kept untouched)",
        facecolor="#F1F5F9", edgecolor="#64748B",
        badge="UNCHANGED", badge_bg="#64748B",
        title_y_frac=0.78, body_y_frac=0.35,
    )

    # Box 2: Stage A Visual Cache (Blue)
    draw_box(
        ax, 3.85, 1.40, 3.30, 2.00,
        r"[Stage A] Visual Cache ($\times 1$)",
        r"Frozen DINOv3 + 3D projection" + "\n"
        r"run ONCE per observation (~30 ms)" + "\n"
        r"Caches $\mathbf{h}_{\mathrm{vis}}$; broadcasts to" + "\n"
        r"all $K$ actions in parallel",
        facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=1.8,
        badge=r"$O(1)$ IN $K$", badge_bg="#1D4ED8",
        title_y_frac=0.78, body_y_frac=0.35,
    )

    # Box 3: Stage B & C Multi-Res Router + Merger (Green)
    draw_box(
        ax, 7.60, 1.40, 3.35, 2.00,
        "[Stages B & C] Mixed-Res Cloud",
        r"Router $g_\phi$ + DINO affinity keeps" + "\n"
        r"active objects at fine $1.5\,\mathrm{cm}$;" + "\n"
        r"merges static BG into $6$–$8\,\mathrm{cm}$" + "\n"
        r"Super-Tokens (~75% fewer pts)",
        facecolor="#D1FAE5", edgecolor="#047857", lw=1.8,
        badge="NO HOLES", badge_bg="#047857",
        title_y_frac=0.78, body_y_frac=0.35,
    )

    # Box 4: Stage A & D Batched PTv3 (Amber)
    draw_box(
        ax, 11.40, 1.40, 3.55, 2.00,
        "[Stages A & D] Batched Backbone",
        r"Deterministic coalesced PTv3" + "\n"
        r"runs all $K$ actions together" + "\n"
        r"in BF16 ($\mathrm{Batch} = K$)" + "\n"
        r"+ Optional PTv3 self-distillation",
        facecolor="#FEF3C7", edgecolor="#B45309", lw=1.8,
        badge=r"BATCH = $K$", badge_bg="#B45309",
        title_y_frac=0.78, body_y_frac=0.35,
    )

    # Box 5: Accelerated Outputs (Teal/Amber)
    draw_box(
        ax, 15.40, 1.40, 2.05, 2.00,
        "Fast Output Flow",
        r"Unpooled $\Delta \widehat{\mathbf{X}}_{1:10}$" + "\n"
        r"for all $K$ actions" + "\n\n"
        r"$K=8$: 141 ms ($6.1\times$)" + "\n"
        r"$K=16$: 191 ms ($10.3\times$)",
        facecolor="#ECFDF5", edgecolor="#047857", lw=1.7,
        badge=r"UP TO 10.3$\times$", badge_bg="#065F46",
        title_y_frac=0.78, body_y_frac=0.35,
    )

    draw_arrow(ax, (3.40, 2.40), (3.85, 2.40), color="#1D4ED8")
    draw_arrow(ax, (7.15, 2.40), (7.60, 2.40), color="#047857", label=r"$\mathbf{h}_{\mathrm{vis}}$", label_pos=(7.38, 2.75))
    draw_arrow(ax, (10.95, 2.40), (11.40, 2.40), color="#B45309")
    draw_arrow(ax, (14.95, 2.40), (15.40, 2.40), color="#047857")

    # Legend / Bottom Note
    ax.text(
        9.0,
        0.52,
        r"Key Insight: At $B=1$, pruning scene points saves <1% runtime (118.7 $\rightarrow$ 117.9 ms) because 3D kernel launch overhead dominates. "
        r"Combining Stage A ($O(1)$ visual cache + $K$-batching) with Stage B/C token compression unlocks $6.1\times$–$10.3\times$ planning speedup.",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0),
    )

    OUT_COMP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_COMP, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_COMP}")


def build_detail_diagram():
    """Figure 2: Detailed data flow inside Stages A, B, C, and D with clean math notation."""
    fig, ax = plt.subplots(figsize=(18.4, 11.4), dpi=300)
    ax.set_xlim(0, 18.4)
    ax.set_ylim(0, 11.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        9.2,
        11.02,
        "Detailed Module Architecture & Data Flow (Stages A, B, C, and D)",
        ha="center",
        va="center",
        fontsize=13.8,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        9.2,
        10.66,
        r"Algebraic observation–action split (Stage A), hole-free Super-Token merging (Stage B), object-level salience routing (Stage C), and self-distillation (Stage D)",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#475569",
    )

    # =========================================================================
    # COLUMN 1: STAGE A — OBSERVATION-ACTION FACTORIZATION (x = 0.30 .. 5.20)
    # =========================================================================
    draw_zone(
        ax, 0.30, 4.55, 4.90, 5.70,
        "STAGE A · Observation–Action Split",
        r"Lossless separation of $t=0$ vision from $K$ actions",
        bg="#EFF6FF", border="#1D4ED8",
    )

    draw_box(
        ax, 0.55, 8.35, 4.40, 1.15,
        r"1. $t=0$ Multi-View RGB-D & Pool $\mathbf{S}_0$",
        r"2 camera views ($180 \times 320$) + initial bounds filter" + "\n"
        r"Yields leak-free initial scene pool $\mathbf{S}_0$ ($M_0 \leq 12\text{k}$ pts)",
        facecolor="#DBEAFE", edgecolor="#2563EB",
    )

    draw_box(
        ax, 0.55, 6.68, 4.40, 1.25,
        r"2. One-Time Visual Encoding ($\sim$30 ms)",
        r"Frozen DINOv3 (303.2M) + 3D$\rightarrow$2D projection" + "\n"
        r"Caches visual embedding $\mathbf{h}_{\mathrm{vis}} \in \mathbb{R}^{1 \times M_0 \times 128}$" + "\n"
        r"and static geometry projection $\mathbf{W}_{\mathrm{stat}} \mathbf{f}_{\mathrm{stat}}$",
        facecolor="#FFFFFF", edgecolor="#1D4ED8", lw=1.7,
        badge=r"RUN ONCE", badge_bg="#1D4ED8",
        title_y_frac=0.76, body_y_frac=0.33,
    )

    draw_box(
        ax, 0.55, 4.82, 4.40, 1.40,
        r"3. Per-Action Kinematics Delta ($K$ Actions)",
        r"Full-arm trajectories $\mathbf{A}^{(1 \dots K)}$ ($T=11$, ~2,100 pts/act)" + "\n"
        r"Computes distance to robot & gripper state $\mathbf{f}_{\mathrm{act}}^{(k)}$" + "\n"
        r"Fuses: $\mathbf{h}_i^{(k)} = \phi(\mathbf{h}_{\mathrm{vis}, i},\; \mathbf{W}_{\mathrm{act}} \mathbf{f}_{\mathrm{act}, i}^{(k)})$",
        facecolor="#DBEAFE", edgecolor="#1E40AF", lw=1.7,
        badge="100% ARM KEPT", badge_bg="#059669",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_arrow(ax, (2.75, 8.35), (2.75, 7.93), color="#1D4ED8")
    draw_arrow(ax, (2.75, 6.68), (2.75, 6.22), color="#1D4ED8")

    # =========================================================================
    # COLUMN 2: STAGE C & STAGE B — ROUTING & MERGING (x = 5.75 .. 12.15)
    # =========================================================================
    draw_zone(
        ax, 5.75, 4.55, 6.40, 5.70,
        "STAGES C & B · Salience Routing & Multi-Res Merging",
        r"Stage B tests merging alone; Stage C adds learnable object routing",
        bg="#ECFDF5", border="#047857",
    )

    draw_box(
        ax, 6.00, 8.05, 5.90, 1.45,
        r"[Stage C] Learnable Salience Router $g_\phi$ (~33K params)",
        r"• Lightweight 2-layer MLP reads fused features $\mathbf{h}_i^{(k)} \in \mathbb{R}^{128}$" + "\n"
        r"  (jointly sees DINOv3 object semantics + future robot trajectory)" + "\n"
        r"• Outputs interaction probability $s_i = \sigma(g_\phi(\mathbf{h}_i^{(k)})) \in [0, 1]$",
        facecolor="#FFFFFF", edgecolor="#047857", lw=1.7,
        badge="< 0.2 ms", badge_bg="#047857",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_box(
        ax, 6.00, 6.42, 5.90, 1.25,
        "[Stage C] 1-Hop DINOv3 Cosine Affinity Propagation",
        r"Propagates salience across locally connected surfaces with high" + "\n"
        r"DINOv3 similarity: $\tilde{s}_i = \max\!\left(s_i,\; \max_{j \in \mathcal{N}(i)}\; \cos(\mathbf{v}_i, \mathbf{v}_j)\, s_j\right)$" + "\n"
        r"Covers entire rigid objects & tools even > 60 cm from gripper",
        facecolor="#FFFFFF", edgecolor="#047857", lw=1.6,
        badge="PARAM-FREE", badge_bg="#0F766E",
        title_y_frac=0.77, body_y_frac=0.32,
    )

    draw_box(
        ax, 6.00, 4.82, 5.90, 1.25,
        "[Stage B] Multi-Resolution Super-Token Merger",
        r"• Fine Foreground ($\tilde{s}_i$ top-$k$ + shared $\mathcal{Q}$): keep native $1.5\,\mathrm{cm}$ pts" + "\n"
        r"• Static Tabletop / Far BG: mean-pool into $6$–$8\,\mathrm{cm}$ Super-Tokens" + "\n"
        r"Preserves spatial bounds & obstacle volume with ~75% fewer tokens",
        facecolor="#A7F3D0", edgecolor="#065F46", lw=1.8,
        badge="HOLE-FREE", badge_bg="#065F46",
        title_y_frac=0.77, body_y_frac=0.32,
    )

    # Connect Stage A -> Stage C -> Stage B
    draw_polyline_arrow(
        ax,
        [(4.95, 5.52), (5.34, 5.52), (5.34, 8.92), (6.00, 8.92)],
        color="#1E40AF", lw=1.7,
        label=r"$\mathbf{h}^{(k)}$", label_pos=(5.34, 7.20),
    )
    draw_arrow(ax, (8.95, 8.05), (8.95, 7.67), color="#047857")
    draw_arrow(ax, (8.95, 6.42), (8.95, 6.07), color="#047857")

    # =========================================================================
    # COLUMN 3: STAGE A/D — BATCHED 3D BACKBONE (x = 12.70 .. 18.10)
    # =========================================================================
    draw_zone(
        ax, 12.70, 4.55, 5.40, 5.70,
        "STAGES A & D · Batched 3D Dynamics Backbone",
        r"Deterministic sparse convolution + BF16 $K$-action batching",
        bg="#FFFBEB", border="#B45309",
    )

    draw_box(
        ax, 12.95, 8.20, 4.90, 1.28,
        r"Batched Mixed-Res Input ($\mathrm{Batch} = K$)",
        r"Fine object pts ($1.5\,\mathrm{cm}$) + BG Super-Tokens ($6$–$8\,\mathrm{cm}$)" + "\n"
        r"Concatenated with 100% of full-arm robot tokens" + "\n"
        r"$\mathbf{A}^{(1 \dots K)}$ ($\sim$2,100 robot pts/action)",
        facecolor="#FEF3C7", edgecolor="#D97706",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_box(
        ax, 12.95, 6.50, 4.90, 1.32,
        r"Coalesced PTv3 + SparseConv U-Net (50.4M)",
        r"Mean-coalesced $3 \times 3 \times 3$ SubMConv3d eliminates" + "\n"
        r"duplicate-voxel GPU hash races ($\sim 4\,\mathrm{cm} \rightarrow 0\,\mathrm{cm}$)" + "\n"
        r"5-stage encoder + 4-stage decoder in BF16",
        facecolor="#FFFFFF", edgecolor="#B45309", lw=1.8,
        badge="DETERMINISTIC", badge_bg="#B45309",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_box(
        ax, 12.95, 4.82, 4.90, 1.30,
        r"Super-Token Unpool & 10-Step Flow Head",
        r"Maps Super-Tokens back to original point IDs" + "\n"
        r"+ Skip & global robot FiLM modulation" + "\n"
        r"Outputs $\Delta \widehat{\mathbf{X}}_{1:10}^{(k)}$ & uncertainty for all $K$ actions",
        facecolor="#FDE68A", edgecolor="#92400E",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    # Route Mixed-Res Cloud from Stage B -> Stage III top box
    draw_polyline_arrow(
        ax,
        [(11.90, 5.44), (12.42, 5.44), (12.42, 8.84), (12.95, 8.84)],
        color="#065F46", lw=1.8,
        label="Mixed-Res\nCloud", label_pos=(12.42, 7.15),
    )
    # Route Unpruned Robot Arm Tokens from Stage A -> Stage III top box via top corridor
    draw_polyline_arrow(
        ax,
        [(2.75, 4.82), (2.75, 4.25), (12.56, 4.25), (12.56, 8.50), (12.95, 8.50)],
        color="#059669", lw=1.6, linestyle="--",
        label=r"100% Full-Arm Robot Tokens $\mathbf{A}^{(1 \dots K)}$ (Unpruned)", label_pos=(7.80, 4.25),
    )
    draw_arrow(ax, (15.40, 8.20), (15.40, 7.82), color="#B45309")
    draw_arrow(ax, (15.40, 6.50), (15.40, 6.12), color="#B45309")

    # =========================================================================
    # BOTTOM ZONE: STAGE D — OFFLINE TRAINING & SELF-DISTILLATION (y = 1.25 .. 3.85)
    # =========================================================================
    draw_zone(
        ax, 0.30, 1.25, 17.80, 2.55,
        "STAGE D (Offline) · Training Router (Stage C) & Mixed-Resolution PTv3 Self-Distillation (Stage D)",
        r"Uses the 808 already-restored local DROID train clips (0% overlap with dev/eval); DINOv3 (303.2M) stays 100% frozen",
        bg="#FAF5FF", border="#6D28D9",
    )

    draw_box(
        ax, 0.55, 1.50, 4.40, 1.52,
        "Local Train Split (808 Clips)",
        r"From restored shard-000282 HDF5 files" + "\n"
        r"Provides GT moving masks + full-cloud" + "\n"
        r"Teacher reference $\Delta \widehat{\mathbf{X}}_{\mathrm{teacher}}$",
        facecolor="#F3E8FF", edgecolor="#7C3AED",
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_box(
        ax, 5.45, 1.50, 5.75, 1.52,
        r"Train Salience Router $g_\phi$ ($\sim$10 min)",
        r"Binary / soft supervision from GT motion + foreground masks" + "\n"
        r"Teaches $g_\phi$ to distinguish rigid objects & tools from static tabletop" + "\n"
        r"and stationary robot base links",
        facecolor="#FFFFFF", edgecolor="#6D28D9", lw=1.6,
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_box(
        ax, 11.70, 1.50, 6.15, 1.52,
        "Teacher–Student Mixed-Res PTv3 Adaptation",
        r"Teacher (100% uniform $1.5\,\mathrm{cm}$ cloud) $\rightarrow$ Student (mixed $1.5\,\mathrm{cm} / 6\,\mathrm{cm}$)" + "\n"
        r"Lightly tunes only PTv3 LayerNorm / LoRA / SubMConv3d so $3 \times 3 \times 3$" + "\n"
        r"sparse kernels handle fine-to-coarse boundaries cleanly",
        facecolor="#EDE9FE", edgecolor="#5B21B6", lw=1.6,
        title_y_frac=0.77, body_y_frac=0.33,
    )

    draw_arrow(ax, (4.95, 2.26), (5.45, 2.26), color="#6D28D9")
    draw_arrow(ax, (11.20, 2.26), (11.70, 2.26), color="#5B21B6")

    # Connect offline weights cleanly upward
    draw_polyline_arrow(
        ax,
        [(8.32, 3.02), (8.32, 3.96), (5.60, 3.96), (5.60, 8.38), (6.00, 8.38)],
        color="#6D28D9", lw=1.4, linestyle=":",
        label=r"Trained $g_\phi$", label_pos=(6.95, 3.96),
    )
    draw_polyline_arrow(
        ax,
        [(15.40, 3.02), (15.40, 3.98), (18.22, 3.98), (18.22, 7.16), (17.85, 7.16)],
        color="#5B21B6", lw=1.5, linestyle=":",
        label="Adapted PTv3\nWeights", label_pos=(17.15, 3.98),
    )

    # Bottom Roadmap Bar (y = 0.20 .. 0.98)
    footer = FancyBboxPatch(
        (0.30, 0.20),
        17.80,
        0.78,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(footer)
    ax.text(
        9.2,
        0.59,
        r"Progressive Ablation Ladder:   "
        r"[0] Baselines (Full / Uniform / Heuristic Drop)   $\rightarrow$   "
        r"[A] Visual Cache + BF16 $K$-Batching ($4.4\times$–$7.3\times$)   $\rightarrow$   "
        r"[B] Zero-Shot Super-Token Merge   $\rightarrow$   "
        r"[C] + Router $g_\phi$ & Affinity   $\rightarrow$   "
        r"[D] + Self-Distillation ($6.1\times$–$10.3\times$)",
        ha="center",
        va="center",
        fontsize=6.95,
        fontweight="bold",
        color="#0F172A",
        zorder=3,
    )

    OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DETAIL, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_DETAIL}")


if __name__ == "__main__":
    build_comparison_diagram()
    build_detail_diagram()
