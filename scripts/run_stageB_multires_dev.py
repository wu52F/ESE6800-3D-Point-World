#!/usr/bin/env python3
"""Evaluate and benchmark Stage B zero-shot multi-resolution Super-Token merging."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ["WANDB_MODE"] = "disabled"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_environment import CACHE_DIRS, save_report


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cuda_time_ms(fn, warmup: int, repeats: int) -> dict:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "min_ms": float(np.min(times)),
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
    }


def _aggregate_method_rows(
    clips: list[dict], section: str, method_names: list[str], full_key: str = "stageA_full"
) -> dict:
    summary = {}
    for name in method_names:
        rows = [c[section][name] for c in clips]
        full_rows = [c["controlled"][full_key] for c in clips]
        mean_l2 = float(np.mean([r["mover_l2_mean_cm"] for r in rows]))
        final_l2 = float(np.mean([r["mover_l2_final_cm"] for r in rows]))
        full_mean = float(np.mean([r["mover_l2_mean_cm"] for r in full_rows]))
        entry = {
            "mover_l2_mean_cm": mean_l2,
            "mover_l2_final_cm": final_l2,
            "delta_vs_full_cm": float(mean_l2 - full_mean),
            "avg_fg_tokens": float(np.mean([r["fg_tokens"] for r in rows])),
            "avg_super_tokens": float(np.mean([r["super_tokens"] for r in rows])),
            "avg_scene_tokens": float(np.mean([r["scene_tokens"] for r in rows])),
        }
        if any("unique_voxels" in r for r in rows):
            entry["avg_unique_voxels"] = float(
                np.mean([r["unique_voxels"] for r in rows if "unique_voxels" in r])
            )
            entry["avg_attention_windows"] = float(
                np.mean([r["attention_windows"] for r in rows if "attention_windows" in r])
            )
        summary[name] = entry
    return summary


def generate_figures(summary: dict, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: Query-Blind Drop vs. Super-Token Merge Accuracy
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    full_val = summary["controlled_summary"]["stageA_full"]["mover_l2_mean_cm"]
    blind = summary["query_blind_summary"]

    groups = ["Uniform-25%", "Action-Hard-25%", "Action-SoftExp-25%"]
    prefixes = ["blind_uniform25", "blind_hard25", "blind_soft25"]
    variants = [
        ("drop_nn", "Drop-NN (No Merge)", "#DC2626"),
        ("merge_8cm", "Merge 8 cm Super-Tokens", "#60A5FA"),
        ("merge_6cm", "Merge 6 cm Super-Tokens", "#059669"),
        ("merge_3cm", "Merge 3 cm Super-Tokens", "#1D4ED8"),
    ]

    x = np.arange(len(groups))
    bw = 0.19
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    for (suffix, label, color), off in zip(variants, offsets):
        vals = [blind[f"{p}_{suffix}"]["mover_l2_mean_cm"] for p in prefixes]
        ax1.bar(x + off, vals, width=bw, color=color, label=label)
        for xi, val in zip(x + off, vals):
            txt_col = "#1D4ED8" if suffix == "merge_8cm" else color
            ax1.text(xi, val + 0.03, f"{val:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=txt_col)

    ax1.axhline(full_val, color="#0F172A", linestyle="--", linewidth=1.6,
                label=f"Stage A Full Cloud ({full_val:.3f} cm)")
    ax1.set_title("Query-Blind Routing: Drop vs. Floor-Anchored Merge")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel(r"5-Clip Shared-Query Mover $\ell_2$ Mean ($\mathrm{cm}$)")
    ax1.set_ylim(4.0, 5.85)
    ax1.legend(loc="upper right", fontsize=7.9, frameon=True, framealpha=0.95, ncol=2)

    # Right subplot: Per-Clip breakdown across near & distant clips
    clips = summary["clips"]
    clip_labels = [f"Clip {c['clip_index']}\n({c['mover_median_dist_cm']:.0f}cm)" for c in clips] + ["5-Clip Mean"]
    xc = np.arange(len(clip_labels))
    bw2 = 0.20
    offs2 = [-1.5 * bw2, -0.5 * bw2, 0.5 * bw2, 1.5 * bw2]

    series = [
        ("Stage A Full (100% Scene)", "#475569",
         [c["controlled"]["stageA_full"]["mover_l2_mean_cm"] for c in clips] + [full_val]),
        ("Blind Hard-25% Drop-NN", "#DC2626",
         [c["query_blind"]["blind_hard25_drop_nn"]["mover_l2_mean_cm"] for c in clips] + [blind["blind_hard25_drop_nn"]["mover_l2_mean_cm"]]),
        ("Blind Hard-25% + 6 cm Merge", "#059669",
         [c["query_blind"]["blind_hard25_merge_6cm"]["mover_l2_mean_cm"] for c in clips] + [blind["blind_hard25_merge_6cm"]["mover_l2_mean_cm"]]),
        ("Blind Near-25% + 3 cm Merge", "#1D4ED8",
         [c["query_blind"]["blind_near25_merge_3cm"]["mover_l2_mean_cm"] for c in clips] + [blind["blind_near25_merge_3cm"]["mover_l2_mean_cm"]]),
    ]

    for (label, color, vals), off in zip(series, offs2):
        ax2.bar(xc + off, vals, width=bw2, color=color, label=label)
        for xi, val in zip(xc + off, vals):
            ax2.text(xi, val + 0.14, f"{val:.2f}", ha="center", va="bottom",
                     rotation=90, fontsize=7.0, color=color,
                     fontweight="bold" if color != "#475569" else "normal")

    ax2.set_title("Per-Clip Query-Blind Accuracy (Near vs. Distant Movers)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clip_labels, fontsize=8.3)
    ax2.set_ylabel(r"Shared-Query Mover $\ell_2$ Mean ($\mathrm{cm}$)")
    top_y2 = max(max(s[2]) for s in series) * 1.42
    ax2.set_ylim(0, max(11.4, top_y2))
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.95, ncol=2)

    near6_mean = blind["blind_near25_merge_6cm"]["mover_l2_mean_cm"]
    fig.suptitle(
        "Stage B Evaluation: Floor-Anchored & Stride-Matched Super-Tokens Beat Point Dropping (5 Dev Clips)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        f"Note: 0-floor Action-Near-25% + 6 cm Merge reaches {near6_mean:.2f} cm (Clips 3/5 SubMConv3d islanding), "
        f"eliminated by spatial anchors (Hard/Soft 6 cm: {blind['blind_hard25_merge_6cm']['mover_l2_mean_cm']:.2f} / "
        f"{blind['blind_soft25_merge_6cm']['mover_l2_mean_cm']:.2f} cm) or 3 cm stride-2 Super-Tokens "
        f"({blind['blind_near25_merge_3cm']['mover_l2_mean_cm']:.2f} cm).",
        ha="center",
        fontsize=8.3,
        color="#334155",
    )
    fig.tight_layout()
    p1 = fig_dir / "stageB_drop_vs_merge_accuracy.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Multi-Action K-Scaling Latency & 4-Stage Breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    scaling = summary["profiling"]["scaling"]
    ks = [r["k"] for r in scaling]
    r16 = scaling[-1]["modes"]

    line_specs = [
        ("stageA_full_batched",
         f"Stage A Full Batch (K=16: {r16['stageA_full_batched']['ms_per_action']:.1f} ms/act, {r16['stageA_full_batched']['speedup_vs_fp32_seq']:.2f}x)",
         "#475569", "--", "o"),
        ("stageB_merge_3cm_batched",
         f"Stage B Merge 3 cm (K=16: {r16['stageB_merge_3cm_batched']['ms_per_action']:.1f} ms/act, {r16['stageB_merge_3cm_batched']['speedup_vs_fp32_seq']:.2f}x)",
         "#1D4ED8", ":", "s"),
        ("stageB_merge_6cm_batched",
         f"Stage B Merge 6 cm (K=16: {r16['stageB_merge_6cm_batched']['ms_per_action']:.1f} ms/act, {r16['stageB_merge_6cm_batched']['speedup_vs_fp32_seq']:.2f}x)",
         "#059669", "-", "D"),
        ("stageB_merge_8cm_batched",
         f"Stage B Merge 8 cm (K=16: {r16['stageB_merge_8cm_batched']['ms_per_action']:.1f} ms/act, {r16['stageB_merge_8cm_batched']['speedup_vs_fp32_seq']:.2f}x)",
         "#0EA5E9", "-.", "^"),
    ]

    for mkey, label, color, ls, mk in line_specs:
        ys = [r["modes"][mkey]["ms_per_action"] for r in scaling]
        ax1.plot(ks, ys, color=color, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.2, label=label)
        if mkey == "stageA_full_batched":
            for xk, yv in zip(ks, ys):
                off = (14, 9) if xk == 1 else (0, 9)
                ax1.annotate(f"{yv:.1f}", (xk, yv), textcoords="offset points", xytext=off,
                             ha="center", fontsize=8.0, fontweight="bold", color=color)
        elif mkey == "stageB_merge_6cm_batched":
            for xk, yv in zip(ks, ys):
                off = (22, -14) if xk == 1 else (0, -14)
                ax1.annotate(f"{yv:.1f}", (xk, yv), textcoords="offset points", xytext=off,
                             ha="center", fontsize=8.0, fontweight="bold", color=color)

    ax1.set_title("Batched Multi-Action Amortized Latency (Stage A vs. Stage B)")
    ax1.set_xlabel(r"Candidate Action Trajectories $K$")
    ax1.set_ylabel(r"Latency per Action ($\mathrm{ms / action}$)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0, max(r["modes"]["stageA_full_batched"]["ms_per_action"] for r in scaling) * 1.24)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)

    # Right: Stacked 4-stage breakdown at K=8 and K=16
    target_ks = [k for k in (8, 16) if k in ks] or [ks[-1]]
    bar_labels, vis_v, kin_v, merge_v, ptv3_v = [], [], [], [], []
    for k_val in target_ks:
        row = next(r for r in scaling if r["k"] == k_val)
        for mkey, short in [
            ("stageA_full_batched", f"K={k_val}\nStage A Full"),
            ("stageB_merge_3cm_batched", f"K={k_val}\nMerge 3cm"),
            ("stageB_merge_6cm_batched", f"K={k_val}\nMerge 6cm"),
            ("stageB_merge_8cm_batched", f"K={k_val}\nMerge 8cm"),
        ]:
            bd = row["modes"][mkey]["breakdown_ms"]
            bar_labels.append(short)
            vis_v.append(bd["obs_vision_ms"])
            kin_v.append(bd["kinematics_ms"])
            merge_v.append(bd.get("merge_ms", 0.0))
            ptv3_v.append(bd["ptv3_backbone_ms"])

    xp = np.arange(len(bar_labels))
    w = 0.58
    b1 = np.array(vis_v)
    b2 = b1 + np.array(kin_v)
    b3 = b2 + np.array(merge_v)
    totals = b3 + np.array(ptv3_v)

    ax2.bar(xp, vis_v, width=w, color="#2563EB", label=r"Obs Vision ($O(1)$)")
    ax2.bar(xp, kin_v, width=w, bottom=b1, color="#0D9488", label="Kinematics Delta")
    ax2.bar(xp, merge_v, width=w, bottom=b2, color="#8B5CF6", label="Zero-Shot Select + Merge")
    ax2.bar(xp, ptv3_v, width=w, bottom=b3, color="#D97706", label="Batched Coalesced PTv3 + Unpool")

    for idx, tot in enumerate(totals):
        ax2.text(idx, tot + max(totals) * 0.02, f"{tot:.0f} ms", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#0F172A")

    ax2.set_title("4-Stage GPU Breakdown at K = 8 and K = 16 (Clip 2)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(bar_labels, fontsize=7.9)
    ax2.set_ylabel("GPU Batch Latency (ms)")
    ax2.set_ylim(0, max(totals) * 1.22)
    ax2.legend(loc="upper left", fontsize=7.9, frameon=True, framealpha=0.95)

    clip_pts = summary["profiling"]["scene_points"]
    rob_pts = summary["profiling"]["robot_points_per_action"]
    fig.suptitle(
        rf"Stage B Throughput & Operator Scaling on RTX 5090 (Clip 2: $M_0={clip_pts:,}$ Scene + ${rob_pts:,}$ Robot Pts/Act)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p2 = fig_dir / "stageB_latency_and_breakdown.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return [str(p1.relative_to(ROOT)), str(p2.relative_to(ROOT))]


def run(cli) -> int:
    import torch

    config_path = (ROOT / cli.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "configs/upstream.lock.json").read_text(encoding="utf-8"))
    upstream = ROOT / lock["model"]["path"]
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != lock["model"]["revision"]:
        raise ValueError("Upstream PointWorld revision differs from configs/upstream.lock.json")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--"], check=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run Stage B evaluation on a GPU-enabled terminal")

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/merging/stageB_dev"
    run_dir.mkdir(parents=True, exist_ok=True)
    for resource in ("assets", "stats"):
        link = run_dir / resource
        if not link.exists():
            link.symlink_to(os.path.relpath(upstream / resource, run_dir), target_is_directory=True)
    os.chdir(run_dir)

    torch.manual_seed(int(config["model_seed"]))
    np.random.seed(42)
    random.seed(42)
    torch.set_float32_matmul_precision("high")

    from dataset_components.dataloader import build_dataloader
    from evaluation.annotation import ConfidenceHelper
    from experiment.evaluate import query_targets, score_queries
    from experiment.factorized_inference import (
        batched_action_rollout,
        build_candidate_action_batch,
        compute_per_step_dist2robot,
        encode_observation_once,
    )
    from experiment.instrumentation import GeometryRecorder
    from experiment.point_budget_allocator import allocate_point_budget, compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model, model_inputs
    from experiment.query_points import select_query_indices
    from experiment.sparse_coalesce import DeterministicSparseConvolution
    from experiment.token_merger import batched_merged_rollout, indices_to_fg_mask

    model, args, _ = load_model(ROOT)
    dev_episodes = json.loads((ROOT / config["dataset_split"]).read_text(encoding="utf-8"))["episodes"]
    expected = {ep["wds_key"]: ep["episode_id"] for ep in dev_episodes}

    helper = ConfidenceHelper(args, "cuda", {"droid": args.data_dirs[0]}, [], None, model)
    files = helper.open_conf_files("test", "r")
    if files.get("droid") is None:
        raise ValueError("Released expert confidence file is required")

    dev_batches = []
    try:
        with initial_observation_pipeline():
            loader, _ = build_dataloader(args, mode="test", override_splits="test")
            for cpu_batch in loader:
                key = cpu_batch["__key__"][0]
                if key not in expected:
                    raise ValueError(f"Unexpected dev clip: {key}")
                batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
                helper.inject_confidence_mask(batch, files)
                dev_batches.append(batch)
    finally:
        helper.close_conf_files(files)

    if len(dev_batches) != len(expected):
        raise RuntimeError(f"Expected {len(expected)} dev clips, loaded {len(dev_batches)}")

    qcfg = config["query_config"]
    ratio = float(config["foreground_budget_ratio"])
    sampling_seed = int(config["sampling_seed"])
    use_bf16 = bool(config["use_bf16"])
    model_seed = int(config["model_seed"])
    default_selector = str(config.get("default_zero_shot_selector", "action_hard"))

    controlled_specs = [
        ("stageA_full", {"kind": "full"}),
        ("uniform25_drop", {"kind": "ctrl", "mode": "uniform", "coarse": None, "origin_lock": False}),
        ("uniform25_merge_8cm", {"kind": "ctrl", "mode": "uniform", "coarse": 0.08, "origin_lock": True}),
        ("uniform25_merge_6cm", {"kind": "ctrl", "mode": "uniform", "coarse": 0.06, "origin_lock": True}),
        ("uniform25_merge_3cm", {"kind": "ctrl", "mode": "uniform", "coarse": 0.03, "origin_lock": True}),
        ("hard25_drop", {"kind": "ctrl", "mode": "action_hard", "coarse": None, "origin_lock": False}),
        ("hard25_drop_origin_fixed", {"kind": "ctrl", "mode": "action_hard", "coarse": None, "origin_lock": True}),
        ("hard25_merge_8cm", {"kind": "ctrl", "mode": "action_hard", "coarse": 0.08, "origin_lock": True}),
        ("hard25_merge_6cm", {"kind": "ctrl", "mode": "action_hard", "coarse": 0.06, "origin_lock": True}),
        ("hard25_merge_3cm", {"kind": "ctrl", "mode": "action_hard", "coarse": 0.03, "origin_lock": True}),
    ]
    blind_specs = [
        ("blind_uniform25_drop_nn", {"selector": "uniform", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_uniform25_merge_8cm", {"selector": "uniform", "coarse": 0.08, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_uniform25_merge_6cm", {"selector": "uniform", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_uniform25_merge_3cm", {"selector": "uniform", "coarse": 0.03, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_hard25_drop_nn", {"selector": "action_hard", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_hard25_merge_8cm", {"selector": "action_hard", "coarse": 0.08, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_hard25_merge_6cm", {"selector": "action_hard", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_hard25_merge_3cm", {"selector": "action_hard", "coarse": 0.03, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_soft25_drop_nn", {"selector": "action_soft_exp", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_soft25_merge_8cm", {"selector": "action_soft_exp", "coarse": 0.08, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_soft25_merge_6cm", {"selector": "action_soft_exp", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_soft25_merge_3cm", {"selector": "action_soft_exp", "coarse": 0.03, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_near25_drop_nn", {"selector": "action_near", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_near25_merge_6cm", {"selector": "action_near", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_near25_merge_3cm", {"selector": "action_near", "coarse": 0.03, "drop_unpool": "zero", "origin_lock": True}),
    ]
    geom_tracked = {
        "stageA_full",
        "hard25_drop",
        "hard25_merge_8cm",
        "hard25_merge_6cm",
        "hard25_merge_3cm",
        "blind_hard25_merge_8cm",
        "blind_hard25_merge_6cm",
        "blind_hard25_merge_3cm",
        "blind_soft25_merge_6cm",
        "blind_near25_merge_6cm",
        "blind_near25_merge_3cm",
    }

    clip_records = []
    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for clip_idx, batch in enumerate(dev_batches):
            key = batch["__key__"][0]
            x0, robot = batch["scene_flows"][0, 0], batch["robot_flows"][0]
            Ns = len(x0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))
            rf1 = inp1["robot_flows"]
            rfeat1 = inp1["robot_features"]
            rex1 = inp1["robot_exists"]
            grip1 = inp1["scene_features"][0, 0, :1, 9:20].clone()
            act_sc1 = inp1["scene_features"][0, 0, :, 9:31].unsqueeze(0)

            distances = compute_min_dist_to_robot_chunked(x0, robot, qcfg["distance_chunk_size"])
            query = select_query_indices(
                distances,
                count=qcfg["count"],
                near_count=qcfg["near_count"],
                near_radius=qcfg["near_radius_m"],
                seed=qcfg["query_seed"],
            )
            target, mask = query_targets(batch, query)
            obs = encode_observation_once(model, inp1, use_bf16=use_bf16)

            mover_unique = mask.any(dim=0)
            mover_dists_cm = distances[query[mover_unique]] * 100.0
            mover_median_cm = float(mover_dists_cm.median()) if mover_dists_cm.numel() else 0.0

            fg_uniform = indices_to_fg_mask(
                allocate_point_budget(x0, robot, query, ratio, "uniform", seed=sampling_seed, distances=distances),
                Ns,
            )
            fg_hard = indices_to_fg_mask(
                allocate_point_budget(x0, robot, query, ratio, "action_hard", seed=sampling_seed, distances=distances),
                Ns,
            )
            fg_all = torch.ones((1, Ns), dtype=torch.bool, device="cuda")

            def _score_row(out_dict: dict) -> dict:
                sc = score_queries(out_dict["scene_flows"][0, 1:].index_select(1, query), target, mask)
                ms = out_dict["merge_stats"]
                return {
                    "mover_l2_mean_cm": sc["mover_l2_mean_cm"],
                    "mover_l2_final_cm": sc["mover_l2_final_cm"],
                    "fg_tokens": ms["fg_tokens"],
                    "super_tokens": ms["super_tokens"],
                    "scene_tokens": ms["scene_tokens"],
                    "eligible_unique_queries": sc["eligible_unique_queries"],
                }

            ctrl_res = {}
            for name, sp in controlled_specs:
                fg = fg_all if sp["kind"] == "full" else (fg_uniform if sp["mode"] == "uniform" else fg_hard)
                cv = None if sp["kind"] == "full" else sp["coarse"]
                ol = True if sp["kind"] == "full" else sp["origin_lock"]
                out = batched_merged_rollout(
                    model, obs, rf1, rfeat1, rex1, grip1,
                    fg_mask=fg, coarse_voxel_size=cv,
                    action_scene_features_k=act_sc1,
                    preserve_full_origin=ol, drop_unpool="zero", model_seed=model_seed,
                )
                row = _score_row(out)
                if name in geom_tracked:
                    with GeometryRecorder(model) as rec:
                        batched_merged_rollout(
                            model, obs, rf1, rfeat1, rex1, grip1,
                            fg_mask=fg, coarse_voxel_size=cv,
                            action_scene_features_k=act_sc1,
                            preserve_full_origin=ol, drop_unpool="zero", model_seed=model_seed,
                        )
                    st = rec.stats
                    row["unique_voxels"] = int(st["input_unique_voxels"])
                    row["attention_windows"] = int(sum(a["windows"] for a in st["attention"]))
                ctrl_res[name] = row

            blind_res = {}
            for name, sp in blind_specs:
                out = batched_merged_rollout(
                    model, obs, rf1, rfeat1, rex1, grip1,
                    selector=sp["selector"], budget_ratio=ratio,
                    coarse_voxel_size=sp["coarse"], sampling_seed=sampling_seed,
                    action_scene_features_k=act_sc1,
                    preserve_full_origin=sp["origin_lock"],
                    drop_unpool=sp["drop_unpool"], model_seed=model_seed,
                )
                row = _score_row(out)
                if name in geom_tracked:
                    with GeometryRecorder(model) as rec:
                        batched_merged_rollout(
                            model, obs, rf1, rfeat1, rex1, grip1,
                            selector=sp["selector"], budget_ratio=ratio,
                            coarse_voxel_size=sp["coarse"], sampling_seed=sampling_seed,
                            action_scene_features_k=act_sc1,
                            preserve_full_origin=sp["origin_lock"],
                            drop_unpool=sp["drop_unpool"], model_seed=model_seed,
                        )
                    st = rec.stats
                    row["unique_voxels"] = int(st["input_unique_voxels"])
                    row["attention_windows"] = int(sum(a["windows"] for a in st["attention"]))
                blind_res[name] = row

            clip_records.append({
                "clip_index": clip_idx + 1,
                "key": key,
                "episode_id": expected[key],
                "scene_points": Ns,
                "robot_points_per_action": int(robot.shape[0] * robot.shape[1]),
                "mover_median_dist_cm": mover_median_cm,
                "controlled": ctrl_res,
                "query_blind": blind_res,
            })
            print(
                f"Clip {clip_idx + 1}/5 (mover med={mover_median_cm:5.1f}cm): "
                f"Full={ctrl_res['stageA_full']['mover_l2_mean_cm']:.3f} | "
                f"BlindHardDrop={blind_res['blind_hard25_drop_nn']['mover_l2_mean_cm']:.3f} | "
                f"BlindHardMerge6cm={blind_res['blind_hard25_merge_6cm']['mover_l2_mean_cm']:.3f} | "
                f"BlindSoftMerge6cm={blind_res['blind_soft25_merge_6cm']['mover_l2_mean_cm']:.3f} | "
                f"BlindNearMerge3cm={blind_res['blind_near25_merge_3cm']['mover_l2_mean_cm']:.3f}",
                flush=True,
            )

    ctrl_summary = _aggregate_method_rows(clip_records, "controlled", [n for n, _ in controlled_specs])
    blind_summary = _aggregate_method_rows(clip_records, "query_blind", [n for n, _ in blind_specs])

    # ------------------------------------------------------------------
    # Part 4: Clip 2 Multi-Action K-Scaling (GeometryRecorder OFF)
    # ------------------------------------------------------------------
    prof_idx = int(config["profile_clip_index"])
    pbatch = dev_batches[prof_idx]
    px0 = pbatch["scene_flows"][0, 0]
    pNs = len(px0)
    pinp1 = model_inputs(pbatch, torch.arange(pNs, device="cuda"))
    p_robot_tokens = int(pinp1["robot_flows"].shape[1] * pinp1["robot_flows"].shape[2])
    warmup = int(config["warmup_iters"])
    repeats = int(config["timed_iters"])
    pert = config["candidate_perturbation"]

    stageA_rec_path = ROOT / "results/stageA/factorization_dev.json"
    stageA_seq_ref = {}
    if stageA_rec_path.is_file():
        sA = json.loads(stageA_rec_path.read_text(encoding="utf-8"))
        if sA["profiling"]["clip_key"] == pbatch["__key__"][0]:
            for row in sA["profiling"]["scaling"]:
                stageA_seq_ref[int(row["k"])] = row["modes"]["fp32_seq"]

    scaling_rows = []
    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for k_val in config["k_candidates_list"]:
            k_int = int(k_val)
            torch.cuda.empty_cache()
            cands = build_candidate_action_batch(
                pinp1,
                num_candidates=k_int,
                seed=pert["seed"] + 100 + k_int,
                max_yaw_deg=pert["max_yaw_deg"],
                translation_scale_range=tuple(pert["translation_scale_range"]),
                gripper_toggle_prob=pert["gripper_toggle_prob"],
            )
            rf_k = cands["robot_flows"]
            rfeat_k = cands["robot_features"]
            rex_k = cands["robot_exists"]
            g_k = cands["gripper_open"]

            if k_int in stageA_seq_ref:
                fp32_base = stageA_seq_ref[k_int]
            else:
                def _run_fp32_seq():
                    outs = []
                    for k in range(k_int):
                        d = compute_per_step_dist2robot(px0, rf_k[k : k + 1])
                        sf = pinp1["scene_features"].clone()
                        sf[0, 0, :, 9:20] = g_k[k].unsqueeze(0).expand(pNs, -1)
                        sf[0, 0, :, 20:31] = d[0]
                        inp_k = dict(pinp1)
                        inp_k["scene_features"] = sf
                        inp_k["robot_flows"] = rf_k[k : k + 1]
                        inp_k["robot_features"] = rfeat_k[k : k + 1]
                        inp_k["robot_exists"] = rex_k[k : k + 1]
                        outs.append(model(inp_k, training=False)["scene_flows"])
                    return outs
                fp32_stats = cuda_time_ms(_run_fp32_seq, warmup=warmup, repeats=repeats)
                fp32_base = {
                    **fp32_stats,
                    "ms_per_action": fp32_stats["median_ms"] / k_int,
                    "actions_per_sec": 1000.0 * k_int / fp32_stats["median_ms"],
                    "speedup_vs_fp32_seq": 1.0,
                }

            def _make_stageB_runner(coarse_v):
                def _run():
                    obs_p = encode_observation_once(model, pinp1, use_bf16=use_bf16)
                    if coarse_v == "stageA_full":
                        return batched_action_rollout(
                            model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                            align_per_candidate_grid=True, model_seed=model_seed,
                        )
                    return batched_merged_rollout(
                        model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                        selector=default_selector, budget_ratio=ratio,
                        coarse_voxel_size=coarse_v, sampling_seed=sampling_seed,
                        preserve_full_origin=True, drop_unpool="zero", model_seed=model_seed,
                    )
                return _run

            def _measure_breakdown(coarse_v) -> tuple[dict, dict]:
                obs_l, kin_l, merge_l, ptv3_l = [], [], [], []
                sample_stats = None
                for it in range(warmup + repeats):
                    torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    obs_tmp = encode_observation_once(model, pinp1, use_bf16=use_bf16)
                    e1.record()
                    if coarse_v == "stageA_full":
                        out_tmp = batched_action_rollout(
                            model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                            align_per_candidate_grid=True, model_seed=model_seed,
                            return_stage_events=True,
                        )
                        es, ef, ee = out_tmp["_events"]
                        torch.cuda.synchronize()
                        if it >= warmup:
                            obs_l.append(e0.elapsed_time(e1))
                            kin_l.append(es.elapsed_time(ef))
                            merge_l.append(0.0)
                            ptv3_l.append(ef.elapsed_time(ee))
                    else:
                        out_tmp = batched_merged_rollout(
                            model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                            selector=default_selector, budget_ratio=ratio,
                            coarse_voxel_size=coarse_v, sampling_seed=sampling_seed,
                            preserve_full_origin=True, drop_unpool="zero",
                            model_seed=model_seed, return_stage_events=True,
                        )
                        es, ef, em, ee = out_tmp["_events"]
                        torch.cuda.synchronize()
                        if it >= warmup:
                            obs_l.append(e0.elapsed_time(e1))
                            kin_l.append(es.elapsed_time(ef))
                            merge_l.append(ef.elapsed_time(em))
                            ptv3_l.append(em.elapsed_time(ee))
                        sample_stats = out_tmp["merge_stats"]
                bd = {
                    "obs_vision_ms": float(np.median(obs_l)),
                    "kinematics_ms": float(np.median(kin_l)),
                    "merge_ms": float(np.median(merge_l)),
                    "ptv3_backbone_ms": float(np.median(ptv3_l)),
                }
                if sample_stats is None:
                    sample_stats = {"fg_tokens": float(pNs), "super_tokens": 0.0, "scene_tokens": float(pNs)}
                return bd, sample_stats

            mode_specs = [
                ("stageA_full_batched", "stageA_full"),
                ("stageB_merge_3cm_batched", 0.03),
                ("stageB_merge_6cm_batched", 0.06),
                ("stageB_merge_8cm_batched", 0.08),
                ("drop25_batched", None),
            ]
            modes_dict = {"fp32_seq": fp32_base}
            stageA_med = None
            for mkey, cv in mode_specs:
                stats = cuda_time_ms(_make_stageB_runner(cv), warmup=warmup, repeats=repeats)
                bd, mstats = _measure_breakdown(cv)
                med = stats["median_ms"]
                if mkey == "stageA_full_batched":
                    stageA_med = med
                modes_dict[mkey] = {
                    **stats,
                    "ms_per_action": float(med / k_int),
                    "actions_per_sec": float(1000.0 * k_int / med),
                    "speedup_vs_fp32_seq": float(fp32_base["median_ms"] / med),
                    "speedup_vs_stageA": float(stageA_med / med),
                    "scene_tokens_avg": mstats["scene_tokens"],
                    "breakdown_ms": bd,
                }

            scaling_rows.append({"k": k_int, "modes": modes_dict})
            print(
                f"Profile K={k_int:2d} | StageA-Full={modes_dict['stageA_full_batched']['median_ms']:6.1f} ms | "
                f"Merge3cm={modes_dict['stageB_merge_3cm_batched']['median_ms']:5.1f} ms ({modes_dict['stageB_merge_3cm_batched']['speedup_vs_fp32_seq']:.2f}x) | "
                f"Merge6cm={modes_dict['stageB_merge_6cm_batched']['median_ms']:5.1f} ms ({modes_dict['stageB_merge_6cm_batched']['speedup_vs_fp32_seq']:.2f}x) | "
                f"Merge8cm={modes_dict['stageB_merge_8cm_batched']['median_ms']:5.1f} ms ({modes_dict['stageB_merge_8cm_batched']['speedup_vs_fp32_seq']:.2f}x)",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "status": "passed",
        "stage": "stageB_multires_merging",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "upstream_revision": revision,
        "configuration": config,
        "config_sha256": sha256(config_path),
        "module_sha256": sha256(ROOT / "experiment/token_merger.py"),
        "runner_sha256": sha256(Path(__file__)),
        "controlled_summary": ctrl_summary,
        "query_blind_summary": blind_summary,
        "clips": clip_records,
        "profiling": {
            "clip_key": pbatch["__key__"][0],
            "clip_index": prof_idx + 1,
            "scene_points": pNs,
            "robot_points_per_action": p_robot_tokens,
            "selector_profiled": default_selector,
            "warmup_iters": warmup,
            "timed_iters": repeats,
            "geometry_recorder_enabled": False,
            "fp32_seq_reference_source": "results/stageA/factorization_dev.json" if stageA_seq_ref else "measured_in_run",
            "scaling": scaling_rows,
        },
    }

    figures = generate_figures(summary, ROOT / "results/figures")
    summary["figures"] = figures

    save_report(run_dir / "stageB_run.json", summary)
    save_report(ROOT / "results/stageB/multires_merge_dev.json", summary)
    print(f"Saved Stage B results: {ROOT / 'results/stageB/multires_merge_dev.json'}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageB_dev.json")
    parser.add_argument("--plots-only", action="store_true", help="Regenerate Stage B figures from saved JSON.")
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    args_cli = parser.parse_args()
    if args_cli.plots_only:
        summary_path = ROOT / "results/stageB/multires_merge_dev.json"
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        figs = generate_figures(summary_data, ROOT / "results/figures")
        print("Regenerated figures:", figs)
        raise SystemExit(0)
    raise SystemExit(run(args_cli))
