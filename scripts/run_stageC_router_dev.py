#!/usr/bin/env python3
"""Evaluate and benchmark Stage C bottlenecked residual router + O(1) DINOv3 affinity."""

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


def _aggregate_methods(clips: list[dict], method_names: list[str]) -> dict:
    summary = {}
    full_mean = float(np.mean([c["methods"]["stageA_full"]["mover_l2_mean_cm"] for c in clips]))
    for name in method_names:
        rows = [c["methods"][name] for c in clips]
        mean_l2 = float(np.mean([r["mover_l2_mean_cm"] for r in rows]))
        final_l2 = float(np.mean([r["mover_l2_final_cm"] for r in rows]))
        entry = {
            "mover_l2_mean_cm": mean_l2,
            "mover_l2_final_cm": final_l2,
            "delta_vs_full_cm": float(mean_l2 - full_mean),
            "fine_mover_recall": float(np.mean([r["fine_mover_recall"] for r in rows])),
            "avg_fg_tokens": float(np.mean([r["fg_tokens"] for r in rows])),
            "avg_super_tokens": float(np.mean([r["super_tokens"] for r in rows])),
            "avg_scene_tokens": float(np.mean([r["scene_tokens"] for r in rows])),
        }
        if any("unique_voxels" in r for r in rows):
            entry["avg_unique_voxels"] = float(np.mean([r["unique_voxels"] for r in rows if "unique_voxels" in r]))
            entry["avg_attention_windows"] = float(
                np.mean([r["attention_windows"] for r in rows if "attention_windows" in r])
            )
        summary[name] = entry
    return summary


def generate_figures(summary: dict, train_report: dict | None, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    msum = summary["methods_summary"]
    clips = summary["clips"]
    full_val = msum["stageA_full"]["mover_l2_mean_cm"]

    # ------------------------------------------------------------------
    # Figure 1: Fine Mover Recall + 5-Clip Accuracy & Per-Clip Comparison
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    ablation_specs = [
        ("blind_hard25_drop_nn", "Stage B\nDrop-NN", "#DC2626"),
        ("blind_hard25_merge_6cm", "Stage B\nHard+6cm", "#F59E0B"),
        ("stageC_router_only_merge_6cm", "Stage C\ng_phi+6cm", "#2563EB"),
        ("stageC_router_dino1hop_merge_6cm", "Stage C\n+DINO 6cm", "#10B981"),
        ("stageC_router_dino1hop_merge_4cm", "Stage C\n+DINO 4cm", "#059669"),
        ("stageC_router_dino1hop_merge_3cm", "Stage C\n+DINO 3cm", "#0F766E"),
    ]
    labels = [sp[1] for sp in ablation_specs]
    colors = [sp[2] for sp in ablation_specs]
    l2_vals = [msum[sp[0]]["mover_l2_mean_cm"] for sp in ablation_specs]
    rec_vals = [100.0 * msum[sp[0]]["fine_mover_recall"] for sp in ablation_specs]

    x = np.arange(len(labels))
    bw = 0.36
    ax1_r = ax1.twinx()
    ax1_r.grid(False)

    bars_l2 = ax1.bar(x - bw / 2, l2_vals, width=bw, color=colors, alpha=0.92, label=r"5-Clip Mover $\ell_2$ Mean (cm, left)")
    bars_rec = ax1_r.bar(x + bw / 2, rec_vals, width=bw, color=colors, alpha=0.33, hatch="//", edgecolor=colors, linewidth=1.2,
                         label="Fine Mover Recall (%, right)")

    for rect, val, col in zip(bars_l2, l2_vals, colors):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    for rect, val in zip(bars_rec, rec_vals):
        ax1_r.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}%",
                   ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E293B")

    ax1.axhline(full_val, color="#0F172A", linestyle="--", linewidth=1.5,
                label=f"Stage A Full Cloud ({full_val:.3f} cm)")
    ax1.set_title("25%-Fine Routing Ablation: Recall vs. Accuracy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2, fontweight="bold")
    ax1.set_ylabel(r"5-Clip Mover $\ell_2$ Mean ($\mathrm{cm}$)")
    ax1_r.set_ylabel("Fine Mover Recall (%)")
    ax1.set_ylim(3.8, max(l2_vals) * 1.18)
    ax1_r.set_ylim(0, 118)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True, framealpha=0.95)

    clip_labels = [f"Clip {c['clip_index']}\n({c['mover_median_dist_cm']:.0f}cm)" for c in clips] + ["5-Clip Mean"]
    xc = np.arange(len(clip_labels))
    bw2 = 0.20
    offs2 = [-1.5 * bw2, -0.5 * bw2, 0.5 * bw2, 1.5 * bw2]

    series = [
        ("Stage A Full (100% Scene)", "#475569",
         [c["methods"]["stageA_full"]["mover_l2_mean_cm"] for c in clips] + [full_val]),
        ("Stage B Hard-25% + 6 cm", "#F59E0B",
         [c["methods"]["blind_hard25_merge_6cm"]["mover_l2_mean_cm"] for c in clips] + [msum["blind_hard25_merge_6cm"]["mover_l2_mean_cm"]]),
        ("Stage C Full + 4 cm Merge", "#059669",
         [c["methods"]["stageC_router_dino1hop_merge_4cm"]["mover_l2_mean_cm"] for c in clips] + [msum["stageC_router_dino1hop_merge_4cm"]["mover_l2_mean_cm"]]),
        ("Stage C Full + 6 cm Merge", "#10B981",
         [c["methods"]["stageC_router_dino1hop_merge_6cm"]["mover_l2_mean_cm"] for c in clips] + [msum["stageC_router_dino1hop_merge_6cm"]["mover_l2_mean_cm"]]),
    ]

    for (label, color, vals), off in zip(series, offs2):
        ax2.bar(xc + off, vals, width=bw2, color=color, label=label)
        for xi, val in zip(xc + off, vals):
            ax2.text(xi, val + 0.14, f"{val:.2f}", ha="center", va="bottom",
                     rotation=90, fontsize=7.1, color=color,
                     fontweight="bold" if color != "#475569" else "normal")

    ax2.set_title("Per-Clip Accuracy Across Near & Distant Manipulations")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clip_labels, fontsize=8.3)
    ax2.set_ylabel(r"Shared-Query Mover $\ell_2$ Mean ($\mathrm{cm}$)")
    top_y2 = max(max(s[2]) for s in series) * 1.36
    ax2.set_ylim(0, max(8.4, top_y2))
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95, ncol=2)

    no_floor_val = msum["stageC_router_dino1hop_no_floor_6cm"]["mover_l2_mean_cm"]
    fig.suptitle(
        "Stage C Dev Evaluation: Residual Router + O(1) DINOv3 Affinity & Stratified Anchors (25% Fine Budget)",
        fontsize=11.8, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.02,
        f"Note: 0%-floor + 6 cm reaches {no_floor_val:.2f} cm (SubMConv3d islanding), "
        f"while 8.5 cm stratified anchors + DINOv3 affinity hit {msum['stageC_router_dino1hop_merge_6cm']['mover_l2_mean_cm']:.3f} cm (@6cm), "
        f"{msum['stageC_router_dino1hop_merge_4cm']['mover_l2_mean_cm']:.3f} cm (@4cm), and "
        f"{msum['stageC_router_dino1hop_merge_3cm']['mover_l2_mean_cm']:.3f} cm (@3cm).",
        ha="center", fontsize=8.2, color="#334155",
    )
    fig.tight_layout()
    p1 = fig_dir / "stageC_router_ablation_and_recall.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Disjoint Training Dynamics + K-Scaling Latency & Breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    if train_report and train_report.get("history"):
        hist = train_report["history"]
        eps = [r["epoch"] for r in hist]
        rec_r = [100.0 * r["val_query_mover_recall_with_aff"] for r in hist]
        rec_h = [100.0 * r["val_query_mover_recall_hard_baseline"] for r in hist]
        auc_v = [100.0 * r["val_gt_auroc"] for r in hist]
        t_loss = [r["train_loss"] for r in hist]

        ax1_r = ax1.twinx()
        ax1_r.grid(False)
        l1 = ax1.plot(eps, rec_r, color="#059669", marker="o", markersize=3.8, linewidth=2.0,
                      label="Val Query Mover Recall + Aff (%)")
        l2 = ax1.plot(eps, rec_h, color="#F59E0B", linestyle="--", linewidth=1.8,
                      label="Action-Hard Query Recall (%)")
        l3 = ax1.plot(eps, auc_v, color="#2563EB", linestyle="-.", linewidth=1.8,
                      label="Val GT-Mover AUROC (x100)")
        l4 = ax1_r.plot(eps, t_loss, color="#64748B", linestyle=":", linewidth=1.8,
                        label="Train Loss (right)")

        best_ep = train_report["best_epoch"]
        best_rec = 100.0 * train_report["best_val_metrics"]["val_query_mover_recall_with_aff"]
        ax1.axvline(best_ep, color="#059669", alpha=0.35, linestyle="--")
        ax1.annotate(
            f"Best Ep {best_ep}: {best_rec:.1f}%",
            (best_ep, best_rec), textcoords="offset points", xytext=(0, 12),
            ha="center", fontsize=8.0, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#059669", alpha=0.85),
        )
        ax1.set_title(
            f"Disjoint Router Training (30 Train / 5 Val Eps, {train_report['router_param_count']:,} Params)"
        )
        ax1.set_xlabel("Training Epoch")
        ax1.set_ylabel("Validation Recall / AUROC (%)")
        ax1_r.set_ylabel("Weighted BCE + Ranking Loss")
        ax1.set_ylim(20, 102)
        lines = l1 + l2 + l3 + l4
        ax1.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=7.5, frameon=True, framealpha=0.95)
    else:
        ax1.text(0.5, 0.5, "Training history unavailable", ha="center", va="center", transform=ax1.transAxes)

    scaling = summary["profiling"]["scaling"]
    target_ks = [k for k in (8, 16) if any(r["k"] == k for r in scaling)] or [scaling[-1]["k"]]
    bar_labels, vis_v, kin_v, rtr_v, mrg_v, ptv3_v = [], [], [], [], [], []
    for k_val in target_ks:
        row = next(r for r in scaling if r["k"] == k_val)
        for mkey, short in [
            ("stageA_full_batched", f"K={k_val}\nStage A\nFull"),
            ("stageB_merge_6cm_batched", f"K={k_val}\nStage B\n6cm"),
            ("stageC_merge_6cm_batched", f"K={k_val}\nStage C\n6cm"),
            ("stageC_merge_4cm_batched", f"K={k_val}\nStage C\n4cm"),
            ("stageC_merge_3cm_batched", f"K={k_val}\nStage C\n3cm"),
        ]:
            bd = row["modes"][mkey]["breakdown_ms"]
            bar_labels.append(short)
            vis_v.append(bd["obs_vision_ms"])
            kin_v.append(bd["kinematics_ms"])
            rtr_v.append(bd.get("router_affinity_ms", 0.0))
            mrg_v.append(bd.get("merge_ms", 0.0))
            ptv3_v.append(bd["ptv3_backbone_ms"])

    xp = np.arange(len(bar_labels))
    w = 0.56
    b1 = np.array(vis_v)
    b2 = b1 + np.array(kin_v)
    b3 = b2 + np.array(rtr_v)
    b4 = b3 + np.array(mrg_v)
    totals = b4 + np.array(ptv3_v)

    ax2.bar(xp, vis_v, width=w, color="#2563EB", label=r"Obs Vision + Graph ($O(1)$)")
    ax2.bar(xp, kin_v, width=w, bottom=b1, color="#0D9488", label="Kinematics Delta")
    ax2.bar(xp, rtr_v, width=w, bottom=b2, color="#EC4899", label="Router + O(1) Affinity")
    ax2.bar(xp, mrg_v, width=w, bottom=b3, color="#8B5CF6", label="Super-Token Merge")
    ax2.bar(xp, ptv3_v, width=w, bottom=b4, color="#D97706", label="Batched PTv3 + Unpool")

    for idx, tot in enumerate(totals):
        ax2.text(idx, tot + max(totals) * 0.02, f"{tot:.0f} ms", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color="#0F172A")

    ax2.set_title("5-Stage GPU Latency Breakdown at K = 8 and K = 16 (Clip 2)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(bar_labels, fontsize=7.3)
    ax2.set_ylabel("GPU Batch Latency (ms)")
    ax2.set_ylim(0, max(totals) * 1.25)
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.95)

    r16_c6 = next(r for r in scaling if r["k"] == 16)["modes"]["stageC_merge_6cm_batched"]
    r16_c4 = next(r for r in scaling if r["k"] == 16)["modes"]["stageC_merge_4cm_batched"]
    fig.suptitle(
        rf"Stage C Training & RTX 5090 Scaling (K=16: {r16_c6['median_ms']:.1f} ms @6cm / {r16_c4['median_ms']:.1f} ms @4cm, "
        rf"{r16_c6['speedup_vs_fp32_seq']:.2f}x / {r16_c4['speedup_vs_fp32_seq']:.2f}x)",
        fontsize=11.6, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p2 = fig_dir / "stageC_latency_and_training.png"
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
        raise RuntimeError("CUDA unavailable")

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/router_eval/stageC_dev"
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
        encode_observation_once,
    )
    from experiment.instrumentation import GeometryRecorder
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model, model_inputs
    from experiment.query_points import select_query_indices
    from experiment.salience_router import (
        AffinityConfig,
        batched_routed_rollout,
        count_parameters,
        load_router_checkpoint,
    )
    from experiment.sparse_coalesce import DeterministicSparseConvolution
    from experiment.token_merger import batched_merged_rollout

    model, args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    router, router_meta = load_router_checkpoint(ROOT / config["router_checkpoint"], device="cuda")

    acfg = config["affinity_propagation"]
    affinity_cfg = AffinityConfig(
        seed_ratio=float(acfg["seed_ratio"]),
        seed_threshold=float(acfg["seed_threshold"]),
        affinity_radius_m=float(acfg["affinity_radius_m"]),
        distance_decay_m=float(acfg["distance_decay_m"]),
        cosine_threshold=float(acfg["cosine_threshold"]),
        cosine_midpoint=float(acfg["cosine_midpoint"]),
        cosine_temp=float(acfg["cosine_temp"]),
        hub_voxel_m=float(acfg["hub_voxel_m"]),
        k_aff=int(acfg["k_aff"]),
        prop_scale=float(acfg["prop_scale"]),
        num_hops=int(acfg["num_hops"]),
    )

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

    qcfg = config["query_config"]
    ratio = float(config["foreground_budget_ratio"])
    floor_ratio = float(config["anchor_floor_ratio"])
    anchor_voxel_m = float(config["anchor_voxel_m"])
    sampling_seed = int(config["sampling_seed"])
    use_bf16 = bool(config["use_bf16"])
    model_seed = int(config["model_seed"])

    method_specs = [
        ("stageA_full", {"kind": "stageA"}),
        ("blind_hard25_drop_nn", {"kind": "stageB", "selector": "action_hard", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_hard25_merge_6cm", {"kind": "stageB", "selector": "action_hard", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_hard25_merge_4cm", {"kind": "stageB", "selector": "action_hard", "coarse": 0.04, "drop_unpool": "zero", "origin_lock": True}),
        ("blind_soft25_merge_6cm", {"kind": "stageB", "selector": "action_soft_exp", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("stageC_router_only_merge_6cm", {"kind": "stageC", "aff": False, "floor": floor_ratio, "coarse": 0.06}),
        ("stageC_router_dino1hop_no_floor_6cm", {"kind": "stageC", "aff": True, "floor": 0.0, "coarse": 0.06}),
        ("stageC_router_dino1hop_merge_6cm", {"kind": "stageC", "aff": True, "floor": floor_ratio, "coarse": 0.06}),
        ("stageC_router_dino1hop_merge_4cm", {"kind": "stageC", "aff": True, "floor": floor_ratio, "coarse": 0.04}),
        ("stageC_router_dino1hop_merge_3cm", {"kind": "stageC", "aff": True, "floor": floor_ratio, "coarse": 0.03}),
    ]

    clip_records = []
    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for clip_idx, batch in enumerate(dev_batches):
            key = batch["__key__"][0]
            x0, robot = batch["scene_flows"][0, 0], batch["robot_flows"][0]
            Ns = len(x0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))
            rf1, rfeat1, rex1 = inp1["robot_flows"], inp1["robot_features"], inp1["robot_exists"]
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
            obs = encode_observation_once(
                model,
                inp1,
                use_bf16=use_bf16,
                cache_router_features=True,
                affinity_cfg=acfg,
                anchor_voxel_m=anchor_voxel_m,
            )

            mover_unique = mask.any(dim=0)
            mover_global_idx = query[mover_unique]
            mover_dists_cm = distances[mover_global_idx] * 100.0
            mover_median_cm = float(mover_dists_cm.median()) if mover_dists_cm.numel() else 0.0

            clip_methods = {}
            for name, sp in method_specs:
                def _run_one(sp_cur=sp):
                    if sp_cur["kind"] == "stageA":
                        out_a = batched_action_rollout(
                            model, obs, rf1, rfeat1, rex1, grip1,
                            action_scene_features_k=act_sc1, align_per_candidate_grid=True, model_seed=model_seed,
                        )
                        out_a["fg_mask"] = torch.ones((1, Ns), dtype=torch.bool, device="cuda")
                        out_a["merge_stats"] = {"fg_tokens": float(Ns), "super_tokens": 0.0, "scene_tokens": float(Ns)}
                        return out_a
                    if sp_cur["kind"] == "stageB":
                        return batched_merged_rollout(
                            model, obs, rf1, rfeat1, rex1, grip1,
                            selector=sp_cur["selector"], budget_ratio=ratio,
                            coarse_voxel_size=sp_cur["coarse"], sampling_seed=sampling_seed,
                            action_scene_features_k=act_sc1, preserve_full_origin=sp_cur["origin_lock"],
                            drop_unpool=sp_cur["drop_unpool"], model_seed=model_seed,
                        )
                    return batched_routed_rollout(
                        model, obs, router, rf1, rfeat1, rex1, grip1,
                        budget_ratio=ratio, anchor_floor_ratio=sp_cur["floor"],
                        anchor_voxel_m=anchor_voxel_m, coarse_voxel_size=sp_cur["coarse"],
                        use_affinity_prop=sp_cur["aff"], affinity_cfg=affinity_cfg,
                        sampling_seed=sampling_seed, action_scene_features_k=act_sc1,
                        preserve_full_origin=True, model_seed=model_seed,
                    )

                out = _run_one()
                sc = score_queries(out["scene_flows"][0, 1:].index_select(1, query), target, mask)
                recall = float(out["fg_mask"][0, mover_global_idx].float().mean().item()) if mover_global_idx.numel() else 1.0
                ms = out["merge_stats"]

                with GeometryRecorder(model) as rec:
                    _run_one()
                st = rec.stats

                clip_methods[name] = {
                    "mover_l2_mean_cm": sc["mover_l2_mean_cm"],
                    "mover_l2_final_cm": sc["mover_l2_final_cm"],
                    "fine_mover_recall": recall,
                    "fg_tokens": ms["fg_tokens"],
                    "super_tokens": ms["super_tokens"],
                    "scene_tokens": ms["scene_tokens"],
                    "unique_voxels": int(st["input_unique_voxels"]),
                    "attention_windows": int(sum(a["windows"] for a in st["attention"])),
                }

            clip_records.append({
                "clip_index": clip_idx + 1,
                "key": key,
                "episode_id": expected[key],
                "scene_points": Ns,
                "robot_points_per_action": int(robot.shape[0] * robot.shape[1]),
                "mover_median_dist_cm": mover_median_cm,
                "methods": clip_methods,
            })
            cb6 = clip_methods["blind_hard25_merge_6cm"]
            cr = clip_methods["stageC_router_only_merge_6cm"]
            c6 = clip_methods["stageC_router_dino1hop_merge_6cm"]
            c4 = clip_methods["stageC_router_dino1hop_merge_4cm"]
            c3 = clip_methods["stageC_router_dino1hop_merge_3cm"]
            print(
                f"Clip {clip_idx + 1}/5 (med={mover_median_cm:5.1f}cm): "
                f"Full={clip_methods['stageA_full']['mover_l2_mean_cm']:.3f} | "
                f"StageB6={cb6['mover_l2_mean_cm']:.3f} (Rec={100*cb6['fine_mover_recall']:4.1f}%) | "
                f"RtrOnly6={cr['mover_l2_mean_cm']:.3f} (Rec={100*cr['fine_mover_recall']:4.1f}%) | "
                f"StageC6={c6['mover_l2_mean_cm']:.3f} (Rec={100*c6['fine_mover_recall']:4.1f}%) | "
                f"StageC4={c4['mover_l2_mean_cm']:.3f} | StageC3={c3['mover_l2_mean_cm']:.3f}",
                flush=True,
            )

    methods_summary = _aggregate_methods(clip_records, [n for n, _ in method_specs])

    # ------------------------------------------------------------------
    # Clip 2 K-Scaling & 5-Stage Breakdown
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

    stageA_seq_ref = {}
    stageA_rec_path = ROOT / "results/stageA/factorization_dev.json"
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
            rf_k, rfeat_k, rex_k, g_k = (
                cands["robot_flows"], cands["robot_features"], cands["robot_exists"], cands["gripper_open"]
            )
            fp32_base = stageA_seq_ref[k_int]

            def _make_runner(mkey: str):
                def _run():
                    cache_r = mkey.startswith("stageC_")
                    obs_p = encode_observation_once(
                        model,
                        pinp1,
                        use_bf16=use_bf16,
                        cache_router_features=cache_r,
                        affinity_cfg=acfg if cache_r else None,
                        anchor_voxel_m=anchor_voxel_m,
                    )
                    if mkey == "stageA_full_batched":
                        return batched_action_rollout(
                            model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                            align_per_candidate_grid=True, model_seed=model_seed,
                        )
                    if mkey == "stageB_merge_6cm_batched":
                        return batched_merged_rollout(
                            model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                            selector="action_hard", budget_ratio=ratio,
                            coarse_voxel_size=0.06, sampling_seed=sampling_seed,
                            preserve_full_origin=True, drop_unpool="zero", model_seed=model_seed,
                        )
                    cv = 0.06 if "6cm" in mkey else (0.04 if "4cm" in mkey else 0.03)
                    return batched_routed_rollout(
                        model, obs_p, router, rf_k, rfeat_k, rex_k, g_k,
                        budget_ratio=ratio, anchor_floor_ratio=floor_ratio, anchor_voxel_m=anchor_voxel_m,
                        coarse_voxel_size=cv, use_affinity_prop=True, affinity_cfg=affinity_cfg,
                        sampling_seed=sampling_seed, preserve_full_origin=True, model_seed=model_seed,
                    )
                return _run

            def _measure_breakdown(mkey: str) -> tuple[dict, dict]:
                obs_l, kin_l, rtr_l, mrg_l, ptv3_l = [], [], [], [], []
                sample_stats = None
                cache_r = mkey.startswith("stageC_")
                for it in range(warmup + repeats):
                    torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    obs_tmp = encode_observation_once(
                        model,
                        pinp1,
                        use_bf16=use_bf16,
                        cache_router_features=cache_r,
                        affinity_cfg=acfg if cache_r else None,
                        anchor_voxel_m=anchor_voxel_m,
                    )
                    e1.record()
                    if mkey == "stageA_full_batched":
                        out_tmp = batched_action_rollout(
                            model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                            align_per_candidate_grid=True, model_seed=model_seed, return_stage_events=True,
                        )
                        es, ef, ee = out_tmp["_events"]
                        torch.cuda.synchronize()
                        if it >= warmup:
                            obs_l.append(e0.elapsed_time(e1))
                            kin_l.append(es.elapsed_time(ef))
                            rtr_l.append(0.0)
                            mrg_l.append(0.0)
                            ptv3_l.append(ef.elapsed_time(ee))
                    elif mkey == "stageB_merge_6cm_batched":
                        out_tmp = batched_merged_rollout(
                            model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                            selector="action_hard", budget_ratio=ratio,
                            coarse_voxel_size=0.06, sampling_seed=sampling_seed,
                            preserve_full_origin=True, drop_unpool="zero",
                            model_seed=model_seed, return_stage_events=True,
                        )
                        es, ef, em, ee = out_tmp["_events"]
                        torch.cuda.synchronize()
                        if it >= warmup:
                            obs_l.append(e0.elapsed_time(e1))
                            kin_l.append(es.elapsed_time(ef))
                            rtr_l.append(0.0)
                            mrg_l.append(ef.elapsed_time(em))
                            ptv3_l.append(em.elapsed_time(ee))
                        sample_stats = out_tmp["merge_stats"]
                    else:
                        cv = 0.06 if "6cm" in mkey else (0.04 if "4cm" in mkey else 0.03)
                        out_tmp = batched_routed_rollout(
                            model, obs_tmp, router, rf_k, rfeat_k, rex_k, g_k,
                            budget_ratio=ratio, anchor_floor_ratio=floor_ratio, anchor_voxel_m=anchor_voxel_m,
                            coarse_voxel_size=cv, use_affinity_prop=True, affinity_cfg=affinity_cfg,
                            sampling_seed=sampling_seed, preserve_full_origin=True, model_seed=model_seed,
                            return_stage_events=True,
                        )
                        es, ef, er, in_ef, in_em, in_ee = out_tmp["_routed_events"]
                        torch.cuda.synchronize()
                        if it >= warmup:
                            obs_l.append(e0.elapsed_time(e1))
                            kin_l.append(es.elapsed_time(ef))
                            rtr_l.append(ef.elapsed_time(er))
                            mrg_l.append(in_ef.elapsed_time(in_em))
                            ptv3_l.append(in_em.elapsed_time(in_ee))
                        sample_stats = out_tmp["merge_stats"]
                bd = {
                    "obs_vision_ms": float(np.median(obs_l)),
                    "kinematics_ms": float(np.median(kin_l)),
                    "router_affinity_ms": float(np.median(rtr_l)),
                    "merge_ms": float(np.median(mrg_l)),
                    "ptv3_backbone_ms": float(np.median(ptv3_l)),
                }
                if sample_stats is None:
                    sample_stats = {"fg_tokens": float(pNs), "super_tokens": 0.0, "scene_tokens": float(pNs)}
                return bd, sample_stats

            modes_dict = {"fp32_seq": fp32_base}
            stageA_med = None
            for mkey in (
                "stageA_full_batched",
                "stageB_merge_6cm_batched",
                "stageC_merge_6cm_batched",
                "stageC_merge_4cm_batched",
                "stageC_merge_3cm_batched",
            ):
                stats = cuda_time_ms(_make_runner(mkey), warmup=warmup, repeats=repeats)
                bd, mstats = _measure_breakdown(mkey)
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
                f"Profile K={k_int:2d} | StageA={modes_dict['stageA_full_batched']['median_ms']:5.1f} ms | "
                f"StageB6={modes_dict['stageB_merge_6cm_batched']['median_ms']:5.1f} ms | "
                f"StageC6={modes_dict['stageC_merge_6cm_batched']['median_ms']:5.1f} ms "
                f"(rtr+aff={modes_dict['stageC_merge_6cm_batched']['breakdown_ms']['router_affinity_ms']:.2f} ms, "
                f"{modes_dict['stageC_merge_6cm_batched']['speedup_vs_fp32_seq']:.2f}x) | "
                f"StageC4={modes_dict['stageC_merge_4cm_batched']['median_ms']:5.1f} ms | "
                f"StageC3={modes_dict['stageC_merge_3cm_batched']['median_ms']:5.1f} ms",
                flush=True,
            )

    train_report = None
    tr_path = ROOT / config["train_output_json"]
    if tr_path.is_file():
        train_report = json.loads(tr_path.read_text(encoding="utf-8"))

    summary = {
        "schema_version": 1,
        "status": "passed",
        "stage": "stageC_learnable_router",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "upstream_revision": revision,
        "router_param_count": count_parameters(router),
        "router_checkpoint_meta": router_meta,
        "configuration": config,
        "config_sha256": sha256(config_path),
        "module_sha256": sha256(ROOT / "experiment/salience_router.py"),
        "runner_sha256": sha256(Path(__file__)),
        "methods_summary": methods_summary,
        "clips": clip_records,
        "profiling": {
            "clip_key": pbatch["__key__"][0],
            "clip_index": prof_idx + 1,
            "scene_points": pNs,
            "robot_points_per_action": p_robot_tokens,
            "warmup_iters": warmup,
            "timed_iters": repeats,
            "scaling": scaling_rows,
        },
    }

    figures = generate_figures(summary, train_report, ROOT / config["figures_dir"])
    summary["figures"] = figures

    save_report(run_dir / "stageC_run.json", summary)
    save_report(ROOT / config["output_json"], summary)
    print(f"Saved Stage C dev results -> {ROOT / config['output_json']}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageC_dev.json")
    parser.add_argument("--plots-only", action="store_true")
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    args_cli = parser.parse_args()
    if args_cli.plots_only:
        cfg = json.loads((ROOT / args_cli.config).read_text(encoding="utf-8"))
        summary_data = json.loads((ROOT / cfg["output_json"]).read_text(encoding="utf-8"))
        tr_p = ROOT / cfg["train_output_json"]
        tr_data = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.is_file() else None
        figs = generate_figures(summary_data, tr_data, ROOT / cfg["figures_dir"])
        print("Regenerated figures:", figs)
        raise SystemExit(0)
    raise SystemExit(run(args_cli))
