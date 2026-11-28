#!/usr/bin/env python3
"""Evaluate all Stage B ablations (10-40 steps) and generate publication figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.contact_kinematic_adapter import (
    BoundaryStateAdapter,
    build_knn_graph,
    init_contact_latch_state,
    rollout_chunk_stageB,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_NORMAL_SLICE,
    bidirectional_chamfer_cm,
    extract_initial_dino_features,
    stitch_multichunk_gt,
    stitch_multichunk_gt_dense,
    uncenter_to_world,
)
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.query_points import compute_min_dist_to_robot_chunked
from experiment.sparse_coalesce import DeterministicSparseConvolution
from scripts.run_stageA_multichunk import _bootstrap_ci, _load_wds_test_batches, _to_cuda

MODES = [
    "zero_motion",
    "truncated_hold_10",
    "kinematic_advection_only",
    "svd_normals_only",
    "naive_newton_velocity_v10",
    "contact_history_only",
    "svd_normals_plus_contact_history",
    "oracle_fresh_camera_upper_bound",
]

MODE_DISPLAY = {
    "zero_motion": "Zero-Motion Baseline",
    "truncated_hold_10": "Stop-at-Step-10 Hold",
    "kinematic_advection_only": "Kinematic Advection Only (Stage A)",
    "svd_normals_only": "SVD Normals Only (Zero-Shot)",
    "naive_newton_velocity_v10": "Constant-Velocity Baseline (v_10)",
    "contact_history_only": "Contact History Only (No SVD)",
    "svd_normals_plus_contact_history": "SVD Normals + Contact History (Ours B)",
    "oracle_fresh_camera_upper_bound": "1-Chunk Fresh-Camera Reset Ref*",
}


def _load_adapter(ckpt_path: Path) -> tuple[BoundaryStateAdapter, dict]:
    payload = torch.load(ckpt_path, map_location="cuda")
    adapter = BoundaryStateAdapter(
        desc_dim=int(payload["desc_dim"]),
        num_bases=int(payload.get("num_bases", 1)),
        hidden_dim=int(payload["hidden_dim"]),
        pred_steps=10,
    ).cuda()
    adapter.load_state_dict(payload["state_dict"])
    adapter.eval()
    val_m = payload.get("best_val_metrics", {})
    return adapter, {
        "best_val_score": float(payload.get("best_val_score", float("nan"))),
        "val_mover_l2_cm": val_m.get("val_mover_l2_cm"),
        "val_static_l2_cm": val_m.get("val_static_l2_cm"),
        "num_params": int(sum(p.numel() for p in adapter.parameters())),
        "num_bases": int(payload.get("num_bases", 1)),
    }


@torch.no_grad()
def _evaluate_chain_stageB(
    model,
    adapters: dict[str, BoundaryStateAdapter],
    chunk_batches: list[dict],
    cfg: dict,
) -> dict:
    M = len(chunk_batches)
    gt_a = stitch_multichunk_gt(chunk_batches, match_radius_m=0.015, active_mover_threshold_m=0.015)
    gt_d = stitch_multichunk_gt_dense(
        chunk_batches, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015
    )

    b0 = chunk_batches[0]
    Ns0 = b0["scene_flows"].shape[2]
    device = b0["scene_flows"].device
    shift0 = b0["__shift_amount__"][0].float()
    in0 = model_inputs(b0, torch.arange(Ns0, device=device))

    r_all_world = torch.cat(
        [uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in chunk_batches],
        dim=0,
    )
    ws_init_mask0 = gt_a["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_a["w_chunks"][0][0], r_all_world) < 0.25)

    use_bf16 = bool(cfg["training"]["bf16_autocast"])
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
    with amp_ctx:
        dino_feat0 = extract_initial_dino_features(model, in0)
        enc_feat0 = model.encode_scene_features(in0)
        out0 = model(in0, training=False, encoded_scene_feat0=enc_feat0)
        pred_w0_seq = uncenter_to_world(out0["scene_flows"][0], shift0)

    pred_w10 = pred_w0_seq[10]
    knn_idx = build_knn_graph(gt_a["w_chunks"][0][0], k=int(cfg["normal_svd_knn"]))
    normals0 = in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()

    ch_cfg = cfg["contact_history"]
    preds_by_mode: dict[str, dict[int, torch.Tensor]] = {m: {10: pred_w10} for m in MODES}
    preds_by_mode["zero_motion"][10] = gt_a["w_chunks"][0][0]
    gate_stats = defaultdict(lambda: {"mov": [], "stat": [], "wkin_mov": []})

    ar_modes = [
        "kinematic_advection_only",
        "svd_normals_only",
        "naive_newton_velocity_v10",
        "contact_history_only",
        "svd_normals_plus_contact_history",
    ]
    state = {
        mode: {
            "seq": pred_w0_seq,
            "normals": normals0,
            "latch": init_contact_latch_state(Ns0, device),
        }
        for mode in ar_modes
    }

    ora_preds: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for m in range(1, M):
        H = 10 * (m + 1)
        bm = chunk_batches[m]
        preds_by_mode["zero_motion"][H] = gt_a["w_chunks"][0][0]
        preds_by_mode["truncated_hold_10"][H] = pred_w10

        for mode in ar_modes:
            seq_m, norm_m, latch_m, aux = rollout_chunk_stageB(
                model,
                adapters.get(mode),
                mode,
                in0,
                dino_feat0,
                knn_idx,
                chunk_batches[m - 1],
                bm,
                state[mode]["seq"],
                state[mode]["normals"],
                latch_state=state[mode]["latch"],
                trailing_steps=ch_cfg["trailing_steps"],
                comotion_tau_m=ch_cfg["comotion_tau_m"],
                latch_radius_m=ch_cfg["latch_radius_m"],
                use_bf16=use_bf16,
                require_grad=False,
            )
            state[mode]["seq"] = seq_m
            state[mode]["normals"] = norm_m
            state[mode]["latch"] = latch_m
            preds_by_mode[mode][H] = seq_m[10]
            if "s_keep" in aux:
                s_flat = aux["s_keep"][0, 0, :, 0]
                wk_flat = aux["w_kin"][0, 0, :, :, 0].abs().mean(dim=-1)
                if gt_d["true_mover_mask"].any():
                    gate_stats[mode]["mov"].append(float(s_flat[gt_d["true_mover_mask"]].mean().item()))
                    gate_stats[mode]["wkin_mov"].append(float(wk_flat[gt_d["true_mover_mask"]].mean().item()))
                if gt_d["static_mask_at_h"][H].any():
                    gate_stats[mode]["stat"].append(float(s_flat[gt_d["static_mask_at_h"][H]].mean().item()))

        # Oracle fresh camera on Chunk m
        Nsm = bm["scene_flows"].shape[2]
        in_ora = model_inputs(bm, torch.arange(Nsm, device=device))
        with amp_ctx:
            out_ora = model(in_ora, training=False)
        ora_delta = (out_ora["scene_flows"][0, 10] - bm["scene_flows"][0, 0]).float()
        pred_ora_end = gt_a["w_chunks"][m][0] + ora_delta
        vm = gt_a["v_chunks"][m]
        gt_d_m = gt_a["w_chunks"][m][10] - gt_a["w_chunks"][m][0]
        mov_m = vm & (gt_d_m.norm(dim=-1) > 0.015)
        stat_m = vm & (gt_d_m.norm(dim=-1) <= 0.015)
        ora_preds[m] = (pred_ora_end, mov_m, stat_m)

    metrics_by_mode = {mode: {} for mode in MODES}
    true_mov = gt_d["true_mover_mask"]
    v0 = gt_a["v_chunks"][0]

    for mode in MODES:
        for m in range(M):
            H = 10 * (m + 1)
            vm = gt_a["v_chunks"][m]
            gt_cloud_H = gt_a["w_chunks"][m][10][vm]
            ws_gt_mask = vm & (compute_min_dist_to_robot_chunked(gt_a["w_chunks"][m][0], r_all_world) < 0.25)

            if mode == "oracle_fresh_camera_upper_bound" and m > 0:
                pred_end, mov_m, stat_m = ora_preds[m]
                stitched_l2 = (
                    float((pred_end[mov_m] - gt_a["w_chunks"][m][10][mov_m]).norm(dim=-1).mean() * 100.0)
                    if mov_m.any()
                    else None
                )
                true_l2 = stitched_l2
                stat_l2 = (
                    float((pred_end[stat_m] - gt_a["w_chunks"][m][10][stat_m]).norm(dim=-1).mean() * 100.0)
                    if stat_m.any()
                    else None
                )
                ws_ch = bidirectional_chamfer_cm(pred_end[ws_gt_mask], gt_a["w_chunks"][m][10][ws_gt_mask])
                full_ch = bidirectional_chamfer_cm(pred_end[vm], gt_cloud_H)
            else:
                pred_step = preds_by_mode[mode][H]
                mov_a = gt_a["mover_mask_at_h"][H]
                stat_d = gt_d["static_mask_at_h"][H]
                stitched_l2 = (
                    float((pred_step[mov_a] - gt_a["gt_positions"][H][mov_a]).norm(dim=-1).mean() * 100.0)
                    if mov_a.any()
                    else None
                )
                true_l2 = (
                    float((pred_step[true_mov] - gt_d["gt_positions"][H][true_mov]).norm(dim=-1).mean() * 100.0)
                    if true_mov.any()
                    else None
                )
                stat_l2 = (
                    float((pred_step[stat_d] - gt_d["gt_positions"][H][stat_d]).norm(dim=-1).mean() * 100.0)
                    if stat_d.any()
                    else None
                )
                ws_ch = bidirectional_chamfer_cm(pred_step[ws_init_mask0], gt_a["w_chunks"][m][10][ws_gt_mask])
                full_ch = bidirectional_chamfer_cm(pred_step[v0], gt_cloud_H)

            metrics_by_mode[mode][str(H)] = {
                "workspace_chamfer_cm": ws_ch,
                "true_mover_l2_cm": true_l2,
                "static_drift_l2_cm": stat_l2,
                "stitched_mover_l2_cm": stitched_l2,
                "full_chamfer_cm": full_ch,
            }

    return {
        "metrics_by_mode": metrics_by_mode,
        "gate_stats": {
            mode: {
                "s_keep_mover_mean": float(np.mean(v["mov"])) if v["mov"] else None,
                "s_keep_static_mean": float(np.mean(v["stat"])) if v["stat"] else None,
                "w_kin_mover_mean": float(np.mean(v["wkin_mov"])) if v["wkin_mov"] else None,
            }
            for mode, v in gate_stats.items()
        },
    }


def _aggregate_split(
    model,
    adapters: dict[str, BoundaryStateAdapter],
    chains: list[dict],
    batches_by_key: dict[str, dict],
    cfg: dict,
    num_chunks: int,
) -> tuple[dict, list[dict]]:
    horizons = [10 * (m + 1) for m in range(num_chunks)]
    metric_keys = [
        "workspace_chamfer_cm",
        "true_mover_l2_cm",
        "static_drift_l2_cm",
        "stitched_mover_l2_cm",
        "full_chamfer_cm",
    ]
    agg = {mode: {str(H): {mk: [] for mk in metric_keys} for H in horizons} for mode in MODES}
    gate_agg = defaultdict(lambda: {"mov": [], "stat": [], "wkin_mov": []})
    lab_breakdown = defaultdict(lambda: {"kin_ws30": [], "vel_ws30": [], "ours_ws30": [], "kin_ws40": [], "ours_ws40": []})
    per_chain = []

    for row in chains:
        cbs = [_to_cuda(batches_by_key[wk]) for wk in row["wds_keys"][:num_chunks]]
        res = _evaluate_chain_stageB(model, adapters, cbs, cfg)
        per_chain.append({"episode_id": row["episode_id"], "lab": row["lab"], **res["metrics_by_mode"]})

        for mode in MODES:
            for H in horizons:
                hs = str(H)
                for mk in metric_keys:
                    val = res["metrics_by_mode"][mode][hs][mk]
                    if val is not None:
                        agg[mode][hs][mk].append(val)
        for mode, gs in res["gate_stats"].items():
            if gs["s_keep_mover_mean"] is not None:
                gate_agg[mode]["mov"].append(gs["s_keep_mover_mean"])
            if gs["s_keep_static_mean"] is not None:
                gate_agg[mode]["stat"].append(gs["s_keep_static_mean"])
            if gs.get("w_kin_mover_mean") is not None:
                gate_agg[mode]["wkin_mov"].append(gs["w_kin_mover_mean"])
        if 30 in horizons:
            lab_breakdown[row["lab"]]["kin_ws30"].append(res["metrics_by_mode"]["kinematic_advection_only"]["30"]["workspace_chamfer_cm"])
            lab_breakdown[row["lab"]]["vel_ws30"].append(res["metrics_by_mode"]["naive_newton_velocity_v10"]["30"]["workspace_chamfer_cm"])
            lab_breakdown[row["lab"]]["ours_ws30"].append(res["metrics_by_mode"]["svd_normals_plus_contact_history"]["30"]["workspace_chamfer_cm"])
        if 40 in horizons:
            lab_breakdown[row["lab"]]["kin_ws40"].append(res["metrics_by_mode"]["kinematic_advection_only"]["40"]["workspace_chamfer_cm"])
            lab_breakdown[row["lab"]]["ours_ws40"].append(res["metrics_by_mode"]["svd_normals_plus_contact_history"]["40"]["workspace_chamfer_cm"])

    summary = {mode: {} for mode in MODES}
    for mode in MODES:
        for H in horizons:
            hs = str(H)
            summary[mode][hs] = {mk: _bootstrap_ci(agg[mode][hs][mk]) for mk in metric_keys}

    ablation_table = []
    if all(h in horizons for h in (20, 30, 40)):
        for mode in MODES:
            star = "*" if mode == "oracle_fresh_camera_upper_bound" else ""
            l20 = summary[mode]["20"]["true_mover_l2_cm"]["mean"]
            l30 = summary[mode]["30"]["true_mover_l2_cm"]["mean"]
            l40 = summary[mode]["40"]["true_mover_l2_cm"]["mean"]
            c30 = summary[mode]["30"]["workspace_chamfer_cm"]["mean"]
            c40 = summary[mode]["40"]["workspace_chamfer_cm"]["mean"]
            s40 = summary[mode]["40"]["static_drift_l2_cm"]["mean"]
            ablation_table.append(
                [
                    MODE_DISPLAY[mode],
                    f"{l20:.2f} cm{star}" if l20 is not None else "--",
                    f"{l30:.2f} cm{star}" if l30 is not None else "--",
                    f"{l40:.2f} cm{star}" if l40 is not None else "--",
                    f"{c30:.2f} ({c40:.2f} @40)",
                    f"{s40:.2f} cm",
                ]
            )

    return {
        "num_chains": len(chains),
        "summary": summary,
        "ablation_table": ablation_table,
        "gate_stats": {
            mode: {
                "s_keep_mover_mean": float(np.mean(v["mov"])) if v["mov"] else None,
                "s_keep_static_mean": float(np.mean(v["stat"])) if v["stat"] else None,
                "w_kin_mover_mean": float(np.mean(v["wkin_mov"])) if v["wkin_mov"] else None,
            }
            for mode, v in gate_agg.items()
        },
        "lab_breakdown": {
            lab: {k: float(np.mean(vals)) for k, vals in d.items() if vals}
            for lab, d in sorted(lab_breakdown.items())
        },
    }, per_chain


def _plot_figures(eval_out: dict, out_fig1: Path, out_fig2: Path) -> None:
    plt.rcParams.update({"font.size": 10.0, "axes.titlesize": 11.0, "axes.labelsize": 10.0})
    summary = eval_out["primary_eval"]["summary"]
    horizons = [10, 20, 30, 40]
    hs = [str(h) for h in horizons]

    curve_styles = [
        ("zero_motion", "Zero-Motion ($\\hat{X}_H = X_0$)", "#94A3B8", "--", "s"),
        ("kinematic_advection_only", "Kinematic AR Only (Stage A)", "#DC2626", "-", "o"),
        ("naive_newton_velocity_v10", "Constant Velocity ($v_{10}$)", "#EA580C", "-.", "D"),
        ("contact_history_only", "Contact History (No SVD)", "#0284C7", "--", "^"),
        ("svd_normals_plus_contact_history", "SVD Normals + Contact History (Ours B)", "#2563EB", "-", "P"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk Fresh-Camera Reset Ref*", "#0F766E", ":", "*"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=220)
    panels = [
        (axes[0, 0], "workspace_chamfer_cm", "0.25 m Workspace Chamfer (cm)", "A. Correspondence-Free Workspace Chamfer (10–40 Steps)"),
        (axes[0, 1], "true_mover_l2_cm", "True Object Mover $L_2$ (cm)", "B. Fixed-Cohort True Object Movers ($\\Delta_{40} > 5$ cm)"),
        (axes[1, 0], "static_drift_l2_cm", "Static Background Drift $L_2$ (cm)", "C. Parasitic Static Background Drift ($\\Delta_H \\leq 1.5$ cm)"),
        (axes[1, 1], "stitched_mover_l2_cm", "Stitched Mover $L_2$ (cm)", "D. Stage-A-Matched Stitched Mover $L_2$ (1.5 cm match)"),
    ]
    for ax, mk, ylabel, title in panels:
        end_pts = []
        for mode, label, color, ls, marker in curve_styles:
            means = [summary[mode][h][mk]["mean"] for h in hs]
            los = [means[i] - summary[mode][hs[i]][mk]["ci_low"] for i in range(4)]
            his = [summary[mode][hs[i]][mk]["ci_high"] - means[i] for i in range(4)]
            ax.errorbar(
                horizons, means, yerr=[los, his], label=label, color=color,
                linestyle=ls, marker=marker, markersize=6.0, linewidth=2.1, capsize=3.2, alpha=0.95,
            )
            if mode in ("kinematic_advection_only", "naive_newton_velocity_v10", "svd_normals_plus_contact_history", "oracle_fresh_camera_upper_bound"):
                end_pts.append((means[-1], color, mode))

        # Spread right-margin annotations deterministically to avoid vertical collisions
        end_pts.sort(key=lambda x: x[0])
        min_gap = max(0.32, (max(p[0] for p in end_pts) - min(p[0] for p in end_pts)) * 0.14)
        placed_y = []
        for val, color, _ in end_pts:
            y_pos = val
            for py in placed_y:
                if abs(y_pos - py) < min_gap:
                    y_pos = py + min_gap
            placed_y.append(y_pos)
            ax.annotate(
                f"{val:.2f}",
                xy=(horizons[-1], val),
                xytext=(horizons[-1] + 1.0, y_pos),
                fontsize=8.6,
                fontweight="bold",
                color=color,
                va="center",
                ha="left",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.55) if abs(y_pos - val) > 0.05 else None,
            )

        ax.set_xlim(7.5, 45.8)
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"{h}\n({h//10}c)" for h in horizons])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)
    out_fig1.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_fig1, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # Figure 2: Component Ablation (30 & 40 Steps) + Per-Lab Workspace Chamfer Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=220)
    comp_modes = [
        ("kinematic_advection_only", "Kinematic\nOnly"),
        ("svd_normals_only", "SVD Normals\nOnly"),
        ("naive_newton_velocity_v10", "Const Vel\n(v_10)"),
        ("contact_history_only", "Contact Hist\n(No SVD)"),
        ("svd_normals_plus_contact_history", "SVD + Contact\n(Ours B)"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk Fresh\nCam Reset*"),
    ]
    x = np.arange(len(comp_modes))
    w = 0.34
    v30 = [summary[m]["30"]["workspace_chamfer_cm"]["mean"] for m, _ in comp_modes]
    v40 = [summary[m]["40"]["workspace_chamfer_cm"]["mean"] for m, _ in comp_modes]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, v30, width=w, color="#60A5FA", label="30 Steps (3 Chunks)")
    b2 = ax.bar(x + w / 2, v40, width=w, color="#1D4ED8", label="40 Steps (4 Chunks, Unseen Horizon)")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_val + 0.05, f"{h_val:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in comp_modes], fontsize=8.6)
    ax.set_ylabel("0.25 m Workspace Chamfer (cm)")
    ax.set_title("A. Frozen-Backbone Stage B Component Ablation (n=32 Unseen Chains)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    lb = eval_out["primary_eval"]["lab_breakdown"]
    labs = sorted(lb.keys())
    xl = np.arange(len(labs))
    wl = 0.26
    l_kin = [lb[l]["kin_ws30"] for l in labs]
    l_vel = [lb[l]["vel_ws30"] for l in labs]
    l_ours = [lb[l]["ours_ws30"] for l in labs]
    ax2.bar(xl - wl, l_kin, width=wl, color="#DC2626", label="Zero-Shot Kinematic AR")
    ax2.bar(xl, l_vel, width=wl, color="#EA580C", label="Constant Velocity (v_10)")
    ax2.bar(xl + wl, l_ours, width=wl, color="#2563EB", label="SVD + Contact History (Ours B)")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(labs, rotation=20, ha="right", fontsize=8.6)
    ax2.set_ylabel("30-Step Workspace Chamfer (cm)")
    ax2.set_title("B. Per-Lab 30-Step Generalization Across 8 Held-Out Labs", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_fig2, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageB_contact.json")
    parser.add_argument("--plot-only", action="store_true")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    eval_path = ROOT / cfg["output_summary"]
    fig1 = ROOT / "results/figures/stageB_ablation_curves.png"
    fig2 = ROOT / "results/figures/stageB_contact_vs_velocity_analysis.png"

    if cli.plot_only:
        eval_out = json.loads(eval_path.read_text(encoding="utf-8"))
        _plot_figures(eval_out, fig1, fig2)
        print(f"Replotted {fig1}, {fig2}")
        return 0

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    os.chdir(ROOT / "PointWorld")
    model, pw_args, _ = load_model(ROOT)
    model.eval()

    adapters_and_info = {
        "svd_normals_plus_contact_history": _load_adapter(ROOT / cfg["checkpoint_out"]),
        "contact_history_only": _load_adapter(ROOT / "checkpoints/stageB/contact_history_no_svd_adapter.pt"),
        "naive_newton_velocity_v10": _load_adapter(ROOT / "checkpoints/stageB/naive_velocity_adapter.pt"),
    }
    adapters = {k: v[0] for k, v in adapters_and_info.items()}
    adapter_meta = {k: v[1] for k, v in adapters_and_info.items()}

    with DeterministicSparseConvolution(model):
        dev_wds = ROOT / "data/phase2/processed/wds_multichunk_dev"
        dev_man = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text(encoding="utf-8"))
        dev_batches = _load_wds_test_batches(ROOT, dev_wds, len(dev_man["test_clip_keys"]), model, pw_args)
        dev_summary, dev_per_chain = _aggregate_split(model, adapters, splits["multichunk_dev_chains"], dev_batches, cfg, 4)

        eval_wds = ROOT / "data/phase2/processed/wds_multichunk_eval"
        eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
        eval_batches = _load_wds_test_batches(ROOT, eval_wds, len(eval_man["test_clip_keys"]), model, pw_args)
        eval_summary, eval_per_chain = _aggregate_split(model, adapters, splits["multichunk_eval_chains"], eval_batches, cfg, 4)
        strict3_summary, _ = _aggregate_split(model, adapters, splits["strict_official_3chunk_chains"], eval_batches, cfg, 3)
        strict4_summary, _ = _aggregate_split(model, adapters, splits["strict_official_4chunk_chains"], eval_batches, cfg, 4)

    dev_out = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "adapter_meta": adapter_meta,
        **dev_summary,
        "per_chain": dev_per_chain,
    }
    dev_path = ROOT / "results/stageB/contact_kinematic_dev.json"
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    dev_path.write_text(json.dumps(dev_out, indent=2) + "\n", encoding="utf-8")

    eval_out = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "config": cfg,
        "adapter_meta": adapter_meta,
        "ablation_table": eval_summary["ablation_table"],
        "primary_eval": eval_summary,
        "strict_official_3chunk": strict3_summary,
        "strict_official_4chunk": strict4_summary,
        "per_chain": eval_per_chain,
    }
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")

    _plot_figures(eval_out, fig1, fig2)
    print("\nStage B Primary Unseen 8-Lab Eval Summary:")
    for row in eval_summary["ablation_table"]:
        print(" | ".join(row))
    print(f"\nSaved {eval_path}, {dev_path}, {fig1}, {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
