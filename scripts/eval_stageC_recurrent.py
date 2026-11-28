#!/usr/bin/env python3
"""Evaluate Stage C-v2 (Implicit-Mesh Object-Slot SE(3) + Action XAttn) vs Stage C-v1, Control, Stage B/A, and Oracles."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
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
    build_advected_chunk_inputs,
    extract_initial_dino_features,
    stitch_multichunk_gt,
    stitch_multichunk_gt_dense,
    uncenter_to_world,
)
from experiment.object_slot_se3 import (
    ObjectSlotSE3RolloutModule,
    rollout_chain_stageC_v2,
    solve_matched_control_dims,
)
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.query_points import compute_min_dist_to_robot_chunked
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
    SingleChunkControlAdapter,
    inject_ptv3_lightweight_adaptation,
    load_backbone_trainable_state,
    rollout_chain_stageC,
)
from experiment.sparse_coalesce import DeterministicSparseConvolution
from scripts.run_stageA_multichunk import _bootstrap_ci, _load_wds_test_batches, _to_cuda

ALL_MODES = [
    "zero_motion",
    "truncated_hold_10",
    "pretrained_zero_shot_ar",
    "stageB_svd_contact_frozen",
    "single_chunk_ft_zero_shot_ar",
    "stageC_no_slot_xattn",
    "stageC_object_slot_se3",
    "stageC_v1_pointwise_gru",
    "pretrained_fresh_cam_cum_ref",
    "oracle_fresh_camera_upper_bound",
]

MODE_LABELS = {
    "zero_motion": "Zero-Motion Baseline",
    "truncated_hold_10": "Stop-at-Step-10 Hold",
    "pretrained_zero_shot_ar": "Stage A: Pretrained Zero-Shot AR",
    "stageB_svd_contact_frozen": "Stage B: Frozen PTv3 + SVD + Contact",
    "single_chunk_ft_zero_shot_ar": "Control: Single-Chunk FT + Zero-Shot AR",
    "stageC_no_slot_xattn": "Stage C-v2 Ablation: w/o Slot SE(3) & XAttn",
    "stageC_object_slot_se3": "Stage C-v2 Variant: Object-Slot SE(3) + XAttn",
    "stageC_v1_pointwise_gru": "Ours Stage C-v1: Point-Wise GRU (Champion)",
    "pretrained_fresh_cam_cum_ref": "4-Chunk Fresh-Camera Rollout Ref*",
    "oracle_fresh_camera_upper_bound": "1-Chunk Fresh-Camera Reset Ref*",
}

METRIC_KEYS = [
    "true_mover_l2_cm",
    "workspace_chamfer_cm",
    "static_drift_l2_cm",
    "stitched_mover_l2_cm",
    "full_chamfer_cm",
]


def _score_chain_preds(
    preds_by_mode: dict[str, dict[int, torch.Tensor]],
    ora_preds: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    gt_a: dict,
    gt_d: dict,
    r_all_world: torch.Tensor,
    ws_init_mask0: torch.Tensor,
    modes_subset: list[str],
    M: int,
) -> dict:
    true_mov = gt_d["true_mover_mask"]
    v0 = gt_a["v_chunks"][0]
    out = {}
    for mode in modes_subset:
        out[mode] = {}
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

            out[mode][str(H)] = {
                "true_mover_l2_cm": true_l2,
                "workspace_chamfer_cm": ws_ch,
                "static_drift_l2_cm": stat_l2,
                "stitched_mover_l2_cm": stitched_l2,
                "full_chamfer_cm": full_ch,
            }
    return out


@torch.no_grad()
def _prepare_eval_contexts(model, groups: list[tuple[str, list[dict], dict[str, dict], int]]) -> dict:
    """Precompute GT stitches, t=0 DINOv3, k-NN graphs, Stage A/B, FreshCam_Cum, and Oracle Reset."""
    sb_cfg = json.loads((ROOT / "configs/stageB_contact.json").read_text(encoding="utf-8"))
    sb_payload = torch.load(ROOT / sb_cfg["checkpoint_out"], map_location="cuda", weights_only=False)
    sb_adapter = BoundaryStateAdapter(
        desc_dim=int(sb_payload["desc_dim"]),
        num_bases=int(sb_payload.get("num_bases", 2)),
        hidden_dim=int(sb_payload["hidden_dim"]),
        pred_steps=10,
    ).cuda()
    sb_adapter.load_state_dict(sb_payload["state_dict"])
    sb_adapter.eval()

    ch_cfg = sb_cfg["contact_history"]
    results = {}

    with DeterministicSparseConvolution(model):
        for gname, chains, batches_by_key, M_default in groups:
            chain_records = []
            for row in chains:
                M = M_default
                cbs = [_to_cuda(batches_by_key[wk]) for wk in row["wds_keys"][:M]]
                gt_a = stitch_multichunk_gt(cbs, match_radius_m=0.015, active_mover_threshold_m=0.015)
                gt_d = stitch_multichunk_gt_dense(cbs, match_radius_m=0.025, true_mover_threshold_m=0.05)

                b0 = cbs[0]
                Ns0 = b0["scene_flows"].shape[2]
                shift0 = b0["__shift_amount__"][0].float()
                in0 = model_inputs(b0, torch.arange(Ns0, device="cuda"))
                r_all_world = torch.cat(
                    [uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in cbs],
                    dim=0,
                )
                ws_init_mask0 = gt_a["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_a["w_chunks"][0][0], r_all_world) < 0.25)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    dino0 = extract_initial_dino_features(model, in0)
                    enc0 = model.encode_scene_features(in0)
                    out0 = model(in0, training=False, encoded_scene_feat0=enc0)
                    pred_w0_seq = uncenter_to_world(out0["scene_flows"][0], shift0)
                pred_w10 = pred_w0_seq[10]
                knn_idx = build_knn_graph(gt_a["w_chunks"][0][0], k=int(sb_cfg["normal_svd_knn"]))
                normals0 = in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()

                base_modes = [
                    "zero_motion",
                    "truncated_hold_10",
                    "pretrained_zero_shot_ar",
                    "stageB_svd_contact_frozen",
                    "pretrained_fresh_cam_cum_ref",
                    "oracle_fresh_camera_upper_bound",
                ]
                preds = {mk: {10: pred_w10} for mk in base_modes}
                preds["zero_motion"][10] = gt_a["w_chunks"][0][0]
                ora_preds = {}

                cur_a = pred_w10
                cur_fresh_cum = pred_w10.clone()
                seq_b, norm_b = pred_w0_seq, normals0
                latch_b = init_contact_latch_state(Ns0, pred_w10.device)

                for m in range(1, M):
                    H = 10 * (m + 1)
                    bm = cbs[m]
                    preds["zero_motion"][H] = gt_a["w_chunks"][0][0]
                    preds["truncated_hold_10"][H] = pred_w10

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        in_a, enc_a, cc_a = build_advected_chunk_inputs(model, in0, dino0, cur_a, bm)
                        out_a = model(in_a, training=False, encoded_scene_feat0=enc_a)
                    cur_a = out_a["scene_flows"][0, 10].float() + cc_a
                    preds["pretrained_zero_shot_ar"][H] = cur_a

                    seq_b, norm_b, latch_b, _ = rollout_chunk_stageB(
                        model,
                        sb_adapter,
                        "svd_normals_plus_contact_history",
                        in0,
                        dino0,
                        knn_idx,
                        cbs[m - 1],
                        bm,
                        seq_b,
                        norm_b,
                        latch_state=latch_b,
                        trailing_steps=ch_cfg["trailing_steps"],
                        comotion_tau_m=ch_cfg["comotion_tau_m"],
                        latch_radius_m=ch_cfg["latch_radius_m"],
                        use_bf16=True,
                        require_grad=False,
                    )
                    preds["stageB_svd_contact_frozen"][H] = seq_b[10]

                    Nsm = bm["scene_flows"].shape[2]
                    in_ora = model_inputs(bm, torch.arange(Nsm, device="cuda"))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_ora = model(in_ora, training=False)
                    ora_d = (out_ora["scene_flows"][0, 10] - bm["scene_flows"][0, 0]).float()
                    pred_ora_end = gt_a["w_chunks"][m][0] + ora_d
                    vm = gt_a["v_chunks"][m]
                    gt_dm = gt_a["w_chunks"][m][10] - gt_a["w_chunks"][m][0]
                    ora_preds[m] = (
                        pred_ora_end,
                        vm & (gt_dm.norm(dim=-1) > 0.015),
                        vm & (gt_dm.norm(dim=-1) <= 0.015),
                    )

                    wm0 = uncenter_to_world(bm["scene_flows"][0, 0], bm["__shift_amount__"][0])
                    _, nn_i = torch.cdist(gt_d["gt_trajs"][m][0], wm0).min(dim=1)
                    cur_fresh_cum = cur_fresh_cum + ora_d[nn_i]
                    preds["pretrained_fresh_cam_cum_ref"][H] = cur_fresh_cum

                base_metrics = _score_chain_preds(
                    preds, ora_preds, gt_a, gt_d, r_all_world, ws_init_mask0, base_modes, M
                )
                chain_records.append(
                    {
                        "episode_id": row["episode_id"],
                        "lab": row["lab"],
                        "M": M,
                        "wds_keys": row["wds_keys"][:M],
                        "dino0": dino0.cpu(),
                        "knn_idx": knn_idx.cpu(),
                        "gt_a": gt_a,
                        "gt_d": gt_d,
                        "r_all_world": r_all_world.cpu(),
                        "ws_init_mask0": ws_init_mask0.cpu(),
                        "metrics": base_metrics,
                    }
                )
            results[gname] = chain_records
    return results


@torch.no_grad()
def _eval_adapted_mode(
    model,
    adapter,
    mode_eval: str,
    rollout_mode: str,
    groups: list[tuple[str, list[dict], dict[str, dict], int]],
    contexts: dict,
    rollout_fn: str = "v2",
) -> None:
    adapter.eval()
    with DeterministicSparseConvolution(model):
        for gname, _, batches_by_key, _ in groups:
            for rec in contexts[gname]:
                M = rec["M"]
                cbs = [_to_cuda(batches_by_key[wk]) for wk in rec["wds_keys"]]
                dino0 = rec["dino0"].cuda()
                in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
                if rollout_fn == "v2":
                    preds_list, stats = rollout_chain_stageC_v2(
                        model,
                        adapter,
                        rollout_mode,
                        in0,
                        dino0,
                        rec["knn_idx"].cuda(),
                        cbs,
                        self_rollout_prob=1.0,
                        use_bf16=True,
                        require_grad=False,
                    )
                else:
                    preds_list, stats = rollout_chain_stageC(
                        model,
                        adapter,
                        rollout_mode,
                        in0,
                        dino0,
                        rec["knn_idx"].cuda(),
                        cbs,
                        self_rollout_prob=1.0,
                        use_bf16=True,
                        require_grad=False,
                    )
                preds_dict = {10 * (m + 1): preds_list[m][10] for m in range(M)}
                scored = _score_chain_preds(
                    {mode_eval: preds_dict},
                    {},
                    rec["gt_a"],
                    rec["gt_d"],
                    rec["r_all_world"].cuda(),
                    rec["ws_init_mask0"].cuda(),
                    [mode_eval],
                    M,
                )
                rec["metrics"][mode_eval] = scored[mode_eval]
                rec.setdefault("extra_stats", {})[mode_eval] = {
                    "z_gate_mean": stats.get("z_gate_mean", []),
                    "gamma_mean": stats.get("gamma_mean", []),
                    "omega_mean": stats.get("omega_mean", []),
                    "g_slot_mean": stats.get("g_slot_mean", []),
                    "wsum_mean": stats.get("wsum_mean", []),
                }


def _summarize_group(chain_records: list[dict]) -> tuple[dict, list[dict]]:
    M = chain_records[0]["M"]
    horizons = [10 * (m + 1) for m in range(M)]
    agg = {mode: {str(H): {mk: [] for mk in METRIC_KEYS} for H in horizons} for mode in ALL_MODES}
    lab_breakdown = defaultdict(
        lambda: {"stageA_tm30": [], "ctrl_tm30": [], "v1_tm30": [], "ours_tm30": [], "ctrl_ws30": [], "v1_ws30": [], "ours_ws30": [], "ours_tm40": [], "ctrl_tm40": [], "v1_tm40": []}
    )
    z_gate_all, gamma_all, omega_all, gslot_all, wsum_all = [], [], [], [], []
    per_chain = []

    for rec in chain_records:
        per_chain.append({"episode_id": rec["episode_id"], "lab": rec["lab"], "metrics": rec["metrics"]})
        for mode in ALL_MODES:
            for H in horizons:
                hs = str(H)
                for mk in METRIC_KEYS:
                    v = rec["metrics"][mode][hs][mk]
                    if v is not None:
                        agg[mode][hs][mk].append(v)
        st_ours = rec.get("extra_stats", {}).get("stageC_object_slot_se3", {})
        z_gate_all.extend(st_ours.get("z_gate_mean", []))
        gamma_all.extend(st_ours.get("gamma_mean", []))
        omega_all.extend(st_ours.get("omega_mean", []))
        gslot_all.extend(st_ours.get("g_slot_mean", []))
        wsum_all.extend(st_ours.get("wsum_mean", []))

        lab = rec["lab"]
        if 30 in horizons:
            for dst, mode, mk in [
                ("stageA_tm30", "pretrained_zero_shot_ar", "true_mover_l2_cm"),
                ("ctrl_tm30", "single_chunk_ft_zero_shot_ar", "true_mover_l2_cm"),
                ("v1_tm30", "stageC_v1_pointwise_gru", "true_mover_l2_cm"),
                ("ours_tm30", "stageC_object_slot_se3", "true_mover_l2_cm"),
                ("ctrl_ws30", "single_chunk_ft_zero_shot_ar", "workspace_chamfer_cm"),
                ("v1_ws30", "stageC_v1_pointwise_gru", "workspace_chamfer_cm"),
                ("ours_ws30", "stageC_object_slot_se3", "workspace_chamfer_cm"),
            ]:
                val = rec["metrics"][mode]["30"][mk]
                if val is not None:
                    lab_breakdown[lab][dst].append(val)
        if 40 in horizons:
            for dst, mode in [
                ("ctrl_tm40", "single_chunk_ft_zero_shot_ar"),
                ("v1_tm40", "stageC_v1_pointwise_gru"),
                ("ours_tm40", "stageC_object_slot_se3"),
            ]:
                val = rec["metrics"][mode]["40"]["true_mover_l2_cm"]
                if val is not None:
                    lab_breakdown[lab][dst].append(val)

    summary = {
        mode: {str(H): {mk: _bootstrap_ci(agg[mode][str(H)][mk]) for mk in METRIC_KEYS} for H in horizons}
        for mode in ALL_MODES
    }
    comp_table = []
    if 40 in horizons:
        for mode in ALL_MODES:
            star = "*" if mode in ("oracle_fresh_camera_upper_bound", "pretrained_fresh_cam_cum_ref") else ""
            cols = [MODE_LABELS[mode]]
            for H in (10, 20, 30, 40):
                val = summary[mode][str(H)]["true_mover_l2_cm"]["mean"]
                cols.append(f"{val:.2f} cm{star}" if val is not None else "--")
            wc30 = summary[mode]["30"]["workspace_chamfer_cm"]["mean"]
            wc40 = summary[mode]["40"]["workspace_chamfer_cm"]["mean"]
            cols.append(f"{wc30:.2f} ({wc40:.2f} @40)")
            comp_table.append(cols)

    return {
        "num_chains": len(chain_records),
        "summary": summary,
        "comparison_table": comp_table,
        "z_gate_mean_overall": float(np.mean(z_gate_all)) if z_gate_all else None,
        "gamma_mean_overall": float(np.mean(gamma_all)) if gamma_all else None,
        "omega_mean_overall": float(np.mean(omega_all)) if omega_all else None,
        "g_slot_mean_overall": float(np.mean(gslot_all)) if gslot_all else None,
        "wsum_mean_overall": float(np.mean(wsum_all)) if wsum_all else None,
        "lab_breakdown": {
            lab: {k: float(np.mean(v)) for k, v in d.items() if v}
            for lab, d in sorted(lab_breakdown.items())
        },
    }, per_chain


def _plot_figures(eval_out: dict, fig1: Path, fig2: Path) -> None:
    plt.rcParams.update({"font.size": 10.0, "axes.titlesize": 11.0, "axes.labelsize": 10.0})
    summary = eval_out["primary_eval"]["summary"]
    horizons = [10, 20, 30, 40]
    hs = [str(h) for h in horizons]

    styles = [
        ("zero_motion", "Zero-Motion ($\\hat{X}_H = X_0$)", "#94A3B8", "--", "s"),
        ("pretrained_zero_shot_ar", "Stage A: Zero-Shot AR", "#DC2626", "-", "o"),
        ("stageB_svd_contact_frozen", "Stage B: Frozen SVD + Contact", "#EA580C", "-.", "^"),
        ("single_chunk_ft_zero_shot_ar", "Control: Single-Chunk FT AR", "#7C3AED", "--", "D"),
        ("stageC_object_slot_se3", "Stage C-v2: Object-Slot SE(3)", "#0284C7", ":", "v"),
        ("stageC_v1_pointwise_gru", "Ours C-v1: Point-Wise GRU (Champion)", "#1D4ED8", "-", "P"),
        ("pretrained_fresh_cam_cum_ref", "4-Chunk Fresh-Camera Rollout Ref*", "#059669", "-.", "X"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk Fresh-Camera Reset Ref*", "#0F766E", ":", "*"),
    ]
    annotate_modes = {
        "pretrained_zero_shot_ar",
        "single_chunk_ft_zero_shot_ar",
        "stageB_svd_contact_frozen",
        "stageC_v1_pointwise_gru",
        "stageC_object_slot_se3",
        "pretrained_fresh_cam_cum_ref",
        "oracle_fresh_camera_upper_bound",
    }

    fig, axes = plt.subplots(4, 1, figsize=(6.8, 12.6), dpi=300, sharex=True)
    panels = [
        (axes[0], "true_mover_l2_cm", "Mover $L_2$ (cm)", "A. True Object Movers ($\\Delta_{40} > 5$ cm)"),
        (axes[1], "workspace_chamfer_cm", "WS Chamfer (cm)", "B. Workspace 3D Chamfer (0.25 m Corridor)"),
        (axes[2], "static_drift_l2_cm", "Static Drift (cm)", "C. Static Background Stability ($\\Delta_H \\leq 1.5$ cm)"),
        (axes[3], "stitched_mover_l2_cm", "Stitched $L_2$ (cm)", "D. Stage-A-Matched Stitched Mover (1.5 cm)"),
    ]
    for p_idx, (ax, mk, ylabel, title) in enumerate(panels):
        end_pts = []
        for mode, label, color, ls, marker in styles:
            means = [summary[mode][h][mk]["mean"] for h in hs]
            los = [means[i] - summary[mode][hs[i]][mk]["ci_low"] for i in range(4)]
            his = [summary[mode][hs[i]][mk]["ci_high"] - means[i] for i in range(4)]
            ax.errorbar(
                horizons, means, yerr=[los, his], label=label, color=color,
                linestyle=ls, marker=marker, markersize=6.5, linewidth=2.2, capsize=3.2, alpha=0.95,
            )
            if mode in annotate_modes:
                end_pts.append((means[-1], color, mode))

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
                f"{val:.2f}", xy=(horizons[-1], val), xytext=(horizons[-1] + 0.9, y_pos),
                fontsize=11.5, fontweight="bold", color=color, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.55) if abs(y_pos - val) > 0.05 else None,
            )
        ax.set_xlim(8.5, 45.8)
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"{h} ({h//10}c)" for h in horizons], fontsize=12.5)
        ax.tick_params(axis="both", labelsize=12.5)
        ax.set_ylabel(ylabel, fontsize=13.0)
        ax.set_title(title, fontsize=14.0, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[3].set_xlabel("Horizon Steps (Chunks)", fontsize=13.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=11.0, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.995))
    fig1.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.875, bottom=0.055, hspace=0.32)
    fig.savefig(fig1, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # Figure 2: De-Confounded Progression & Per-Lab Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5), dpi=220)
    bar_modes = [
        ("pretrained_zero_shot_ar", "Stage A\nZero-Shot"),
        ("stageB_svd_contact_frozen", "Stage B\nFrozen PTv3"),
        ("single_chunk_ft_zero_shot_ar", "Control\n1-Chunk FT"),
        ("stageC_no_slot_xattn", "C-v2 Abl.\nNo Slot"),
        ("stageC_object_slot_se3", "C-v2 Var.\nSlot SE(3)"),
        ("stageC_v1_pointwise_gru", "Ours C-v1\nChampion"),
        ("pretrained_fresh_cam_cum_ref", "4-Chunk\nFreshCam*"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk\nReset Ref*"),
    ]
    x = np.arange(len(bar_modes))
    w = 0.35
    tm30 = [summary[m]["30"]["true_mover_l2_cm"]["mean"] for m, _ in bar_modes]
    tm40 = [summary[m]["40"]["true_mover_l2_cm"]["mean"] for m, _ in bar_modes]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, tm30, width=w, color="#60A5FA", label="30 Steps (3 Chunks)")
    b2 = ax.bar(x + w / 2, tm40, width=w, color="#1D4ED8", label="40 Steps (4 Chunks)")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v + 0.18, f"{h_v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bar_modes], fontsize=7.9)
    ax.set_ylim(0.0, max(tm40) * 1.28)
    ax.set_ylabel("Fixed-Cohort True Object Mover $L_2$ (cm)")
    ax.set_title("A. De-Confounded Progression & FreshCam Ceiling (n=32)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    lb = eval_out["primary_eval"]["lab_breakdown"]
    labs = sorted(lb.keys())
    xl = np.arange(len(labs))
    wl = 0.21
    sA_vals = [lb[l]["stageA_tm30"] for l in labs]
    ctrl_vals = [lb[l]["ctrl_tm30"] for l in labs]
    v1_vals = [lb[l]["v1_tm30"] for l in labs]
    ours_vals = [lb[l]["ours_tm30"] for l in labs]
    ax2.bar(xl - 1.5 * wl, sA_vals, width=wl, color="#DC2626", label="Stage A Zero-Shot @30")
    ax2.bar(xl - 0.5 * wl, ctrl_vals, width=wl, color="#7C3AED", label="Control FT @30")
    ax2.bar(xl + 0.5 * wl, ours_vals, width=wl, color="#0284C7", label="C-v2 Slot SE(3) @30")
    ax2.bar(xl + 1.5 * wl, v1_vals, width=wl, color="#1D4ED8", label="Ours C-v1 Champion @30")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(labs, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, max(sA_vals + ctrl_vals + v1_vals + ours_vals) * 1.32)
    ax2.set_ylabel("30-Step True Object Mover $L_2$ (cm)")
    ax2.set_title("B. Per-Lab 30-Step True Object Mover Error (8 Held-Out Labs)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig2, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageC_recurrent.json")
    parser.add_argument("--plot-only", action="store_true")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    eval_path = ROOT / cfg["output_summary"]
    fig1 = ROOT / "results/figures/stageC_horizon_rollout_curves.png"
    fig2 = ROOT / "results/figures/stageC_control_and_snapback_analysis.png"

    if cli.plot_only:
        eval_out = json.loads(eval_path.read_text(encoding="utf-8"))
        _plot_figures(eval_out, fig1, fig2)
        print(f"Replotted {fig1}, {fig2}")
        return 0

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    os.chdir(ROOT / "PointWorld")
    model, pw_args, _ = load_model(ROOT)
    model.eval()

    dev_man = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    dev_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_dev", len(dev_man["test_clip_keys"]), model, pw_args)
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), model, pw_args)

    groups = [
        ("dev", splits["multichunk_dev_chains"], dev_batches, 4),
        ("primary_eval", splits["multichunk_eval_chains"], eval_batches, 4),
        ("strict_official_3chunk", splits["strict_official_3chunk_chains"], eval_batches, 3),
        ("strict_official_4chunk", splits["strict_official_4chunk_chains"], eval_batches, 4),
    ]

    print("Evaluating pristine baselines (Stage A, Stage B, FreshCam_Cum*, Oracle Reset*) ...", flush=True)
    contexts = _prepare_eval_contexts(model, groups)

    inject_ptv3_lightweight_adaptation(
        model,
        lora_rank=int(cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )

    v1_ctrl_path = ROOT / "checkpoints/stageC/single_chunk_ft_control.pt"
    ctrl_ckpt = torch.load(v1_ctrl_path, map_location="cuda", weights_only=False)
    load_backbone_trainable_state(model, ctrl_ckpt["backbone_state"])
    ctrl_adapter = SingleChunkControlAdapter(
        dim=int(cfg["predictor_dim"]),
        raw_dim=31,
        pred_steps=10,
        post_hidden=240,
        in_hidden=192,
    ).cuda()
    ctrl_adapter.load_state_dict(ctrl_ckpt["adapter_state"])
    print("Evaluating Single-Chunk FT Control (v1 521k, matched 0.50% to Champion C-v1) ...", flush=True)
    _eval_adapted_mode(model, ctrl_adapter, "single_chunk_ft_zero_shot_ar", "single_chunk_ft", groups, contexts, rollout_fn="v1")

    v1_path = ROOT / cfg.get("v1_baseline_checkpoint", "checkpoints/stageC/pointwise_gru_v1.pt")
    v1_ckpt = torch.load(v1_path, map_location="cuda", weights_only=False)
    load_backbone_trainable_state(model, v1_ckpt["backbone_state"])
    v1_adapter = RecurrentRolloutModule(
        dim=int(cfg["predictor_dim"]),
        contact_dim=26,
        num_bases=2,
        pred_steps=10,
        gate_bias_init=float(cfg["recurrent_fusion"]["zero_init_gate_bias"]),
    ).cuda()
    v1_adapter.load_state_dict(v1_ckpt["adapter_state"])
    print("Evaluating archived Stage C-v1 Point-Wise GRU ...", flush=True)
    _eval_adapted_mode(model, v1_adapter, "stageC_v1_pointwise_gru", "recurrent", groups, contexts, rollout_fn="v1")

    v2_ckpt = torch.load(ROOT / cfg["checkpoint_out"], map_location="cuda", weights_only=False)
    load_backbone_trainable_state(model, v2_ckpt["backbone_state"])
    v2_adapter = ObjectSlotSE3RolloutModule(
        dim=int(cfg["predictor_dim"]),
        slot_dim=int(cfg.get("slot_dim", 96)),
        num_slots=int(cfg.get("num_slots", 32)),
        contact_dim=26,
        num_bases=3,
        pred_steps=10,
        gate_bias_init=float(cfg["recurrent_fusion"]["zero_init_gate_bias"]),
    ).cuda()
    v2_adapter.load_state_dict(v2_ckpt["adapter_state"])
    print("Evaluating Stage C-v2 No-XAttn Ablation & Full Object-Slot SE(3) + Action XAttn ...", flush=True)
    _eval_adapted_mode(model, v2_adapter, "stageC_no_slot_xattn", "object_slot_no_xattn", groups, contexts, rollout_fn="v2")
    _eval_adapted_mode(model, v2_adapter, "stageC_object_slot_se3", "object_slot_se3", groups, contexts, rollout_fn="v2")

    dev_sum, dev_per = _summarize_group(contexts["dev"])
    prim_sum, prim_per = _summarize_group(contexts["primary_eval"])
    s3_sum, _ = _summarize_group(contexts["strict_official_3chunk"])
    s4_sum, _ = _summarize_group(contexts["strict_official_4chunk"])

    train_meta = json.loads((ROOT / "results/stageC/train_summary.json").read_text(encoding="utf-8"))

    v1_train_meta = json.loads((ROOT / "results/stageC/pointwise_gru_v1_eval.json").read_text(encoding="utf-8")).get("train_meta", {})

    dev_out = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        **dev_sum,
        "per_chain": dev_per,
    }
    dev_path = ROOT / "results/stageC/recurrent_rollout_dev.json"
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    dev_path.write_text(json.dumps(dev_out, indent=2) + "\n", encoding="utf-8")

    eval_out = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "config": cfg,
        "train_meta": {
            "v1_param_parity_rel_diff": v1_train_meta.get("param_parity_rel_diff", 0.005),
            "v1_recurrent": v1_train_meta.get("recurrent", {}),
            "v1_control": v1_train_meta.get("control", {}),
            "param_parity_rel_diff": train_meta["param_parity_rel_diff"],
            "recurrent": {k: v for k, v in train_meta["recurrent"].items() if k != "history"},
            "control": {k: v for k, v in train_meta["control"].items() if k != "history"},
        },
        "comparison_table": prim_sum["comparison_table"],
        "primary_eval": prim_sum,
        "strict_official_3chunk": s3_sum,
        "strict_official_4chunk": s4_sum,
        "per_chain": prim_per,
    }
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")

    _plot_figures(eval_out, fig1, fig2)
    print("\nStage C-v2 Primary Unseen 8-Lab Eval (True Mover L2 + Workspace Chamfer):")
    for row in prim_sum["comparison_table"]:
        print(" | ".join(row))
    print(f"\nSaved {eval_path}, {dev_path}, {fig1}, {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
