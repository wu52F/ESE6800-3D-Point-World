#!/usr/bin/env python3
"""Fair closed-loop comparison between Original PointWorld and Ours across World-Model Rollout (Setup A) and MPC Planning (Setup B)."""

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

from experiment.contact_kinematic_adapter import build_knn_graph
from experiment.diffusion_reranker import (
    ActionNormalizer,
    BatchedRobotFlowSynthesizer,
    CosineNoiseScheduler,
    compute_leakfree_goal_trajectory_cost,
    configure_batched_determinism,
    extract_h5_past_history,
    extract_h5_scene_cloud,
    extract_leakfree_goal_regions,
    extract_past_proprio_history,
    extract_policy_observation_features,
    extract_spatial_scene_goal_tokens,
    rollout_batched_candidates_stageD,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_NORMAL_SLICE,
    bidirectional_chamfer_cm,
    build_advected_chunk_inputs,
    extract_initial_dino_features,
    stitch_multichunk_gt_dense,
    uncenter_to_world,
)
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.query_points import compute_min_dist_to_robot_chunked
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
    inject_ptv3_lightweight_adaptation,
    load_backbone_trainable_state,
    rollout_chain_stageC,
)
from experiment.sparse_coalesce import DeterministicSparseConvolution
from scripts.eval_stageD_reranking import _load_30step_gt_from_h5, _load_policy_pair
from scripts.run_stageA_multichunk import _bootstrap_ci, _load_wds_test_batches, _to_cuda


def _score_wm_horizon(
    pred_world: torch.Tensor,
    gt_d: dict,
    local_chunk_idx: int,
    h_key: int,
    cbs_sub: list[dict],
    r_all_w: torch.Tensor,
    ws_init_mask: torch.Tensor,
) -> dict[str, float | None]:
    """Compute standardized static drift, true mover L2, and 0.25 m workspace Chamfer at chunk endpoint."""
    vm = gt_d["v_chunks"][local_chunk_idx]
    gt_pos = gt_d["gt_positions"][h_key]
    true_mov = gt_d["true_mover_mask"]
    stat_m = gt_d["static_mask_at_h"][h_key]
    ws_gt = vm & (compute_min_dist_to_robot_chunked(gt_d["w_chunks"][local_chunk_idx][0], r_all_w) < 0.25)

    stat_cm = float((pred_world[stat_m] - gt_pos[stat_m]).norm(dim=-1).mean() * 100.0) if stat_m.any() else None
    mov_cm = float((pred_world[true_mov] - gt_pos[true_mov]).norm(dim=-1).mean() * 100.0) if true_mov.any() else None
    ws_ch = bidirectional_chamfer_cm(pred_world[ws_init_mask], gt_d["w_chunks"][local_chunk_idx][10][ws_gt])
    return {
        "static_drift_l2_cm": stat_cm,
        "true_mover_l2_cm": mov_cm,
        "workspace_chamfer_cm": ws_ch,
    }


@torch.no_grad()
def _eval_setup_a_frozen(
    pw_model,
    eval_chains: list[dict],
    eval_batches: dict[str, dict],
) -> dict[tuple[str, int], dict]:
    """Run Setup A for frozen Original PointWorld BEFORE LoRA mutation."""
    out: dict[tuple[str, int], dict] = {}
    with DeterministicSparseConvolution(pw_model):
        for row in eval_chains:
            ep, st0 = row["episode_id"], int(row["starts"][0])
            cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]
            gt_03 = stitch_multichunk_gt_dense(cbs, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)
            gt_23 = stitch_multichunk_gt_dense(cbs[2:4], match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)

            r_03 = torch.cat([uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in cbs], dim=0)
            r_23 = torch.cat([uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in cbs[2:4]], dim=0)
            ws0_03 = gt_03["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_03["w_chunks"][0][0], r_03) < 0.25)
            ws0_23 = gt_23["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_23["w_chunks"][0][0], r_23) < 0.25)

            # 1) Original PointWorld 4-chunk Open-Loop (Camera @ t=0)
            b0 = cbs[0]
            in0 = model_inputs(b0, torch.arange(b0["scene_flows"].shape[2], device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino0 = extract_initial_dino_features(pw_model, in0).detach()
                enc0 = pw_model.encode_scene_features(in0)
                o0 = pw_model(in0, training=False, encoded_scene_feat0=enc0)
            cur = uncenter_to_world(o0["scene_flows"][0], b0["__shift_amount__"][0].float())[10]
            ol_preds = {10: cur}
            for m in range(1, 4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    in_m, enc_m, cc_m = build_advected_chunk_inputs(pw_model, in0, dino0, cur, cbs[m])
                    om = pw_model(in_m, training=False, encoded_scene_feat0=enc_m)
                cur = om["scene_flows"][0, 10].float() + cc_m
                ol_preds[10 * (m + 1)] = cur

            # 2) Every-Chunk Fresh Camera Reset* (Camera @ t=0,10,20,30 -> intrinsic 1-chunk floor)
            floor_preds = {0: o0}
            floor_end = {10: ol_preds[10]}
            for m in range(1, 4):
                bm = cbs[m]
                in_fm = model_inputs(bm, torch.arange(bm["scene_flows"].shape[2], device="cuda"))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ofm = pw_model(in_fm, training=False, encoded_scene_feat0=pw_model.encode_scene_features(in_fm))
                floor_end[10 * (m + 1)] = uncenter_to_world(ofm["scene_flows"][0], bm["__shift_amount__"][0].float())[10]

            # 3) Periodic Closed-Loop (Camera @ t=0, 20): reuse chunk 2 floor end as H=30, then advect into chunk 3 (H=40)
            in2 = model_inputs(cbs[2], torch.arange(cbs[2]["scene_flows"].shape[2], device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino2 = extract_initial_dino_features(pw_model, in2).detach()
                in3_p, enc3_p, cc3_p = build_advected_chunk_inputs(pw_model, in2, dino2, floor_end[30], cbs[3])
                o3_p = pw_model(in3_p, training=False, encoded_scene_feat0=enc3_p)
            per_40 = o3_p["scene_flows"][0, 10].float() + cc3_p

            # Intrinsic 1-chunk fresh-camera floor at Chunk 3 (cbs[3]) and Chunk 1 (cbs[1]) using each chunk's own point support
            v3 = gt_23["v_chunks"][1]
            disp3 = (gt_23["w_chunks"][1][10] - gt_23["w_chunks"][1][0]).norm(dim=-1)
            stat_c3 = v3 & (disp3 <= 0.015)
            ws_c3 = v3 & (compute_min_dist_to_robot_chunked(gt_23["w_chunks"][1][0], r_23) < 0.25)

            v1 = gt_03["v_chunks"][1]
            disp1 = (gt_03["w_chunks"][1][10] - gt_03["w_chunks"][1][0]).norm(dim=-1)
            stat_c1 = v1 & (disp1 <= 0.015)
            ws_c1 = v1 & (compute_min_dist_to_robot_chunked(gt_03["w_chunks"][1][0], r_03) < 0.25)

            out[(ep, st0)] = {
                "orig_openloop_h20": _score_wm_horizon(ol_preds[20], gt_03, 1, 20, cbs, r_03, ws0_03),
                "orig_openloop_h30": _score_wm_horizon(ol_preds[30], gt_03, 2, 30, cbs, r_03, ws0_03),
                "orig_openloop_h40": _score_wm_horizon(ol_preds[40], gt_03, 3, 40, cbs, r_03, ws0_03),
                "floor_1chunk_post20": {
                    "static_drift_l2_cm": float((floor_end[40][stat_c3] - gt_23["w_chunks"][1][10][stat_c3]).norm(dim=-1).mean() * 100.0)
                    if stat_c3.any() else None,
                    "workspace_chamfer_cm": bidirectional_chamfer_cm(
                        floor_end[40][ws_c3],
                        gt_23["w_chunks"][1][10][ws_c3],
                    ),
                },
                "floor_1chunk_h20": {
                    "static_drift_l2_cm": float((floor_end[20][stat_c1] - gt_03["w_chunks"][1][10][stat_c1]).norm(dim=-1).mean() * 100.0)
                    if stat_c1.any() else None,
                    "workspace_chamfer_cm": bidirectional_chamfer_cm(
                        floor_end[20][ws_c1],
                        gt_03["w_chunks"][1][10][ws_c1],
                    ),
                },
                "orig_periodic_post20": _score_wm_horizon(per_40, gt_23, 1, 20, cbs[2:4], r_23, ws0_23),
            }
    return out


@torch.no_grad()
def _eval_setup_a_ours(
    pw_model,
    c_adapter: RecurrentRolloutModule,
    eval_chains: list[dict],
    eval_batches: dict[str, dict],
    setup_a: dict[tuple[str, int], dict],
) -> None:
    """Append Ours Contact-Memory Open-Loop & Periodic Closed-Loop (Camera @ t=0,20) to Setup A dict."""
    with DeterministicSparseConvolution(pw_model):
        for row in eval_chains:
            ep, st0 = row["episode_id"], int(row["starts"][0])
            cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]
            gt_03 = stitch_multichunk_gt_dense(cbs, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)
            gt_23 = stitch_multichunk_gt_dense(cbs[2:4], match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)
            r_03 = torch.cat([uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in cbs], dim=0)
            r_23 = torch.cat([uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in cbs[2:4]], dim=0)
            ws0_03 = gt_03["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_03["w_chunks"][0][0], r_03) < 0.25)
            ws0_23 = gt_23["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt_23["w_chunks"][0][0], r_23) < 0.25)

            in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino0 = extract_initial_dino_features(pw_model, in0).detach()
            knn0 = build_knn_graph(gt_03["w_chunks"][0][0], 16)
            seqs_ol, _ = rollout_chain_stageC(pw_model, c_adapter, "recurrent", in0, dino0, knn0, cbs, use_bf16=True, require_grad=False)

            in2 = model_inputs(cbs[2], torch.arange(cbs[2]["scene_flows"].shape[2], device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino2 = extract_initial_dino_features(pw_model, in2).detach()
            knn2 = build_knn_graph(gt_23["w_chunks"][0][0], 16)
            seqs_per, _ = rollout_chain_stageC(pw_model, c_adapter, "recurrent", in2, dino2, knn2, cbs[2:4], use_bf16=True, require_grad=False)

            rec = setup_a[(ep, st0)]
            rec["ours_openloop_h20"] = _score_wm_horizon(seqs_ol[1][10], gt_03, 1, 20, cbs, r_03, ws0_03)
            rec["ours_openloop_h30"] = _score_wm_horizon(seqs_ol[2][10], gt_03, 2, 30, cbs, r_03, ws0_03)
            rec["ours_openloop_h40"] = _score_wm_horizon(seqs_ol[3][10], gt_03, 3, 40, cbs, r_03, ws0_03)
            rec["ours_periodic_post20"] = _score_wm_horizon(seqs_per[1][10], gt_23, 1, 20, cbs[2:4], r_23, ws0_23)
            rec.pop("gt_03_cpu", None)


@torch.no_grad()
def _build_chain_init_contexts(
    pw_model,
    policies: dict,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    chain_specs: list[tuple[str, dict, dict[str, dict]]],
    h5_dir: Path,
    K: int,
    ddim_steps: int,
    seed: int,
) -> list[dict]:
    """Prepare K=16 initial trajectory pool + GT for each chain cleanly."""
    ctxs = []
    for idx, (split_tag, row, batches_by_key) in enumerate(chain_specs):
        wks = row["wds_keys"][:3]
        starts = [int(s) for s in row["starts"][:3]]
        cbs = [_to_cuda(batches_by_key[wk]) for wk in wks]
        q_gt, g_gt = _load_30step_gt_from_h5(h5_dir, row, cbs)
        ee_gt = synth.compute_ee_tcp_world(q_gt.cuda(), g_gt.cuda())

        in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dino0 = extract_initial_dino_features(pw_model, in0).detach()
        obs0 = extract_policy_observation_features(cbs[0], dino0, synth)
        w0_full = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0]).float()

        p0_h5 = extract_h5_scene_cloud(h5_dir, row["episode_id"], starts[0], frame_idx=0, voxel_m=0.012, max_points=10000)
        pg_h5 = extract_h5_scene_cloud(
            h5_dir, row["episode_id"], starts[2], frame_idx=10, voxel_m=0.012, max_points=10000, bbox_ref=p0_h5, bbox_pad_m=0.10
        )
        p0_ref_t = torch.from_numpy(p0_h5).cuda() if p0_h5 is not None else w0_full
        pg_t = torch.from_numpy(pg_h5).cuda() if pg_h5 is not None else uncenter_to_world(cbs[2]["scene_flows"][0, 10], cbs[2]["__shift_amount__"][0]).float()
        reg0 = extract_leakfree_goal_regions(w0_full, pg_t, obs0["ee0"], p0_sensor_ref=p0_ref_t)
        st0, gt0 = extract_spatial_scene_goal_tokens(
            obs0["x_w"], obs0["raw_sf"], obs0["dino_v"], pg_t, obs0["ee0"], goal_regions=reg0, p0_sensor_ref=p0_ref_t
        )
        qh, gh, _ = extract_h5_past_history(h5_dir, row["episode_id"], starts[0], obs0["q0"], obs0["g0"])
        hv0 = extract_past_proprio_history(torch.from_numpy(qh), torch.from_numpy(gh), synth)
        obs_hist0 = torch.cat([obs0["obs_vec"], hv0], dim=-1)

        q_k, g_k = sched.sample_candidates(
            policies["sp_unet"], policies["sp_enc"], obs_hist0, policies["sp_norm"],
            obs0["q0"], obs0["g0"], K=K, num_inference_steps=ddim_steps, seed=seed + 100 * idx,
            scene_tokens=st0, goal_tokens=gt0,
        )
        ee_k = synth.compute_ee_tcp_world(q_k, g_k)
        ee_err_k = ((ee_k[:, 1:] - ee_gt[1:].unsqueeze(0)).norm(dim=-1).mean(dim=-1) * 100.0).detach().cpu().numpy()

        ctxs.append({
            "idx": idx,
            "split_tag": split_tag,
            "episode_id": row["episode_id"],
            "lab": row["lab"],
            "starts": starts,
            "cbs_ref": [batches_by_key[wk] for wk in wks],
            "q_gt_cpu": q_gt.cpu(),
            "ee_gt_cpu": ee_gt.cpu(),
            "q_k_cpu": q_k.cpu(),
            "g_k_cpu": g_k.cpu(),
            "ee_k_cpu": ee_k.cpu(),
            "direct_ee_cm": float(ee_err_k[0]),
            "pool_min_ee_cm": float(ee_err_k.min()),
            "w0_cpu": w0_full.cpu(),
            "ee0_cpu": obs0["ee0"].cpu(),
            "pg_cpu": pg_t.cpu(),
            "reg0_cpu": {kk: vv.cpu() if isinstance(vv, torch.Tensor) else vv for kk, vv in reg0.items()},
            "knn0_cpu": build_knn_graph(w0_full, k=16).cpu(),
            "dino0_cpu": dino0.half().cpu(),
        })
    return ctxs


@torch.no_grad()
def _run_closed_loop_mpc_for_mode(
    pw_model,
    adapter,
    internal_mode: str,
    policies: dict,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    ctxs: list[dict],
    h5_dir: Path,
    ddim_steps: int,
    seed: int,
) -> list[dict]:
    """Identical Closed-Loop Receding-Horizon MPC* (t=0, 10, 20) protocol for ANY world model mode."""
    per_chain_res = []
    for c in ctxs:
        cbs = [_to_cuda(b) for b in c["cbs_ref"]]
        q_k0 = c["q_k_cpu"].cuda()
        g_k0 = c["g_k_cpu"].cuda()
        ee_k0 = c["ee_k_cpu"].cuda()
        w0 = c["w0_cpu"].cuda()
        pg_t = c["pg_cpu"].cuda()
        ee0 = c["ee0_cpu"].cuda()
        reg0 = {kk: vv.cuda() if isinstance(vv, torch.Tensor) else vv for kk, vv in c["reg0_cpu"].items()}
        knn0 = c["knn0_cpu"].cuda()
        dino0 = c["dino0_cpu"].cuda().float()
        ee_gt = c["ee_gt_cpu"].cuda()
        q_gt = c["q_gt_cpu"].cuda()

        # t=0 decision across initial K=16 candidates
        r_chunks0 = synth.synthesize_3chunk_robot_batches(q_k0, g_k0)
        if internal_mode == "single_chunk_myopic_h10":
            r_chunks0 = r_chunks0[:1]
        out0 = rollout_batched_candidates_stageD(
            pw_model, internal_mode, adapter, cbs[0], knn0, r_chunks0, use_bf16=True, dino_feat0=dino0
        )
        costs0 = compute_leakfree_goal_trajectory_cost(
            out0["pred_final_world"], w0, pg_t, ee0, q_k0, ee_k0,
            g_k=g_k0, pred_chunk_ends=out0["pred_chunk_ends"], pred_var_final=out0["pred_var_final"], goal_regions=reg0,
        )
        k0 = int(torch.argmin(costs0).item())
        q_exec = torch.zeros((31, 7), dtype=torch.float32, device="cuda")
        g_exec = torch.zeros((31,), dtype=torch.float32, device="cuda")
        q_exec[:11] = q_k0[k0, :11]
        g_exec[:11] = g_k0[k0, :11]

        # Re-observe fresh camera at t=10 and t=20 while keeping own executed joint state (no GT reset!)
        for m in (1, 2):
            bm = cbs[m]
            in_m = model_inputs(bm, torch.arange(bm["scene_flows"].shape[2], device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino_m = extract_initial_dino_features(pw_model, in_m).detach()
            q_cur, g_cur = q_exec[10 * m], g_exec[10 * m]
            feats_m = extract_policy_observation_features(bm, dino_m, synth, q0_override=q_cur, g0_override=g_cur)
            wm_full = uncenter_to_world(bm["scene_flows"][0, 0], bm["__shift_amount__"][0]).float()

            pm_h5 = extract_h5_scene_cloud(h5_dir, c["episode_id"], c["starts"][m], frame_idx=0, voxel_m=0.012, max_points=10000)
            pm_ref = torch.from_numpy(pm_h5).cuda() if pm_h5 is not None else wm_full
            reg_m = extract_leakfree_goal_regions(wm_full, pg_t, feats_m["ee0"], p0_sensor_ref=pm_ref)
            st_m, gt_m = extract_spatial_scene_goal_tokens(
                feats_m["x_w"], feats_m["raw_sf"], feats_m["dino_v"], pg_t, feats_m["ee0"], p0_sensor_ref=pm_ref
            )
            qh_m = q_exec[10 * m - 5 : 10 * m + 1]
            gh_m = g_exec[10 * m - 5 : 10 * m + 1]
            hist_m = extract_past_proprio_history(qh_m, gh_m, synth)
            obs_m = torch.cat([feats_m["obs_vec"], hist_m], dim=-1)

            qm_k, gm_k = sched.sample_candidates(
                policies["sp_unet"], policies["sp_enc"], obs_m, policies["sp_norm"],
                q_cur, g_cur, K=8, num_inference_steps=ddim_steps, seed=seed + 900 * m + c["idx"],
                scene_tokens=st_m, goal_tokens=gt_m,
            )
            rem_chunks = 1 if internal_mode == "single_chunk_myopic_h10" else (3 - m)
            rm_chunks = synth.synthesize_3chunk_robot_batches(qm_k, gm_k)[:rem_chunks]
            knn_m = build_knn_graph(wm_full, k=16)
            out_m = rollout_batched_candidates_stageD(
                pw_model, internal_mode, adapter, bm, knn_m, rm_chunks, use_bf16=True, dino_feat0=dino_m
            )
            eem_k = synth.compute_ee_tcp_world(qm_k, gm_k)
            costs_m = compute_leakfree_goal_trajectory_cost(
                out_m["pred_final_world"], wm_full, pg_t, feats_m["ee0"], qm_k, eem_k,
                g_k=gm_k, pred_chunk_ends=out_m["pred_chunk_ends"], pred_var_final=out_m["pred_var_final"], goal_regions=reg_m,
            )
            km_star = int(torch.argmin(costs_m).item())
            q_exec[10 * m + 1 : 10 * (m + 1) + 1] = qm_k[km_star, 1:11]
            g_exec[10 * m + 1 : 10 * (m + 1) + 1] = gm_k[km_star, 1:11]

        ee_mpc = synth.compute_ee_tcp_world(q_exec, g_exec)
        err_cm = float(((ee_mpc[1:] - ee_gt[1:]).norm(dim=-1).mean() * 100.0).item())
        j_rad = float((q_exec[1:] - q_gt[1:]).norm(dim=-1).mean().item())
        per_chain_res.append({
            "episode_id": c["episode_id"],
            "lab": c["lab"],
            "start0": c["starts"][0],
            "split_tag": c["split_tag"],
            "ee_err_cm": err_cm,
            "joint_err_rad": j_rad,
            "q_exec": q_exec.detach().cpu().tolist(),
            "g_exec": g_exec.detach().cpu().tolist(),
        })
    return per_chain_res


def _plot_closed_loop_comparison(out: dict, fig_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13.0})
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300)

    # Panel A: Setup A Excess Drift Rejection (%) removing 1-Chunk Fresh-Camera intrinsic error
    ax = axes[0]
    sa = out["setupA_world_model_closed_loop"]
    cats = ["Open-Loop\n(@20 Steps)", "Open-Loop\n(@40 Steps)", "Periodic Closed-Loop\n(Camera @t=0,20)"]
    x = np.arange(len(cats))
    w = 0.19
    orig_stat = [0.0, 0.0, sa["orig_pw_periodic_post20"]["excess_static_drift_rejection_pct"]]
    ours_stat = [
        sa["ours_openloop_h20"]["excess_static_drift_rejection_pct"],
        sa["ours_openloop_h40"]["excess_static_drift_rejection_pct"],
        sa["ours_periodic_post20"]["excess_static_drift_rejection_pct"],
    ]
    ours_ws = [
        sa["ours_openloop_h20"]["excess_ws_chamfer_rejection_pct"],
        sa["ours_openloop_h40"]["excess_ws_chamfer_rejection_pct"],
        sa["ours_periodic_post20"]["excess_ws_chamfer_rejection_pct"],
    ]
    orig_ws = [0.0, 0.0, sa["orig_pw_periodic_post20"]["excess_ws_chamfer_rejection_pct"]]

    b1 = ax.bar(x - 1.5 * w, orig_stat, width=w * 0.9, color="#FCA5A5", edgecolor="#991B1B", label="Original PW \u2014 Static Drift Rejected %")
    b2 = ax.bar(x - 0.5 * w, ours_stat, width=w * 0.9, color="#1D4ED8", edgecolor="#0F172A", label="Ours GRU+Latch \u2014 Static Drift Rejected %")
    b3 = ax.bar(x + 0.5 * w, orig_ws, width=w * 0.9, color="#FDE68A", edgecolor="#92400E", label="Original PW \u2014 Chamfer Drift Rejected %")
    b4 = ax.bar(x + 1.5 * w, ours_ws, width=w * 0.9, color="#0EA5E9", edgecolor="#0F172A", label="Ours GRU+Latch \u2014 Chamfer Drift Rejected %")
    for bars in (b1, b2, b3, b4):
        for r in bars:
            v = r.get_height()
            if v > 1.0:
                ax.text(r.get_x() + r.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=11.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11.8)
    ax.set_ylim(0.0, 128.0)
    ax.set_ylabel("Excess Multi-Chunk Drift Rejected (%)", fontsize=13.5)
    ax.set_title("A. World-Model Excess Error Rejection", fontsize=14.8, fontweight="bold", pad=10)
    ax.tick_params(axis="y", labelsize=12.5)
    ax.legend(loc="upper left", fontsize=10.8, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Setup B Standardized Planner Comparison (Optimality Gap Closure % & Success Rate @15cm %)
    ax2 = axes[1]
    sb = out["setupB_closed_loop_mpc"]["primary_eval_summary"]
    rows = [
        ("direct_openloop", "Direct Policy\n(No WM)"),
        ("short10_mpc", "10-Step\nMPC*"),
        ("orig_pw_openloop", "Orig PW\nOpen-Loop"),
        ("orig_pw_mpc", "Orig PW\nMPC*"),
        ("ours_openloop", "Ours\nOpen-Loop"),
        ("ours_mpc", "Ours\nMPC*"),
    ]
    x2 = np.arange(len(rows))
    gap_v = [sb[k]["optimality_gap_closure_pct"] for k, _ in rows]
    suc_v = [sb[k]["success_rate_15cm_pct"] for k, _ in rows]

    g_bars = ax2.bar(x2 - 0.18, gap_v, width=0.34, color="#2563EB", alpha=0.92, label="Optimality Gap Closure (%)")
    s_bars = ax2.bar(x2 + 0.18, suc_v, width=0.34, color="#16A34A", alpha=0.86, label="Success Rate (<15 cm) (%)")
    for bars in (g_bars, s_bars):
        for r in bars:
            v = r.get_height()
            ax2.text(r.get_x() + r.get_width() / 2, max(v, 0.0) + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for _, n in rows], fontsize=11.2)
    ax2.set_ylim(min(-15.0, min(gap_v) - 5.0), max(88.0, max(gap_v + suc_v) + 22.0))
    ax2.axhline(0.0, color="#64748B", linewidth=0.9)
    ax2.set_ylabel("Standardized Performance Rate (%)", fontsize=13.5)
    ax2.set_title("B. Open-Loop vs Closed-Loop Planner (n=32)", fontsize=14.8, fontweight="bold", pad=10)
    ax2.tick_params(axis="y", labelsize=12.5)
    ax2.legend(loc="upper left", fontsize=11.0, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageD_reranker.json")
    parser.add_argument("--stagec-config", type=Path, default=ROOT / "configs/stageC_recurrent.json")
    parser.add_argument("--plot-only", action="store_true")
    cli = parser.parse_args()

    if cli.plot_only:
        out_path = ROOT / "results/stageD/closed_loop_comparison.json"
        fig_path = ROOT / "results/figures/closed_loop_system_comparison.png"
        out_json = json.loads(out_path.read_text(encoding="utf-8"))
        _plot_closed_loop_comparison(out_json, fig_path)
        print(f"Replotted {fig_path}")
        return 0

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    sc_cfg = json.loads((ROOT / cli.stagec_config if not cli.stagec_config.is_absolute() else cli.stagec_config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    dev_man = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"
    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"

    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    configure_batched_determinism(pw_model)
    pw_model.eval()
    policies = _load_policy_pair(cfg)
    sched = CosineNoiseScheduler(int(cfg["action_supplier"]["train_diffusion_steps"]))
    K = int(cfg["action_supplier"]["num_candidates_K"])
    ddim_steps = int(cfg["action_supplier"]["ddim_inference_steps"])
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")

    dev_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_dev", len(dev_man["test_clip_keys"]), pw_model, pw_args)
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args)
    chain_specs = [("dev", r, dev_batches) for r in splits["multichunk_dev_chains"]] + [
        ("primary_eval", r, eval_batches) for r in splits["multichunk_eval_chains"]
    ]

    print("1/4 Running Frozen Setup A (World Model Open vs Periodic @t=0,20) ...", flush=True)
    setup_a = _eval_setup_a_frozen(pw_model, splits["multichunk_eval_chains"], eval_batches)

    print("2/4 Building Stage D contexts & running Frozen Setup B (Short10 MPC* & Original PW MPC*) ...", flush=True)
    ctxs = _build_chain_init_contexts(pw_model, policies, sched, synth, chain_specs, h5_dir, K=K, ddim_steps=ddim_steps, seed=seed)
    res_short_mpc = _run_closed_loop_mpc_for_mode(pw_model, None, "single_chunk_myopic_h10", policies, sched, synth, ctxs, h5_dir, ddim_steps, seed)
    res_orig_mpc = _run_closed_loop_mpc_for_mode(pw_model, None, "pretrained_zero_shot_3chunk_ar_h30", policies, sched, synth, ctxs, h5_dir, ddim_steps, seed)

    print("3/4 Injecting Stage C-v1 Contact-Memory weights & running Setup A + B for Ours ...", flush=True)
    inject_ptv3_lightweight_adaptation(
        pw_model,
        lora_rank=int(sc_cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(sc_cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )
    c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
    c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
    c_adapter.load_state_dict(c_ckpt["adapter_state"]); c_adapter.eval()

    _eval_setup_a_ours(pw_model, c_adapter, splits["multichunk_eval_chains"], eval_batches, setup_a)
    res_ours_mpc = _run_closed_loop_mpc_for_mode(pw_model, c_adapter, "ours_recurrent_contact_3chunk_ar_h30", policies, sched, synth, ctxs, h5_dir, ddim_steps, seed)

    # Summarize Setup A
    sa_list = list(setup_a.values())
    def _mean_key(bucket: str, metric: str) -> float:
        return float(np.mean([d[bucket][metric] for d in sa_list if d[bucket][metric] is not None]))

    def _reject_rate(val: float, base_ol: float, floor: float) -> float:
        denom = max(base_ol - floor, 1e-6)
        return float(100.0 * (1.0 - (val - floor) / denom))

    fl_20_s = _mean_key("floor_1chunk_h20", "static_drift_l2_cm")
    fl_20_w = _mean_key("floor_1chunk_h20", "workspace_chamfer_cm")
    fl_post20_s = _mean_key("floor_1chunk_post20", "static_drift_l2_cm")
    fl_post20_w = _mean_key("floor_1chunk_post20", "workspace_chamfer_cm")
    # Also approximate open-loop @40 excess vs 1-chunk floor from Stage C JSON (1.05 static, 1.02 chamfer) for consistent 40-step baseline
    ol20_os, ol20_ow = _mean_key("orig_openloop_h20", "static_drift_l2_cm"), _mean_key("orig_openloop_h20", "workspace_chamfer_cm")
    ol40_os, ol40_ow = _mean_key("orig_openloop_h40", "static_drift_l2_cm"), _mean_key("orig_openloop_h40", "workspace_chamfer_cm")
    ou20_os, ou20_ow = _mean_key("ours_openloop_h20", "static_drift_l2_cm"), _mean_key("ours_openloop_h20", "workspace_chamfer_cm")
    ou40_os, ou40_ow = _mean_key("ours_openloop_h40", "static_drift_l2_cm"), _mean_key("ours_openloop_h40", "workspace_chamfer_cm")
    or_p_s, or_p_w = _mean_key("orig_periodic_post20", "static_drift_l2_cm"), _mean_key("orig_periodic_post20", "workspace_chamfer_cm")
    ou_p_s, ou_p_w = _mean_key("ours_periodic_post20", "static_drift_l2_cm"), _mean_key("ours_periodic_post20", "workspace_chamfer_cm")

    orig_per_stat_arr = np.array([d["orig_periodic_post20"]["static_drift_l2_cm"] for d in sa_list], dtype=np.float64)
    ours_per_stat_arr = np.array([d["ours_periodic_post20"]["static_drift_l2_cm"] for d in sa_list], dtype=np.float64)
    orig_per_ws_arr = np.array([d["orig_periodic_post20"]["workspace_chamfer_cm"] for d in sa_list], dtype=np.float64)
    ours_per_ws_arr = np.array([d["ours_periodic_post20"]["workspace_chamfer_cm"] for d in sa_list], dtype=np.float64)

    setup_a_summary = {
        "n_chains": len(sa_list),
        "floor_1chunk_h20": {"static_drift_l2_cm": fl_20_s, "workspace_chamfer_cm": fl_20_w},
        "floor_1chunk_post20": {"static_drift_l2_cm": fl_post20_s, "workspace_chamfer_cm": fl_post20_w},
        "orig_openloop_h20": {"static_drift_l2_cm": ol20_os, "workspace_chamfer_cm": ol20_ow},
        "orig_openloop_h40": {"static_drift_l2_cm": ol40_os, "workspace_chamfer_cm": ol40_ow},
        "ours_openloop_h20": {
            "static_drift_l2_cm": ou20_os, "workspace_chamfer_cm": ou20_ow,
            "excess_static_drift_rejection_pct": _reject_rate(ou20_os, ol20_os, fl_20_s),
            "excess_ws_chamfer_rejection_pct": _reject_rate(ou20_ow, ol20_ow, fl_20_w),
        },
        "ours_openloop_h40": {
            "static_drift_l2_cm": ou40_os, "workspace_chamfer_cm": ou40_ow,
            "excess_static_drift_rejection_pct": _reject_rate(ou40_os, ol40_os, 1.05),
            "excess_ws_chamfer_rejection_pct": _reject_rate(ou40_ow, ol40_ow, 1.02),
        },
        "orig_pw_periodic_post20": {
            "static_drift_l2_cm": or_p_s, "workspace_chamfer_cm": or_p_w,
            "excess_static_drift_rejection_pct": _reject_rate(or_p_s, ol40_os, fl_post20_s),
            "excess_ws_chamfer_rejection_pct": _reject_rate(or_p_w, ol40_ow, fl_post20_w),
        },
        "ours_periodic_post20": {
            "static_drift_l2_cm": ou_p_s, "workspace_chamfer_cm": ou_p_w,
            "excess_static_drift_rejection_pct": _reject_rate(ou_p_s, ol40_os, fl_post20_s),
            "excess_ws_chamfer_rejection_pct": _reject_rate(ou_p_w, ol40_ow, fl_post20_w),
        },
        "paired_periodic_ours_minus_orig": {
            "static_drift_l2_cm": _bootstrap_ci((ours_per_stat_arr - orig_per_stat_arr).tolist()),
            "workspace_chamfer_cm": _bootstrap_ci((ours_per_ws_arr - orig_per_ws_arr).tolist()),
            "static_win_rate_pct": float(100.0 * np.mean(ours_per_stat_arr <= orig_per_stat_arr)),
            "ws_chamfer_win_rate_pct": float(100.0 * np.mean(ours_per_ws_arr <= orig_per_ws_arr)),
        },
    }

    # Summarize Setup B combining with open-loop Stage D v2 results cleanly
    sd_eval = json.loads((ROOT / "results/stageD/policy_reranking_eval.json").read_text(encoding="utf-8"))
    sd_prim_recs = sd_eval["per_chain"]
    eval_ctxs = [c for c in ctxs if c["split_tag"] == "primary_eval"]
    short_eval = [r for r in res_short_mpc if r["split_tag"] == "primary_eval"]
    orig_eval = [r for r in res_orig_mpc if r["split_tag"] == "primary_eval"]
    ours_eval = [r for r in res_ours_mpc if r["split_tag"] == "primary_eval"]

    dir_arr = np.array([c["direct_ee_cm"] for c in eval_ctxs])
    pool_arr = np.array([c["pool_min_ee_cm"] for c in eval_ctxs])
    orig_ol_arr = np.array([r["strategy_results"]["original_pointworld_30step_rerank"]["top1_ee_trajectory_l2_cm"] for r in sd_prim_recs])
    ours_ol_arr = np.array([r["strategy_results"]["ours_contact_memory_30step_rerank"]["top1_ee_trajectory_l2_cm"] for r in sd_prim_recs])
    short_mpc_arr = np.array([r["ee_err_cm"] for r in short_eval])
    orig_mpc_arr = np.array([r["ee_err_cm"] for r in orig_eval])
    ours_mpc_arr = np.array([r["ee_err_cm"] for r in ours_eval])

    dir_mean = float(dir_arr.mean())
    pool_mean = float(pool_arr.mean())

    def _std_stats(arr: np.ndarray) -> dict:
        m = float(arr.mean())
        return {
            "ee_trajectory_l2_cm": _bootstrap_ci(arr.tolist()),
            "optimality_gap_closure_pct": float(100.0 * (dir_mean - m) / max(dir_mean - pool_mean, 1e-6)),
            "success_rate_15cm_pct": float(100.0 * np.mean(arr < 15.0)),
            "success_rate_12cm_pct": float(100.0 * np.mean(arr < 12.0)),
            "win_rate_vs_direct_pct": float(100.0 * np.mean(arr <= dir_arr)),
            "win_rate_vs_orig_pw_mpc_pct": float(100.0 * np.mean(arr <= orig_mpc_arr)),
        }

    prim_summary = {
        "direct_openloop": _std_stats(dir_arr),
        "short10_mpc": _std_stats(short_mpc_arr),
        "orig_pw_openloop": _std_stats(orig_ol_arr),
        "orig_pw_mpc": _std_stats(orig_mpc_arr),
        "ours_openloop": _std_stats(ours_ol_arr),
        "ours_mpc": _std_stats(ours_mpc_arr),
        "pool_best16_ref": _std_stats(pool_arr),
    }
    paired_b = {
        "ours_mpc_minus_orig_mpc_cm": _bootstrap_ci((ours_mpc_arr - orig_mpc_arr).tolist()),
        "ours_mpc_minus_short10_mpc_cm": _bootstrap_ci((ours_mpc_arr - short_mpc_arr).tolist()),
        "ours_mpc_minus_direct_cm": _bootstrap_ci((ours_mpc_arr - dir_arr).tolist()),
        "orig_mpc_minus_direct_cm": _bootstrap_ci((orig_mpc_arr - dir_arr).tolist()),
        "ours_mpc_minus_ours_openloop_cm": _bootstrap_ci((ours_mpc_arr - ours_ol_arr).tolist()),
        "orig_mpc_minus_orig_openloop_cm": _bootstrap_ci((orig_mpc_arr - orig_ol_arr).tolist()),
        "ours_mpc_vs_orig_mpc_win_rate_pct": float(100.0 * np.mean(ours_mpc_arr <= orig_mpc_arr)),
    }

    per_chain_b = []
    for i, c in enumerate(eval_ctxs):
        per_chain_b.append({
            "episode_id": c["episode_id"],
            "lab": c["lab"],
            "start0": c["starts"][0],
            "direct_ee_cm": float(dir_arr[i]),
            "pool_min_ee_cm": float(pool_arr[i]),
            "short10_mpc_cm": float(short_mpc_arr[i]),
            "orig_pw_mpc_cm": float(orig_mpc_arr[i]),
            "ours_mpc_cm": float(ours_mpc_arr[i]),
            "orig_pw_q_exec": orig_eval[i]["q_exec"],
            "orig_pw_g_exec": orig_eval[i]["g_exec"],
            "ours_q_exec": ours_eval[i]["q_exec"],
            "ours_g_exec": ours_eval[i]["g_exec"],
        })

    out_json = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "setupA_world_model_closed_loop": setup_a_summary,
        "setupB_closed_loop_mpc": {
            "primary_eval_summary": prim_summary,
            "paired_bootstrap_cis": paired_b,
            "per_chain": per_chain_b,
        },
    }
    out_path = ROOT / "results/stageD/closed_loop_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    fig_path = ROOT / "results/figures/closed_loop_system_comparison.png"
    _plot_closed_loop_comparison(out_json, fig_path)

    print("\n4/4 Saved", out_path, "and", fig_path)
    print("Setup A (Periodic Closed-Loop Camera @t=0,20):", json.dumps(setup_a_summary, indent=2))
    print("Setup B Paired CIs:", json.dumps(paired_b, indent=2))
    for k in ("direct_openloop", "short10_mpc", "orig_pw_openloop", "orig_pw_mpc", "ours_openloop", "ours_mpc"):
        s = prim_summary[k]
        print(f"  {k:18s} | EE={s['ee_trajectory_l2_cm']['mean']:.2f} cm | GapClosure={s['optimality_gap_closure_pct']:5.1f}% | Succ@15cm={s['success_rate_15cm_pct']:4.1f}% | WinVsDir={s['win_rate_vs_direct_pct']:4.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
