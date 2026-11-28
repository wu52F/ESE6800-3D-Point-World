#!/usr/bin/env python3
"""Evaluate Stage D v2 Diffusion Policy + Leak-Free World-Model Planning (9-row benchmark)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import h5py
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
    ACTION_DIM,
    HORIZON_STEPS,
    OBS_DIM,
    OBS_HIST_DIM,
    ActionNormalizer,
    BatchedRobotFlowSynthesizer,
    ConditionalUNet1D,
    CosineNoiseScheduler,
    SceneObservationEncoder,
    SpatialGoalCrossAttnUNet1D,
    SpatialGoalPolicyEncoder,
    compute_leakfree_goal_trajectory_cost,
    configure_batched_determinism,
    extract_h5_past_history,
    extract_h5_scene_cloud,
    extract_leakfree_goal_regions,
    extract_past_proprio_history,
    extract_policy_observation_features,
    extract_spatial_scene_goal_tokens,
    plan_cem_warmstarted_16,
    rollout_batched_candidates_stageD,
    spearman_rank_correlation,
)
from experiment.feature_cache import ImageFeatureCache
from experiment.multichunk_advection import extract_initial_dino_features, uncenter_to_world
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
    SingleChunkControlAdapter,
    inject_ptv3_lightweight_adaptation,
    load_backbone_trainable_state,
)
from scripts.run_stageA_multichunk import _bootstrap_ci, _load_wds_test_batches, _to_cuda

# Internal world-model rollout keys (must match rollout_batched_candidates_stageD)
RERANKER_MODE_TO_STRATEGY = {
    "single_chunk_myopic_h10": "short_horizon_10step_rerank",
    "pretrained_zero_shot_3chunk_ar_h30": "original_pointworld_30step_rerank",
    "single_chunk_ft_3chunk_ar_h30": "finetuned_1chunk_30step_rerank",
    "ours_recurrent_contact_3chunk_ar_h30": "ours_contact_memory_30step_rerank",
}

ALL_DISPLAY_STRATEGIES = [
    "single_frame_direct_policy",
    "spatial_goal_direct_policy",
    "short_horizon_10step_rerank",
    "original_pointworld_30step_rerank",
    "finetuned_1chunk_30step_rerank",
    "ours_contact_memory_30step_rerank",
    "ours_contact_memory_cem_16",
    "closed_loop_camera_replan_mpc",
    "candidate_pool_best_of_16_ref",
]

STRATEGY_LABELS = {
    "single_frame_direct_policy": "Single-Frame Direct Policy (t=0, No Goal, No WM)",
    "spatial_goal_direct_policy": "History+Goal Direct Policy (k=0, No WM)",
    "short_horizon_10step_rerank": "10-Step Short-Horizon Rerank (K=16)",
    "original_pointworld_30step_rerank": "Original PointWorld 30-Step Rerank (K=16)",
    "finetuned_1chunk_30step_rerank": "10-Step Fine-Tuned PW 30-Step Rerank (K=16)",
    "ours_contact_memory_30step_rerank": "Ours: Contact-Memory 30-Step Rerank (K=16)",
    "ours_contact_memory_cem_16": "Ours: Contact-Memory 2-Round CEM (8+8=16)",
    "closed_loop_camera_replan_mpc": "Closed-Loop Camera Re-Plan* (t=0,10,20)",
    "candidate_pool_best_of_16_ref": "Candidate Pool Best-of-16 Reference*",
}

KS_SCALE = [1, 2, 4, 8, 16]


def _load_30step_gt_from_h5(h5_dir: Path, row: dict, cbs: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Load exact contiguous 31-frame joint & gripper GT matching the 3 chunks (for evaluation only)."""
    ep = row["episode_id"]
    starts = row["starts"][:3]
    h5p = h5_dir / f"{ep}_flows.h5"
    if h5p.is_file():
        cks = [f"{sf}:{sf + 11}" for sf in starts]
        with h5py.File(h5p, "r") as f:
            if all(ck in f for ck in cks):
                q = np.concatenate([f[cks[0]]["joint_positions"][:]] + [f[ck]["joint_positions"][1:] for ck in cks[1:]], axis=0)
                g = np.concatenate([f[cks[0]]["gripper_positions"][:]] + [f[ck]["gripper_positions"][1:] for ck in cks[1:]], axis=0)
                return torch.from_numpy(q.astype(np.float32)), torch.from_numpy(g.astype(np.float32))
    q = torch.cat([cbs[0]["joint_positions"][0].cpu()] + [b["joint_positions"][0, 1:].cpu() for b in cbs[1:3]], dim=0)
    g = torch.cat([cbs[0]["gripper_positions"][0].cpu()] + [b["gripper_positions"][0, 1:].cpu() for b in cbs[1:3]], dim=0)
    return q.float(), g.float()


def _record_mode_score(
    ctx: dict,
    strategy_key: str,
    rollout_out: dict[str, torch.Tensor],
    K: int,
) -> None:
    device = rollout_out["pred_final_world"].device
    q_k = ctx["q_k"].to(device)
    g_k = ctx["g_k"].to(device)
    ee_k = ctx["ee_k"].to(device)
    goal_reg = {kk: vv.to(device) if isinstance(vv, torch.Tensor) else vv for kk, vv in ctx["goal_regions_cpu"].items()}
    costs = compute_leakfree_goal_trajectory_cost(
        rollout_out["pred_final_world"],
        ctx["w0_cpu"].to(device),
        goal_reg["p_goal_world"],
        ctx["ee0_cpu"].to(device),
        q_k,
        ee_k,
        g_k=g_k,
        pred_chunk_ends=rollout_out.get("pred_chunk_ends"),
        pred_var_final=rollout_out.get("pred_var_final"),
        goal_regions=goal_reg,
    ).detach().cpu().numpy()

    ee_err = ctx["ee_err_k"]
    j_err = ctx["joint_err_k"]
    top3_set = set(np.argsort(ee_err)[:3].tolist())
    k_star = int(np.argmin(costs))
    scale_k = {str(kk): float(ee_err[int(np.argmin(costs[:kk]))]) for kk in KS_SCALE if kk <= K}
    ctx["strategy_results"][strategy_key] = {
        "costs": costs.tolist(),
        "k_star": k_star,
        "top1_ee_trajectory_l2_cm": float(ee_err[k_star]),
        "top1_joint_l2_rad": float(j_err[k_star]),
        "candidate_spearman_rho": float(spearman_rank_correlation(costs, ee_err)),
        "top3_recall_rate": 1.0 if k_star in top3_set else 0.0,
        "scaling_k_ee_cm": scale_k,
    }


def _load_policy_pair(cfg: dict) -> dict:
    base_ckpt = torch.load(ROOT / cfg["baseline_policy_checkpoint_out"], map_location="cuda", weights_only=False)
    base_norm = ActionNormalizer.from_state_dict(base_ckpt["normalizer"])
    base_enc = SceneObservationEncoder(int(base_ckpt.get("obs_dim", OBS_DIM)), 256).cuda()
    base_enc.load_state_dict(base_ckpt["obs_encoder_state"])
    base_enc.eval()
    base_unet = ConditionalUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    base_unet.load_state_dict(base_ckpt["unet_state"])
    base_unet.eval()

    sp_ckpt = torch.load(ROOT / cfg["policy_checkpoint_out"], map_location="cuda", weights_only=False)
    sp_norm = ActionNormalizer.from_state_dict(sp_ckpt["normalizer"])
    sp_enc = SpatialGoalPolicyEncoder(int(sp_ckpt.get("obs_dim", OBS_HIST_DIM)), 256).cuda()
    sp_enc.load_state_dict(sp_ckpt["obs_encoder_state"])
    sp_enc.eval()
    sp_unet = SpatialGoalCrossAttnUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    sp_unet.load_state_dict(sp_ckpt["unet_state"])
    sp_unet.eval()

    return {
        "base_norm": base_norm, "base_enc": base_enc, "base_unet": base_unet,
        "sp_norm": sp_norm, "sp_enc": sp_enc, "sp_unet": sp_unet,
    }


@torch.no_grad()
def _prepare_contexts_and_pretrained_rerankers(
    pw_model,
    policies: dict,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    chain_specs: list[tuple[str, dict, dict[str, dict]]],
    h5_dir: Path,
    K: int,
    ddim_steps: int,
    seed: int,
) -> tuple[dict[tuple[str, int, str], dict], dict[str, dict[str, float]]]:
    """Sample candidates, build leak-free `(P_0, P_goal)` targets, and run frozen-PTv3 rerankers under 1-slot ImageFeatureCache."""
    contexts: dict[tuple[str, int, str], dict] = {}
    timings_ms: dict[str, list[float]] = {
        "short_horizon_10step_rerank": [],
        "original_pointworld_30step_rerank": [],
    }
    for idx, (split_tag, row, batches_by_key) in enumerate(chain_specs):
        wks = row["wds_keys"][:3]
        starts = [int(s) for s in row["starts"][:3]]
        key_id = (row["episode_id"], starts[0], split_tag)
        if key_id in contexts:
            continue

        cbs = [_to_cuda(batches_by_key[wk]) for wk in wks]
        q_gt, g_gt = _load_30step_gt_from_h5(h5_dir, row, cbs)
        q_gt_cuda = q_gt.cuda()
        g_gt_cuda = g_gt.cuda()
        ee_gt = synth.compute_ee_tcp_world(q_gt_cuda, g_gt_cuda)  # (31, 3)

        Ns0 = cbs[0]["scene_flows"].shape[2]
        in0 = model_inputs(cbs[0], torch.arange(Ns0, device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dino0 = extract_initial_dino_features(pw_model, in0).detach()
        obs_feats = extract_policy_observation_features(cbs[0], dino0, synth)
        w0_full = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0]).float()

        # Leak-free (P_0, P_goal) from H5 external camera scene_flows ONLY (zero robot_flows, zero GT correspondence)
        p0_h5_np = extract_h5_scene_cloud(h5_dir, row["episode_id"], starts[0], frame_idx=0, voxel_m=0.012, max_points=10000)
        pg_h5_np = extract_h5_scene_cloud(
            h5_dir, row["episode_id"], starts[2], frame_idx=10, voxel_m=0.012, max_points=10000, bbox_ref=p0_h5_np, bbox_pad_m=0.10
        )
        p0_ref_t = torch.from_numpy(p0_h5_np).cuda() if p0_h5_np is not None else w0_full
        pg_t = torch.from_numpy(pg_h5_np).cuda() if pg_h5_np is not None else uncenter_to_world(cbs[2]["scene_flows"][0, 10], cbs[2]["__shift_amount__"][0]).float()

        goal_regions = extract_leakfree_goal_regions(w0_full, pg_t, obs_feats["ee0"], p0_sensor_ref=p0_ref_t)
        scene_tok, goal_tok = extract_spatial_scene_goal_tokens(
            obs_feats["x_w"], obs_feats["raw_sf"], obs_feats["dino_v"], pg_t, obs_feats["ee0"],
            p0_sensor_ref=p0_ref_t,
        )
        q_hist_np, g_hist_np, _ = extract_h5_past_history(h5_dir, row["episode_id"], starts[0], obs_feats["q0"], obs_feats["g0"])
        hist_vec = extract_past_proprio_history(torch.from_numpy(q_hist_np), torch.from_numpy(g_hist_np), synth)
        obs_hist_vec = torch.cat([obs_feats["obs_vec"], hist_vec], dim=-1)

        # Baseline A: Single-frame goal-blind direct policy (k=0)
        q_base1, g_base1 = sched.sample_candidates(
            policies["base_unet"], policies["base_enc"], obs_feats["obs_vec"], policies["base_norm"],
            obs_feats["q0"], obs_feats["g0"], K=1, num_inference_steps=ddim_steps, seed=seed + 100 * idx,
        )
        ee_base1 = synth.compute_ee_tcp_world(q_base1, g_base1)
        base_ee_cm = float(((ee_base1[0, 1:] - ee_gt[1:]).norm(dim=-1).mean() * 100.0).item())
        base_joint_rad = float((q_base1[0, 1:] - q_gt_cuda[1:]).norm(dim=-1).mean().item())

        # Upgraded Policy B: History + 3D Spatial Scene + Goal-Change Cross-Attn K=16 pool
        q_k, g_k = sched.sample_candidates(
            policies["sp_unet"], policies["sp_enc"], obs_hist_vec, policies["sp_norm"],
            obs_feats["q0"], obs_feats["g0"], K=K, num_inference_steps=ddim_steps, seed=seed + 100 * idx,
            scene_tokens=scene_tok, goal_tokens=goal_tok,
        )
        ee_k = synth.compute_ee_tcp_world(q_k, g_k)
        ee_err_k = ((ee_k[:, 1:] - ee_gt[1:].unsqueeze(0)).norm(dim=-1).mean(dim=-1) * 100.0).detach().cpu().numpy()
        joint_err_k = (q_k[:, 1:] - q_gt_cuda[1:].unsqueeze(0)).norm(dim=-1).mean(dim=-1).detach().cpu().numpy()

        knn = build_knn_graph(w0_full, k=16)
        ctx = {
            "episode_id": row["episode_id"],
            "lab": row["lab"],
            "starts": starts,
            "split_tag": split_tag,
            "wks": wks,
            "q_gt_cpu": q_gt.cpu(),
            "g_gt_cpu": g_gt.cpu(),
            "ee_gt_cpu": ee_gt.cpu(),
            "q_k": q_k.cpu(),
            "g_k": g_k.cpu(),
            "ee_k": ee_k.cpu(),
            "ee_err_k": ee_err_k,
            "joint_err_k": joint_err_k,
            "base_direct_ee_cm": base_ee_cm,
            "base_direct_joint_rad": base_joint_rad,
            "w0_cpu": w0_full.cpu(),
            "ee0_cpu": obs_feats["ee0"].cpu(),
            "p_goal_cpu": pg_t.cpu(),
            "goal_regions_cpu": {kk: vv.cpu() if isinstance(vv, torch.Tensor) else vv for kk, vv in goal_regions.items()},
            "knn_idx": knn.cpu(),
            "dino0_cpu": dino0.half().cpu(),
            "cbs_ref": [batches_by_key[wk] for wk in wks],
            "strategy_results": {},
        }

        r_chunks = synth.synthesize_3chunk_robot_batches(q_k, g_k)
        for internal_mode in ("single_chunk_myopic_h10", "pretrained_zero_shot_3chunk_ar_h30"):
            strat_key = RERANKER_MODE_TO_STRATEGY[internal_mode]
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            out = rollout_batched_candidates_stageD(
                pw_model, internal_mode, None, cbs[0], knn, r_chunks, use_bf16=True, dino_feat0=None
            )
            torch.cuda.synchronize()
            timings_ms[strat_key].append((time.perf_counter() - t_s) * 1000.0)
            _record_mode_score(ctx, strat_key, out, K)

        contexts[key_id] = ctx

    tp = {
        sk: {
            "mean_ms_per_K_candidates": float(np.mean(vals)),
            "candidates_per_sec": float((K * 1000.0) / max(float(np.mean(vals)), 1e-6)),
        }
        for sk, vals in timings_ms.items()
    }
    return contexts, tp


@torch.no_grad()
def _run_reranker_over_contexts(
    pw_model,
    adapter,
    internal_mode: str,
    synth: BatchedRobotFlowSynthesizer,
    contexts: dict[tuple[str, int, str], dict],
    K: int,
) -> dict[str, float]:
    strat_key = RERANKER_MODE_TO_STRATEGY[internal_mode]
    timings_ms = []
    for ctx in contexts.values():
        b0 = _to_cuda(ctx["cbs_ref"][0])
        r_chunks = synth.synthesize_3chunk_robot_batches(ctx["q_k"].cuda(), ctx["g_k"].cuda())
        knn = ctx["knn_idx"].cuda()
        dino0 = ctx["dino0_cpu"].cuda().float()

        torch.cuda.synchronize()
        t_s = time.perf_counter()
        out = rollout_batched_candidates_stageD(
            pw_model, internal_mode, adapter, b0, knn, r_chunks, use_bf16=True, dino_feat0=dino0
        )
        torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t_s) * 1000.0)
        _record_mode_score(ctx, strat_key, out, K)

    mean_ms = float(np.mean(timings_ms)) if timings_ms else 0.0
    return {
        "mean_ms_per_K_candidates": mean_ms,
        "candidates_per_sec": float((K * 1000.0) / max(mean_ms, 1e-6)),
    }


@torch.no_grad()
def _run_cem_and_closed_loop_mpc(
    pw_model,
    c_adapter: RecurrentRolloutModule,
    policies: dict,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    contexts: dict[tuple[str, int, str], dict],
    h5_dir: Path,
    ddim_steps: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run strictly 8+8=16 warm-started CEM and 3-chunk Closed-Loop Camera Re-Plan* MPC."""
    cem_ms, mpc_ms = [], []
    for idx, ctx in enumerate(contexts.values()):
        cbs = [_to_cuda(b) for b in ctx["cbs_ref"]]
        knn0 = ctx["knn_idx"].cuda()
        dino0 = ctx["dino0_cpu"].cuda().float()
        pg_t = ctx["p_goal_cpu"].cuda()
        ee0 = ctx["ee0_cpu"].cuda()
        ee_gt = ctx["ee_gt_cpu"].cuda()
        q_gt = ctx["q_gt_cpu"].cuda()
        goal_reg = {kk: vv.cuda() if isinstance(vv, torch.Tensor) else vv for kk, vv in ctx["goal_regions_cpu"].items()}

        # 1) 2-Round 8+8=16 CEM Planner (open-loop t=0 camera)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        cem_out = plan_cem_warmstarted_16(
            pw_model, c_adapter, cbs[0], knn0, synth,
            ctx["q_k"][:8].cuda(), ctx["g_k"][:8].cuda(), pg_t, ee0,
            goal_regions=goal_reg, seed=seed + 500 + idx, use_bf16=True, dino_feat0=dino0,
        )
        torch.cuda.synchronize()
        cem_ms.append((time.perf_counter() - t_s) * 1000.0)

        ee_16 = cem_out["ee_16"]
        ee_err_16 = ((ee_16[:, 1:] - ee_gt[1:].unsqueeze(0)).norm(dim=-1).mean(dim=-1) * 100.0).detach().cpu().numpy()
        j_err_16 = (cem_out["q_16"][:, 1:] - q_gt[1:].unsqueeze(0)).norm(dim=-1).mean(dim=-1).detach().cpu().numpy()
        costs_16 = cem_out["costs_16"].detach().cpu().numpy()
        k_cem = cem_out["best_idx"]
        top3_cem = set(np.argsort(ee_err_16)[:3].tolist())
        ctx["strategy_results"]["ours_contact_memory_cem_16"] = {
            "costs": costs_16.tolist(),
            "k_star": k_cem,
            "top1_ee_trajectory_l2_cm": float(ee_err_16[k_cem]),
            "top1_joint_l2_rad": float(j_err_16[k_cem]),
            "candidate_spearman_rho": float(spearman_rank_correlation(costs_16, ee_err_16)),
            "top3_recall_rate": 1.0 if k_cem in top3_cem else 0.0,
            "scaling_k_ee_cm": {str(kk): float(ee_err_16[int(np.argmin(costs_16[:kk]))]) for kk in KS_SCALE},
            "q_best": cem_out["q_best"].detach().cpu().tolist(),
            "g_best": cem_out["g_best"].detach().cpu().tolist(),
        }

        # 2) Closed-Loop Camera Re-Plan* (executes steps from own previous chunk; re-observes camera @ t=0, 10, 20)
        torch.cuda.synchronize()
        t_m0 = time.perf_counter()
        k0 = ctx["strategy_results"]["ours_contact_memory_30step_rerank"]["k_star"]
        q_exec = torch.zeros((31, 7), dtype=torch.float32, device="cuda")
        g_exec = torch.zeros((31,), dtype=torch.float32, device="cuda")
        q_exec[:11] = ctx["q_k"][k0, :11].cuda()
        g_exec[:11] = ctx["g_k"][k0, :11].cuda()

        for m in (1, 2):
            bm = cbs[m]
            Ns_m = bm["scene_flows"].shape[2]
            in_m = model_inputs(bm, torch.arange(Ns_m, device="cuda"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino_m = extract_initial_dino_features(pw_model, in_m).detach()
            q_cur, g_cur = q_exec[10 * m], g_exec[10 * m]
            feats_m = extract_policy_observation_features(bm, dino_m, synth, q0_override=q_cur, g0_override=g_cur)
            wm_full = uncenter_to_world(bm["scene_flows"][0, 0], bm["__shift_amount__"][0]).float()

            pm_h5_np = extract_h5_scene_cloud(h5_dir, ctx["episode_id"], ctx["starts"][m], frame_idx=0, voxel_m=0.012, max_points=10000)
            pm_ref_t = torch.from_numpy(pm_h5_np).cuda() if pm_h5_np is not None else wm_full
            reg_m = extract_leakfree_goal_regions(wm_full, pg_t, feats_m["ee0"], p0_sensor_ref=pm_ref_t)
            st_m, gt_m = extract_spatial_scene_goal_tokens(
                feats_m["x_w"], feats_m["raw_sf"], feats_m["dino_v"], pg_t, feats_m["ee0"], p0_sensor_ref=pm_ref_t
            )
            # Executed 6-frame history window up to t=10*m
            qh_m = q_exec[10 * m - 5 : 10 * m + 1]
            gh_m = g_exec[10 * m - 5 : 10 * m + 1]
            hist_m = extract_past_proprio_history(qh_m, gh_m, synth)
            obs_m = torch.cat([feats_m["obs_vec"], hist_m], dim=-1)

            qm_k, gm_k = sched.sample_candidates(
                policies["sp_unet"], policies["sp_enc"], obs_m, policies["sp_norm"],
                q_cur, g_cur, K=8, num_inference_steps=ddim_steps, seed=seed + 900 * m + idx,
                scene_tokens=st_m, goal_tokens=gt_m,
            )
            rem_chunks = 3 - m
            rm_chunks = synth.synthesize_3chunk_robot_batches(qm_k, gm_k)[:rem_chunks]
            knn_m = build_knn_graph(wm_full, k=16)
            out_m = rollout_batched_candidates_stageD(
                pw_model, "ours_recurrent_contact_3chunk_ar_h30", c_adapter, bm, knn_m, rm_chunks,
                use_bf16=True, dino_feat0=dino_m,
            )
            eem_k = synth.compute_ee_tcp_world(qm_k, gm_k)
            costs_m = compute_leakfree_goal_trajectory_cost(
                out_m["pred_final_world"], wm_full, pg_t, feats_m["ee0"], qm_k, eem_k,
                g_k=gm_k, pred_chunk_ends=out_m["pred_chunk_ends"], pred_var_final=out_m["pred_var_final"],
                goal_regions=reg_m,
            )
            km_star = int(torch.argmin(costs_m).item())
            q_exec[10 * m + 1 : 10 * (m + 1) + 1] = qm_k[km_star, 1:11]
            g_exec[10 * m + 1 : 10 * (m + 1) + 1] = gm_k[km_star, 1:11]

        torch.cuda.synchronize()
        mpc_ms.append((time.perf_counter() - t_m0) * 1000.0)
        ee_mpc = synth.compute_ee_tcp_world(q_exec, g_exec)
        mpc_ee_cm = float(((ee_mpc[1:] - ee_gt[1:]).norm(dim=-1).mean() * 100.0).item())
        mpc_joint_rad = float((q_exec[1:] - q_gt[1:]).norm(dim=-1).mean().item())
        ctx["strategy_results"]["closed_loop_camera_replan_mpc"] = {
            "top1_ee_trajectory_l2_cm": mpc_ee_cm,
            "top1_joint_l2_rad": mpc_joint_rad,
            "candidate_spearman_rho": None,
            "top3_recall_rate": None,
            "q_exec": q_exec.detach().cpu().tolist(),
            "g_exec": g_exec.detach().cpu().tolist(),
        }

    def _tp(vals: list[float], budget: int) -> dict[str, float]:
        mm = float(np.mean(vals)) if vals else 0.0
        return {"mean_ms_per_K_candidates": mm, "candidates_per_sec": float((budget * 1000.0) / max(mm, 1e-6))}

    return _tp(cem_ms, 16), _tp(mpc_ms, 16)


def _summarize_records(records: list[dict], K: int) -> dict:
    metrics_by_strat: dict[str, dict] = {}
    scaling_k_curves: dict[str, dict[str, float]] = {}

    for strat in ALL_DISPLAY_STRATEGIES:
        ee_vals, j_vals, rho_vals, rec_vals = [], [], [], []
        scale_acc = {str(kk): [] for kk in KS_SCALE if kk <= K}
        for rec in records:
            ee_k = rec["ee_err_k"]
            j_k = rec["joint_err_k"]
            if strat == "single_frame_direct_policy":
                ee_vals.append(float(rec["base_direct_ee_cm"]))
                j_vals.append(float(rec["base_direct_joint_rad"]))
                for kk in scale_acc:
                    scale_acc[kk].append(float(rec["base_direct_ee_cm"]))
            elif strat == "spatial_goal_direct_policy":
                ee_vals.append(float(ee_k[0]))
                j_vals.append(float(j_k[0]))
                rec_vals.append(1.0 if 0 in set(np.argsort(ee_k)[:3].tolist()) else 0.0)
                for kk in scale_acc:
                    scale_acc[kk].append(float(ee_k[0]))
            elif strat == "candidate_pool_best_of_16_ref":
                kb = int(np.argmin(ee_k))
                ee_vals.append(float(ee_k[kb]))
                j_vals.append(float(j_k[kb]))
                rec_vals.append(1.0)
                for kk in scale_acc:
                    scale_acc[kk].append(float(np.min(ee_k[: int(kk)])))
            elif strat == "closed_loop_camera_replan_mpc":
                rr = rec["strategy_results"][strat]
                ee_vals.append(rr["top1_ee_trajectory_l2_cm"])
                j_vals.append(rr["top1_joint_l2_rad"])
            else:
                rr = rec["strategy_results"][strat]
                ee_vals.append(rr["top1_ee_trajectory_l2_cm"])
                j_vals.append(rr["top1_joint_l2_rad"])
                rho_vals.append(rr["candidate_spearman_rho"])
                rec_vals.append(rr["top3_recall_rate"])
                for kk in scale_acc:
                    scale_acc[kk].append(rr["scaling_k_ee_cm"][kk])

        metrics_by_strat[strat] = {
            "top1_ee_trajectory_l2_cm": _bootstrap_ci(ee_vals),
            "top1_joint_l2_rad": _bootstrap_ci(j_vals),
            "candidate_spearman_rho": _bootstrap_ci(rho_vals) if rho_vals else None,
            "top3_recall_rate": _bootstrap_ci(rec_vals) if rec_vals else None,
        }
        if any(scale_acc.values()):
            scaling_k_curves[strat] = {kk: float(np.mean(vals)) for kk, vals in scale_acc.items() if vals}

    def _arr(sk: str, field: str = "top1_ee_trajectory_l2_cm") -> np.ndarray:
        if sk == "single_frame_direct_policy":
            return np.array([float(r["base_direct_ee_cm"]) for r in records])
        if sk == "spatial_goal_direct_policy":
            return np.array([float(r["ee_err_k"][0]) for r in records])
        return np.array([float(r["strategy_results"][sk][field]) for r in records])

    base_ee = _arr("single_frame_direct_policy")
    sp_ee = _arr("spatial_goal_direct_policy")
    sh_ee = _arr("short_horizon_10step_rerank")
    zs_ee = _arr("original_pointworld_30step_rerank")
    ft_ee = _arr("finetuned_1chunk_30step_rerank")
    ours_ee = _arr("ours_contact_memory_30step_rerank")
    cem_ee = _arr("ours_contact_memory_cem_16")
    mpc_ee = _arr("closed_loop_camera_replan_mpc")

    ours_rho = _arr("ours_contact_memory_30step_rerank", "candidate_spearman_rho")
    zs_rho = _arr("original_pointworld_30step_rerank", "candidate_spearman_rho")
    sh_rho = _arr("short_horizon_10step_rerank", "candidate_spearman_rho")

    lab_acc = defaultdict(lambda: {"base_dir": [], "sp_dir": [], "zeroshot": [], "ours": [], "cem": [], "mpc": []})
    for r in records:
        lb = lab_acc[r["lab"]]
        lb["base_dir"].append(float(r["base_direct_ee_cm"]))
        lb["sp_dir"].append(float(r["ee_err_k"][0]))
        lb["zeroshot"].append(r["strategy_results"]["original_pointworld_30step_rerank"]["top1_ee_trajectory_l2_cm"])
        lb["ours"].append(r["strategy_results"]["ours_contact_memory_30step_rerank"]["top1_ee_trajectory_l2_cm"])
        lb["cem"].append(r["strategy_results"]["ours_contact_memory_cem_16"]["top1_ee_trajectory_l2_cm"])
        lb["mpc"].append(r["strategy_results"]["closed_loop_camera_replan_mpc"]["top1_ee_trajectory_l2_cm"])

    table = []
    for strat in ALL_DISPLAY_STRATEGIES:
        ms = metrics_by_strat[strat]
        ee_s = f"{ms['top1_ee_trajectory_l2_cm']['mean']:.2f} cm"
        j_s = f"{ms['top1_joint_l2_rad']['mean']:.3f} rad"
        rho_s = f"{ms['candidate_spearman_rho']['mean']:.3f}" if ms["candidate_spearman_rho"] is not None else "—"
        rec_s = f"{ms['top3_recall_rate']['mean'] * 100.0:.1f}%" if ms["top3_recall_rate"] is not None else "—"
        if strat in ("closed_loop_camera_replan_mpc", "candidate_pool_best_of_16_ref"):
            ee_s += "*"
            j_s += "*"
            if rec_s != "—":
                rec_s += "*"
        table.append([STRATEGY_LABELS[strat], ee_s, j_s, rho_s, rec_s])

    return {
        "num_chains": len(records),
        "comparison_table": table,
        "summary": metrics_by_strat,
        "scaling_k_curves": scaling_k_curves,
        "paired_vs_baselines": {
            "spatial_direct_minus_single_frame_ee_cm": _bootstrap_ci((sp_ee - base_ee).tolist()),
            "ours_rerank_minus_spatial_direct_ee_cm": _bootstrap_ci((ours_ee - sp_ee).tolist()),
            "ours_rerank_minus_single_frame_ee_cm": _bootstrap_ci((ours_ee - base_ee).tolist()),
            "ours_rerank_minus_short10_ee_cm": _bootstrap_ci((ours_ee - sh_ee).tolist()),
            "ours_rerank_minus_orig_pw_ee_cm": _bootstrap_ci((ours_ee - zs_ee).tolist()),
            "ours_rerank_minus_1chunkft_ee_cm": _bootstrap_ci((ours_ee - ft_ee).tolist()),
            "cem16_minus_spatial_direct_ee_cm": _bootstrap_ci((cem_ee - sp_ee).tolist()),
            "cem16_minus_single_frame_ee_cm": _bootstrap_ci((cem_ee - base_ee).tolist()),
            "mpc_minus_cem16_ee_cm": _bootstrap_ci((mpc_ee - cem_ee).tolist()),
            "mpc_minus_single_frame_ee_cm": _bootstrap_ci((mpc_ee - base_ee).tolist()),
            "ours_vs_orig_pw_rho_diff": _bootstrap_ci((ours_rho - zs_rho).tolist()),
            "ours_vs_short10_rho_diff": _bootstrap_ci((ours_rho - sh_rho).tolist()),
            "ours_vs_orig_pw_win_rate": float(np.mean(ours_ee <= zs_ee)),
            "cem16_vs_spatial_direct_win_rate": float(np.mean(cem_ee <= sp_ee)),
        },
        "lab_breakdown": {lab: {k: float(np.mean(v)) for k, v in d.items()} for lab, d in sorted(lab_acc.items())},
    }


def _plot_stageD_figures(eval_out: dict, fig1: Path, fig2: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8})
    fig1.parent.mkdir(parents=True, exist_ok=True)
    fig2.parent.mkdir(parents=True, exist_ok=True)
    prim = eval_out["primary_eval"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=300)
    ax = axes[0]
    plot_strats = [
        ("single_frame_direct_policy", "Single-Frame\nDirect", "#94A3B8"),
        ("spatial_goal_direct_policy", "History+Goal\nDirect", "#64748B"),
        ("short_horizon_10step_rerank", "10-Step\nRerank", "#F59E0B"),
        ("original_pointworld_30step_rerank", "Orig PW\n30-Step", "#DC2626"),
        ("finetuned_1chunk_30step_rerank", "1-Chunk FT\n30-Step", "#7C3AED"),
        ("ours_contact_memory_30step_rerank", "Ours GRU\nRerank", "#1D4ED8"),
        ("ours_contact_memory_cem_16", "Ours CEM\n(8+8=16)", "#0284C7"),
        ("closed_loop_camera_replan_mpc", "Closed-Loop\nMPC*", "#059669"),
    ]
    x = np.arange(len(plot_strats))
    means = [prim["summary"][s]["top1_ee_trajectory_l2_cm"]["mean"] for s, _, _ in plot_strats]
    lo = [m - prim["summary"][s]["top1_ee_trajectory_l2_cm"]["ci_low"] for m, (s, _, _) in zip(means, plot_strats)]
    hi = [prim["summary"][s]["top1_ee_trajectory_l2_cm"]["ci_high"] - m for m, (s, _, _) in zip(means, plot_strats)]
    bars = ax.bar(
        x, means, width=0.60, color=[c for _, _, c in plot_strats], alpha=0.92, edgecolor="#0F172A", linewidth=0.6,
        yerr=[lo, hi], capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": "#0F172A"},
    )
    ref_best = prim["summary"]["candidate_pool_best_of_16_ref"]["top1_ee_trajectory_l2_cm"]["mean"]
    ax.axhline(ref_best, color="#0F766E", linestyle="--", linewidth=1.7, label=f"Candidate Pool Best-of-16 Ref* ({ref_best:.2f} cm)")
    for rect, val, h_e in zip(bars, means, hi):
        ax.text(rect.get_x() + rect.get_width() / 2, val + h_e + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n, _ in plot_strats], fontsize=8.0)
    ax.set_ylim(0.0, max(v + h_e for v, h_e in zip(means, hi)) * 1.24)
    ax.set_ylabel("Top-1 30-Step EE Trajectory $L_2$ Error (cm)")
    ax.set_title(f"A. Leak-Free Trajectory Accuracy (Unseen 8 Labs, n={prim['num_chains']})", fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    wm_strats = [
        ("short_horizon_10step_rerank", "10-Step\nRerank"),
        ("original_pointworld_30step_rerank", "Orig PW\n30-Step"),
        ("finetuned_1chunk_30step_rerank", "1-Chunk FT\n30-Step"),
        ("ours_contact_memory_30step_rerank", "Ours GRU\nRerank"),
        ("ours_contact_memory_cem_16", "Ours CEM\n(8+8)"),
    ]
    x2 = np.arange(len(wm_strats))
    rho_vals = [prim["summary"][s]["candidate_spearman_rho"]["mean"] for s, _ in wm_strats]
    rec_vals = [prim["summary"][s]["top3_recall_rate"]["mean"] * 100.0 for s, _ in wm_strats]
    ax2_r = ax2.twinx()
    r1 = ax2.bar(x2 - 0.18, rho_vals, width=0.34, color="#0284C7", alpha=0.90, label=r"Spearman Corr. $\rho$ (Left)")
    r2 = ax2_r.bar(x2 + 0.18, rec_vals, width=0.34, color="#16A34A", alpha=0.82, label="Top-3 Recall % (Right)")
    ax2_r.axhline(18.75, color="#64748B", linestyle=":", linewidth=1.3, label="Random Chance Top-3 (18.8%)")
    for r, v in zip(r1, rho_vals):
        ax2.text(r.get_x() + r.get_width() / 2, max(v, 0.0) + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#0369A1", fontweight="bold")
    for r, v in zip(r2, rec_vals):
        ax2_r.text(r.get_x() + r.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#15803D", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for _, n in wm_strats], fontsize=8.4)
    ax2.set_ylim(min(-0.05, min(rho_vals) - 0.05), max(0.45, max(rho_vals) * 1.42))
    ax2_r.set_ylim(0.0, max(55.0, max(rec_vals) * 1.35))
    ax2.set_ylabel(r"Leak-Free Cost vs True EE Optimality Spearman $\rho$", color="#0369A1")
    ax2_r.set_ylabel("Top-3 Candidate Recall Rate (%)", color="#15803D")
    ax2.set_title("B. Leak-Free Candidate Ranking Fidelity (Higher is Better)", fontweight="bold", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig1, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # Figure 2: Best-of-K Scaling Curve + Per-Lab Unseen Breakdown (Vertical 2x1, Large Fonts)
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 8.6), dpi=300)
    ax = axes[0]
    ks = [int(k) for k in sorted(prim["scaling_k_curves"]["ours_contact_memory_30step_rerank"].keys(), key=int)]
    curve_specs = [
        ("single_frame_direct_policy", "Single-Frame Direct Policy (No Goal)", "#94A3B8", ":", "v"),
        ("spatial_goal_direct_policy", "History+Goal Direct Policy (No WM)", "#64748B", "--", "s"),
        ("short_horizon_10step_rerank", "10-Step Short-Horizon Rerank", "#F59E0B", "--", "^"),
        ("original_pointworld_30step_rerank", "Original PointWorld 30-Step", "#DC2626", "-.", "o"),
        ("finetuned_1chunk_30step_rerank", "10-Step Fine-Tuned PW 30-Step", "#7C3AED", "-", "D"),
        ("ours_contact_memory_30step_rerank", "Ours: Contact-Memory 30-Step", "#1D4ED8", "-", "o"),
        ("candidate_pool_best_of_16_ref", "Candidate Pool Best-of-16 Ref*", "#059669", ":", "*"),
    ]
    all_y = []
    for sk, lab, col, ls, mk in curve_specs:
        ys = [prim["scaling_k_curves"][sk][str(k)] for k in ks]
        all_y.extend(ys)
        lw = 2.8 if sk.startswith("ours_") else 2.0
        ax.plot(ks, ys, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=6.8, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=12.0)
    ax.set_ylim(11.4, max(all_y) * 1.11)
    ax.set_xlabel("Candidate Trajectory Budget K", fontsize=13.0)
    ax.set_ylabel("Top-1 30-Step EE $L_2$ (cm)", fontsize=13.0)
    ax.set_title("A. Test-Time Compute Scaling Curve (K = 1 to 16)", fontsize=14.2, fontweight="bold", pad=10)
    ax.tick_params(axis="y", labelsize=12.0)
    ax.legend(loc="lower left", fontsize=8.8, ncol=2, frameon=True, framealpha=0.94)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    lb = prim["lab_breakdown"]
    labs = sorted(lb.keys())
    xl = np.arange(len(labs))
    wl = 0.21
    b_v = [lb[l]["base_dir"] for l in labs]
    s_v = [lb[l]["sp_dir"] for l in labs]
    c_v = [lb[l]["cem"] for l in labs]
    m_v = [lb[l]["mpc"] for l in labs]
    ax2.bar(xl - 1.5 * wl, b_v, width=wl, color="#94A3B8", label="Single-Frame Direct")
    ax2.bar(xl - 0.5 * wl, s_v, width=wl, color="#64748B", label="History+Goal Direct")
    ax2.bar(xl + 0.5 * wl, c_v, width=wl, color="#0284C7", label="Ours CEM (8+8=16)")
    ax2.bar(xl + 1.5 * wl, m_v, width=wl, color="#059669", label="Closed-Loop MPC*")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(labs, rotation=22, ha="right", fontsize=11.8)
    ax2.set_ylim(0.0, max(b_v + s_v + c_v + m_v) * 1.34)
    ax2.set_ylabel("Top-1 30-Step EE $L_2$ (cm)", fontsize=13.0)
    ax2.set_title("B. Per-Lab Generalization Across 8 Held-Out Labs", fontsize=14.2, fontweight="bold", pad=10)
    ax2.tick_params(axis="y", labelsize=12.0)
    ax2.legend(loc="upper right", fontsize=10.8, frameon=True, ncol=2)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(h_pad=1.6)
    fig.savefig(fig2, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageD_reranker.json")
    parser.add_argument("--stagec-config", type=Path, default=ROOT / "configs/stageC_recurrent.json")
    parser.add_argument("--plot-only", action="store_true")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    sc_cfg = json.loads((ROOT / cli.stagec_config if not cli.stagec_config.is_absolute() else cli.stagec_config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    eval_out_path = ROOT / cfg["output_summary"]
    dev_out_path = eval_out_path.parent / "policy_reranking_dev.json"
    fig1 = ROOT / "results/figures/stageD_reranking_comparison.png"
    fig2 = ROOT / "results/figures/stageD_spearman_and_scaling_k.png"

    if cli.plot_only:
        eval_out = json.loads(eval_out_path.read_text(encoding="utf-8"))
        _plot_stageD_figures(eval_out, fig1, fig2)
        print(f"Replotted {fig1} and {fig2}")
        return 0

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    configure_batched_determinism(pw_model)
    pw_model.eval()

    policies = _load_policy_pair(cfg)
    sched = CosineNoiseScheduler(int(cfg["action_supplier"]["train_diffusion_steps"]))
    K = int(cfg["action_supplier"]["num_candidates_K"])
    ddim_steps = int(cfg["action_supplier"]["ddim_inference_steps"])

    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")

    dev_man = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    dev_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_dev", len(dev_man["test_clip_keys"]), pw_model, pw_args)
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args)

    chain_specs = (
        [("dev", r, dev_batches) for r in splits["multichunk_dev_chains"]]
        + [("primary_eval", r, eval_batches) for r in splits["multichunk_eval_chains"]]
    )
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"

    torch.cuda.reset_peak_memory_stats()
    with ImageFeatureCache(pw_model.scene_feature_encoder.scene_encoder.dinov3) as img_cache:
        print("Sampling Stage D v2 policies & running batched B=16 10-step + Original PointWorld AR ...", flush=True)
        contexts, throughput = _prepare_contexts_and_pretrained_rerankers(
            pw_model, policies, sched, synth, chain_specs, h5_dir, K=K, ddim_steps=ddim_steps, seed=seed
        )
        cache_stats = dict(img_cache.stats)

    n_chains = len(contexts)
    assert cache_stats["hits"] >= 2 * n_chains and cache_stats["misses"] == n_chains, (
        f"Expected hits >= {2 * n_chains} & misses == {n_chains}, got {cache_stats}"
    )

    inject_ptv3_lightweight_adaptation(
        pw_model,
        lora_rank=int(sc_cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(sc_cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )
    ctrl_ckpt = torch.load(ROOT / "checkpoints/stageC/single_chunk_ft_control.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, ctrl_ckpt["backbone_state"])
    ctrl_adapter = SingleChunkControlAdapter(dim=128, raw_dim=31, pred_steps=10, post_hidden=240, in_hidden=192).cuda()
    ctrl_adapter.load_state_dict(ctrl_ckpt["adapter_state"])
    ctrl_adapter.eval()
    print("Running batched B=16 10-Step Fine-Tuned PW 30-Step Rerank ...", flush=True)
    throughput["finetuned_1chunk_30step_rerank"] = _run_reranker_over_contexts(
        pw_model, ctrl_adapter, "single_chunk_ft_3chunk_ar_h30", synth, contexts, K=K
    )

    c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
    c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
    c_adapter.load_state_dict(c_ckpt["adapter_state"])
    c_adapter.eval()
    print("Running batched B=16 Ours Contact-Memory 30-Step Rerank ...", flush=True)
    throughput["ours_contact_memory_30step_rerank"] = _run_reranker_over_contexts(
        pw_model, c_adapter, "ours_recurrent_contact_3chunk_ar_h30", synth, contexts, K=K
    )

    print("Running Ours 2-Round CEM (8+8=16) & Closed-Loop Camera Re-Plan* MPC (t=0,10,20) ...", flush=True)
    cem_tp, mpc_tp = _run_cem_and_closed_loop_mpc(
        pw_model, c_adapter, policies, sched, synth, contexts, h5_dir, ddim_steps=ddim_steps, seed=seed
    )
    throughput["ours_contact_memory_cem_16"] = cem_tp
    throughput["closed_loop_camera_replan_mpc"] = mpc_tp

    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3))

    dev_recs = [ctx for ctx in contexts.values() if ctx["split_tag"] == "dev"]
    prim_recs = [ctx for ctx in contexts.values() if ctx["split_tag"] == "primary_eval"]
    s3_keys = {(r["episode_id"], int(r["starts"][0])) for r in splits["strict_official_3chunk_chains"]}
    s3_recs = [ctx for ctx in prim_recs if (ctx["episode_id"], ctx["starts"][0]) in s3_keys]

    dev_sum = _summarize_records(dev_recs, K=K)
    prim_sum = _summarize_records(prim_recs, K=K)
    s3_sum = _summarize_records(s3_recs, K=K)

    def _serialize_recs(recs: list[dict]) -> list[dict]:
        return [
            {
                "episode_id": r["episode_id"],
                "lab": r["lab"],
                "start0": r["starts"][0],
                "base_direct_ee_cm": r["base_direct_ee_cm"],
                "base_direct_joint_rad": r["base_direct_joint_rad"],
                "ee_err_k": r["ee_err_k"].tolist(),
                "joint_err_k": r["joint_err_k"].tolist(),
                "strategy_results": r["strategy_results"],
            }
            for r in recs
        ]

    dev_out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_out_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "seed": seed,
                **dev_sum,
                "per_chain": _serialize_recs(dev_recs),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    train_sum = json.loads((ROOT / "results/stageD/train_summary.json").read_text(encoding="utf-8"))
    eval_out = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "config": cfg,
        "policy_train_summary": {k: v for k, v in train_sum.items() if k != "history"},
        "runtime_efficiency": {
            "batched_K": K,
            "peak_vram_gb": peak_vram_gb,
            "image_feature_cache": cache_stats,
            "reranker_throughput": throughput,
        },
        "comparison_table": prim_sum["comparison_table"],
        "primary_eval": prim_sum,
        "strict_official_3chunk": s3_sum,
        "per_chain": _serialize_recs(prim_recs),
    }
    eval_out_path.write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")
    _plot_stageD_figures(eval_out, fig1, fig2)

    print(
        f"\nStage D v2 Unseen 8-Lab Leak-Free Benchmark (peak {peak_vram_gb:.2f} GB, cache hits={cache_stats['hits']}):"
    )
    for row in prim_sum["comparison_table"]:
        print(" | ".join(row))
    print("\nPaired 95% CIs (Ours & Upgraded Policy):", json.dumps(prim_sum["paired_vs_baselines"], indent=2))
    print(f"Saved {eval_out_path}, {dev_out_path}, {fig1}, {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
