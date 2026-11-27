#!/usr/bin/env python3
"""Train Stage C-v2 (Non-Collapsible Object-Slot SE(3) + Action XAttn) & matched Control."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.contact_kinematic_adapter import (
    CONTACT_HISTORY_DIM,
    build_knn_graph,
    rotate_chunk_batch_z,
    rotate_world_vectors_z,
)
from experiment.multichunk_advection import (
    _valid_chunk_end_mask,
    extract_initial_dino_features,
    stitch_multichunk_gt_dense,
    uncenter_to_world,
)
from experiment.object_slot_se3 import (
    ObjectSlotSE3RolloutModule,
    rollout_chain_stageC_v2,
    solve_matched_control_dims,
)
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.recurrent_rollout import (
    SingleChunkControlAdapter,
    compute_l2_sp_loss,
    extract_backbone_trainable_state,
    inject_ptv3_lightweight_adaptation,
    load_backbone_trainable_state,
    reset_adapted_backbone,
    rollout_chain_stageC,
    rotate_single_clip_batch_z,
)
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda


def _slim_batch(batch: dict) -> dict:
    keep = (
        "__key__",
        "__domain__",
        "__shift_amount__",
        "right_gripper_pose",
        "right_gripper_open",
        "robot_flows",
        "robot_features",
        "robot_exists",
        "scene_flows",
        "scene_features",
        "scene_exists",
        "scene_supervised_mask",
        "scene_filter_mask",
        "gt_scene_flows",
    )
    return {k: (batch[k].cpu() if isinstance(batch[k], torch.Tensor) else batch[k]) for k in keep if k in batch}


def _compute_snapback_chunk_loss(
    pred_seq: torch.Tensor,
    gt_traj_m: torch.Tensor,
    alive: torch.Tensor,
    cum_gt_start: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clean trajectory + endpoint Snap-Back SmoothL1 loss (identically applied to v2 and Control)."""
    device = pred_seq.device
    step_w = torch.tensor([1.0] * 9 + [2.0], dtype=torch.float32, device=device).view(10, 1)
    traj_diff = F.smooth_l1_loss(pred_seq[1:].float(), gt_traj_m[1:].float(), beta=0.02, reduction="none").mean(dim=-1)
    end_diff = F.smooth_l1_loss(pred_seq[-1].float(), gt_traj_m[-1].float(), beta=0.015, reduction="none").mean(dim=-1)
    pt_loss = (traj_diff * step_w).sum(dim=0) / step_w.sum() + end_diff

    chunk_disp = (gt_traj_m[-1] - gt_traj_m[0]).norm(dim=-1)
    if cum_gt_start is not None:
        cum_disp = (gt_traj_m[-1] - cum_gt_start).norm(dim=-1)
        mov = alive & ((chunk_disp > 0.015) | (cum_disp > 0.025))
    else:
        mov = alive & (chunk_disp > 0.015)
    stat = alive & (~mov)

    if mov.any() and stat.any():
        w_mov = 1.0 + torch.clamp(chunk_disp[mov] / 0.025, 0.0, 6.0)
        loss_mov = (pt_loss[mov] * w_mov).sum() / w_mov.sum().clamp(min=1e-6)
        loss_stat = pt_loss[stat].mean()
        return 0.70 * loss_mov + 0.30 * loss_stat
    if mov.any():
        w_mov = 1.0 + torch.clamp(chunk_disp[mov] / 0.025, 0.0, 6.0)
        return (pt_loss[mov] * w_mov).sum() / w_mov.sum().clamp(min=1e-6)
    if stat.any():
        return pt_loss[stat].mean()
    return pt_loss[alive].mean() if alive.any() else pt_loss.mean()


def _compute_slot_centroid_loss(
    A0: torch.Tensor,
    slot_pred_disp_m: torch.Tensor,
    world_start_m: torch.Tensor,
    gt_traj_m: torch.Tensor,
    alive_m: torch.Tensor,
    cum_gt0: torch.Tensor,
) -> torch.Tensor:
    """Mover-pure O(1) supervision of slot SE(3) heads without static tabletop dilution."""
    device = slot_pred_disp_m.device
    if not alive_m.any():
        return torch.zeros((), device=device, dtype=torch.float32)

    chunk_disp = (gt_traj_m[-1] - gt_traj_m[0]).norm(dim=-1)
    cum_disp = (gt_traj_m[-1] - cum_gt0).norm(dim=-1)
    mov_m = alive_m & ((chunk_disp > 0.015) | (cum_disp > 0.025))
    stat_m = alive_m & (~mov_m)

    A_det = A0.detach().float()
    mov_mass_k = A_det[mov_m].sum(dim=0) if mov_m.any() else torch.zeros(A_det.shape[1], device=device)
    stat_mass_k = A_det[stat_m].sum(dim=0) if stat_m.any() else torch.zeros(A_det.shape[1], device=device)

    loss = torch.zeros((), device=device, dtype=torch.float32)
    act = mov_mass_k > 0.75
    if act.any() and mov_m.any():
        W_mov = A_det[mov_m] / mov_mass_k.unsqueeze(0).clamp(min=1e-5)
        gt_rel_mov = gt_traj_m[1:, mov_m].float() - world_start_m[mov_m].detach().float().unsqueeze(0)
        gt_slot_disp = torch.einsum("nk,tnx->ktx", W_mov, gt_rel_mov)
        l_traj = F.smooth_l1_loss(slot_pred_disp_m[act], gt_slot_disp[act], beta=0.02)
        l_end = F.smooth_l1_loss(slot_pred_disp_m[act, -1], gt_slot_disp[act, -1], beta=0.015)
        loss = loss + (l_traj + l_end)

    stat_slots = (mov_mass_k < 0.05) & (stat_mass_k > 1.5)
    if stat_slots.any():
        loss = loss + 0.20 * F.smooth_l1_loss(
            slot_pred_disp_m[stat_slots], torch.zeros_like(slot_pred_disp_m[stat_slots]), beta=0.015
        )
    return loss


def _compute_chain_loss_v2(
    preds: list[torch.Tensor],
    stats: dict,
    gt_trajs: list[torch.Tensor],
    alive_at_h: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Weighted Multi-Chunk Snap-Back Loss + Mover-Pure Object-Slot Supervision."""
    device = preds[0].device
    M = len(preds)
    weights_m = (0.75, 1.0, 1.15, 1.30)[:M]
    cum_gt0 = gt_trajs[0][0]

    l_snap_sum = torch.zeros((), device=device, dtype=torch.float32)
    w_sum = 0.0
    for m in range(M):
        H = 10 * (m + 1)
        al = alive_at_h[H].to(device)
        l_snap = _compute_snapback_chunk_loss(preds[m], gt_trajs[m], al, cum_gt_start=cum_gt0)
        l_snap_sum = l_snap_sum + weights_m[m] * l_snap
        w_sum += weights_m[m]

    A0 = stats["slot_A0"]
    slot_disps = stats["slot_pred_disps"]
    w_starts = stats["world_starts"]
    if slot_disps:
        slot_losses = [
            _compute_slot_centroid_loss(
                A0=A0,
                slot_pred_disp_m=slot_disps[m - 1],
                world_start_m=w_starts[m - 1],
                gt_traj_m=gt_trajs[m],
                alive_m=alive_at_h[10 * (m + 1)].to(device),
                cum_gt0=cum_gt0,
            )
            for m in range(1, M)
        ]
        l_slot = torch.stack(slot_losses).mean()
    else:
        l_slot = torch.zeros((), device=device, dtype=torch.float32)

    return (l_snap_sum / w_sum) + 0.30 * l_slot


def _augment_train_chains_from_wds(base_train_chains: list[dict], train_batches: dict[str, dict]) -> list[dict]:
    """Add up to 1 mid-episode 3-chunk suffix [sf+10..sf+30] per 4-chunk chain (max 3 chains/episode)."""
    existing = {(r["episode_id"], tuple(r["wds_keys"])) for r in base_train_chains}
    ep_counts: dict[str, int] = defaultdict(int)
    ep_meta: dict[str, str] = {}
    ep_sfs: dict[str, dict[int, str]] = defaultdict(dict)

    for r in base_train_chains:
        ep = r["episode_id"]
        ep_counts[ep] += 1
        ep_meta[ep] = r["lab"]
        for sf, wk in zip(r["starts"], r["wds_keys"]):
            ep_sfs[ep][int(sf)] = wk

    for wk in sorted(train_batches.keys()):
        if "_flows-" not in wk:
            continue
        ep, span = wk.rsplit("_flows-", 1)
        if ep not in ep_meta:
            continue
        sf = int(span.split(":")[0])
        ep_sfs[ep][sf] = wk

    aug = list(base_train_chains)
    for r in base_train_chains:
        if len(r["wds_keys"]) != 4:
            continue
        ep = r["episode_id"]
        if ep_counts[ep] >= 3:
            continue
        sf_mid = int(r["starts"][1])
        sfs = ep_sfs[ep]
        if all((sf_mid + 10 * i) in sfs for i in range(3)):
            wks = [sfs[sf_mid + 10 * i] for i in range(3)]
            if (ep, tuple(wks)) not in existing:
                aug.append(
                    {
                        "episode_id": ep,
                        "lab": r["lab"],
                        "num_chunks": 3,
                        "starts": [sf_mid + 10 * i for i in range(3)],
                        "wds_keys": wks,
                        "is_mid_suffix": True,
                    }
                )
                existing.add((ep, tuple(wks)))
                ep_counts[ep] += 1
    return aug


def _augment_val_chains_from_wds(base_val_chains: list[dict], val_batches: dict[str, dict]) -> list[dict]:
    """Mine all existing stride-10 4-chunk & non-contained 3-chunk chains inside wds_multichunk_pure_val."""
    existing = {(r["episode_id"], tuple(r["wds_keys"])) for r in base_val_chains}
    ep_meta: dict[str, str] = {r["episode_id"]: r["lab"] for r in base_val_chains}
    ep_sfs: dict[str, dict[int, str]] = defaultdict(dict)
    covered_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for r in base_val_chains:
        ep = r["episode_id"]
        s0 = r["starts"][0]
        s_end = r["starts"][-1] + 10
        covered_spans[ep].append((s0, s_end))
        for sf, wk in zip(r["starts"], r["wds_keys"]):
            ep_sfs[ep][int(sf)] = wk

    for wk in sorted(val_batches.keys()):
        if "_flows-" not in wk:
            continue
        ep, span = wk.rsplit("_flows-", 1)
        if ep not in ep_meta:
            continue
        sf = int(span.split(":")[0])
        ep_sfs[ep][sf] = wk

    aug = list(base_val_chains)
    for ep in sorted(ep_sfs.keys()):
        sfs = ep_sfs[ep]
        for sf in sorted(sfs.keys()):
            if all((sf + 10 * i) in sfs for i in range(4)):
                wks = [sfs[sf + 10 * i] for i in range(4)]
                if (ep, tuple(wks)) not in existing:
                    aug.append(
                        {
                            "episode_id": ep,
                            "lab": ep_meta[ep],
                            "num_chunks": 4,
                            "starts": [sf + 10 * i for i in range(4)],
                            "wds_keys": wks,
                        }
                    )
                    existing.add((ep, tuple(wks)))
                    covered_spans[ep].append((sf, sf + 40))
        for sf in sorted(sfs.keys()):
            if all((sf + 10 * i) in sfs for i in range(3)):
                if any(a <= sf and (sf + 30) <= b for a, b in covered_spans[ep]):
                    continue
                wks = [sfs[sf + 10 * i] for i in range(3)]
                if (ep, tuple(wks)) not in existing:
                    aug.append(
                        {
                            "episode_id": ep,
                            "lab": ep_meta[ep],
                            "num_chunks": 3,
                            "starts": [sf + 10 * i for i in range(3)],
                            "wds_keys": wks,
                        }
                    )
                    existing.add((ep, tuple(wks)))
    return aug


@torch.no_grad()
def _precompute_dino_and_chains(
    model, chains: list[dict], batches_by_key: dict[str, dict], use_bf16: bool, filter_mid_suffix: bool = False
) -> tuple[dict, list]:
    """Extract frozen DINOv3 visual tokens per unique clip and pre-stitch dense 2/3/4-chunk GT."""
    clip_cache: dict[str, dict] = {}
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)

    needed_keys = sorted({wk for row in chains for wk in row["wds_keys"]})
    for wk in needed_keys:
        b = _to_cuda(batches_by_key[wk])
        Ns = b["scene_flows"].shape[2]
        in0 = model_inputs(b, torch.arange(Ns, device="cuda"))
        with amp_ctx:
            dino = extract_initial_dino_features(model, in0)
        clip_cache[wk] = {"batch": _slim_batch(b), "dino": dino.half().cpu()}

    chain_items = []
    for row in chains:
        cbs_cuda = [_to_cuda(clip_cache[wk]["batch"]) for wk in row["wds_keys"]]
        gt_dense = stitch_multichunk_gt_dense(cbs_cuda, match_radius_m=0.025, true_mover_threshold_m=0.05)
        if filter_mid_suffix and row.get("is_mid_suffix", False):
            H_end = 10 * len(row["wds_keys"])
            al_end = gt_dense["alive_at_h"][H_end]
            disp_end = (gt_dense["gt_trajs"][-1][-1] - gt_dense["gt_trajs"][0][0])[al_end].norm(dim=-1)
            if disp_end.numel() == 0 or float(disp_end.max().item()) <= 0.03:
                continue
        w0 = gt_dense["w_chunks"][0][0]
        knn_idx = build_knn_graph(w0, k=16)
        chain_items.append(
            {
                "episode_id": row["episode_id"],
                "lab": row["lab"],
                "wds_keys": row["wds_keys"],
                "knn_idx": knn_idx.cpu(),
                "gt_trajs": [t.cpu() for t in gt_dense["gt_trajs"]],
                "alive_at_h": {h: m.cpu() for h, m in gt_dense["alive_at_h"].items()},
                "true_mover_mask": gt_dense["true_mover_mask"].cpu(),
                "static_mask_at_h": {h: m.cpu() for h, m in gt_dense["static_mask_at_h"].items()},
            }
        )
    return clip_cache, chain_items


@torch.no_grad()
def _evaluate_val_chains(
    model,
    adapter,
    mode: str,
    val_chains: list[dict],
    val_clips: dict[str, dict],
) -> dict:
    adapter.eval()
    mov_vals, stat_vals, z_vals, gamma_vals, omega_vals, gslot_vals, wsum_vals = [], [], [], [], [], [], []
    for item in val_chains:
        wks = item["wds_keys"]
        cbs = [_to_cuda(val_clips[k]["batch"]) for k in wks]
        dino0 = val_clips[wks[0]]["dino"].cuda().float()
        in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
        knn = item["knn_idx"].cuda()
        if mode == "object_slot_se3":
            preds, stats = rollout_chain_stageC_v2(
                model, adapter, mode, in0, dino0, knn, cbs, self_rollout_prob=1.0, require_grad=False
            )
            gamma_vals.extend(stats.get("gamma_mean", []))
            omega_vals.extend(stats.get("omega_mean", []))
            gslot_vals.extend(stats.get("g_slot_mean", []))
            wsum_vals.extend(stats.get("wsum_mean", []))
        else:
            preds, stats = rollout_chain_stageC(
                model, adapter, mode, in0, dino0, knn, cbs, self_rollout_prob=1.0, require_grad=False
            )
        gt0_start = item["gt_trajs"][0][0].cuda()
        for m in range(1, len(cbs)):
            H = 10 * (m + 1)
            gt_m = item["gt_trajs"][m].cuda()
            al = item["alive_at_h"][H].cuda()
            st_m = item["static_mask_at_h"][H].cuda()
            tm = item["true_mover_mask"].cuda()
            if not tm.any():
                tm = al & ((gt_m[-1] - gt0_start).norm(dim=-1) > 0.025)
            end_err = (preds[m][-1] - gt_m[-1]).norm(dim=-1) * 100.0
            if tm.any():
                mov_vals.append(float(end_err[tm].mean().item()))
            if st_m.any():
                stat_vals.append(float(end_err[st_m].mean().item()))
        z_vals.extend(stats.get("z_gate_mean", []))

    mov_m = float(np.mean(mov_vals)) if mov_vals else float("nan")
    stat_m = float(np.mean(stat_vals)) if stat_vals else float("nan")
    score = 0.70 * mov_m + 0.30 * stat_m if (math.isfinite(mov_m) and math.isfinite(stat_m)) else mov_m
    return {
        "val_mover_l2_cm": mov_m,
        "val_static_l2_cm": stat_m,
        "val_score": score,
        "val_z_gate_mean": float(np.mean(z_vals)) if z_vals else 0.0,
        "val_gamma_mean": float(np.mean(gamma_vals)) if gamma_vals else 0.0,
        "val_omega_mean": float(np.mean(omega_vals)) if omega_vals else 0.0,
        "val_g_slot_mean": float(np.mean(gslot_vals)) if gslot_vals else 0.0,
        "val_wsum_mean": float(np.mean(wsum_vals)) if wsum_vals else 0.0,
    }


def _save_resume_state(
    resume_path: Path,
    epoch: int,
    model,
    adapter,
    optimizer,
    scheduler,
    best_val: float,
    best_bb: dict,
    best_ad: dict,
    best_metrics: dict,
    history: list[dict],
    rng: random.Random,
) -> None:
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resume_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "epoch": int(epoch),
            "cur_bb": extract_backbone_trainable_state(model),
            "cur_ad": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": float(best_val),
            "best_bb": best_bb,
            "best_ad": best_ad,
            "best_metrics": best_metrics,
            "history": history,
            "rng_state": rng.getstate(),
        },
        tmp_path,
    )
    tmp_path.replace(resume_path)


def _finalize_checkpoint(
    ckpt_path: Path,
    resume_path: Path,
    mode_name: str,
    best_bb: dict,
    best_ad: dict,
    best_val: float,
    best_metrics: dict,
    history: list[dict],
    cfg: dict,
    num_params: int,
    total_opt_steps: int,
) -> dict:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": mode_name,
            "backbone_state": best_bb,
            "adapter_state": best_ad,
            "best_val_score": float(best_val),
            "best_val_metrics": best_metrics,
            "history": history,
            "config": cfg,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        ckpt_path,
    )
    resume_path.unlink(missing_ok=True)
    print(f"Saved {mode_name} checkpoint -> {ckpt_path} (best_val={best_val:.4f})", flush=True)
    return {
        "variant": mode_name,
        "num_params": int(num_params),
        "optimizer_steps": int(total_opt_steps),
        "best_val_score": float(best_val),
        "best_val_metrics": best_metrics,
        "history": history,
    }


def _train_object_slot_se3(
    model,
    anchor_state: dict[str, torch.Tensor],
    train_chains: list[dict],
    train_clips: dict[str, dict],
    val_chains: list[dict],
    val_clips: dict[str, dict],
    cfg: dict,
    force: bool = False,
) -> tuple[dict, int, int, int]:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    unroll_cfg = cfg["unrolled_rollout_training"]
    epochs = int(unroll_cfg["epochs"])
    lr_bb = float(unroll_cfg["lr"])
    lr_slot = lr_bb * 5.0
    lr_point = lr_bb * 3.0
    l2_sp_w = float(cfg["ptv3_lightweight_adaptation"]["l2_sp_anchor_weight"])
    grad_accum = 2

    adapter = ObjectSlotSE3RolloutModule(
        dim=int(cfg["predictor_dim"]),
        slot_dim=int(cfg.get("slot_dim", 96)),
        num_slots=int(cfg.get("num_slots", 32)),
        contact_dim=CONTACT_HISTORY_DIM,
        num_bases=3,
        pred_steps=10,
        gate_bias_init=float(cfg["recurrent_fusion"]["zero_init_gate_bias"]),
    ).cuda()

    slot_prefixes = (
        "mesh_graph.",
        "slot_init_proj.",
        "slot_obs_mlp.",
        "slot_gru.",
        "ee_token_mlp.",
        "slot_block.",
        "slot_pt_proj.",
        "slot_omega_head.",
        "slot_vel_head.",
        "slot_ee_gamma_head.",
        "slot_gate_head.",
    )
    slot_params, point_params = [], []
    for name, p in adapter.named_parameters():
        if name.startswith(slot_prefixes):
            slot_params.append(p)
        else:
            point_params.append(p)

    bb_params = [p for p in model.dynamics_predictor.parameters() if p.requires_grad]
    adapter_param_count = sum(p.numel() for p in adapter.parameters())
    num_params = sum(p.numel() for p in bb_params) + adapter_param_count
    opt_steps_per_ep = math.ceil(len(train_chains) / grad_accum)
    total_opt_steps = max(1, epochs * opt_steps_per_ep)

    ckpt_path = ROOT / cfg["checkpoint_out"]
    resume_path = ckpt_path.parent / "_resume_object_slot_se3.pt"
    if ckpt_path.is_file() and not force:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"Skipping Stage C-v2 training; loaded existing {ckpt_path} (best_val={payload['best_val_score']:.4f})", flush=True)
        return (
            {
                "variant": "stageC_object_slot_se3",
                "num_params": int(num_params),
                "optimizer_steps": int(total_opt_steps),
                "best_val_score": float(payload["best_val_score"]),
                "best_val_metrics": payload["best_val_metrics"],
                "history": payload["history"],
            },
            opt_steps_per_ep,
            total_opt_steps,
            adapter_param_count,
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_bb},
            {"params": slot_params, "lr": lr_slot},
            {"params": point_params, "lr": lr_point},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr_bb * 0.05)

    rng = random.Random(seed)
    start_epoch = 1
    if resume_path.is_file() and not force:
        res = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_backbone_trainable_state(model, res["cur_bb"])
        adapter.load_state_dict({k: v.cuda() for k, v in res["cur_ad"].items()})
        optimizer.load_state_dict(res["optimizer"])
        scheduler.load_state_dict(res["scheduler"])
        rng.setstate(res["rng_state"])
        best_val = float(res["best_val"])
        best_bb = res["best_bb"]
        best_ad = res["best_ad"]
        best_metrics = res["best_metrics"]
        history = res["history"]
        start_epoch = int(res["epoch"]) + 1
        print(f"[stageC_v2] Resuming from epoch {start_epoch}/{epochs} (best_val={best_val:.4f})", flush=True)
    else:
        val0 = _evaluate_val_chains(model, adapter, "object_slot_se3", val_chains, val_clips)
        print(
            f"[stageC_v2] epoch 0 | val_mov={val0['val_mover_l2_cm']:.3f} cm | val_stat={val0['val_static_l2_cm']:.3f} cm "
            f"| z={val0['val_z_gate_mean']:.3f} | wsum={val0['val_wsum_mean']:.3f} | g_slot={val0['val_g_slot_mean']:.3f}",
            flush=True,
        )
        best_val = val0["val_score"]
        best_bb = extract_backbone_trainable_state(model)
        best_ad = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        best_metrics = val0
        history = []

    for epoch in range(start_epoch, epochs + 1):
        adapter.train()
        self_prob = min(1.0, epoch / 3.0)
        order = list(range(len(train_chains)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_losses = []

        for step_idx, item_idx in enumerate(order):
            item = train_chains[item_idx]
            angle = rng.uniform(-math.pi, math.pi)
            wks = item["wds_keys"]

            cbs = [rotate_chunk_batch_z(_to_cuda(train_clips[k]["batch"]), angle) for k in wks]
            cbs[0] = rotate_single_clip_batch_z(_to_cuda(train_clips[wks[0]]["batch"]), angle)
            dino0 = train_clips[wks[0]]["dino"].cuda().float()
            in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
            knn = item["knn_idx"].cuda()
            gt_trajs = [rotate_world_vectors_z(t.cuda(), angle) for t in item["gt_trajs"]]

            preds, stats = rollout_chain_stageC_v2(
                model,
                adapter,
                "object_slot_se3",
                in0,
                dino0,
                knn,
                cbs,
                gt_trajs=gt_trajs,
                self_rollout_prob=self_prob,
                rng=rng,
                require_grad=True,
            )

            chain_loss = _compute_chain_loss_v2(preds, stats, gt_trajs, item["alive_at_h"])
            total_loss = chain_loss + l2_sp_w * compute_l2_sp_loss(model, anchor_state)
            (total_loss / grad_accum).backward()
            ep_losses.append(float(chain_loss.detach().item()))

            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(order)):
                torch.nn.utils.clip_grad_norm_(bb_params + list(adapter.parameters()), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = _evaluate_val_chains(model, adapter, "object_slot_se3", val_chains, val_clips)
        row_h = {"epoch": epoch, "self_prob": round(self_prob, 3), "train_loss": float(np.mean(ep_losses)), **val_m}
        history.append(row_h)
        print(
            f"[stageC_v2] ep {epoch:02d}/{epochs} (p_self={self_prob:.2f}) | tr={row_h['train_loss']:.4f} "
            f"| val_mov={val_m['val_mover_l2_cm']:.3f} | val_stat={val_m['val_static_l2_cm']:.3f} "
            f"| z={val_m['val_z_gate_mean']:.3f} | g={val_m['val_gamma_mean']:.3f} | w={val_m['val_omega_mean']:.3f} | g_slot={val_m['val_g_slot_mean']:.3f}",
            flush=True,
        )
        if val_m["val_score"] < best_val:
            best_val = val_m["val_score"]
            best_bb = extract_backbone_trainable_state(model)
            best_ad = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_metrics = val_m
        _save_resume_state(
            resume_path, epoch, model, adapter, optimizer, scheduler,
            best_val, best_bb, best_ad, best_metrics, history, rng,
        )

    rec_summary = _finalize_checkpoint(
        ckpt_path, resume_path, "stageC_object_slot_se3",
        best_bb, best_ad, best_val, best_metrics, history, cfg, num_params, total_opt_steps,
    )
    return rec_summary, opt_steps_per_ep, total_opt_steps, adapter_param_count


def _train_control(
    model,
    anchor_state: dict[str, torch.Tensor],
    train_chains: list[dict],
    train_clips: dict[str, dict],
    val_chains: list[dict],
    val_clips: dict[str, dict],
    cfg: dict,
    opt_steps_per_ep: int,
    target_opt_steps: int,
    target_adapter_params: int,
    force: bool = False,
) -> dict:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    unroll_cfg = cfg["unrolled_rollout_training"]
    epochs = int(unroll_cfg["epochs"])
    lr_bb = float(unroll_cfg["lr"])
    lr_head = lr_bb * 3.0
    l2_sp_w = float(cfg["ptv3_lightweight_adaptation"]["l2_sp_anchor_weight"])

    post_h, in_h = solve_matched_control_dims(
        target_adapter_params, dim=int(cfg["predictor_dim"]), raw_dim=31, pred_steps=10
    )

    all_instances = [wk for row in train_chains for wk in row["wds_keys"]]
    total_opt_steps = epochs * opt_steps_per_ep
    assert total_opt_steps == target_opt_steps, f"Opt step mismatch: {total_opt_steps} != {target_opt_steps}"

    adapter = SingleChunkControlAdapter(
        dim=int(cfg["predictor_dim"]), raw_dim=31, pred_steps=10, post_hidden=post_h, in_hidden=in_h
    ).cuda()
    bb_params = [p for p in model.dynamics_predictor.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in bb_params) + sum(p.numel() for p in adapter.parameters())

    ckpt_path = ROOT / cfg["control_checkpoint_out"]
    resume_path = ckpt_path.parent / "_resume_control_v2.pt"
    if ckpt_path.is_file() and not force:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"Skipping control training; loaded existing {ckpt_path} (best_val={payload['best_val_score']:.4f})", flush=True)
        return {
            "variant": "single_chunk_ft_zero_shot_ar",
            "num_params": int(num_params),
            "post_hidden": int(post_h),
            "in_hidden": int(in_h),
            "optimizer_steps": int(total_opt_steps),
            "best_val_score": float(payload["best_val_score"]),
            "best_val_metrics": payload["best_val_metrics"],
            "history": payload["history"],
        }

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_bb},
            {"params": list(adapter.parameters()), "lr": lr_head},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr_bb * 0.05)

    rng = random.Random(seed)
    start_epoch = 1
    if resume_path.is_file() and not force:
        res = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_backbone_trainable_state(model, res["cur_bb"])
        adapter.load_state_dict({k: v.cuda() for k, v in res["cur_ad"].items()})
        optimizer.load_state_dict(res["optimizer"])
        scheduler.load_state_dict(res["scheduler"])
        rng.setstate(res["rng_state"])
        best_val = float(res["best_val"])
        best_bb = res["best_bb"]
        best_ad = res["best_ad"]
        best_metrics = res["best_metrics"]
        history = res["history"]
        start_epoch = int(res["epoch"]) + 1
        print(f"[single_chunk_ft] Resuming from epoch {start_epoch}/{epochs} (best_val={best_val:.4f})", flush=True)
    else:
        val0 = _evaluate_val_chains(model, adapter, "single_chunk_ft", val_chains, val_clips)
        print(
            f"[single_chunk_ft] epoch 0 (post={post_h}, in={in_h}) | val_mov={val0['val_mover_l2_cm']:.3f} cm "
            f"| val_stat={val0['val_static_l2_cm']:.3f} cm",
            flush=True,
        )
        best_val = val0["val_score"]
        best_bb = extract_backbone_trainable_state(model)
        best_ad = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        best_metrics = val0
        history = []

    for epoch in range(start_epoch, epochs + 1):
        adapter.train()
        order = list(range(len(all_instances)))
        rng.shuffle(order)
        buckets = [list(b) for b in np.array_split(np.array(order), opt_steps_per_ep) if len(b) > 0]
        ep_losses = []

        for bucket in buckets:
            optimizer.zero_grad(set_to_none=True)
            b_size = len(bucket)
            for inst_idx in bucket:
                wk = all_instances[int(inst_idx)]
                angle = rng.uniform(-math.pi, math.pi)
                cb = rotate_single_clip_batch_z(_to_cuda(train_clips[wk]["batch"]), angle)
                dino = train_clips[wk]["dino"].cuda().float()
                in0 = model_inputs(cb, torch.arange(cb["scene_flows"].shape[2], device="cuda"))
                alive = _valid_chunk_end_mask(cb)
                gt_w = uncenter_to_world(cb["gt_scene_flows"][0], cb["__shift_amount__"][0])

                preds, _ = rollout_chain_stageC(
                    model, adapter, "single_chunk_ft", in0, dino, torch.empty(0, device="cuda"), [cb], require_grad=True
                )
                loss_c = _compute_snapback_chunk_loss(preds[0], gt_w, alive)
                total_loss = loss_c + l2_sp_w * compute_l2_sp_loss(model, anchor_state)
                (total_loss / b_size).backward()
                ep_losses.append(float(loss_c.detach().item()))

            torch.nn.utils.clip_grad_norm_(bb_params + list(adapter.parameters()), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        val_m = _evaluate_val_chains(model, adapter, "single_chunk_ft", val_chains, val_clips)
        row_h = {"epoch": epoch, "train_loss": float(np.mean(ep_losses)), **val_m}
        history.append(row_h)
        print(
            f"[single_chunk_ft] ep {epoch:02d}/{epochs} | tr={row_h['train_loss']:.4f} "
            f"| val_mov={val_m['val_mover_l2_cm']:.3f} | val_stat={val_m['val_static_l2_cm']:.3f}",
            flush=True,
        )
        if val_m["val_score"] < best_val:
            best_val = val_m["val_score"]
            best_bb = extract_backbone_trainable_state(model)
            best_ad = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_metrics = val_m
        _save_resume_state(
            resume_path, epoch, model, adapter, optimizer, scheduler,
            best_val, best_bb, best_ad, best_metrics, history, rng,
        )

    out = _finalize_checkpoint(
        ckpt_path, resume_path, "single_chunk_ft_zero_shot_ar",
        best_bb, best_ad, best_val, best_metrics, history, cfg, num_params, total_opt_steps,
    )
    out["post_hidden"] = int(post_h)
    out["in_hidden"] = int(in_h)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageC_recurrent.json")
    parser.add_argument("--force", action="store_true")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    chain_manifest = json.loads((ROOT / "data/phase2/manifests/multichunk_train_chains.json").read_text(encoding="utf-8"))

    os.chdir(ROOT / "PointWorld")
    model, pw_args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    train_wds_dir = ROOT / "data/phase2/processed/wds_multichunk_pure_train"
    train_wds_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_train_wds_manifest.json").read_text(encoding="utf-8"))
    val_wds_dir = ROOT / "data/phase2/processed/wds_multichunk_pure_val"
    val_wds_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_val_wds_manifest.json").read_text(encoding="utf-8"))

    print("Loading pure_train & pure_val WDS shards ...", flush=True)
    train_batches = _load_wds_test_batches(ROOT, train_wds_dir, len(train_wds_man["test_clip_keys"]), model, pw_args)
    val_batches = _load_wds_test_batches(ROOT, val_wds_dir, len(val_wds_man["test_clip_keys"]), model, pw_args)
    train_raw_chains = _augment_train_chains_from_wds(chain_manifest["train_chains"], train_batches)
    val_raw_chains = _augment_val_chains_from_wds(chain_manifest["val_chains"], val_batches)

    print("Caching frozen DINOv3 visual tokens & dense 2/3/4-chunk stitched GT ...", flush=True)
    train_clips, train_chains = _precompute_dino_and_chains(
        model, train_raw_chains, train_batches, True, filter_mid_suffix=True
    )
    val_clips, val_chains = _precompute_dino_and_chains(model, val_raw_chains, val_batches, True)
    del train_batches, val_batches
    torch.cuda.empty_cache()
    n4 = sum(1 for c in train_chains if len(c["wds_keys"]) == 4)
    n3 = sum(1 for c in train_chains if len(c["wds_keys"]) == 3)
    v4 = sum(1 for c in val_chains if len(c["wds_keys"]) == 4)
    v3 = sum(1 for c in val_chains if len(c["wds_keys"]) == 3)
    print(
        f"Prepared {len(train_chains)} pure_train chains ({n4}x 4-chunk, {n3}x 3-chunk) and "
        f"{len(val_chains)} pure_val chains ({v4}x 4-chunk, {v3}x 3-chunk).",
        flush=True,
    )

    anchor_state = inject_ptv3_lightweight_adaptation(
        model,
        lora_rank=int(cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )

    rec_summary, steps_per_ep, opt_steps, adapter_params = _train_object_slot_se3(
        model, anchor_state, train_chains, train_clips, val_chains, val_clips, cfg, force=cli.force
    )
    reset_adapted_backbone(model, anchor_state)
    ctrl_summary = _train_control(
        model, anchor_state, train_chains, train_clips, val_chains, val_clips, cfg,
        opt_steps_per_ep=steps_per_ep, target_opt_steps=opt_steps, target_adapter_params=adapter_params, force=cli.force,
    )

    rel_param_diff = abs(ctrl_summary["num_params"] - rec_summary["num_params"]) / rec_summary["num_params"]
    assert rel_param_diff < 0.02, f"Trainable param mismatch: {rel_param_diff:.4f}"

    summary_path = ROOT / "results/stageC/train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "num_train_chains": len(train_chains),
                "num_train_4chunk_chains": n4,
                "num_train_3chunk_chains": n3,
                "num_val_chains": len(val_chains),
                "num_val_4chunk_chains": v4,
                "num_val_3chunk_chains": v3,
                "param_parity_rel_diff": rel_param_diff,
                "recurrent": rec_summary,
                "control": ctrl_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Stage C-v2 training complete -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
