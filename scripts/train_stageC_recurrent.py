#!/usr/bin/env python3
"""Train Stage C (GRU-Gated Unrolled Snap-Back) & de-confounded Single-Chunk FT Control."""

from __future__ import annotations

import argparse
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
from experiment.pointworld_adapter import load_model, model_inputs
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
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
) -> tuple[torch.Tensor, float, float]:
    """Displacement-weighted mover + static snap-back Huber loss (identical for Stage C & Control)."""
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

    end_err_cm = (pred_seq[-1].float() - gt_traj_m[-1].float()).norm(dim=-1) * 100.0
    mov_l2 = float(end_err_cm[mov].mean().item()) if mov.any() else float("nan")
    stat_l2 = float(end_err_cm[stat].mean().item()) if stat.any() else float("nan")

    has_m, has_s = bool(mov.any()), bool(stat.any())
    if has_m and has_s:
        w_mov = 1.0 + torch.clamp(chunk_disp[mov] / 0.025, 0.0, 6.0)
        loss_mov = (pt_loss[mov] * w_mov).sum() / w_mov.sum().clamp(min=1e-6)
        loss_stat = pt_loss[stat].mean()
        loss = 0.70 * loss_mov + 0.30 * loss_stat
    elif has_m:
        w_mov = 1.0 + torch.clamp(chunk_disp[mov] / 0.025, 0.0, 6.0)
        loss = (pt_loss[mov] * w_mov).sum() / w_mov.sum().clamp(min=1e-6)
    elif has_s:
        loss = pt_loss[stat].mean()
    else:
        loss = pt_loss[alive].mean() if alive.any() else pt_loss.mean()
    return loss, mov_l2, stat_l2


@torch.no_grad()
def _precompute_dino_and_chains(model, chains: list[dict], batches_by_key: dict[str, dict], use_bf16: bool) -> tuple[dict, list]:
    """Extract frozen DINOv3 visual tokens per unique clip and pre-stitch dense GT per chain."""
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
    mov_vals, stat_vals, z_vals = [], [], []
    for item in val_chains:
        wks = item["wds_keys"]
        cbs = [_to_cuda(val_clips[k]["batch"]) for k in wks]
        dino0 = val_clips[wks[0]]["dino"].cuda().float()
        in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
        knn = item["knn_idx"].cuda()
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
            # Use true_mover_mask if non-empty, else cumulative movers > 2.5cm on Chunk m
            if not tm.any():
                tm = al & ((gt_m[-1] - gt0_start).norm(dim=-1) > 0.025)
            end_err = (preds[m][-1] - gt_m[-1]).norm(dim=-1) * 100.0
            if tm.any():
                mov_vals.append(float(end_err[tm].mean().item()))
            if st_m.any():
                stat_vals.append(float(end_err[st_m].mean().item()))
        z_vals.extend(stats["z_gate_mean"])

    mov_m = float(np.mean(mov_vals)) if mov_vals else float("nan")
    stat_m = float(np.mean(stat_vals)) if stat_vals else float("nan")
    score = 0.70 * mov_m + 0.30 * stat_m if (math.isfinite(mov_m) and math.isfinite(stat_m)) else mov_m
    return {
        "val_mover_l2_cm": mov_m,
        "val_static_l2_cm": stat_m,
        "val_score": score,
        "val_z_gate_mean": float(np.mean(z_vals)) if z_vals else 0.0,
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


def _train_recurrent(
    model,
    anchor_state: dict[str, torch.Tensor],
    train_chains: list[dict],
    train_clips: dict[str, dict],
    val_chains: list[dict],
    val_clips: dict[str, dict],
    cfg: dict,
    force: bool = False,
) -> tuple[dict, int]:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    unroll_cfg = cfg["unrolled_rollout_training"]
    epochs = int(unroll_cfg["epochs"])
    lr_bb = float(unroll_cfg["lr"])
    lr_head = lr_bb * 3.0
    l2_sp_w = float(cfg["ptv3_lightweight_adaptation"]["l2_sp_anchor_weight"])
    grad_accum = 2

    adapter = RecurrentRolloutModule(
        dim=int(cfg["predictor_dim"]),
        contact_dim=CONTACT_HISTORY_DIM,
        num_bases=2,
        pred_steps=10,
        gate_bias_init=float(cfg["recurrent_fusion"]["zero_init_gate_bias"]),
    ).cuda()

    bb_params = [p for p in model.dynamics_predictor.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in bb_params) + sum(p.numel() for p in adapter.parameters())
    opt_steps_per_ep = math.ceil(len(train_chains) / grad_accum)
    total_opt_steps = max(1, epochs * opt_steps_per_ep)

    ckpt_path = ROOT / cfg["checkpoint_out"]
    resume_path = ckpt_path.parent / "_resume_recurrent.pt"
    if ckpt_path.is_file() and not force:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"Skipping recurrent training; loaded existing {ckpt_path} (best_val={payload['best_val_score']:.4f})", flush=True)
        return {
            "variant": "stageC_recurrent_unrolled",
            "num_params": int(num_params),
            "optimizer_steps": int(total_opt_steps),
            "best_val_score": float(payload["best_val_score"]),
            "best_val_metrics": payload["best_val_metrics"],
            "history": payload["history"],
        }, total_opt_steps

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
        print(f"[stageC_recurrent] Resuming from epoch {start_epoch}/{epochs} (best_val={best_val:.4f})", flush=True)
    else:
        val0 = _evaluate_val_chains(model, adapter, "recurrent", val_chains, val_clips)
        print(
            f"[stageC_recurrent] epoch 0 | val_mov={val0['val_mover_l2_cm']:.3f} cm "
            f"| val_stat={val0['val_static_l2_cm']:.3f} cm | z_gate={val0['val_z_gate_mean']:.4f}",
            flush=True,
        )
        best_val = val0["val_score"]
        best_bb = extract_backbone_trainable_state(model)
        best_ad = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        best_metrics = val0
        history = []

    for epoch in range(start_epoch, epochs + 1):
        adapter.train()
        self_prob = min(1.0, epoch / 4.0)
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

            preds, _ = rollout_chain_stageC(
                model,
                adapter,
                "recurrent",
                in0,
                dino0,
                knn,
                cbs,
                gt_trajs=gt_trajs,
                self_rollout_prob=self_prob,
                rng=rng,
                require_grad=True,
            )

            cum_gt0 = gt_trajs[0][0]
            chain_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            weights_m = (0.6, 1.0, 1.2)
            w_sum = 0.0
            for m in range(len(cbs)):
                H = 10 * (m + 1)
                al = item["alive_at_h"][H].cuda()
                l_m, _, _ = _compute_snapback_chunk_loss(preds[m], gt_trajs[m], al, cum_gt_start=cum_gt0)
                chain_loss = chain_loss + weights_m[m] * l_m
                w_sum += weights_m[m]

            total_loss = (chain_loss / w_sum) + l2_sp_w * compute_l2_sp_loss(model, anchor_state)
            (total_loss / grad_accum).backward()
            ep_losses.append(float((chain_loss / w_sum).detach().item()))

            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(order)):
                torch.nn.utils.clip_grad_norm_(bb_params + list(adapter.parameters()), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = _evaluate_val_chains(model, adapter, "recurrent", val_chains, val_clips)
        row_h = {"epoch": epoch, "self_prob": round(self_prob, 3), "train_loss": float(np.mean(ep_losses)), **val_m}
        history.append(row_h)
        print(
            f"[stageC_recurrent] ep {epoch:02d}/{epochs} (p_self={self_prob:.2f}) | tr={row_h['train_loss']:.4f} "
            f"| val_mov={val_m['val_mover_l2_cm']:.3f} | val_stat={val_m['val_static_l2_cm']:.3f} "
            f"| z_gate={val_m['val_z_gate_mean']:.4f}",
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
        ckpt_path, resume_path, "stageC_recurrent_unrolled",
        best_bb, best_ad, best_val, best_metrics, history, cfg, num_params, total_opt_steps,
    )
    return rec_summary, total_opt_steps


def _train_control(
    model,
    anchor_state: dict[str, torch.Tensor],
    train_chains: list[dict],
    train_clips: dict[str, dict],
    val_chains: list[dict],
    val_clips: dict[str, dict],
    cfg: dict,
    target_opt_steps: int,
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

    # Exact same 171 * 3 = 513 clip instances per epoch with grad_accum = 6 -> 86 opt steps/epoch = 1032 steps
    all_instances = [wk for row in train_chains for wk in row["wds_keys"]]
    grad_accum = 6
    total_opt_steps = epochs * math.ceil(len(all_instances) / grad_accum)
    assert total_opt_steps == target_opt_steps, f"Opt step mismatch: {total_opt_steps} != {target_opt_steps}"

    adapter = SingleChunkControlAdapter(dim=int(cfg["predictor_dim"]), raw_dim=31, pred_steps=10, post_hidden=240).cuda()
    bb_params = [p for p in model.dynamics_predictor.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in bb_params) + sum(p.numel() for p in adapter.parameters())

    ckpt_path = ROOT / cfg["control_checkpoint_out"]
    resume_path = ckpt_path.parent / "_resume_control.pt"
    if ckpt_path.is_file() and not force:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"Skipping control training; loaded existing {ckpt_path} (best_val={payload['best_val_score']:.4f})", flush=True)
        return {
            "variant": "single_chunk_ft_zero_shot_ar",
            "num_params": int(num_params),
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
            f"[single_chunk_ft] epoch 0 | val_mov={val0['val_mover_l2_cm']:.3f} cm "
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
        optimizer.zero_grad(set_to_none=True)
        ep_losses = []

        for step_idx, inst_idx in enumerate(order):
            wk = all_instances[inst_idx]
            angle = rng.uniform(-math.pi, math.pi)
            cb = rotate_single_clip_batch_z(_to_cuda(train_clips[wk]["batch"]), angle)
            dino = train_clips[wk]["dino"].cuda().float()
            in0 = model_inputs(cb, torch.arange(cb["scene_flows"].shape[2], device="cuda"))
            alive = _valid_chunk_end_mask(cb)
            gt_w = uncenter_to_world(cb["gt_scene_flows"][0], cb["__shift_amount__"][0])

            preds, _ = rollout_chain_stageC(
                model, adapter, "single_chunk_ft", in0, dino, torch.empty(0, device="cuda"), [cb], require_grad=True
            )
            loss_c, _, _ = _compute_snapback_chunk_loss(preds[0], gt_w, alive)
            total_loss = loss_c + l2_sp_w * compute_l2_sp_loss(model, anchor_state)
            (total_loss / grad_accum).backward()
            ep_losses.append(float(loss_c.detach().item()))

            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(order)):
                torch.nn.utils.clip_grad_norm_(bb_params + list(adapter.parameters()), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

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

    return _finalize_checkpoint(
        ckpt_path, resume_path, "single_chunk_ft_zero_shot_ar",
        best_bb, best_ad, best_val, best_metrics, history, cfg, num_params, total_opt_steps,
    )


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

    print("Caching frozen DINOv3 visual tokens & dense stitched GT ...", flush=True)
    train_clips, train_chains = _precompute_dino_and_chains(model, chain_manifest["train_chains"], train_batches, True)
    val_clips, val_chains = _precompute_dino_and_chains(model, chain_manifest["val_chains"], val_batches, True)
    del train_batches, val_batches
    torch.cuda.empty_cache()
    print(f"Prepared {len(train_chains)} pure_train 3-chunk chains and {len(val_chains)} pure_val chains.", flush=True)

    anchor_state = inject_ptv3_lightweight_adaptation(
        model,
        lora_rank=int(cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )

    rec_summary, opt_steps = _train_recurrent(
        model, anchor_state, train_chains, train_clips, val_chains, val_clips, cfg, force=cli.force
    )
    reset_adapted_backbone(model, anchor_state)
    ctrl_summary = _train_control(
        model, anchor_state, train_chains, train_clips, val_chains, val_clips, cfg, opt_steps, force=cli.force
    )

    rel_param_diff = abs(ctrl_summary["num_params"] - rec_summary["num_params"]) / rec_summary["num_params"]
    assert rel_param_diff < 0.02, f"Trainable param mismatch: {rel_param_diff:.4f}"

    summary_path = ROOT / "results/stageC/train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "num_train_chains": len(train_chains),
                "num_val_chains": len(val_chains),
                "param_parity_rel_diff": rel_param_diff,
                "recurrent": rec_summary,
                "control": ctrl_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Stage C training complete -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
