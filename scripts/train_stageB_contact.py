#!/usr/bin/env python3
"""Train Stage B Zero-Linear adapters (SVD+ContactHistory, ContactHistory-only, NaiveVelocity) on frozen PointWorld."""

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
    NAIVE_VELOCITY_DIM,
    BoundaryStateAdapter,
    build_knn_graph,
    init_contact_latch_state,
    rollout_chunk_stageB,
    rotate_chunk_batch_z,
    rotate_world_vectors_z,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_NORMAL_SLICE,
    extract_initial_dino_features,
    stitch_multichunk_gt_dense,
    uncenter_to_world,
)
from experiment.pointworld_adapter import load_model, model_inputs
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda


def _slim_chunk_batch(batch: dict) -> dict:
    """Keep only CPU tensors required for multi-chunk training after Chunk-0 DINO extraction."""
    keep_keys = (
        "__key__",
        "__domain__",
        "__shift_amount__",
        "robot_flows",
        "robot_features",
        "robot_exists",
        "scene_features",
        "scene_exists",
        "scene_supervised_mask",
        "scene_filter_mask",
        "gt_scene_flows",
    )
    out = {}
    for k in keep_keys:
        if k in batch:
            v = batch[k]
            out[k] = v.cpu() if isinstance(v, torch.Tensor) else v
    return out


def _prepare_cached_chains(
    model,
    chains: list[dict],
    batches_by_key: dict[str, dict],
    svd_knn: int,
    use_bf16: bool,
) -> list[dict]:
    """Precompute Chunk-0 frozen predictions, DINO features, t=0 k-NN graph, and dense stitched GT."""
    cached = []
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast("cuda", enabled=False)
    )
    for row in chains:
        cbs_cuda = [_to_cuda(batches_by_key[wk]) for wk in row["wds_keys"]]
        b0 = cbs_cuda[0]
        Ns0 = b0["scene_flows"].shape[2]
        shift0 = b0["__shift_amount__"][0].float()
        in0 = model_inputs(b0, torch.arange(Ns0, device="cuda"))

        with torch.no_grad(), amp_ctx:
            dino_feat0 = extract_initial_dino_features(model, in0)
            enc_feat0 = model.encode_scene_features(in0)
            out0 = model(in0, training=False, encoded_scene_feat0=enc_feat0)
            pred_w0_seq = uncenter_to_world(out0["scene_flows"][0], shift0)

        w0_init = uncenter_to_world(b0["scene_flows"][0, 0], shift0)
        knn_idx = build_knn_graph(w0_init, k=svd_knn)
        gt_dense = stitch_multichunk_gt_dense(cbs_cuda, match_radius_m=0.025, true_mover_threshold_m=0.05)
        normals0 = in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()

        base_in0_slim = {
            "scene_flows": in0["scene_flows"].cpu(),
            "scene_features": in0["scene_features"].cpu(),
            "scene_exists": in0["scene_exists"].cpu(),
            "__domain__": in0["__domain__"],
        }
        cached.append(
            {
                "episode_id": row["episode_id"],
                "lab": row["lab"],
                "base_in0": base_in0_slim,
                "dino_feat0": dino_feat0.half().cpu(),
                "pred_w0_seq": pred_w0_seq.cpu(),
                "normals0": normals0.cpu(),
                "knn_idx": knn_idx.cpu(),
                "chunks": [_slim_chunk_batch(cb) for cb in cbs_cuda],
                "gt_trajs": [t.cpu() for t in gt_dense["gt_trajs"]],
                "alive_at_h": {h: m.cpu() for h, m in gt_dense["alive_at_h"].items()},
                "mover_mask_at_h": {h: m.cpu() for h, m in gt_dense["mover_mask_at_h"].items()},
                "static_mask_at_h": {h: m.cpu() for h, m in gt_dense["static_mask_at_h"].items()},
            }
        )
    return cached


def _compute_chunk_loss(
    pred_seq: torch.Tensor,
    gt_traj_m: torch.Tensor,
    alive: torch.Tensor,
    mover_mask: torch.Tensor,
    static_mask: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Trajectory + endpoint Huber loss balanced over movers (0.60) and static background (0.40)."""
    device = pred_seq.device
    step_w = torch.tensor([1.0] * 9 + [2.0], dtype=torch.float32, device=device).view(10, 1)
    diff = F.smooth_l1_loss(pred_seq[1:].float(), gt_traj_m[1:].float(), beta=0.02, reduction="none").mean(dim=-1)
    traj_loss = (diff * step_w).sum(dim=0) / step_w.sum()
    end_loss = F.smooth_l1_loss(pred_seq[-1].float(), gt_traj_m[-1].float(), beta=0.01, reduction="none").mean(dim=-1)
    pt_loss = traj_loss + end_loss

    end_l2_cm = (pred_seq[-1].float() - gt_traj_m[-1].float()).norm(dim=-1) * 100.0
    mov_l2 = float(end_l2_cm[mover_mask].mean().item()) if mover_mask.any() else float("nan")
    stat_l2 = float(end_l2_cm[static_mask].mean().item()) if static_mask.any() else float("nan")

    has_m = bool(mover_mask.any())
    has_s = bool(static_mask.any())
    if has_m and has_s:
        loss = 0.60 * pt_loss[mover_mask].mean() + 0.40 * pt_loss[static_mask].mean()
    elif has_m:
        loss = pt_loss[mover_mask].mean()
    elif has_s:
        loss = pt_loss[static_mask].mean()
    else:
        loss = pt_loss[alive].mean() if alive.any() else pt_loss.mean()
    return loss, mov_l2, stat_l2


@torch.no_grad()
def _evaluate_val(
    model,
    adapter: BoundaryStateAdapter,
    variant_mode: str,
    val_items: list[dict],
    cfg: dict,
) -> dict:
    adapter.eval()
    ch_cfg = cfg["contact_history"]
    mov_vals, stat_vals = [], []
    s_mov_vals, s_stat_vals, wkin_mov_vals = [], [], []
    for item in val_items:
        base_in0 = _to_cuda(item["base_in0"])
        dino_feat0 = item["dino_feat0"].cuda().float()
        knn_idx = item["knn_idx"].cuda()
        pred_seq = item["pred_w0_seq"].cuda()
        normals = item["normals0"].cuda()
        latch_state = init_contact_latch_state(pred_seq.shape[1], pred_seq.device)
        chunks = [_to_cuda(c) for c in item["chunks"]]

        for m in range(1, len(chunks)):
            H = 10 * (m + 1)
            gt_m = item["gt_trajs"][m].cuda()
            al = item["alive_at_h"][H].cuda()
            mov = item["mover_mask_at_h"][H].cuda()
            stat = item["static_mask_at_h"][H].cuda()
            pred_seq, normals, latch_state, aux = rollout_chunk_stageB(
                model,
                adapter,
                variant_mode,
                base_in0,
                dino_feat0,
                knn_idx,
                chunks[m - 1],
                chunks[m],
                pred_seq,
                normals,
                latch_state=latch_state,
                trailing_steps=ch_cfg["trailing_steps"],
                comotion_tau_m=ch_cfg["comotion_tau_m"],
                latch_radius_m=ch_cfg["latch_radius_m"],
                use_bf16=cfg["training"]["bf16_autocast"],
                require_grad=False,
            )
            _, m_cm, s_cm = _compute_chunk_loss(pred_seq, gt_m, al, mov, stat)
            if math.isfinite(m_cm):
                mov_vals.append(m_cm)
            if math.isfinite(s_cm):
                stat_vals.append(s_cm)
            if "s_keep" in aux:
                sk = aux["s_keep"][0, 0, :, 0]
                wk = aux["w_kin"][0, 0, :, :, 0].abs().mean(dim=-1)
                if mov.any():
                    s_mov_vals.append(float(sk[mov].mean().item()))
                    wkin_mov_vals.append(float(wk[mov].mean().item()))
                if stat.any():
                    s_stat_vals.append(float(sk[stat].mean().item()))

    mov_mean = float(np.mean(mov_vals)) if mov_vals else float("nan")
    stat_mean = float(np.mean(stat_vals)) if stat_vals else float("nan")
    score = 0.60 * mov_mean + 0.40 * stat_mean if (math.isfinite(mov_mean) and math.isfinite(stat_mean)) else mov_mean
    return {
        "val_mover_l2_cm": mov_mean,
        "val_static_l2_cm": stat_mean,
        "val_score": score,
        "s_keep_mover_mean": float(np.mean(s_mov_vals)) if s_mov_vals else float("nan"),
        "s_keep_static_mean": float(np.mean(s_stat_vals)) if s_stat_vals else float("nan"),
        "w_kin_mover_mean": float(np.mean(wkin_mov_vals)) if wkin_mov_vals else float("nan"),
    }


def _train_single_variant(
    model,
    variant_mode: str,
    desc_dim: int,
    num_bases: int,
    ckpt_path: Path,
    train_items: list[dict],
    val_items: list[dict],
    cfg: dict,
) -> dict:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ch_cfg = cfg["contact_history"]
    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    grad_accum = 2

    adapter = BoundaryStateAdapter(
        desc_dim=desc_dim, num_bases=num_bases, hidden_dim=int(ch_cfg["hidden_dim"]), pred_steps=10
    ).cuda()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=wd)
    total_opt_steps = max(1, epochs * math.ceil(len(train_items) / grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.05)

    val0 = _evaluate_val(model, adapter, variant_mode, val_items, cfg)
    print(
        f"[{variant_mode}] epoch 0 (zero-linear init) | val_mover={val0['val_mover_l2_cm']:.3f} cm "
        f"| val_static={val0['val_static_l2_cm']:.3f} cm | s_keep=(mov={val0['s_keep_mover_mean']:.3f}, stat={val0['s_keep_static_mean']:.3f})",
        flush=True,
    )
    best_val = val0["val_score"]
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    best_stats = val0
    history = []

    rng = random.Random(seed)
    for epoch in range(1, epochs + 1):
        adapter.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_losses = []

        for step_idx, item_idx in enumerate(order):
            item = train_items[item_idx]
            angle = rng.uniform(-math.pi, math.pi)

            base_in0 = _to_cuda(item["base_in0"])
            dino_feat0 = item["dino_feat0"].cuda().float()
            knn_idx = item["knn_idx"].cuda()
            pred_seq = rotate_world_vectors_z(item["pred_w0_seq"].cuda(), angle)
            normals = rotate_world_vectors_z(item["normals0"].cuda(), angle)
            latch_state = init_contact_latch_state(pred_seq.shape[1], pred_seq.device)
            chunks = [rotate_chunk_batch_z(_to_cuda(c), angle) for c in item["chunks"]]

            chain_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            num_chunks_used = 0
            for m in range(1, len(chunks)):
                H = 10 * (m + 1)
                gt_m = rotate_world_vectors_z(item["gt_trajs"][m].cuda(), angle)
                al = item["alive_at_h"][H].cuda()
                mov = item["mover_mask_at_h"][H].cuda()
                stat = item["static_mask_at_h"][H].cuda()

                pred_next, normals, latch_state, _ = rollout_chunk_stageB(
                    model,
                    adapter,
                    variant_mode,
                    base_in0,
                    dino_feat0,
                    knn_idx,
                    chunks[m - 1],
                    chunks[m],
                    pred_seq.detach(),
                    normals,
                    latch_state=latch_state,
                    trailing_steps=ch_cfg["trailing_steps"],
                    comotion_tau_m=ch_cfg["comotion_tau_m"],
                    latch_radius_m=ch_cfg["latch_radius_m"],
                    use_bf16=tr_cfg["bf16_autocast"],
                    require_grad=True,
                )
                l_m, _, _ = _compute_chunk_loss(pred_next, gt_m, al, mov, stat)
                chain_loss = chain_loss + l_m
                num_chunks_used += 1
                pred_seq = pred_next.detach()

            loss_scaled = (chain_loss / max(1, num_chunks_used)) / grad_accum
            loss_scaled.backward()
            ep_losses.append(float((chain_loss / max(1, num_chunks_used)).detach().item()))

            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(order)):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = _evaluate_val(model, adapter, variant_mode, val_items, cfg)
        row_hist = {"epoch": epoch, "train_loss": float(np.mean(ep_losses)), **val_metrics}
        history.append(row_hist)
        print(
            f"[{variant_mode}] ep {epoch:02d}/{epochs} | tr_loss={row_hist['train_loss']:.4f} "
            f"| val_mov={val_metrics['val_mover_l2_cm']:.3f} | val_stat={val_metrics['val_static_l2_cm']:.3f} "
            f"| s_keep=(mov={val_metrics['s_keep_mover_mean']:.3f}, stat={val_metrics['s_keep_static_mean']:.3f}) "
            f"| wkin_mov={val_metrics['w_kin_mover_mean']:.3f}",
            flush=True,
        )
        if val_metrics["val_score"] < best_val:
            best_val = val_metrics["val_score"]
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_stats = val_metrics

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant_mode": variant_mode,
            "desc_dim": desc_dim,
            "num_bases": num_bases,
            "hidden_dim": int(ch_cfg["hidden_dim"]),
            "best_val_score": best_val,
            "best_val_metrics": best_stats,
            "state_dict": best_state,
            "history": history,
            "config": cfg,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        ckpt_path,
    )
    print(f"Saved best {variant_mode} checkpoint -> {ckpt_path} (best_val={best_val:.4f})", flush=True)
    return {
        "variant_mode": variant_mode,
        "checkpoint": ckpt_path.relative_to(ROOT).as_posix(),
        "best_val_score": best_val,
        "best_val_metrics": best_stats,
        "num_params": int(sum(p.numel() for p in adapter.parameters())),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageB_contact.json")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    chain_manifest = json.loads((ROOT / "data/phase2/manifests/multichunk_train_chains.json").read_text(encoding="utf-8"))

    os.chdir(ROOT / "PointWorld")
    model, pw_args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    assert sum(p.requires_grad for p in model.parameters()) == 0

    train_wds_dir = ROOT / "data/phase2/processed/wds_multichunk_pure_train"
    train_wds_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_train_wds_manifest.json").read_text(encoding="utf-8"))
    val_wds_dir = ROOT / "data/phase2/processed/wds_multichunk_pure_val"
    val_wds_man = json.loads((ROOT / "data/phase2/manifests/multichunk_pure_val_wds_manifest.json").read_text(encoding="utf-8"))

    print("Loading pure_train & pure_val WDS shards ...", flush=True)
    train_batches = _load_wds_test_batches(ROOT, train_wds_dir, len(train_wds_man["test_clip_keys"]), model, pw_args)
    val_batches = _load_wds_test_batches(ROOT, val_wds_dir, len(val_wds_man["test_clip_keys"]), model, pw_args)

    svd_knn = int(cfg["normal_svd_knn"])
    use_bf16 = bool(cfg["training"]["bf16_autocast"])
    print("Precomputing frozen Chunk-0 states & dense stitched targets ...", flush=True)
    train_items = _prepare_cached_chains(model, chain_manifest["train_chains"], train_batches, svd_knn, use_bf16)
    val_items = _prepare_cached_chains(model, chain_manifest["val_chains"], val_batches, svd_knn, use_bf16)
    del train_batches, val_batches
    torch.cuda.empty_cache()
    print(f"Prepared {len(train_items)} pure_train 3-chunk chains and {len(val_items)} pure_val chains.", flush=True)

    runs = [
        ("svd_normals_plus_contact_history", CONTACT_HISTORY_DIM, 2, ROOT / cfg["checkpoint_out"]),
        ("contact_history_only", CONTACT_HISTORY_DIM, 2, ROOT / "checkpoints/stageB/contact_history_no_svd_adapter.pt"),
        ("naive_newton_velocity_v10", NAIVE_VELOCITY_DIM, 1, ROOT / "checkpoints/stageB/naive_velocity_adapter.pt"),
    ]
    summaries = []
    for mode, dim, nb, ckpt in runs:
        summaries.append(_train_single_variant(model, mode, dim, nb, ckpt, train_items, val_items, cfg))

    summary_path = ROOT / "results/stageB/train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "num_train_chains": len(train_items),
                "num_val_chains": len(val_items),
                "variants": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Stage B training complete -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
