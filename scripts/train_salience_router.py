#!/usr/bin/env python3
"""Train Stage C bottlenecked residual SalienceRouterMLP (g_phi) on episode-disjoint clips.

Keeps 100% of DINOv3 (303.2M) and PTv3 (50.4M) parameters frozen and trains only
the ~14.3K-parameter calibrated residual router using minibatch gradient accumulation
across 16 clips per step (30 train / 5 val disjoint episodes).
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ["WANDB_MODE"] = "disabled"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_environment import save_report


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _compute_voxel_merge_error(sc0, flows_k, coarse_voxel_size: float = 0.06):
    import torch
    from torch_scatter import segment_csr

    K, _, Ns, _ = flows_k.shape
    device = flows_k.device
    end_disp = (flows_k[:, -1] - sc0.unsqueeze(0)).float()
    origin = sc0.amin(dim=0).view(1, 3).float()
    vc = torch.div((sc0.float() - origin).clamp_min(0.0), coarse_voxel_size, rounding_mode="trunc").long().clamp(0, 65535)
    k_ids = torch.arange(K, device=device, dtype=torch.long).unsqueeze(1).expand(K, Ns).reshape(-1)
    vc_rep = vc.unsqueeze(0).expand(K, Ns, 3).reshape(-1, 3)
    keys = (k_ids << 48) | (vc_rep[:, 0] << 32) | (vc_rep[:, 1] << 16) | vc_rep[:, 2]

    _, inv, counts = torch.unique(keys, sorted=True, return_inverse=True, return_counts=True)
    order = torch.argsort(inv, stable=True)
    pointers = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))
    flat_disp = end_disp.reshape(-1, 3)
    vox_mean = segment_csr(flat_disp[order], pointers, reduce="mean")
    return torch.linalg.vector_norm(flat_disp - vox_mean[inv], dim=-1).view(K, Ns)


def _extract_split_cache(
    *,
    model,
    loader,
    expected_keys: set[str],
    num_candidates: int,
    cand_cfg: dict,
    affinity_cfg: dict,
    move_tau_m: float,
    soft_temp_m: float,
    merge_err_weight: float,
    use_bf16: bool,
    model_seed: int,
    split_name: str,
    include_val_eval_data: bool = False,
) -> list[dict]:
    import torch
    from experiment.factorized_inference import (
        batched_action_rollout,
        build_candidate_action_batch,
        encode_observation_once,
        fuse_action_scene_features,
    )
    from experiment.pointworld_adapter import model_inputs
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.query_points import select_query_indices
    from experiment.salience_router import compute_kinematic_cues
    from experiment.token_merger import select_zero_shot_foreground_mask

    samples: list[dict] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for idx, cpu_batch in enumerate(loader):
            key = cpu_batch["__key__"][0]
            if key not in expected_keys:
                raise ValueError(f"Unexpected {split_name} clip {key!r} outside frozen disjoint split")

            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
            sc0 = batch["scene_flows"][0, 0]
            Ns = len(sc0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))

            obs = encode_observation_once(
                model,
                inp1,
                use_bf16=use_bf16,
                cache_router_features=True,
                affinity_cfg=affinity_cfg if include_val_eval_data else None,
            )
            cands = build_candidate_action_batch(
                inp1,
                num_candidates=num_candidates,
                seed=int(cand_cfg["seed"]) + idx,
                max_yaw_deg=float(cand_cfg["max_yaw_deg"]),
                translation_scale_range=tuple(cand_cfg["translation_scale_range"]),
                gripper_toggle_prob=float(cand_cfg["gripper_toggle_prob"]),
            )
            teacher = batched_action_rollout(
                model,
                obs,
                cands["robot_flows"],
                cands["robot_features"],
                cands["robot_exists"],
                cands["gripper_open"],
                action_scene_features_k=cands["scene_features_action"],
                align_per_candidate_grid=True,
                model_seed=model_seed,
            )

            T = inp1["robot_flows"].shape[1]
            dists_k = cands["scene_features_action"][:, :, T:]
            scene_feat0 = fuse_action_scene_features(
                model,
                obs,
                cands["robot_flows"],
                cands["gripper_open"],
                action_scene_features_k=cands["scene_features_action"],
            )
            kin_k = compute_kinematic_cues(sc0, obs.scene_static_raw, dists_k, cands["gripper_open"])

            teacher_disp = torch.linalg.vector_norm(
                teacher["scene_flows"][:, 1:] - sc0.view(1, 1, Ns, 3), dim=-1
            ).amax(dim=1)
            merge_err = _compute_voxel_merge_error(sc0, teacher["scene_flows"], coarse_voxel_size=0.06)

            gt_rel = (batch["gt_scene_flows"][0, 1:] - sc0.unsqueeze(0)).float()
            sup = batch["scene_supervised_mask"][0, 1:].bool()
            if "scene_filter_mask" in batch:
                sup = sup & batch["scene_filter_mask"][0, 1:].bool()
            sup_finite = sup & torch.isfinite(gt_rel).all(dim=-1)
            gt_step_disp = torch.where(
                sup_finite,
                torch.linalg.vector_norm(gt_rel, dim=-1).clamp_max(0.50),
                torch.zeros_like(teacher_disp[:1].expand(gt_rel.shape[0], -1)),
            )
            gt_disp0 = gt_step_disp.amax(dim=0)
            gt_valid0 = sup_finite.any(dim=0) & batch["scene_exists"][0, 0].bool()

            eff_motion = teacher_disp.clone()
            eff_motion[0] = torch.where(gt_valid0, 0.55 * gt_disp0 + 0.45 * teacher_disp[0], teacher_disp[0])
            eff_score_metric = eff_motion + float(merge_err_weight) * merge_err
            soft_target = torch.sigmoid((eff_score_metric - float(move_tau_m)) / float(soft_temp_m)).clamp(0.02, 0.98)
            is_mover = eff_motion >= float(move_tau_m)

            entry = {
                "key": key,
                "vis_norm": obs.vis_norm[0].detach().to(torch.bfloat16).cpu(),
                "scene_feat0": scene_feat0.detach().to(torch.bfloat16).cpu(),
                "kin_k": kin_k.detach().to(torch.bfloat16).cpu(),
                "soft_target": soft_target.detach().to(torch.float32).cpu(),
                "is_mover": is_mover.detach().cpu(),
                "gt_mover0": (gt_valid0 & (gt_disp0 >= float(move_tau_m))).detach().cpu(),
                "gt_valid0": gt_valid0.detach().cpu(),
                "min_dist0": dists_k[0].amin(dim=-1).detach().to(torch.float32).cpu(),
            }
            if include_val_eval_data:
                distances = compute_min_dist_to_robot_chunked(sc0, inp1["robot_flows"][0], 4096)
                query = select_query_indices(distances, count=256, near_count=192, near_radius=0.1, seed=42)
                hard_mask = select_zero_shot_foreground_mask(
                    sc0,
                    inp1["robot_flows"],
                    budget_ratio=0.25,
                    selector="action_hard",
                    seed=0,
                    precomputed_dists=distances,
                )[0]
                # True query-mover subset matches dev scoring eligibility
                gt_q_moved = (
                    (batch["scene_moved_mask"][0, 1:].bool() & sup_finite)
                    .any(dim=0)
                    .index_select(0, query)
                )
                entry.update({
                    "sc0": sc0.detach().cpu(),
                    "ex0": batch["scene_exists"][0, 0].bool().detach().cpu(),
                    "aff_idx": obs.affinity_nbr_idx.detach().cpu(),
                    "aff_w": obs.affinity_nbr_weight.detach().cpu(),
                    "query_mover_idx": query[gt_q_moved].detach().cpu(),
                    "hard_query_recall": float(hard_mask[query[gt_q_moved]].float().mean()) if gt_q_moved.any() else 1.0,
                })
            samples.append(entry)

    print(f"Cached {len(samples)} {split_name} clips (K={num_candidates}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return samples


def _assemble_features(vis_norm_cpu, scene_feat0_cpu, kin_cpu):
    import torch

    K, Ns, _ = scene_feat0_cpu.shape
    vis = vis_norm_cpu.cuda(non_blocking=True).unsqueeze(0).expand(K, Ns, -1)
    sf = scene_feat0_cpu.cuda(non_blocking=True)
    kin = kin_cpu.cuda(non_blocking=True)
    return torch.cat((vis, sf, kin), dim=-1).float()


def _evaluate_router_val(
    router,
    val_samples: list[dict],
    affinity_cfg: dict,
    budget_ratio: float = 0.25,
    floor_ratio: float = 0.09,
    anchor_voxel_m: float = 0.085,
) -> dict:
    import torch
    from experiment.salience_router import propagate_dino_affinity, select_routed_foreground_mask

    router.eval()
    recalls_gt = []
    recalls_dist = []
    recalls_q_router_only = []
    recalls_q_aff = []
    recalls_q_hard = []
    aucs = []
    losses = []
    bce = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for s in val_samples:
            x = _assemble_features(s["vis_norm"], s["scene_feat0"][:1], s["kin_k"][:1])[0]
            logits = router(x)
            probs_t = torch.sigmoid(logits)
            probs = probs_t.cpu().numpy()
            tgt = s["soft_target"][0].cuda()
            losses.append(float(bce(logits, tgt).item()))

            Ns = len(probs)
            top_budget = float(budget_ratio - floor_ratio)
            k_top = max(1, int(math.floor(Ns * top_budget)))
            top_idx = np.argpartition(probs, -k_top)[-k_top:]
            top_mask = np.zeros(Ns, dtype=bool)
            top_mask[top_idx] = True

            neg_dist = -s["min_dist0"].numpy()
            dist_idx = np.argpartition(neg_dist, -k_top)[-k_top:]
            dist_mask = np.zeros(Ns, dtype=bool)
            dist_mask[dist_idx] = True

            gt_m = s["gt_mover0"].numpy()
            gt_v = s["gt_valid0"].numpy()
            if gt_m.sum() >= 5:
                recalls_gt.append(float(top_mask[gt_m].mean()))
                recalls_dist.append(float(dist_mask[gt_m].mean()))
                aucs.append(_compute_auroc(probs[gt_v], gt_m[gt_v].astype(np.float32)))

            qm_idx = s["query_mover_idx"]
            if qm_idx.numel() >= 3:
                sc0_g = s["sc0"].cuda()
                ex0_g = s["ex0"].cuda()
                fg_only = select_routed_foreground_mask(
                    probs_t.unsqueeze(0),
                    budget_ratio=budget_ratio,
                    anchor_floor_ratio=floor_ratio,
                    scene_exists0=ex0_g,
                    scene_coord0=sc0_g,
                    anchor_voxel_m=anchor_voxel_m,
                    seed=0,
                )
                probs_aff = propagate_dino_affinity(
                    probs_t.unsqueeze(0),
                    scene_exists0=ex0_g,
                    affinity_nbr_idx=s["aff_idx"].cuda(),
                    affinity_nbr_weight=s["aff_w"].cuda(),
                    seed_ratio=float(affinity_cfg["seed_ratio"]),
                    seed_threshold=float(affinity_cfg["seed_threshold"]),
                    prop_scale=float(affinity_cfg["prop_scale"]),
                    num_hops=int(affinity_cfg["num_hops"]),
                )
                fg_aff = select_routed_foreground_mask(
                    probs_aff,
                    budget_ratio=budget_ratio,
                    anchor_floor_ratio=floor_ratio,
                    scene_exists0=ex0_g,
                    scene_coord0=sc0_g,
                    anchor_voxel_m=anchor_voxel_m,
                    seed=0,
                )
                qm_g = qm_idx.cuda()
                recalls_q_router_only.append(float(fg_only[0, qm_g].float().mean()))
                recalls_q_aff.append(float(fg_aff[0, qm_g].float().mean()))
                recalls_q_hard.append(float(s["hard_query_recall"]))

    return {
        "val_bce_loss": float(np.mean(losses)),
        "val_top16_gt_mover_recall": float(np.mean(recalls_gt)) if recalls_gt else 0.0,
        "val_top16_dist_baseline_gt_recall": float(np.mean(recalls_dist)) if recalls_dist else 0.0,
        "val_query_mover_recall_router_only": float(np.mean(recalls_q_router_only)) if recalls_q_router_only else 0.0,
        "val_query_mover_recall_with_aff": float(np.mean(recalls_q_aff)) if recalls_q_aff else 0.0,
        "val_query_mover_recall_hard_baseline": float(np.mean(recalls_q_hard)) if recalls_q_hard else 0.0,
        "val_gt_auroc": float(np.mean(aucs)) if aucs else 0.5,
        "evaluated_gt_clips": len(recalls_gt),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageC_dev.json")
    cli = parser.parse_args()

    import torch
    import torch.nn.functional as F

    config = json.loads((ROOT / cli.config).resolve().read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "configs/upstream.lock.json").read_text(encoding="utf-8"))
    upstream = ROOT / lock["model"]["path"]
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != lock["model"]["revision"]:
        raise ValueError("Upstream PointWorld revision differs from configs/upstream.lock.json")
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--"], check=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    train_split = json.loads((ROOT / config["train_split_manifest"]).read_text(encoding="utf-8"))
    dev_eps = {r["episode_id"] for r in json.loads((ROOT / "configs/splits/dev_episodes.json").read_text())["episodes"]}
    eval_eps = {r["episode_id"] for r in json.loads((ROOT / "configs/splits/eval_episodes.json").read_text())["episodes"]}
    router_eps = set(train_split["train_episodes"]) | set(train_split["val_episodes"])
    if (router_eps & dev_eps) or (router_eps & eval_eps):
        raise AssertionError("Episode overlap detected between router train/val and held-out dev/eval splits!")

    expected_train_keys = {c["wds_key"] for c in train_split["train_clips"]}
    expected_val_keys = {c["wds_key"] for c in train_split["val_clips"]}

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/router_train"
    run_dir.mkdir(parents=True, exist_ok=True)
    for resource in ("assets", "stats"):
        link = run_dir / resource
        if not link.exists():
            link.symlink_to(os.path.relpath(upstream / resource, run_dir), target_is_directory=True)
    os.chdir(run_dir)

    tcfg = config["training"]
    acfg = config["affinity_propagation"]
    seed = int(tcfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("high")

    from dataset_components.dataloader import build_dataloader
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model
    from experiment.salience_router import SalienceRouterMLP, count_parameters, save_router_checkpoint
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    model, args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert frozen_trainable == 0
    args.data_dirs = [str(ROOT / config["train_wds_dir"])]

    use_bf16 = bool(config["use_bf16"])
    with ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))
        with initial_observation_pipeline():
            train_loader, _ = build_dataloader(args, mode="test", override_splits="train")
            val_loader, _ = build_dataloader(args, mode="test", override_splits="test")
            train_samples = _extract_split_cache(
                model=model,
                loader=train_loader,
                expected_keys=expected_train_keys,
                num_candidates=int(tcfg["num_candidates_per_clip"]),
                cand_cfg=tcfg["candidate_perturbation"],
                affinity_cfg=acfg,
                move_tau_m=float(tcfg["move_tau_m"]),
                soft_temp_m=float(tcfg["soft_temp_m"]),
                merge_err_weight=float(tcfg["merge_err_weight"]),
                use_bf16=use_bf16,
                model_seed=int(config["model_seed"]),
                split_name="router_train",
                include_val_eval_data=False,
            )
            val_samples = _extract_split_cache(
                model=model,
                loader=val_loader,
                expected_keys=expected_val_keys,
                num_candidates=1,
                cand_cfg=tcfg["candidate_perturbation"],
                affinity_cfg=acfg,
                move_tau_m=float(tcfg["move_tau_m"]),
                soft_temp_m=float(tcfg["soft_temp_m"]),
                merge_err_weight=float(tcfg["merge_err_weight"]),
                use_bf16=use_bf16,
                model_seed=int(config["model_seed"]),
                split_name="router_val",
                include_val_eval_data=True,
            )

    arch = config["router_arch"]
    router = SalienceRouterMLP(
        in_dim=int(arch["in_dim"]),
        vis_dim=int(arch["vis_dim"]),
        act_dim=int(arch["act_dim"]),
        kin_dim=int(arch["kin_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        dropout=float(arch["dropout"]),
        residual_scale=float(arch["residual_scale"]),
    ).cuda()
    n_params = count_parameters(router)

    optimizer = torch.optim.AdamW(
        router.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(tcfg["min_lr"])
    )

    budget_ratio = float(tcfg["eval_budget_ratio"])
    floor_ratio = float(tcfg["eval_anchor_floor_ratio"])
    anchor_vox = float(tcfg["eval_anchor_voxel_m"])

    init_metrics = _evaluate_router_val(router, val_samples, acfg, budget_ratio, floor_ratio, anchor_vox)
    print(
        f"Init Router ({n_params:,} params) | Val Query Recall (Prior+Aff): "
        f"{init_metrics['val_query_mover_recall_with_aff']:.3f} vs Hard={init_metrics['val_query_mover_recall_hard_baseline']:.3f} | "
        f"GT Recall@16%={init_metrics['val_top16_gt_mover_recall']:.3f} (Dist={init_metrics['val_top16_dist_baseline_gt_recall']:.3f}) | "
        f"AUC={init_metrics['val_gt_auroc']:.3f}",
        flush=True,
    )

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
    best_val_metrics = dict(init_metrics)
    history = []

    batch_clips = int(tcfg["batch_clips"])
    pos_w_max = float(tcfg["pos_weight_max"])
    rank_w = float(tcfg["ranking_loss_weight"])
    rank_margin = float(tcfg["ranking_margin"])
    n_pairs = int(tcfg["ranking_pairs_per_sample"])
    rng = random.Random(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        router.train()
        order = list(range(len(train_samples)))
        rng.shuffle(order)

        ep_loss, ep_bce, ep_rank = [], [], []
        for mb_start in range(0, len(order), batch_clips):
            mb_indices = order[mb_start : mb_start + batch_clips]
            optimizer.zero_grad(set_to_none=True)
            mb_scale = 1.0 / len(mb_indices)
            mb_loss_val, mb_bce_val, mb_rank_val = 0.0, 0.0, 0.0

            for idx in mb_indices:
                s = train_samples[idx]
                x = _assemble_features(s["vis_norm"], s["scene_feat0"], s["kin_k"])
                tgt = s["soft_target"].cuda(non_blocking=True)
                is_m = s["is_mover"].cuda(non_blocking=True)

                logits = router(x)
                pos_cnt = is_m.sum().clamp_min(1.0)
                neg_cnt = (~is_m).sum().clamp_min(1.0)
                pos_weight = (neg_cnt / pos_cnt).clamp(1.0, pos_w_max)
                weights = torch.where(is_m, pos_weight, torch.ones_like(tgt))
                loss_bce = F.binary_cross_entropy_with_logits(logits, tgt, weight=weights)

                loss_rank_terms = []
                for k in range(logits.shape[0]):
                    pos_idx = is_m[k].nonzero(as_tuple=True)[0]
                    neg_idx = (~is_m[k]).nonzero(as_tuple=True)[0]
                    if pos_idx.numel() > 0 and neg_idx.numel() > 0:
                        rp = pos_idx[torch.randint(0, pos_idx.numel(), (n_pairs,), generator=gen, device="cuda")]
                        rn = neg_idx[torch.randint(0, neg_idx.numel(), (n_pairs,), generator=gen, device="cuda")]
                        loss_rank_terms.append(F.relu(rank_margin - (logits[k, rp] - logits[k, rn])).mean())
                loss_rank = torch.stack(loss_rank_terms).mean() if loss_rank_terms else logits.new_zeros(())

                loss = loss_bce + rank_w * loss_rank
                (loss * mb_scale).backward()

                mb_loss_val += float(loss.item()) * mb_scale
                mb_bce_val += float(loss_bce.item()) * mb_scale
                mb_rank_val += float(loss_rank.item()) * mb_scale

            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            optimizer.step()
            ep_loss.append(mb_loss_val)
            ep_bce.append(mb_bce_val)
            ep_rank.append(mb_rank_val)

        scheduler.step()
        val_m = _evaluate_router_val(router, val_samples, acfg, budget_ratio, floor_ratio, anchor_vox)
        row = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": float(np.mean(ep_loss)),
            "train_bce": float(np.mean(ep_bce)),
            "train_rank": float(np.mean(ep_rank)),
            **val_m,
        }
        history.append(row)

        key_score = (val_m["val_query_mover_recall_with_aff"], val_m["val_gt_auroc"])
        if key_score > best_score:
            best_score = key_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            best_val_metrics = dict(val_m)

        if epoch in (1, 5, 10, 15, 20, epochs):
            print(
                f"Epoch {epoch:02d}/{epochs} | loss={row['train_loss']:.4f} | "
                f"val_Q_recall(router/aff/hard)={val_m['val_query_mover_recall_router_only']:.3f}/"
                f"{val_m['val_query_mover_recall_with_aff']:.3f}/{val_m['val_query_mover_recall_hard_baseline']:.3f} | "
                f"val_AUC={val_m['val_gt_auroc']:.3f}",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_train_start
    router.load_state_dict({k: v.cuda() for k, v in best_state.items()})

    ckpt_path = ROOT / config["router_checkpoint"]
    save_router_checkpoint(
        ckpt_path,
        router,
        metadata={
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "best_epoch": best_epoch,
            "train_clips": len(train_samples),
            "val_clips": len(val_samples),
            "train_episodes": train_split["train_episode_count"],
            "val_episodes": train_split["val_episode_count"],
            "best_val_metrics": best_val_metrics,
        },
    )

    save_report(
        ROOT / config["train_output_json"],
        {
            "schema_version": 1,
            "stage": "stageC_router_training",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "frozen_backbone_trainable_params": frozen_trainable,
            "router_param_count": n_params,
            "router_checkpoint": config["router_checkpoint"],
            "checkpoint_bytes": ckpt_path.stat().st_size,
            "disjointness_verified": True,
            "train_episode_count": train_split["train_episode_count"],
            "val_episode_count": train_split["val_episode_count"],
            "train_clip_count": len(train_samples),
            "val_clip_count": len(val_samples),
            "num_candidates_per_clip": int(tcfg["num_candidates_per_clip"]),
            "total_training_wall_s": round(train_wall_s, 2),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "init_val_metrics": init_metrics,
            "history": history,
        },
    )
    print(
        f"Saved best router (epoch {best_epoch}) -> {config['router_checkpoint']} ({n_params:,} params, {train_wall_s:.1f}s) | "
        f"Val Query Recall: Aff={best_val_metrics['val_query_mover_recall_with_aff']:.3f} vs "
        f"Hard={best_val_metrics['val_query_mover_recall_hard_baseline']:.3f} | AUC={best_val_metrics['val_gt_auroc']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
