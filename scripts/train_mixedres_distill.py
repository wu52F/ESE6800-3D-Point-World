#!/usr/bin/env python3
"""Train Stage D mixed-resolution Teacher-Student self-distillation adapter and verify on dev."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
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

from scripts.check_environment import CACHE_DIRS, save_report


def _extract_distill_cache(
    *,
    model,
    router,
    loader,
    expected_keys: set[str],
    num_candidates: int,
    cand_cfg: dict,
    affinity_cfg,
    acfg_dict: dict,
    budget_ratio: float,
    floor_ratio: float,
    anchor_voxel_m: float,
    sampling_seed: int,
    use_bf16: bool,
    model_seed: int,
    query_cfg: dict,
    split_name: str,
    include_val_queries: bool = False,
) -> list[dict]:
    import torch
    from experiment.factorized_inference import (
        _autocast_ctx,
        batched_action_rollout,
        build_candidate_action_batch,
        encode_observation_once,
        fuse_action_scene_features,
    )
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import model_inputs
    from experiment.query_points import select_query_indices
    from experiment.salience_router import (
        build_router_features,
        propagate_dino_affinity,
        select_routed_foreground_mask,
    )

    samples: list[dict] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for idx, cpu_batch in enumerate(loader):
            key = cpu_batch["__key__"][0]
            if key not in expected_keys:
                raise ValueError(f"Unexpected {split_name} clip {key!r} outside frozen split")

            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
            sc0 = batch["scene_flows"][0, 0]
            ex0 = batch["scene_exists"][0, 0].bool()
            Ns = len(sc0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))

            obs = encode_observation_once(
                model,
                inp1,
                use_bf16=use_bf16,
                cache_router_features=True,
                affinity_cfg=acfg_dict,
                anchor_voxel_m=anchor_voxel_m,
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
            with _autocast_ctx(sc0.device, use_bf16):
                router_feats = build_router_features(
                    obs.vis_norm,
                    scene_feat0,
                    sc0,
                    obs.scene_static_raw,
                    dists_k,
                    cands["gripper_open"],
                )
                salience = router.predict_probs(router_feats)
                dino_feat = obs.dino_semantic_norm if obs.dino_semantic_norm is not None else obs.vis_norm
                salience = propagate_dino_affinity(
                    salience,
                    scene_coord0=sc0,
                    dino_semantic_norm=dino_feat,
                    scene_exists0=ex0,
                    affinity_nbr_idx=obs.affinity_nbr_idx,
                    affinity_nbr_weight=obs.affinity_nbr_weight,
                    seed_ratio=affinity_cfg.seed_ratio,
                    seed_threshold=affinity_cfg.seed_threshold,
                    affinity_radius_m=affinity_cfg.affinity_radius_m,
                    distance_decay_m=affinity_cfg.distance_decay_m,
                    cosine_threshold=affinity_cfg.cosine_threshold,
                    cosine_midpoint=affinity_cfg.cosine_midpoint,
                    cosine_temp=affinity_cfg.cosine_temp,
                    hub_voxel_m=affinity_cfg.hub_voxel_m,
                    k_aff=affinity_cfg.k_aff,
                    prop_scale=affinity_cfg.prop_scale,
                    num_hops=affinity_cfg.num_hops,
                )
                fg_mask_k = select_routed_foreground_mask(
                    salience,
                    budget_ratio=budget_ratio,
                    anchor_floor_ratio=floor_ratio,
                    scene_exists0=ex0,
                    scene_coord0=sc0,
                    anchor_voxel_m=anchor_voxel_m,
                    anchor_vox_inv=obs.anchor_vox_inv,
                    anchor_num_cells=obs.anchor_num_cells,
                    valid_count_hint=obs.scene_valid_count,
                    seed=sampling_seed,
                )

            gt_rel = (batch["gt_scene_flows"][0, 1:] - sc0.unsqueeze(0)).float()
            sup = batch["scene_supervised_mask"][0, 1:].bool()
            if "scene_filter_mask" in batch:
                sup = sup & batch["scene_filter_mask"][0, 1:].bool()
            sup_finite = sup & torch.isfinite(gt_rel).all(dim=-1)
            gt_rel_safe = torch.where(sup_finite.unsqueeze(-1), gt_rel, torch.zeros_like(gt_rel))

            entry = {
                "key": key,
                "domain": obs.domain,
                "sc0": sc0.detach().to(torch.float32).cpu(),
                "ex0": ex0.detach().cpu(),
                "scene_feat0": scene_feat0.detach().to(torch.bfloat16).cpu(),
                "fg_mask_k": fg_mask_k.detach().cpu(),
                "robot_flows": cands["robot_flows"].detach().to(torch.float32).cpu(),
                "robot_features": cands["robot_features"].detach().to(torch.bfloat16).cpu(),
                "robot_exists": cands["robot_exists"].detach().cpu(),
                "teacher_rel": teacher["scene_relative"].detach().to(torch.bfloat16).cpu(),
                "gt_rel_m0": gt_rel_safe.detach().to(torch.bfloat16).cpu(),
                "gt_valid0": sup_finite.detach().cpu(),
            }
            if include_val_queries:
                dists0 = compute_min_dist_to_robot_chunked(sc0, inp1["robot_flows"][0], int(query_cfg["distance_chunk_size"]))
                query = select_query_indices(
                    dists0,
                    count=int(query_cfg["count"]),
                    near_count=int(query_cfg["near_count"]),
                    near_radius=float(query_cfg["near_radius_m"]),
                    seed=int(query_cfg["query_seed"]),
                )
                gt_q_mask = sup_finite.index_select(1, query) & batch["scene_moved_mask"][0, 1:].bool().index_select(1, query)
                entry.update({
                    "query": query.detach().cpu(),
                    "query_mover_mask": gt_q_mask.detach().cpu(),
                    "query_gt_rel_cm": (gt_rel_safe.index_select(1, query) * 100.0).detach().to(torch.float32).cpu(),
                })
            samples.append(entry)

    print(f"Cached {len(samples)} {split_name} clips (K={num_candidates}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return samples


def _evaluate_val_distill(
    model,
    val_samples: list[dict],
    coarse_voxels: list[float],
    mover_threshold_cm: float,
    use_bf16: bool,
    model_seed: int,
) -> dict[str, float]:
    import torch
    from experiment.distillation import student_merged_rollout_train
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    metrics: dict[str, float] = {}
    with torch.inference_mode(), DeterministicSparseConvolution(model):
        for cv in coarse_voxels:
            tag = f"{int(round(cv * 100))}cm"
            teacher_mover_errs = []
            teacher_all_errs = []
            gt_mover_errs = []

            for s in val_samples:
                sc0 = s["sc0"].cuda(non_blocking=True)
                ex0 = s["ex0"].cuda(non_blocking=True)
                sf0 = s["scene_feat0"].cuda(non_blocking=True)
                fg = s["fg_mask_k"].cuda(non_blocking=True)
                rf = s["robot_flows"].cuda(non_blocking=True)
                rfeat = s["robot_features"].cuda(non_blocking=True)
                rex = s["robot_exists"].cuda(non_blocking=True)
                t_rel_cm = s["teacher_rel"].cuda(non_blocking=True).float()[:, 1:] * 100.0

                out = student_merged_rollout_train(
                    model=model,
                    domain=s["domain"],
                    scene_coord0=sc0,
                    scene_exists0=ex0,
                    scene_feat0=sf0,
                    fg_mask_k=fg,
                    robot_flows_k=rf,
                    robot_features_k=rfeat,
                    robot_exists_k=rex,
                    coarse_voxel_size=float(cv),
                    preserve_full_origin=True,
                    use_bf16=use_bf16,
                    model_seed=model_seed,
                )
                s_rel_cm = out["scene_relative"][:, 1:].float() * 100.0
                diff_cm = torch.linalg.vector_norm(s_rel_cm - t_rel_cm, dim=-1)  # (K, T-1, Ns)

                ex_mask = ex0.view(1, 1, -1).expand_as(diff_cm)
                t_disp_cm = torch.linalg.vector_norm(t_rel_cm, dim=-1).amax(dim=1, keepdim=True)
                m_mask = ex_mask & (t_disp_cm >= float(mover_threshold_cm))

                if bool(ex_mask.any().item()):
                    teacher_all_errs.append(float(diff_cm[ex_mask].mean().item()))
                if bool(m_mask.any().item()):
                    teacher_mover_errs.append(float(diff_cm[m_mask].mean().item()))

                q_idx = s["query"].cuda(non_blocking=True)
                qm_mask = s["query_mover_mask"].cuda(non_blocking=True)
                if bool(qm_mask.any().item()):
                    q_pred_cm = s_rel_cm[0].index_select(1, q_idx)
                    q_gt_cm = s["query_gt_rel_cm"].cuda(non_blocking=True)
                    gt_err = torch.linalg.vector_norm(q_pred_cm - q_gt_cm, dim=-1)
                    gt_mover_errs.append(float(gt_err[qm_mask].mean().item()))

            metrics[f"val_teacher_mover_l2_{tag}_cm"] = float(np.mean(teacher_mover_errs)) if teacher_mover_errs else 0.0
            metrics[f"val_teacher_all_l2_{tag}_cm"] = float(np.mean(teacher_all_errs)) if teacher_all_errs else 0.0
            metrics[f"val_gt_mover_l2_{tag}_cm"] = float(np.mean(gt_mover_errs)) if gt_mover_errs else 0.0

    # Weighted selection criterion across 6cm (0.6) and 4cm (0.4) Teacher-Mover + GT Mover L2
    if "val_teacher_mover_l2_6cm_cm" in metrics and "val_teacher_mover_l2_4cm_cm" in metrics:
        metrics["val_composite_score_cm"] = float(
            0.40 * metrics["val_teacher_mover_l2_6cm_cm"]
            + 0.25 * metrics["val_teacher_mover_l2_4cm_cm"]
            + 0.20 * metrics["val_gt_mover_l2_6cm_cm"]
            + 0.15 * metrics["val_gt_mover_l2_4cm_cm"]
        )
    else:
        first_tag = f"{int(round(coarse_voxels[0] * 100))}cm"
        metrics["val_composite_score_cm"] = metrics[f"val_teacher_mover_l2_{first_tag}_cm"]
    return metrics


def _evaluate_dev_split(
    *,
    model,
    args,
    router,
    config: dict,
    affinity_cfg,
    adapter_path: Path,
) -> dict:
    import torch
    from dataset_components.dataloader import build_dataloader
    from evaluation.annotation import ConfidenceHelper
    from experiment.distillation import applied_distilled_adapter
    from experiment.evaluate import query_targets, score_queries
    from experiment.factorized_inference import batched_action_rollout, encode_observation_once
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import initial_observation_pipeline, model_inputs
    from experiment.query_points import select_query_indices
    from experiment.salience_router import batched_routed_rollout
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    dev_episodes = json.loads((ROOT / config["dev_split"]).read_text(encoding="utf-8"))["episodes"]
    expected = {ep["wds_key"]: ep["episode_id"] for ep in dev_episodes}
    args.data_dirs = [str(ROOT / config["dev_wds_dir"])]

    helper = ConfidenceHelper(args, "cuda", {"droid": args.data_dirs[0]}, [], None, model)
    files = helper.open_conf_files("test", "r")
    if files.get("droid") is None:
        raise ValueError("Released expert confidence file is required for dev check")

    dev_batches = []
    try:
        with initial_observation_pipeline():
            loader, _ = build_dataloader(args, mode="test", override_splits="test")
            for cpu_batch in loader:
                key = cpu_batch["__key__"][0]
                if key not in expected:
                    raise ValueError(f"Unexpected dev clip {key!r}")
                batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
                helper.inject_confidence_mask(batch, files)
                dev_batches.append(batch)
    finally:
        helper.close_conf_files(files)

    qcfg = config["query_config"]
    acfg = config["affinity_propagation"]
    ratio = float(config["foreground_budget_ratio"])
    floor_ratio = float(config["anchor_floor_ratio"])
    anchor_vox = float(config["anchor_voxel_m"])
    sampling_seed = int(config["sampling_seed"])
    use_bf16 = bool(config["use_bf16"])
    model_seed = int(config["model_seed"])
    voxels = [float(v) for v in config["coarse_voxel_sizes_m"]]

    clip_rows = []
    method_names = ["stageA_full"]
    for cv in voxels:
        tag = f"{int(round(cv * 100))}cm"
        method_names.append(f"stageC_{tag}")
        method_names.append(f"stageD_{tag}")

    with torch.inference_mode(), DeterministicSparseConvolution(model):
        for clip_idx, batch in enumerate(dev_batches):
            x0, robot = batch["scene_flows"][0, 0], batch["robot_flows"][0]
            Ns = len(x0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))
            rf1, rfeat1, rex1 = inp1["robot_flows"], inp1["robot_features"], inp1["robot_exists"]
            grip1 = inp1["scene_features"][0, 0, :1, 9:20].clone()
            act_sc1 = inp1["scene_features"][0, 0, :, 9:31].unsqueeze(0)

            distances = compute_min_dist_to_robot_chunked(x0, robot, int(qcfg["distance_chunk_size"]))
            query = select_query_indices(
                distances,
                count=int(qcfg["count"]),
                near_count=int(qcfg["near_count"]),
                near_radius=float(qcfg["near_radius_m"]),
                seed=int(qcfg["query_seed"]),
            )
            target, mask = query_targets(batch, query)
            obs = encode_observation_once(
                model,
                inp1,
                use_bf16=use_bf16,
                cache_router_features=True,
                affinity_cfg=acfg,
                anchor_voxel_m=anchor_vox,
            )
            mover_global_idx = query[mask.any(dim=0)]

            methods = {}
            out_a = batched_action_rollout(
                model, obs, rf1, rfeat1, rex1, grip1,
                action_scene_features_k=act_sc1, align_per_candidate_grid=True, model_seed=model_seed,
            )
            sc_a = score_queries(out_a["scene_flows"][0, 1:].index_select(1, query), target, mask)
            methods["stageA_full"] = {
                "mover_l2_mean_cm": sc_a["mover_l2_mean_cm"],
                "mover_l2_final_cm": sc_a["mover_l2_final_cm"],
                "fine_mover_recall": 1.0,
            }

            for cv in voxels:
                tag = f"{int(round(cv * 100))}cm"
                out_c = batched_routed_rollout(
                    model, obs, router, rf1, rfeat1, rex1, grip1,
                    budget_ratio=ratio, anchor_floor_ratio=floor_ratio,
                    anchor_voxel_m=anchor_vox, coarse_voxel_size=cv,
                    use_affinity_prop=True, affinity_cfg=affinity_cfg,
                    sampling_seed=sampling_seed, action_scene_features_k=act_sc1,
                    preserve_full_origin=True, model_seed=model_seed,
                )
                sc_c = score_queries(out_c["scene_flows"][0, 1:].index_select(1, query), target, mask)
                rec = float(out_c["fg_mask"][0, mover_global_idx].float().mean().item()) if mover_global_idx.numel() else 1.0
                methods[f"stageC_{tag}"] = {
                    "mover_l2_mean_cm": sc_c["mover_l2_mean_cm"],
                    "mover_l2_final_cm": sc_c["mover_l2_final_cm"],
                    "fine_mover_recall": rec,
                }

            with applied_distilled_adapter(model, adapter_path):
                for cv in voxels:
                    tag = f"{int(round(cv * 100))}cm"
                    out_d = batched_routed_rollout(
                        model, obs, router, rf1, rfeat1, rex1, grip1,
                        budget_ratio=ratio, anchor_floor_ratio=floor_ratio,
                        anchor_voxel_m=anchor_vox, coarse_voxel_size=cv,
                        use_affinity_prop=True, affinity_cfg=affinity_cfg,
                        sampling_seed=sampling_seed, action_scene_features_k=act_sc1,
                        preserve_full_origin=True, model_seed=model_seed,
                    )
                    sc_d = score_queries(out_d["scene_flows"][0, 1:].index_select(1, query), target, mask)
                    rec = float(out_d["fg_mask"][0, mover_global_idx].float().mean().item()) if mover_global_idx.numel() else 1.0
                    methods[f"stageD_{tag}"] = {
                        "mover_l2_mean_cm": sc_d["mover_l2_mean_cm"],
                        "mover_l2_final_cm": sc_d["mover_l2_final_cm"],
                        "fine_mover_recall": rec,
                    }

            clip_rows.append({"clip_index": clip_idx + 1, "key": batch["__key__"][0], "methods": methods})
            print(
                f"Dev Clip {clip_idx + 1}/5 | Full={methods['stageA_full']['mover_l2_mean_cm']:.3f} | "
                f"C6={methods['stageC_6cm']['mover_l2_mean_cm']:.3f} -> D6={methods['stageD_6cm']['mover_l2_mean_cm']:.3f} | "
                f"C4={methods['stageC_4cm']['mover_l2_mean_cm']:.3f} -> D4={methods['stageD_4cm']['mover_l2_mean_cm']:.3f}",
                flush=True,
            )

    summary = {}
    full_mean = float(np.mean([c["methods"]["stageA_full"]["mover_l2_mean_cm"] for c in clip_rows]))
    for name in method_names:
        m_l2 = float(np.mean([c["methods"][name]["mover_l2_mean_cm"] for c in clip_rows]))
        f_l2 = float(np.mean([c["methods"][name]["mover_l2_final_cm"] for c in clip_rows]))
        rec = float(np.mean([c["methods"][name]["fine_mover_recall"] for c in clip_rows]))
        summary[name] = {
            "mover_l2_mean_cm": m_l2,
            "mover_l2_final_cm": f_l2,
            "delta_vs_full_cm": float(m_l2 - full_mean),
            "fine_mover_recall": rec,
        }
    return {"summary": summary, "clips": clip_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageD_eval.json")
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    cli = parser.parse_args()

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

    train_split = json.loads((ROOT / config["train_split_manifest"]).read_text(encoding="utf-8"))
    dev_eps = {r["episode_id"] for r in json.loads((ROOT / config["dev_split"]).read_text())["episodes"]}
    eval_eps = {r["episode_id"] for r in json.loads((ROOT / config["eval_split"]).read_text())["episodes"]}
    router_eps = set(train_split["train_episodes"]) | set(train_split["val_episodes"])
    if (router_eps & dev_eps) or (router_eps & eval_eps) or (dev_eps & eval_eps):
        raise AssertionError("Episode overlap detected between train/val, dev, and held-out eval splits!")

    expected_train_keys = {c["wds_key"] for c in train_split["train_clips"]}
    expected_val_keys = {c["wds_key"] for c in train_split["val_clips"]}

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/distill_train"
    run_dir.mkdir(parents=True, exist_ok=True)
    for resource in ("assets", "stats"):
        link = run_dir / resource
        if not link.exists():
            link.symlink_to(os.path.relpath(upstream / resource, run_dir), target_is_directory=True)
    os.chdir(run_dir)

    dcfg = config["distillation"]
    acfg = config["affinity_propagation"]
    seed = int(dcfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("high")

    from dataset_components.dataloader import build_dataloader
    from experiment.distillation import (
        DifferentiableSparseCoalesce,
        compute_self_distillation_loss,
        configure_mixedres_student,
        save_distilled_adapter,
        student_merged_rollout_train,
    )
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model
    from experiment.salience_router import AffinityConfig, load_router_checkpoint
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    model, args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    router, router_meta = load_router_checkpoint(ROOT / config["router_checkpoint"], device="cuda")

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

    use_bf16 = bool(config["use_bf16"])
    budget_ratio = float(config["foreground_budget_ratio"])
    floor_ratio = float(config["anchor_floor_ratio"])
    anchor_vox = float(config["anchor_voxel_m"])
    sampling_seed = int(config["sampling_seed"])
    model_seed = int(config["model_seed"])
    qcfg = config["query_config"]

    args.data_dirs = [str(ROOT / config["train_wds_dir"])]
    with ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))
        with initial_observation_pipeline():
            train_loader, _ = build_dataloader(args, mode="test", override_splits="train")
            val_loader, _ = build_dataloader(args, mode="test", override_splits="test")
            train_samples = _extract_distill_cache(
                model=model,
                router=router,
                loader=train_loader,
                expected_keys=expected_train_keys,
                num_candidates=int(dcfg["num_candidates_per_clip"]),
                cand_cfg=dcfg["candidate_perturbation"],
                affinity_cfg=affinity_cfg,
                acfg_dict=acfg,
                budget_ratio=budget_ratio,
                floor_ratio=floor_ratio,
                anchor_voxel_m=anchor_vox,
                sampling_seed=sampling_seed,
                use_bf16=use_bf16,
                model_seed=model_seed,
                query_cfg=qcfg,
                split_name="router_train",
                include_val_queries=False,
            )
            val_samples = _extract_distill_cache(
                model=model,
                router=router,
                loader=val_loader,
                expected_keys=expected_val_keys,
                num_candidates=1,
                cand_cfg=dcfg["candidate_perturbation"],
                affinity_cfg=affinity_cfg,
                acfg_dict=acfg,
                budget_ratio=budget_ratio,
                floor_ratio=floor_ratio,
                anchor_voxel_m=anchor_vox,
                sampling_seed=sampling_seed,
                use_bf16=use_bf16,
                model_seed=model_seed,
                query_cfg=qcfg,
                split_name="router_val",
                include_val_queries=True,
            )

    trainable_named, theta0 = configure_mixedres_student(
        model,
        adapt_shallow_cpe=bool(dcfg["adapt_shallow_cpe"]),
        adapt_head_last=bool(dcfg["adapt_head_last"]),
    )
    param_names = [n for n, _ in trainable_named]
    param_list = [p for _, p in trainable_named]
    total_backbone_params = sum(int(p.numel()) for p in model.dynamics_predictor.parameters())
    trainable_params_count = sum(int(p.numel()) for p in param_list)

    train_voxels = [float(v) for v in dcfg["coarse_voxels_train_m"]]
    init_val = _evaluate_val_distill(
        model=model,
        val_samples=val_samples,
        coarse_voxels=train_voxels,
        mover_threshold_cm=float(dcfg["mover_threshold_cm"]),
        use_bf16=use_bf16,
        model_seed=model_seed,
    )
    print(
        f"Init Student ({trainable_params_count:,}/{total_backbone_params:,} PTv3 params = "
        f"{100.0 * trainable_params_count / total_backbone_params:.2f}%) | "
        f"Val Teacher-Mover(6cm/4cm)={init_val['val_teacher_mover_l2_6cm_cm']:.3f}/"
        f"{init_val['val_teacher_mover_l2_4cm_cm']:.3f} cm | "
        f"Val GT-Mover(6cm/4cm)={init_val['val_gt_mover_l2_6cm_cm']:.3f}/"
        f"{init_val['val_gt_mover_l2_4cm_cm']:.3f} cm | score={init_val['val_composite_score_cm']:.3f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_list, lr=float(dcfg["lr"]), weight_decay=0.0)
    epochs = int(dcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(dcfg["min_lr"])
    )

    best_score = init_val["val_composite_score_cm"]
    best_epoch = 0
    best_state = {n: p.detach().cpu().clone() for n, p in trainable_named}
    best_val = dict(init_val)
    history = []

    batch_clips = int(dcfg["batch_clips"])
    rng = random.Random(seed)
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        order = list(range(len(train_samples)))
        rng.shuffle(order)

        ep_total, ep_distill, ep_gt, ep_anchor = [], [], [], []
        with DifferentiableSparseCoalesce(model):
            for mb_start in range(0, len(order), batch_clips):
                mb_indices = order[mb_start : mb_start + batch_clips]
                optimizer.zero_grad(set_to_none=True)
                mb_scale = 1.0 / len(mb_indices)
                mb_tot = mb_dist = mb_gt = mb_anc = 0.0

                for step_j, idx in enumerate(mb_indices):
                    s = train_samples[idx]
                    cv = train_voxels[(step_j + epoch) % len(train_voxels)]

                    sc0 = s["sc0"].cuda(non_blocking=True)
                    ex0 = s["ex0"].cuda(non_blocking=True)
                    sf0 = s["scene_feat0"].cuda(non_blocking=True)
                    fg = s["fg_mask_k"].cuda(non_blocking=True)
                    rf = s["robot_flows"].cuda(non_blocking=True)
                    rfeat = s["robot_features"].cuda(non_blocking=True)
                    rex = s["robot_exists"].cuda(non_blocking=True)
                    t_rel = s["teacher_rel"].cuda(non_blocking=True)
                    gt_rel0 = s["gt_rel_m0"].cuda(non_blocking=True)
                    gt_val0 = s["gt_valid0"].cuda(non_blocking=True)

                    out_s = student_merged_rollout_train(
                        model=model,
                        domain=s["domain"],
                        scene_coord0=sc0,
                        scene_exists0=ex0,
                        scene_feat0=sf0,
                        fg_mask_k=fg,
                        robot_flows_k=rf,
                        robot_features_k=rfeat,
                        robot_exists_k=rex,
                        coarse_voxel_size=float(cv),
                        preserve_full_origin=True,
                        use_bf16=use_bf16,
                        model_seed=model_seed,
                    )
                    loss, m = compute_self_distillation_loss(
                        student_rel_m=out_s["scene_relative"],
                        teacher_rel_m=t_rel,
                        scene_exists0=ex0,
                        fg_mask_k=fg,
                        trainable_named_params=trainable_named,
                        theta0_snapshot=theta0,
                        gt_rel_m0=gt_rel0,
                        gt_valid0=gt_val0,
                        mover_threshold_cm=float(dcfg["mover_threshold_cm"]),
                        mover_weight=float(dcfg["mover_weight"]),
                        fg_weight=float(dcfg["fg_weight"]),
                        huber_delta_cm=float(dcfg["huber_delta_cm"]),
                        gt_anchor_weight=float(dcfg["gt_anchor_weight"]),
                        anchor_l2_weight=float(dcfg["anchor_l2_weight"]),
                    )
                    (loss * mb_scale).backward()
                    mb_tot += m["total_loss"] * mb_scale
                    mb_dist += m["distill_loss"] * mb_scale
                    mb_gt += m["gt_loss"] * mb_scale
                    mb_anc += m["anchor_loss"] * mb_scale

                torch.nn.utils.clip_grad_norm_(param_list, float(dcfg["grad_clip"]))
                optimizer.step()
                ep_total.append(mb_tot)
                ep_distill.append(mb_dist)
                ep_gt.append(mb_gt)
                ep_anchor.append(mb_anc)

        scheduler.step()
        val_m = _evaluate_val_distill(
            model=model,
            val_samples=val_samples,
            coarse_voxels=train_voxels,
            mover_threshold_cm=float(dcfg["mover_threshold_cm"]),
            use_bf16=use_bf16,
            model_seed=model_seed,
        )
        row = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_total_loss": float(np.mean(ep_total)),
            "train_distill_loss": float(np.mean(ep_distill)),
            "train_gt_loss": float(np.mean(ep_gt)),
            "train_anchor_loss": float(np.mean(ep_anchor)),
            **val_m,
        }
        history.append(row)

        if val_m["val_composite_score_cm"] < best_score:
            best_score = val_m["val_composite_score_cm"]
            best_epoch = epoch
            best_state = {n: p.detach().cpu().clone() for n, p in trainable_named}
            best_val = dict(val_m)

        print(
            f"Epoch {epoch:02d}/{epochs} | loss={row['train_total_loss']:.4f} "
            f"(dist={row['train_distill_loss']:.4f}, anc={row['train_anchor_loss']:.4f}) | "
            f"T-Mover(6/4cm)={val_m['val_teacher_mover_l2_6cm_cm']:.3f}/{val_m['val_teacher_mover_l2_4cm_cm']:.3f} | "
            f"GT-Mover(6/4cm)={val_m['val_gt_mover_l2_6cm_cm']:.3f}/{val_m['val_gt_mover_l2_4cm_cm']:.3f} | "
            f"score={val_m['val_composite_score_cm']:.3f}",
            flush=True,
        )

    train_wall_s = time.perf_counter() - t_train_start

    # Restore best checkpoint onto model, save delta checkpoint, then restore theta0 before dev A/B
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in best_state.items():
            param_map[n].copy_(t.cuda(non_blocking=True))
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt_path = ROOT / config["distilled_adapter_checkpoint"]
    save_distilled_adapter(
        ckpt_path,
        model,
        param_names=param_names,
        metadata={
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "best_epoch": best_epoch,
            "trainable_params": trainable_params_count,
            "backbone_params": total_backbone_params,
            "best_val_metrics": best_val,
            "init_val_metrics": init_val,
        },
    )

    with torch.no_grad():
        for n, t0_val in theta0.items():
            param_map[n].copy_(t0_val.cuda(non_blocking=True))

    print("\n--- Verifying Stage C (Pretrained PTv3) vs. Stage D (Distilled PTv3) on 5 Dev Clips ---", flush=True)
    dev_results = _evaluate_dev_split(
        model=model,
        args=args,
        router=router,
        config=config,
        affinity_cfg=affinity_cfg,
        adapter_path=ckpt_path,
    )

    report = {
        "schema_version": 1,
        "status": "passed",
        "stage": "stageD_mixedres_self_distillation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "upstream_revision": revision,
        "disjointness_verified": True,
        "train_episode_count": train_split["train_episode_count"],
        "val_episode_count": train_split["val_episode_count"],
        "train_clip_count": len(train_samples),
        "val_clip_count": len(val_samples),
        "backbone_total_params": total_backbone_params,
        "student_trainable_params": trainable_params_count,
        "student_trainable_ratio": float(trainable_params_count / max(1, total_backbone_params)),
        "router_param_count": sum(int(p.numel()) for p in router.parameters()),
        "router_checkpoint_meta": router_meta,
        "adapter_checkpoint": config["distilled_adapter_checkpoint"],
        "adapter_checkpoint_bytes": ckpt_path.stat().st_size,
        "total_training_wall_s": round(train_wall_s, 2),
        "best_epoch": best_epoch,
        "init_val_metrics": init_val,
        "best_val_metrics": best_val,
        "history": history,
        "dev_verification": dev_results,
    }
    save_report(ROOT / config["dev_output_json"], report)
    print(
        f"Saved Stage D adapter ({ckpt_path.stat().st_size / 1024:.1f} KB, epoch {best_epoch}) -> "
        f"{config['distilled_adapter_checkpoint']} & {config['dev_output_json']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
