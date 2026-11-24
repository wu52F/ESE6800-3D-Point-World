#!/usr/bin/env python3
"""Validate and benchmark Stage A (observation-action factorization + BF16 + K-batching)."""

import argparse
from contextlib import ExitStack, nullcontext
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


def generate_figures(summary: dict, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    scaling = summary["profiling"]["scaling"]
    ks = [row["k"] for row in scaling]

    modes = [
        ("fp32_seq", "Original Sequential (FP32)", "#64748B", "--", "o"),
        ("bf16_seq", "Sequential (BF16)", "#94A3B8", ":", "s"),
        ("bf16_vis_cache_seq", r"Visual Cache Only ($O(1)$ Vis, $B=1$)", "#2563EB", "-.", "^"),
        ("stageA_bf16_batched", r"Stage A: Visual Cache + $K$-Batching (BF16)", "#059669", "-", "D"),
    ]

    # ------------------------------------------------------------------
    # Figure 1: Latency Scaling & Throughput / Speedup
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    for key, label, color, ls, mk in modes:
        per_act = [row["modes"][key]["ms_per_action"] for row in scaling]
        ax1.plot(ks, per_act, color=color, linestyle=ls, marker=mk, linewidth=2.2, markersize=6.5, label=label)
        for row, x, y in zip(scaling, ks, per_act):
            if x == 1 and key in ("bf16_seq", "bf16_vis_cache_seq"):
                continue
            if x == 1 and key == "fp32_seq":
                offset = (14, -14)
            elif x == 1 and key == "stageA_bf16_batched":
                offset = (14, 9)
            elif key in ("fp32_seq", "bf16_seq"):
                other_key = "bf16_seq" if key == "fp32_seq" else "fp32_seq"
                other_y = row["modes"][other_key]["ms_per_action"]
                offset = (0, 9) if y >= other_y else (0, -14)
            elif key == "bf16_vis_cache_seq":
                offset = (0, -14)
            else:
                offset = (0, -14)
            ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=offset,
                         ha="center", fontsize=8.0, color=color, fontweight="bold")

    ax1.set_title("Amortized Latency per Candidate Action")
    ax1.set_xlabel(r"Candidate Action Trajectories $K$")
    ax1.set_ylabel(r"Latency per Action ($\mathrm{ms / action}$)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0, max(row["modes"]["fp32_seq"]["ms_per_action"] for row in scaling) * 1.42)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, framealpha=0.96, ncol=1)

    for key, label, color, ls, mk in modes[1:]:
        speedups = [row["modes"][key]["speedup_vs_fp32_seq"] for row in scaling]
        ax2.plot(ks, speedups, color=color, linestyle=ls, marker=mk, linewidth=2.2, markersize=6.5, label=label)
        for x, y in zip(ks, speedups):
            if x == 1 and key != "stageA_bf16_batched":
                continue
            offset = (12, -13) if x == 1 else ((0, 8) if key != "bf16_seq" else (0, -13))
            ax2.annotate(rf"${y:.2f}\times$", (x, y), textcoords="offset points", xytext=offset,
                         ha="center", fontsize=8.2, color=color, fontweight="bold")

    ax2.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.3, label=r"FP32 Sequential Baseline ($1.0\times$)")
    ax2.set_title(r"End-to-End Speedup over Sequential FP32")
    ax2.set_xlabel(r"Candidate Action Trajectories $K$")
    ax2.set_ylabel(r"Speedup Factor ($\times$)")
    ax2.set_xticks(ks)
    ax2.set_ylim(0, max(row["modes"]["stageA_bf16_batched"]["speedup_vs_fp32_seq"] for row in scaling) * 1.32)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.96)

    clip_pts = summary["profiling"]["scene_points"]
    rob_pts = summary["profiling"]["robot_points_per_action"]
    fig.suptitle(
        rf"Stage A Scaling on RTX 5090 (Clip 2: $M_0={clip_pts:,}$ Scene Pts + ${rob_pts:,}$ Full-Arm Robot Pts/Action)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p1 = fig_dir / "stageA_latency_scaling.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Stage Breakdown at K=8,16 & 5-Clip Accuracy Equivalence
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Stacked breakdown for K=8 and K=16
    target_ks = [k for k in (8, 16) if k in ks]
    if not target_ks:
        target_ks = [ks[-1]]

    bar_labels = []
    vis_vals, kin_vals, ptv3_vals = [], [], []
    for k_val in target_ks:
        row = next(r for r in scaling if r["k"] == k_val)
        for mkey, short in [
            ("fp32_seq", f"K={k_val}\nFP32 Seq"),
            ("bf16_vis_cache_seq", f"K={k_val}\nVisCache B=1"),
            ("stageA_bf16_batched", f"K={k_val}\nStage A Batch"),
        ]:
            bd = row["modes"][mkey]["breakdown_ms"]
            bar_labels.append(short)
            vis_vals.append(bd["obs_vision_ms"])
            kin_vals.append(bd["kinematics_ms"])
            ptv3_vals.append(bd["ptv3_backbone_ms"])

    x_pos = np.arange(len(bar_labels))
    w = 0.56
    ax1.bar(x_pos, vis_vals, width=w, color="#2563EB", label=r"2D Vision + 3D Proj ($O(1)$ in Stage A)")
    ax1.bar(x_pos, kin_vals, width=w, bottom=vis_vals, color="#0D9488", label="Per-Action Kinematics Delta")
    bottom2 = np.array(vis_vals) + np.array(kin_vals)
    ax1.bar(x_pos, ptv3_vals, width=w, bottom=bottom2, color="#D97706", label="PTv3 + Coalesced SparseConv Backbone")

    totals = bottom2 + np.array(ptv3_vals)
    for idx, tot in enumerate(totals):
        ax1.text(idx, tot + max(totals) * 0.02, f"{tot:.0f} ms", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#0F172A")

    ax1.set_title("Stage-Wise Latency Breakdown (Multi-Action Rollout)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bar_labels, fontsize=8.3)
    ax1.set_ylabel("Total Wall / GPU Time (ms)")
    ax1.set_ylim(0, max(totals) * 1.16)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.95)

    # Right: Paired 5-clip accuracy equivalence (Eager FP32 vs Stage A BF16)
    clips_acc = summary["equivalence"]["clips"]
    labels_c = [f"Clip {i+1}" for i in range(len(clips_acc))] + ["5-Clip Mean"]
    eager_vals = [c["eager_fp32_mover_l2_mean_cm"] for c in clips_acc] + [
        summary["equivalence"]["summary"]["eager_fp32_mover_l2_mean_cm"]
    ]
    stagea_vals = [c["stageA_bf16_mover_l2_mean_cm"] for c in clips_acc] + [
        summary["equivalence"]["summary"]["stageA_bf16_mover_l2_mean_cm"]
    ]

    xc = np.arange(len(labels_c))
    bw = 0.36
    ax2.bar(xc - bw / 2, eager_vals, width=bw, color="#64748B", label="Eager FP32 Baseline")
    ax2.bar(xc + bw / 2, stagea_vals, width=bw, color="#059669", label=r"Stage A Factorized Batched (BF16, $K=4$)")
    for i, (ve, vs) in enumerate(zip(eager_vals, stagea_vals)):
        ax2.text(i - bw / 2, ve + 0.12, f"{ve:.2f}", ha="center", va="bottom", fontsize=7.6, color="#475569")
        ax2.text(i + bw / 2, vs + 0.12, f"{vs:.2f}", ha="center", va="bottom", fontsize=7.6, color="#065F46", fontweight="bold")

    max_fp32_diff = summary["equivalence"]["summary"]["fp32_max_abs_coord_diff_m"]
    ax2.set_title(
        rf"Lossless Prediction Quality (FP32 Max $\Delta={max_fp32_diff:.2e}\,\mathrm{{m}}$)"
    )
    ax2.set_xticks(xc)
    ax2.set_xticklabels(labels_c, fontsize=8.8)
    ax2.set_ylabel(r"Shared-Query Mover $\ell_2$ Mean Error ($\mathrm{cm}$)")
    ax2.set_ylim(0, max(max(eager_vals), max(stagea_vals)) * 1.18)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.95)

    fig.tight_layout()
    p2 = fig_dir / "stageA_breakdown_and_equivalence.png"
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
        raise RuntimeError("CUDA unavailable; run Stage A evaluation on a GPU-enabled terminal")

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/profiling/stageA_dev"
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
        compute_per_step_dist2robot,
        encode_observation_once,
    )
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model, model_inputs
    from experiment.query_points import select_query_indices
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    model, args, contract = load_model(ROOT)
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

    if len(dev_batches) != len(expected):
        raise RuntimeError(f"Expected {len(expected)} dev clips, loaded {len(dev_batches)}")

    # ------------------------------------------------------------------
    # Part 1: 5-Clip Numerical Equivalence & Shared-Query Accuracy
    # ------------------------------------------------------------------
    k_eq = int(config["equivalence_check_k"])
    pert = config["candidate_perturbation"]
    qcfg = config["query_config"]
    clip_records = []

    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for clip_idx, batch in enumerate(dev_batches):
            key = batch["__key__"][0]
            x0, robot = batch["scene_flows"][0, 0], batch["robot_flows"][0]
            Ns = len(x0)
            inp1 = model_inputs(batch, torch.arange(Ns, device="cuda"))

            distances = compute_min_dist_to_robot_chunked(x0, robot, qcfg["distance_chunk_size"])
            query = select_query_indices(
                distances,
                count=qcfg["count"],
                near_count=qcfg["near_count"],
                near_radius=qcfg["near_radius_m"],
                seed=qcfg["query_seed"],
            )
            target, mask = query_targets(batch, query)

            cands = build_candidate_action_batch(
                inp1,
                num_candidates=k_eq,
                seed=pert["seed"] + clip_idx,
                max_yaw_deg=pert["max_yaw_deg"],
                translation_scale_range=tuple(pert["translation_scale_range"]),
                gripper_toggle_prob=pert["gripper_toggle_prob"],
            )

            # 1) Sequential Eager FP32 across all K candidates
            eager_preds = []
            for k in range(k_eq):
                inp_k = dict(inp1)
                inp_k["robot_flows"] = cands["robot_flows"][k : k + 1]
                inp_k["robot_features"] = cands["robot_features"][k : k + 1]
                inp_k["robot_exists"] = cands["robot_exists"][k : k + 1]
                inp_k["scene_features"] = cands["scene_features_full"][k : k + 1]
                torch.manual_seed(int(config["model_seed"]))
                eager_preds.append(model(inp_k, training=False)["scene_flows"].clone())
            eager_all = torch.cat(eager_preds, dim=0)  # (K, 11, Ns, 3)

            # 2) Stage A Batched FP32 (exact algebraic match)
            obs_fp32 = encode_observation_once(model, inp1, use_bf16=False)
            stage_fp32 = batched_action_rollout(
                model,
                obs_fp32,
                cands["robot_flows"],
                cands["robot_features"],
                cands["robot_exists"],
                cands["gripper_open"],
                align_per_candidate_grid=bool(config["align_per_candidate_grid"]),
                model_seed=int(config["model_seed"]),
            )["scene_flows"]

            fp32_diff = (stage_fp32 - eager_all).abs()
            fp32_max_diff = float(fp32_diff.max())
            fp32_mean_diff = float(fp32_diff.mean())
            fp32_p99_diff = float(fp32_diff.flatten().kthvalue(max(1, int(0.99 * fp32_diff.numel()))).values)
            if fp32_max_diff > float(config["tolerances"]["fp32_max_abs_diff_m"]):
                raise AssertionError(
                    f"Clip {clip_idx + 1} FP32 batched max diff {fp32_max_diff:.6f} m exceeded tolerance"
                )
            if fp32_mean_diff > float(config["tolerances"]["fp32_mean_abs_diff_m"]):
                raise AssertionError(
                    f"Clip {clip_idx + 1} FP32 batched mean diff {fp32_mean_diff:.6f} m exceeded tolerance"
                )

            # 3) Stage A Batched BF16
            obs_bf16 = encode_observation_once(model, inp1, use_bf16=bool(config["use_bf16"]))
            stage_bf16 = batched_action_rollout(
                model,
                obs_bf16,
                cands["robot_flows"],
                cands["robot_features"],
                cands["robot_exists"],
                cands["gripper_open"],
                align_per_candidate_grid=bool(config["align_per_candidate_grid"]),
                model_seed=int(config["model_seed"]),
            )["scene_flows"]

            bf16_max_diff = float((stage_bf16 - eager_all).abs().max())
            eager_score = score_queries(eager_all[0, 1:].index_select(1, query), target, mask)
            bf16_score = score_queries(stage_bf16[0, 1:].index_select(1, query), target, mask)

            clip_records.append({
                "clip_index": clip_idx + 1,
                "key": key,
                "episode_id": expected[key],
                "scene_points": Ns,
                "robot_points_per_action": int(robot.shape[0] * robot.shape[1]),
                "fp32_max_abs_coord_diff_m": fp32_max_diff,
                "fp32_p99_abs_coord_diff_m": fp32_p99_diff,
                "fp32_mean_abs_coord_diff_m": fp32_mean_diff,
                "bf16_max_abs_coord_diff_m": bf16_max_diff,
                "eager_fp32_mover_l2_mean_cm": eager_score["mover_l2_mean_cm"],
                "eager_fp32_mover_l2_final_cm": eager_score["mover_l2_final_cm"],
                "stageA_bf16_mover_l2_mean_cm": bf16_score["mover_l2_mean_cm"],
                "stageA_bf16_mover_l2_final_cm": bf16_score["mover_l2_final_cm"],
                "eligible_unique_queries": eager_score["eligible_unique_queries"],
            })
            print(
                f"Equivalence Clip {clip_idx + 1}/5: FP32 mean={fp32_mean_diff:.2e} m (p99={fp32_p99_diff:.2e}, max={fp32_max_diff:.2e}) | "
                f"Eager={eager_score['mover_l2_mean_cm']:.3f} cm vs StageA-BF16={bf16_score['mover_l2_mean_cm']:.3f} cm",
                flush=True,
            )

    eager_mean = float(np.mean([c["eager_fp32_mover_l2_mean_cm"] for c in clip_records]))
    stagea_mean = float(np.mean([c["stageA_bf16_mover_l2_mean_cm"] for c in clip_records]))
    eager_final = float(np.mean([c["eager_fp32_mover_l2_final_cm"] for c in clip_records]))
    stagea_final = float(np.mean([c["stageA_bf16_mover_l2_final_cm"] for c in clip_records]))
    if abs(stagea_mean - eager_mean) > float(config["tolerances"]["bf16_mover_l2_delta_tol_cm"]):
        raise AssertionError(f"BF16 mover L2 delta {abs(stagea_mean - eager_mean):.4f} cm exceeded tolerance")

    # ------------------------------------------------------------------
    # Part 2: Multi-Action Profiling on Profile Clip (GeometryRecorder OFF)
    # ------------------------------------------------------------------
    prof_idx = int(config["profile_clip_index"])
    pbatch = dev_batches[prof_idx]
    px0 = pbatch["scene_flows"][0, 0]
    pNs = len(px0)
    pinp1 = model_inputs(pbatch, torch.arange(pNs, device="cuda"))
    p_robot_tokens = int(pinp1["robot_flows"].shape[1] * pinp1["robot_flows"].shape[2])
    warmup = int(config["warmup_iters"])
    repeats = int(config["timed_iters"])

    scaling_rows = []
    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for k_val in config["k_candidates_list"]:
            torch.cuda.empty_cache()
            cands = build_candidate_action_batch(
                pinp1,
                num_candidates=int(k_val),
                seed=pert["seed"] + 100 + int(k_val),
                max_yaw_deg=pert["max_yaw_deg"],
                translation_scale_range=tuple(pert["translation_scale_range"]),
                gripper_toggle_prob=pert["gripper_toggle_prob"],
            )
            rf_k = cands["robot_flows"]
            rfeat_k = cands["robot_features"]
            rex_k = cands["robot_exists"]
            g_k = cands["gripper_open"]

            def _make_seq_runner(use_bf16: bool):
                ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
                def _run():
                    with ctx:
                        outs = []
                        for k in range(int(k_val)):
                            d = compute_per_step_dist2robot(px0, rf_k[k : k + 1])
                            sf = pinp1["scene_features"].clone()
                            sf[0, 0, :, 9:20] = g_k[k].unsqueeze(0).expand(pNs, -1)
                            sf[0, 0, :, 20:31] = d[0]
                            inp_k = dict(pinp1)
                            inp_k["scene_features"] = sf
                            inp_k["robot_flows"] = rf_k[k : k + 1]
                            inp_k["robot_features"] = rfeat_k[k : k + 1]
                            inp_k["robot_exists"] = rex_k[k : k + 1]
                            outs.append(model(inp_k, training=False)["scene_flows"])
                        return outs
                return _run

            def _run_vis_cache_seq():
                obs = encode_observation_once(model, pinp1, use_bf16=True)
                outs = []
                for k in range(int(k_val)):
                    outs.append(
                        batched_action_rollout(
                            model,
                            obs,
                            rf_k[k : k + 1],
                            rfeat_k[k : k + 1],
                            rex_k[k : k + 1],
                            g_k[k : k + 1],
                            align_per_candidate_grid=bool(config["align_per_candidate_grid"]),
                            model_seed=int(config["model_seed"]),
                        )["scene_flows"]
                    )
                return outs

            def _run_stageA_batched():
                obs = encode_observation_once(model, pinp1, use_bf16=bool(config["use_bf16"]))
                return batched_action_rollout(
                    model,
                    obs,
                    rf_k,
                    rfeat_k,
                    rex_k,
                    g_k,
                    align_per_candidate_grid=bool(config["align_per_candidate_grid"]),
                    model_seed=int(config["model_seed"]),
                )["scene_flows"]

            t_fp32_seq = cuda_time_ms(_make_seq_runner(False), warmup=warmup, repeats=repeats)
            t_bf16_seq = cuda_time_ms(_make_seq_runner(True), warmup=warmup, repeats=repeats)
            t_vis_seq = cuda_time_ms(_run_vis_cache_seq, warmup=warmup, repeats=repeats)
            t_stageA = cuda_time_ms(_run_stageA_batched, warmup=warmup, repeats=repeats)

            # Separate breakdown measurement for clean stacked bar reporting
            bd_stageA = {"obs_vision_ms": [], "kinematics_ms": [], "ptv3_backbone_ms": []}
            for _ in range(warmup + repeats):
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                obs_tmp = encode_observation_once(model, pinp1, use_bf16=bool(config["use_bf16"]))
                e1.record()
                out_tmp = batched_action_rollout(
                    model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                    align_per_candidate_grid=bool(config["align_per_candidate_grid"]),
                    model_seed=int(config["model_seed"]),
                    return_stage_events=True,
                )
                es, ef, ee = out_tmp["_events"]
                torch.cuda.synchronize()
                if _ >= warmup:
                    bd_stageA["obs_vision_ms"].append(e0.elapsed_time(e1))
                    bd_stageA["kinematics_ms"].append(es.elapsed_time(ef))
                    bd_stageA["ptv3_backbone_ms"].append(ef.elapsed_time(ee))

            # Measure single-pass vision encode (fp32/bf16) + kinematics for seq baselines
            if hasattr(model, "_current_domain_indices"):
                delattr(model, "_current_domain_indices")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t_one_vis_bf16 = cuda_time_ms(lambda: model.encode_scene_features(pinp1), warmup=3, repeats=15)["median_ms"]
            t_one_vis_fp32 = cuda_time_ms(lambda: model.encode_scene_features(pinp1), warmup=3, repeats=15)["median_ms"]
            t_one_kin_k1 = cuda_time_ms(lambda: compute_per_step_dist2robot(px0, rf_k[:1]), warmup=3, repeats=15)["median_ms"]

            obs_med = float(np.median(bd_stageA["obs_vision_ms"]))
            kin_med = float(np.median(bd_stageA["kinematics_ms"]))
            ptv3_med = float(np.median(bd_stageA["ptv3_backbone_ms"]))

            base_med = t_fp32_seq["median_ms"]
            mode_dict = {}
            for mkey, stats, bd in [
                (
                    "fp32_seq",
                    t_fp32_seq,
                    {
                        "obs_vision_ms": float(k_val * t_one_vis_fp32),
                        "kinematics_ms": float(k_val * t_one_kin_k1),
                        "ptv3_backbone_ms": max(0.0, stats_val := t_fp32_seq["median_ms"] - k_val * (t_one_vis_fp32 + t_one_kin_k1)),
                    },
                ),
                (
                    "bf16_seq",
                    t_bf16_seq,
                    {
                        "obs_vision_ms": float(k_val * t_one_vis_bf16),
                        "kinematics_ms": float(k_val * t_one_kin_k1),
                        "ptv3_backbone_ms": max(0.0, t_bf16_seq["median_ms"] - k_val * (t_one_vis_bf16 + t_one_kin_k1)),
                    },
                ),
                (
                    "bf16_vis_cache_seq",
                    t_vis_seq,
                    {
                        "obs_vision_ms": obs_med,
                        "kinematics_ms": float(k_val * t_one_kin_k1),
                        "ptv3_backbone_ms": max(0.0, t_vis_seq["median_ms"] - obs_med - k_val * t_one_kin_k1),
                    },
                ),
                (
                    "stageA_bf16_batched",
                    t_stageA,
                    {
                        "obs_vision_ms": obs_med,
                        "kinematics_ms": kin_med,
                        "ptv3_backbone_ms": ptv3_med,
                    },
                ),
            ]:
                med = stats["median_ms"]
                mode_dict[mkey] = {
                    **stats,
                    "ms_per_action": float(med / int(k_val)),
                    "actions_per_sec": float(1000.0 * int(k_val) / med),
                    "speedup_vs_fp32_seq": float(base_med / med),
                    "breakdown_ms": bd,
                }

            scaling_rows.append({"k": int(k_val), "modes": mode_dict})
            print(
                f"Profile K={k_val:2d} | FP32-Seq={base_med:7.1f} ms | BF16-Seq={t_bf16_seq['median_ms']:7.1f} ms | "
                f"VisCache-B1={t_vis_seq['median_ms']:6.1f} ms | StageA-Batch={t_stageA['median_ms']:6.1f} ms "
                f"({base_med / t_stageA['median_ms']:.2f}x, {t_stageA['median_ms']/int(k_val):.1f} ms/act)",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "status": "passed",
        "stage": "stageA_system_factorization",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "upstream_revision": revision,
        "configuration": config,
        "config_sha256": sha256(config_path),
        "module_sha256": sha256(ROOT / "experiment/factorized_inference.py"),
        "runner_sha256": sha256(Path(__file__)),
        "equivalence": {
            "k_candidates": k_eq,
            "clips": clip_records,
            "summary": {
                "fp32_max_abs_coord_diff_m": float(max(c["fp32_max_abs_coord_diff_m"] for c in clip_records)),
                "fp32_p99_abs_coord_diff_m": float(max(c["fp32_p99_abs_coord_diff_m"] for c in clip_records)),
                "fp32_mean_abs_coord_diff_m": float(np.mean([c["fp32_mean_abs_coord_diff_m"] for c in clip_records])),
                "bf16_max_abs_coord_diff_m": float(max(c["bf16_max_abs_coord_diff_m"] for c in clip_records)),
                "eager_fp32_mover_l2_mean_cm": eager_mean,
                "stageA_bf16_mover_l2_mean_cm": stagea_mean,
                "eager_fp32_mover_l2_final_cm": eager_final,
                "stageA_bf16_mover_l2_final_cm": stagea_final,
                "mover_l2_mean_delta_cm": float(stagea_mean - eager_mean),
            },
        },
        "profiling": {
            "clip_key": pbatch["__key__"][0],
            "clip_index": prof_idx + 1,
            "scene_points": pNs,
            "robot_points_per_action": p_robot_tokens,
            "warmup_iters": warmup,
            "timed_iters": repeats,
            "geometry_recorder_enabled": False,
            "scaling": scaling_rows,
        },
    }

    figures = generate_figures(summary, ROOT / "results/figures")
    summary["figures"] = figures

    save_report(run_dir / "stageA_run.json", summary)
    save_report(ROOT / "results/stageA/factorization_dev.json", summary)
    print(f"Saved Stage A results: {ROOT / 'results/stageA/factorization_dev.json'}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageA_dev.json")
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    raise SystemExit(run(parser.parse_args()))
