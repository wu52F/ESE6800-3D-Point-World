#!/usr/bin/env python3
"""Run Stage A multi-chunk (10-40 steps) evaluation and generate diagnostic figures."""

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

from experiment.multichunk_advection import evaluate_chain_stageA


def _load_wds_test_batches(root: Path, wds_dir: Path, expected_count: int, model, args) -> dict[str, dict]:
    from dataset_components.dataloader import build_dataloader
    from evaluation.annotation import ConfidenceHelper
    from experiment.pointworld_adapter import initial_observation_pipeline

    args.data_dirs = [str(wds_dir.resolve())]
    helper = ConfidenceHelper(args, "cuda", {"droid": str(wds_dir.resolve())}, [], None, model)
    files = helper.open_conf_files("test", "r")
    batches = {}
    try:
        with torch.inference_mode(), initial_observation_pipeline():
            dl, _ = build_dataloader(args, mode="test")
            for idx, batch in enumerate(dl):
                if idx >= expected_count:
                    break
                helper.inject_confidence_mask(batch, files)
                key = str(batch["__key__"][0])
                batches[key] = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    finally:
        helper.close_conf_files(files)
    return batches


def _bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": 1}
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": mean, "ci_low": float(lo), "ci_high": float(hi), "n": int(arr.size)}


def _to_cuda(batch: dict) -> dict:
    return {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _aggregate_chain_results(
    model,
    chains: list[dict],
    batches_by_key: dict[str, dict],
    match_radius_m: float,
    active_thresh_m: float,
    num_chunks: int,
) -> tuple[dict, list[dict]]:
    modes = [
        "zero_motion",
        "truncated_hold_10",
        "zero_shot_stale_raw_features",
        "zero_shot_kinematic_advection",
        "semi_oracle_gt_coord_advection",
        "oracle_fresh_camera_upper_bound",
    ]
    horizons = [10 * (m + 1) for m in range(num_chunks)]
    per_chain = []
    agg = {mode: {str(H): {"l2": [], "full_ch": [], "ws_ch": []} for H in horizons} for mode in modes}
    cos1_ep, cos3_ep = [], []
    cos_per_boundary = defaultdict(lambda: {"cos1": [], "cos3": []})
    lab_30_vals = defaultdict(lambda: {"kin": [], "ora": []})

    for row in chains:
        keys = row["wds_keys"][:num_chunks]
        if any(k not in batches_by_key for k in keys):
            raise KeyError(f"Missing WDS keys for episode {row['episode_id']}: {keys}")
        chunk_batches = [_to_cuda(batches_by_key[k]) for k in keys]
        res = evaluate_chain_stageA(
            model,
            chunk_batches,
            match_radius_m=match_radius_m,
            active_mover_threshold_m=active_thresh_m,
            use_bf16=True,
        )
        per_chain.append({"episode_id": row["episode_id"], "lab": row["lab"], "starts": row["starts"][:num_chunks], **res})
        for mode in modes:
            for H in horizons:
                m_h = res["metrics_by_mode"][mode][str(H)]
                if m_h["stitched_mover_l2_cm"] is not None:
                    agg[mode][str(H)]["l2"].append(m_h["stitched_mover_l2_cm"])
                if m_h["full_chamfer_cm"] is not None:
                    agg[mode][str(H)]["full_ch"].append(m_h["full_chamfer_cm"])
                if m_h["workspace_chamfer_cm"] is not None:
                    agg[mode][str(H)]["ws_ch"].append(m_h["workspace_chamfer_cm"])
        va = res["velocity_audit"]
        if va["cos1_mean"] is not None:
            cos1_ep.append(va["cos1_mean"])
        if va["cos3_mean"] is not None:
            cos3_ep.append(va["cos3_mean"])
        for b_key, b_val in va["per_boundary"].items():
            if b_val["cos1_mean"] is not None:
                cos_per_boundary[b_key]["cos1"].append(b_val["cos1_mean"])
            if b_val["cos3_mean"] is not None:
                cos_per_boundary[b_key]["cos3"].append(b_val["cos3_mean"])
        if 30 in horizons:
            k30 = res["metrics_by_mode"]["zero_shot_kinematic_advection"]["30"]["stitched_mover_l2_cm"]
            o30 = res["metrics_by_mode"]["oracle_fresh_camera_upper_bound"]["30"]["stitched_mover_l2_cm"]
            if k30 is not None and o30 is not None:
                lab_30_vals[row["lab"]]["kin"].append(k30)
                lab_30_vals[row["lab"]]["ora"].append(o30)

    summary = {mode: {} for mode in modes}
    for mode in modes:
        for H in horizons:
            hs = str(H)
            summary[mode][hs] = {
                "stitched_mover_l2_cm": _bootstrap_ci(agg[mode][hs]["l2"]),
                "full_chamfer_cm": _bootstrap_ci(agg[mode][hs]["full_ch"]),
                "workspace_chamfer_cm": _bootstrap_ci(agg[mode][hs]["ws_ch"]),
            }

    vel_summary = {
        "cos1": _bootstrap_ci(cos1_ep),
        "cos3": _bootstrap_ci(cos3_ep),
        "episode_cos1_values": cos1_ep,
        "episode_cos3_values": cos3_ep,
        "per_boundary": {
            k: {"cos1": _bootstrap_ci(v["cos1"]), "cos3": _bootstrap_ci(v["cos3"])}
            for k, v in sorted(cos_per_boundary.items(), key=lambda kv: int(kv[0]))
        },
    }
    lab_summary = {
        lab: {
            "count": len(vals["kin"]),
            "kinematic_advection_30_cm": float(np.mean(vals["kin"])),
            "oracle_fresh_cam_30_cm": float(np.mean(vals["ora"])),
        }
        for lab, vals in sorted(lab_30_vals.items())
    }
    return {
        "num_chains": len(chains),
        "summary": summary,
        "velocity_audit": vel_summary,
        "lab_breakdown_30": lab_summary,
    }, per_chain


def _build_horizon_table(summary: dict, horizons: list[int]) -> list[list[str]]:
    labels = [
        ("zero_motion", "Zero-Motion Baseline"),
        ("truncated_hold_10", "Stop-at-Step-10 Hold"),
        ("zero_shot_stale_raw_features", "Zero-Shot Stale Features AR"),
        ("zero_shot_kinematic_advection", "Zero-Shot Kinematic Advection AR"),
        ("semi_oracle_gt_coord_advection", "GT-Coords + t=0 DINO Diagnostic*"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk Fresh-Camera Reset Ref*"),
    ]
    rows = []
    for key, label in labels:
        row = [label]
        for H in horizons:
            val = summary[key][str(H)]["stitched_mover_l2_cm"]["mean"]
            ch = summary[key][str(H)]["workspace_chamfer_cm"]["mean"]
            if val is None:
                row.append("--")
            elif key in ("semi_oracle_gt_coord_advection", "oracle_fresh_camera_upper_bound") and H > 10:
                row.append(f"{val:.2f} cm* ({ch:.2f})")
            else:
                row.append(f"{val:.2f} cm ({ch:.2f})")
        rows.append(row)
    return rows


def _plot_figures(diag: dict, out_fig1: Path, out_fig2: Path) -> None:
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5})
    summary = diag["primary_eval"]["summary"]
    horizons = [10, 20, 30, 40]
    hs = [str(h) for h in horizons]

    # Figure 1: Horizon Drift Curves (Mover L2 & Workspace Chamfer)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    styles = [
        ("zero_motion", "Zero-Motion ($\\hat{X}_H = X_0$)", "#94A3B8", "--", "s"),
        ("truncated_hold_10", "Stop-at-Step-10 Hold ($\\hat{X}_{10}$)", "#F59E0B", "-.", "^"),
        ("zero_shot_stale_raw_features", "Zero-Shot Stale-Feature AR", "#EA580C", "-", "D"),
        ("zero_shot_kinematic_advection", "Zero-Shot Kinematic Advection AR", "#DC2626", "-", "o"),
        ("oracle_fresh_camera_upper_bound", "1-Chunk Fresh-Camera Reset Ref*", "#0F766E", ":", "*"),
    ]

    for ax, metric_key, ylabel, title in [
        (axes[0], "stitched_mover_l2_cm", "Active Mover $L_2$ Error (cm)", "A. Open-Loop Drift Across 1–4 Chunks (32 Unseen Multi-Lab Episodes)"),
        (axes[1], "workspace_chamfer_cm", "Workspace Corridor 3D Chamfer Distance (cm)", "B. Correspondence-Free 3D Workspace Chamfer (0.25 m Corridor)"),
    ]:
        for mode, label, color, ls, marker in styles:
            means = [summary[mode][h][metric_key]["mean"] for h in hs]
            los = [means[i] - summary[mode][hs[i]][metric_key]["ci_low"] for i in range(4)]
            his = [summary[mode][hs[i]][metric_key]["ci_high"] - means[i] for i in range(4)]
            ax.errorbar(
                horizons,
                means,
                yerr=[los, his],
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.5,
                linewidth=2.1,
                capsize=3.5,
                alpha=0.95,
            )
            if mode in ("zero_shot_kinematic_advection", "oracle_fresh_camera_upper_bound", "zero_motion"):
                y_off = 3 if mode != "oracle_fresh_camera_upper_bound" else -5
                ax.annotate(
                    f"{means[-1]:.2f}",
                    (horizons[-1], means[-1]),
                    textcoords="offset points",
                    xytext=(8, y_off),
                    ha="left",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color=color,
                )
        ax.set_xlim(7.0, 45.5)
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"{h} steps\n({h//10} chunk{'s' if h>10 else ''})" for h in horizons])
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)
    out_fig1.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_fig1, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # Figure 2: Quasi-Static Velocity Cosine Audit & Visual Advection Isolation (Vertical 2x1, Large Fonts)
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 8.2), dpi=300)
    va = diag["primary_eval"]["velocity_audit"]
    c1 = np.asarray(va["episode_cos1_values"], dtype=np.float64)
    c3 = np.asarray(va["episode_cos3_values"], dtype=np.float64)

    ax = axes[0]
    bins = np.linspace(-0.85, 0.85, 16)
    ax.hist(c1, bins=bins, alpha=0.55, color="#2563EB", edgecolor="#1E40AF", label=f"1-Step Vel $v_{{10m}}$ (mean={c1.mean():.3f})")
    ax.hist(c3, bins=bins, alpha=0.50, color="#DC2626", edgecolor="#991B1B", label=f"3-Step Vel $\\bar{{v}}_{{10m}}$ (mean={c3.mean():.3f})")
    ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.6, label="Orthogonal Boundary ($\\cos = 0$)")
    ax.axvline(c3.mean(), color="#991B1B", linestyle="-", linewidth=2.0)
    ax.set_xlabel("Episode Mean Cosine $\\cos(\\mathbf{v}_{10m},\\, \\Delta \\mathbf{X}^{\\mathrm{GT}}_{10m\\to 10(m+1)})$", fontsize=13.5)
    ax.set_ylabel("Number of Test Episodes", fontsize=13.5)
    ax.set_ylim(0.0, 12.2)
    ax.set_title("A. Quasi-Static Manipulation: Velocity Reverses", fontsize=14.5, fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=12.5)
    ax.legend(loc="upper right", fontsize=11.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    hs_24 = ["20", "30", "40"]
    x = np.arange(len(hs_24))
    w = 0.25
    ora_vals = [summary["oracle_fresh_camera_upper_bound"][h]["workspace_chamfer_cm"]["mean"] for h in hs_24]
    semi_vals = [summary["semi_oracle_gt_coord_advection"][h]["workspace_chamfer_cm"]["mean"] for h in hs_24]
    kin_vals = [summary["zero_shot_kinematic_advection"][h]["workspace_chamfer_cm"]["mean"] for h in hs_24]

    b1 = ax2.bar(x - w, ora_vals, width=w, color="#0F766E", label="1-Chunk Fresh-Camera Reset Ref*")
    b2 = ax2.bar(x, semi_vals, width=w, color="#0284C7", label="GT-Coords + $t=0$ DINO Diagnostic*")
    b3 = ax2.bar(x + w, kin_vals, width=w, color="#DC2626", label="Open-Loop Zero-Shot Kinematic AR")
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=12.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Step {h} (Chunk {int(h)//10})" for h in hs_24], fontsize=12.5)
    ax2.set_ylim(0.0, max(kin_vals) * 1.25)
    ax2.set_ylabel("Workspace 3D Chamfer (cm)", fontsize=13.5)
    ax2.set_title("B. Visual-Advection Loss vs. Compounding Drift", fontsize=14.5, fontweight="bold", pad=10)
    ax2.tick_params(axis="y", labelsize=12.5)
    ax2.legend(loc="upper left", fontsize=11.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(h_pad=1.6)
    fig.savefig(out_fig2, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stageA_multichunk.json")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from saved multichunk_diagnosis.json.")
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config if not cli.config.is_absolute() else cli.config).read_text(encoding="utf-8"))
    eval_path = ROOT / cfg["output_summary"]
    fig1 = ROOT / "results/figures/stageA_horizon_drift_curves.png"
    fig2 = ROOT / "results/figures/stageA_quasistatic_and_error_decomp.png"
    if cli.plot_only:
        eval_out = json.loads(eval_path.read_text(encoding="utf-8"))
        _plot_figures(eval_out, fig1, fig2)
        print(f"Replotted {fig1}, {fig2}")
        return 0
    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))

    os.chdir(ROOT / "PointWorld")
    from experiment.pointworld_adapter import load_model
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    model, pw_args, _ = load_model(ROOT)

    with DeterministicSparseConvolution(model):
        dev_wds = ROOT / "data/phase2/processed/wds_multichunk_dev"
        dev_manifest = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text(encoding="utf-8"))
        dev_batches = _load_wds_test_batches(ROOT, dev_wds, len(dev_manifest["test_clip_keys"]), model, pw_args)
        dev_summary, dev_per_chain = _aggregate_chain_results(
            model,
            splits["multichunk_dev_chains"],
            dev_batches,
            match_radius_m=cfg["stitch_match_radius_m"],
            active_thresh_m=cfg["active_mover_threshold_m"],
            num_chunks=4,
        )

        eval_wds = ROOT / "data/phase2/processed/wds_multichunk_eval"
        eval_manifest = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
        eval_batches = _load_wds_test_batches(ROOT, eval_wds, len(eval_manifest["test_clip_keys"]), model, pw_args)
        eval_summary, eval_per_chain = _aggregate_chain_results(
            model,
            splits["multichunk_eval_chains"],
            eval_batches,
            match_radius_m=cfg["stitch_match_radius_m"],
            active_thresh_m=cfg["active_mover_threshold_m"],
            num_chunks=4,
        )
        strict3_summary, _ = _aggregate_chain_results(
            model,
            splits["strict_official_3chunk_chains"],
            eval_batches,
            match_radius_m=cfg["stitch_match_radius_m"],
            active_thresh_m=cfg["active_mover_threshold_m"],
            num_chunks=3,
        )
        strict4_summary, _ = _aggregate_chain_results(
            model,
            splits["strict_official_4chunk_chains"],
            eval_batches,
            match_radius_m=cfg["stitch_match_radius_m"],
            active_thresh_m=cfg["active_mover_threshold_m"],
            num_chunks=4,
        )

    dev_out = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "horizon_table": _build_horizon_table(dev_summary["summary"], [10, 20, 30, 40]),
        **dev_summary,
        "per_chain": dev_per_chain,
    }
    dev_path = ROOT / "results/stageA/multichunk_dev.json"
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    dev_path.write_text(json.dumps(dev_out, indent=2) + "\n", encoding="utf-8")

    eval_out = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"],
        "config": cfg,
        "horizon_table": _build_horizon_table(eval_summary["summary"], [10, 20, 30, 40]),
        "primary_eval": eval_summary,
        "strict_official_3chunk": strict3_summary,
        "strict_official_4chunk": strict4_summary,
        "per_chain": eval_per_chain,
    }
    eval_path = ROOT / cfg["output_summary"]
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")

    fig1 = ROOT / "results/figures/stageA_horizon_drift_curves.png"
    fig2 = ROOT / "results/figures/stageA_quasistatic_and_error_decomp.png"
    _plot_figures(eval_out, fig1, fig2)

    print("=== Stage A Primary 32-Episode Held-Out Multi-Chunk Evaluation ===")
    for row in eval_out["horizon_table"]:
        print("  ", " | ".join(row))
    va = eval_summary["velocity_audit"]
    print(f"Boundary Velocity Cosine -> 1-step={va['cos1']['mean']:+.3f} | 3-step={va['cos3']['mean']:+.3f}")
    print(f"Saved {eval_path}, {fig1}, {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
