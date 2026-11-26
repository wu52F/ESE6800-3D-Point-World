#!/usr/bin/env python3
"""Stage D: Held-out 20-episode WDS conversion, single-shot final evaluation, and figures."""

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
import tarfile
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ["WANDB_MODE"] = "disabled"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_environment import CACHE_DIRS, save_report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_restored_file(path: Path, spec: dict) -> None:
    if not path.is_file() or path.stat().st_size != int(spec["size_bytes"]):
        raise ValueError(f"Missing or wrong-size restored file: {path}")
    if "sha256" in spec and sha256_file(path) != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch on {path}")


def link_confidence(source: Path, destination: Path) -> None:
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f"Conflicting confidence symlink: {destination}")
    elif destination.exists():
        if not destination.is_file() or sha256_file(destination) != sha256_file(source):
            raise ValueError(f"Conflicting confidence file: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(os.path.relpath(source, destination.parent))


def audit_wds_split(directory: Path, final_dir: Path, manifest_path: Path, manifest: dict, integrity_rows: list) -> list[dict]:
    """Audit converted WebDataset shards, sample keys, and source path records."""
    metadata = json.loads((directory / "metadata_rank0.json").read_text(encoding="utf-8"))
    if Path(metadata["config"]["manifest_file"]).resolve() != manifest_path.resolve():
        raise ValueError("WDS metadata names a different conversion manifest")
    if metadata["config"]["seed"] != manifest["seed"]:
        raise ValueError("WDS seed differs from frozen manifest")
    if metadata["config"]["train_frac"] != -1.0 or metadata["config"]["max_clips"] != -1:
        raise ValueError("Unexpected post-selection sampling in WDS metadata")

    expected_test = set(manifest["test_clip_keys"])
    expected = {"test": expected_test, "train": set(manifest["include_clip_keys"]) - expected_test}
    shards = []
    for split, keys in expected.items():
        counts = metadata[split]
        if any(counts.get(f) != len(keys) for f in ("processed_count", "global_selected_count", "worker_assigned_count")):
            raise ValueError(f"WDS {split} metadata counts disagree with frozen manifest")
        tar_paths = sorted((directory / split).glob("*.tar"))
        if not tar_paths:
            raise ValueError(f"Missing {split} WDS tar files in {directory}")
        actual_keys, seen_members = set(), set()
        for tpath in tar_paths:
            if tpath.is_symlink():
                raise ValueError(f"Unexpected tar symlink: {tpath}")
            with tarfile.open(tpath, "r:") as archive:
                for member in archive:
                    if not member.isfile() or "/" in member.name or member.name in seen_members:
                        raise ValueError(f"Invalid or duplicate WDS member: {member.name}")
                    key, sep, ext = member.name.partition(".")
                    if not sep or not ext:
                        raise ValueError(f"Invalid WDS filename: {member.name}")
                    actual_keys.add(key)
                    seen_members.add(member.name)
            rel = tpath.relative_to(directory)
            shards.append({
                "path": (final_dir / rel).relative_to(ROOT).as_posix(),
                "bytes": tpath.stat().st_size,
                "sha256": sha256_file(tpath),
            })
        if actual_keys != keys:
            raise ValueError(f"WDS {split} keys differ from frozen eval manifest")
        expected_sources = {
            str(Path(fn).resolve())
            for fn, clip in integrity_rows
            if f"{Path(fn).stem}-{clip}" in keys
        }
        src_file = directory / f"{split}_source_paths_rank0.txt"
        if set(src_file.read_text(encoding="utf-8").splitlines()) != expected_sources:
            raise ValueError(f"WDS {split} source paths disagree with integrity index")
    return sorted(shards, key=lambda x: x["path"])


def ensure_eval_wds(config: dict) -> dict:
    """Create or verify the frozen 20-episode held-out evaluation WebDataset."""
    lock = json.loads((ROOT / "configs/droid_subset.lock.json").read_text(encoding="utf-8"))
    eval_record = json.loads((ROOT / config["eval_split"]).read_text(encoding="utf-8"))
    dev_record = json.loads((ROOT / config["dev_split"]).read_text(encoding="utf-8"))
    router_split = json.loads((ROOT / config["train_split_manifest"]).read_text(encoding="utf-8"))
    manifest_path = ROOT / config["eval_conversion_manifest"]
    integrity_path = ROOT / config["eval_integrity_index"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    integrity_rows = json.loads(integrity_path.read_text(encoding="utf-8"))["valid_clips"]

    eval_eps = {r["episode_id"] for r in eval_record["episodes"]}
    dev_eps = {r["episode_id"] for r in dev_record["episodes"]}
    train_eps = set(router_split["train_episodes"]) | set(router_split["val_episodes"])
    if (eval_eps & dev_eps) or (eval_eps & train_eps):
        raise AssertionError("Held-out eval episodes overlap with dev or router train/val splits!")

    include = manifest["include_clip_keys"]
    test = manifest["test_clip_keys"]
    if len(include) != len(set(include)) or len(test) != len(set(test)) or not set(test) < set(include):
        raise ValueError("Frozen eval manifest has duplicate or invalid split keys")
    if len(test) != lock["selection"]["evaluation_episodes"] or len(include) != len(test) + 1:
        raise ValueError("Eval conversion must contain 20 test clips + 1 train scaffold")
    if set(test) != {r["wds_key"] for r in eval_record["episodes"]}:
        raise ValueError("Eval WDS keys disagree with eval_episodes.json")

    restored_root = ROOT / "data/phase2/raw/restored"
    restored_rec = json.loads((ROOT / "data/phase2/manifests/restored_members.json").read_text(encoding="utf-8"))
    if restored_rec["dataset_revision"] != lock["revision"]:
        raise ValueError("Restored members dataset revision mismatch")
    restored_specs = {item["path"]: item for item in restored_rec["members"]}
    confidence_src = restored_root / lock["confidence_member"]
    verify_restored_file(confidence_src, restored_specs[lock["confidence_member"]])

    output = ROOT / config["eval_wds_dir"]
    log_path = ROOT / config["eval_conversion_log"]
    if output.is_symlink():
        raise ValueError("Evaluation WDS directory must not be a symlink")

    if output.exists():
        if not log_path.is_file():
            raise ValueError("Existing wds_eval lacks eval_conversion.json log; refusing unverified cache")
        prev = json.loads(log_path.read_text(encoding="utf-8"))
        shards = audit_wds_split(output, output, manifest_path, manifest, integrity_rows)
        if shards != sorted(prev["shards"], key=lambda x: x["path"]):
            raise ValueError("Existing wds_eval tar hashes differ from conversion log")
        link_confidence(confidence_src, output / "test/expert_confidence-seed=42.h5")
        print(f"Verified existing 20-episode evaluation WDS -> {output}", flush=True)
    else:
        for fn, _ in integrity_rows:
            src = Path(fn)
            verify_restored_file(src, restored_specs[src.relative_to(restored_root).as_posix()])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".wds_eval-", dir=output.parent) as tmp:
            staging = Path(tmp)
            cmd = [
                sys.executable,
                str(ROOT / "PointWorld-data/convert_wds.py"),
                "--input_dir",
                str(restored_root / "droid/flows-fs-optimized"),
                "--output_dir",
                str(staging),
                "--domain",
                "droid",
                "--seed",
                str(manifest["seed"]),
                "--manifest",
                str(manifest_path),
                "--integrity_check_file",
                str(integrity_path),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
            shards = audit_wds_split(staging, output, manifest_path, manifest, integrity_rows)
            link_confidence(confidence_src, staging / "test/expert_confidence-seed=42.h5")
            if output.exists():
                raise ValueError("wds_eval appeared during conversion")
            staging.rename(output)
        print(f"Converted and verified 20-episode held-out WDS -> {output}", flush=True)

    record = {
        "schema_version": 1,
        "scope": "Held-out 20-episode evaluation WDS conversion and exact-key audit",
        "test_clips": len(test),
        "train_scaffold_clips": len(include) - len(test),
        "disjointness_verified": True,
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "integrity_index": integrity_path.relative_to(ROOT).as_posix(),
        "shards": shards,
        "confidence_link": (output / "test/expert_confidence-seed=42.h5").relative_to(ROOT).as_posix(),
    }
    save_report(log_path, record)
    return record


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
    }


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _aggregate_20ep(clips: list[dict], method_names: list[str], n_boot: int, seed: int) -> dict:
    summary = {}
    for name in method_names:
        valid_rows = [
            c["methods"][name]
            for c in clips
            if name in c["methods"] and c["methods"][name]["mover_l2_mean_cm"] is not None
        ]
        vals = [r["mover_l2_mean_cm"] for r in valid_rows]
        finals = [r["mover_l2_final_cm"] for r in valid_rows if r["mover_l2_final_cm"] is not None]
        diffs_full = [
            c["methods"][name]["mover_l2_mean_cm"] - c["methods"]["stageA_full"]["mover_l2_mean_cm"]
            for c in clips
            if c["methods"][name]["mover_l2_mean_cm"] is not None
            and c["methods"]["stageA_full"]["mover_l2_mean_cm"] is not None
        ]
        ci_lo, ci_hi = paired_bootstrap_ci(diffs_full, n_boot=n_boot, seed=seed)

        entry = {
            "eligible_episodes": len(vals),
            "mover_l2_mean_cm": float(np.mean(vals)) if vals else None,
            "mover_l2_median_cm": float(np.median(vals)) if vals else None,
            "mover_l2_std_cm": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "mover_l2_final_cm": float(np.mean(finals)) if finals else None,
            "delta_vs_full_cm": float(np.mean(diffs_full)) if diffs_full else None,
            "delta_vs_full_ci95_cm": [ci_lo, ci_hi],
            "fine_mover_recall": float(np.mean([c["methods"][name]["fine_mover_recall"] for c in clips])),
            "avg_fg_tokens": float(np.mean([c["methods"][name]["fg_tokens"] for c in clips])),
            "avg_super_tokens": float(np.mean([c["methods"][name]["super_tokens"] for c in clips])),
            "avg_scene_tokens": float(np.mean([c["methods"][name]["scene_tokens"] for c in clips])),
            "avg_unique_voxels": float(np.mean([c["methods"][name]["unique_voxels"] for c in clips])),
            "avg_attention_windows": float(np.mean([c["methods"][name]["attention_windows"] for c in clips])),
        }

        if name.startswith("stageD_distilled_merge_"):
            vox_tag = name.split("_")[-1]
            sc_name = f"stageC_router_dino_merge_{vox_tag}"
            if sc_name in method_names:
                diffs_sc = [
                    c["methods"][name]["mover_l2_mean_cm"] - c["methods"][sc_name]["mover_l2_mean_cm"]
                    for c in clips
                    if c["methods"][name]["mover_l2_mean_cm"] is not None
                    and c["methods"][sc_name]["mover_l2_mean_cm"] is not None
                ]
                s_lo, s_hi = paired_bootstrap_ci(diffs_sc, n_boot=n_boot, seed=seed + 1)
                entry["delta_vs_stageC_cm"] = float(np.mean(diffs_sc)) if diffs_sc else None
                entry["delta_vs_stageC_ci95_cm"] = [s_lo, s_hi]

        summary[name] = entry
    return summary


def generate_figures(
    summary: dict,
    dev_distill: dict | None,
    qual_npz_path: Path,
    fig_dir: Path,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    msum = summary["methods_summary"]
    scaling = summary["profiling"]["scaling"]
    r16 = next(r for r in scaling if r["k"] == 16)["modes"]

    # ------------------------------------------------------------------
    # Figure 1: 20-Episode Accuracy vs K=16 Pareto + Progressive Ablation
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    pareto_specs = [
        ("fp32_sequential_full", "fp32_seq", "Stage 0: Sequential FP32 (100%)", "#64748B", "s", 80, (-125, -18)),
        ("stageA_full", "stageA_full_batched", "Stage A: Batched BF16 (100%)", "#0F172A", "D", 80, (16, -24)),
        ("stageB_hard25_merge_6cm", "stageB_merge_6cm_batched", "Stage B: Blind Hard + 6cm Merge", "#F59E0B", "^", 95, (14, -4)),
        ("stageC_router_dino_merge_6cm", "stageC_merge_6cm_batched", "Stage C: Router + Aff + 6cm", "#2563EB", "P", 95, (14, 2)),
        ("stageD_distilled_merge_6cm", "stageD_merge_6cm_batched", "Stage D: Distilled + 6cm (Ours)", "#059669", "*", 190, (22, -8)),
        ("stageD_distilled_merge_4cm", "stageD_merge_4cm_batched", "Stage D: Distilled + 4cm (Ours)", "#047857", "*", 180, (18, 18)),
    ]

    for m_acc, m_prof, label, col, marker, size, ofs in pareto_specs:
        if m_acc not in msum or m_prof not in r16:
            continue
        acc = msum[m_acc]["mover_l2_mean_cm"]
        ms_act = r16[m_prof]["ms_per_action"]
        spd = r16[m_prof]["speedup_vs_fp32_seq"]
        ax1.scatter(ms_act, acc, c=col, marker=marker, s=size, zorder=5, edgecolors="white", linewidths=0.8, label=label)
        ax1.annotate(
            f"{label.split(':')[0]} ({spd:.1f}x, {acc:.3f}cm)",
            (ms_act, acc), textcoords="offset points", xytext=ofs,
            fontsize=7.6, fontweight="bold" if "Stage D" in label else "normal", color=col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8),
        )

    pts_y = [msum[a]["mover_l2_mean_cm"] for a, m, *_ in pareto_specs if a in msum and m in r16]
    fx = [r16["stageD_merge_4cm_batched"]["ms_per_action"], r16["stageD_merge_6cm_batched"]["ms_per_action"], r16["stageA_full_batched"]["ms_per_action"]]
    fy = [msum["stageD_distilled_merge_4cm"]["mover_l2_mean_cm"], msum["stageD_distilled_merge_6cm"]["mover_l2_mean_cm"], msum["stageA_full"]["mover_l2_mean_cm"]]
    ax1.plot(fx, fy, color="#059669", linestyle="--", linewidth=1.6, alpha=0.65, label="Mixed-Res Pareto Frontier")

    ax1.set_xscale("log")
    ax1.set_xlim(15.5, 195.0)
    ax1.set_title("20-Ep Held-Out Accuracy vs. K=16 Latency (Log Scale)")
    ax1.set_xlabel("GPU Latency per Candidate Action at K=16 (ms/action, log scale)")
    ax1.set_ylabel(r"20-Ep Held-Out Mover $\ell_2$ Mean (cm, lower is better)")
    ax1.set_ylim(
        min(pts_y) - 0.30,
        max(pts_y) + 0.45,
    )
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)

    ablation_order = [
        ("stageA_full", "Stage A\nFull (100%)", "#0F172A"),
        ("blind_uniform25_drop_nn", "Uniform\nDrop-NN", "#991B1B"),
        ("blind_hard25_drop_nn", "Hard-25%\nDrop-NN", "#DC2626"),
        ("stageB_hard25_merge_6cm", "Stage B\nBlind+6cm", "#F59E0B"),
        ("stageC_router_dino_merge_6cm", "Stage C\nRtr+6cm", "#2563EB"),
        ("stageD_distilled_merge_6cm", "Stage D\nDst+6cm", "#10B981"),
        ("stageC_router_dino_merge_4cm", "Stage C\nRtr+4cm", "#3B82F6"),
        ("stageD_distilled_merge_4cm", "Stage D\nDst+4cm", "#059669"),
        ("stageD_distilled_merge_3cm", "Stage D\nDst+3cm", "#065F46"),
    ]
    a_labels = [x[1] for x in ablation_order]
    a_cols = [x[2] for x in ablation_order]
    deltas = [msum[x[0]]["delta_vs_full_cm"] for x in ablation_order]
    means = [msum[x[0]]["mover_l2_mean_cm"] for x in ablation_order]
    ci_lo = [deltas[i] - msum[x[0]]["delta_vs_full_ci95_cm"][0] for i, x in enumerate(ablation_order)]
    ci_hi = [msum[x[0]]["delta_vs_full_ci95_cm"][1] - deltas[i] for i, x in enumerate(ablation_order)]

    xp = np.arange(len(a_labels))
    bars = ax2.bar(xp, deltas, width=0.58, color=a_cols, alpha=0.90)
    ax2.errorbar(xp, deltas, yerr=[ci_lo, ci_hi], fmt="none", ecolor="#0F172A", elinewidth=1.3, capsize=3.5)
    ax2.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.2)
    for rect, d, m in zip(bars, deltas, means):
        y_txt = max(d, 0.0) + 0.06
        ax2.text(
            rect.get_x() + rect.get_width() / 2, y_txt,
            f"{m:.3f}\n({d:+.3f})", ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color="#0F172A",
        )
    ax2.set_title(r"20-Ep Paired $\Delta$ vs. Full Cloud (cm, 95% Bootstrap CI)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(a_labels, fontsize=7.5, fontweight="bold")
    ax2.set_ylabel(r"Paired $\Delta$ Mover $\ell_2$ vs. Full Cloud (cm)")
    y_top = max(d + h for d, h in zip(deltas, ci_hi)) + 0.45
    y_bot = min(d - lo for d, lo in zip(deltas, ci_lo)) - 0.18
    ax2.set_ylim(min(-0.18, y_bot), y_top)

    fig.suptitle(
        "Held-Out 20-Episode PointWorld Progressive Evaluation (25% Fine Scene + 100% Full-Arm Robot)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p1 = fig_dir / "stageD_pareto_and_20ep_ablation.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Self-Distillation Training Dynamics + 5-Stage Breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    if dev_distill and dev_distill.get("history"):
        hist = dev_distill["history"]
        init_v = dev_distill["init_val_metrics"]
        eps = [0] + [r["epoch"] for r in hist]
        tm6 = [init_v["val_teacher_mover_l2_6cm_cm"]] + [r["val_teacher_mover_l2_6cm_cm"] for r in hist]
        tm4 = [init_v["val_teacher_mover_l2_4cm_cm"]] + [r["val_teacher_mover_l2_4cm_cm"] for r in hist]
        gm6 = [init_v["val_gt_mover_l2_6cm_cm"]] + [r["val_gt_mover_l2_6cm_cm"] for r in hist]
        gm4 = [init_v["val_gt_mover_l2_4cm_cm"]] + [r["val_gt_mover_l2_4cm_cm"] for r in hist]

        ax1.plot(eps, tm6, color="#DC2626", marker="o", linewidth=2.0, markersize=4, label="Teacher-Student Mover L2 @6cm")
        ax1.plot(eps, tm4, color="#2563EB", marker="s", linewidth=2.0, markersize=4, label="Teacher-Student Mover L2 @4cm")
        ax1_r = ax1.twinx()
        ax1_r.grid(False)
        ax1_r.plot(eps, gm6, color="#059669", linestyle="--", marker="^", markersize=3.8, linewidth=1.7, label="Unseen Val GT Mover L2 @6cm (right)")
        ax1_r.plot(eps, gm4, color="#0F766E", linestyle=":", marker="d", markersize=3.8, linewidth=1.7, label="Unseen Val GT Mover L2 @4cm (right)")

        best_ep = dev_distill["best_epoch"]
        ax1.axvline(best_ep, color="#059669", linestyle="--", alpha=0.4)
        ax1.annotate(
            f"Best Ep {best_ep}",
            (best_ep, tm6[best_ep]),
            textcoords="offset points", xytext=(8, 10),
            fontsize=8.0, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#059669", alpha=0.85),
        )
        ax1.set_title(
            f"Stage D Self-Distillation ({dev_distill['student_trainable_params']:,} / {dev_distill['backbone_total_params']:,} PTv3 Params)"
        )
        ax1.set_xlabel("Distillation Epoch (0 = Untouched Pretrained PTv3)")
        ax1.set_ylabel("Teacher-Student Mover Discrepancy (cm)")
        ax1_r.set_ylabel("Unseen Val GT Mover L2 (cm)")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, frameon=True, framealpha=0.95)
    else:
        ax1.text(0.5, 0.5, "Distillation log unavailable", ha="center", va="center", transform=ax1.transAxes)

    target_ks = [k for k in (8, 16) if any(r["k"] == k for r in scaling)] or [scaling[-1]["k"]]
    bar_labels, vis_v, kin_v, rtr_v, mrg_v, ptv3_v, spds = [], [], [], [], [], [], []
    for k_val in target_ks:
        row = next(r for r in scaling if r["k"] == k_val)["modes"]
        for mkey, short in [
            ("stageA_full_batched", f"K={k_val}\nStage A\nFull"),
            ("stageB_merge_6cm_batched", f"K={k_val}\nStage B\n6cm"),
            ("stageC_merge_6cm_batched", f"K={k_val}\nStage C\n6cm"),
            ("stageD_merge_6cm_batched", f"K={k_val}\nStage D\n6cm"),
            ("stageD_merge_4cm_batched", f"K={k_val}\nStage D\n4cm"),
        ]:
            bd = row[mkey]["breakdown_ms"]
            bar_labels.append(short)
            vis_v.append(bd["obs_vision_ms"])
            kin_v.append(bd["kinematics_ms"])
            rtr_v.append(bd.get("router_affinity_ms", 0.0))
            mrg_v.append(bd.get("merge_ms", 0.0))
            ptv3_v.append(bd["ptv3_backbone_ms"])
            spds.append(row[mkey]["speedup_vs_fp32_seq"])

    xb = np.arange(len(bar_labels))
    bw = 0.58
    b1 = np.array(vis_v)
    b2 = b1 + np.array(kin_v)
    b3 = b2 + np.array(rtr_v)
    b4 = b3 + np.array(mrg_v)
    tots = b4 + np.array(ptv3_v)

    ax2.bar(xb, vis_v, width=bw, color="#2563EB", label="Obs Vision + Graph (t=0 cached)")
    ax2.bar(xb, kin_v, width=bw, bottom=b1, color="#0D9488", label="Kinematics Delta")
    ax2.bar(xb, rtr_v, width=bw, bottom=b2, color="#EC4899", label="Router + O(1) Affinity")
    ax2.bar(xb, mrg_v, width=bw, bottom=b3, color="#8B5CF6", label="Super-Token Merge")
    ax2.bar(xb, ptv3_v, width=bw, bottom=b4, color="#D97706", label="Batched PTv3 + Head")
    for idx, (tot, spd) in enumerate(zip(tots, spds)):
        ax2.text(idx, tot + max(tots) * 0.02, f"{tot:.0f}ms\n({spd:.1f}x)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_title("5-Stage GPU Latency Breakdown & Speedup vs. FP32 Seq (0 ms Adapter Cost)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bar_labels, fontsize=7.2)
    ax2.set_ylabel("GPU Batch Latency (ms)")
    ax2.set_ylim(0, max(tots) * 1.25)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    p2 = fig_dir / "stageD_distill_and_breakdown.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Matched-View 3D Point Cloud + 10-Step Flow Comparison
    # ------------------------------------------------------------------
    figs_out = [str(p1.relative_to(ROOT)), str(p2.relative_to(ROOT))]
    if qual_npz_path.is_file():
        npz = np.load(qual_npz_path, allow_pickle=False)
        n_eps = int(npz["num_samples"])
        cols = [
            ("full", "Full Cloud (1.5 cm)"),
            ("drop", "Blind Hard-25% Drop-NN"),
            ("stageB", "Stage B Zero-Shot + 6 cm"),
            ("stageD", "Stage D Distilled + 6 cm"),
        ]
        fig3 = plt.figure(figsize=(15.4, 3.9 * n_eps), dpi=300)
        fig3.patch.set_facecolor("white")

        for ei in range(n_eps):
            sc0 = npz[f"s{ei}_sc0"]
            rgb0 = np.clip(npz[f"s{ei}_rgb0"], 0.0, 1.0)
            r0 = npz[f"s{ei}_robot0"]
            r10 = npz[f"s{ei}_robot10"]
            q0 = npz[f"s{ei}_q_start"]
            gt_q10 = npz[f"s{ei}_gt_end"]
            tag_label = str(npz[f"s{ei}_label"])

            # Subsample visual background slightly for clean SVG/PNG rendering while keeping full fg
            center = np.median(q0, axis=0) if len(q0) > 0 else np.median(sc0, axis=0)
            rad = 0.52
            in_box = np.linalg.norm(sc0 - center[None, :], axis=-1) <= rad
            idx_box = np.where(in_box)[0]
            if len(idx_box) > 3600:
                stride = len(idx_box) // 3600
                idx_box = idx_box[:: max(1, stride)]

            xlim = (center[0] - 0.42, center[0] + 0.42)
            ylim = (center[1] - 0.42, center[1] + 0.42)
            zlim = (center[2] - 0.28, center[2] + 0.40)

            for ci, (cname, ctitle) in enumerate(cols):
                ax = fig3.add_subplot(n_eps, len(cols), ei * len(cols) + ci + 1, projection="3d")
                fg_mask = npz[f"s{ei}_{cname}_fg"]
                pred_q10 = npz[f"s{ei}_{cname}_pred_end"]
                l2_cm = float(npz[f"s{ei}_{cname}_l2_cm"])
                rec_pct = 100.0 * float(npz[f"s{ei}_{cname}_recall"])

                if cname == "drop":
                    vis_idx = idx_box[fg_mask[idx_box]]
                    pts_v, cols_v = sc0[vis_idx], rgb0[vis_idx]
                    sz = 5.0
                elif cname in ("stageB", "stageD"):
                    fine_idx = idx_box[fg_mask[idx_box]]
                    bg_idx = idx_box[~fg_mask[idx_box]][::4]
                    pts_v = np.concatenate([sc0[fine_idx], sc0[bg_idx]], axis=0)
                    # Blend coarse super-token cloud lightly with slate-blue tint
                    bg_rgb = 0.55 * rgb0[bg_idx] + 0.45 * np.array([[0.38, 0.55, 0.78]])
                    cols_v = np.concatenate([rgb0[fine_idx], bg_rgb], axis=0)
                    sz = np.concatenate([np.full(len(fine_idx), 5.5), np.full(len(bg_idx), 16.0)])
                else:
                    pts_v, cols_v = sc0[idx_box], rgb0[idx_box]
                    sz = 4.5

                ax.scatter(pts_v[:, 0], pts_v[:, 1], pts_v[:, 2], c=cols_v, s=sz, alpha=0.85, depthshade=False, edgecolors="none")

                # Full-arm robot t=0 (slate) and t=10 (steel cyan)
                rb_stride = max(1, len(r0) // 180)
                ax.scatter(r0[::rb_stride, 0], r0[::rb_stride, 1], r0[::rb_stride, 2], c="#475569", s=6, alpha=0.35, depthshade=False)
                ax.scatter(r10[::rb_stride, 0], r10[::rb_stride, 1], r10[::rb_stride, 2], c="#0284C7", s=8, alpha=0.65, depthshade=False)

                # GT vs Predicted 10-step mover trajectories
                for qi in range(min(36, len(q0))):
                    ax.plot(
                        [q0[qi, 0], gt_q10[qi, 0]],
                        [q0[qi, 1], gt_q10[qi, 1]],
                        [q0[qi, 2], gt_q10[qi, 2]],
                        color="#16A34A", linewidth=1.6, alpha=0.88,
                    )
                    pcol = "#EF4444" if cname == "drop" else ("#D97706" if cname == "stageB" else "#7C3AED")
                    ax.plot(
                        [q0[qi, 0], pred_q10[qi, 0]],
                        [q0[qi, 1], pred_q10[qi, 1]],
                        [q0[qi, 2], pred_q10[qi, 2]],
                        color=pcol, linewidth=1.6, linestyle="--", alpha=0.92,
                    )

                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_zlim(*zlim)
                ax.set_box_aspect((1.0, 1.0, 0.8))
                ax.view_init(elev=27, azim=-58)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])
                if ei == 0:
                    ax.set_title(f"{ctitle}\nMover L2={l2_cm:.2f}cm | Rec={rec_pct:.0f}%", fontsize=9.2, fontweight="bold")
                else:
                    ax.set_title(f"Mover L2={l2_cm:.2f}cm | Rec={rec_pct:.0f}%", fontsize=9.0, fontweight="bold")
                if ci == 0:
                    ax.text2D(-0.08, 0.5, tag_label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9.2, fontweight="bold", color="#0F172A")

        fig3.suptitle(
            "3D Qualitative Flow Comparison: GT Trajectory (Green Solid) vs. Predicted (Dashed) & Full-Arm Robot (Cyan)",
            fontsize=11.8, fontweight="bold", y=0.99,
        )
        fig3.tight_layout()
        p3 = fig_dir / "stageD_qualitative_3d_flows.png"
        fig3.savefig(p3, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig3)
        figs_out.append(str(p3.relative_to(ROOT)))

    return figs_out


def run_eval(cli) -> int:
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

    conversion_record = ensure_eval_wds(config)

    sys.path[:0] = [str(ROOT), str(upstream)]
    run_dir = ROOT / "outputs/phase4/final_eval"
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
    from experiment.distillation import applied_distilled_adapter
    from experiment.evaluate import query_targets, score_queries
    from experiment.factorized_inference import (
        batched_action_rollout,
        build_candidate_action_batch,
        compute_per_step_dist2robot,
        encode_observation_once,
    )
    from experiment.instrumentation import GeometryRecorder
    from experiment.point_budget_allocator import compute_min_dist_to_robot_chunked
    from experiment.pointworld_adapter import initial_observation_pipeline, load_model, model_inputs
    from experiment.query_points import select_query_indices
    from experiment.salience_router import AffinityConfig, batched_routed_rollout, load_router_checkpoint
    from experiment.sparse_coalesce import DeterministicSparseConvolution
    from experiment.token_merger import batched_merged_rollout

    model, args, _ = load_model(ROOT)
    for p in model.parameters():
        p.requires_grad_(False)
    args.data_dirs = [str(ROOT / config["eval_wds_dir"])]

    router, _ = load_router_checkpoint(ROOT / config["router_checkpoint"], device="cuda")
    adapter_path = ROOT / config["distilled_adapter_checkpoint"]
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing Stage D adapter checkpoint: {adapter_path}")

    acfg = config["affinity_propagation"]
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

    eval_episodes = json.loads((ROOT / config["eval_split"]).read_text(encoding="utf-8"))["episodes"]
    expected = {ep["wds_key"]: ep["episode_id"] for ep in eval_episodes}

    helper = ConfidenceHelper(args, "cuda", {"droid": args.data_dirs[0]}, [], None, model)
    files = helper.open_conf_files("test", "r")
    if files.get("droid") is None:
        raise ValueError("Released expert confidence file is required for held-out evaluation")

    eval_batches = []
    try:
        with initial_observation_pipeline():
            loader, _ = build_dataloader(args, mode="test", override_splits="test")
            for cpu_batch in loader:
                key = cpu_batch["__key__"][0]
                if key not in expected:
                    raise ValueError(f"Unexpected held-out eval clip: {key}")
                batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
                helper.inject_confidence_mask(batch, files)
                eval_batches.append(batch)
    finally:
        helper.close_conf_files(files)

    if len(eval_batches) != len(expected):
        raise RuntimeError(f"Expected {len(expected)} held-out episodes, loaded {len(eval_batches)}")

    qcfg = config["query_config"]
    ratio = float(config["foreground_budget_ratio"])
    floor_ratio = float(config["anchor_floor_ratio"])
    anchor_vox = float(config["anchor_voxel_m"])
    sampling_seed = int(config["sampling_seed"])
    use_bf16 = bool(config["use_bf16"])
    model_seed = int(config["model_seed"])

    method_specs = [
        ("fp32_sequential_full", {"kind": "fp32_seq"}),
        ("stageA_full", {"kind": "stageA"}),
        ("blind_uniform25_drop_nn", {"kind": "stageB", "selector": "uniform", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("blind_hard25_drop_nn", {"kind": "stageB", "selector": "action_hard", "coarse": None, "drop_unpool": "nearest", "origin_lock": False}),
        ("stageB_hard25_merge_6cm", {"kind": "stageB", "selector": "action_hard", "coarse": 0.06, "drop_unpool": "zero", "origin_lock": True}),
        ("stageB_hard25_merge_4cm", {"kind": "stageB", "selector": "action_hard", "coarse": 0.04, "drop_unpool": "zero", "origin_lock": True}),
        ("stageC_router_dino_merge_6cm", {"kind": "stageC", "coarse": 0.06, "distill": False}),
        ("stageC_router_dino_merge_4cm", {"kind": "stageC", "coarse": 0.04, "distill": False}),
        ("stageC_router_dino_merge_3cm", {"kind": "stageC", "coarse": 0.03, "distill": False}),
        ("stageD_distilled_merge_6cm", {"kind": "stageC", "coarse": 0.06, "distill": True}),
        ("stageD_distilled_merge_4cm", {"kind": "stageC", "coarse": 0.04, "distill": True}),
        ("stageD_distilled_merge_3cm", {"kind": "stageC", "coarse": 0.03, "distill": True}),
    ]

    clip_records = []
    qual_candidates = []

    def _run_method_once(sp_cur, batch, inp1, obs, rf1, rfeat1, rex1, grip1, act_sc1, Ns):
        if sp_cur["kind"] == "fp32_seq":
            torch.manual_seed(model_seed)
            out_fp = model(inp1, training=False)
            return {
                "scene_flows": out_fp["scene_flows"],
                "fg_mask": torch.ones((1, Ns), dtype=torch.bool, device="cuda"),
                "merge_stats": {"fg_tokens": float(Ns), "super_tokens": 0.0, "scene_tokens": float(Ns)},
            }
        if sp_cur["kind"] == "stageA":
            out_a = batched_action_rollout(
                model, obs, rf1, rfeat1, rex1, grip1,
                action_scene_features_k=act_sc1, align_per_candidate_grid=True, model_seed=model_seed,
            )
            out_a["fg_mask"] = torch.ones((1, Ns), dtype=torch.bool, device="cuda")
            out_a["merge_stats"] = {"fg_tokens": float(Ns), "super_tokens": 0.0, "scene_tokens": float(Ns)}
            return out_a
        if sp_cur["kind"] == "stageB":
            return batched_merged_rollout(
                model, obs, rf1, rfeat1, rex1, grip1,
                selector=sp_cur["selector"], budget_ratio=ratio,
                coarse_voxel_size=sp_cur["coarse"], sampling_seed=sampling_seed,
                action_scene_features_k=act_sc1, preserve_full_origin=sp_cur["origin_lock"],
                drop_unpool=sp_cur["drop_unpool"], model_seed=model_seed,
            )
        return batched_routed_rollout(
            model, obs, router, rf1, rfeat1, rex1, grip1,
            budget_ratio=ratio, anchor_floor_ratio=floor_ratio,
            anchor_voxel_m=anchor_vox, coarse_voxel_size=sp_cur["coarse"],
            use_affinity_prop=True, affinity_cfg=affinity_cfg,
            sampling_seed=sampling_seed, action_scene_features_k=act_sc1,
            preserve_full_origin=True, model_seed=model_seed,
        )

    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for clip_idx, batch in enumerate(eval_batches):
            key = batch["__key__"][0]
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
            mover_unique = mask.any(dim=0)
            mover_global_idx = query[mover_unique]
            mover_dists_cm = distances[mover_global_idx] * 100.0
            mover_median_cm = float(mover_dists_cm.median()) if mover_dists_cm.numel() else 0.0

            clip_methods = {}
            qual_cache = {}
            for distill_flag in (False, True):
                ctx = applied_distilled_adapter(model, adapter_path) if distill_flag else nullcontext()
                with ctx:
                    for name, sp in method_specs:
                        if bool(sp.get("distill", False)) != distill_flag:
                            continue
                        out = _run_method_once(sp, batch, inp1, obs, rf1, rfeat1, rex1, grip1, act_sc1, Ns)
                        sc = score_queries(out["scene_flows"][0, 1:].index_select(1, query), target, mask)
                        recall = float(out["fg_mask"][0, mover_global_idx].float().mean().item()) if mover_global_idx.numel() else 1.0
                        ms = out["merge_stats"]

                        with GeometryRecorder(model) as rec:
                            _run_method_once(sp, batch, inp1, obs, rf1, rfeat1, rex1, grip1, act_sc1, Ns)
                        st = rec.stats

                        clip_methods[name] = {
                            "mover_l2_mean_cm": sc["mover_l2_mean_cm"],
                            "mover_l2_final_cm": sc["mover_l2_final_cm"],
                            "eligible_unique_queries": sc["eligible_unique_queries"],
                            "fine_mover_recall": recall,
                            "fg_tokens": ms["fg_tokens"],
                            "super_tokens": ms["super_tokens"],
                            "scene_tokens": ms["scene_tokens"],
                            "unique_voxels": int(st["input_unique_voxels"]),
                            "attention_windows": int(sum(a["windows"] for a in st["attention"])),
                        }
                        if name in ("stageA_full", "blind_hard25_drop_nn", "stageB_hard25_merge_6cm", "stageD_distilled_merge_6cm"):
                            q_pred_end = out["scene_flows"][0, -1, mover_global_idx].detach().cpu().numpy() if mover_global_idx.numel() else np.zeros((0, 3))
                            qual_cache[name] = {
                                "fg": out["fg_mask"][0].detach().cpu().numpy().astype(bool),
                                "pred_end": q_pred_end,
                                "l2_cm": sc["mover_l2_mean_cm"] if sc["mover_l2_mean_cm"] is not None else 0.0,
                                "recall": recall,
                            }

            if int(mask.any(dim=0).sum()) >= 12:
                rgb_raw = batch["scene_features"][0, 0, :, 3:6].detach().cpu().numpy()
                if rgb_raw.max() > 1.5:
                    rgb_raw = rgb_raw / 255.0
                gt_end = target[-1, mover_unique].detach().cpu().numpy()
                q_start = x0[mover_global_idx].detach().cpu().numpy()
                rex = batch["robot_exists"][0].bool()
                r0_pts = robot[0, rex[0]].detach().cpu().numpy()
                r10_pts = robot[-1, rex[-1]].detach().cpu().numpy()
                qual_candidates.append({
                    "clip_idx": clip_idx + 1,
                    "mover_median_dist_cm": mover_median_cm,
                    "n_movers": len(q_start),
                    "d6_gain_vs_drop": (clip_methods["blind_hard25_drop_nn"]["mover_l2_mean_cm"] or 0.0)
                    - (clip_methods["stageD_distilled_merge_6cm"]["mover_l2_mean_cm"] or 0.0),
                    "sc0": x0.detach().cpu().numpy(),
                    "rgb0": rgb_raw.astype(np.float32),
                    "robot0": r0_pts.astype(np.float32),
                    "robot10": r10_pts.astype(np.float32),
                    "q_start": q_start.astype(np.float32),
                    "gt_end": gt_end.astype(np.float32),
                    "methods": qual_cache,
                })

            clip_records.append({
                "clip_index": clip_idx + 1,
                "key": key,
                "episode_id": expected[key],
                "scene_points": Ns,
                "robot_points_per_action": int(robot.shape[0] * robot.shape[1]),
                "mover_median_dist_cm": mover_median_cm,
                "methods": clip_methods,
            })
            f_v = clip_methods["stageA_full"]["mover_l2_mean_cm"]
            b6_v = clip_methods["stageB_hard25_merge_6cm"]["mover_l2_mean_cm"]
            c6_v = clip_methods["stageC_router_dino_merge_6cm"]["mover_l2_mean_cm"]
            d6_v = clip_methods["stageD_distilled_merge_6cm"]["mover_l2_mean_cm"]
            d4_v = clip_methods["stageD_distilled_merge_4cm"]["mover_l2_mean_cm"]
            print(
                f"Eval {clip_idx + 1:02d}/20 (med={mover_median_cm:5.1f}cm) | "
                f"Full={f_v if f_v is not None else -1:.3f} | "
                f"B6={b6_v if b6_v is not None else -1:.3f} | "
                f"C6={c6_v if c6_v is not None else -1:.3f} | "
                f"D6={d6_v if d6_v is not None else -1:.3f} | "
                f"D4={d4_v if d4_v is not None else -1:.3f}",
                flush=True,
            )

    bcfg = config["benchmark"]
    methods_summary = _aggregate_20ep(
        clip_records,
        [n for n, _ in method_specs],
        n_boot=int(bcfg["bootstrap_samples"]),
        seed=int(bcfg["bootstrap_seed"]),
    )

    # Save 2 informative held-out qualitative episodes (near clear gain + distant >= 25cm)
    qual_npz_path = ROOT / config["qualitative_samples_npz"]
    qual_npz_path.parent.mkdir(parents=True, exist_ok=True)
    if qual_candidates:
        near_pool = [c for c in qual_candidates if c["mover_median_dist_cm"] < 20.0] or qual_candidates
        near_cand = max(near_pool, key=lambda c: c["d6_gain_vs_drop"])
        far_pool = [c for c in qual_candidates if 20.0 <= c["mover_median_dist_cm"] <= 100.0 and c["clip_idx"] != near_cand["clip_idx"]]
        if far_pool:
            far_cand = max(
                far_pool,
                key=lambda c: (c["methods"]["stageB_hard25_merge_6cm"]["l2_cm"] - c["methods"]["stageD_distilled_merge_6cm"]["l2_cm"]),
            )
        else:
            rest = [c for c in qual_candidates if c["clip_idx"] != near_cand["clip_idx"]]
            far_cand = max(rest, key=lambda c: c["mover_median_dist_cm"]) if rest else near_cand
        chosen = [
            (f"Eval Ep {near_cand['clip_idx']}\n(Near/Mid {near_cand['mover_median_dist_cm']:.0f}cm)", near_cand),
            (f"Eval Ep {far_cand['clip_idx']}\n(Distant {far_cand['mover_median_dist_cm']:.0f}cm)", far_cand),
        ]
        npz_dict = {"num_samples": np.array(len(chosen))}
        map_keys = {
            "full": "stageA_full",
            "drop": "blind_hard25_drop_nn",
            "stageB": "stageB_hard25_merge_6cm",
            "stageD": "stageD_distilled_merge_6cm",
        }
        for ei, (lbl, item) in enumerate(chosen):
            npz_dict[f"s{ei}_label"] = np.array(lbl)
            npz_dict[f"s{ei}_sc0"] = item["sc0"]
            npz_dict[f"s{ei}_rgb0"] = item["rgb0"]
            npz_dict[f"s{ei}_robot0"] = item["robot0"]
            npz_dict[f"s{ei}_robot10"] = item["robot10"]
            npz_dict[f"s{ei}_q_start"] = item["q_start"]
            npz_dict[f"s{ei}_gt_end"] = item["gt_end"]
            for ck, mk in map_keys.items():
                npz_dict[f"s{ei}_{ck}_fg"] = item["methods"][mk]["fg"]
                npz_dict[f"s{ei}_{ck}_pred_end"] = item["methods"][mk]["pred_end"]
                npz_dict[f"s{ei}_{ck}_l2_cm"] = np.array(item["methods"][mk]["l2_cm"])
                npz_dict[f"s{ei}_{ck}_recall"] = np.array(item["methods"][mk]["recall"])
        np.savez_compressed(qual_npz_path, **npz_dict)

    # ------------------------------------------------------------------
    # Multi-Action K-Scaling & 5-Stage Breakdown (GeometryRecorder OFF)
    # ------------------------------------------------------------------
    prof_idx = int(bcfg["profile_clip_index"])
    pbatch = eval_batches[prof_idx]
    px0 = pbatch["scene_flows"][0, 0]
    pNs = len(px0)
    pinp1 = model_inputs(pbatch, torch.arange(pNs, device="cuda"))
    p_robot_tokens = int(pinp1["robot_flows"].shape[1] * pinp1["robot_flows"].shape[2])
    warmup = int(bcfg["warmup_iters"])
    repeats = int(bcfg["timed_iters"])
    pert = bcfg["candidate_perturbation"]

    scaling_rows = []
    with torch.inference_mode(), ExitStack() as stack:
        if config["coalesce_sparse"]:
            stack.enter_context(DeterministicSparseConvolution(model))

        for k_val in bcfg["k_candidates_list"]:
            k_int = int(k_val)
            torch.cuda.empty_cache()
            cands = build_candidate_action_batch(
                pinp1,
                num_candidates=k_int,
                seed=int(pert["seed"]) + 100 + k_int,
                max_yaw_deg=float(pert["max_yaw_deg"]),
                translation_scale_range=tuple(pert["translation_scale_range"]),
                gripper_toggle_prob=float(pert["gripper_toggle_prob"]),
            )
            rf_k, rfeat_k, rex_k, g_k = (
                cands["robot_flows"], cands["robot_features"], cands["robot_exists"], cands["gripper_open"]
            )

            def _run_fp32_seq():
                outs = []
                for k in range(k_int):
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

            fp32_stats = cuda_time_ms(_run_fp32_seq, warmup=max(2, warmup // 2), repeats=min(12, repeats))
            modes_dict = {
                "fp32_seq": {
                    **fp32_stats,
                    "ms_per_action": float(fp32_stats["median_ms"] / k_int),
                    "actions_per_sec": float(1000.0 * k_int / fp32_stats["median_ms"]),
                    "speedup_vs_fp32_seq": 1.0,
                }
            }

            def _bench_mode(mkey: str):
                cache_r = mkey.startswith("stageC_") or mkey.startswith("stageD_")

                def _run():
                    obs_p = encode_observation_once(
                        model,
                        pinp1,
                        use_bf16=use_bf16,
                        cache_router_features=cache_r,
                        affinity_cfg=acfg if cache_r else None,
                        anchor_voxel_m=anchor_vox,
                    )
                    if mkey == "stageA_full_batched":
                        return batched_action_rollout(
                            model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                            align_per_candidate_grid=True, model_seed=model_seed,
                        )
                    if mkey == "stageB_merge_6cm_batched":
                        return batched_merged_rollout(
                            model, obs_p, rf_k, rfeat_k, rex_k, g_k,
                            selector="action_hard", budget_ratio=ratio,
                            coarse_voxel_size=0.06, sampling_seed=sampling_seed,
                            preserve_full_origin=True, drop_unpool="zero", model_seed=model_seed,
                        )
                    cv = 0.06 if "6cm" in mkey else 0.04
                    return batched_routed_rollout(
                        model, obs_p, router, rf_k, rfeat_k, rex_k, g_k,
                        budget_ratio=ratio, anchor_floor_ratio=floor_ratio, anchor_voxel_m=anchor_vox,
                        coarse_voxel_size=cv, use_affinity_prop=True, affinity_cfg=affinity_cfg,
                        sampling_seed=sampling_seed, preserve_full_origin=True, model_seed=model_seed,
                    )

                def _breakdown():
                    obs_l, kin_l, rtr_l, mrg_l, ptv3_l = [], [], [], [], []
                    mstats = {"fg_tokens": float(pNs), "super_tokens": 0.0, "scene_tokens": float(pNs)}
                    for it in range(warmup + repeats):
                        torch.cuda.synchronize()
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        obs_tmp = encode_observation_once(
                            model, pinp1, use_bf16=use_bf16, cache_router_features=cache_r,
                            affinity_cfg=acfg if cache_r else None, anchor_voxel_m=anchor_vox,
                        )
                        e1.record()
                        if mkey == "stageA_full_batched":
                            out_tmp = batched_action_rollout(
                                model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                                align_per_candidate_grid=True, model_seed=model_seed, return_stage_events=True,
                            )
                            es, ef, ee = out_tmp["_events"]
                            torch.cuda.synchronize()
                            if it >= warmup:
                                obs_l.append(e0.elapsed_time(e1))
                                kin_l.append(es.elapsed_time(ef))
                                rtr_l.append(0.0)
                                mrg_l.append(0.0)
                                ptv3_l.append(ef.elapsed_time(ee))
                        elif mkey == "stageB_merge_6cm_batched":
                            out_tmp = batched_merged_rollout(
                                model, obs_tmp, rf_k, rfeat_k, rex_k, g_k,
                                selector="action_hard", budget_ratio=ratio, coarse_voxel_size=0.06,
                                sampling_seed=sampling_seed, preserve_full_origin=True,
                                drop_unpool="zero", model_seed=model_seed, return_stage_events=True,
                            )
                            es, ef, em, ee = out_tmp["_events"]
                            torch.cuda.synchronize()
                            if it >= warmup:
                                obs_l.append(e0.elapsed_time(e1))
                                kin_l.append(es.elapsed_time(ef))
                                rtr_l.append(0.0)
                                mrg_l.append(ef.elapsed_time(em))
                                ptv3_l.append(em.elapsed_time(ee))
                            mstats = out_tmp["merge_stats"]
                        else:
                            cv = 0.06 if "6cm" in mkey else 0.04
                            out_tmp = batched_routed_rollout(
                                model, obs_tmp, router, rf_k, rfeat_k, rex_k, g_k,
                                budget_ratio=ratio, anchor_floor_ratio=floor_ratio, anchor_voxel_m=anchor_vox,
                                coarse_voxel_size=cv, use_affinity_prop=True, affinity_cfg=affinity_cfg,
                                sampling_seed=sampling_seed, preserve_full_origin=True, model_seed=model_seed,
                                return_stage_events=True,
                            )
                            es, ef, er, in_ef, in_em, in_ee = out_tmp["_routed_events"]
                            torch.cuda.synchronize()
                            if it >= warmup:
                                obs_l.append(e0.elapsed_time(e1))
                                kin_l.append(es.elapsed_time(ef))
                                rtr_l.append(ef.elapsed_time(er))
                                mrg_l.append(in_ef.elapsed_time(in_em))
                                ptv3_l.append(in_em.elapsed_time(in_ee))
                            mstats = out_tmp["merge_stats"]
                    return {
                        "obs_vision_ms": float(np.median(obs_l)),
                        "kinematics_ms": float(np.median(kin_l)),
                        "router_affinity_ms": float(np.median(rtr_l)),
                        "merge_ms": float(np.median(mrg_l)),
                        "ptv3_backbone_ms": float(np.median(ptv3_l)),
                    }, mstats

                ctx = applied_distilled_adapter(model, adapter_path) if mkey.startswith("stageD_") else nullcontext()
                with ctx:
                    stats = cuda_time_ms(_run, warmup=warmup, repeats=repeats)
                    bd, mstats = _breakdown()
                med = stats["median_ms"]
                return {
                    **stats,
                    "ms_per_action": float(med / k_int),
                    "actions_per_sec": float(1000.0 * k_int / med),
                    "speedup_vs_fp32_seq": float(fp32_stats["median_ms"] / med),
                    "scene_tokens_avg": mstats["scene_tokens"],
                    "breakdown_ms": bd,
                }

            for mkey in (
                "stageA_full_batched",
                "stageB_merge_6cm_batched",
                "stageC_merge_6cm_batched",
                "stageD_merge_6cm_batched",
                "stageD_merge_4cm_batched",
            ):
                modes_dict[mkey] = _bench_mode(mkey)

            scaling_rows.append({"k": k_int, "modes": modes_dict})
            print(
                f"Eval Profile K={k_int:2d} | FP32_seq={modes_dict['fp32_seq']['median_ms']:6.1f}ms | "
                f"StageA={modes_dict['stageA_full_batched']['median_ms']:5.1f}ms ({modes_dict['stageA_full_batched']['speedup_vs_fp32_seq']:.2f}x) | "
                f"StageD6={modes_dict['stageD_merge_6cm_batched']['median_ms']:5.1f}ms ({modes_dict['stageD_merge_6cm_batched']['speedup_vs_fp32_seq']:.2f}x) | "
                f"StageD4={modes_dict['stageD_merge_4cm_batched']['median_ms']:5.1f}ms ({modes_dict['stageD_merge_4cm_batched']['speedup_vs_fp32_seq']:.2f}x)",
                flush=True,
            )

    dev_path = ROOT / config["dev_output_json"]
    dev_distill = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.is_file() else None

    summary = {
        "schema_version": 1,
        "status": "passed",
        "stage": "stageD_heldout_20ep_final_eval",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "upstream_revision": revision,
        "eval_conversion": conversion_record,
        "configuration": config,
        "methods_summary": methods_summary,
        "clips": clip_records,
        "profiling": {
            "clip_key": pbatch["__key__"][0],
            "clip_index": prof_idx + 1,
            "scene_points": pNs,
            "robot_points_per_action": p_robot_tokens,
            "warmup_iters": warmup,
            "timed_iters": repeats,
            "scaling": scaling_rows,
        },
    }
    figs = generate_figures(summary, dev_distill, qual_npz_path, ROOT / config["figures_dir"])
    summary["figures"] = figs
    save_report(ROOT / config["final_output_json"], summary)
    print(f"Saved Stage D 20-ep held-out final eval -> {ROOT / config['final_output_json']}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stageD_eval.json")
    parser.add_argument("--plots-only", action="store_true")
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    args_cli = parser.parse_args()
    if args_cli.plots_only:
        cfg = json.loads((ROOT / args_cli.config).read_text(encoding="utf-8"))
        summary_data = json.loads((ROOT / cfg["final_output_json"]).read_text(encoding="utf-8"))
        dev_p = ROOT / cfg["dev_output_json"]
        dev_d = json.loads(dev_p.read_text(encoding="utf-8")) if dev_p.is_file() else None
        out_figs = generate_figures(summary_data, dev_d, ROOT / cfg["qualitative_samples_npz"], ROOT / cfg["figures_dir"])
        print("Regenerated figures:", out_figs)
        raise SystemExit(0)
    raise SystemExit(run_eval(args_cli))
