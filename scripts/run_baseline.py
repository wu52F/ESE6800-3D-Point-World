#!/usr/bin/env python3
"""Run PointWorld evaluation on a development WDS subset with safe viewer shutdown."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from check_environment import CACHE_DIRS, save_report


ROOT = Path(__file__).resolve().parents[1]
METRIC = "full_eval/test/filtered_l2_moved/mean"
META = "full_eval/test/_meta/"


def sha256_small(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if args.batches < 1 or args.timeout < 1:
        raise ValueError("--batches and --timeout must be positive")
    if not 1 <= args.viewer_port <= 65535:
        raise ValueError("--viewer-port must be between 1 and 65535")
    if args.visualize and not sys.stdin.isatty():
        raise ValueError("--visualize requires a real terminal stdin for the upstream viewer prompt")
    name = args.run_name or datetime.now(timezone.utc).strftime("dev_smoke_%Y%m%dT%H%M%S_%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("--run-name must be 1-80 letters, digits, underscores, or hyphens")
    directory = ROOT / "outputs/phase2/baseline" / name
    data = args.data_dir.resolve()
    upstream_lock = json.loads((ROOT / "configs/upstream.lock.json").read_text())
    weights_lock = json.loads((ROOT / "configs/checkpoints.lock.json").read_text())
    upstream = ROOT / upstream_lock["model"]["path"]
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != upstream_lock["model"]["revision"]:
        raise ValueError("PointWorld checkout differs from the pinned revision")
    if subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--"]).returncode:
        raise ValueError("Upstream tracked files differ from the pinned revision")
    metadata = sorted(data.glob("metadata_rank*.json"))
    available = sum(json.loads(path.read_text())["test"]["processed_count"] for path in metadata)
    shards = sorted(path for path in (data / "test").glob("*.tar")
                    if "test" in path.name and path.stat().st_size >= 1048576)
    confidence = data / "test/expert_confidence-seed=42.h5"
    if not shards or available < args.batches or not confidence.is_file():
        raise ValueError("Need test shards, sufficient processed_count metadata, and released confidence annotations")
    checkpoint_records = {}
    for key in ("pointworld", "dinov3"):
        spec = weights_lock[key]
        path = ROOT / spec["local_directory"] / spec["filename"]
        linked = ROOT / spec["upstream_path"]
        if not path.is_file() or path.stat().st_size != spec["size_bytes"] or not linked.samefile(path):
            raise ValueError(f"Missing or mismatched {key} checkpoint; run prepare_checkpoints.py")
        checkpoint_records[key] = {"path": str(path), "size_bytes": path.stat().st_size,
                                   "expected_sha256": spec["sha256"], "mtime_ns": path.stat().st_mtime_ns}
    directory.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "status": "running", "run_name": name,
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Upstream inference and filtered-metric execution on development clips",
              "dataset_role": "development_smoke_subset", "formal_study_validated": False,
              "visualization_requested": args.visualize,
              "visualization_review": "user review required" if args.visualize else "not requested",
              "upstream_revision": revision, "data_directory": str(data),
              "requested_batches": args.batches, "batch_size": 1, "available_test_clips": available,
              "checkpoints": checkpoint_records,
              "checkpoint_integrity_check": "Pinned sizes and links checked; expected hashes recorded without rehashing",
              "input_metadata": [{"path": str(path), "sha256": sha256_small(path)} for path in metadata],
              "input_shards": [{"path": str(path), "size_bytes": path.stat().st_size,
                                 "mtime_ns": path.stat().st_mtime_ns} for path in shards],
              "checkpoint_lock_sha256": sha256_small(ROOT / "configs/checkpoints.lock.json"),
              "configuration_hashes": {str(path.relative_to(ROOT)): sha256_small(path)
                                       for path in (ROOT / "configs/droid_subset.lock.json",
                                                    ROOT / "configs/splits/dev_episodes.json") if path.is_file()},
              "confidence_file": {"path": str(confidence), "size_bytes": confidence.stat().st_size,
                                  "mtime_ns": confidence.stat().st_mtime_ns},
              "runner_sha256": sha256_small(Path(__file__)),
              "evaluator_adapter": {"path": "scripts/eval_pointworld.py",
                                    "sha256": sha256_small(ROOT / "scripts/eval_pointworld.py"),
                                    "purpose": "Idempotent Viser 1.0.10 shutdown; evaluator and metrics unchanged"},
              "cwd": str(directory)}
    manifest = directory / "run.json"
    save_report(manifest, report)
    started = time.monotonic()
    try:
        for resource in ("assets", "stats"):
            source = upstream / resource
            if not source.is_dir():
                raise FileNotFoundError(source)
            (directory / resource).symlink_to(os.path.relpath(source, directory), target_is_directory=True)
        environment = os.environ.copy()
        for variable, cache in CACHE_DIRS.items():
            cache.mkdir(parents=True, exist_ok=True)
            environment[variable] = str(cache)
        environment.update(WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
                           HF_HOME=str(ROOT / "cache/huggingface"),
                           MPLCONFIGDIR=str(ROOT / "cache/matplotlib"))
        command = [sys.executable, str(ROOT / "scripts/eval_pointworld.py"),
                   "--model_path", checkpoint_records["pointworld"]["path"],
                   "--domains=droid", "--data_dirs", str(data), "--batch_size=1",
                   f"--eval_num_batches={args.batches}", "--num_workers=0", "--eval_num_workers=0",
                   "--seed=42", "--disable_compile=true", "--confidence_thres=0.8",
                   "--allow_missing_confidence_mask=false",
                   f"--eval_skip_viz={'false' if args.visualize else 'true'}",
                   f"--eval_viz_num={1 if args.visualize else -1}", f"--viewer_port={args.viewer_port}",
                   "--log_dir", str(directory / "train_logs")]
        report.update(command=command, console_mode="terminal" if args.visualize else "captured",
                      console_log=None if args.visualize else "console.log")
        save_report(manifest, report)
        print(f"Development baseline: {directory}", flush=True)
        if args.visualize:
            print(f"Review the 3D scene at http://localhost:{args.viewer_port} when the viewer is ready.\n"
                  "Then respond to the upstream terminal prompt to continue evaluation.", flush=True)
            process = subprocess.run(command, cwd=directory, env=environment, timeout=args.timeout)
        else:
            print(f"Console log: {directory / 'console.log'}", flush=True)
            with (directory / "console.log").open("w") as console:
                process = subprocess.run(command, cwd=directory, env=environment, stdout=console,
                                         stderr=subprocess.STDOUT, timeout=args.timeout)
        report["exit_code"] = process.returncode
        if process.returncode:
            console_location = "terminal output" if args.visualize else "console.log"
            raise RuntimeError(f"Upstream eval.py exited with {process.returncode}; inspect {console_location}")
        metric_files = list((directory / "eval_logs").glob("*/metrics.json"))
        if len(metric_files) != 1:
            raise RuntimeError(f"Expected exactly one metrics.json, found {len(metric_files)}")
        metrics = json.loads(metric_files[0].read_text())
        value = metrics.get(METRIC)
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("No finite filtered mover metric was produced")
        for field, expected in (("total_batches", args.batches), ("total_sequences", args.batches),
                                ("total_frames", args.batches * 11)):
            if metrics.get(META + field) != expected:
                raise ValueError(f"Unexpected {field}: {metrics.get(META + field)}, expected {expected}")
        contributing = metrics.get("full_eval/test/filtered_l2_moved/count", 0)
        if not 0 < contributing <= args.batches or metrics.get(META + "confidence/kept_predictions", 0) <= 0:
            raise ValueError("Filtered mover metric has no valid contributing samples")
        report.update(status="passed", metrics_path=str(metric_files[0].relative_to(directory)),
                      filtered_mover_l2_mean=value, filtered_mover_contributing_sequences=contributing,
                      metric_units="meters (unchanged upstream coordinate units)",
                      evaluation_metadata={key: val for key, val in metrics.items() if key.startswith(META)})
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(report["error"], file=sys.stderr)
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_wall_seconds=round(time.monotonic() - started, 3))
        save_report(manifest, report)
    print(f"Baseline {report['status']}: {manifest}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/phase2/processed/wds_dev")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--run-name")
    parser.add_argument("--timeout", type=int, default=1800, help="Maximum upstream evaluation seconds")
    parser.add_argument("--visualize", action="store_true", help="Open one upstream 3D sample; requires a terminal")
    parser.add_argument("--viewer-port", type=int, default=8080)
    try:
        raise SystemExit(run(parser.parse_args()))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Baseline setup stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
