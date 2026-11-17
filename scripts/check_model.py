#!/usr/bin/env python3
"""Check one complete pretrained forward on synthetic inputs, without a dataset."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from check_environment import CACHE_DIRS, save_report


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_batch(args, timesteps, device):
    """Use upstream feature assembly, but no dataset decoding or URDF sampler."""
    import numpy as np
    import torch
    from dataset_components.robot import gather_features

    side, image_size = 16, 64
    axis = np.linspace(-0.24, 0.24, side, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    scene = np.stack([x.ravel(), y.ravel(), np.full(side * side, 0.6)], axis=-1).astype(np.float32)
    colors = np.stack([(scene[:, 0] + 0.24) / 0.48, (scene[:, 1] + 0.24) / 0.48,
                       np.full(len(scene), 0.5)], axis=-1).astype(np.float32)
    fy, fz = np.meshgrid(np.linspace(-0.03, 0.03, 4), np.linspace(0.56, 0.59, 4), indexing="ij")
    fingers = np.concatenate([
        np.stack([np.full(16, finger_x), fy.ravel(), fz.ravel()], axis=-1)
        for finger_x in (-0.025, 0.025)
    ]).astype(np.float32)
    robot = np.repeat(fingers[None], timesteps, axis=0)
    robot[:, :, 0] += np.linspace(-0.06, 0.06, timesteps, dtype=np.float32)[:, None]
    # Repeated scene positions only support upstream feature assembly. The model
    # receives t=0 scene positions, with no future scene targets or validity labels.
    sample = {
        "scene_flows": np.repeat(scene[None], timesteps, axis=0),
        "scene_colors": np.repeat(colors[None], timesteps, axis=0),
        "scene_normals": np.tile(np.array([0., 0., -1.], dtype=np.float32), (timesteps, len(scene), 1)),
        "robot_flows": robot,
        "robot_normals": np.tile(np.array([0., 0., -1.], dtype=np.float32), (timesteps, len(fingers), 1)),
        "right_gripper_open": np.full((timesteps, 1), 0.05, dtype=np.float32),
    }
    sample = gather_features(sample, robot_features=args.robot_features,
                             scene_features=args.scene_features, domain="droid")
    batch = {
        "scene_flows": torch.from_numpy(sample["scene_flows"][:1]).unsqueeze(0),
        "scene_features": torch.from_numpy(sample["scene_features"]).unsqueeze(0),
        "scene_exists": torch.ones(1, 1, len(scene), dtype=torch.bool),
        "robot_flows": torch.from_numpy(sample["robot_flows"]).unsqueeze(0),
        "robot_features": torch.from_numpy(sample["robot_features"]).unsqueeze(0),
        "robot_exists": torch.ones(1, timesteps, len(fingers), dtype=torch.bool),
        "__domain__": ["droid"],
    }
    iy, ix = np.indices((image_size, image_size))
    image = np.stack([ix * 4, iy * 4, np.full_like(ix, 128)], axis=-1).astype(np.uint8)
    intrinsic = torch.tensor([[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]])
    for camera in range(2):
        extrinsic = torch.eye(4)
        extrinsic[0, 3] = 0.02 * camera
        prefix = f"cam{camera}"
        batch[f"{prefix}_initial_rgb"] = torch.from_numpy(image.copy()).unsqueeze(0)
        batch[f"{prefix}_initial_depth"] = torch.full((1, image_size, image_size), 0.6)
        batch[f"{prefix}_intrinsic"] = intrinsic.unsqueeze(0).clone()
        batch[f"{prefix}_extrinsic"] = extrinsic.unsqueeze(0)
        batch[f"{prefix}_exists"] = torch.ones(1, dtype=torch.bool)
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def run(args):
    report = {
        "schema_version": 1, "status": "running", "stage": "verify_inputs",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "One full pretrained PointWorld forward on synthetic inputs",
        "real_dataset_validated": False, "prediction_quality_validated": False,
        "model_forward_validated": False, "synthetic": True, "seed": 42,
        "device": args.device,
    }

    def stage(name, **details):
        report["stage"] = name
        report.update(details)
        save_report(args.output, report)
        print(f"Model check: {name}", flush=True)

    stage("verify_inputs")
    try:
        upstream_lock = json.loads((ROOT / "configs/upstream.lock.json").read_text())
        checkout = ROOT / upstream_lock["model"]["path"]
        revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if revision != upstream_lock["model"]["revision"]:
            raise ValueError("PointWorld checkout differs from the pinned revision")
        weights_lock = json.loads((ROOT / "configs/checkpoints.lock.json").read_text())
        weights, records = {}, {}
        for name in ("pointworld", "dinov3"):
            spec = weights_lock[name]
            path = ROOT / spec["local_directory"] / spec["filename"]
            checksum = file_hash(path)
            if not spec.get("sha256") or checksum != spec["sha256"]:
                raise ValueError(f"{name} checkpoint checksum does not match its pinned value")
            if spec.get("size_bytes") != path.stat().st_size:
                raise ValueError(f"{name} checkpoint size does not match its pinned value")
            linked_path = ROOT / spec["upstream_path"]
            if not linked_path.is_file() or not linked_path.samefile(path):
                raise ValueError(f"{name} upstream path must point to the verified checkpoint")
            weights[name] = path
            records[name] = {"path": str(path.relative_to(ROOT)), "sha256": checksum,
                             "size_bytes": path.stat().st_size}
        stage("load_checkpoint_contract", upstream_revision=revision, checkpoints=records)

        import numpy as np
        import torch
        sys.path.insert(0, str(checkout))
        from arguments import parse_args
        from pointworld.base import BaseModel
        from pointworld.checkpoint_contract import apply_model_contract_to_args, read_checkpoint_contract

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run in a process with GPU access")
        torch.cuda.set_device(args.device)
        torch.manual_seed(42)
        np.random.seed(42)
        torch.set_float32_matmul_precision("high")  # Match upstream evaluation.
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(weights["pointworld"], map_location="cpu", weights_only=True, mmap=True)
        model_contract, data_contract = read_checkpoint_contract(checkpoint, context="synthetic model check")
        model_args = parse_args(skip_command_line=True)
        apply_model_contract_to_args(model_args, model_contract, context="synthetic model check", explicit_cli_dests=set())
        model_args.domains = data_contract["domains"]
        if model_args.domains != ["droid"]:
            raise ValueError("This synthetic fixture is defined for the small-droid checkpoint")
        model_args.norm_stats_path = str(checkout / model_contract["norm_stats_path"])
        model_args.device, model_args.distributed = args.device, False
        model_args.disable_compile, model_args.seed = True, 42
        state = checkpoint["model"]
        data_info = {
            "scene_features_dim": int(state["scene_feature_encoder.scene_raw_feat_proj.weight"].shape[1]),
            "robot_features_dim": int(state["robot_proj.fc1.weight"].shape[1]),
        }
        stage("construct_model_and_load_native_dino", model_contract=model_contract,
              data_contract=data_contract, data_info=data_info, weights_only=True,
              safe_globals=["argparse.Namespace"], disable_compile=True,
              torch_version=torch.__version__, cuda_version=torch.version.cuda,
              gpu=torch.cuda.get_device_name(args.device))
        torch.cuda.reset_peak_memory_stats(args.device)
        model = BaseModel(model_args, data_info)
        native_dino_prefix = "scene_feature_encoder.scene_encoder.dinov3."
        native_state = model.scene_feature_encoder.scene_encoder.dinov3.state_dict()
        mismatch = [key for key, value in native_state.items()
                    if not torch.equal(value.cpu(), state[native_dino_prefix + key])]
        # The native checkpoint has already loaded strictly inside the unchanged
        # upstream DINO loader. The full PointWorld checkpoint is authoritative.
        stage("load_complete_pointworld_state", native_dino_state_entries=len(native_state),
              native_dino_matches_pointworld=(not mismatch), native_dino_mismatched_keys=mismatch)
        incompatible = model.load_state_dict(state, strict=True)
        report["strict_loading"] = {"state_entries": len(state),
                                     "missing_keys": incompatible.missing_keys,
                                     "unexpected_keys": incompatible.unexpected_keys}
        model.to(args.device).eval()
        del native_state, state, checkpoint
        batch = synthetic_batch(model_args, model.T, args.device)
        if batch["scene_features"].shape[-1] != data_info["scene_features_dim"]:
            raise ValueError("Synthetic scene feature layout differs from checkpoint")
        if batch["robot_features"].shape[-1] != data_info["robot_features_dim"]:
            raise ValueError("Synthetic robot feature layout differs from checkpoint")
        report["inputs"] = {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                            for key, value in batch.items() if isinstance(value, torch.Tensor)}
        report["fixture"] = {
            "scene": "256 points on a synthetic plane at z=0.6 meters",
            "robot": "32 synthetic two-finger surface points over 11 absolute-position frames",
            "cameras": "Two synthetic 64x64 RGB-D views with positive scene depth",
            "urdf_sampling_validated": False, "future_scene_targets_provided": False,
        }
        calls = {"dino_patch_embedding": 0, "scene_feature_encoder": 0, "ptv3_backbone": 0}

        def counter(name):
            def hook(module, inputs, output):
                calls[name] += 1
            return hook

        hooks = [module.register_forward_hook(counter(name)) for name, module in (
            ("dino_patch_embedding", model.scene_feature_encoder.scene_encoder.dinov3.patch_embed),
            ("scene_feature_encoder", model.scene_feature_encoder),
            ("ptv3_backbone", model.dynamics_predictor.predictor_model),
        )]
        torch.cuda.synchronize(args.device)
        report["resident_allocated_bytes"] = torch.cuda.memory_allocated(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        stage("full_synthetic_forward")
        started = time.perf_counter()
        with torch.inference_mode():
            output = model(batch, training=False)
        torch.cuda.synchronize(args.device)
        elapsed = time.perf_counter() - started
        for hook in hooks:
            hook.remove()
        if not all(value > 0 for value in calls.values()):
            raise AssertionError(f"A required forward stage was not executed: {calls}")
        expected_shape = (1, model.T, batch["scene_flows"].shape[2], 3)
        if tuple(output["scene_flows"].shape) != expected_shape:
            raise AssertionError(f"Unexpected flow shape: {output['scene_flows'].shape}")
        if output.get("_has_nan_outputs", False):
            raise AssertionError("Upstream model marked its output invalid")
        summaries = {}
        for key, value in output.items():
            if not isinstance(value, torch.Tensor):
                continue
            if not torch.isfinite(value).all():
                raise AssertionError(f"Nonfinite output: {key}")
            summaries[key] = {"shape": list(value.shape), "dtype": str(value.dtype),
                              "min": value.min().item(), "max": value.max().item(),
                              "mean": value.float().mean().item(), "finite": True}
        torch.testing.assert_close(output["scene_flows"][:, 0], batch["scene_flows"][:, 0], atol=1e-5, rtol=1e-5)
        stage("complete", status="passed", model_forward_validated=True, stage_calls=calls,
              outputs=summaries, cold_forward_wall_seconds=elapsed,
              timing_note="Single cold synthetic forward; not a latency benchmark",
              peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
              peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_report(args.output, report)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/phase1/model_check.json")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    for variable, directory in CACHE_DIRS.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    if args.worker:
        return run(args)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", args.device,
               "--output", str(args.output)]
    try:
        result = subprocess.run(command, cwd=ROOT, timeout=args.timeout)
        if result.returncode == 0:
            return 0
        error = f"Model-check worker exited with code {result.returncode}"
    except subprocess.TimeoutExpired:
        error = f"Model-check worker exceeded {args.timeout} seconds"
    report = json.loads(args.output.read_text()) if args.output.exists() else {}
    report.update(status="failed", worker_error=error, model_forward_validated=False,
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    save_report(args.output, report)
    print(error, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
