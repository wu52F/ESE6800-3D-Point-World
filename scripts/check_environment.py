#!/usr/bin/env python3
"""Run isolated CUDA kernel checks; this does not validate model inference."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
RESULT_PREFIX = "POINTWORLD_CHECK_JSON="
PACKAGES = (
    "torch", "torchvision", "torch-scatter", "spconv-cu126", "cumm-cu126",
    "flash-attn", "timm", "numpy", "scipy", "huggingface-hub", "viser",
)
KERNEL_CHECKS = (
    "torch_cuda", "scatter_cuda", "spconv_fp32", "spconv_fp16",
    "flash_attention_fp16", "flash_attention_bf16",
)
CACHE_DIRS = {
    "XDG_CACHE_HOME": ROOT / "cache",
    "TORCH_HOME": ROOT / "cache/torch",
    "TORCH_EXTENSIONS_DIR": ROOT / "cache/torch_extensions",
    "CUDA_CACHE_PATH": ROOT / "cache/cuda",
    "TRITON_CACHE_DIR": ROOT / "cache/triton",
    "NUMBA_CACHE_DIR": ROOT / "cache/numba",
    "MPLCONFIGDIR": ROOT / "cache/matplotlib",
}


def check(name, device):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process; no GPU checks passed.")
    torch.cuda.set_device(device)
    torch.manual_seed(42)

    if name == "torch_cuda":
        a = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 16
        expected = a @ a.T
        actual = a.to(device) @ a.T.to(device)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)
        props = torch.cuda.get_device_properties(device)
        return {
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "gpu": props.name, "capability": list(torch.cuda.get_device_capability(device)),
            "memory_bytes": props.total_memory,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "compiled_architectures": torch.cuda.get_arch_list(),
            "matmul_max_abs_error": (actual.cpu() - expected).abs().max().item(),
        }

    if name == "scatter_cuda":
        from torch_scatter import scatter_add

        src = torch.tensor([1., 2., 3., 4., 5., 6.], device=device)
        index = torch.tensor([0, 1, 0, 2, 1, 2], device=device)
        result = scatter_add(src, index, dim=0, dim_size=3)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(result.cpu(), torch.tensor([4., 7., 10.]))
        return {"actual": result.cpu().tolist(), "expected": [4., 7., 10.]}

    if name.startswith("spconv_"):
        import spconv.pytorch as spconv
        import torch.nn.functional as functional

        dtype = torch.float16 if name.endswith("fp16") else torch.float32
        # Unique, deterministic [batch, z, y, x] coordinates.
        coordinates = torch.tensor([
            [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 1],
            [0, 2, 2, 2], [0, 3, 3, 3], [0, 2, 1, 3],
        ], dtype=torch.int32)
        features = torch.arange(48, dtype=torch.float32).reshape(6, 8) / 64
        dense = torch.zeros(1, 8, 4, 4, 4)
        for coord, feature in zip(coordinates, features):
            batch, z, y, x = coord.tolist()
            dense[batch, :, z, y, x] = feature
        results = {}
        for layer_type, stride in ((spconv.SubMConv3d, 1), (spconv.SparseConv3d, 2)):
            layer = layer_type(8, 8, 3, stride=stride, padding=1, bias=False)
            layer = layer.to(device=device, dtype=dtype).eval()
            sparse = spconv.SparseConvTensor(
                features.to(device=device, dtype=dtype), coordinates.to(device), [4, 4, 4], 1,
            )
            with torch.inference_mode():
                layer.weight.fill_(1 / 8)
                output = layer(sparse)
            torch.cuda.synchronize(device)
            reference = functional.conv3d(
                dense, torch.full((8, 8, 3, 3, 3), 1 / 8), stride=stride, padding=1,
            )
            idx = output.indices.cpu().long()
            assert len(idx) > 0, "Sparse convolution returned no active sites"
            expected = reference[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
            actual = output.features.float().cpu()
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
            results[layer_type.__name__] = {
                "output_active_sites": len(idx),
                "max_abs_error": (actual - expected).abs().max().item(),
            }
        return {"dtype": str(dtype), "reference": "CPU dense conv3d", "layers": results}

    if name.startswith("flash_attention_"):
        from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func
        import torch.nn.functional as functional

        dtype = torch.bfloat16 if name.endswith("bf16") else torch.float16
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is required by this check but unsupported on this GPU.")
        lengths = [256, 73]
        offsets = [0, lengths[0], sum(lengths)]
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
        errors = {}
        for head_dim in (16, 32, 64):
            qkv = torch.randn(sum(lengths), 3, 2, head_dim, device=device, dtype=dtype)
            with torch.inference_mode():
                actual = flash_attn_varlen_qkvpacked_func(
                    qkv, cu_seqlens, max(lengths), dropout_p=0., causal=False,
                )
                references = []
                for start, end in zip(offsets[:-1], offsets[1:]):
                    # CPU FP32 SDPA avoids comparing two GPU FlashAttention implementations.
                    q, k, v = [qkv[start:end, i].float().cpu().transpose(0, 1).unsqueeze(0)
                               for i in range(3)]
                    ref = functional.scaled_dot_product_attention(q, k, v, dropout_p=0.)
                    references.append(ref.squeeze(0).transpose(0, 1))
                expected = torch.cat(references)
            torch.cuda.synchronize(device)
            actual = actual.float().cpu()
            atol, rtol = (0.03, 0.02) if dtype == torch.bfloat16 else (0.005, 0.005)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            errors[str(head_dim)] = {
                "max_abs_error": (actual - expected).abs().max().item(),
                "mean_abs_error": (actual - expected).abs().mean().item(),
                "atol": atol, "rtol": rtol,
            }
        return {
            "dtype": str(dtype), "sequence_lengths": lengths, "heads": 2,
            "reference": "CPU FP32 scaled_dot_product_attention", "head_dimensions": errors,
        }

    if name == "upstream_import":
        sys.path.insert(0, str(ROOT / "PointWorld"))
        import pointworld.base

        return {"module": str(Path(pointworld.base.__file__).resolve()),
                "model_instantiated": False}
    raise ValueError(f"Unknown check: {name}")


def run_worker(name, device):
    try:
        result = {"status": "passed", "details": check(name, device)}
    except Exception as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
    print(RESULT_PREFIX + json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["status"] == "passed" else 1


def isolated_check(name, device, timeout):
    started = time.monotonic()
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", name, "--device", device]
    try:
        process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout)
        markers = [line[len(RESULT_PREFIX):] for line in process.stdout.splitlines()
                   if line.startswith(RESULT_PREFIX)]
        if markers:
            result = json.loads(markers[-1])
        else:
            result = {"status": "failed", "error": "Worker exited without a result",
                      "stdout_tail": process.stdout[-6000:]}
        result["exit_code"] = process.returncode
        if process.returncode != 0:
            result["status"] = "failed"
        if process.stderr:
            result["stderr_tail"] = process.stderr[-6000:]
    except subprocess.TimeoutExpired:
        result = {"status": "failed", "error": f"Worker timed out after {timeout} seconds"}
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/phase1/environment_check.json")
    parser.add_argument("--timeout", type=int, default=300, help="Maximum seconds per isolated check")
    parser.add_argument("--worker", choices=(*KERNEL_CHECKS, "upstream_import"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Set before importing GPU libraries, including in isolated workers.
    for variable, directory in CACHE_DIRS.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    if args.worker:
        return run_worker(args.worker, args.device)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {
        "schema_version": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Environment imports and tiny forward CUDA kernels only",
        "model_forward_validated": False, "data_pipeline_validated": False,
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "device": args.device, "packages": versions, "kernel_status": "running", "checks": {},
        "cache_directories": {key: str(value) for key, value in CACHE_DIRS.items()},
    }
    save_report(args.output, report)
    for name in (*KERNEL_CHECKS, "upstream_import"):
        print(f"Running {name} ...", flush=True)
        result = isolated_check(name, args.device, args.timeout)
        report["checks"][name] = result
        save_report(args.output, report)
        print(f"{name}: {result['status']}", flush=True)

    dino_dir = ROOT / "PointWorld/third_party/dinov3/checkpoints"
    canonical = dino_dir / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    candidates = sorted(dino_dir.glob("dinov3_vitl16_pretrain*.pth"))
    selected = canonical if canonical.is_file() else candidates[0] if len(candidates) == 1 else None
    report["dinov3_checkpoint"] = {
        "status": "present_unvalidated" if selected and selected.is_file() else "pending",
        "selected_path": str(selected) if selected else None,
        "candidate_count": len(candidates), "loaded": False,
    }
    report["kernel_status"] = "passed" if all(
        report["checks"][name]["status"] == "passed" for name in KERNEL_CHECKS
    ) else "failed"
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_report(args.output, report)
    print(f"CUDA kernels: {report['kernel_status']}; evidence: {args.output}", flush=True)
    print("Model forward and dataset pipeline remain unvalidated.", flush=True)
    return 0 if report["kernel_status"] == "passed" and report["checks"]["upstream_import"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
