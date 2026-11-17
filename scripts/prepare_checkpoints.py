#!/usr/bin/env python3
"""Verify and link local weights; download the public checkpoint only on request."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def local_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid repository-relative path: {relative}")
    return root / path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def link_existing(source, destination):
    """Keep matching content; refuse to replace any conflicting path."""
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return "existing_symlink"
        raise ValueError(f"Conflicting symlink; left untouched: {destination}")
    if destination.exists():
        if destination.is_file() and (
            destination.samefile(source)
            or (destination.stat().st_size == source.stat().st_size
                and sha256(destination) == sha256(source))
        ):
            return "existing_file"
        raise ValueError(f"Conflicting destination; left untouched: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent))
    return "created_relative_symlink"


def exclude_dino_checkpoints(repo, filename):
    ignored = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "-q", "--", f"checkpoints/{filename}"],
        check=False,
    )
    if ignored.returncode == 0:
        return
    if ignored.returncode != 1:
        raise ValueError(f"Could not inspect local DINOv3 ignore rules: {repo}")
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--git-path", "info/exclude"],
        text=True, capture_output=True, check=True,
    )
    path = Path(result.stdout.strip())
    if not path.is_absolute():
        path = repo / path
    content = path.read_text() if path.exists() else ""
    if "/checkpoints/" not in content.splitlines():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            if content and not content.endswith("\n"):
                stream.write("\n")
            stream.write("/checkpoints/\n")


def prepare(root=ROOT, download_pointworld=False):
    lock = json.loads((root / "configs/checkpoints.lock.json").read_text())
    if lock["schema_version"] != 1:
        raise ValueError("Unsupported checkpoint lock schema")
    records = {}
    failed = False
    for name in ("pointworld", "dinov3"):
        spec = lock[name]
        directory = local_path(root, spec["local_directory"])
        source = local_path(directory, spec["filename"])
        destination = local_path(root, spec["upstream_path"])
        record = {
            "status": "pending",
            "path": source.relative_to(root).as_posix(),
            "upstream_path": destination.relative_to(root).as_posix(),
            "provenance": {key: spec[key] for key in ("repo_id", "revision", "access_url") if key in spec},
        }
        records[name] = record
        try:
            if name == "pointworld" and download_pointworld and not source.exists():
                if source.is_symlink():
                    raise ValueError(f"Dangling source symlink; left untouched: {source}")
                os.environ["HF_HOME"] = str(root / "cache/huggingface")
                from huggingface_hub import hf_hub_download
                downloaded = Path(hf_hub_download(
                    repo_id=spec["repo_id"], filename=spec["filename"],
                    revision=spec["revision"], local_dir=str(directory),
                ))
                if downloaded.resolve() != source.resolve():
                    raise ValueError("Download returned an unexpected local path")
            if not source.exists():
                record["reason"] = (
                    "Run with --download-pointworld to fetch the pinned public checkpoint."
                    if name == "pointworld" else "User-provided native DINOv3 checkpoint is required."
                )
                print(f"PENDING {name}: {record['reason']}")
                continue
            if not source.is_file() or source.stat().st_size == 0:
                raise ValueError(f"Expected a nonempty checkpoint file: {source}")
            record["size_bytes"] = source.stat().st_size
            record["sha256"] = sha256(source)
            if name == "pointworld":
                if record["size_bytes"] != spec["size_bytes"] or record["sha256"] != spec["sha256"]:
                    raise ValueError("PointWorld checkpoint size or SHA-256 does not match the pinned release")
                record["status"] = "verified"
            else:
                if spec.get("size_bytes") is not None and record["size_bytes"] != spec["size_bytes"]:
                    raise ValueError("DINOv3 checkpoint size does not match the recorded native download")
                if spec.get("sha256") is not None and record["sha256"] != spec["sha256"]:
                    raise ValueError("DINOv3 checkpoint SHA-256 does not match the recorded native download")
                record["status"] = "present_unvalidated"
                record["reason"] = "File integrity checked; run check_model.py to validate native format and full model loading."

            checkout = root / "PointWorld"
            if name == "dinov3":
                checkout = checkout / "third_party/dinov3"
            if not (checkout / ".git").exists():
                record["link_status"] = "pending_upstream_checkout"
            else:
                if name == "dinov3":
                    exclude_dino_checkpoints(checkout, spec["filename"])
                record["link_status"] = link_existing(source, destination)
            print(f"{record['status'].upper()} {name}: {record['path']}")
        except Exception as exc:
            failed = True
            record["status"] = "error"
            record["reason"] = str(exc)
            print(f"ERROR {name}: {exc}", file=sys.stderr)

    log = root / "logs/phase1/checkpoints.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    temporary = log.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": records,
        "model_loading_validated": False,
    }, indent=2) + "\n")
    temporary.replace(log)
    print(f"Checkpoint record: {log.relative_to(root)}")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-pointworld", action="store_true",
                        help="Download the pinned public PointWorld checkpoint if absent")
    args = parser.parse_args()
    try:
        sys.exit(prepare(download_pointworld=args.download_pointworld))
    except (OSError, ValueError, KeyError) as exc:
        print(f"Checkpoint preparation stopped: {exc}", file=sys.stderr)
        sys.exit(1)
