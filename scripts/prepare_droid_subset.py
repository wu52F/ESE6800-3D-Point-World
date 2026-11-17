#!/usr/bin/env python3
"""Prepare a pinned DROID subset while retaining released clip identities."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm="sha256", prefix=b""):
    result = hashlib.new(algorithm)
    result.update(prefix)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe relative path: {value}")
    return path


def write_json(path, value, immutable=False):
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if immutable and path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing frozen manifest differs; left untouched: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def verify_file(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size_bytes"]:
        raise ValueError(f"Missing file or wrong size: {path}")
    actual = digest(path)
    if "sha256" in spec and actual != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    if "git_blob_sha1" in spec:
        prefix = f"blob {path.stat().st_size}\0".encode()
        if digest(path, "sha1", prefix) != spec["git_blob_sha1"]:
            raise ValueError(f"Git blob hash mismatch: {path}")
    return {"path": spec["path"], "size_bytes": path.stat().st_size, "sha256": actual}


def ensure_packages(root, lock, download):
    directory = root / "data/phase2/raw/packages"
    records = {}
    for name, spec in lock["files"].items():
        path = directory / relative_path(spec["path"])
        if not path.exists() and download:
            if path.is_symlink():
                raise ValueError(f"Dangling package symlink: {path}")
            os.environ["HF_HOME"] = str(root / "cache/huggingface")
            from huggingface_hub import hf_hub_download
            actual = Path(hf_hub_download(
                repo_id=lock["repo_id"], repo_type="dataset", revision=lock["revision"],
                filename=spec["path"], local_dir=str(directory),
            ))
            if actual.resolve() != path.resolve():
                raise ValueError("Download returned an unexpected path")
        if path.exists():
            records[name] = {"status": "verified", **verify_file(path, spec)}
            print(f"Verified {spec['path']}", flush=True)
        else:
            records[name] = {"status": "pending", "path": spec["path"]}
            print(f"Pending {spec['path']}", flush=True)
    return records


def restore_archive(archive, destination, expected_members):
    """Extract only allowlisted regular files; preserve conflicting local files."""
    import zstandard

    expected = set(expected_members)
    seen = set()
    records = []
    with archive.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as tar:
                for member in tar:
                    if member.isdir() and member.name.rstrip("/") in ("", "."):
                        continue
                    name = str(relative_path(member.name))
                    if member.isdir():
                        continue
                    if not member.isfile() or name not in expected or name in seen:
                        raise ValueError(f"Unexpected or unsafe archive member: {member.name}")
                    target = destination / name
                    if target.is_symlink() or not target.parent.resolve().is_relative_to(destination.resolve()):
                        raise ValueError(f"Unsafe extraction destination: {target}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = tar.extractfile(member)
                    if source is None:
                        raise ValueError(f"Unreadable archive member: {name}")
                    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".restore-", delete=False) as stream:
                        temporary = Path(stream.name)
                        try:
                            shutil.copyfileobj(source, stream, length=8 * 1024 * 1024)
                        except BaseException:
                            temporary.unlink(missing_ok=True)
                            raise
                    try:
                        if temporary.stat().st_size != member.size:
                            raise ValueError(f"Truncated archive member: {name}")
                        checksum = digest(temporary)
                        if target.exists():
                            if not target.is_file() or target.stat().st_size != member.size or digest(target) != checksum:
                                raise ValueError(f"Existing restored file differs; left untouched: {target}")
                        else:
                            temporary.replace(target)
                        records.append({"path": name, "size_bytes": member.size, "sha256": checksum})
                        seen.add(name)
                    finally:
                        temporary.unlink(missing_ok=True)
    if seen != expected:
        raise ValueError(f"Archive missing expected members: {sorted(expected - seen)[:5]}")
    return records


def restore(root, lock):
    packages = root / "data/phase2/raw/packages"
    destination = root / "data/phase2/raw/restored"
    index = json.loads((packages / lock["files"]["index"]["path"]).read_text())
    shard = next(item for item in index["shards"] if item["shard_id"] == lock["shard_id"])
    if len(shard["members"]) != lock["flow_member_count"]:
        raise ValueError("Shard member count disagrees with the lock")
    part = shard["parts"]
    if len(part) != 1 or part[0]["remote_path"] != lock["files"]["flow"]["path"]:
        raise ValueError("This helper supports only the pinned single-part shard")
    if part[0]["sha256"] != lock["files"]["flow"]["sha256"]:
        raise ValueError("Shard checksum disagrees with the index")
    if shard["raw_member_bytes"] != lock["flow_raw_member_bytes"]:
        raise ValueError("Shard raw size disagrees with the lock")
    records = []
    for key, members in (("confidence", [lock["confidence_member"]]), ("flow", shard["members"])):
        print(f"Restoring {key} ...", flush=True)
        records.extend(restore_archive(packages / lock["files"][key]["path"], destination, members))
    report = {"dataset_revision": lock["revision"], "members": records}
    write_json(root / "data/phase2/manifests/restored_members.json", report)
    return report


def confidence_covered(handle, official_key, actual_key, contract):
    import h5py

    reason = "missing_confidence_key"
    for key in (actual_key, official_key):
        if key not in handle:
            continue
        group = handle[key]
        node = group.get("low_confidence_voxels")
        if not isinstance(node, h5py.Group):
            reason = "missing_confidence_voxel_group"
            continue
        if int(group.attrs.get("mask_version", 0)) != contract["mask_version"]:
            reason = "mask_version_mismatch"
            continue
        count = int(group.attrs.get("num_timesteps", len(node)))
        grid = float(group.attrs.get("grid_size", 0.0))
        if abs(grid - contract["grid_size"]) > 1e-9 or not grid > 0:
            reason = "grid_size_mismatch"
            continue
        if count != contract["num_timesteps"]:
            reason = "timestep_count_mismatch"
            continue
        datasets = [node.get(f"t{t:03d}") for t in range(count)]
        if not all(isinstance(ds, h5py.Dataset) and len(ds.shape) == 2 and ds.shape[1] == 3 for ds in datasets):
            reason = "missing_or_malformed_timestep_voxels"
            continue
        return ({"key": key, "mask_version": contract["mask_version"],
                 "num_timesteps": count, "grid_size": grid}, "covered")
    return None, reason


def select(root, lock, full_integrity=False):
    import h5py

    restored = root / "data/phase2/raw/restored"
    restored_record = json.loads((root / "data/phase2/manifests/restored_members.json").read_text())
    if restored_record["dataset_revision"] != lock["revision"]:
        raise ValueError("Restored-file record has the wrong dataset revision")
    for member in restored_record["members"]:
        verify_file(restored / relative_path(member["path"]), member)
    flow_dir = restored / "droid/flows-fs-optimized"
    paper_path = root / lock["paper_manifest"]["path"]
    if digest(paper_path) != lock["paper_manifest"]["sha256"]:
        raise ValueError("Upstream paper split manifest changed")
    official_test = set(json.loads(paper_path.read_text())["test_clip_keys"])
    integrity_path = root / "data/phase2/manifests/integrity_check.json"
    integrity_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(root / "PointWorld-data/data_integrity_check.py"),
               "--input_dir", str(flow_dir), "--domain", "droid",
               "--num_mp_workers", "2", "--output_file", str(integrity_path)]
    if not full_integrity:
        command.append("--fastmode")
    subprocess.run(command, cwd=root / "PointWorld-data", check=True)
    valid = json.loads(integrity_path.read_text())["valid_clips"]
    rows = []
    for filename, clip in valid:
        path = Path(filename)
        episode = path.stem.removesuffix("_flows")
        rows.append({"episode_id": episode, "clip_key": clip,
                     "official_clip_id": f"{episode}-{clip}", "wds_key": f"{path.stem}-{clip}",
                     "source_h5": path.relative_to(root).as_posix(), "source_shard": lock["shard_id"]})
    by_episode = {}
    coverage_counts = Counter()
    with h5py.File(restored / lock["confidence_member"], "r") as confidence:
        ordered = sorted(rows, key=lambda row: (row["episode_id"], tuple(map(int, row["clip_key"].split(":")))))
        for row in ordered:
            if row["official_clip_id"] not in official_test:
                coverage_counts["original_train_clip"] += 1
                continue
            coverage, reason = confidence_covered(
                confidence, row["official_clip_id"], row["wds_key"], lock["confidence_contract"],
            )
            coverage_counts[reason] += 1
            if coverage is not None and row["episode_id"] not in by_episode:
                by_episode[row["episode_id"]] = {**row, "confidence": coverage}
    write_json(root / "data/phase2/manifests/confidence_coverage.json", {
        "dataset_revision": lock["revision"], "eligible_episodes": len(by_episode),
        "clip_counts": dict(coverage_counts), "confidence_contract": lock["confidence_contract"],
    })
    settings = lock["selection"]
    needed = settings["development_episodes"] + settings["evaluation_episodes"]
    if len(by_episode) < needed:
        raise ValueError(f"Only {len(by_episode)} eligible episodes; need {needed}. No splits were frozen.")
    episodes = sorted(by_episode)
    random.Random(settings["seed"]).shuffle(episodes)
    chosen = [by_episode[episode] for episode in episodes[:needed]]
    selected_episodes = set(episodes[:needed])
    train = next((row for row in ordered if row["official_clip_id"] not in official_test
                  and row["episode_id"] not in selected_episodes), None)
    if train is None:
        raise ValueError("No separate-episode original train clip available for the converter")
    common = {"schema_version": 1, "repo_id": lock["repo_id"], "revision": lock["revision"],
              "original_split": "test", "selection": settings,
              "eligible_episode_count": len(by_episode),
              "paper_manifest_sha256": lock["paper_manifest"]["sha256"],
              "integrity_scope": ("upstream default integrity validation, including its episode-complete shortcuts"
                                  if full_integrity else
                                  "upstream fastmode: clip identity and normals contract; full validation pending")}
    split_dir = root / "configs/splits"
    count = settings["development_episodes"]
    artifacts = {
        "dev_episodes.json": {**common, "purpose": "development", "episodes": chosen[:count]},
        "eval_episodes.json": {**common, "purpose": "evaluation", "episodes": chosen[count:]},
    }
    groups = {"dev": chosen[:count], "eval": chosen[count:]}
    for group, group_rows in groups.items():
        artifacts[f"droid_{group}_conversion_manifest.json"] = {
            "schema_version": "wds_manifest.v1", "domain": "droid", "seed": settings["seed"],
            "include_clip_keys": sorted([row["wds_key"] for row in group_rows] + [train["wds_key"]]),
            "test_clip_keys": sorted(row["wds_key"] for row in group_rows),
            "stats": {"num_selected_total": len(group_rows) + 1, "num_selected_test": len(group_rows)},
            "provenance": {**common, "train_scaffold": train,
                           "train_usage": "One original train clip satisfies upstream conversion; never used for training."},
        }
    # Preflight all frozen paths before writing any new manifest.
    for name, value in artifacts.items():
        path = split_dir / name
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen manifest differs; left untouched: {path}")
    for name, value in artifacts.items():
        write_json(split_dir / name, value, immutable=True)
    for group, group_rows in groups.items():
        write_json(root / f"data/phase2/manifests/{group}_integrity_check.json", {
            "valid_clips": [[str(root / row["source_h5"]), row["clip_key"]]
                            for row in group_rows + [train]],
            "source_integrity_file": integrity_path.relative_to(root).as_posix(),
            "source_integrity_sha256": digest(integrity_path),
            "integrity_scope": common["integrity_scope"],
        })
    report = {"eligible_episodes": len(by_episode), "development_episodes": count,
              "evaluation_episodes": needed - count, "train_scaffold": train,
              "artifacts": {name: digest(split_dir / name) for name in artifacts},
              "integrity_file": integrity_path.relative_to(root).as_posix(),
              "integrity_scope": common["integrity_scope"], "coverage_counts": dict(coverage_counts)}
    print(f"Frozen {count} development and {needed - count} evaluation episodes", flush=True)
    return report


def audit_dev_wds(root, directory, manifest_path, manifest, integrity_rows):
    """Check conversion metadata and the exact sample universe in each split."""
    metadata = json.loads((directory / "metadata_rank0.json").read_text())
    if Path(metadata["config"]["manifest_file"]).resolve() != manifest_path.resolve():
        raise ValueError("WDS metadata names a different conversion manifest")
    if metadata["config"]["seed"] != manifest["seed"]:
        raise ValueError("WDS conversion seed differs from the frozen manifest")
    if metadata["config"]["train_frac"] != -1.0 or metadata["config"]["max_clips"] != -1:
        raise ValueError("WDS metadata contains unexpected post-selection sampling")
    expected_test = set(manifest["test_clip_keys"])
    expected = {"test": expected_test, "train": set(manifest["include_clip_keys"]) - expected_test}
    shards = []
    final_directory = root / "data/phase2/processed/wds_dev"
    for split, keys in expected.items():
        counts = metadata[split]
        if any(counts.get(field) != len(keys) for field in
               ("processed_count", "global_selected_count", "worker_assigned_count")):
            raise ValueError(f"WDS {split} metadata counts disagree with the frozen manifest")
        actual_keys, all_members = set(), set()
        tar_paths = sorted((directory / split).glob("*.tar"))
        if not tar_paths:
            raise ValueError(f"Missing {split} WDS tar files")
        for path in tar_paths:
            if path.is_symlink():
                raise ValueError(f"Unexpected WDS tar symlink: {path}")
            with tarfile.open(path, "r:") as archive:
                for member in archive:
                    if not member.isfile() or "/" in member.name or member.name in all_members:
                        raise ValueError(f"Invalid or duplicate WDS member: {member.name}")
                    key, separator, extension = member.name.partition(".")
                    if not separator or not extension:
                        raise ValueError(f"Invalid WDS sample filename: {member.name}")
                    actual_keys.add(key)
                    all_members.add(member.name)
            relative = path.relative_to(directory)
            shards.append({"path": (final_directory / relative).relative_to(root).as_posix(),
                           "bytes": path.stat().st_size, "sha256": digest(path)})
        if actual_keys != keys:
            raise ValueError(f"WDS {split} sample keys do not exactly match the frozen manifest")
        expected_sources = {str(Path(filename).resolve()) for filename, clip in integrity_rows
                            if f"{Path(filename).stem}-{clip}" in keys}
        source_file = directory / f"{split}_source_paths_rank0.txt"
        if set(source_file.read_text().splitlines()) != expected_sources:
            raise ValueError(f"WDS {split} source-path record differs from the selected integrity index")
    return sorted(shards, key=lambda item: item["path"])


def link_confidence(source, destination):
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f"Conflicting confidence symlink; left untouched: {destination}")
    elif destination.exists():
        if not destination.is_file() or digest(destination) != digest(source):
            raise ValueError(f"Conflicting confidence file; left untouched: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(os.path.relpath(source, destination.parent))


def convert_dev(root, lock):
    manifest_path = root / "configs/splits/droid_dev_conversion_manifest.json"
    integrity_path = root / "data/phase2/manifests/dev_integrity_check.json"
    manifest = json.loads(manifest_path.read_text())
    integrity_rows = json.loads(integrity_path.read_text())["valid_clips"]
    include = manifest["include_clip_keys"]
    test = manifest["test_clip_keys"]
    if len(include) != len(set(include)) or len(test) != len(set(test)) or not set(test) < set(include):
        raise ValueError("Frozen development manifest has duplicate or invalid split keys")
    if len(test) != lock["selection"]["development_episodes"] or len(include) != len(test) + 1:
        raise ValueError("Development conversion must include five test clips and one train scaffold")
    actual_integrity_keys = [f"{Path(filename).stem}-{clip}" for filename, clip in integrity_rows]
    if len(actual_integrity_keys) != len(include) or set(actual_integrity_keys) != set(include):
        raise ValueError("Selected development integrity universe differs from its frozen manifest")
    dev_record = json.loads((root / "configs/splits/dev_episodes.json").read_text())
    eval_record = json.loads((root / "configs/splits/eval_episodes.json").read_text())
    if any(record["revision"] != lock["revision"] for record in (dev_record, eval_record, manifest["provenance"])):
        raise ValueError("Frozen split provenance has the wrong dataset revision")
    dev, evaluation = dev_record["episodes"], eval_record["episodes"]
    if set(test) != {row["wds_key"] for row in dev}:
        raise ValueError("Development WDS keys differ from the frozen development episodes")
    if {row["episode_id"] for row in dev} & {row["episode_id"] for row in evaluation}:
        raise ValueError("Development and evaluation episodes overlap")
    frozen_rows = dev + [manifest["provenance"]["train_scaffold"]]
    expected_rows = {(str((root / row["source_h5"]).resolve()), row["clip_key"]) for row in frozen_rows}
    if {(str(Path(filename).resolve()), clip) for filename, clip in integrity_rows} != expected_rows:
        raise ValueError("Integrity source paths differ from the frozen episode records")

    restored = root / "data/phase2/raw/restored"
    confidence = restored / lock["confidence_member"]
    restored_record = json.loads((root / "data/phase2/manifests/restored_members.json").read_text())
    if restored_record["dataset_revision"] != lock["revision"]:
        raise ValueError("Restored-file record has the wrong dataset revision")
    confidence_spec = next(item for item in restored_record["members"] if item["path"] == lock["confidence_member"])
    verify_file(confidence, confidence_spec)
    output = root / "data/phase2/processed/wds_dev"
    record_path = root / "logs/phase2/dev_conversion.json"
    if output.is_symlink():
        raise ValueError("Development WDS output must not be a symlink")
    if output.exists():
        if not record_path.is_file():
            raise ValueError("Existing WDS output has no completed conversion record; left untouched")
        previous = json.loads(record_path.read_text())
        shards = audit_dev_wds(root, output, manifest_path, manifest, integrity_rows)
        if shards != sorted(previous["shards"], key=lambda item: item["path"]):
            raise ValueError("Existing WDS tar hashes differ from their completed conversion record")
        if previous.get("manifest_sha256", digest(manifest_path)) != digest(manifest_path):
            raise ValueError("Frozen conversion manifest changed after WDS creation")
        link_confidence(confidence, output / "test/expert_confidence-seed=42.h5")
        print("Verified existing development WDS; conversion skipped", flush=True)
    else:
        restored_specs = {item["path"]: item for item in restored_record["members"]}
        for filename, _ in integrity_rows:
            source = Path(filename)
            relative = source.relative_to(restored).as_posix()
            verify_file(source, restored_specs[relative])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".wds_dev-", dir=output.parent) as temporary:
            staging = Path(temporary)
            command = [sys.executable, str(root / "PointWorld-data/convert_wds.py"),
                       "--input_dir", str(restored / "droid/flows-fs-optimized"),
                       "--output_dir", str(staging), "--domain", "droid", "--seed", str(manifest["seed"]),
                       "--manifest", str(manifest_path), "--integrity_check_file", str(integrity_path)]
            subprocess.run(command, cwd=root, check=True)
            shards = audit_dev_wds(root, staging, manifest_path, manifest, integrity_rows)
            link_confidence(confidence, staging / "test/expert_confidence-seed=42.h5")
            if output.exists():
                raise ValueError("Development output appeared during conversion; leaving it untouched")
            staging.rename(output)
        print("Created and verified development WDS", flush=True)
    record = {
        "schema_version": 1, "scope": "Development WDS conversion and exact-key audit",
        "test_clips": len(test), "train_scaffold_clips": len(include) - len(test),
        "train_scaffold_used_for_training": False, "evaluation_wds_converted": False,
        "manifest": manifest_path.relative_to(root).as_posix(), "manifest_sha256": digest(manifest_path),
        "integrity_index": integrity_path.relative_to(root).as_posix(),
        "integrity_index_sha256": digest(integrity_path), "shards": shards,
        "confidence_link": (output / "test/expert_confidence-seed=42.h5").relative_to(root).as_posix(),
        "confidence_source": confidence.relative_to(root).as_posix(),
        "confidence_sha256": confidence_spec["sha256"], "dataset_revision": lock["revision"],
    }
    write_json(record_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch only the locked metadata and two payloads")
    parser.add_argument("--restore", action="store_true", help="Safely restore the verified confidence and flow archives")
    parser.add_argument("--restore-confidence", action="store_true", help="Restore confidence while the flow archive downloads")
    parser.add_argument("--select", action="store_true", help="Scan restored H5 and freeze disjoint official-test subsets")
    parser.add_argument("--full-integrity", action="store_true", help="Use upstream default validation instead of its fastmode")
    parser.add_argument("--convert-dev", action="store_true", help="Create or verify development WDS only; never convert evaluation")
    args = parser.parse_args()
    lock = json.loads((ROOT / "configs/droid_subset.lock.json").read_text())
    if lock["schema_version"] != 1:
        parser.error("Unsupported subset lock schema")
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "repo_id": lock["repo_id"], "revision": lock["revision"], "shard_id": lock["shard_id"],
              "wds_conversion_validated": False, "model_evaluation_validated": False}
    try:
        report["packages"] = ensure_packages(ROOT, lock, args.download)
        if args.restore_confidence:
            if report["packages"]["confidence"]["status"] != "verified":
                raise ValueError("Confidence package is not available")
            report["confidence_restore"] = restore_archive(
                ROOT / "data/phase2/raw/packages" / lock["files"]["confidence"]["path"],
                ROOT / "data/phase2/raw/restored", [lock["confidence_member"]],
            )
            write_json(ROOT / "data/phase2/manifests/confidence_restored.json", {
                "dataset_revision": lock["revision"], "members": report["confidence_restore"],
            })
        if args.restore or args.select:
            if any(item["status"] != "verified" for item in report["packages"].values()):
                raise ValueError("Required packages are missing; finish the pinned downloads first")
        if args.restore:
            report["restore"] = restore(ROOT, lock)
        if args.select:
            report["selection"] = select(ROOT, lock, full_integrity=args.full_integrity)
        if args.convert_dev:
            report["dev_conversion"] = convert_dev(ROOT, lock)
            report["wds_conversion_validated"] = True
        report["status"] = "passed" if args.restore or args.select or args.restore_confidence or args.convert_dev else "packages_checked"
        returncode = 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], file=sys.stderr)
        returncode = 1
    write_json(ROOT / "logs/phase2/subset_preparation.json", report)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
