#!/usr/bin/env python3
"""Prepare a strictly episode-disjoint DROID training/validation split for Stage C.

Selects only official non-test clips whose episode_id is completely absent from
both configs/splits/dev_episodes.json (5 episodes) and
configs/splits/eval_episodes.json (20 episodes), preventing within-episode
temporal leakage.
"""

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_environment import save_report


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _evenly_spaced_subsample(rows: list[dict], max_count: int) -> list[dict]:
    if max_count <= 0 or len(rows) <= max_count:
        return list(rows)
    idx = np.linspace(0, len(rows) - 1, num=max_count, dtype=int).tolist()
    seen = []
    for i in idx:
        if i not in seen:
            seen.append(i)
    return [rows[i] for i in seen]


def _audit_wds(directory: Path, expected_train: set[str], expected_val: set[str]) -> list[dict]:
    meta_path = directory / "metadata_rank0.json"
    if not meta_path.is_file():
        raise ValueError(f"Missing WDS metadata at {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    shards = []
    for split, expected_keys in (("train", expected_train), ("test", expected_val)):
        counts = metadata[split]
        if any(counts.get(k) != len(expected_keys) for k in ("processed_count", "global_selected_count")):
            raise ValueError(f"WDS {split} metadata counts disagree with manifest")
        tar_paths = sorted((directory / split).glob("*.tar"))
        if not tar_paths:
            raise ValueError(f"No .tar shards found in {directory / split}")
        actual_keys = set()
        for tp in tar_paths:
            with tarfile.open(tp, "r:") as archive:
                for member in archive:
                    if member.isfile():
                        key, sep, _ = member.name.partition(".")
                        if sep:
                            actual_keys.add(key)
            shards.append({
                "path": tp.relative_to(ROOT).as_posix(),
                "bytes": tp.stat().st_size,
                "sha256": sha256(tp),
            })
        if actual_keys != expected_keys:
            raise ValueError(
                f"WDS {split} keys mismatch: expected={len(expected_keys)}, actual={len(actual_keys)}"
            )
    return sorted(shards, key=lambda x: x["path"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-episodes", type=int, default=5)
    parser.add_argument("--max-clips-per-episode", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Rebuild manifests and WDS even if present.")
    cli = parser.parse_args()

    lock = json.loads((ROOT / "configs/droid_subset.lock.json").read_text(encoding="utf-8"))
    paper_manifest = json.loads((ROOT / lock["paper_manifest"]["path"]).read_text(encoding="utf-8"))
    official_test = set(paper_manifest["test_clip_keys"])

    dev_eps = json.loads((ROOT / "configs/splits/dev_episodes.json").read_text(encoding="utf-8"))["episodes"]
    eval_eps = json.loads((ROOT / "configs/splits/eval_episodes.json").read_text(encoding="utf-8"))["episodes"]
    dev_ep_ids = {row["episode_id"] for row in dev_eps}
    eval_ep_ids = {row["episode_id"] for row in eval_eps}
    held_out_ep_ids = dev_ep_ids | eval_ep_ids
    if len(dev_ep_ids & eval_ep_ids) != 0:
        raise AssertionError("Dev and Eval episode sets overlap")

    integrity = json.loads((ROOT / "data/phase2/manifests/integrity_check.json").read_text(encoding="utf-8"))
    valid_clips = integrity["valid_clips"]

    by_episode: dict[str, list[dict]] = {}
    excluded_same_episode = 0
    excluded_official_test = 0
    for h5_str, clip_key in valid_clips:
        h5_path = Path(h5_str)
        episode_id = h5_path.stem.removesuffix("_flows")
        official_clip_id = f"{episode_id}-{clip_key}"
        if official_clip_id in official_test:
            excluded_official_test += 1
            continue
        if episode_id in held_out_ep_ids:
            excluded_same_episode += 1
            continue
        row = {
            "episode_id": episode_id,
            "clip_key": clip_key,
            "official_clip_id": official_clip_id,
            "wds_key": f"{h5_path.stem}-{clip_key}",
            "source_h5": h5_path.relative_to(ROOT).as_posix(),
            "source_shard": lock["shard_id"],
        }
        by_episode.setdefault(episode_id, []).append(row)

    for ep_id in by_episode:
        by_episode[ep_id].sort(key=lambda r: tuple(int(x) for x in r["clip_key"].split(":")))

    disjoint_ep_ids = sorted(by_episode.keys())
    if len(disjoint_ep_ids) <= cli.val_episodes:
        raise ValueError(f"Not enough disjoint episodes ({len(disjoint_ep_ids)}) for val={cli.val_episodes}")

    # Hard leak guard
    assert len(set(disjoint_ep_ids) & dev_ep_ids) == 0, "Leak with dev_episodes"
    assert len(set(disjoint_ep_ids) & eval_ep_ids) == 0, "Leak with eval_episodes"

    rng = random.Random(int(cli.seed))
    shuffled_eps = list(disjoint_ep_ids)
    rng.shuffle(shuffled_eps)
    val_ep_ids = sorted(shuffled_eps[: cli.val_episodes])
    train_ep_ids = sorted(shuffled_eps[cli.val_episodes :])

    train_clips: list[dict] = []
    val_clips: list[dict] = []
    for ep_id in train_ep_ids:
        train_clips.extend(_evenly_spaced_subsample(by_episode[ep_id], cli.max_clips_per_episode))
    for ep_id in val_ep_ids:
        val_clips.extend(_evenly_spaced_subsample(by_episode[ep_id], cli.max_clips_per_episode))

    assert len({c["episode_id"] for c in train_clips} & {c["episode_id"] for c in val_clips}) == 0
    assert len({c["episode_id"] for c in train_clips + val_clips} & held_out_ep_ids) == 0

    split_manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "stageC_router_disjoint_train_val",
        "repo_id": lock["repo_id"],
        "revision": lock["revision"],
        "seed": int(cli.seed),
        "max_clips_per_episode": int(cli.max_clips_per_episode),
        "disjointness_verified": True,
        "overlap_with_dev_episodes": 0,
        "overlap_with_eval_episodes": 0,
        "excluded_official_test_clips": excluded_official_test,
        "excluded_same_episode_non_test_clips": excluded_same_episode,
        "total_disjoint_episodes_available": len(disjoint_ep_ids),
        "total_disjoint_clips_available": sum(len(v) for v in by_episode.values()),
        "train_episode_count": len(train_ep_ids),
        "val_episode_count": len(val_ep_ids),
        "train_clip_count": len(train_clips),
        "val_clip_count": len(val_clips),
        "train_episodes": train_ep_ids,
        "val_episodes": val_ep_ids,
        "train_clips": train_clips,
        "val_clips": val_clips,
    }
    split_manifest_path = ROOT / "configs/splits/router_train_clips.json"
    split_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    split_manifest_path.write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    phase4_manifests = ROOT / "data/phase4/manifests"
    phase4_manifests.mkdir(parents=True, exist_ok=True)
    all_selected = train_clips + val_clips
    integrity_out_path = phase4_manifests / "router_train_integrity.json"
    integrity_out = {
        "valid_clips": [[str(ROOT / row["source_h5"]), row["clip_key"]] for row in all_selected],
        "source_integrity_file": "data/phase2/manifests/integrity_check.json",
    }
    integrity_out_path.write_text(json.dumps(integrity_out, indent=2) + "\n", encoding="utf-8")

    wds_manifest_path = phase4_manifests / "router_wds_conversion_manifest.json"
    wds_manifest = {
        "schema_version": "wds_manifest.v1",
        "domain": "droid",
        "seed": int(cli.seed),
        "include_clip_keys": sorted(row["wds_key"] for row in all_selected),
        "test_clip_keys": sorted(row["wds_key"] for row in val_clips),
        "stats": {
            "num_selected_total": len(all_selected),
            "num_selected_train": len(train_clips),
            "num_selected_val": len(val_clips),
        },
    }
    wds_manifest_path.write_text(json.dumps(wds_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    expected_train = {row["wds_key"] for row in train_clips}
    expected_val = {row["wds_key"] for row in val_clips}

    wds_dir = ROOT / "data/phase4/processed/wds_router_train"
    record_path = ROOT / "logs/phase4/router_wds_conversion.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)

    restored_flow_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"
    need_convert = cli.force or not wds_dir.exists() or not record_path.is_file()
    if not need_convert:
        try:
            shards = _audit_wds(wds_dir, expected_train, expected_val)
            prev = json.loads(record_path.read_text(encoding="utf-8"))
            if shards != prev.get("shards") or prev.get("manifest_sha256") != sha256(wds_manifest_path):
                need_convert = True
            else:
                print("Verified existing disjoint router WDS; conversion skipped.", flush=True)
        except Exception:
            need_convert = True

    if need_convert:
        if wds_dir.exists():
            import shutil
            shutil.rmtree(wds_dir)
        wds_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".wds_router-", dir=wds_dir.parent) as tmp_dir:
            staging = Path(tmp_dir)
            cmd = [
                sys.executable,
                str(ROOT / "PointWorld-data/convert_wds.py"),
                "--input_dir",
                str(restored_flow_dir),
                "--output_dir",
                str(staging),
                "--domain",
                "droid",
                "--seed",
                str(cli.seed),
                "--maxsize",
                str(10**9),
                "--manifest",
                str(wds_manifest_path),
                "--integrity_check_file",
                str(integrity_out_path),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
            shards = _audit_wds(staging, expected_train, expected_val)
            staging.rename(wds_dir)
        print("Created and verified disjoint router training/validation WDS.", flush=True)

    conv_record = {
        "schema_version": 1,
        "manifest": wds_manifest_path.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256(wds_manifest_path),
        "integrity_index": integrity_out_path.relative_to(ROOT).as_posix(),
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "train_episodes": len(train_ep_ids),
        "val_episodes": len(val_ep_ids),
        "shards": shards,
    }
    record_path.write_text(json.dumps(conv_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary_path = ROOT / "results/stageC/train_split_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    save_report(
        summary_path,
        {
            "schema_version": 1,
            "stage": "stageC_train_split",
            "generated_at_utc": split_manifest["generated_at_utc"],
            "disjointness_verified": True,
            "overlap_with_dev_episodes": 0,
            "overlap_with_eval_episodes": 0,
            "excluded_official_test_clips": excluded_official_test,
            "excluded_same_episode_non_test_clips": excluded_same_episode,
            "total_disjoint_episodes_available": len(disjoint_ep_ids),
            "total_disjoint_clips_available": split_manifest["total_disjoint_clips_available"],
            "train_episode_count": len(train_ep_ids),
            "val_episode_count": len(val_ep_ids),
            "train_clip_count": len(train_clips),
            "val_clip_count": len(val_clips),
            "wds_dir": wds_dir.relative_to(ROOT).as_posix(),
            "shards_count": len(shards),
        },
    )
    print(
        f"Stage C disjoint split ready: {len(train_ep_ids)} train eps ({len(train_clips)} clips), "
        f"{len(val_ep_ids)} val eps ({len(val_clips)} clips), 0 dev/eval overlap.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
