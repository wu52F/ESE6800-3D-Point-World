#!/usr/bin/env python3
"""Download, SHA-verify, restore, and index the multi-lab PointWorld-DROID dataset.

Separates network download (--download) from local extraction and multi-chunk split
inventory (--restore) so extraction and verification run cleanly offline.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_droid_subset import digest, relative_path, restore_archive, verify_file, write_json


def load_lock(lock_path: Path) -> dict:
    return json.loads(lock_path.read_text(encoding="utf-8"))


def download_shards(root: Path, lock: dict, max_workers: int = 4) -> dict:
    packages_dir = root / "data/phase2/raw/packages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root / "cache/huggingface"))
    from huggingface_hub import hf_hub_download

    def _fetch_one(shard: dict) -> tuple[str, dict]:
        sid = shard["shard_id"]
        rel = relative_path(shard["remote_path"])
        local_path = packages_dir / rel
        spec = {
            "path": shard["remote_path"],
            "size_bytes": shard["size_bytes"],
            "sha256": shard["sha256"],
        }
        if not local_path.is_file() or local_path.stat().st_size != shard["size_bytes"]:
            print(f"[download] Fetching {sid} ({shard['size_bytes'] / 1e9:.2f} GB) ...", flush=True)
            fetched = Path(
                hf_hub_download(
                    repo_id=lock["repo_id"],
                    repo_type="dataset",
                    revision=lock["revision"],
                    filename=shard["remote_path"],
                    local_dir=str(packages_dir),
                )
            )
            if fetched.resolve() != local_path.resolve():
                raise RuntimeError(f"Unexpected download location: {fetched} != {local_path}")
        rec = verify_file(local_path, spec)
        print(f"[verified] {sid}: {local_path.stat().st_size / 1e9:.2f} GB sha256 OK", flush=True)
        return sid, rec

    verified = {}
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = {pool.submit(_fetch_one, shard): shard["shard_id"] for shard in lock["shards"]}
        for fut in as_completed(futures):
            sid, rec = fut.result()
            verified[sid] = rec
    return verified


def restore_and_inventory(root: Path, lock: dict) -> dict:
    import h5py

    packages_dir = root / "data/phase2/raw/packages"
    restored_dir = root / "data/phase2/raw/restored"
    restored_dir.mkdir(parents=True, exist_ok=True)

    index_path = packages_dir / relative_path(lock["index"]["path"])
    verify_file(index_path, lock["index"])
    shards_index = {s["shard_id"]: s for s in json.loads(index_path.read_text(encoding="utf-8"))["shards"]}

    paper_manifest = json.loads(
        (root / "PointWorld-data/manifests/droid_paper_split_manifest.json").read_text(encoding="utf-8")
    )
    test_clip_keys = set(paper_manifest["test_clip_keys"])
    episodes_with_any_test_clip = {k.rsplit("-", 1)[0] for k in test_clip_keys}

    restored_shards = []
    for shard in lock["shards"]:
        sid = shard["shard_id"]
        archive_path = packages_dir / relative_path(shard["remote_path"])
        if not archive_path.is_file():
            print(f"[skip] {sid} package not downloaded yet", flush=True)
            continue
        verify_file(archive_path, {"path": shard["remote_path"], "size_bytes": shard["size_bytes"], "sha256": shard["sha256"]})
        members = shards_index[sid]["members"]
        missing_members = [m for m in members if not (restored_dir / relative_path(m)).is_file()]
        if missing_members:
            print(f"[restore] Extracting {sid} ({len(members)} episodes) ...", flush=True)
            restore_archive(archive_path, restored_dir, members)
        else:
            print(f"[cached] {sid} ({len(members)} episodes already restored)", flush=True)
        restored_shards.append(sid)

    # Scan all restored H5 episodes for 1/2/3/4-chunk chains & lab distribution
    h5_files = sorted((restored_dir / "droid/flows-fs-optimized").glob("*_flows.h5"))
    lab_counts = Counter()
    pure_train_episodes = []
    heldout_pool_episodes = []
    chain_stats = {
        "pure_train": {"1chunk": 0, "2chunk": 0, "3chunk": 0, "4chunk": 0},
        "official_all_chunks_test": {"1chunk": 0, "2chunk": 0, "3chunk": 0, "4chunk": 0},
        "heldout_episode_chains": {"1chunk": 0, "2chunk": 0, "3chunk": 0, "4chunk": 0},
    }

    for h5_path in h5_files:
        ep_id = h5_path.name[: -len("_flows.h5")]
        lab = ep_id.split("+", 1)[0]
        lab_counts[lab] += 1
        is_pure_train = ep_id not in episodes_with_any_test_clip
        if is_pure_train:
            pure_train_episodes.append(ep_id)
        else:
            heldout_pool_episodes.append(ep_id)

        with h5py.File(h5_path, "r") as handle:
            starts = sorted(
                int(k.split(":")[0])
                for k in handle.keys()
                if ":" in k and (int(k.split(":")[1]) - int(k.split(":")[0]) == 11)
            )
        start_set = set(starts)
        bucket = "pure_train" if is_pure_train else "heldout_episode_chains"
        for s in starts:
            chain_stats[bucket]["1chunk"] += 1
            if (s + 10) in start_set:
                chain_stats[bucket]["2chunk"] += 1
                if (s + 20) in start_set:
                    chain_stats[bucket]["3chunk"] += 1
                    if (s + 30) in start_set:
                        chain_stats[bucket]["4chunk"] += 1

            # Check strict all-chunks-in-official-test_clip_keys
            k1 = f"{ep_id}-{s}:{s+11}"
            if k1 in test_clip_keys:
                chain_stats["official_all_chunks_test"]["1chunk"] += 1
                k2 = f"{ep_id}-{s+10}:{s+21}"
                if (s + 10) in start_set and k2 in test_clip_keys:
                    chain_stats["official_all_chunks_test"]["2chunk"] += 1
                    k3 = f"{ep_id}-{s+20}:{s+31}"
                    if (s + 20) in start_set and k3 in test_clip_keys:
                        chain_stats["official_all_chunks_test"]["3chunk"] += 1
                        k4 = f"{ep_id}-{s+30}:{s+41}"
                        if (s + 30) in start_set and k4 in test_clip_keys:
                            chain_stats["official_all_chunks_test"]["4chunk"] += 1

    summary = {
        "schema_version": 1,
        "dataset_revision": lock["revision"],
        "restored_shards": restored_shards,
        "total_episodes": len(h5_files),
        "num_labs": len(lab_counts),
        "lab_episode_counts": dict(sorted(lab_counts.items())),
        "pure_train_episode_count": len(pure_train_episodes),
        "heldout_pool_episode_count": len(heldout_pool_episodes),
        "chain_counts": chain_stats,
    }
    out_path = root / "data/phase2/manifests/multichunk_inventory.json"
    write_json(out_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/multichunk_dataset.lock.json")
    parser.add_argument("--download", action="store_true", help="Download missing shard archives from HuggingFace.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent shard download threads.")
    parser.add_argument("--restore", action="store_true", help="Restore downloaded archives and build inventory.")
    args = parser.parse_args()

    lock = load_lock(args.lock)
    if args.download:
        download_shards(ROOT, lock, max_workers=args.workers)
    if args.restore:
        restore_and_inventory(ROOT, lock)
    if not args.download and not args.restore:
        parser.error("Specify --download and/or --restore")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
