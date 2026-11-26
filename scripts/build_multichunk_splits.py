#!/usr/bin/env python3
"""Freeze multi-lab episode-disjoint splits, build WDS shards, and populate confidence masks."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def ensure_integrity_index(root: Path, workers: int = 4) -> Path:
    integrity_path = root / "data/phase2/manifests/multichunk_integrity_check.json"
    if integrity_path.is_file():
        return integrity_path
    flow_dir = root / "data/phase2/raw/restored/droid/flows-fs-optimized"
    cmd = [
        sys.executable,
        str(root / "PointWorld-data/data_integrity_check.py"),
        "--input_dir",
        str(flow_dir),
        "--domain",
        "droid",
        "--num_mp_workers",
        str(workers),
        "--fastmode",
        "--output_file",
        str(integrity_path),
    ]
    subprocess.run(cmd, cwd=root / "PointWorld-data", check=True)
    return integrity_path


def _inspect_chain_motion(h5_path: Path, starts: list[int]) -> tuple[bool, int, float]:
    """Quick world-frame validity and mover check directly on restored H5."""
    with h5py.File(h5_path, "r") as handle:
        cams = [c for c in handle[f"{starts[0]}:{starts[0]+11}"].keys() if c.startswith("camera_")]
        if not cams:
            return False, 0, 0.0
        chunk_w0, chunk_w10 = [], []
        for s in starts:
            grp = handle[f"{s}:{s+11}"]
            pts0, pts10, masks = [], [], []
            for cam in cams:
                cg = grp[cam]
                sf = cg["scene_flows"]
                m0 = cg["scene_depth_valid_mask"][0] & cg["scene_visibility"][0]
                m10 = cg["scene_depth_valid_mask"][10] & cg["scene_visibility"][10]
                valid = m0 & m10
                if valid.sum() == 0:
                    continue
                pts0.append(sf[0][valid].astype(np.float32))
                pts10.append(sf[10][valid].astype(np.float32))
            if not pts0:
                return False, 0, 0.0
            w0 = np.concatenate(pts0, axis=0)
            w10 = np.concatenate(pts10, axis=0)
            finite = np.isfinite(w0).all(axis=-1) & np.isfinite(w10).all(axis=-1)
            w0, w10 = w0[finite], w10[finite]
            if w0.shape[0] < 200:
                return False, 0, 0.0
            chunk_w0.append(w0)
            chunk_w10.append(w10)

        # Estimate cumulative motion across chunks via sampled NN forward tracking
        rng = np.random.RandomState(42)
        idx0 = rng.choice(chunk_w0[0].shape[0], size=min(1500, chunk_w0[0].shape[0]), replace=False)
        cur = chunk_w10[0][idx0].copy()
        orig = chunk_w0[0][idx0].copy()
        alive = np.ones(cur.shape[0], dtype=bool)
        for m in range(1, len(starts)):
            from scipy.spatial import cKDTree

            tree = cKDTree(chunk_w0[m])
            d, nn = tree.query(cur[alive], k=1)
            keep_sub = d < 0.02
            next_pts = cur.copy()
            alive_idx = np.where(alive)[0]
            matched_idx = alive_idx[keep_sub]
            matched_nn = nn[keep_sub]
            next_pts[matched_idx] = chunk_w10[m][matched_nn]
            alive[alive_idx[~keep_sub]] = False
            cur = next_pts

        if alive.sum() < 50:
            return False, 0, 0.0
        total_disp = np.linalg.norm(cur[alive] - orig[alive], axis=-1)
        movers = int((total_disp > 0.015).sum())
        max_p95 = float(np.percentile(total_disp, 95)) * 100.0
        return (movers >= 30 and max_p95 >= 2.5), movers, max_p95


def _stratified_select(candidates: list[dict], target_count: int, seed: int) -> list[dict]:
    """Select candidate records balanced across labs and test-chunk overlap."""
    rng = random.Random(seed)
    by_lab = defaultdict(list)
    for row in candidates:
        by_lab[row["lab"]].append(row)
    for lab in sorted(by_lab):
        by_lab[lab].sort(key=lambda r: (r["episode_id"], tuple(r["starts"])))
        rng.shuffle(by_lab[lab])
        # Sort by official-test coverage descending while keeping shuffled tie-break
        by_lab[lab].sort(key=lambda r: -r["official_test_chunks"])

    selected = []
    labs = sorted(by_lab.keys())
    rng.shuffle(labs)
    while len(selected) < target_count and any(by_lab[l] for l in labs):
        for lab in labs:
            if by_lab[lab] and len(selected) < target_count:
                selected.append(by_lab[lab].pop(0))
    return sorted(selected, key=lambda r: r["episode_id"])


def build_splits(root: Path, seed: int = 42, dev_count: int = 8, eval_count: int = 32) -> dict:
    split_path = root / "configs/splits/multichunk_splits.json"
    integrity_path = ensure_integrity_index(root)
    valid_clips = json.loads(integrity_path.read_text(encoding="utf-8"))["valid_clips"]

    ep_to_h5: dict[str, Path] = {}
    ep_to_starts: dict[str, set[int]] = defaultdict(set)
    clip_lookup: dict[tuple[str, str], str] = {}
    for h5_str, clip_key in valid_clips:
        hp = Path(h5_str)
        ep = hp.stem.removesuffix("_flows")
        ep_to_h5[ep] = hp
        s, e = map(int, clip_key.split(":"))
        if e - s == 11:
            ep_to_starts[ep].add(s)
        clip_lookup[(ep, clip_key)] = h5_str

    paper_manifest = json.loads(
        (root / "PointWorld-data/manifests/droid_paper_split_manifest.json").read_text(encoding="utf-8")
    )
    test_clip_keys = set(paper_manifest["test_clip_keys"])
    episodes_with_test = {k.rsplit("-", 1)[0] for k in test_clip_keys}

    # 1. Pure-train episodes -> stratified train / val split (233 episodes total)
    pure_train_eps = sorted(ep for ep in ep_to_h5 if ep not in episodes_with_test)
    rng = random.Random(seed)
    by_lab_pure = defaultdict(list)
    for ep in pure_train_eps:
        by_lab_pure[ep.split("+", 1)[0]].append(ep)
    train_eps, val_eps = [], []
    for lab in sorted(by_lab_pure):
        eps = sorted(by_lab_pure[lab])
        rng.shuffle(eps)
        n_val = 1 if len(eps) >= 6 and lab != "IPRL" else (max(1, round(len(eps) * 0.12)) if len(eps) >= 6 else 0)
        val_eps.extend(eps[:n_val])
        train_eps.extend(eps[n_val:])
    # Target ~28 val episodes
    train_eps.sort()
    val_eps.sort()

    def _chains_for_ep(ep: str) -> dict[str, list[int]]:
        sset = ep_to_starts[ep]
        s_sorted = sorted(sset)
        return {
            "2chunk": [s for s in s_sorted if (s + 10) in sset],
            "3chunk": [s for s in s_sorted if (s + 10) in sset and (s + 20) in sset],
            "4chunk": [s for s in s_sorted if (s + 10) in sset and (s + 20) in sset and (s + 30) in sset],
        }

    # 2. Held-out episodes -> find valid active 4-chunk chains + strict all-in-test 3/4-chunk chains
    heldout_eps = sorted(ep for ep in ep_to_h5 if ep in episodes_with_test)
    strict_4chunk_rows = []
    strict_3chunk_rows = []
    primary_4chunk_by_ep: dict[str, dict] = {}

    for ep in heldout_eps:
        sset = ep_to_starts[ep]
        hp = ep_to_h5[ep]
        lab = ep.split("+", 1)[0]

        # Check strict 3-chunk & 4-chunk chains first
        for s in sorted(sset):
            keys3 = [f"{ep}-{s+10*m}:{s+10*m+11}" for m in range(3)]
            if (s + 10) in sset and (s + 20) in sset and all(k in test_clip_keys for k in keys3):
                ok3, mov3, p95_3 = _inspect_chain_motion(hp, [s, s + 10, s + 20])
                if ok3:
                    strict_3chunk_rows.append({
                        "episode_id": ep,
                        "lab": lab,
                        "source_h5": hp.relative_to(root).as_posix(),
                        "starts": [s, s + 10, s + 20],
                        "clip_keys": [f"{s+10*m}:{s+10*m+11}" for m in range(3)],
                        "wds_keys": [f"{ep}_flows-{s+10*m}:{s+10*m+11}" for m in range(3)],
                        "official_test_chunks": 3,
                        "est_movers": mov3,
                        "est_p95_disp_cm": round(p95_3, 2),
                    })
                    if (s + 30) in sset and f"{ep}-{s+30}:{s+41}" in test_clip_keys:
                        ok4, mov4, p95_4 = _inspect_chain_motion(hp, [s, s + 10, s + 20, s + 30])
                        if ok4:
                            strict_4chunk_rows.append({
                                "episode_id": ep,
                                "lab": lab,
                                "source_h5": hp.relative_to(root).as_posix(),
                                "starts": [s, s + 10, s + 20, s + 30],
                                "clip_keys": [f"{s+10*m}:{s+10*m+11}" for m in range(4)],
                                "wds_keys": [f"{ep}_flows-{s+10*m}:{s+10*m+11}" for m in range(4)],
                                "official_test_chunks": 4,
                                "est_movers": mov4,
                                "est_p95_disp_cm": round(p95_4, 2),
                            })

        # Candidate primary 4-chunk chains starting on an official test clip
        cand_4 = []
        for s in sorted(sset):
            if not all((s + 10 * m) in sset for m in range(4)):
                continue
            keys4 = [f"{ep}-{s+10*m}:{s+10*m+11}" for m in range(4)]
            if keys4[0] not in test_clip_keys:
                continue
            n_in_test = sum(k in test_clip_keys for k in keys4)
            ok, mov, p95 = _inspect_chain_motion(hp, [s, s + 10, s + 20, s + 30])
            if ok:
                cand_4.append((n_in_test, mov, p95, s))
        if cand_4:
            cand_4.sort(key=lambda x: (-x[0], -x[1], x[3]))
            n_in_test, mov, p95, best_s = cand_4[0]
            primary_4chunk_by_ep[ep] = {
                "episode_id": ep,
                "lab": lab,
                "source_h5": hp.relative_to(root).as_posix(),
                "starts": [best_s + 10 * m for m in range(4)],
                "clip_keys": [f"{best_s+10*m}:{best_s+10*m+11}" for m in range(4)],
                "wds_keys": [f"{ep}_flows-{best_s+10*m}:{best_s+10*m+11}" for m in range(4)],
                "official_test_chunks": int(n_in_test),
                "est_movers": int(mov),
                "est_p95_disp_cm": round(float(p95), 2),
            }

    print(f"Held-out episodes with active valid 4-chunk chains: {len(primary_4chunk_by_ep)}")
    print(f"Strict all-in-test 3-chunk active chains: {len(strict_3chunk_rows)} | 4-chunk active chains: {len(strict_4chunk_rows)}")

    # Ensure every episode appearing in strict_3chunk / strict_4chunk is assigned to eval (never dev)
    forced_eval_eps = {r["episode_id"] for r in strict_3chunk_rows} | {r["episode_id"] for r in strict_4chunk_rows}
    dev_candidates = [v for ep, v in primary_4chunk_by_ep.items() if ep not in forced_eval_eps]
    dev_chains = _stratified_select(dev_candidates, dev_count, seed=seed)
    dev_eps = {r["episode_id"] for r in dev_chains}

    # For eval_chains: prioritize forced_eval_eps that have 4-chunk chains, then fill up to eval_count
    eval_forced = [primary_4chunk_by_ep[ep] for ep in sorted(forced_eval_eps) if ep in primary_4chunk_by_ep]
    remaining_eval_cands = [
        v for ep, v in primary_4chunk_by_ep.items() if ep not in dev_eps and ep not in forced_eval_eps
    ]
    need_more = max(0, eval_count - len(eval_forced))
    eval_chains = sorted(eval_forced + _stratified_select(remaining_eval_cands, need_more, seed=seed + 1), key=lambda r: r["episode_id"])

    # Scaffold train clip (disjoint pure_train clip so convert_wds train shard >= 1 MB)
    scaff_ep = train_eps[0]
    scaff_s = sorted(ep_to_starts[scaff_ep])[0]
    scaffold = {
        "episode_id": scaff_ep,
        "clip_key": f"{scaff_s}:{scaff_s+11}",
        "wds_key": f"{scaff_ep}_flows-{scaff_s}:{scaff_s+11}",
        "source_h5": ep_to_h5[scaff_ep].relative_to(root).as_posix(),
    }

    split_data = {
        "schema_version": 1,
        "seed": seed,
        "pure_train_episodes": {
            "train": [{"episode_id": ep, "lab": ep.split("+", 1)[0], "source_h5": ep_to_h5[ep].relative_to(root).as_posix(), **_chains_for_ep(ep)} for ep in train_eps],
            "val": [{"episode_id": ep, "lab": ep.split("+", 1)[0], "source_h5": ep_to_h5[ep].relative_to(root).as_posix(), **_chains_for_ep(ep)} for ep in val_eps],
        },
        "scaffold_train_clip": scaffold,
        "multichunk_dev_chains": dev_chains,
        "multichunk_eval_chains": eval_chains,
        "strict_official_3chunk_chains": strict_3chunk_rows,
        "strict_official_4chunk_chains": strict_4chunk_rows,
        "stats": {
            "pure_train_episodes": len(train_eps),
            "pure_val_episodes": len(val_eps),
            "dev_chains": len(dev_chains),
            "eval_chains": len(eval_chains),
            "eval_labs": sorted({r["lab"] for r in eval_chains}),
            "strict_official_3chunk_chains": len(strict_3chunk_rows),
            "strict_official_4chunk_chains": len(strict_4chunk_rows),
        },
    }
    write_json(split_path, split_data)
    print(f"Wrote {split_path}: eval_chains={len(eval_chains)} across {len(split_data['stats']['eval_labs'])} labs")
    return split_data


def _convert_group_to_wds(root: Path, group: str, chains: list[dict], extra_chains: list[dict], scaffold: dict) -> Path:
    out_dir = root / f"data/phase2/processed/wds_multichunk_{group}"
    wds_keys = []
    integrity_rows = []
    seen_wds = set()
    for row in [*chains, *extra_chains]:
        h5_abs = str((root / row["source_h5"]).resolve())
        for ck, wk in zip(row["clip_keys"], row["wds_keys"]):
            if wk not in seen_wds:
                seen_wds.add(wk)
                wds_keys.append(wk)
                integrity_rows.append([h5_abs, ck])

    scaff_h5_abs = str((root / scaffold["source_h5"]).resolve())
    scaff_wk = scaffold["wds_key"]
    assert scaff_wk not in seen_wds
    integrity_rows.append([scaff_h5_abs, scaffold["clip_key"]])

    manifest_path = root / f"data/phase2/manifests/multichunk_{group}_wds_manifest.json"
    integ_path = root / f"data/phase2/manifests/multichunk_{group}_integrity.json"
    write_json(
        manifest_path,
        {
            "schema_version": "wds_manifest.v1",
            "domain": "droid",
            "seed": 42,
            "include_clip_keys": sorted([*wds_keys, scaff_wk]),
            "test_clip_keys": sorted(wds_keys),
            "stats": {"num_selected_total": len(wds_keys) + 1, "num_selected_test": len(wds_keys)},
        },
    )
    write_json(
        integ_path,
        {
            "valid_clips": integrity_rows,
            "stats": {"total_files": len({r[0] for r in integrity_rows}), "valid_clips": len(integrity_rows)},
        },
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable,
        str(root / "PointWorld-data/convert_wds.py"),
        "--input_dir",
        str(root / "data/phase2/raw/restored/droid/flows-fs-optimized"),
        "--output_dir",
        str(out_dir),
        "--domain",
        "droid",
        "--integrity_check_file",
        str(integ_path),
        "--manifest",
        str(manifest_path),
        "--seed",
        "42",
    ]
    subprocess.run(cmd, cwd=root / "PointWorld-data", check=True)
    for split in ("train", "test"):
        tars = sorted((out_dir / split).glob("*.tar"))
        assert tars and all(t.stat().st_size >= 1048576 for t in tars), f"{split} tar < 1MB in {out_dir}"
    return out_dir


def _populate_confidence_h5(root: Path, wds_dir: Path, model, args) -> None:
    """Copy upstream expert confidence where present and generate missing continuation clips."""
    from dataset_components.dataloader import build_dataloader
    from evaluation.annotation import ConfidenceHelper
    from experiment.pointworld_adapter import initial_observation_pipeline
    from experiment.sparse_coalesce import DeterministicSparseConvolution

    upstream_conf_path = root / "data/phase2/raw/restored/droid/confidence/expert_confidence-seed=42.h5"
    target_conf_path = wds_dir / "test" / f"expert_confidence-seed={args.seed}.h5"
    target_conf_path.parent.mkdir(parents=True, exist_ok=True)
    if target_conf_path.exists():
        target_conf_path.unlink()

    manifest_path = root / f"data/phase2/manifests/{wds_dir.name.replace('wds_', '')}_wds_manifest.json"
    test_keys = json.loads(manifest_path.read_text(encoding="utf-8"))["test_clip_keys"]

    copied = 0
    missing_keys = set()
    with h5py.File(upstream_conf_path, "r") as src, h5py.File(target_conf_path, "w") as dst:
        dst.attrs["seed"] = int(args.seed)
        dst.attrs["dataset_dir"] = str(wds_dir)
        dst.attrs["split"] = "test"
        for wk in test_keys:
            ep_flows, clip = wk.rsplit("-", 1)
            official_key = f"{ep_flows.removesuffix('_flows')}-{clip}"
            if official_key in src:
                src.copy(official_key, dst, name=wk)
                copied += 1
            elif wk in src:
                src.copy(wk, dst, name=wk)
                copied += 1
            else:
                missing_keys.add(wk)

    print(f"[{wds_dir.name}] Copied {copied} upstream confidence groups; annotating {len(missing_keys)} continuation clips ...", flush=True)

    args.data_dirs = [str(wds_dir.resolve())]
    helper = ConfidenceHelper(args, "cuda", {"droid": str(wds_dir.resolve())}, [], None, model)

    if missing_keys:
        with h5py.File(target_conf_path, "a") as dst:
            with torch.inference_mode(), DeterministicSparseConvolution(model), initial_observation_pipeline():
                dl, _ = build_dataloader(args, mode="test")
                seen_count = 0
                for batch in dl:
                    key = str(batch["__key__"][0])
                    if key in missing_keys:
                        tb = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(tb, training=False)
                        conf = out["confidence"][0].detach().cpu().numpy()  # (T, Npad)
                        exists = batch["scene_exists"][0].detach().cpu().numpy().astype(bool)
                        Ns = int(exists.any(axis=0).sum())
                        conf_trim = conf[:, :Ns]
                        valid_mask = exists[:, :Ns]
                        keep_frac = float(np.clip(args.confidence_thres, 0.0, 1.0))
                        quantile = max(0.0, 1.0 - keep_frac)
                        thr = float(np.quantile(conf_trim[valid_mask], quantile))
                        low_mask = valid_mask & (conf_trim < thr)

                        shift = batch["__shift_amount__"][0].detach().cpu().numpy()
                        world_np = batch["scene_flows"][0, :, :Ns, :].detach().cpu().numpy() - shift

                        grp = dst.require_group(key)
                        vox_grp = grp.create_group("low_confidence_voxels")
                        low_counts_total = 0
                        empty_vox = np.empty((0, 3), dtype=np.int32)
                        for t in range(conf_trim.shape[0]):
                            low_t = low_mask[t]
                            if not low_t.any():
                                vox_grp.create_dataset(f"t{t:03d}", data=empty_vox, dtype="i4")
                                continue
                            low_vox = helper._voxelize_world_points(world_np[t][low_t]).astype(np.int32, copy=False)
                            low_counts_total += low_vox.shape[0]
                            if low_vox.size == 0:
                                vox_grp.create_dataset(f"t{t:03d}", data=empty_vox, dtype="i4")
                            else:
                                vox_grp.create_dataset(f"t{t:03d}", data=low_vox, compression="gzip", dtype="i4")

                        grp.attrs["mask_version"] = 3
                        grp.attrs["grid_size"] = float(args.grid_size)
                        grp.attrs["confidence_keep_frac"] = keep_frac
                        grp.attrs["confidence_threshold"] = thr
                        grp.attrs["num_low_voxels"] = int(low_counts_total)
                        grp.attrs["num_scene_points"] = int(Ns)
                        grp.attrs["aggregation"] = "per_timestep"
                        grp.attrs["num_timesteps"] = int(conf_trim.shape[0])
                        seen_count += 1
                    if seen_count == len(missing_keys) and batch["__key__"][0] not in missing_keys:
                        # dl has exact length test_clips when world_size=1
                        pass

    # Strict verification pass via ConfidenceHelper.inject_confidence_mask
    files = helper.open_conf_files("test", "r")
    verified = 0
    try:
        with torch.inference_mode(), initial_observation_pipeline():
            dl, _ = build_dataloader(args, mode="test")
            for idx, batch in enumerate(dl):
                if idx >= len(test_keys):
                    break
                helper.inject_confidence_mask(batch, files)
                assert batch["scene_filter_mask"].shape == batch["scene_flows"].shape[:3]
                verified += 1
    finally:
        helper.close_conf_files(files)
    assert verified == len(test_keys), f"Verified {verified} != expected {len(test_keys)}"
    print(f"[{wds_dir.name}] Confidence verification passed for all {verified} test clips.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-count", type=int, default=8)
    parser.add_argument("--eval-count", type=int, default=32)
    args_cli = parser.parse_args()

    split_data = build_splits(ROOT, seed=args_cli.seed, dev_count=args_cli.dev_count, eval_count=args_cli.eval_count)
    dev_dir = _convert_group_to_wds(
        ROOT, "dev", split_data["multichunk_dev_chains"], [], split_data["scaffold_train_clip"]
    )
    eval_dir = _convert_group_to_wds(
        ROOT,
        "eval",
        split_data["multichunk_eval_chains"],
        split_data["strict_official_3chunk_chains"] + split_data["strict_official_4chunk_chains"],
        split_data["scaffold_train_clip"],
    )

    os.chdir(ROOT / "PointWorld")
    from experiment.pointworld_adapter import load_model

    model, pw_args, _ = load_model(ROOT)
    _populate_confidence_h5(ROOT, dev_dir, model, pw_args)
    _populate_confidence_h5(ROOT, eval_dir, model, pw_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
