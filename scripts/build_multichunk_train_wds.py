#!/usr/bin/env python3
"""Build episode-disjoint pure_train and pure_val multi-chunk WDS shards and confidence masks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from scripts.build_multichunk_splits import (
    _convert_group_to_wds,
    _inspect_chain_motion,
    _populate_confidence_h5,
    ensure_integrity_index,
    write_json,
)


def _select_strided_chains(
    root: Path,
    episodes: list[dict],
    num_chunks: int | tuple[int, ...],
    max_per_ep: int | None,
    min_stride: int = 10,
) -> list[dict]:
    """Select active non-overlapping M-chunk chains (prioritizing longer horizons) ordered by mover count."""
    horizons = (int(num_chunks),) if isinstance(num_chunks, int) else tuple(int(c) for c in num_chunks)
    selected: list[dict] = []
    for ep_row in episodes:
        hp = root / ep_row["source_h5"]
        picked: list[tuple[int, int, float, int]] = []  # (len_chunks, mov, p95, start)
        for nc in horizons:
            if max_per_ep is not None and len(picked) >= max_per_ep:
                break
            key = f"{nc}chunk"
            cands = []
            for st in ep_row.get(key, []):
                # Avoid re-picking sub-windows strictly contained inside already selected longer chains
                if any(pst <= st < pst + pnc * 10 for pnc, _, _, pst in picked) or any(
                    st <= pst < st + nc * 10 for pnc, _, _, pst in picked
                ):
                    continue
                starts = [st + 10 * m for m in range(nc)]
                ok, mov, p95 = _inspect_chain_motion(hp, starts)
                if ok:
                    cands.append((mov, p95, st))
            cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for mov, p95, st in cands:
                if any(pst <= st < pst + pnc * 10 for pnc, _, _, pst in picked) or any(
                    st <= pst < st + nc * 10 for pnc, _, _, pst in picked
                ):
                    continue
                if all(abs(st - pst) >= min_stride for _, _, _, pst in picked):
                    picked.append((nc, mov, p95, st))
                if max_per_ep is not None and len(picked) >= max_per_ep:
                    break
        for nc, mov, p95, st in picked:
            starts = [st + 10 * m for m in range(nc)]
            ep = ep_row["episode_id"]
            selected.append(
                {
                    "episode_id": ep,
                    "lab": ep_row["lab"],
                    "source_h5": ep_row["source_h5"],
                    "num_chunks": nc,
                    "starts": starts,
                    "clip_keys": [f"{s}:{s+11}" for s in starts],
                    "wds_keys": [f"{ep}_flows-{s}:{s+11}" for s in starts],
                    "est_movers": int(mov),
                    "est_p95_disp_cm": round(float(p95), 2),
                }
            )
    return selected


def _pick_disjoint_scaffold(
    root: Path, valid_clips: list[list[str]], allowed_eps: set[str], forbidden_wds_keys: set[str]
) -> dict:
    """Find a 1-clip scaffold inside allowed pure_train episodes not used in test shards."""
    for h5_str, ck in valid_clips:
        hp = Path(h5_str)
        ep = hp.stem.removesuffix("_flows")
        if ep not in allowed_eps:
            continue
        s, e = map(int, ck.split(":"))
        if e - s != 11:
            continue
        wk = f"{ep}_flows-{ck}"
        if wk not in forbidden_wds_keys:
            return {
                "episode_id": ep,
                "clip_key": ck,
                "wds_key": wk,
                "source_h5": hp.resolve().relative_to(root.resolve()).as_posix(),
            }
    raise RuntimeError("No disjoint scaffold clip found inside allowed pure_train episodes.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chains-per-train-ep", type=int, default=3)
    parser.add_argument("--skip-wds", action="store_true", help="Only write chain selection manifest.")
    args_cli = parser.parse_args()

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    paper_manifest = json.loads(
        (ROOT / "PointWorld-data/manifests/droid_paper_split_manifest.json").read_text(encoding="utf-8")
    )
    official_test_eps = {k.rsplit("-", 1)[0] for k in paper_manifest["test_clip_keys"]}

    heldout_eps = set()
    for split_key in (
        "multichunk_dev_chains",
        "multichunk_eval_chains",
        "strict_official_3chunk_chains",
        "strict_official_4chunk_chains",
    ):
        heldout_eps |= {r["episode_id"] for r in splits[split_key]}

    pure_train_rows = splits["pure_train_episodes"]["train"]
    pure_val_rows = splits["pure_train_episodes"]["val"]
    train_ep_ids = {r["episode_id"] for r in pure_train_rows}
    val_ep_ids = {r["episode_id"] for r in pure_val_rows}

    assert train_ep_ids.isdisjoint(val_ep_ids), "Train and val episodes overlap!"
    assert (train_ep_ids | val_ep_ids).isdisjoint(heldout_eps), "Pure train/val overlaps held-out eval/dev episodes!"
    assert (train_ep_ids | val_ep_ids).isdisjoint(official_test_eps), "Pure train/val overlaps official test episodes!"

    train_chains = _select_strided_chains(
        ROOT, pure_train_rows, num_chunks=(4, 3), max_per_ep=args_cli.max_chains_per_train_ep, min_stride=10
    )
    val_chains = _select_strided_chains(ROOT, pure_val_rows, num_chunks=(4, 3, 2), max_per_ep=2, min_stride=10)
    train_4 = sum(1 for c in train_chains if c["num_chunks"] == 4)
    train_3 = sum(1 for c in train_chains if c["num_chunks"] == 3)
    val_4 = sum(1 for c in val_chains if c["num_chunks"] == 4)
    val_3 = sum(1 for c in val_chains if c["num_chunks"] == 3)
    val_2 = sum(1 for c in val_chains if c["num_chunks"] == 2)

    integrity_path = ensure_integrity_index(ROOT)
    valid_clips = json.loads(integrity_path.read_text(encoding="utf-8"))["valid_clips"]

    used_train_wks = {wk for r in train_chains for wk in r["wds_keys"]}
    used_val_wks = {wk for r in val_chains for wk in r["wds_keys"]}
    scaff_train = _pick_disjoint_scaffold(ROOT, valid_clips, train_ep_ids, used_train_wks)
    scaff_val = _pick_disjoint_scaffold(ROOT, valid_clips, train_ep_ids, used_val_wks)

    manifest_out = {
        "schema_version": 1,
        "seed": args_cli.seed,
        "train_chains": train_chains,
        "val_chains": val_chains,
        "stats": {
            "train_chains": len(train_chains),
            "train_4chunk_chains": train_4,
            "train_3chunk_chains": train_3,
            "train_unique_clips": len(used_train_wks),
            "train_labs": sorted({r["lab"] for r in train_chains}),
            "val_chains": len(val_chains),
            "val_4chunk_chains": val_4,
            "val_3chunk_chains": val_3,
            "val_2chunk_chains": val_2,
            "val_unique_clips": len(used_val_wks),
            "val_labs": sorted({r["lab"] for r in val_chains}),
        },
    }
    manifest_path = ROOT / "data/phase2/manifests/multichunk_train_chains.json"
    write_json(manifest_path, manifest_out)
    print(f"Wrote {manifest_path}: {json.dumps(manifest_out['stats'])}", flush=True)

    if args_cli.skip_wds:
        return 0

    train_wds = _convert_group_to_wds(ROOT, "pure_train", train_chains, [], scaff_train)
    val_wds = _convert_group_to_wds(ROOT, "pure_val", val_chains, [], scaff_val)

    os.chdir(ROOT / "PointWorld")
    from experiment.pointworld_adapter import load_model

    model, pw_args, _ = load_model(ROOT)
    _populate_confidence_h5(ROOT, train_wds, model, pw_args)
    _populate_confidence_h5(ROOT, val_wds, model, pw_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
