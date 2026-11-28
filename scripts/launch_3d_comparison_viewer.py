#!/usr/bin/env python3
"""Launch a live interactive `viser` 3D viewer comparing Ground Truth, Original PointWorld, and Ours Contact-Memory + Planner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yourdfpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=str, default="", help="Optional episode ID override from primary_eval.")
    parser.add_argument("--port", type=int, default=8080, help="Local viser web server port.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind.")
    cli = parser.parse_args()

    import viser
    from experiment.contact_kinematic_adapter import build_knn_graph
    from experiment.multichunk_advection import (
        SCENE_FEAT_RGB_SLICE,
        build_advected_chunk_inputs,
        extract_initial_dino_features,
        uncenter_to_world,
    )
    from experiment.pointworld_adapter import load_model, model_inputs
    from experiment.recurrent_rollout import (
        RecurrentRolloutModule,
        inject_ptv3_lightweight_adaptation,
        load_backbone_trainable_state,
        rollout_chain_stageC,
    )
    from experiment.sparse_coalesce import DeterministicSparseConvolution
    from scripts.render_3d_simulator_demo import _select_demo_episodes, _sf_rgb_to_uint8
    from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda

    ep_a, start_a, _, _ = _select_demo_episodes(
        ROOT / "results/stageC/recurrent_rollout_eval.json",
        ROOT / "results/stageD/policy_reranking_eval.json",
    )
    if cli.episode:
        ep_a = cli.episode

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    sc_cfg = json.loads((ROOT / "configs/stageC_recurrent.json").read_text(encoding="utf-8"))
    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"

    row = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep_a)
    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    pw_model.eval()
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args)
    cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]

    w0 = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0])
    rgb = _sf_rgb_to_uint8(cbs[0]["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE].cpu().numpy())
    in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
    with torch.no_grad():
        with DeterministicSparseConvolution(pw_model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino0 = extract_initial_dino_features(pw_model, in0).detach()
                enc0 = pw_model.encode_scene_features(in0)
                out0 = pw_model(in0, training=False, encoded_scene_feat0=enc0)
            seq0 = uncenter_to_world(out0["scene_flows"][0], cbs[0]["__shift_amount__"][0].float())
            zs_pts = [seq0[t].cpu().numpy() for t in range(11)]
            cur_a = seq0[10]
            for m in range(1, 4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    in_m, enc_m, cc_m = build_advected_chunk_inputs(pw_model, in0, dino0, cur_a, cbs[m])
                    out_m = pw_model(in_m, training=False, encoded_scene_feat0=enc_m)
                seq_m = out_m["scene_flows"][0].float() + cc_m
                zs_pts.extend([seq_m[t].cpu().numpy() for t in range(1, 11)])
                cur_a = seq_m[10]

        inject_ptv3_lightweight_adaptation(pw_model, lora_rank=8, unfreeze_norm_and_film=True)
        c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
        load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
        c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
        c_adapter.load_state_dict(c_ckpt["adapter_state"])
        c_adapter.eval()
        knn = build_knn_graph(w0, 16)
        with DeterministicSparseConvolution(pw_model):
            c_seqs, _ = rollout_chain_stageC(
                pw_model, c_adapter, "recurrent", in0, dino0, knn, cbs, use_bf16=True, require_grad=False
            )

    c_pts = [c_seqs[0][t].cpu().numpy() for t in range(11)]
    for m in range(1, 4):
        c_pts.extend([c_seqs[m][t].cpu().numpy() for t in range(1, 11)])

    q_gt = torch.cat([cbs[0]["joint_positions"][0]] + [b["joint_positions"][0, 1:] for b in cbs[1:4]], dim=0).cpu().numpy()
    g_gt = torch.cat([cbs[0]["gripper_positions"][0]] + [b["gripper_positions"][0, 1:] for b in cbs[1:4]], dim=0).cpu().numpy()

    server = viser.ViserServer(host=cli.host, port=cli.port)
    from viser.extras import ViserUrdf
    urdf_v = ViserUrdf(server, yourdfpy.URDF.load(str(urdf_path.resolve())), root_node_name="/franka")
    pc_zs = server.scene.add_point_cloud("/original_pointworld", points=zs_pts[0] + np.array([0.0, -1.1, 0.0]), colors=(220, 38, 38), point_size=0.008)
    pc_ours = server.scene.add_point_cloud("/ours_contact_memory", points=c_pts[0], colors=rgb, point_size=0.009)
    step_slider = server.gui.add_slider("Horizon Step (0..40)", min=0, max=40, step=1, initial_value=0)

    def _update(t: int) -> None:
        cfg_t = {f"panda_joint{i + 1}": float(q_gt[t, i]) for i in range(7)}
        cfg_t["finger_joint"] = float(np.clip(g_gt[t], 0.0, 0.725))
        urdf_v.update_cfg(cfg_t)
        pc_zs.points = zs_pts[t] + np.array([0.0, -1.1, 0.0])
        pc_ours.points = c_pts[t]

    _update(0)
    print(f"Live viser 3D comparison viewer running at http://{cli.host}:{cli.port} (Ctrl+C to stop)", flush=True)
    while True:
        _update(int(step_slider.value))
        time.sleep(0.05)


if __name__ == "__main__":
    raise SystemExit(main())
