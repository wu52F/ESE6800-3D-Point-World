#!/usr/bin/env python3
"""Render a PointWorld-paper-style 2D camera projection rainbow scene-flow trail figure (t=0 -> t=40).

Saves:
    results/figures/pointworld_style_sceneflow_trails.png
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.contact_kinematic_adapter import build_knn_graph
from experiment.diffusion_reranker import BatchedRobotFlowSynthesizer, configure_batched_determinism
from experiment.multichunk_advection import (
    build_advected_chunk_inputs,
    extract_initial_dino_features,
    stitch_multichunk_gt_dense,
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
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda

IMG_W, IMG_H = 880, 495


def _project(pts_w: np.ndarray, K_nat: np.ndarray, E_w2c: np.ndarray, w: int = IMG_W, h: int = IMG_H):
    sx, sy = w / 320.0, h / 180.0
    pc = (E_w2c[:3, :3] @ pts_w.T + E_w2c[:3, 3:4]).T
    z = pc[:, 2]
    valid = z > 0.05
    u = np.round((K_nat[0, 0] * sx) * (pc[:, 0] / np.maximum(z, 1e-4)) + K_nat[0, 2] * sx).astype(np.int32)
    v = np.round((K_nat[1, 1] * sy) * (pc[:, 1] / np.maximum(z, 1e-4)) + K_nat[1, 2] * sy).astype(np.int32)
    in_b = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, in_b


def _select_spatial_trail_indices(
    traj_t_n_3: np.ndarray,
    K_nat: np.ndarray,
    E_w2c: np.ndarray,
    max_trails: int = 120,
    min_disp_m: float = 0.04,
    min_px_spacing: int = 15,
) -> np.ndarray:
    """Select well-spaced visible 3D points whose displacement exceeds `min_disp_m`."""
    disp = np.linalg.norm(traj_t_n_3[-1] - traj_t_n_3[0], axis=-1)
    u0, v0, in0 = _project(traj_t_n_3[0], K_nat, E_w2c)
    cand = np.nonzero((disp >= min_disp_m) & in0)[0]
    if cand.size == 0:
        return np.empty(0, dtype=np.int64)
    order = cand[np.argsort(-disp[cand])]
    chosen: list[int] = []
    chosen_uv: list[tuple[int, int]] = []
    r2 = min_px_spacing * min_px_spacing
    for idx in order:
        uu, vv = int(u0[idx]), int(v0[idx])
        if all((uu - cu) ** 2 + (vv - cv) ** 2 >= r2 for cu, cv in chosen_uv):
            chosen.append(int(idx))
            chosen_uv.append((uu, vv))
            if len(chosen) >= max_trails:
                break
    return np.asarray(chosen, dtype=np.int64)


def _draw_rainbow_trails(
    base_rgb: np.ndarray,
    traj_t_n_3: np.ndarray,
    scene_indices: np.ndarray,
    robot_traj_t_n_3: np.ndarray,
    robot_indices: np.ndarray,
    K_nat: np.ndarray,
    E_w2c: np.ndarray,
) -> np.ndarray:
    """Project 41-step moved scene flows (turbo) and robot gripper flows (magenta) cleanly like PointWorld Fig. 6."""
    canvas_rgb = np.clip(0.76 * base_rgb.astype(np.float32) + 0.24 * 255.0, 0.0, 255.0).astype(np.uint8)
    base_bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
    overlay = base_bgr.copy()

    # 1. Moved/drifting scene point flows in PointWorld turbo rainbow time colormap
    if len(scene_indices) > 0:
        T = traj_t_n_3.shape[0]
        cmap = matplotlib.colormaps["turbo"]
        cols_t = (cmap(np.linspace(0.08, 0.96, T))[..., :3] * 255.0).astype(np.uint8)
        sub = traj_t_n_3[:, scene_indices, :]
        us = np.zeros((T, len(scene_indices)), dtype=np.int32)
        vs = np.zeros((T, len(scene_indices)), dtype=np.int32)
        inb = np.zeros((T, len(scene_indices)), dtype=bool)
        for t in range(T):
            us[t], vs[t], inb[t] = _project(sub[t], K_nat, E_w2c)
        for m_i in range(len(scene_indices)):
            for t in range(T - 1):
                if inb[t, m_i] and inb[t + 1, m_i]:
                    rgb_t = cols_t[t]
                    bgr_t = (int(rgb_t[2]), int(rgb_t[1]), int(rgb_t[0]))
                    cv2.line(
                        overlay,
                        (int(us[t, m_i]), int(vs[t, m_i])),
                        (int(us[t + 1, m_i]), int(vs[t + 1, m_i])),
                        bgr_t,
                        1,
                        lineType=cv2.LINE_AA,
                    )
            if inb[-1, m_i]:
                rgb_e = cols_t[-1]
                bgr_e = (int(rgb_e[2]), int(rgb_e[1]), int(rgb_e[0]))
                cv2.circle(overlay, (int(us[-1, m_i]), int(vs[-1, m_i])), 2, bgr_e, -1, lineType=cv2.LINE_AA)

    # 2. Robot gripper / EE surface point flows in crisp PointWorld magenta
    if len(robot_indices) > 0:
        Tr = robot_traj_t_n_3.shape[0]
        rsub = robot_traj_t_n_3[:, robot_indices, :]
        rus = np.zeros((Tr, len(robot_indices)), dtype=np.int32)
        rvs = np.zeros((Tr, len(robot_indices)), dtype=np.int32)
        rinb = np.zeros((Tr, len(robot_indices)), dtype=bool)
        for t in range(Tr):
            rus[t], rvs[t], rinb[t] = _project(rsub[t], K_nat, E_w2c)
        magenta_bgr = (210, 20, 180)
        for m_i in range(len(robot_indices)):
            for t in range(Tr - 1):
                if rinb[t, m_i] and rinb[t + 1, m_i]:
                    cv2.line(
                        overlay,
                        (int(rus[t, m_i]), int(rvs[t, m_i])),
                        (int(rus[t + 1, m_i]), int(rvs[t + 1, m_i])),
                        magenta_bgr,
                        1,
                        lineType=cv2.LINE_AA,
                    )
            if rinb[-1, m_i]:
                cv2.circle(overlay, (int(rus[-1, m_i]), int(rvs[-1, m_i])), 2, magenta_bgr, -1, lineType=cv2.LINE_AA)

    blended_bgr = cv2.addWeighted(overlay, 0.85, base_bgr, 0.15, 0.0)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)


def _compose_context_panel(rgb0: np.ndarray, rgb40: np.ndarray) -> np.ndarray:
    """Compose crisp side-by-side Start (t=0.0 s) and End (t=5.3 s) context view preserving natural aspect ratio."""
    pad = int(round(0.12 * IMG_W))
    crop0 = rgb0[:, pad : IMG_W - pad]
    crop40 = rgb40[:, pad : IMG_W - pad]
    half_w = (IMG_W - 6) // 2
    scale_h = int(round(crop0.shape[0] * (half_w / crop0.shape[1])))
    r0 = cv2.resize(crop0, (half_w, scale_h), interpolation=cv2.INTER_AREA)
    r40 = cv2.resize(crop40, (half_w, scale_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((IMG_H, IMG_W, 3), 248, dtype=np.uint8)
    y0 = max((IMG_H - scale_h) // 2, 0)
    canvas[y0 : y0 + scale_h, :half_w] = r0
    canvas[y0 : y0 + scale_h, half_w + 6 : half_w + 6 + half_w] = r40
    canvas[y0 : y0 + scale_h, half_w : half_w + 6] = 255
    return canvas


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/figures/pointworld_style_sceneflow_trails.png")
    cli = parser.parse_args()

    ep = "REAL+4f8ca688+2023-05-31-11h-21m-41s"
    st0 = 55
    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    sc_cfg = json.loads((ROOT / "configs/stageC_recurrent.json").read_text(encoding="utf-8"))
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"

    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    configure_batched_determinism(pw_model)
    pw_model.eval()
    eval_batches = _load_wds_test_batches(
        ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args
    )

    row = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep and int(r["starts"][0]) == st0)
    cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]
    in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))

    # Original PointWorld open-loop 40-step rollout
    with DeterministicSparseConvolution(pw_model):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dino0 = extract_initial_dino_features(pw_model, in0).detach()
            enc0 = pw_model.encode_scene_features(in0)
            o0 = pw_model(in0, training=False, encoded_scene_feat0=enc0)
        seq0 = uncenter_to_world(o0["scene_flows"][0], cbs[0]["__shift_amount__"][0].float())
        zs_list = [seq0[t].cpu().numpy() for t in range(11)]
        cur = seq0[10]
        for m in range(1, 4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                in_m, enc_m, cc_m = build_advected_chunk_inputs(pw_model, in0, dino0, cur, cbs[m])
                om = pw_model(in_m, training=False, encoded_scene_feat0=enc_m)
            sm = om["scene_flows"][0].float() + cc_m
            zs_list.extend([sm[t].cpu().numpy() for t in range(1, 11)])
            cur = sm[10]
    zs_traj = np.stack(zs_list, axis=0)

    # Stitched Ground Truth 40-step scene flow
    gt_d = stitch_multichunk_gt_dense(cbs, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)
    gt_trajs = gt_d["gt_trajs"]
    gt_traj = torch.cat([gt_trajs[0]] + [gt_trajs[m][1:] for m in range(1, 4)], dim=0).cpu().numpy()
    gt_vis = gt_d["alive_at_h"][40].cpu().numpy()
    gt_sub = gt_traj[:, gt_vis, :]

    # Continuous 41-step robot gripper/EE flow & t=0/t=40 RGB frames
    with h5py.File(h5_dir / f"{ep}_flows.h5", "r") as f:
        ck0 = f"{st0}:{st0 + 11}"
        ck_end = f"{st0 + 40}:{st0 + 51}"
        cams = sorted([k for k in f[ck0].keys() if k.startswith("camera_")])
        cam = cams[1] if len(cams) > 1 else cams[0]
        K_n = np.asarray(f[ck0][cam]["intrinsic"], dtype=np.float64)
        E_n = np.asarray(f[ck0][cam]["extrinsic"], dtype=np.float64)
        rgb0 = np.asarray(
            Image.open(io.BytesIO(bytes(f[ck0][cam]["initial_rgb"][0]))).convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        rgb40 = np.asarray(
            Image.open(io.BytesIO(bytes(f[ck_end][cam]["initial_rgb"][0]))).convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        q_chunks, g_chunks = [], []
        for m in range(4):
            ckm = f"{st0 + 10 * m}:{st0 + 10 * m + 11}"
            qm = np.asarray(f[ckm]["joint_positions"], dtype=np.float32)
            gm = np.asarray(f[ckm]["gripper_positions"], dtype=np.float32).reshape(-1)
            q_chunks.append(qm if m == 0 else qm[1:])
            g_chunks.append(gm if m == 0 else gm[1:])
        q_41 = torch.from_numpy(np.concatenate(q_chunks, axis=0)).cuda()
        g_41 = torch.from_numpy(np.concatenate(g_chunks, axis=0)).cuda()

    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda", max_robot_points=350, presample_seed=42)
    robot_pts_t, _, _ = synth.sampler.compute_points(synth._joints_to_dict(q_41, g_41))
    robot_traj = robot_pts_t.detach().cpu().numpy()

    # Ours Stage C-v1 open-loop 40-step rollout
    inject_ptv3_lightweight_adaptation(
        pw_model,
        lora_rank=int(sc_cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(sc_cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )
    c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
    c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
    c_adapter.load_state_dict(c_ckpt["adapter_state"])
    c_adapter.eval()

    w0 = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0].float())
    knn = build_knn_graph(w0, 16)
    with DeterministicSparseConvolution(pw_model):
        c_seqs, _ = rollout_chain_stageC(pw_model, c_adapter, "recurrent", in0, dino0, knn, cbs, use_bf16=True, require_grad=False)
    ou_list = [c_seqs[0][t].cpu().numpy() for t in range(11)]
    for m in range(1, 4):
        ou_list.extend([c_seqs[m][t].cpu().numpy() for t in range(1, 11)])
    ou_traj = np.stack(ou_list, axis=0)

    # Identical 4 cm motion filter across GT, Original PW, and Ours; static points never clutter unless drifting >= 4 cm
    idx_robot = _select_spatial_trail_indices(robot_traj, K_n, E_n, max_trails=40, min_disp_m=0.04, min_px_spacing=14)
    idx_gt = _select_spatial_trail_indices(gt_sub, K_n, E_n, max_trails=120, min_disp_m=0.04, min_px_spacing=15)
    idx_zs = _select_spatial_trail_indices(zs_traj, K_n, E_n, max_trails=120, min_disp_m=0.04, min_px_spacing=15)
    idx_ou = _select_spatial_trail_indices(ou_traj, K_n, E_n, max_trails=120, min_disp_m=0.04, min_px_spacing=15)

    img_ctx = _compose_context_panel(rgb0, rgb40)
    img_gt = _draw_rainbow_trails(rgb0, gt_sub, idx_gt, robot_traj, idx_robot, K_n, E_n)
    img_zs = _draw_rainbow_trails(rgb0, zs_traj, idx_zs, robot_traj, idx_robot, K_n, E_n)
    img_ou = _draw_rainbow_trails(rgb0, ou_traj, idx_ou, robot_traj, idx_robot, K_n, E_n)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), dpi=300)
    panels = [
        (axes[0, 0], img_ctx, "Real Manipulation Context: t = 0.0 s \u2192 t = 5.3 s", "#334155"),
        (axes[0, 1], img_gt, "Ground Truth 3D Flow (40 Steps)", "#15803D"),
        (axes[1, 0], img_zs, "Original PointWorld \u2014 Open-Loop Rollout", "#B91C1C"),
        (axes[1, 1], img_ou, "Ours: Contact-Memory WM \u2014 Open-Loop", "#1D4ED8"),
    ]
    for idx_p, (ax, im, title, col) in enumerate(panels):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=13.5, fontweight="bold", color=col, pad=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.4)
        if idx_p == 0:
            bbox_s = dict(boxstyle="round,pad=0.28", fc="#0F172A", ec="none", alpha=0.90)
            ax.text(0.24, 0.87, "Start (t = 0.0 s)", transform=ax.transAxes, ha="center", va="center", color="#FFFFFF", fontsize=11.5, fontweight="bold", bbox=bbox_s)
            ax.text(0.76, 0.87, "End (t = 5.3 s)", transform=ax.transAxes, ha="center", va="center", color="#FFFFFF", fontsize=11.5, fontweight="bold", bbox=bbox_s)
            ax.text(0.50, 0.50, "\u2192", transform=ax.transAxes, ha="center", va="center", color="#FFFFFF", fontsize=15.0, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.22", fc="#0F172A", ec="#FFFFFF", lw=1.2, alpha=0.92))

    fig.suptitle(
        "Long-Horizon 3D Flow Visualization: Towel Folding on REAL Lab (40 Steps, Open-Loop)",
        fontsize=15.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )

    # Bottom colorbar (right) & magenta gripper legend (left) with generous separation
    sm_cmap = plt.cm.ScalarMappable(cmap=matplotlib.colormaps["turbo"], norm=plt.Normalize(vmin=0.0, vmax=5.33))
    cbar_ax = fig.add_axes([0.52, 0.068, 0.44, 0.022])
    cb = fig.colorbar(sm_cmap, cax=cbar_ax, orientation="horizontal")
    cb.set_ticks([0.0, 1.33, 2.67, 4.0, 5.33])
    cb.ax.set_xticklabels(["0.0 s", "1.3 s (c1)", "2.7 s (c2)", "4.0 s (c3)", "5.3 s (H=40)"], fontsize=11.0, fontweight="bold")
    fig.text(
        0.04,
        0.079,
        "\u2501\u2501  Robot Gripper / EE Flow",
        color="#B414D2",
        fontsize=12.5,
        fontweight="bold",
        va="center",
        ha="left",
    )
    fig.text(
        0.04,
        0.042,
        "Scene trails drawn only where 40-step displacement \u2265 4.0 cm",
        color="#334155",
        fontsize=11.5,
        va="center",
        ha="left",
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.905, bottom=0.135, wspace=0.05, hspace=0.14)
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cli.out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved PointWorld-style scene-flow trail figure: {cli.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
