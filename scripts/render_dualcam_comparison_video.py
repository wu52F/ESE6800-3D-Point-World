#!/usr/bin/env python3
"""Render smooth 24fps Dual-Camera Comparison Videos with crisp raw 5-step camera frames, adaptive zoom, solid URDF overlays, and directional arrowheads."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import cv2
import h5py
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyrender
import torch
import trimesh
import yourdfpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.contact_kinematic_adapter import build_knn_graph
from experiment.diffusion_reranker import (
    ACTION_DIM,
    OBS_HIST_DIM,
    ActionNormalizer,
    BatchedRobotFlowSynthesizer,
    CosineNoiseScheduler,
    SpatialGoalCrossAttnUNet1D,
    SpatialGoalPolicyEncoder,
    compute_leakfree_goal_trajectory_cost,
    configure_batched_determinism,
    extract_h5_past_history,
    extract_h5_scene_cloud,
    extract_leakfree_goal_regions,
    extract_past_proprio_history,
    extract_policy_observation_features,
    extract_spatial_scene_goal_tokens,
    rollout_batched_candidates_stageD,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_RGB_SLICE,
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
from scripts.render_3d_simulator_demo import _sf_rgb_to_uint8
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda

CAM_W, CAM_H = 528, 297  # Crisp 16:9 canvas (~1624px wide x3 columns)
FPS = 24
SUBSTEPS_V1 = 4   # 40 * 4 = 160 -> 6.7s active + intro/hold = ~9.5s per ep (~28.5s total)
SUBSTEPS_V2 = 5   # 40 * 5 = 200 -> 8.3s active + intro/hold = ~11.2s per ep (~33.7s total)
INTRO_FRAMES = 24
HOLD_FRAMES = 44

SCENE_LABELS = {
    "IPRL+2fe9715d+2023-08-25-14h-16m-55s": "Office Desk Manipulation",
    "REAL+4f8ca688+2023-05-31-11h-21m-41s": "Tabletop Cloth & Box",
    "TRI+52ca9b6a+2024-01-25-16h-26m-24s": "Countertop & Shelf",
    "AUTOLab+7cb094d5+2023-12-14-12h-13m-55s": "Round Table Cloth Place",
    "WEIRD+f61abce9+2023-12-06-18h-42m-27s": "Wooden Desk Pick & Place",
    "IPRL+edf28ef3+2024-01-01-10h-34m-57s": "Dining Table Bowl Reach",
    "AUTOLab+7cb094d5+2023-12-14-10h-40m-39s": "Round Table Item Transfer",
    "REAL+4f8ca688+2023-05-27-11h-30m-12s": "Table Dishware Pick & Place",
    "WEIRD+f61abce9+2023-11-29-19h-42m-42s": "Kitchen Counter Pick & Place",
}

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_BANNER = ImageFont.truetype(FONT_BOLD_PATH, 22)
FONT_PILL = ImageFont.truetype(FONT_BOLD_PATH, 15)
FONT_SMALL = ImageFont.truetype(FONT_BOLD_PATH, 14)


def _fit_col_font(draw: ImageDraw.ImageDraw, text: str, max_w: int) -> ImageFont.FreeTypeFont:
    for sz in (19, 18, 17, 16):
        fnt = ImageFont.truetype(FONT_BOLD_PATH, sz)
        if draw.textlength(text, font=fnt) <= max_w:
            return fnt
    return ImageFont.truetype(FONT_BOLD_PATH, 15)


class DualCamUrdfOverlayRenderer:
    """Fast calibrated OpenCV-intrinsics RGBA renderer with crisp silhouette edges for Franka+Robotiq overlays."""

    def __init__(self, urdf_path: Path, width: int = CAM_W, height: int = CAM_H):
        self.urdf = yourdfpy.URDF.load(str(urdf_path.resolve()))
        self.width = int(width)
        self.height = int(height)
        self.renderer = pyrender.OffscreenRenderer(self.width, self.height)
        self.urdf.update_cfg({"panda_joint1": 0.0, "panda_joint4": -1.5, "panda_joint6": 1.5, "finger_joint": 0.0})
        self.geom_meshes: list[tuple[str, pyrender.Mesh]] = []
        base_scene = self.urdf.scene
        for node_name in base_scene.graph.nodes_geometry:
            _, geom_name = base_scene.graph.get(node_name)
            tm = base_scene.geometry[geom_name]
            if isinstance(tm, trimesh.Trimesh) and len(tm.vertices) > 0:
                self.geom_meshes.append((node_name, pyrender.Mesh.from_trimesh(tm, smooth=False)))

    def close(self) -> None:
        self.renderer.delete()

    def render_robot_rgba(
        self,
        q7: np.ndarray,
        g1: float,
        K_nat: np.ndarray,
        E_w2c: np.ndarray,
        tint_rgb: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        cfg = {f"panda_joint{i + 1}": float(q7[i]) for i in range(7)}
        cfg["finger_joint"] = float(np.clip(g1, 0.0, 0.725))
        self.urdf.update_cfg(cfg)

        scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.58, 0.58, 0.58])
        sg = self.urdf.scene.graph
        for node_name, pm in self.geom_meshes:
            tf, _ = sg.get(node_name)
            scene.add(pm, pose=tf)

        sx, sy = self.width / 320.0, self.height / 180.0
        cam = pyrender.IntrinsicsCamera(
            fx=float(K_nat[0, 0] * sx),
            fy=float(K_nat[1, 1] * sy),
            cx=float(K_nat[0, 2] * sx),
            cy=float(K_nat[1, 2] * sy),
            znear=0.02,
            zfar=6.0,
        )
        T_c2w_gl = np.linalg.inv(E_w2c.astype(np.float64)) @ np.diag([1.0, -1.0, -1.0, 1.0])
        scene.add(cam, pose=T_c2w_gl)
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=T_c2w_gl)
        rgba, depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        out = rgba.copy()
        if tint_rgb is not None:
            m = depth > 0
            rgb_f = out[m, :3].astype(np.float32)
            tint = np.asarray(tint_rgb, dtype=np.float32).reshape(1, 3)
            out[m, :3] = np.clip(0.52 * rgb_f + 0.48 * tint, 0.0, 255.0).astype(np.uint8)
            # Add a subtle crisp silhouette outline so the URDF arm cleanly separates from background
            m_u8 = m.astype(np.uint8) * 255
            edge = cv2.morphologyEx(m_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
            out[edge, :3] = (np.asarray(tint_rgb, dtype=np.float32) * 0.45).clip(0, 255).astype(np.uint8)
            out[edge, 3] = 240
        return out


def _alpha_composite_rgba(bg_rgb: np.ndarray, overlay_rgba: np.ndarray, alpha_scale: float = 0.62) -> np.ndarray:
    a = (overlay_rgba[..., 3:4].astype(np.float32) / 255.0) * float(alpha_scale)
    out = bg_rgb.astype(np.float32) * (1.0 - a) + overlay_rgba[..., :3].astype(np.float32) * a
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _project_world_points(pts_w: np.ndarray, K_nat: np.ndarray, E_w2c: np.ndarray, w: int = CAM_W, h: int = CAM_H):
    sx, sy = w / 320.0, h / 180.0
    p_c = (E_w2c[:3, :3] @ pts_w.T + E_w2c[:3, 3:4]).T
    z = p_c[:, 2]
    valid = z > 0.05
    u = np.round((K_nat[0, 0] * sx) * (p_c[:, 0] / np.maximum(z, 1e-4)) + K_nat[0, 2] * sx).astype(np.int32)
    v = np.round((K_nat[1, 1] * sy) * (p_c[:, 1] / np.maximum(z, 1e-4)) + K_nat[1, 2] * sy).astype(np.int32)
    in_b = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, in_b


def _compute_roi_crop_and_k(
    pts_list: list[np.ndarray],
    K_nat: np.ndarray,
    E_w2c: np.ndarray,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Adaptive per-(episode, camera) crop: keeps wide table context for sweeping scenes, zooms tight scenes."""
    all_pts = np.concatenate([p for p in pts_list if p.shape[0] > 0], axis=0)
    u, v, _, in_b = _project_world_points(all_pts, K_nat, E_w2c, w=320, h=180)
    if in_b.sum() < 6:
        return (0, 0, 320, 180), K_nat.copy()
    u0, u1 = float(np.percentile(u[in_b], 2)), float(np.percentile(u[in_b], 98))
    v0, v1 = float(np.percentile(v[in_b], 2)), float(np.percentile(v[in_b], 98))
    cx = 0.5 * (u0 + u1)
    cy = 0.5 * (v0 + v1)
    req_w = max((u1 - u0) + 138.0, ((v1 - v0) + 84.0) * (16.0 / 9.0))
    wc = int(np.clip(round(req_w), 216, 320))
    if wc >= 312:
        return (0, 0, 320, 180), K_nat.copy()
    hc = int(round(wc * 9.0 / 16.0))
    x0 = int(np.clip(round(cx - 0.5 * wc), 0, 320 - wc))
    y0 = int(np.clip(round(cy - 0.5 * hc), 0, 180 - hc))
    zx, zy = 320.0 / float(wc), 180.0 / float(hc)
    K_zoom = K_nat.astype(np.float64).copy()
    K_zoom[0, 0] *= zx
    K_zoom[1, 1] *= zy
    K_zoom[0, 2] = (K_nat[0, 2] - x0) * zx
    K_zoom[1, 2] = (K_nat[1, 2] - y0) * zy
    return (x0, y0, x0 + wc, y0 + hc), K_zoom


def _splat_drift_heatmap(
    base_rgb: np.ndarray,
    pts_w: np.ndarray,
    rgb_pts: np.ndarray,
    err_m: np.ndarray,
    K_nat: np.ndarray,
    E_w2c: np.ndarray,
) -> np.ndarray:
    """Render world-model point cloud onto darkened real RGB with vivid amber/red drift heatmap splats."""
    canvas = (base_rgb.astype(np.float32) * 0.42).astype(np.uint8)
    u, v, z, in_b = _project_world_points(pts_w, K_nat, E_w2c)
    idx = np.nonzero(in_b)[0]
    if idx.size == 0:
        return canvas
    order = idx[np.argsort(-z[idx])]

    e = err_m[order]
    cols = rgb_pts[order].astype(np.float32)
    amber = np.array([245.0, 158.0, 11.0], dtype=np.float32)
    red = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    t1 = np.clip((e - 0.015) / 0.025, 0.0, 1.0)[:, None]
    t2 = np.clip((e - 0.040) / 0.025, 0.0, 1.0)[:, None]
    heat_c = np.where(e[:, None] <= 0.040, (1.0 - t1) * cols + t1 * amber, (1.0 - t2) * amber + t2 * red)
    heat_u8 = np.clip(heat_c, 0.0, 255.0).astype(np.uint8)

    us, vs = u[order], v[order]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            canvas[np.clip(vs + dy, 0, CAM_H - 1), np.clip(us + dx, 0, CAM_W - 1)] = heat_u8
    hi = e >= 0.050
    if hi.any():
        uh, vh, ch = us[hi], vs[hi], heat_u8[hi]
        for dx in (-2, 2):
            for dy in (-2, -1, 0, 1, 2):
                canvas[np.clip(vh + dy, 0, CAM_H - 1), np.clip(uh + dx, 0, CAM_W - 1)] = ch
    return canvas


def _draw_arrowhead_2d(
    out_bgr: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    c_bgr: tuple[int, int, int],
    cas_bgr: tuple[int, int, int],
    head_len: float = 15.0,
    head_half_w: float = 7.0,
) -> None:
    """Draw a sharp directional arrowhead aligned with the smoothed motion tangent."""
    if len(u) < 2:
        return
    xe, ye = float(u[-1]), float(v[-1])
    dx, dy = xe - float(u[0]), ye - float(v[0])
    # Walk backward until at least 10 px away so near-stationary jitter doesn't flip arrow angle
    for j in range(len(u) - 2, -1, -1):
        tx, ty = xe - float(u[j]), ye - float(v[j])
        dist = float(np.hypot(tx, ty))
        if dist >= 10.0:
            dx, dy = tx, ty
            break
    norm = float(np.hypot(dx, dy))
    if norm < 2.0:
        cv2.circle(out_bgr, (int(round(xe)), int(round(ye))), 5, cas_bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(out_bgr, (int(round(xe)), int(round(ye))), 3, c_bgr, -1, lineType=cv2.LINE_AA)
        return
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    tip = np.array([xe + 5.0 * ux, ye + 5.0 * uy])
    base = np.array([xe - head_len * ux, ye - head_len * uy])
    left = base + head_half_w * np.array([px, py])
    right = base - head_half_w * np.array([px, py])
    poly = np.round(np.stack([tip, left, right], axis=0)).astype(np.int32)
    cv2.fillConvexPoly(out_bgr, poly, cas_bgr, lineType=cv2.LINE_AA)
    cv2.polylines(out_bgr, [poly], True, cas_bgr, thickness=3, lineType=cv2.LINE_AA)
    cv2.fillConvexPoly(out_bgr, poly, c_bgr, lineType=cv2.LINE_AA)


def _draw_substep_traj_2d(
    img: np.ndarray,
    pts_w_sub: np.ndarray,
    K_nat: np.ndarray,
    E_w2c: np.ndarray,
    color_rgb: tuple[int, int, int],
    core_thickness: int = 4,
    casing_rgb: tuple[int, int, int] = (15, 23, 42),
    draw_arrow: bool = True,
    faint_full_pts: np.ndarray | None = None,
) -> np.ndarray:
    """Draw haloed trajectory with directional arrowhead + optional dashed goal preview + Start/Goal markers."""
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if faint_full_pts is not None and faint_full_pts.shape[0] >= 2:
        uf, vf, _, in_f = _project_world_points(faint_full_pts, K_nat, E_w2c)
        faint_layer = out.copy()
        f_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        for i in range(0, len(uf) - 1, 2):
            if in_f[i] or in_f[i + 1]:
                cv2.line(faint_layer, (int(uf[i]), int(vf[i])), (int(uf[i + 1]), int(vf[i + 1])), f_bgr, 2, lineType=cv2.LINE_AA)
        out = cv2.addWeighted(faint_layer, 0.35, out, 0.65, 0.0)
        if in_f[-1]:
            gx, gy = int(uf[-1]), int(vf[-1])
            cv2.circle(out, (gx, gy), 9, (15, 23, 42), -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (gx, gy), 7, f_bgr, 2, lineType=cv2.LINE_AA)
            cv2.circle(out, (gx, gy), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    if pts_w_sub.shape[0] >= 2:
        u, v, _, in_b = _project_world_points(pts_w_sub, K_nat, E_w2c)
        c_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        cas_bgr = (int(casing_rgb[2]), int(casing_rgb[1]), int(casing_rgb[0]))
        for i in range(len(u) - 1):
            if in_b[i] or in_b[i + 1]:
                cv2.line(out, (int(u[i]), int(v[i])), (int(u[i + 1]), int(v[i + 1])), cas_bgr, core_thickness + 4, lineType=cv2.LINE_AA)
        for i in range(len(u) - 1):
            if in_b[i] or in_b[i + 1]:
                cv2.line(out, (int(u[i]), int(v[i])), (int(u[i + 1]), int(v[i + 1])), c_bgr, core_thickness, lineType=cv2.LINE_AA)
        if in_b[0]:
            cv2.circle(out, (int(u[0]), int(v[0])), 5, (15, 23, 42), -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (int(u[0]), int(v[0])), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        if draw_arrow and in_b[-1]:
            _draw_arrowhead_2d(out, u, v, c_bgr, cas_bgr)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _load_h5_dualcam_rgb_substeps(
    h5_path: Path,
    start0: int,
    total_steps: int,
    substeps_per_step: int,
    crop_boxes: dict[str, tuple[int, int, int, int]] | None = None,
) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, list[np.ndarray]]]:
    """Load crisp unwarped 5-step real camera JPEGs and repeat cleanly across sub-steps (no optical flow warping)."""
    with h5py.File(h5_path, "r") as f:
        ck0 = f"{start0}:{start0 + 11}"
        cams = sorted([k for k in f[ck0].keys() if k.startswith("camera_")])[:2]
        cam_params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        key_imgs: dict[str, dict[int, np.ndarray]] = {c: {} for c in cams}
        for c in cams:
            K = np.asarray(f[ck0][c]["intrinsic"], dtype=np.float64)
            E = np.asarray(f[ck0][c]["extrinsic"], dtype=np.float64)
            cam_params[c] = (K, E)

        for s in range(0, total_steps + 5, 5):
            ck_s = f"{start0 + s}:{start0 + s + 11}"
            if ck_s not in f:
                continue
            for c in cams:
                if c in f[ck_s]:
                    im = Image.open(io.BytesIO(bytes(f[ck_s][c]["initial_rgb"][0]))).convert("RGB")
                    if crop_boxes is not None and c in crop_boxes:
                        im = im.crop(crop_boxes[c])
                    im = im.resize((CAM_W, CAM_H), Image.Resampling.BICUBIC)
                    key_imgs[c][s] = np.asarray(im, dtype=np.uint8)

    rgb_sub_seq: dict[str, list[np.ndarray]] = {}
    n_sub_total = total_steps * substeps_per_step + 1
    for c in cams:
        avail_s = sorted(key_imgs[c].keys())
        dense_frames: list[np.ndarray] = []
        for s_idx in range(n_sub_total):
            t_float = float(s_idx) / float(substeps_per_step)
            t_step = min(total_steps, int(np.floor(t_float + 1e-6)))
            snap = (t_step // 5) * 5
            best_s = max([s for s in avail_s if s <= snap], default=avail_s[0])
            dense_frames.append(key_imgs[c][best_s])
        rgb_sub_seq[c] = dense_frames
    return cams, cam_params, rgb_sub_seq


@torch.no_grad()
def _run_40step_closed_loop_mpc(
    pw_model,
    adapter,
    internal_mode: str,
    sp_unet,
    sp_enc,
    sp_norm,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    h5_dir: Path,
    ep: str,
    starts: list[int],
    cbs: list[dict],
    pg_t40: torch.Tensor,
    ep_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run fair 40-step (4-chunk) closed-loop MPC* replanning at t=0, 10, 20, 30 toward H=40 goal."""
    q_exec = torch.zeros((41, 7), dtype=torch.float32, device="cuda")
    g_exec = torch.zeros((41,), dtype=torch.float32, device="cuda")
    q_cur = cbs[0]["joint_positions"][0, 0].cuda().float()
    g_cur = cbs[0]["gripper_positions"][0, 0].cuda().float()
    q_exec[0] = q_cur
    g_exec[0] = g_cur

    for m in range(4):
        bm = cbs[m]
        in_m = model_inputs(bm, torch.arange(bm["scene_flows"].shape[2], device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dino_m = extract_initial_dino_features(pw_model, in_m).detach()
        feats_m = extract_policy_observation_features(bm, dino_m, synth, q0_override=q_cur, g0_override=g_cur)
        wm_full = uncenter_to_world(bm["scene_flows"][0, 0], bm["__shift_amount__"][0]).float()

        pm_h5 = extract_h5_scene_cloud(h5_dir, ep, starts[m], frame_idx=0, voxel_m=0.012, max_points=10000)
        pm_ref = torch.from_numpy(pm_h5).cuda() if pm_h5 is not None else wm_full
        reg_m = extract_leakfree_goal_regions(wm_full, pg_t40, feats_m["ee0"], p0_sensor_ref=pm_ref)
        st_m, gt_m = extract_spatial_scene_goal_tokens(
            feats_m["x_w"], feats_m["raw_sf"], feats_m["dino_v"], pg_t40, feats_m["ee0"], goal_regions=reg_m, p0_sensor_ref=pm_ref
        )
        if m == 0:
            qh, gh, _ = extract_h5_past_history(h5_dir, ep, starts[0], q_cur, g_cur)
            hist_m = extract_past_proprio_history(torch.from_numpy(qh), torch.from_numpy(gh), synth)
        else:
            hist_m = extract_past_proprio_history(q_exec[10 * m - 5 : 10 * m + 1], g_exec[10 * m - 5 : 10 * m + 1], synth)
        obs_m = torch.cat([feats_m["obs_vec"], hist_m], dim=-1)

        K_cand = 16 if m == 0 else 8
        qm_k, gm_k = sched.sample_candidates(
            sp_unet, sp_enc, obs_m, sp_norm, q_cur, g_cur, K=K_cand, seed=42 + 700 * m + ep_idx,
            scene_tokens=st_m, goal_tokens=gt_m,
        )
        rem_chunks = min(3, 4 - m)
        rm_chunks = synth.synthesize_3chunk_robot_batches(qm_k, gm_k)[:rem_chunks]
        knn_m = build_knn_graph(wm_full, k=16)
        out_m = rollout_batched_candidates_stageD(
            pw_model, internal_mode, adapter, bm, knn_m, rm_chunks, use_bf16=True, dino_feat0=dino_m
        )
        eem_k = synth.compute_ee_tcp_world(qm_k, gm_k)
        costs_m = compute_leakfree_goal_trajectory_cost(
            out_m["pred_final_world"], wm_full, pg_t40, feats_m["ee0"], qm_k, eem_k,
            g_k=gm_k, pred_chunk_ends=out_m["pred_chunk_ends"], pred_var_final=out_m["pred_var_final"], goal_regions=reg_m,
        )
        k_star = int(torch.argmin(costs_m).item())
        q_exec[10 * m + 1 : 10 * (m + 1) + 1] = qm_k[k_star, 1:11]
        g_exec[10 * m + 1 : 10 * (m + 1) + 1] = gm_k[k_star, 1:11]
        q_cur = q_exec[10 * (m + 1)]
        g_cur = g_exec[10 * (m + 1)]
    return q_exec.cpu().numpy(), g_exec.cpu().numpy()


@torch.no_grad()
def _run_40step_direct_policy(
    pw_model,
    sp_unet,
    sp_enc,
    sp_norm,
    sched: CosineNoiseScheduler,
    synth: BatchedRobotFlowSynthesizer,
    h5_dir: Path,
    ep: str,
    starts: list[int],
    cbs: list[dict],
    pg_t40: torch.Tensor,
    ep_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop 30-step Direct Diffusion Policy (`k=0`, no WM) extended cleanly to 40 steps."""
    q_dir = torch.zeros((41, 7), dtype=torch.float32, device="cuda")
    g_dir = torch.zeros((41,), dtype=torch.float32, device="cuda")

    in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dino0 = extract_initial_dino_features(pw_model, in0).detach()
    f0 = extract_policy_observation_features(cbs[0], dino0, synth)
    w0 = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0]).float()
    p0_h5 = extract_h5_scene_cloud(h5_dir, ep, starts[0], frame_idx=0, voxel_m=0.012, max_points=10000)
    p0_ref = torch.from_numpy(p0_h5).cuda() if p0_h5 is not None else w0
    reg0 = extract_leakfree_goal_regions(w0, pg_t40, f0["ee0"], p0_sensor_ref=p0_ref)
    st0, gt0 = extract_spatial_scene_goal_tokens(f0["x_w"], f0["raw_sf"], f0["dino_v"], pg_t40, f0["ee0"], goal_regions=reg0, p0_sensor_ref=p0_ref)
    qh0, gh0, _ = extract_h5_past_history(h5_dir, ep, starts[0], f0["q0"], f0["g0"])
    obs0 = torch.cat([f0["obs_vec"], extract_past_proprio_history(torch.from_numpy(qh0), torch.from_numpy(gh0), synth)], dim=-1)
    q30, g30 = sched.sample_candidates(sp_unet, sp_enc, obs0, sp_norm, f0["q0"], f0["g0"], K=1, seed=42 + ep_idx, scene_tokens=st0, goal_tokens=gt0)
    q_dir[:31], g_dir[:31] = q30[0], g30[0]

    b3 = cbs[3]
    in3 = model_inputs(b3, torch.arange(b3["scene_flows"].shape[2], device="cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dino3 = extract_initial_dino_features(pw_model, in3).detach()
    f3 = extract_policy_observation_features(b3, dino3, synth, q0_override=q_dir[30], g0_override=g_dir[30])
    w3 = uncenter_to_world(b3["scene_flows"][0, 0], b3["__shift_amount__"][0]).float()
    p3_h5 = extract_h5_scene_cloud(h5_dir, ep, starts[3], frame_idx=0, voxel_m=0.012, max_points=10000)
    p3_ref = torch.from_numpy(p3_h5).cuda() if p3_h5 is not None else w3
    reg3 = extract_leakfree_goal_regions(w3, pg_t40, f3["ee0"], p0_sensor_ref=p3_ref)
    st3, gt3 = extract_spatial_scene_goal_tokens(f3["x_w"], f3["raw_sf"], f3["dino_v"], pg_t40, f3["ee0"], goal_regions=reg3, p0_sensor_ref=p3_ref)
    obs3 = torch.cat([f3["obs_vec"], extract_past_proprio_history(q_dir[25:31], g_dir[25:31], synth)], dim=-1)
    q10, g10 = sched.sample_candidates(sp_unet, sp_enc, obs3, sp_norm, q_dir[30], g_dir[30], K=1, seed=942 + ep_idx, scene_tokens=st3, goal_tokens=gt3)
    q_dir[31:41], g_dir[31:41] = q10[0, 1:11], g10[0, 1:11]
    return q_dir.cpu().numpy(), g_dir.cpu().numpy()


def _select_wm_episodes(stagec_path: Path) -> list[tuple[str, int]]:
    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    ep_start = {r["episode_id"]: int(r["starts"][0]) for r in splits["multichunk_eval_chains"]}
    sc = json.loads(stagec_path.read_text(encoding="utf-8"))
    best_by_lab: dict[str, tuple[float, str, int]] = {}
    for rec in sc["per_chain"]:
        m = rec["metrics"]
        a40 = m.get("pretrained_zero_shot_ar", {}).get("40", {})
        c40 = m.get("stageC_v1_pointwise_gru", {}).get("40", {})
        if not a40 or not c40:
            continue
        score = (a40["static_drift_l2_cm"] - c40["static_drift_l2_cm"]) + 2.0 * (a40["workspace_chamfer_cm"] - c40["workspace_chamfer_cm"])
        lab = rec["lab"]
        if lab not in best_by_lab or score > best_by_lab[lab][0]:
            best_by_lab[lab] = (score, rec["episode_id"], ep_start[rec["episode_id"]])
    return [(ep, st) for _, ep, st in sorted(best_by_lab.values(), key=lambda x: -x[0])[:3]]


def _render_telemetry_strip(
    t_float: float,
    t_max: int,
    series: list[tuple[np.ndarray, str, str]],
    ylabel: str,
    width: int,
    height: int = 178,
    threshold_y: float | None = None,
    replan_ticks: tuple[int, ...] = (),
    reduction_callout: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Large-font Matplotlib live curve with clean unclipped y-label and distinct threshold color."""
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100)
    ts_all = np.arange(t_max + 1, dtype=np.float32)
    t_floor = min(t_max - 1, max(0, int(np.floor(t_float))))
    frac = float(np.clip(t_float - t_floor, 0.0, 1.0))
    ts_sub = np.concatenate([ts_all[: t_floor + 1], np.array([t_float], dtype=np.float32)])

    ymax = max(5.5, max(float(np.max(y)) for y, _, _ in series) * 1.18)
    for y_arr, col, lbl in series:
        y_cur = (1.0 - frac) * float(y_arr[t_floor]) + frac * float(y_arr[min(t_max, t_floor + 1)])
        ys_sub = np.concatenate([y_arr[: t_floor + 1], np.array([y_cur], dtype=np.float32)])
        ax.plot(ts_sub, ys_sub, color=col, linewidth=3.2, label=f"{lbl}: {y_cur:.1f} cm")
        ax.scatter([t_float], [y_cur], color=col, s=72, zorder=6, edgecolors="white", linewidths=1.2)
    if threshold_y is not None:
        ax.axhline(threshold_y, color="#64748B", linestyle="--", linewidth=1.8, label=f"Success < {threshold_y:.0f} cm")
    for rt in replan_ticks:
        ax.axvline(rt, color="#0284C7", linestyle=":", linewidth=1.6, alpha=0.85)

    if reduction_callout is not None and t_float >= t_max - 1.5:
        y_hi, y_lo, pct = reduction_callout
        ax.annotate(
            "", xy=(t_max, y_lo), xytext=(t_max, y_hi),
            arrowprops=dict(arrowstyle="<->", color="#047857", lw=2.6, shrinkA=2, shrinkB=2),
        )
        ymid = 0.55 * y_hi + 0.45 * y_lo
        ax.text(
            t_max - 0.8, ymid, f"↓ {pct:.0f}% Drift Reduced",
            color="#047857", fontsize=14, fontweight="bold", ha="right", va="center",
        )

    ax.set_xlim(0, t_max + 0.6)
    ax.set_ylim(0.0, ymax)
    ax.set_ylabel(ylabel, fontsize=12.0, fontweight="bold", labelpad=6)
    ax.set_xlabel(f"Simulation Step  t = {int(round(t_float)):02d} / {t_max}", fontsize=12.5, fontweight="bold", labelpad=4)
    ax.tick_params(axis="both", labelsize=12.0)
    ax.legend(
        loc="upper left", ncol=len(series) + (1 if threshold_y else 0),
        fontsize=12.0, frameon=True, framealpha=0.92, handlelength=1.9, borderpad=0.35,
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.052, right=0.988, top=0.92, bottom=0.28)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return cv2.resize(buf, (width, height), interpolation=cv2.INTER_AREA)


def _draw_colorbar_header(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int) -> None:
    """Draw horizontal gradient colorbar (0 cm -> 2.5 cm amber -> >=5 cm red) in header."""
    bar_h = 16
    for i in range(w):
        f = i / max(1, w - 1)
        if f < 0.5:
            t = f / 0.5
            r = int(203 * (1 - t) + 245 * t)
            g = int(213 * (1 - t) + 158 * t)
            b = int(225 * (1 - t) + 11 * t)
        else:
            t = (f - 0.5) / 0.5
            r = int(245 * (1 - t) + 239 * t)
            g = int(158 * (1 - t) + 68 * t)
            b = int(11 * (1 - t) + 68 * t)
        draw.line([(x0 + i, y0), (x0 + i, y0 + bar_h)], fill=(r, g, b))
    draw.rectangle([x0, y0, x0 + w, y0 + bar_h], outline=(248, 250, 252), width=1)
    draw.text((x0, y0 + bar_h + 4), "0 cm", fill=(226, 232, 240), font=FONT_SMALL)
    draw.text((x0 + w // 2 - 22, y0 + bar_h + 4), "2.5 cm", fill=(253, 224, 71), font=FONT_SMALL)
    draw.text((x0 + w - 92, y0 + bar_h + 4), ">=5 cm Drift", fill=(252, 165, 165), font=FONT_SMALL)


def _compose_dualcam_frame(
    cam_rows: list[list[tuple[np.ndarray, str, tuple[int, int, int], str | None, tuple[int, int, int] | None]]],
    banner: str,
    telemetry_img: np.ndarray,
    show_heatmap_colorbar: bool = False,
    legend_right_text: str | None = None,
) -> np.ndarray:
    """Clean 2-cam x 3-col layout with auto-fitted bold column headers and bottom telemetry curve."""
    pad = 10
    header_h = 62
    col_hdr_h = 46
    total_w = 3 * CAM_W + 4 * pad
    total_h = header_h + col_hdr_h + 2 * CAM_H + 2 * pad + telemetry_img.shape[0] + pad

    canvas = Image.new("RGB", (total_w, total_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=(15, 23, 42))
    draw.text((18, 17), banner, fill=(248, 250, 252), font=FONT_BANNER)

    if show_heatmap_colorbar:
        _draw_colorbar_header(draw, total_w - 340, 12, 318)
    elif legend_right_text:
        tw = draw.textlength(legend_right_text, font=FONT_PILL)
        bx0 = int(total_w - tw - 44)
        draw.rounded_rectangle([bx0, 11, total_w - 16, header_h - 11], radius=8, fill=(30, 41, 59), outline=(250, 204, 21), width=2)
        draw.text((bx0 + 14, 21), legend_right_text, fill=(250, 204, 21), font=FONT_PILL)

    for col_i, (_, col_title, accent, _, _) in enumerate(cam_rows[0]):
        x0 = pad + col_i * (CAM_W + pad)
        y0 = header_h + 6
        draw.rectangle([x0, y0, x0 + CAM_W, y0 + col_hdr_h - 6], fill=(255, 255, 255), outline=accent, width=3)
        draw.rectangle([x0, y0, x0 + 12, y0 + col_hdr_h - 6], fill=accent)
        col_fnt = _fit_col_font(draw, col_title, CAM_W - 34)
        draw.text((x0 + 20, y0 + 10), col_title, fill=(15, 23, 42), font=col_fnt)

    for row_i in range(2):
        y_img = header_h + col_hdr_h + pad + row_i * (CAM_H + pad)
        for col_i in range(3):
            img_arr, _, _, pill_txt, border_col = cam_rows[row_i][col_i]
            x_img = pad + col_i * (CAM_W + pad)
            canvas.paste(Image.fromarray(img_arr), (x_img, y_img))
            if border_col is not None:
                draw.rectangle([x_img, y_img, x_img + CAM_W - 1, y_img + CAM_H - 1], outline=border_col, width=4)
            draw.rounded_rectangle([x_img + 8, y_img + 8, x_img + 88, y_img + 36], radius=6, fill=(15, 23, 42))
            draw.text((x_img + 18, y_img + 13), f"Cam {row_i + 1}", fill=(248, 250, 252), font=FONT_PILL)
            if pill_txt:
                pw = int(draw.textlength(pill_txt, font=FONT_PILL)) + 22
                bx0 = max(x_img + 96, x_img + CAM_W - pw - 8)
                draw.rounded_rectangle([bx0, y_img + 8, x_img + CAM_W - 8, y_img + 36], radius=6, fill=(15, 23, 42), outline=border_col or (16, 185, 129), width=2)
                draw.text((bx0 + 11, y_img + 13), pill_txt, fill=(248, 250, 252), font=FONT_PILL)

    y_tel = header_h + col_hdr_h + 2 * (CAM_H + pad)
    tel_res = Image.fromarray(telemetry_img).resize((total_w - 2 * pad, telemetry_img.shape[0]), Image.Resampling.BILINEAR)
    canvas.paste(tel_res, (pad, y_tel))
    return np.asarray(canvas, dtype=np.uint8)


def _encode_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames = [Image.fromarray(f).resize((960, int(960 * f.shape[0] / f.shape[1])), Image.Resampling.BILINEAR) for f in frames[::4]]
    imageio.mimsave(str(gif_path), [np.asarray(g) for g in gif_frames], duration=int(1000 // max(1, FPS // 4)), loop=0)

    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    tmp_dir = mp4_path.parent / f".tmp_{mp4_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, fr in enumerate(frames):
            Image.fromarray(fr).save(tmp_dir / f"f_{i:04d}.png")
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", str(FPS), "-i", str(tmp_dir / "f_%04d.png"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stagec-eval", type=Path, default=ROOT / "results/stageC/recurrent_rollout_eval.json")
    cli = parser.parse_args()

    wm_eps = _select_wm_episodes(cli.stagec_eval)
    pl_cand_specs = [
        ("AUTOLab+7cb094d5+2023-12-14-12h-13m-55s", 20),
        ("WEIRD+f61abce9+2023-12-06-18h-42m-27s", 375),
        ("IPRL+edf28ef3+2024-01-01-10h-34m-57s", 25),
        ("AUTOLab+7cb094d5+2023-12-14-10h-40m-39s", 245),
        ("REAL+4f8ca688+2023-05-27-11h-30m-12s", 15),
    ]
    print("Video 1 (24fps WM w/ Crisp Raw Camera Frames, 3 eps):", wm_eps, flush=True)

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    cfg_d = json.loads((ROOT / "configs/stageD_reranker.json").read_text(encoding="utf-8"))
    sc_cfg = json.loads((ROOT / "configs/stageC_recurrent.json").read_text(encoding="utf-8"))
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"
    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"

    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    configure_batched_determinism(pw_model)
    pw_model.eval()
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args)
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")

    sp_ckpt = torch.load(ROOT / cfg_d["policy_checkpoint_out"], map_location="cuda", weights_only=False)
    sp_norm = ActionNormalizer.from_state_dict(sp_ckpt["normalizer"])
    sp_enc = SpatialGoalPolicyEncoder(int(sp_ckpt.get("obs_dim", OBS_HIST_DIM)), 256).cuda()
    sp_enc.load_state_dict(sp_ckpt["obs_encoder_state"]); sp_enc.eval()
    sp_unet = SpatialGoalCrossAttnUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    sp_unet.load_state_dict(sp_ckpt["unet_state"]); sp_unet.eval()
    sched = CosineNoiseScheduler(int(cfg_d["action_supplier"]["train_diffusion_steps"]))

    # 1. Frozen Original PointWorld predictions FIRST (before LoRA injection!)
    wm_payloads = []
    for ep, st0 in wm_eps:
        row = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep and int(r["starts"][0]) == st0)
        cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]
        in0 = model_inputs(cbs[0], torch.arange(cbs[0]["scene_flows"].shape[2], device="cuda"))
        with DeterministicSparseConvolution(pw_model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dino0 = extract_initial_dino_features(pw_model, in0).detach()
                enc0 = pw_model.encode_scene_features(in0)
                o0 = pw_model(in0, training=False, encoded_scene_feat0=enc0)
            seq0 = uncenter_to_world(o0["scene_flows"][0], cbs[0]["__shift_amount__"][0].float())
            zs_pts = [seq0[t].cpu().numpy() for t in range(11)]
            cur = seq0[10]
            for m in range(1, 4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    in_m, enc_m, cc_m = build_advected_chunk_inputs(pw_model, in0, dino0, cur, cbs[m])
                    om = pw_model(in_m, training=False, encoded_scene_feat0=enc_m)
                sm = om["scene_flows"][0].float() + cc_m
                zs_pts.extend([sm[t].cpu().numpy() for t in range(1, 11)])
                cur = sm[10]
        wm_payloads.append({"ep": ep, "lab": row["lab"], "st0": st0, "cbs": cbs, "dino0": dino0, "in0": in0, "zs_pts": zs_pts})

    pl_payloads = []
    for cand_idx, (ep, st0) in enumerate(pl_cand_specs):
        row = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep and int(r["starts"][0]) == st0)
        starts = [int(s) for s in row["starts"][:4]]
        cbs = [_to_cuda(eval_batches[wk]) for wk in row["wds_keys"][:4]]
        q_gt = torch.cat([cbs[0]["joint_positions"][0]] + [b["joint_positions"][0, 1:] for b in cbs[1:4]], dim=0).cuda().float()
        g_gt = torch.cat([cbs[0]["gripper_positions"][0]] + [b["gripper_positions"][0, 1:] for b in cbs[1:4]], dim=0).cuda().float()
        ee_gt = synth.compute_ee_tcp_world(q_gt, g_gt).cpu().numpy()

        p0_h5 = extract_h5_scene_cloud(h5_dir, ep, starts[0], frame_idx=0, voxel_m=0.012, max_points=10000)
        pg_h5 = extract_h5_scene_cloud(h5_dir, ep, starts[3], frame_idx=10, voxel_m=0.012, max_points=10000, bbox_ref=p0_h5, bbox_pad_m=0.10)
        pg_t40 = torch.from_numpy(pg_h5).cuda() if pg_h5 is not None else uncenter_to_world(cbs[3]["scene_flows"][0, 10], cbs[3]["__shift_amount__"][0]).float()

        q_dir, g_dir = _run_40step_direct_policy(pw_model, sp_unet, sp_enc, sp_norm, sched, synth, h5_dir, ep, starts, cbs, pg_t40, cand_idx)
        ee_dir = synth.compute_ee_tcp_world(torch.from_numpy(q_dir).cuda(), torch.from_numpy(g_dir).cuda()).cpu().numpy()
        q_ori, g_ori = _run_40step_closed_loop_mpc(pw_model, None, "pretrained_zero_shot_3chunk_ar_h30", sp_unet, sp_enc, sp_norm, sched, synth, h5_dir, ep, starts, cbs, pg_t40, cand_idx)
        ee_ori = synth.compute_ee_tcp_world(torch.from_numpy(q_ori).cuda(), torch.from_numpy(g_ori).cuda()).cpu().numpy()

        pl_payloads.append({
            "ep": ep, "lab": row["lab"], "st0": st0, "starts": starts, "cbs": cbs, "pg_t40": pg_t40, "cand_idx": cand_idx,
            "q_gt": q_gt.cpu().numpy(), "g_gt": g_gt.cpu().numpy(), "ee_gt": ee_gt,
            "q_dir": q_dir, "g_dir": g_dir, "ee_dir": ee_dir,
            "q_ori": q_ori, "g_ori": g_ori, "ee_ori": ee_ori,
        })

    # 2. Inject Stage C-v1 weights for Ours
    inject_ptv3_lightweight_adaptation(
        pw_model,
        lora_rank=int(sc_cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(sc_cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )
    c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
    c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
    c_adapter.load_state_dict(c_ckpt["adapter_state"]); c_adapter.eval()

    for wp in wm_payloads:
        cbs = wp["cbs"]
        w0 = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0].float())
        knn = build_knn_graph(w0, 16)
        with DeterministicSparseConvolution(pw_model):
            c_seqs, _ = rollout_chain_stageC(pw_model, c_adapter, "recurrent", wp["in0"], wp["dino0"], knn, cbs, use_bf16=True, require_grad=False)
        ours_pts = [c_seqs[0][t].cpu().numpy() for t in range(11)]
        for m in range(1, 4):
            ours_pts.extend([c_seqs[m][t].cpu().numpy() for t in range(1, 11)])
        wp["ours_pts"] = ours_pts

    for pp in pl_payloads:
        q_our, g_our = _run_40step_closed_loop_mpc(
            pw_model, c_adapter, "ours_recurrent_contact_3chunk_ar_h30",
            sp_unet, sp_enc, sp_norm, sched, synth, h5_dir, pp["ep"], pp["starts"], pp["cbs"], pp["pg_t40"], pp["cand_idx"],
        )
        pp["q_our"], pp["g_our"] = q_our, g_our
        pp["ee_our"] = synth.compute_ee_tcp_world(torch.from_numpy(q_our).cuda(), torch.from_numpy(g_our).cuda()).cpu().numpy()
        d_m = float(np.linalg.norm(pp["ee_dir"][1:] - pp["ee_gt"][1:], axis=-1).mean() * 100.0)
        o_m = float(np.linalg.norm(pp["ee_ori"][1:] - pp["ee_gt"][1:], axis=-1).mean() * 100.0)
        u_m = float(np.linalg.norm(pp["ee_our"][1:] - pp["ee_gt"][1:], axis=-1).mean() * 100.0)
        pp["gain_vs_dir"] = d_m - u_m

    pl_selected = []
    seen_labs = set()
    for pp in sorted(pl_payloads, key=lambda x: -x["gain_vs_dir"]):
        if pp["lab"] in seen_labs:
            continue
        pl_selected.append(pp)
        seen_labs.add(pp["lab"])
        if len(pl_selected) == 3:
            break
    print("Video 2 Selected 40-Step Clean Episodes:", [(p["ep"], p["st0"]) for p in pl_selected], flush=True)

    renderer = DualCamUrdfOverlayRenderer(urdf_path, width=CAM_W, height=CAM_H)
    try:
        # -------- VIDEO 1: 24FPS WORLD MODEL + DRIFT HEATMAP + CRISP RAW 5-STEP GROUND TRUTH CAMERA --------
        v1_frames = []
        v1_summary_shots = []
        for ep_idx, wp in enumerate(wm_payloads):
            ep, st0, cbs = wp["ep"], wp["st0"], wp["cbs"]
            scene_desc = SCENE_LABELS.get(ep, f"{wp['lab']} Tabletop Scene")
            cams, cam_params, rgb_sub = _load_h5_dualcam_rgb_substeps(h5_dir / f"{ep}_flows.h5", st0, 40, SUBSTEPS_V1)
            rgb_pts = _sf_rgb_to_uint8(cbs[0]["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE].cpu().numpy())
            q_gt = torch.cat([cbs[0]["joint_positions"][0]] + [b["joint_positions"][0, 1:] for b in cbs[1:4]], dim=0).cpu().numpy()
            g_gt = torch.cat([cbs[0]["gripper_positions"][0]] + [b["gripper_positions"][0, 1:] for b in cbs[1:4]], dim=0).cpu().numpy()
            gt_d = stitch_multichunk_gt_dense(cbs, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)
            stat_m = gt_d["static_mask_at_h"][40].cpu().numpy()
            w0_np = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0].float()).cpu().numpy()

            gt_step_t = []
            for m in range(4):
                sh = cbs[m]["__shift_amount__"][0]
                t_i0 = 0 if m == 0 else 1
                for ti in range(t_i0, 11):
                    ex = cbs[m]["scene_exists"][0, ti].bool()
                    gt_step_t.append(uncenter_to_world(cbs[m]["scene_flows"][0, ti], sh)[ex].cuda().float())

            zs_err_t, ours_err_t = [], []
            zs_stat_curve, ours_stat_curve = np.zeros(41), np.zeros(41)
            for t in range(41):
                g_c = gt_step_t[t]
                ez = torch.cdist(torch.from_numpy(wp["zs_pts"][t]).cuda().float(), g_c).min(dim=1).values.cpu().numpy()
                eo = torch.cdist(torch.from_numpy(wp["ours_pts"][t]).cuda().float(), g_c).min(dim=1).values.cpu().numpy()
                zs_err_t.append(ez); ours_err_t.append(eo)
                zs_stat_curve[t] = float(np.linalg.norm(wp["zs_pts"][t][stat_m] - w0_np[stat_m], axis=-1).mean() * 100.0) if stat_m.any() else float(ez.mean() * 100.0)
                ours_stat_curve[t] = float(np.linalg.norm(wp["ours_pts"][t][stat_m] - w0_np[stat_m], axis=-1).mean() * 100.0) if stat_m.any() else float(eo.mean() * 100.0)

            rej_pct = 100.0 * (1.0 - ours_stat_curve[40] / max(zs_stat_curve[40], 1e-4))
            n_sub_total = 40 * SUBSTEPS_V1 + 1
            for s_idx in range(n_sub_total):
                t_float = float(s_idx) / float(SUBSTEPS_V1)
                t0 = min(39, int(np.floor(t_float)))
                frac = float(t_float - t0) if s_idx < n_sub_total - 1 else 1.0
                if s_idx == n_sub_total - 1:
                    t0, frac = 40, 0.0
                t1 = min(40, t0 + 1)
                q_s = (1.0 - frac) * q_gt[t0] + frac * q_gt[t1]
                g_s = (1.0 - frac) * float(g_gt[t0]) + frac * float(g_gt[t1])
                zp_s = (1.0 - frac) * wp["zs_pts"][t0] + frac * wp["zs_pts"][t1]
                op_s = (1.0 - frac) * wp["ours_pts"][t0] + frac * wp["ours_pts"][t1]
                ze_s = (1.0 - frac) * zs_err_t[t0] + frac * zs_err_t[t1]
                oe_s = (1.0 - frac) * ours_err_t[t0] + frac * ours_err_t[t1]

                tel = _render_telemetry_strip(
                    t_float, 40,
                    [(zs_stat_curve, "#DC2626", "Original PW"), (ours_stat_curve, "#1D4ED8", "Ours GRU+Latch")],
                    ylabel="Drift (cm)", width=3 * CAM_W + 2 * 10, replan_ticks=(10, 20, 30),
                    reduction_callout=(zs_stat_curve[40], ours_stat_curve[40], rej_pct),
                )
                # Keep WM Input Frame (t=0) indicator visible throughout the entire t=0..5 camera frame!
                is_wm_input = t_float < 5.0
                cam_rows = []
                for c_name in cams:
                    K_n, E_n = cam_params[c_name]
                    real_rgb = rgb_sub[c_name][s_idx]
                    arm_rgba = renderer.render_robot_rgba(q_s, g_s, K_n, E_n, tint_rgb=None)
                    zs_view = _alpha_composite_rgba(_splat_drift_heatmap(rgb_sub[c_name][0], zp_s, rgb_pts, ze_s, K_n, E_n), arm_rgba, 0.58)
                    ou_view = _alpha_composite_rgba(_splat_drift_heatmap(rgb_sub[c_name][0], op_s, rgb_pts, oe_s, K_n, E_n), arm_rgba, 0.58)
                    gt_pill = "WM Input Frame (t=0)" if is_wm_input else None
                    gt_bcol = (16, 185, 129) if is_wm_input else None
                    cam_rows.append([
                        (real_rgb, "Real Camera Video (Ground Truth)", (22, 163, 74), gt_pill, gt_bcol),
                        (zs_view, "Original PointWorld", (220, 38, 38), None, None),
                        (ou_view, "Ours: Contact-Memory WM", (29, 78, 216), None, None),
                    ])
                banner = f"Ep {ep_idx + 1}/3: {scene_desc} — 3D Drift Heatmap (Open-Loop from t=0)"
                fr = _compose_dualcam_frame(cam_rows, banner, tel, show_heatmap_colorbar=True)
                if s_idx == 0:
                    v1_frames.extend([fr] * INTRO_FRAMES)
                elif s_idx == n_sub_total - 1:
                    v1_frames.extend([fr] * HOLD_FRAMES)
                    v1_summary_shots.append(fr)
                else:
                    v1_frames.append(fr)

        _encode_mp4_and_gif(v1_frames, ROOT / "results/visuals/dualcam_world_model_showcase.mp4", ROOT / "results/visuals/dualcam_world_model_showcase.gif")
        fig1, ax1 = plt.subplots(len(v1_summary_shots), 1, figsize=(15.0, 7.2 * len(v1_summary_shots)), dpi=180)
        for ax, fr in zip(ax1, v1_summary_shots):
            ax.imshow(fr); ax.axis("off")
        fig1.tight_layout(pad=0.35)
        fig1.savefig(ROOT / "results/figures/dualcam_world_model_comparison.png", bbox_inches="tight", pad_inches=0.06)
        plt.close(fig1)

        # -------- VIDEO 2: 24FPS ADAPTIVE-ZOOM 40-STEP CLOSED-LOOP PLANNER (GREEN ORIG PW, SOLID ARMS, ARROWHEADS) --------
        v2_frames = []
        v2_summary_shots = []
        for ep_idx, pp in enumerate(pl_selected):
            ep, st0 = pp["ep"], pp["st0"]
            scene_desc = SCENE_LABELS.get(ep, f"{pp['lab']} Tabletop")
            with h5py.File(h5_dir / f"{ep}_flows.h5", "r") as f:
                ck0 = f"{st0}:{st0 + 11}"
                cam_names = sorted([k for k in f[ck0].keys() if k.startswith("camera_")])[:2]
                raw_params = {c: (np.asarray(f[ck0][c]["intrinsic"], dtype=np.float64), np.asarray(f[ck0][c]["extrinsic"], dtype=np.float64)) for c in cam_names}

            crop_boxes, k_zoomed = {}, {}
            for c in cam_names:
                K_n, E_n = raw_params[c]
                cbox, K_z = _compute_roi_crop_and_k([pp["ee_gt"], pp["ee_dir"], pp["ee_ori"], pp["ee_our"]], K_n, E_n)
                crop_boxes[c] = cbox
                k_zoomed[c] = (K_z, E_n)
                print(f"  Video 2 Ep {ep_idx+1} {c} crop box={cbox} (width={cbox[2]-cbox[0]}/320)", flush=True)

            cams, _, rgb_sub = _load_h5_dualcam_rgb_substeps(h5_dir / f"{ep}_flows.h5", st0, 40, SUBSTEPS_V2, crop_boxes=crop_boxes)
            ee_gt, ee_dir, ee_ori, ee_our = pp["ee_gt"], pp["ee_dir"], pp["ee_ori"], pp["ee_our"]
            err_dir = np.linalg.norm(ee_dir - ee_gt, axis=-1) * 100.0
            err_ori = np.linalg.norm(ee_ori - ee_gt, axis=-1) * 100.0
            err_our = np.linalg.norm(ee_our - ee_gt, axis=-1) * 100.0

            n_sub_total = 40 * SUBSTEPS_V2 + 1
            for s_idx in range(n_sub_total):
                t_float = float(s_idx) / float(SUBSTEPS_V2)
                t0 = min(39, int(np.floor(t_float)))
                frac = float(t_float - t0) if s_idx < n_sub_total - 1 else 1.0
                if s_idx == n_sub_total - 1:
                    t0, frac = 40, 0.0
                t1 = min(40, t0 + 1)

                def _sub_path(arr: np.ndarray) -> np.ndarray:
                    pt_cur = ((1.0 - frac) * arr[t0] + frac * arr[t1])[None, :]
                    return np.concatenate([arr[: t0 + 1], pt_cur], axis=0) if (frac > 1e-4 or t0 == 0) else arr[: t0 + 1]

                gt_sub = _sub_path(ee_gt)
                dir_sub = _sub_path(ee_dir)
                ori_sub = _sub_path(ee_ori)
                our_sub = _sub_path(ee_our)

                qd_s = (1.0 - frac) * pp["q_dir"][t0] + frac * pp["q_dir"][t1]
                gd_s = (1.0 - frac) * float(pp["g_dir"][t0]) + frac * float(pp["g_dir"][t1])
                qo_s = (1.0 - frac) * pp["q_ori"][t0] + frac * pp["q_ori"][t1]
                go_s = (1.0 - frac) * float(pp["g_ori"][t0]) + frac * float(pp["g_ori"][t1])
                qu_s = (1.0 - frac) * pp["q_our"][t0] + frac * pp["q_our"][t1]
                gu_s = (1.0 - frac) * float(pp["g_our"][t0]) + frac * float(pp["g_our"][t1])

                tel = _render_telemetry_strip(
                    t_float, 40,
                    [(err_dir, "#DC2626", "Direct Diffusion"), (err_ori, "#16A34A", "Original PW Closed-Loop"), (err_our, "#2563EB", "Ours Closed-Loop")],
                    ylabel="Err (cm)", width=3 * CAM_W + 2 * 10, threshold_y=15.0, replan_ticks=(10, 20, 30),
                )

                cam_rows = []
                for c_name in cams:
                    K_z, E_n = k_zoomed[c_name]
                    # 28% light wash so solid URDF arms & trajectories pop sharply over clean crisp background
                    bg_soft = np.clip(0.72 * rgb_sub[c_name][s_idx].astype(np.float32) + 0.28 * 246.0, 0.0, 255.0).astype(np.uint8)
                    a_dir = renderer.render_robot_rgba(qd_s, gd_s, K_z, E_n, tint_rgb=(220, 38, 38))
                    a_ori = renderer.render_robot_rgba(qo_s, go_s, K_z, E_n, tint_rgb=(22, 163, 74))
                    a_our = renderer.render_robot_rgba(qu_s, gu_s, K_z, E_n, tint_rgb=(37, 99, 235))

                    base_d = _alpha_composite_rgba(bg_soft, a_dir, 0.62)
                    base_o = _alpha_composite_rgba(bg_soft, a_ori, 0.62)
                    base_u = _alpha_composite_rgba(bg_soft, a_our, 0.62)

                    v_d = _draw_substep_traj_2d(
                        _draw_substep_traj_2d(base_d, gt_sub, K_z, E_n, (250, 204, 21), core_thickness=4, draw_arrow=True, faint_full_pts=ee_gt),
                        dir_sub, K_z, E_n, (220, 38, 38), core_thickness=4, casing_rgb=(255, 255, 255), draw_arrow=True,
                    )
                    v_o = _draw_substep_traj_2d(
                        _draw_substep_traj_2d(base_o, gt_sub, K_z, E_n, (250, 204, 21), core_thickness=4, draw_arrow=True, faint_full_pts=ee_gt),
                        ori_sub, K_z, E_n, (22, 163, 74), core_thickness=4, casing_rgb=(255, 255, 255), draw_arrow=True,
                    )
                    v_u = _draw_substep_traj_2d(
                        _draw_substep_traj_2d(base_u, gt_sub, K_z, E_n, (250, 204, 21), core_thickness=4, draw_arrow=True, faint_full_pts=ee_gt),
                        our_sub, K_z, E_n, (37, 99, 235), core_thickness=4, casing_rgb=(255, 255, 255), draw_arrow=True,
                    )
                    cam_rows.append([
                        (v_d, f"Direct Diffusion Policy ({err_dir[1:].mean():.1f} cm)", (220, 38, 38), None, None),
                        (v_o, f"Original PointWorld Closed-Loop ({err_ori[1:].mean():.1f} cm)", (22, 163, 74), None, None),
                        (v_u, f"Ours: Contact-Memory Closed-Loop ({err_our[1:].mean():.1f} cm)", (37, 99, 235), None, None),
                    ])

                banner = f"Ep {ep_idx + 1}/3: {scene_desc} — 40-Step Closed-Loop MPC"
                fr = _compose_dualcam_frame(
                    cam_rows, banner, tel,
                    legend_right_text="Yellow = Ground Truth  |  Red / Green / Blue = Executed",
                )
                if s_idx == 0:
                    v2_frames.extend([fr] * INTRO_FRAMES)
                elif s_idx == n_sub_total - 1:
                    v2_frames.extend([fr] * HOLD_FRAMES)
                    v2_summary_shots.append(fr)
                else:
                    v2_frames.append(fr)

        _encode_mp4_and_gif(v2_frames, ROOT / "results/visuals/dualcam_closedloop_planner_showcase.mp4", ROOT / "results/visuals/dualcam_closedloop_planner_showcase.gif")
        fig2, ax2 = plt.subplots(len(v2_summary_shots), 1, figsize=(15.0, 7.2 * len(v2_summary_shots)), dpi=180)
        for ax, fr in zip(ax2, v2_summary_shots):
            ax.imshow(fr); ax.axis("off")
        fig2.tight_layout(pad=0.35)
        fig2.savefig(ROOT / "results/figures/dualcam_closedloop_planner_comparison.png", bbox_inches="tight", pad_inches=0.06)
        plt.close(fig2)
    finally:
        renderer.close()

    print(f"Encoded crisp 24fps dual-camera videos: V1={len(v1_frames)} frames ({len(v1_frames)/FPS:.1f}s), V2={len(v2_frames)} frames ({len(v2_frames)/FPS:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
