#!/usr/bin/env python3
"""Render smooth 24fps zoomed 3D Simulator videos, drift heatmaps, telemetry curves, filmstrips, and interactive HTML."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda

FPS = 24
SUBSTEPS = 6
INTRO_FRAMES = 22
HOLD_FRAMES = 44

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BANNER = ImageFont.truetype(FONT_BOLD_PATH, 23)
FONT_TITLE = ImageFont.truetype(FONT_BOLD_PATH, 19)
FONT_SUB = ImageFont.truetype(FONT_REG_PATH, 15)
FONT_SMALL = ImageFont.truetype(FONT_BOLD_PATH, 14)


def _look_at_pose(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    true_up = np.cross(right, fwd)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = true_up
    pose[:3, 2] = -fwd
    pose[:3, 3] = eye
    return pose


class ArticulatedUrdfSceneRenderer:
    """Fast cached EGL offscreen renderer for Franka Panda + Robotiq 2F-85 URDF + point clouds + 3D tubes."""

    def __init__(self, urdf_path: Path, width: int = 540, height: int = 440, point_size: float = 5.2):
        self.urdf = yourdfpy.URDF.load(str(urdf_path.resolve()))
        self.width = int(width)
        self.height = int(height)
        self.renderer = pyrender.OffscreenRenderer(self.width, self.height, point_size=float(point_size))

        self.urdf.update_cfg({"panda_joint1": 0.0, "panda_joint4": -1.5, "panda_joint6": 1.5, "finger_joint": 0.0})
        self.geom_meshes: list[tuple[str, pyrender.Mesh]] = []
        base_scene = self.urdf.scene
        for node_name in base_scene.graph.nodes_geometry:
            _, geom_name = base_scene.graph.get(node_name)
            tm = base_scene.geometry[geom_name]
            if isinstance(tm, trimesh.Trimesh) and len(tm.vertices) > 0:
                pm = pyrender.Mesh.from_trimesh(tm, smooth=False)
                self.geom_meshes.append((node_name, pm))

    def close(self) -> None:
        self.renderer.delete()

    def render_frame(
        self,
        q7: np.ndarray,
        g1: float,
        points_world: np.ndarray,
        colors_rgb_u8: np.ndarray,
        cam_eye: np.ndarray,
        cam_target: np.ndarray,
        overlay_paths: list[tuple[np.ndarray, tuple[int, int, int], float]] | None = None,
        extra_cloud: tuple[np.ndarray, np.ndarray] | None = None,
        goal_sphere: tuple[np.ndarray, tuple[int, int, int], float] | None = None,
    ) -> np.ndarray:
        cfg = {f"panda_joint{i + 1}": float(q7[i]) for i in range(7)}
        cfg["finger_joint"] = float(np.clip(g1, 0.0, 0.725))
        self.urdf.update_cfg(cfg)

        scene = pyrender.Scene(bg_color=[246, 248, 251, 255], ambient_light=[0.50, 0.50, 0.50])
        sg = self.urdf.scene.graph
        for node_name, pm in self.geom_meshes:
            tf, _ = sg.get(node_name)
            scene.add(pm, pose=tf)

        if points_world.shape[0] > 0:
            scene.add(pyrender.Mesh.from_points(points_world.astype(np.float32), colors=colors_rgb_u8))
        if extra_cloud is not None and extra_cloud[0].shape[0] > 0:
            scene.add(pyrender.Mesh.from_points(extra_cloud[0].astype(np.float32), colors=extra_cloud[1]))

        if goal_sphere is not None:
            g_pos, g_col, g_rad = goal_sphere
            sph = trimesh.creation.icosphere(subdivisions=2, radius=float(g_rad))
            sph.visual.vertex_colors = np.array([g_col[0], g_col[1], g_col[2], 240], dtype=np.uint8)
            tf_s = np.eye(4, dtype=np.float64)
            tf_s[:3, 3] = g_pos
            scene.add(pyrender.Mesh.from_trimesh(sph, smooth=False), pose=tf_s)

        if overlay_paths:
            for pts_path, col_rgb, rad in overlay_paths:
                if pts_path.shape[0] < 2:
                    continue
                for j in range(pts_path.shape[0] - 1):
                    p_a, p_b = pts_path[j], pts_path[j + 1]
                    seg = p_b - p_a
                    length = float(np.linalg.norm(seg))
                    if length < 1e-4:
                        continue
                    cyl = trimesh.creation.cylinder(radius=rad, height=length, sections=8)
                    cyl.visual.vertex_colors = np.array([col_rgb[0], col_rgb[1], col_rgb[2], 240], dtype=np.uint8)
                    mid = 0.5 * (p_a + p_b)
                    tf_c = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], seg / length)
                    tf_c[:3, 3] = mid
                    scene.add(pyrender.Mesh.from_trimesh(cyl, smooth=False), pose=tf_c)

                # Add 3D directional cone arrowhead on primary tubes (rad >= 0.005 m)
                if rad >= 0.005:
                    p_end = pts_path[-1]
                    tangent = p_end - pts_path[0]
                    for j in range(pts_path.shape[0] - 2, -1, -1):
                        cand = p_end - pts_path[j]
                        if float(np.linalg.norm(cand)) >= 0.020:
                            tangent = cand
                            break
                    t_norm = float(np.linalg.norm(tangent))
                    if t_norm >= 1e-3:
                        t_dir = tangent / t_norm
                        cone_h = rad * 4.8
                        cone = trimesh.creation.cone(radius=rad * 2.3, height=cone_h, sections=12)
                        cone.visual.vertex_colors = np.array([col_rgb[0], col_rgb[1], col_rgb[2], 250], dtype=np.uint8)
                        tf_cone = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], t_dir)
                        # Trimesh cone base sits at z=0 and apex at z=cone_h; center around p_end
                        tf_cone[:3, 3] = p_end - t_dir * (0.25 * cone_h)
                        scene.add(pyrender.Mesh.from_trimesh(cone, smooth=False), pose=tf_cone)

        cpose = _look_at_pose(cam_eye, cam_target)
        cam = pyrender.PerspectiveCamera(yfov=np.pi / 3.6, znear=0.04, zfar=8.0)
        scene.add(cam, pose=cpose)
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.3), pose=cpose)
        fill_pose = _look_at_pose(cam_target + np.array([-0.5, 0.7, 1.1]), cam_target)
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.1), pose=fill_pose)
        color, _ = self.renderer.render(scene)
        return color


def _sf_rgb_to_uint8(raw_sf_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_sf_rgb, dtype=np.float32)
    if arr.max() <= 1.2 and arr.min() >= -0.2:
        arr = np.clip(arr, 0.0, 1.0) * 255.0
    else:
        arr = np.clip(arr, 0.0, 255.0)
    return arr.astype(np.uint8)


def _error_heatmap_colors(rgb_u8: np.ndarray, err_m: np.ndarray) -> np.ndarray:
    """Tint predicted 3D points amber (>1.5 cm) to bright red (>=5 cm) relative to GT."""
    e = err_m[:, None]
    cols = rgb_u8.astype(np.float32)
    amber = np.array([[245.0, 158.0, 11.0]], dtype=np.float32)
    red = np.array([[239.0, 68.0, 68.0]], dtype=np.float32)
    t1 = np.clip((e - 0.015) / 0.025, 0.0, 1.0)
    t2 = np.clip((e - 0.040) / 0.025, 0.0, 1.0)
    out = np.where(e <= 0.040, (1.0 - t1) * cols + t1 * amber, (1.0 - t2) * amber + t2 * red)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _render_telemetry_strip(
    t_float: float,
    t_max: int,
    series: list[tuple[np.ndarray, str, str]],
    ylabel: str,
    width: int,
    height: int = 165,
    threshold_y: float | None = None,
    replan_ticks: tuple[int, ...] = (),
    reduction_callout: tuple[float, float, float] | None = None,
) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100)
    ts_all = np.arange(t_max + 1, dtype=np.float32)
    t_floor = min(t_max - 1, max(0, int(np.floor(t_float))))
    frac = float(np.clip(t_float - t_floor, 0.0, 1.0))
    ts_sub = np.concatenate([ts_all[: t_floor + 1], np.array([t_float], dtype=np.float32)])

    ymax = max(5.5, max(float(np.max(y)) for y, _, _ in series) * 1.18)
    for y_arr, col, lbl in series:
        y_cur = (1.0 - frac) * float(y_arr[t_floor]) + frac * float(y_arr[min(t_max, t_floor + 1)])
        ys_sub = np.concatenate([y_arr[: t_floor + 1], np.array([y_cur], dtype=np.float32)])
        ax.plot(ts_sub, ys_sub, color=col, linewidth=3.0, label=f"{lbl}: {y_cur:.1f} cm")
        ax.scatter([t_float], [y_cur], color=col, s=68, zorder=6, edgecolors="white", linewidths=1.2)
    if threshold_y is not None:
        ax.axhline(threshold_y, color="#64748B", linestyle="--", linewidth=1.6, label=f"Success < {threshold_y:.0f} cm")
    for rt in replan_ticks:
        ax.axvline(rt, color="#0284C7", linestyle=":", linewidth=1.4, alpha=0.8)

    if reduction_callout is not None and t_float >= t_max - 1.5:
        y_hi, y_lo, pct = reduction_callout
        ax.annotate(
            "", xy=(t_max, y_lo), xytext=(t_max, y_hi),
            arrowprops=dict(arrowstyle="<->", color="#047857", lw=2.5, shrinkA=2, shrinkB=2),
        )
        ax.text(
            t_max - 0.8, 0.55 * y_hi + 0.45 * y_lo, f"↓ {pct:.0f}% Drift Reduced",
            color="#047857", fontsize=13.5, fontweight="bold", ha="right", va="center",
        )

    ax.set_xlim(0, t_max + 0.6)
    ax.set_ylim(0.0, ymax)
    ax.set_ylabel(ylabel, fontsize=12.0, fontweight="bold")
    ax.set_xlabel(f"Simulation Step  t = {int(round(t_float)):02d} / {t_max}", fontsize=12.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.5)
    ax.legend(loc="upper left", ncol=len(series) + (1 if threshold_y else 0), fontsize=12.0, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.052, right=0.988, top=0.92, bottom=0.28)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return cv2.resize(buf, (width, height), interpolation=cv2.INTER_AREA)


def _draw_colorbar_header(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int) -> None:
    bar_h = 15
    for i in range(w):
        f = i / max(1, w - 1)
        if f < 0.5:
            t = f / 0.5
            r, g, b = int(203 * (1 - t) + 245 * t), int(213 * (1 - t) + 158 * t), int(225 * (1 - t) + 11 * t)
        else:
            t = (f - 0.5) / 0.5
            r, g, b = int(245 * (1 - t) + 239 * t), int(158 * (1 - t) + 68 * t), int(11 * (1 - t) + 68 * t)
        draw.line([(x0 + i, y0), (x0 + i, y0 + bar_h)], fill=(r, g, b))
    draw.rectangle([x0, y0, x0 + w, y0 + bar_h], outline=(248, 250, 252), width=1)
    draw.text((x0, y0 + bar_h + 4), "0 cm", fill=(226, 232, 240), font=FONT_SMALL)
    draw.text((x0 + w // 2 - 22, y0 + bar_h + 4), "2.5 cm", fill=(253, 224, 71), font=FONT_SMALL)
    draw.text((x0 + w - 92, y0 + bar_h + 4), ">=5 cm Drift", fill=(252, 165, 165), font=FONT_SMALL)


def _compose_panel_grid(
    panels: list[tuple[np.ndarray, str, str, tuple[int, int, int]]],
    banner_title: str,
    telemetry_img: np.ndarray,
    show_heatmap_colorbar: bool = False,
    legend_right_text: str | None = None,
) -> np.ndarray:
    """Stack 3 large-font 3D panels horizontally with synchronized bottom telemetry chart."""
    pw, ph = panels[0][0].shape[1], panels[0][0].shape[0]
    header_h = 60
    panel_hdr_h = 68
    pad = 10
    total_w = 3 * pw + 4 * pad
    total_h = header_h + panel_hdr_h + ph + pad + telemetry_img.shape[0] + pad

    canvas = Image.new("RGB", (total_w, total_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=(15, 23, 42))
    draw.text((18, 17), banner_title, fill=(248, 250, 252), font=FONT_BANNER)
    if show_heatmap_colorbar:
        _draw_colorbar_header(draw, total_w - 340, 12, 318)
    elif legend_right_text:
        draw.rounded_rectangle([total_w - 430, 11, total_w - 16, header_h - 11], radius=8, fill=(30, 41, 59), outline=(250, 204, 21), width=2)
        draw.text((total_w - 415, 21), legend_right_text, fill=(250, 204, 21), font=FONT_SMALL)

    for i, (img_np, title, subtitle, accent) in enumerate(panels):
        x0 = pad + i * (pw + pad)
        y0 = header_h + 6
        draw.rectangle([x0, y0, x0 + pw, y0 + panel_hdr_h - 6], fill=(255, 255, 255), outline=accent, width=3)
        draw.rectangle([x0, y0, x0 + 12, y0 + panel_hdr_h - 6], fill=accent)
        draw.text((x0 + 20, y0 + 8), title, fill=(15, 23, 42), font=FONT_TITLE)
        draw.text((x0 + 20, y0 + 35), subtitle, fill=(71, 85, 105), font=FONT_SUB)
        canvas.paste(Image.fromarray(img_np), (x0, header_h + panel_hdr_h))

    y_tel = header_h + panel_hdr_h + ph + pad
    tel_res = Image.fromarray(telemetry_img).resize((total_w - 2 * pad, telemetry_img.shape[0]), Image.Resampling.BILINEAR)
    canvas.paste(tel_res, (pad, y_tel))
    return np.asarray(canvas, dtype=np.uint8)


def _save_video_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = FPS) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames = [Image.fromarray(f).resize((960, int(960 * f.shape[0] / f.shape[1])), Image.Resampling.BILINEAR) for f in frames[::4]]
    imageio.mimsave(str(gif_path), [np.asarray(g) for g in gif_frames], duration=int(1000 // max(1, fps // 4)), loop=0)

    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    tmp_dir = mp4_path.parent / f".tmp_frames_{mp4_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for idx, fr in enumerate(frames):
            Image.fromarray(fr).save(tmp_dir / f"f_{idx:04d}.png")
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _save_filmstrip(frames: list[np.ndarray], indices: list[int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected = [frames[min(len(frames) - 1, idx)] for idx in indices]
    fig, axes = plt.subplots(len(selected), 1, figsize=(15.0, 4.4 * len(selected)), dpi=180)
    if len(selected) == 1:
        axes = [axes]
    for ax, fr in zip(axes, selected):
        ax.imshow(fr); ax.axis("off")
    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


@torch.no_grad()
def _select_demo_episodes(stageC_eval_path: Path, stageD_eval_path: Path) -> tuple[str, int, str, int]:
    """Select clean active unseen evaluation episodes with strong trajectories."""
    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    ep_to_start = {r["episode_id"]: int(r["starts"][0]) for r in splits["multichunk_eval_chains"]}

    sc = json.loads(stageC_eval_path.read_text(encoding="utf-8"))
    best_c_row = None
    best_c_score = -1e9
    for rec in sc["per_chain"]:
        m_dict = rec.get("metrics", rec)
        a40 = m_dict.get("pretrained_zero_shot_ar", {}).get("40", {})
        c40 = m_dict.get("stageC_v1_pointwise_gru", {}).get("40", {})
        a_tm, c_tm = a40.get("true_mover_l2_cm"), c40.get("true_mover_l2_cm")
        a_sd, c_sd = a40.get("static_drift_l2_cm"), c40.get("static_drift_l2_cm")
        if a_tm is None or c_tm is None or a_sd is None or c_sd is None:
            continue
        gain = (a_sd - c_sd) + 0.5 * (a_tm - c_tm)
        if gain > best_c_score:
            best_c_score = gain
            ep = rec["episode_id"]
            best_c_row = (ep, ep_to_start[ep])

    sd = json.loads(stageD_eval_path.read_text(encoding="utf-8"))
    best_d_row = None
    best_d_score = -1e9
    for rec in sd["per_chain"]:
        b_err = float(rec["base_direct_ee_cm"])
        rr_err = float(rec["strategy_results"]["ours_contact_memory_30step_rerank"]["top1_ee_trajectory_l2_cm"])
        gain_d = b_err - rr_err
        # Prefer large clear sweep episodes such as IPRL+edf28ef3 or AUTOLab over stationary small sweeps
        bonus = 3.0 if rec["lab"] in ("IPRL", "AUTOLab", "WEIRD") else 0.0
        if gain_d + bonus > best_d_score and rr_err < 16.5:
            best_d_score = gain_d + bonus
            best_d_row = (rec["episode_id"], int(rec["start0"]))
    if best_d_row is None:
        r0 = sd["per_chain"][0]
        best_d_row = (r0["episode_id"], int(r0["start0"]))
    assert best_c_row is not None
    return best_c_row[0], best_c_row[1], best_d_row[0], best_d_row[1]


def _export_interactive_plotly_html(demo_b: dict, out_html: Path) -> None:
    """Create a standalone self-contained rotatable 3D HTML visualizer with Play/Step slider."""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"Direct Policy ({demo_b['base_err_cm']:.1f} cm)",
            f"Ours Contact-Memory Rerank K=16 ({demo_b['cem_err_cm']:.1f} cm)",
            f"Real Ground Truth ({demo_b['lab']})",
        ),
    )

    p0_sub = demo_b["p0"][::4]
    rgb_sub = demo_b["rgb0"][::4]
    col_str = [f"rgb({r},{g},{b})" for r, g, b in rgb_sub]
    tgt_sub = demo_b["m_tgt"][::2]

    for col_idx, (ee_exec, label_exec, col_line) in enumerate(
        [
            (demo_b["ee_base"], "Direct Policy EE", "#DC2626"),
            (demo_b["ee_cem"], "Ours Selected EE", "#1D4ED8"),
            (demo_b["ee_gt"], "Ground Truth EE", "#CA8A04"),
        ],
        start=1,
    ):
        fig.add_trace(
            go.Scatter3d(
                x=p0_sub[:, 0], y=p0_sub[:, 1], z=p0_sub[:, 2],
                mode="markers", marker=dict(size=2.2, color=col_str, opacity=0.72),
                name="Scene P_0", showlegend=(col_idx == 1),
            ),
            row=1, col=col_idx,
        )
        if tgt_sub.shape[0] > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=tgt_sub[:, 0], y=tgt_sub[:, 1], z=tgt_sub[:, 2],
                    mode="markers", marker=dict(size=3.0, color="#06B6D4", opacity=0.80),
                    name="Goal Region M_tgt", showlegend=(col_idx == 1),
                ),
                row=1, col=col_idx,
            )
        if col_idx == 2:
            c_arr = demo_b["costs_16"]
            c_norm = (c_arr - c_arr.min()) / max(float(c_arr.max() - c_arr.min()), 1e-6)
            for k in range(demo_b["ee_16"].shape[0]):
                ek = demo_b["ee_16"][k]
                rc = int(235 * c_norm[k] + 22 * (1.0 - c_norm[k]))
                gc = int(60 * c_norm[k] + 163 * (1.0 - c_norm[k]))
                bc = int(60 * c_norm[k] + 74 * (1.0 - c_norm[k]))
                fig.add_trace(
                    go.Scatter3d(
                        x=ek[:, 0], y=ek[:, 1], z=ek[:, 2],
                        mode="lines", line=dict(width=2.5, color=f"rgba({rc},{gc},{bc},0.48)"),
                        name=f"Cand {k} (cost={c_arr[k]:.3f})", showlegend=False,
                    ),
                    row=1, col=2,
                )
        fig.add_trace(
            go.Scatter3d(
                x=ee_exec[:, 0], y=ee_exec[:, 1], z=ee_exec[:, 2],
                mode="lines+markers", line=dict(width=6, color=col_line),
                marker=dict(size=4, color=col_line), name=label_exec,
            ),
            row=1, col=col_idx,
        )

    fig.update_layout(
        title=f"3D Interactive Trajectory & World-Model Cost Simulator ({demo_b['lab']} Lab — Drag to Rotate / Zoom)",
        height=620,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stagec-eval", type=Path, default=ROOT / "results/stageC/recurrent_rollout_eval.json")
    parser.add_argument("--staged-eval", type=Path, default=ROOT / "results/stageD/policy_reranking_eval.json")
    cli = parser.parse_args()

    ep_a, start_a, ep_b, start_b = _select_demo_episodes(cli.stagec_eval, cli.staged_eval)
    print(f"Selected Demo A (24fps 40-step World Model): {ep_a} @ t={start_a}", flush=True)
    print(f"Selected Demo B (24fps 30-step Planner):     {ep_b} @ t={start_b}", flush=True)

    splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text(encoding="utf-8"))
    eval_man = json.loads((ROOT / "data/phase2/manifests/multichunk_eval_wds_manifest.json").read_text(encoding="utf-8"))
    cfg_d = json.loads((ROOT / "configs/stageD_reranker.json").read_text(encoding="utf-8"))
    h5_dir = ROOT / "data/phase2/raw/restored/droid/flows-fs-optimized"
    urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"

    os.chdir(ROOT / "PointWorld")
    pw_model, pw_args, _ = load_model(ROOT)
    configure_batched_determinism(pw_model)
    pw_model.eval()
    synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")
    eval_batches = _load_wds_test_batches(ROOT, ROOT / "data/phase2/processed/wds_multichunk_eval", len(eval_man["test_clip_keys"]), pw_model, pw_args)

    # Collect pristine Stage A (Original PointWorld Zero-Shot AR) before LoRA injection
    row_a = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep_a and int(r["starts"][0]) == start_a)
    cbs_a = [_to_cuda(eval_batches[wk]) for wk in row_a["wds_keys"][:4]]
    rgb_a = _sf_rgb_to_uint8(cbs_a[0]["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE].cpu().numpy())
    in0_a = model_inputs(cbs_a[0], torch.arange(cbs_a[0]["scene_flows"].shape[2], device="cuda"))
    with DeterministicSparseConvolution(pw_model):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dino0_a = extract_initial_dino_features(pw_model, in0_a).detach()
            enc0_a = pw_model.encode_scene_features(in0_a)
            out0_a = pw_model(in0_a, training=False, encoded_scene_feat0=enc0_a)
        seq0_a = uncenter_to_world(out0_a["scene_flows"][0], cbs_a[0]["__shift_amount__"][0].float())
        w0_a = uncenter_to_world(cbs_a[0]["scene_flows"][0, 0], cbs_a[0]["__shift_amount__"][0].float())
        zs_pts = [seq0_a[t].cpu().numpy() for t in range(11)]
        cur_a = seq0_a[10]
        for m in range(1, 4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                in_m, enc_m, cc_m = build_advected_chunk_inputs(pw_model, in0_a, dino0_a, cur_a, cbs_a[m])
                out_m = pw_model(in_m, training=False, encoded_scene_feat0=enc_m)
            seq_m = out_m["scene_flows"][0].float() + cc_m
            zs_pts.extend([seq_m[t].cpu().numpy() for t in range(1, 11)])
            cur_a = seq_m[10]

    # Inject Stage C-v1 weights for Demo A ("Ours") AND Demo B ("Ours Rerank")
    sc_cfg = json.loads((ROOT / "configs/stageC_recurrent.json").read_text(encoding="utf-8"))
    inject_ptv3_lightweight_adaptation(
        pw_model,
        lora_rank=int(sc_cfg["ptv3_lightweight_adaptation"]["lora_rank"]),
        unfreeze_norm_and_film=bool(sc_cfg["ptv3_lightweight_adaptation"]["unfreeze_norm_and_film"]),
    )
    c_ckpt = torch.load(ROOT / "checkpoints/stageC/pointwise_gru_v1.pt", map_location="cuda", weights_only=False)
    load_backbone_trainable_state(pw_model, c_ckpt["backbone_state"])
    c_adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
    c_adapter.load_state_dict(c_ckpt["adapter_state"]); c_adapter.eval()

    knn_a = build_knn_graph(w0_a, 16)
    with DeterministicSparseConvolution(pw_model):
        c_seqs, _ = rollout_chain_stageC(
            pw_model, c_adapter, "recurrent", in0_a, dino0_a, knn_a, cbs_a, use_bf16=True, require_grad=False
        )
    c_pts = [c_seqs[0][t].cpu().numpy() for t in range(11)]
    for m in range(1, 4):
        c_pts.extend([c_seqs[m][t].cpu().numpy() for t in range(1, 11)])

    q_gt_a = torch.cat([cbs_a[0]["joint_positions"][0]] + [b["joint_positions"][0, 1:] for b in cbs_a[1:4]], dim=0)
    g_gt_a = torch.cat([cbs_a[0]["gripper_positions"][0]] + [b["gripper_positions"][0, 1:] for b in cbs_a[1:4]], dim=0)
    ee_gt_a = synth.compute_ee_tcp_world(q_gt_a, g_gt_a).cpu().numpy()
    gt_dense_a = stitch_multichunk_gt_dense(cbs_a, match_radius_m=0.025, true_mover_threshold_m=0.05, static_threshold_m=0.015)

    gt_clouds_a = []
    gt_step_gpu_a = []
    for m in range(4):
        bm_sh = cbs_a[m]["__shift_amount__"][0]
        t0_i = 0 if m == 0 else 1
        for ti in range(t0_i, 11):
            ex_t = cbs_a[m]["scene_exists"][0, ti].bool()
            wm_t = uncenter_to_world(cbs_a[m]["scene_flows"][0, ti], bm_sh)[ex_t]
            gt_step_gpu_a.append(wm_t.cuda().float())
            rgb_t = _sf_rgb_to_uint8(cbs_a[m]["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE][ex_t].cpu().numpy())
            gt_clouds_a.append((wm_t.cpu().numpy(), rgb_t))

    stat_m = gt_dense_a["static_mask_at_h"][40].cpu().numpy()
    w0_a_np = w0_a.cpu().numpy()
    zs_err_t, ours_err_t = [], []
    zs_stat_curve, ours_stat_curve = np.zeros(41), np.zeros(41)
    for t in range(41):
        g_c = gt_step_gpu_a[t]
        ez = torch.cdist(torch.from_numpy(zs_pts[t]).cuda().float(), g_c).min(dim=1).values.cpu().numpy()
        eo = torch.cdist(torch.from_numpy(c_pts[t]).cuda().float(), g_c).min(dim=1).values.cpu().numpy()
        zs_err_t.append(ez); ours_err_t.append(eo)
        zs_stat_curve[t] = float(np.linalg.norm(zs_pts[t][stat_m] - w0_a_np[stat_m], axis=-1).mean() * 100.0) if stat_m.any() else float(ez.mean() * 100.0)
        ours_stat_curve[t] = float(np.linalg.norm(c_pts[t][stat_m] - w0_a_np[stat_m], axis=-1).mean() * 100.0) if stat_m.any() else float(eo.mean() * 100.0)

    # Demo B rollout using History+Goal SpatialCrossAttn Policy (consistent with Stage D main system)
    row_b = next(r for r in splits["multichunk_eval_chains"] if r["episode_id"] == ep_b and int(r["starts"][0]) == start_b)
    cbs_b = [_to_cuda(eval_batches[wk]) for wk in row_b["wds_keys"][:3]]
    sp_ckpt = torch.load(ROOT / cfg_d["policy_checkpoint_out"], map_location="cuda", weights_only=False)
    sp_norm = ActionNormalizer.from_state_dict(sp_ckpt["normalizer"])
    sp_enc = SpatialGoalPolicyEncoder(int(sp_ckpt.get("obs_dim", OBS_HIST_DIM)), 256).cuda()
    sp_enc.load_state_dict(sp_ckpt["obs_encoder_state"]); sp_enc.eval()
    sp_unet = SpatialGoalCrossAttnUNet1D(ACTION_DIM, 256, down_dims=(128, 256, 384)).cuda()
    sp_unet.load_state_dict(sp_ckpt["unet_state"]); sp_unet.eval()

    sched = CosineNoiseScheduler(int(cfg_d["action_supplier"]["train_diffusion_steps"]))
    q_gt_b = torch.cat([cbs_b[0]["joint_positions"][0]] + [b["joint_positions"][0, 1:] for b in cbs_b[1:3]], dim=0)
    g_gt_b = torch.cat([cbs_b[0]["gripper_positions"][0]] + [b["gripper_positions"][0, 1:] for b in cbs_b[1:3]], dim=0)
    ee_gt_b = synth.compute_ee_tcp_world(q_gt_b, g_gt_b).cpu().numpy()

    in0_b = model_inputs(cbs_b[0], torch.arange(cbs_b[0]["scene_flows"].shape[2], device="cuda"))
    dino0_b = extract_initial_dino_features(pw_model, in0_b).detach()
    feats_b = extract_policy_observation_features(cbs_b[0], dino0_b, synth)
    w0_b = uncenter_to_world(cbs_b[0]["scene_flows"][0, 0], cbs_b[0]["__shift_amount__"][0]).float()
    p0_h5_b = extract_h5_scene_cloud(h5_dir, ep_b, start_b, frame_idx=0, voxel_m=0.012, max_points=10000)
    pg_h5_b = extract_h5_scene_cloud(h5_dir, ep_b, start_b + 20, frame_idx=10, voxel_m=0.012, max_points=10000, bbox_ref=p0_h5_b, bbox_pad_m=0.10)
    p0_ref_b = torch.from_numpy(p0_h5_b).cuda() if p0_h5_b is not None else w0_b
    pg_t_b = torch.from_numpy(pg_h5_b).cuda() if pg_h5_b is not None else uncenter_to_world(cbs_b[2]["scene_flows"][0, 10], cbs_b[2]["__shift_amount__"][0]).float()
    reg_b = extract_leakfree_goal_regions(w0_b, pg_t_b, feats_b["ee0"], p0_sensor_ref=p0_ref_b)
    st_b, gt_tok_b = extract_spatial_scene_goal_tokens(feats_b["x_w"], feats_b["raw_sf"], feats_b["dino_v"], pg_t_b, feats_b["ee0"], goal_regions=reg_b, p0_sensor_ref=p0_ref_b)
    qh_b, gh_b, _ = extract_h5_past_history(h5_dir, ep_b, start_b, feats_b["q0"], feats_b["g0"])
    hist_b = extract_past_proprio_history(torch.from_numpy(qh_b), torch.from_numpy(gh_b), synth)
    obs_hist_b = torch.cat([feats_b["obs_vec"], hist_b], dim=-1)

    idx_b = 8 + next(i for i, r in enumerate(splits["multichunk_eval_chains"]) if r["episode_id"] == ep_b and int(r["starts"][0]) == start_b)
    q_cand16_b, g_cand16_b = sched.sample_candidates(sp_unet, sp_enc, obs_hist_b, sp_norm, feats_b["q0"], feats_b["g0"], K=16, seed=42 + 100 * idx_b, scene_tokens=st_b, goal_tokens=gt_tok_b)
    knn_b = build_knn_graph(w0_b, 16)
    r_chunks_b = synth.synthesize_3chunk_robot_batches(q_cand16_b, g_cand16_b)
    out_b16 = rollout_batched_candidates_stageD(
        pw_model, "ours_recurrent_contact_3chunk_ar_h30", c_adapter, cbs_b[0], knn_b, r_chunks_b, use_bf16=True, dino_feat0=dino0_b
    )
    ee_16_b = synth.compute_ee_tcp_world(q_cand16_b, g_cand16_b)
    costs_16_b = compute_leakfree_goal_trajectory_cost(
        out_b16["pred_final_world"], w0_b, pg_t_b, feats_b["ee0"], q_cand16_b, ee_16_b,
        g_k=g_cand16_b, pred_chunk_ends=out_b16["pred_chunk_ends"], pred_var_final=out_b16["pred_var_final"], goal_regions=reg_b,
    )
    k_star_b = int(torch.argmin(costs_16_b).item())

    ee_base_b = ee_16_b[0].cpu().numpy()
    ee_rr_b = ee_16_b[k_star_b].cpu().numpy()
    base_err_cm = float(np.linalg.norm(ee_base_b[1:] - ee_gt_b[1:], axis=-1).mean() * 100.0)
    rr_err_cm = float(np.linalg.norm(ee_rr_b[1:] - ee_gt_b[1:], axis=-1).mean() * 100.0)
    err_b_curve = np.linalg.norm(ee_base_b - ee_gt_b, axis=-1) * 100.0
    err_r_curve = np.linalg.norm(ee_rr_b - ee_gt_b, axis=-1) * 100.0

    # Render tight zoomed 3D videos at smooth 24 fps
    renderer = ArticulatedUrdfSceneRenderer(urdf_path, width=540, height=440, point_size=5.2)
    try:
        # -------- DEMO A: 40-STEP 3D WORLD MODEL DRIFT HEATMAP (24 FPS) --------
        target_a = np.mean(ee_gt_a, axis=0) * 0.72 + np.array([0.14, 0.0, 0.08])
        eye_a = target_a + np.array([0.60, -0.52, 0.42])
        q_gt_a_np, g_gt_a_np = q_gt_a.cpu().numpy(), g_gt_a.cpu().numpy()
        rej_pct = 100.0 * (1.0 - ours_stat_curve[40] / max(zs_stat_curve[40], 1e-4))
        sub_s = slice(None, None, 2)

        frames_a = []
        n_sub_a = 40 * SUBSTEPS + 1
        for s_idx in range(n_sub_a):
            t_float = float(s_idx) / float(SUBSTEPS)
            t0 = min(39, int(np.floor(t_float)))
            frac = float(t_float - t0) if s_idx < n_sub_a - 1 else 1.0
            if s_idx == n_sub_a - 1:
                t0, frac = 40, 0.0
            t1 = min(40, t0 + 1)

            q_s = (1.0 - frac) * q_gt_a_np[t0] + frac * q_gt_a_np[t1]
            g_s = (1.0 - frac) * float(g_gt_a_np[t0]) + frac * float(g_gt_a_np[t1])
            gt_p_t, gt_rgb_t = gt_clouds_a[t1 if frac > 0.5 else t0]
            zs_p_s = (1.0 - frac) * zs_pts[t0] + frac * zs_pts[t1]
            ou_p_s = (1.0 - frac) * c_pts[t0] + frac * c_pts[t1]
            ze_s = (1.0 - frac) * zs_err_t[t0] + frac * zs_err_t[t1]
            oe_s = (1.0 - frac) * ours_err_t[t0] + frac * ours_err_t[t1]

            zs_col = _error_heatmap_colors(rgb_a, ze_s)
            ou_col = _error_heatmap_colors(rgb_a, oe_s)
            ee_sub = np.concatenate([ee_gt_a[: t0 + 1], ((1.0 - frac) * ee_gt_a[t0] + frac * ee_gt_a[t1])[None, :]], axis=0)

            im_gt = renderer.render_frame(q_s, g_s, gt_p_t[sub_s], gt_rgb_t[sub_s], eye_a, target_a, overlay_paths=[(ee_sub, (250, 204, 21), 0.0075)])
            im_zs = renderer.render_frame(q_s, g_s, zs_p_s[sub_s], zs_col[sub_s], eye_a, target_a, overlay_paths=[(ee_sub, (220, 38, 38), 0.0075)])
            im_ou = renderer.render_frame(q_s, g_s, ou_p_s[sub_s], ou_col[sub_s], eye_a, target_a, overlay_paths=[(ee_sub, (29, 78, 216), 0.0075)])

            zs_d_s = (1.0 - frac) * zs_stat_curve[t0] + frac * zs_stat_curve[t1]
            ou_d_s = (1.0 - frac) * ours_stat_curve[t0] + frac * ours_stat_curve[t1]
            chunk_id = min(4, int(t_float // 10) + 1) if t_float > 0 else 0
            tel = _render_telemetry_strip(
                t_float, 40,
                [(zs_stat_curve, "#DC2626", "Original PW"), (ours_stat_curve, "#1D4ED8", "Ours GRU+Latch")],
                ylabel="Drift (cm)", width=3 * 540 + 2 * 10, replan_ticks=(10, 20, 30),
                reduction_callout=(zs_stat_curve[40], ours_stat_curve[40], rej_pct),
            )
            fr = _compose_panel_grid(
                [
                    (im_gt, "Real Camera Cloud (Ground Truth)", f"{row_a['lab']} Tabletop | Step {int(round(t_float)):02d}/40", (22, 163, 74)),
                    (im_zs, "Original PointWorld", f"Static Drift: {zs_d_s:.2f} cm | Open-Loop", (220, 38, 38)),
                    (im_ou, "Ours: Contact-Memory WM", f"Static Drift: {ou_d_s:.2f} cm | Chunk {chunk_id}/4", (29, 78, 216)),
                ],
                "3D Simulator: Tabletop Manipulation — 40-Step Drift Heatmap",
                tel, show_heatmap_colorbar=True,
            )
            if s_idx == 0:
                frames_a.extend([fr] * INTRO_FRAMES)
            elif s_idx == n_sub_a - 1:
                frames_a.extend([fr] * HOLD_FRAMES)
            else:
                frames_a.append(fr)

        _save_video_and_gif(frames_a, ROOT / "results/visuals/sim3d_world_model_40step.mp4", ROOT / "results/visuals/sim3d_world_model_40step.gif", fps=FPS)
        _save_filmstrip(frames_a, [0, INTRO_FRAMES + 10 * SUBSTEPS, INTRO_FRAMES + 20 * SUBSTEPS, INTRO_FRAMES + 30 * SUBSTEPS, len(frames_a) - 1], ROOT / "results/figures/sim3d_world_model_40step_filmstrip.png")

        # -------- DEMO B: 30-STEP 3D PLANNER TRAJECTORY COMPARISON (24 FPS) --------
        target_b = np.mean(ee_gt_b, axis=0) * 0.72 + np.array([0.14, 0.0, 0.08])
        eye_b = target_b + np.array([0.60, -0.52, 0.42])
        q_gt_b_np, g_gt_b_np = q_gt_b.cpu().numpy(), g_gt_b.cpu().numpy()
        q_base_np, g_base_np = q_cand16_b[0].cpu().numpy(), g_cand16_b[0].cpu().numpy()
        q_rr_np, g_rr_np = q_cand16_b[k_star_b].cpu().numpy(), g_cand16_b[k_star_b].cpu().numpy()

        p0_b_np = w0_b.cpu().numpy()
        rgb0_b_np = _sf_rgb_to_uint8(cbs_b[0]["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE].cpu().numpy())
        m_tgt_np = reg_b["m_tgt_pts"].cpu().numpy()
        m_tgt_col = np.tile(np.array([[6, 182, 212]], dtype=np.uint8), (m_tgt_np.shape[0], 1))
        pred_rr_final = out_b16["pred_final_world"][k_star_b].cpu().numpy()
        pg_b_sub = pg_t_b.cpu().numpy()[::2]
        pg_b_col = np.tile(np.array([[148, 163, 184]], dtype=np.uint8), (len(pg_b_sub), 1))

        c_arr = costs_16_b.cpu().numpy()
        c_norm = (c_arr - c_arr.min()) / max(float(c_arr.max() - c_arr.min()), 1e-6)
        ee_16_np = ee_16_b.cpu().numpy()
        goal_pt = ee_gt_b[-1]

        frames_b = []
        n_sub_b = 30 * SUBSTEPS + 1
        for s_idx in range(n_sub_b):
            t_float = float(s_idx) / float(SUBSTEPS)
            t0 = min(29, int(np.floor(t_float)))
            frac = float(t_float - t0) if s_idx < n_sub_b - 1 else 1.0
            if s_idx == n_sub_b - 1:
                t0, frac = 30, 0.0
            t1 = min(30, t0 + 1)

            def _sub_3d(arr: np.ndarray) -> np.ndarray:
                pt = ((1.0 - frac) * arr[t0] + frac * arr[t1])[None, :]
                return np.concatenate([arr[: t0 + 1], pt], axis=0) if (frac > 1e-4 or t0 == 0) else arr[: t0 + 1]

            gt_sub = _sub_3d(ee_gt_b)
            base_sub = _sub_3d(ee_base_b)
            rr_sub = _sub_3d(ee_rr_b)

            qb_s = (1.0 - frac) * q_base_np[t0] + frac * q_base_np[t1]
            gb_s = (1.0 - frac) * float(g_base_np[t0]) + frac * float(g_base_np[t1])
            qr_s = (1.0 - frac) * q_rr_np[t0] + frac * q_rr_np[t1]
            gr_s = (1.0 - frac) * float(g_rr_np[t0]) + frac * float(g_rr_np[t1])
            qg_s = (1.0 - frac) * q_gt_b_np[t0] + frac * q_gt_b_np[t1]
            gg_s = (1.0 - frac) * float(g_gt_b_np[t0]) + frac * float(g_gt_b_np[t1])

            rr_paths = [(ee_16_np[k, ::3], (int(200 * c_norm[k] + 50 * (1 - c_norm[k])), int(90 * c_norm[k] + 180 * (1 - c_norm[k])), 140), 0.0018) for k in range(ee_16_np.shape[0])]
            rr_paths.extend([(gt_sub, (250, 204, 21), 0.0065), (rr_sub, (37, 99, 235), 0.0090)])
            base_paths = [(gt_sub, (250, 204, 21), 0.0065), (base_sub, (220, 38, 38), 0.0090)]
            gt_paths = [(gt_sub, (250, 204, 21), 0.0095)]

            alpha_b = t_float / 30.0
            cloud_rr_t = (1.0 - alpha_b) * p0_b_np + alpha_b * pred_rr_final
            im_b1 = renderer.render_frame(qb_s, gb_s, p0_b_np[::2], rgb0_b_np[::2], eye_b, target_b, overlay_paths=base_paths, extra_cloud=(m_tgt_np, m_tgt_col), goal_sphere=(goal_pt, (250, 204, 21), 0.018))
            im_b2 = renderer.render_frame(qr_s, gr_s, cloud_rr_t[::2], rgb0_b_np[::2], eye_b, target_b, overlay_paths=rr_paths, extra_cloud=(m_tgt_np, m_tgt_col), goal_sphere=(goal_pt, (250, 204, 21), 0.018))
            im_b3 = renderer.render_frame(qg_s, gg_s, pg_b_sub, pg_b_col, eye_b, target_b, overlay_paths=gt_paths, extra_cloud=(m_tgt_np, m_tgt_col), goal_sphere=(goal_pt, (250, 204, 21), 0.018))

            eb_s = (1.0 - frac) * float(err_b_curve[t0]) + frac * float(err_b_curve[t1])
            er_s = (1.0 - frac) * float(err_r_curve[t0]) + frac * float(err_r_curve[t1])
            tel = _render_telemetry_strip(
                t_float, 30,
                [(err_b_curve, "#DC2626", "Direct Diffusion"), (err_r_curve, "#2563EB", "Ours Rerank K=16")],
                ylabel="Err (cm)", width=3 * 540 + 2 * 10, threshold_y=15.0, replan_ticks=(10, 20),
            )
            fr = _compose_panel_grid(
                [
                    (im_b1, "Direct Diffusion Policy", f"Live Err: {eb_s:.1f} cm | Mean: {base_err_cm:.1f} cm", (220, 38, 38)),
                    (im_b2, "Ours: Contact-Memory Rerank", f"Live Err: {er_s:.1f} cm | Mean: {rr_err_cm:.1f} cm", (37, 99, 235)),
                    (im_b3, "Ground Truth Reference", f"{row_b['lab']} | Goal Target M_tgt (Cyan)", (202, 138, 4)),
                ],
                "3D Simulator: Goal-Conditioned Planning — 30-Step Trajectory",
                tel, legend_right_text="Gold = Ground Truth  |  Red / Blue = Executed",
            )
            if s_idx == 0:
                frames_b.extend([fr] * INTRO_FRAMES)
            elif s_idx == n_sub_b - 1:
                frames_b.extend([fr] * HOLD_FRAMES)
            else:
                frames_b.append(fr)

        _save_video_and_gif(frames_b, ROOT / "results/visuals/sim3d_planner_30step.mp4", ROOT / "results/visuals/sim3d_planner_30step.gif", fps=FPS)
        _save_filmstrip(frames_b, [0, INTRO_FRAMES + 10 * SUBSTEPS, INTRO_FRAMES + 20 * SUBSTEPS, len(frames_b) - 1], ROOT / "results/figures/sim3d_planner_30step_filmstrip.png")

        demo_b_html_payload = {
            "episode_id": ep_b, "lab": row_b["lab"], "p0": p0_b_np, "rgb0": rgb0_b_np,
            "m_tgt": m_tgt_np, "ee_16": ee_16_np, "costs_16": c_arr, "ee_base": ee_base_b,
            "ee_cem": ee_rr_b, "ee_gt": ee_gt_b, "base_err_cm": base_err_cm, "cem_err_cm": rr_err_cm,
        }
        _export_interactive_plotly_html(demo_b_html_payload, ROOT / "results/visuals/interactive_3d_simulator.html")
    finally:
        renderer.close()

    print(f"Rendered 24fps 3D Simulator videos: DemoA={len(frames_a)} ({len(frames_a)/FPS:.1f}s), DemoB={len(frames_b)} ({len(frames_b)/FPS:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
