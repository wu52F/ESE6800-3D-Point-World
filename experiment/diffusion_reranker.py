"""Stage D: Conditional 1D-UNet Diffusion Policy and batched Best-of-K 3-chunk reranking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.contact_kinematic_adapter import (
    _batched_min_dist_and_idx,
    build_knn_graph,
    extract_contact_history_features,
    init_contact_latch_state,
    transport_normals_kabsch_svd,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_DIST2ROBOT_SLICE,
    SCENE_FEAT_GRIPPER_SLICE,
    SCENE_FEAT_NORMAL_SLICE,
    SCENE_FEAT_RGB_SLICE,
    SCENE_FEAT_XYZ_SLICE,
    bidirectional_chamfer_cm,
    extract_initial_dino_features,
    uncenter_to_world,
)
from experiment.pointworld_adapter import model_inputs
from experiment.query_points import compute_min_dist_to_robot_chunked
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
    SingleChunkControlAdapter,
    _forward_ptv3_with_latent,
    encode_from_cached_dino,
)
from experiment.sparse_coalesce import DeterministicSparseConvolution

FRANKA_JOINT_LOWER = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
FRANKA_JOINT_UPPER = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
ROBOTIQ_LOWER = 0.0
ROBOTIQ_UPPER = 0.725
ROBOTIQ_OPEN_THRESH = 0.09
ROBOTIQ_TCP_Z_OFFSET = 0.15
OBS_DIM = 428
PAST_STEPS = 6
HIST_DIM = 73
OBS_HIST_DIM = OBS_DIM + HIST_DIM
N_SCENE_TOKENS = 64
SCENE_TOKEN_DIM = 136
N_GOAL_TOKENS = 64
GOAL_TOKEN_DIM = 9
HORIZON_STEPS = 30
ACTION_DIM = 8

DEFAULT_RERANK_WEIGHTS = {
    "tgt_cov": 1.00,
    "mov_align": 0.45,
    "progress": 0.25,
    "static": 0.15,
    "afford": 0.12,
    "smooth": 0.04,
}


def configure_batched_determinism(model: nn.Module) -> None:
    """Disable random space-filling order shuffling in PTv3 so B>1 batched inference matches B=1."""
    for mod in model.dynamics_predictor.predictor_model.modules():
        if hasattr(mod, "shuffle_orders"):
            mod.shuffle_orders = False


class PerBatchGridCoordHook:
    """Compute PTv3 initial grid_coord per batch item so candidates never shift each other's voxel origin."""

    def __init__(self, model: nn.Module):
        self.ptv3 = model.dynamics_predictor.predictor_model
        self._handle = None

    @staticmethod
    def _pre_hook(_module, args):
        dd = args[0]
        if "grid_coord" not in dd and "coord" in dd and "batch" in dd and "grid_size" in dd:
            coord = dd["coord"]
            batch = dd["batch"]
            gs = dd["grid_size"]
            gc = torch.empty_like(coord, dtype=torch.int32)
            num_b = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
            for b_id in range(num_b):
                mb = batch == b_id
                if mb.any():
                    c_b = coord[mb]
                    gc[mb] = torch.div(c_b - c_b.min(0)[0], gs, rounding_mode="trunc").int()
            dd["grid_coord"] = gc
        return None

    def __enter__(self) -> "PerBatchGridCoordHook":
        self._handle = self.ptv3.register_forward_pre_hook(self._pre_hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


def gripper_pos_to_open(gripper_pos: torch.Tensor) -> torch.Tensor:
    """Convert Robotiq 2F-85 finger angle `(...,)` in [0, 0.725] to binary `right_gripper_open`."""
    return (gripper_pos.float() < ROBOTIQ_OPEN_THRESH).float()


def compute_flow_derivatives_batched(flows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Midpoint finite-difference velocity and acceleration over `(K, T, Nr, 3)` matching transforms.py."""
    f = flows.float()
    T = f.shape[1]
    vel = torch.zeros_like(f)
    acc = torch.zeros_like(f)
    if T >= 2:
        vel[:, 0] = f[:, 1] - f[:, 0]
        if T >= 3:
            vel[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
        vel[:, -1] = f[:, -1] - f[:, -2]
    if T >= 3:
        acc[:, 0] = vel[:, 1] - vel[:, 0]
        if T >= 4:
            acc[:, 1:-1] = 0.5 * (vel[:, 2:] - vel[:, :-2])
        acc[:, -1] = vel[:, -1] - vel[:, -2]
    return vel, acc


def clamp_franka_trajectory(
    q_seq: torch.Tensor,
    g_seq: torch.Tensor,
    max_step_dq: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp predicted `(..., T+1, 7)` joints and `(..., T+1)` gripper angles to Franka URDF limits."""
    device = q_seq.device
    lo = torch.tensor(FRANKA_JOINT_LOWER, dtype=torch.float32, device=device)
    hi = torch.tensor(FRANKA_JOINT_UPPER, dtype=torch.float32, device=device)
    q = q_seq.float().clone()
    q = torch.clamp(q, lo, hi)
    if max_step_dq > 0.0 and q.shape[-2] > 1:
        # Stepwise velocity clamping preserves exact t=0 initial state while preventing nonphysical spikes.
        out_steps = [q[..., 0, :]]
        cur = q[..., 0, :]
        for t in range(1, q.shape[-2]):
            dq = torch.clamp(q[..., t, :] - cur, -float(max_step_dq), float(max_step_dq))
            cur = torch.clamp(cur + dq, lo, hi)
            out_steps.append(cur)
        q = torch.stack(out_steps, dim=-2)
    g = torch.clamp(g_seq.float(), ROBOTIQ_LOWER, ROBOTIQ_UPPER)
    return q, g


class ActionNormalizer:
    """Per-timestep z-score normalization for 30-step relative joints + gripper targets."""

    def __init__(
        self,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
    ):
        self.mean = mean  # (1, 30, 8)
        self.std = std    # (1, 30, 8)

    def fit(self, q_seq: torch.Tensor, g_seq: torch.Tensor) -> "ActionNormalizer":
        """Fit normalization stats from `(N, 31, 7)` joints and `(N, 31)` gripper positions."""
        dq = (q_seq[:, 1 : HORIZON_STEPS + 1] - q_seq[:, 0:1]).float()
        act = torch.cat([dq, g_seq[:, 1 : HORIZON_STEPS + 1].float().unsqueeze(-1)], dim=-1)
        mean = act.mean(dim=0, keepdim=True)
        std = act.std(dim=0, keepdim=True, unbiased=False)
        std[..., :7] = torch.clamp(std[..., :7], min=0.01)
        std[..., 7:] = torch.clamp(std[..., 7:], min=0.05)
        self.mean = mean.detach().cpu()
        self.std = std.detach().cpu()
        return self

    def encode(self, q_seq: torch.Tensor, g_seq: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 31, 7)` joints + `(B, 31)` gripper to normalized `(B, 30, 8)` diffusion target."""
        assert self.mean is not None and self.std is not None, "ActionNormalizer must be fit/loaded first"
        dq = (q_seq[:, 1 : HORIZON_STEPS + 1] - q_seq[:, 0:1]).float()
        act = torch.cat([dq, g_seq[:, 1 : HORIZON_STEPS + 1].float().unsqueeze(-1)], dim=-1)
        mean = self.mean.to(device=act.device, dtype=torch.float32)
        std = self.std.to(device=act.device, dtype=torch.float32)
        return (act - mean) / std

    def decode(
        self,
        y_norm: torch.Tensor,
        q0: torch.Tensor,
        g0: torch.Tensor,
        max_step_dq: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode normalized `(B, 30, 8)` back to anchored `(B, 31, 7)` joints and `(B, 31)` gripper."""
        assert self.mean is not None and self.std is not None, "ActionNormalizer must be fit/loaded first"
        mean = self.mean.to(device=y_norm.device, dtype=torch.float32)
        std = self.std.to(device=y_norm.device, dtype=torch.float32)
        act = y_norm.float() * std + mean
        q0_f = q0.float()
        g0_f = g0.float().reshape(-1, 1)
        if q0_f.ndim == 1:
            q0_f = q0_f.unsqueeze(0)
        q_future = q0_f.unsqueeze(1) + act[..., :7]
        q_full = torch.cat([q0_f.unsqueeze(1), q_future], dim=1)
        g_full = torch.cat([g0_f, act[..., 7]], dim=1)
        return clamp_franka_trajectory(q_full, g_full, max_step_dq=max_step_dq)

    def state_dict(self) -> dict[str, torch.Tensor]:
        assert self.mean is not None and self.std is not None
        return {"mean": self.mean.cpu(), "std": self.std.cpu()}

    @classmethod
    def from_state_dict(cls, state: dict[str, torch.Tensor]) -> "ActionNormalizer":
        return cls(mean=state["mean"].clone(), std=state["std"].clone())


class BatchedRobotFlowSynthesizer:
    """GPU URDF forward kinematics + chunk-wise robot surface synthesis matching PointWorld pipeline."""

    def __init__(
        self,
        urdf_path: str,
        device: str | torch.device = "cuda",
        max_robot_points: int = 500,
        presample_seed: int = 42,
        grid_size: float = 0.015,
    ):
        from robot_sampler import RobotSampler

        self.device = torch.device(device)
        self.grid_size = float(grid_size)
        self.sampler = RobotSampler(str(urdf_path), gripper_only=True, device=str(self.device))
        self.sampler.presample(int(max_robot_points), seed=int(presample_seed))

    def _joints_to_dict(self, q_flat: torch.Tensor, g_flat: torch.Tensor) -> dict[str, torch.Tensor]:
        from robot_sampler import build_robotiq_joint_dict

        jdict = {f"panda_joint{i + 1}": q_flat[:, i] for i in range(7)}
        jdict.update(build_robotiq_joint_dict(g_flat, self.sampler.joint_names))
        return jdict

    @torch.no_grad()
    def compute_ee_tcp_world(self, q_seq: torch.Tensor, g_seq: torch.Tensor) -> torch.Tensor:
        """Compute exact world-frame DROID right_gripper_pose[:3] TCP via URDF FK (`8.94e-8 m` match)."""
        lead_shape = q_seq.shape[:-1]
        qf = q_seq.reshape(-1, 7).to(device=self.device, dtype=torch.float32)
        gf = g_seq.reshape(-1).to(device=self.device, dtype=torch.float32)
        fk = self.sampler.fk(self._joints_to_dict(qf, gf), link_names=["robotiq_85_base_link"])
        tf = fk["robotiq_85_base_link"]
        tcp = tf[:, :3, 3] + ROBOTIQ_TCP_Z_OFFSET * tf[:, :3, 2]
        return tcp.reshape(*lead_shape, 3)

    @torch.no_grad()
    def _first_voxel_indices(self, pts_t0: torch.Tensor) -> torch.Tensor:
        """Pick the first point per `grid_size` voxel cleanly on GPU (`mode='test'` contract)."""
        N = pts_t0.shape[0]
        if N == 0:
            return torch.empty(0, dtype=torch.long, device=pts_t0.device)
        grid_coord = torch.floor(pts_t0 / self.grid_size).to(torch.int64)
        grid_coord = grid_coord - grid_coord.min(dim=0, keepdim=True).values
        _, inv = torch.unique(grid_coord, dim=0, return_inverse=True)
        n_vox = int(inv.max().item()) + 1
        first_idx = torch.full((n_vox,), N, dtype=torch.long, device=pts_t0.device)
        first_idx.scatter_reduce_(0, inv, torch.arange(N, device=pts_t0.device), reduce="amin", include_self=True)
        return torch.sort(first_idx).values

    @torch.no_grad()
    def synthesize_3chunk_robot_batches(
        self,
        q_seq_k: torch.Tensor,
        g_seq_k: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Synthesize 3 chunk robot point clouds `(0:11, 10:21, 20:31)` in ONE batched GPU FK pass."""
        K, T_total, _ = q_seq_k.shape
        assert T_total == HORIZON_STEPS + 1, f"Expected 31 frames for 3 chunks, got {T_total}"
        qf = q_seq_k.reshape(K * T_total, 7).to(device=self.device, dtype=torch.float32)
        gf = g_seq_k.reshape(K * T_total).to(device=self.device, dtype=torch.float32)
        r_pts, _, r_nrm = self.sampler.compute_points(self._joints_to_dict(qf, gf))
        Np = r_pts.shape[1]
        r_pts = r_pts.view(K, T_total, Np, 3)
        r_nrm = r_nrm.view(K, T_total, Np, 3)
        g_full = g_seq_k.to(device=self.device, dtype=torch.float32)

        chunks: list[dict[str, torch.Tensor]] = []
        for m in range(3):
            s = 10 * m
            e = s + 11
            pts_m = r_pts[:, s:e]  # (K, 11, Np, 3)
            nrm_m = r_nrm[:, s:e]
            g_open_m = gripper_pos_to_open(g_full[:, s:e]).unsqueeze(-1)  # (K, 11, 1)

            sel_list = [self._first_voxel_indices(pts_m[k, 0]) for k in range(K)]
            nr_max = max(int(idx.numel()) for idx in sel_list)
            pad_pts = pts_m.new_zeros((K, 11, nr_max, 3))
            pad_nrm = nrm_m.new_zeros((K, 11, nr_max, 3))
            exists = torch.zeros((K, 11, nr_max), dtype=torch.bool, device=self.device)
            for k, idx in enumerate(sel_list):
                nk = int(idx.numel())
                pad_pts[k, :, :nk] = pts_m[k, :, idx]
                pad_nrm[k, :, :nk] = nrm_m[k, :, idx]
                exists[k, :, :nk] = True
                if nk < nr_max:
                    pad_pts[k, :, nk:] = pad_pts[k, :, 0:1]
                    pad_nrm[k, :, nk:] = pad_nrm[k, :, 0:1]

            vel, acc = compute_flow_derivatives_batched(pad_pts)
            chunks.append(
                {
                    "robot_flows_world": pad_pts,
                    "robot_normals": pad_nrm,
                    "robot_vel": vel,
                    "robot_acc": acc,
                    "gripper_open": g_open_m,
                    "robot_exists": exists,
                }
            )
        return chunks


@torch.no_grad()
def extract_policy_observation_features(
    batch0: dict[str, Any],
    dino_feat0: torch.Tensor,
    synthesizer: BatchedRobotFlowSynthesizer,
    q0_override: torch.Tensor | None = None,
    g0_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Extract leak-free observation summary `(428-D)` + initial `(q0, g0, ee0)` and point/DINO tensors."""
    device = dino_feat0.device
    exists = batch0["scene_exists"][0, 0].bool().to(device)
    shift0 = batch0["__shift_amount__"][0].float().to(device)
    x_w = uncenter_to_world(batch0["scene_flows"][0, 0].to(device), shift0)[exists]
    raw_sf = batch0["scene_features"][0, 0].float().to(device)[exists]
    dino_v = dino_feat0[0, exists].float()

    q0 = q0_override.float().to(device).reshape(7) if q0_override is not None else batch0["joint_positions"][0, 0].float().to(device)
    g0 = g0_override.float().to(device).reshape(()) if g0_override is not None else batch0["gripper_positions"][0, 0].float().to(device).reshape(())
    ee0 = synthesizer.compute_ee_tcp_world(q0.unsqueeze(0), g0.unsqueeze(0))[0]

    rel = x_w - ee0.unsqueeze(0)
    d_ee = rel.norm(dim=-1)
    w_prox = torch.softmax(-d_ee / 0.15, dim=0)
    d_mean = dino_v.mean(dim=0)
    d_max = dino_v.max(dim=0).values
    d_prox = (w_prox.unsqueeze(-1) * dino_v).sum(dim=0)
    dino_pool = torch.cat([d_mean, d_max, d_prox], dim=-1)  # 384

    def _stats3(v: torch.Tensor) -> torch.Tensor:
        if v.shape[0] == 0:
            return torch.zeros(12, dtype=torch.float32, device=device)
        m = v.mean(dim=0)
        s = v.std(dim=0, unbiased=False) if v.shape[0] > 1 else torch.zeros_like(m)
        q10 = torch.quantile(v, 0.10, dim=0)
        q90 = torch.quantile(v, 0.90, dim=0)
        return torch.cat([m, s, q10, q90], dim=-1)

    g_stats = _stats3(rel)
    near_mask = d_ee < 0.30
    rel_near = rel[near_mask] if near_mask.any() else rel
    n_stats = _stats3(rel_near)
    near_frac = near_mask.float().mean().view(1)
    min_d = d_ee.min().view(1)

    rgb_near = raw_sf[near_mask, SCENE_FEAT_RGB_SLICE] if near_mask.any() else raw_sf[:, SCENE_FEAT_RGB_SLICE]
    rgb_m = rgb_near.mean(dim=0)
    rgb_s = rgb_near.std(dim=0, unbiased=False) if rgb_near.shape[0] > 1 else torch.zeros_like(rgb_m)
    geom_sum = torch.cat([g_stats, n_stats, near_frac, min_d, rgb_m, rgb_s], dim=-1)  # 32

    proprio = torch.cat([q0, g0.view(1), gripper_pos_to_open(g0).view(1), ee0], dim=-1)  # 12
    obs_vec = torch.cat([dino_pool, geom_sum, proprio], dim=-1)
    assert obs_vec.shape == (OBS_DIM,), f"Expected {OBS_DIM}-D obs vector, got {tuple(obs_vec.shape)}"
    return {"obs_vec": obs_vec, "q0": q0, "g0": g0, "ee0": ee0, "x_w": x_w, "raw_sf": raw_sf, "dino_v": dino_v}


class SceneObservationEncoder(nn.Module):
    """Normalized t=0 observation MLP with learned `null_cond` token for CFG."""

    def __init__(self, obs_dim: int = OBS_DIM, cond_dim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.cond_dim = int(cond_dim)
        self.register_buffer("obs_mean", torch.zeros(1, self.obs_dim))
        self.register_buffer("obs_std", torch.ones(1, self.obs_dim))
        self.null_cond = nn.Parameter(torch.zeros(1, self.cond_dim))
        self.net = nn.Sequential(
            nn.LayerNorm(self.obs_dim),
            nn.Linear(self.obs_dim, 384),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(384, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

    def fit_norm(self, obs_tensor: torch.Tensor) -> None:
        with torch.no_grad():
            mean = obs_tensor.float().mean(dim=0, keepdim=True)
            std = torch.clamp(obs_tensor.float().std(dim=0, keepdim=True, unbiased=False), min=1e-3)
            self.obs_mean.copy_(mean.to(device=self.obs_mean.device, dtype=self.obs_mean.dtype))
            self.obs_std.copy_(std.to(device=self.obs_std.device, dtype=self.obs_std.dtype))

    def forward(self, obs_vec: torch.Tensor, keep_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = (obs_vec.float() - self.obs_mean) / self.obs_std
        cond = self.net(x)
        if keep_mask is not None:
            m = keep_mask.bool().view(-1, 1)
            cond = torch.where(m, cond, self.null_cond.expand(cond.shape[0], -1))
        return cond


class SinusoidalStepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = timesteps.float().unsqueeze(-1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class CondResBlock1D(nn.Module):
    """FiLM-conditioned 1D residual conv block."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5):
        super().__init__()
        g1 = min(8, in_ch)
        while in_ch % g1 != 0:
            g1 -= 1
        g2 = min(8, out_ch)
        while out_ch % g2 != 0:
            g2 -= 1
        pad = kernel_size // 2
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(c).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ConditionalUNet1D(nn.Module):
    """3-level 1D-UNet predicting diffusion noise over 30-step `(B, 30, 8)` robot trajectories."""

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        cond_dim: int = 256,
        down_dims: tuple[int, int, int] = (128, 256, 384),
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        d0, d1, d2 = down_dims
        t_dim = 128
        self.step_mlp = nn.Sequential(
            SinusoidalStepEmbedding(t_dim),
            nn.Linear(t_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_proj = nn.Conv1d(self.action_dim, d0, 3, padding=1)
        self.enc1 = CondResBlock1D(d0, d0, cond_dim)
        self.down1 = nn.Conv1d(d0, d1, 3, stride=2, padding=1)
        self.enc2 = CondResBlock1D(d1, d1, cond_dim)
        self.down2 = nn.Conv1d(d1, d2, 3, stride=2, padding=1)

        self.mid1 = CondResBlock1D(d2, d2, cond_dim)
        self.mid2 = CondResBlock1D(d2, d2, cond_dim)

        self.up2 = nn.ConvTranspose1d(d2, d1, 4, stride=2, padding=1)
        self.dec2 = CondResBlock1D(d1 * 2, d1, cond_dim)
        self.up1 = nn.ConvTranspose1d(d1, d0, 4, stride=2, padding=1)
        self.dec1 = CondResBlock1D(d0 * 2, d0, cond_dim)
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, d0),
            nn.SiLU(),
            nn.Conv1d(d0, self.action_dim, 3, padding=1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Pad 30 -> 32 cleanly for exact power-of-2 U-Net resolution hierarchy
        T_orig = sample.shape[1]
        x = sample.float().transpose(1, 2)
        pad_r = (4 - (T_orig % 4)) % 4
        if pad_r > 0:
            x = F.pad(x, (0, pad_r), mode="replicate")
        c = F.silu(cond.float() + self.step_mlp(timestep))

        h0 = self.in_proj(x)
        s1 = self.enc1(h0, c)
        h1 = self.down1(s1)
        s2 = self.enc2(h1, c)
        h2 = self.down2(s2)

        m = self.mid2(self.mid1(h2, c), c)

        u2 = self.dec2(torch.cat([self.up2(m), s2], dim=1), c)
        u1 = self.dec1(torch.cat([self.up1(u2), s1], dim=1), c)
        out = self.out_proj(u1)[:, :, :T_orig]
        return out.transpose(1, 2)


class CosineNoiseScheduler:
    """Cosine DDPM forward schedule and batched stochastic/deterministic DDIM sampler."""

    def __init__(self, num_train_timesteps: int = 100, s: float = 0.008):
        self.num_train_timesteps = int(num_train_timesteps)
        steps = torch.arange(self.num_train_timesteps + 1, dtype=torch.float64) / self.num_train_timesteps
        alphas_cumprod = torch.cos(((steps + s) / (1.0 + s)) * (math.pi / 2.0)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = torch.clamp(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 1e-4, 0.999)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).float()

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        ac = self.alphas_cumprod.to(device=x0.device)[timesteps].view(-1, 1, 1)
        return torch.sqrt(ac) * x0.float() + torch.sqrt(1.0 - ac) * noise.float()

    def predict_x0_from_eps(self, xt: torch.Tensor, timesteps: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        ac = self.alphas_cumprod.to(device=xt.device)[timesteps].view(-1, 1, 1)
        return (xt.float() - torch.sqrt(1.0 - ac) * eps.float()) / torch.sqrt(ac).clamp(min=1e-4)

    @torch.no_grad()
    def sample_candidates(
        self,
        unet: nn.Module,
        obs_enc: nn.Module,
        obs_vec: torch.Tensor,
        normalizer: ActionNormalizer,
        q0: torch.Tensor,
        g0: torch.Tensor,
        K: int = 16,
        num_inference_steps: int = 16,
        seed: int = 42,
        eta: float = 0.60,
        scene_tokens: torch.Tensor | None = None,
        goal_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample K candidates in ONE batched forward pass (`k=0` deterministic Direct Policy)."""
        device = next(unet.parameters()).device
        dtype = next(unet.parameters()).dtype
        was_u, was_o = unet.training, obs_enc.training
        unet.eval()
        obs_enc.eval()
        try:
            single_scene = obs_vec.ndim == 1
            if single_scene:
                obs_b = obs_vec.unsqueeze(0).expand(K, -1).to(device)
                q0_b = q0.unsqueeze(0).expand(K, -1).to(device)
                g0_b = g0.reshape(1).expand(K).to(device)
                st_b = scene_tokens.unsqueeze(0).expand(K, -1, -1).to(device) if scene_tokens is not None else None
                gt_b = goal_tokens.unsqueeze(0).expand(K, -1, -1).to(device) if goal_tokens is not None else None
            else:
                B = obs_vec.shape[0]
                assert K == 1, "Multi-scene batched call supports K=1 Direct Policy or reshape to single_scene"
                obs_b = obs_vec.to(device)
                q0_b = q0.to(device)
                g0_b = g0.reshape(B).to(device)
                st_b = scene_tokens.to(device) if scene_tokens is not None else None
                gt_b = goal_tokens.to(device) if goal_tokens is not None else None
            BK = obs_b.shape[0]

            gen = torch.Generator(device=device).manual_seed(int(seed))
            # Draw k=0 independently so Direct Policy (k=0) is 100% invariant to K even under CUDA RNG kernels
            if single_scene:
                z0 = torch.randn((1, HORIZON_STEPS, ACTION_DIM), generator=gen, device=device, dtype=torch.float32)
                if BK > 1:
                    z_rest = torch.randn((BK - 1, HORIZON_STEPS, ACTION_DIM), generator=gen, device=device, dtype=torch.float32)
                    k_smooth = torch.nn.functional.avg_pool1d(
                        z_rest.transpose(1, 2), kernel_size=5, stride=1, padding=2
                    ).transpose(1, 2)
                    z_raw = 0.55 * z_rest + 0.45 * k_smooth * math.sqrt(5.0)
                    z_blend = z_raw / 0.8523
                    taus = torch.linspace(0.65, 0.95, BK - 1, device=device).view(-1, 1, 1)
                    x_t = torch.cat([z0 * 0.65, z_blend * taus], dim=0)
                    cfg_w = torch.cat(
                        [torch.tensor([1.15], device=device), torch.linspace(1.0, 1.35, BK - 1, device=device)]
                    ).view(BK, 1, 1)
                else:
                    x_t = z0 * 0.65
                    cfg_w = torch.full((1, 1, 1), 1.15, device=device)
            else:
                x_t = torch.randn((BK, HORIZON_STEPS, ACTION_DIM), generator=gen, device=device, dtype=torch.float32) * 0.65
                cfg_w = torch.full((BK, 1, 1), 1.15, device=device)

            enc_kwargs_c: dict[str, Any] = {"keep_mask": torch.ones(BK, dtype=torch.bool, device=device)}
            enc_kwargs_u: dict[str, Any] = {"keep_mask": torch.zeros(BK, dtype=torch.bool, device=device)}
            if st_b is not None or gt_b is not None:
                enc_kwargs_c.update({"scene_tokens": st_b, "goal_tokens": gt_b})
                enc_kwargs_u.update({"scene_tokens": st_b, "goal_tokens": gt_b})
            cond_c = obs_enc(obs_b, **enc_kwargs_c)
            cond_u = obs_enc(obs_b, **enc_kwargs_u)
            if isinstance(cond_c, tuple):
                cond_cat: Any = tuple(torch.cat([a, b], dim=0) for a, b in zip(cond_c, cond_u))
            else:
                cond_cat = torch.cat([cond_c, cond_u], dim=0)

            t_grid = torch.linspace(self.num_train_timesteps - 1, 0, int(num_inference_steps), dtype=torch.long, device=device)
            ac_all = self.alphas_cumprod.to(device=device)

            for i in range(len(t_grid)):
                t_cur = int(t_grid[i].item())
                t_next = int(t_grid[i + 1].item()) if i + 1 < len(t_grid) else -1
                ts = torch.full((BK * 2,), t_cur, dtype=torch.long, device=device)
                with torch.autocast("cuda", enabled=(device.type == "cuda" and dtype == torch.float32), dtype=torch.bfloat16):
                    eps_cat = unet(torch.cat([x_t, x_t], dim=0), ts, cond_cat)
                eps_c, eps_u = eps_cat.float().chunk(2, dim=0)
                eps = eps_u + cfg_w * (eps_c - eps_u)

                ac_t = ac_all[t_cur]
                ac_prev = ac_all[t_next] if t_next >= 0 else torch.ones((), device=device)
                x0_pred = torch.clamp((x_t - torch.sqrt(1.0 - ac_t) * eps) / torch.sqrt(ac_t).clamp(min=1e-4), -4.0, 4.0)
                if t_next < 0:
                    x_t = x0_pred
                    break

                sigma = float(eta) * torch.sqrt(((1.0 - ac_prev) / (1.0 - ac_t)) * (1.0 - ac_t / ac_prev).clamp(min=0.0))
                noise_step = torch.randn((BK, HORIZON_STEPS, ACTION_DIM), generator=gen, device=device, dtype=torch.float32)
                if single_scene and BK > 1:
                    sigma_vec = torch.cat([torch.zeros(1, device=device), sigma.expand(BK - 1)]).view(BK, 1, 1)
                    dir_xt = torch.cat(
                        [torch.sqrt(1.0 - ac_prev) * eps[0:1], torch.sqrt(torch.clamp(1.0 - ac_prev - sigma * sigma, min=0.0)) * eps[1:]],
                        dim=0,
                    )
                    x_t = torch.sqrt(ac_prev) * x0_pred + dir_xt + sigma_vec * noise_step
                else:
                    dir_xt = torch.sqrt(1.0 - ac_prev) * eps
                    x_t = torch.sqrt(ac_prev) * x0_pred + dir_xt

            return normalizer.decode(x_t, q0_b, g0_b)
        finally:
            unet.train(was_u)
            obs_enc.train(was_o)


def _batched_recenter_and_dist2robot(
    world_scene_start: torch.Tensor,
    world_robot_seq: torch.Tensor,
    robot_exists: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-center each candidate independently using valid robot points only and compute `dist2robot`."""
    K, Ns, _ = world_scene_start.shape
    _, T, Nr, _ = world_robot_seq.shape
    device = world_scene_start.device

    comb_centers = torch.zeros((K, 3), dtype=torch.float32, device=device)
    sc_cent = torch.zeros_like(world_scene_start, dtype=torch.float32)
    rc_cent = torch.zeros_like(world_robot_seq, dtype=torch.float32)
    d2r_all = torch.zeros((K, Ns, T), dtype=torch.float32, device=device)

    for k in range(K):
        ex0 = robot_exists[k, 0].bool()
        valid_r0 = world_robot_seq[k, 0, ex0]
        comb = torch.cat([world_scene_start[k], valid_r0], dim=0).mean(dim=0)
        comb_centers[k] = comb
        sc_k = world_scene_start[k] - comb
        rc_k = world_robot_seq[k] - comb
        sc_cent[k] = sc_k
        rc_cent[k] = rc_k
        for t in range(T):
            ext = robot_exists[k, t].bool()
            if ext.any():
                d2r_all[k, :, t] = compute_min_dist_to_robot_chunked(sc_k, rc_k[t, ext], chunk_size=4096)
    return sc_cent, rc_cent, comb_centers, d2r_all


def _assemble_batched_chunk_inputs(
    model: nn.Module,
    base_in0: dict[str, Any],
    dino_feat0: torch.Tensor,
    world_scene_start_k: torch.Tensor,
    robot_chunk: dict[str, torch.Tensor],
    carried_normals_k: torch.Tensor,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Assemble batched `(K, ...)` PointWorld inputs + encoded scene feats from cached t=0 DINOv3."""
    K, Ns, _ = world_scene_start_k.shape
    r_world_k = robot_chunk["robot_flows_world"]
    r_ex_k = robot_chunk["robot_exists"]
    T = r_world_k.shape[1]

    sc_cent, rc_cent, comb_centers, d2r_all = _batched_recenter_and_dist2robot(
        world_scene_start_k.float(), r_world_k.float(), r_ex_k
    )

    magenta = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32, device=rc_cent.device).view(1, 1, 1, 3).expand(K, T, rc_cent.shape[2], 3)
    g_open_r = robot_chunk["gripper_open"].float().unsqueeze(2).expand(K, T, rc_cent.shape[2], 1)
    r_feat = torch.cat(
        [
            rc_cent,
            magenta,
            robot_chunk["robot_normals"].float(),
            g_open_r,
            robot_chunk["robot_vel"].float(),
            robot_chunk["robot_acc"].float(),
        ],
        dim=-1,
    )  # (K, T, Nr, 16)

    raw_sf = base_in0["scene_features"][:, 0].float().expand(K, Ns, -1).clone()
    raw_sf[:, :, SCENE_FEAT_XYZ_SLICE] = sc_cent
    raw_sf[:, :, SCENE_FEAT_NORMAL_SLICE] = carried_normals_k.float()
    raw_sf[:, :, SCENE_FEAT_GRIPPER_SLICE] = robot_chunk["gripper_open"][:, :, 0].float().unsqueeze(1).expand(K, Ns, T)
    raw_sf[:, :, SCENE_FEAT_DIST2ROBOT_SLICE] = d2r_all

    dino_k = dino_feat0.expand(K, Ns, -1)
    domains_k = list(base_in0["__domain__"]) * K
    enc_feat = encode_from_cached_dino(model, raw_sf, dino_k, domains_k)

    in_m = {
        "scene_flows": sc_cent.unsqueeze(1),
        "scene_features": raw_sf.unsqueeze(1),
        "scene_exists": base_in0["scene_exists"][:, :1].expand(K, 1, Ns),
        "robot_flows": rc_cent,
        "robot_features": r_feat,
        "robot_exists": r_ex_k,
        "__domain__": domains_k,
    }
    return in_m, enc_feat, comb_centers


@torch.no_grad()
def rollout_batched_candidates_stageD(
    model: nn.Module,
    reranker_mode: str,
    adapter: RecurrentRolloutModule | SingleChunkControlAdapter | None,
    base_batch0: dict[str, Any],
    knn_idx: torch.Tensor,
    robot_chunks: list[dict[str, torch.Tensor]],
    use_bf16: bool = True,
    micro_batch_size: int | None = None,
    dino_feat0: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run batched parallel Best-of-K world-model rollout (`K` candidates simultaneously)."""
    configure_batched_determinism(model)
    Ns0 = base_batch0["scene_flows"].shape[2]
    device = base_batch0["scene_flows"].device
    in0 = model_inputs(base_batch0, torch.arange(Ns0, device=device))

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
    if dino_feat0 is None:
        with amp_ctx:
            # Cached by ImageFeatureCache when active on dinov3!
            dino_feat0 = extract_initial_dino_features(model, in0).detach()
    else:
        dino_feat0 = dino_feat0.to(device=device)

    K = robot_chunks[0]["robot_flows_world"].shape[0]
    bs = int(micro_batch_size) if (micro_batch_size is not None and micro_batch_size < K) else K
    shift0 = base_batch0["__shift_amount__"][0].float()
    w0_base = uncenter_to_world(base_batch0["scene_flows"][0, 0], shift0)
    n0_base = base_batch0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()

    num_chunks = 1 if reranker_mode == "single_chunk_myopic_h10" else min(3, len(robot_chunks))
    final_preds = []
    chunk_end_preds = []
    final_vars = []

    with DeterministicSparseConvolution(model), PerBatchGridCoordHook(model):
        for s_idx in range(0, K, bs):
            e_idx = min(K, s_idx + bs)
            bk = e_idx - s_idx
            rc_slice = [{kk: vv[s_idx:e_idx] for kk, vv in rc.items()} for rc in robot_chunks[:num_chunks]]
            w_cur = w0_base.unsqueeze(0).expand(bk, Ns0, 3).clone()
            normals = n0_base.unsqueeze(0).expand(bk, Ns0, 3).clone()

            # Chunk 0 (with candidate-specific robot chunk 0)
            with amp_ctx:
                in_m, base_enc_m, _ = _assemble_batched_chunk_inputs(model, in0, dino_feat0, w_cur, rc_slice[0], normals)

            if reranker_mode in ("single_chunk_myopic_h10", "pretrained_zero_shot_3chunk_ar_h30"):
                with amp_ctx:
                    out_m = model(in_m, training=False, encoded_scene_feat0=base_enc_m)
                delta_m = torch.clamp(out_m["scene_relative"][:, 1:].float(), -0.75, 0.75)
                pred_seq = torch.cat([w_cur.unsqueeze(1), w_cur.unsqueeze(1) + delta_m], dim=1)
            elif reranker_mode == "single_chunk_ft_3chunk_ar_h30":
                assert isinstance(adapter, SingleChunkControlAdapter)
                model._current_domain_indices = torch.tensor(
                    [model._domain_to_index[d] for d in in_m["__domain__"]], device=device, dtype=torch.long
                )
                norm_raw = model.normalize_scene_features(in_m["scene_features"][:, 0].float())
                tilde_m, h_in = adapter.encode_input(base_enc_m, norm_raw)
                out_m, psf = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)
                delta_m, _ = adapter.modulate_output(psf, h_in, out_m["scene_relative"])
                delta_m = torch.clamp(delta_m, -0.75, 0.75)
                pred_seq = torch.cat([w_cur.unsqueeze(1), w_cur.unsqueeze(1) + delta_m], dim=1)
            elif reranker_mode == "ours_recurrent_contact_3chunk_ar_h30":
                assert isinstance(adapter, RecurrentRolloutModule)
                out_m, h_lat = _forward_ptv3_with_latent(model, in_m, base_enc_m.float(), use_bf16)
                h_c0 = adapter.contact_mlp(torch.zeros((bk, Ns0, adapter.contact_dim), dtype=torch.float32, device=device))
                basis0 = torch.zeros((bk, 10, Ns0, adapter.num_bases, 3), dtype=torch.float32, device=device)
                delta_m, _ = adapter.modulate_output(h_lat, h_c0, out_m["scene_relative"], basis0)
                delta_m = torch.clamp(delta_m, -0.75, 0.75)
                pred_seq = torch.cat([w_cur.unsqueeze(1), w_cur.unsqueeze(1) + delta_m], dim=1)
                latch_states = [init_contact_latch_state(Ns0, device) for _ in range(bk)]
            else:
                raise ValueError(f"Unknown reranker_mode: {reranker_mode}")

            slice_chunk_ends = [pred_seq[:, -1]]
            # Chunks 1..num_chunks-1 for multi-chunk rollouts
            for m in range(1, num_chunks):
                w_cur = torch.nan_to_num(pred_seq[:, -1], nan=0.0).clamp(-3.0, 3.0)
                if reranker_mode == "ours_recurrent_contact_3chunk_ar_h30":
                    assert isinstance(adapter, RecurrentRolloutModule)
                    new_normals = []
                    desc_list, basis_list = [], []
                    r_prev = rc_slice[m - 1]
                    r_next = rc_slice[m]
                    for k in range(bk):
                        d_prev, _ = _batched_min_dist_and_idx(
                            pred_seq[k], r_prev["robot_flows_world"][k], r_prev["robot_exists"][k]
                        )
                        corridor = d_prev.min(dim=0).values < 0.12
                        n_k = transport_normals_kabsch_svd(
                            pred_seq[k, 0],
                            w_cur[k],
                            normals[k],
                            knn_idx,
                            active_disp_thresh_m=0.025,
                            max_rmse_m=0.010,
                            robot_corridor_mask=corridor,
                        )
                        new_normals.append(n_k)
                        desc_k, basis_k, next_latch = extract_contact_history_features(
                            pred_seq[k],
                            r_prev["robot_flows_world"][k],
                            r_prev["robot_exists"][k],
                            r_prev["gripper_open"][k, :, 0],
                            r_next["robot_flows_world"][k],
                            r_next["robot_exists"][k],
                            r_next["gripper_open"][k, :, 0],
                            latch_state=latch_states[k],
                            trailing_steps=4,
                            comotion_tau_m=0.02,
                            latch_radius_m=0.04,
                        )
                        latch_states[k] = next_latch
                        desc_list.append(desc_k.squeeze(0))
                        basis_list.append(basis_k.squeeze(0))
                    normals = torch.stack(new_normals, dim=0)
                    desc_b = torch.stack(desc_list, dim=0)
                    basis_b = torch.stack(basis_list, dim=0)
                    with amp_ctx:
                        in_m, base_enc_m, _ = _assemble_batched_chunk_inputs(
                            model, in0, dino_feat0, w_cur, r_next, normals
                        )
                    tilde_m, h_c, _ = adapter.fuse_boundary(base_enc_m, h_lat, desc_b, use_gru=True)
                    out_m, h_lat = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)
                    delta_m, _ = adapter.modulate_output(h_lat, h_c, out_m["scene_relative"], basis_b)
                    delta_m = torch.clamp(delta_m, -0.75, 0.75)
                else:
                    with amp_ctx:
                        in_m, base_enc_m, _ = _assemble_batched_chunk_inputs(
                            model, in0, dino_feat0, w_cur, rc_slice[m], normals
                        )
                    if reranker_mode == "single_chunk_ft_3chunk_ar_h30":
                        assert isinstance(adapter, SingleChunkControlAdapter)
                        model._current_domain_indices = torch.tensor(
                            [model._domain_to_index[d] for d in in_m["__domain__"]], device=device, dtype=torch.long
                        )
                        norm_raw = model.normalize_scene_features(in_m["scene_features"][:, 0].float())
                        tilde_m, h_in = adapter.encode_input(base_enc_m, norm_raw)
                        out_m, psf = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)
                        delta_m, _ = adapter.modulate_output(psf, h_in, out_m["scene_relative"])
                    else:
                        with amp_ctx:
                            out_m = model(in_m, training=False, encoded_scene_feat0=base_enc_m)
                        delta_m = out_m["scene_relative"][:, 1:].float()
                    delta_m = torch.clamp(delta_m, -0.75, 0.75)

                pred_seq = torch.cat([w_cur.unsqueeze(1), w_cur.unsqueeze(1) + delta_m], dim=1)
                slice_chunk_ends.append(pred_seq[:, -1])

            final_preds.append(pred_seq[:, -1])
            chunk_end_preds.append(torch.stack(slice_chunk_ends, dim=1))
            if "log_var" in out_m:
                var_s = torch.exp(out_m["log_var"][:, -1, :, 0].float().clamp(-12.0, 2.0))
            else:
                var_s = torch.ones((bk, Ns0), dtype=torch.float32, device=device)
            final_vars.append(var_s)

    return {
        "pred_final_world": torch.cat(final_preds, dim=0),        # (K, Ns0, 3)
        "pred_chunk_ends": torch.cat(chunk_end_preds, dim=0),     # (K, num_chunks, Ns0, 3)
        "pred_var_final": torch.cat(final_vars, dim=0),           # (K, Ns0)
        "horizon": torch.tensor(10 * num_chunks, device=device),
    }


def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy average-tie Spearman correlation without scipy dependency."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0

    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(v, dtype=np.float64)
        sv = v[order]
        n = len(sv)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(sv[j + 1] - sv[i]) < 1e-12:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    ra = _rank(a) - np.mean(_rank(a))
    rb = _rank(b) - np.mean(_rank(b))
    denom = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-12 else 0.0


def _voxel_subsample_np(pts: np.ndarray, voxel_m: float = 0.015, max_points: int = 6000) -> np.ndarray:
    """Deterministically voxel-downsample a 3D point cloud without random subsampling."""
    if pts.shape[0] == 0:
        return pts.astype(np.float32)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid].astype(np.float32)
    if pts.shape[0] == 0:
        return pts
    if voxel_m > 0.0:
        q = np.floor(pts / float(voxel_m)).astype(np.int64)
        _, first_idx = np.unique(q, axis=0, return_index=True)
        first_idx.sort()
        pts = pts[first_idx]
    if pts.shape[0] > max_points:
        sel = np.linspace(0, pts.shape[0] - 1, max_points, dtype=np.int64)
        pts = pts[sel]
    return pts


def extract_h5_scene_cloud(
    h5_dir: Any,
    episode_id: str,
    chunk_start: int,
    frame_idx: int = 10,
    voxel_m: float = 0.015,
    max_points: int = 6000,
    bbox_ref: np.ndarray | None = None,
    bbox_pad_m: float = 0.20,
) -> np.ndarray | None:
    """Load world-frame non-robot scene point cloud from `.h5` across all external cameras."""
    import h5py
    from pathlib import Path

    h5_path = Path(h5_dir) / f"{episode_id}_flows.h5"
    ck = f"{int(chunk_start)}:{int(chunk_start) + 11}"
    if not h5_path.is_file():
        return None
    pts_list: list[np.ndarray] = []
    with h5py.File(h5_path, "r") as f:
        if ck not in f:
            return None
        grp = f[ck]
        for cam in sorted(grp.keys()):
            if not cam.startswith("camera_"):
                continue
            cg = grp[cam]
            arr = np.asarray(cg["scene_flows"][frame_idx], dtype=np.float32)
            mask = (
                np.asarray(cg["scene_depth_valid_mask"][frame_idx], dtype=bool)
                & np.asarray(cg["scene_visibility"][frame_idx], dtype=bool)
                & np.isfinite(arr).all(axis=-1)
            )
            if mask.any():
                pts_list.append(arr[mask])
    if not pts_list:
        return None
    pts = np.concatenate(pts_list, axis=0)
    if bbox_ref is not None and bbox_ref.shape[0] > 0:
        lo = bbox_ref.min(axis=0) - float(bbox_pad_m)
        hi = bbox_ref.max(axis=0) + float(bbox_pad_m)
        in_box = np.all((pts >= lo) & (pts <= hi), axis=1)
        if in_box.sum() >= 32:
            pts = pts[in_box]
    return _voxel_subsample_np(pts, voxel_m=voxel_m, max_points=max_points)


def extract_h5_past_history(
    h5_dir: Any,
    episode_id: str,
    start0: int,
    q0_fallback: np.ndarray | torch.Tensor,
    g0_fallback: np.ndarray | torch.Tensor | float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract past 6-frame proprioception `(t=-5..0)` with left-edge clamping when `start0 < 5`."""
    import h5py
    from pathlib import Path

    q0_np = q0_fallback.detach().cpu().numpy().astype(np.float32).reshape(7) if isinstance(q0_fallback, torch.Tensor) else np.asarray(q0_fallback, dtype=np.float32).reshape(7)
    g0_val = float(g0_fallback.item()) if isinstance(g0_fallback, torch.Tensor) else float(np.asarray(g0_fallback).reshape(-1)[0])
    h5_path = Path(h5_dir) / f"{episode_id}_flows.h5"

    if h5_path.is_file() and int(start0) > 0:
        target_ts = list(range(int(start0) - PAST_STEPS + 1, int(start0) + 1))
        with h5py.File(h5_path, "r") as f:
            # Scan overlapping clip keys in h5 to assemble valid pre-start frames
            frame_q: dict[int, np.ndarray] = {}
            frame_g: dict[int, float] = {}
            for ck in f.keys():
                if ":" not in ck:
                    continue
                try:
                    a, b = [int(x) for x in ck.split(":")]
                except ValueError:
                    continue
                if b <= target_ts[0] or a > target_ts[-1]:
                    continue
                q_arr = np.asarray(f[ck]["joint_positions"][:], dtype=np.float32)
                g_arr = np.asarray(f[ck]["gripper_positions"][:], dtype=np.float32)
                for off, t_abs in enumerate(range(a, a + q_arr.shape[0])):
                    if t_abs in target_ts and np.isfinite(q_arr[off]).all() and np.isfinite(g_arr[off]):
                        frame_q[t_abs] = q_arr[off]
                        frame_g[t_abs] = float(g_arr[off])
            if frame_q:
                q_hist, g_hist = [], []
                has_past = any(t < int(start0) for t in frame_q)
                earliest_t = min(frame_q.keys())
                for t_abs in target_ts:
                    if t_abs in frame_q:
                        q_hist.append(frame_q[t_abs])
                        g_hist.append(frame_g[t_abs])
                    elif t_abs == int(start0):
                        q_hist.append(q0_np)
                        g_hist.append(g0_val)
                    else:
                        q_hist.append(frame_q[earliest_t])
                        g_hist.append(frame_g[earliest_t])
                return np.stack(q_hist, axis=0), np.asarray(g_hist, dtype=np.float32), bool(has_past)

    q_pad = np.repeat(q0_np[None, :], PAST_STEPS, axis=0)
    g_pad = np.full((PAST_STEPS,), g0_val, dtype=np.float32)
    return q_pad, g_pad, False


@torch.no_grad()
def extract_past_proprio_history(
    q_hist: torch.Tensor,
    g_hist: torch.Tensor,
    synth: BatchedRobotFlowSynthesizer,
) -> torch.Tensor:
    """Encode 6-frame proprioception window `t=-5..0` into a fixed `73-D` history vector."""
    device = synth.device
    qh = q_hist.to(device=device, dtype=torch.float32).view(PAST_STEPS, 7)
    gh = g_hist.to(device=device, dtype=torch.float32).view(PAST_STEPS)
    ee_h = synth.compute_ee_tcp_world(qh, gh)  # (6, 3)
    dq = (qh - qh[-1:]).reshape(-1)          # 42
    dee = (ee_h - ee_h[-1:]).reshape(-1)     # 18
    dg = (gh - gh[-1:]).reshape(-1)          # 6
    vel_q = qh[-1] - qh[-2]                  # 7
    vec = torch.cat([dq, dee, dg, vel_q], dim=-1)
    assert vec.shape == (HIST_DIM,), f"Expected {HIST_DIM}-D history vector, got {tuple(vec.shape)}"
    return vec


@torch.no_grad()
def extract_leakfree_goal_regions(
    p0_world: torch.Tensor,
    p_goal_world: torch.Tensor,
    ee0: torch.Tensor,
    change_thresh_m: float = 0.030,
    static_thresh_m: float = 0.025,
    max_src: int = 512,
    max_tgt: int = 512,
    p0_sensor_ref: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Identify changed source (`M_src`), newly occupied goal (`M_tgt`), and static (`S_stat`) sets strictly from `(P_0, P_goal, ee0)`."""
    dev = p0_world.device
    p0 = p0_world.float()
    pg = p_goal_world.float().to(dev)
    p_ref = p0_sensor_ref.float().to(dev) if p0_sensor_ref is not None else p0
    e0 = ee0.float().to(dev).view(1, 3)
    ns0 = p0.shape[0]
    if pg.shape[0] == 0 or ns0 == 0:
        empty_idx = torch.zeros((0,), dtype=torch.long, device=dev)
        return {
            "m_src_idx": empty_idx,
            "m_src_pts": torch.zeros((0, 3), dtype=torch.float32, device=dev),
            "m_tgt_pts": torch.zeros((0, 3), dtype=torch.float32, device=dev),
            "m_tgt_weights": torch.zeros((0,), dtype=torch.float32, device=dev),
            "s_stat_idx": torch.arange(ns0, device=dev, dtype=torch.long),
            "d0_to_g": torch.zeros((ns0,), dtype=torch.float32, device=dev),
            "dg_to_0": torch.zeros((0,), dtype=torch.float32, device=dev),
            "p_goal_world": pg,
        }

    # Chunked exact nearest-neighbor distances (zero GT correspondence / zero robot_flows)
    d0_list = []
    for i in range(0, ns0, 2048):
        d0_list.append(torch.cdist(p0[i : i + 2048], pg).min(dim=1).values)
    d0_to_g = torch.cat(d0_list, dim=0)

    if p0_sensor_ref is not None and p_ref.shape[0] > 0:
        dref_list = []
        for i in range(0, ns0, 2048):
            dref_list.append(torch.cdist(p0[i : i + 2048], p_ref).min(dim=1).values)
        in_sensor_cov0 = torch.cat(dref_list, dim=0) < 0.040
    else:
        in_sensor_cov0 = torch.ones((ns0,), dtype=torch.bool, device=dev)

    ng = pg.shape[0]
    dg_ref_list, dg_wds_list = [], []
    for j in range(0, ng, 2048):
        dg_ref_list.append(torch.cdist(pg[j : j + 2048], p_ref).min(dim=1).values)
        if p0_sensor_ref is not None:
            dg_wds_list.append(torch.cdist(pg[j : j + 2048], p0).min(dim=1).values)
    dg_to_0 = torch.cat(dg_ref_list, dim=0)
    dg_to_wds = torch.cat(dg_wds_list, dim=0) if p0_sensor_ref is not None else dg_to_0
    in_modeled_ws = dg_to_wds < 0.180 if p0_sensor_ref is not None else torch.ones((ng,), dtype=torch.bool, device=dev)

    d_ee_p0 = (p0 - e0).norm(dim=-1)
    d_ee_pg = (pg - e0).norm(dim=-1)

    m_src_mask = in_sensor_cov0 & (d0_to_g > float(change_thresh_m))
    if int(m_src_mask.sum().item()) < 8:
        m_src_mask = in_sensor_cov0 & (d0_to_g > 0.018)
    if int(m_src_mask.sum().item()) < 8:
        ws0 = in_sensor_cov0 & (d_ee_p0 < 0.45)
        cand_idx = torch.nonzero(ws0, as_tuple=False).squeeze(-1) if ws0.any() else torch.arange(ns0, device=dev)
        topk = min(64, int(cand_idx.numel()))
        src_sel = cand_idx[torch.topk(d0_to_g[cand_idx], k=topk).indices]
    else:
        src_sel = torch.nonzero(m_src_mask, as_tuple=False).squeeze(-1)

    if int(src_sel.numel()) > max_src:
        score_src = d0_to_g[src_sel] / (0.20 + d_ee_p0[src_sel])
        src_sel = src_sel[torch.topk(score_src, k=max_src).indices]

    m_tgt_mask = in_modeled_ws & (dg_to_0 > float(change_thresh_m))
    if int(m_tgt_mask.sum().item()) < 8:
        m_tgt_mask = in_modeled_ws & (dg_to_0 > 0.018)
    if int(m_tgt_mask.sum().item()) < 8:
        wsg = in_modeled_ws & (d_ee_pg < 0.45)
        cand_g = torch.nonzero(wsg, as_tuple=False).squeeze(-1) if wsg.any() else (
            torch.nonzero(in_modeled_ws, as_tuple=False).squeeze(-1) if in_modeled_ws.any() else torch.arange(ng, device=dev)
        )
        topk_g = min(64, int(cand_g.numel()))
        tgt_sel = cand_g[torch.topk(dg_to_0[cand_g], k=topk_g).indices]
    else:
        tgt_sel = torch.nonzero(m_tgt_mask, as_tuple=False).squeeze(-1)

    if int(tgt_sel.numel()) > max_tgt:
        score_tgt = dg_to_0[tgt_sel] / (0.20 + d_ee_pg[tgt_sel])
        tgt_sel = tgt_sel[torch.topk(score_tgt, k=max_tgt).indices]

    s_stat_mask = (d0_to_g <= float(static_thresh_m)) & (~m_src_mask)
    if not s_stat_mask.any():
        s_stat_mask = d0_to_g <= torch.quantile(d0_to_g, 0.5)
    s_stat_idx = torch.nonzero(s_stat_mask, as_tuple=False).squeeze(-1)

    m_tgt_pts = pg[tgt_sel]
    m_tgt_w = torch.exp(-d_ee_pg[tgt_sel] / 0.65).clamp(min=0.25, max=1.0)
    return {
        "m_src_idx": src_sel,
        "m_src_pts": p0[src_sel],
        "m_tgt_pts": m_tgt_pts,
        "m_tgt_weights": m_tgt_w,
        "s_stat_idx": s_stat_idx,
        "d0_to_g": d0_to_g,
        "dg_to_0": dg_to_0,
        "p_goal_world": pg,
    }


@torch.no_grad()
def extract_spatial_scene_goal_tokens(
    p0_world: torch.Tensor,
    raw_sf: torch.Tensor,
    dino0: torch.Tensor,
    p_goal_world: torch.Tensor,
    ee0: torch.Tensor,
    goal_regions: dict[str, torch.Tensor] | None = None,
    p0_sensor_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic `(64, 136)` scene tokens and `(64, 9)` leak-free goal-change tokens."""
    dev = p0_world.device
    p0 = p0_world.float()
    sf = raw_sf.float().to(dev)
    dn = dino0.float().to(dev)
    e0 = ee0.float().to(dev).view(1, 3)
    ns0 = p0.shape[0]
    if goal_regions is None:
        goal_regions = extract_leakfree_goal_regions(p0, p_goal_world, ee0, p0_sensor_ref=p0_sensor_ref)

    # 32 workspace-focused tokens + 32 full-scene strided tokens -> 64 scene tokens
    rel0 = p0 - e0
    d_ee = rel0.norm(dim=-1)
    n_ws = N_SCENE_TOKENS // 2
    ws_order = torch.argsort(d_ee)
    ws_pool = ws_order[: min(ns0, max(n_ws * 4, 256))]
    sel_ws = ws_pool[torch.linspace(0, ws_pool.shape[0] - 1, n_ws, dtype=torch.long, device=dev)]
    sel_unif = torch.linspace(0, max(0, ns0 - 1), N_SCENE_TOKENS - n_ws, dtype=torch.long, device=dev)
    s_idx = torch.cat([sel_ws, sel_unif], dim=0)
    rgb_s = sf[s_idx, SCENE_FEAT_RGB_SLICE]
    in_ws = (d_ee[s_idx] < 0.35).float().unsqueeze(-1)
    scene_tokens = torch.cat([rel0[s_idx], d_ee[s_idx].unsqueeze(-1), rgb_s, in_ws, dn[s_idx]], dim=-1)
    assert scene_tokens.shape == (N_SCENE_TOKENS, SCENE_TOKEN_DIM)

    # 32 M_src tokens + 32 M_tgt tokens -> 64 goal-change tokens
    n_half = N_GOAL_TOKENS // 2
    src_pts = goal_regions["m_src_pts"] if goal_regions["m_src_pts"].shape[0] > 0 else p0[sel_ws]
    tgt_pts = goal_regions["m_tgt_pts"] if goal_regions["m_tgt_pts"].shape[0] > 0 else p0[sel_ws]
    src_sub = src_pts[torch.linspace(0, src_pts.shape[0] - 1, n_half, dtype=torch.long, device=dev)]
    tgt_sub = tgt_pts[torch.linspace(0, tgt_pts.shape[0] - 1, N_GOAL_TOKENS - n_half, dtype=torch.long, device=dev)]
    c_src = src_sub.mean(dim=0, keepdim=True)
    c_tgt = tgt_sub.mean(dim=0, keepdim=True)

    d_src = torch.cdist(src_sub, tgt_sub).min(dim=1).values.unsqueeze(-1)
    d_tgt = torch.cdist(tgt_sub, src_sub).min(dim=1).values.unsqueeze(-1)
    src_tok = torch.cat(
        [src_sub - e0, (src_sub - e0).norm(dim=-1, keepdim=True), c_tgt - src_sub, torch.zeros((n_half, 1), device=dev), d_src],
        dim=-1,
    )
    tgt_tok = torch.cat(
        [tgt_sub - e0, (tgt_sub - e0).norm(dim=-1, keepdim=True), tgt_sub - c_src, torch.ones((N_GOAL_TOKENS - n_half, 1), device=dev), d_tgt],
        dim=-1,
    )
    goal_tokens = torch.cat([src_tok, tgt_tok], dim=0)
    assert goal_tokens.shape == (N_GOAL_TOKENS, GOAL_TOKEN_DIM)
    return scene_tokens, goal_tokens


class SpatialGoalPolicyEncoder(nn.Module):
    """Encodes `(obs_vec + proprio_history)` and `(scene_tokens, goal_tokens)` with paired CFG dropout."""

    def __init__(self, obs_dim: int = OBS_HIST_DIM, cond_dim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.cond_dim = int(cond_dim)
        self.register_buffer("obs_mean", torch.zeros(1, self.obs_dim))
        self.register_buffer("obs_std", torch.ones(1, self.obs_dim))
        self.null_cond = nn.Parameter(torch.zeros(1, self.cond_dim))
        self.null_mem = nn.Parameter(torch.zeros(1, N_SCENE_TOKENS + N_GOAL_TOKENS, self.cond_dim))
        self.vec_net = nn.Sequential(
            nn.LayerNorm(self.obs_dim),
            nn.Linear(self.obs_dim, 384),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(384, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(SCENE_TOKEN_DIM),
            nn.Linear(SCENE_TOKEN_DIM, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        self.goal_proj = nn.Sequential(
            nn.LayerNorm(GOAL_TOKEN_DIM),
            nn.Linear(GOAL_TOKEN_DIM, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        self.type_embed = nn.Parameter(torch.zeros(2, self.cond_dim))
        self.mem_norm = nn.LayerNorm(self.cond_dim)

    def fit_norm(self, obs_tensor: torch.Tensor) -> None:
        with torch.no_grad():
            mean = obs_tensor.float().mean(dim=0, keepdim=True)
            std = torch.clamp(obs_tensor.float().std(dim=0, keepdim=True, unbiased=False), min=1e-3)
            self.obs_mean.copy_(mean.to(device=self.obs_mean.device, dtype=self.obs_mean.dtype))
            self.obs_std.copy_(std.to(device=self.obs_std.device, dtype=self.obs_std.dtype))

    def forward(
        self,
        obs_vec: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        scene_tokens: torch.Tensor | None = None,
        goal_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_vec.shape[0]
        x = (obs_vec.float() - self.obs_mean) / self.obs_std
        cond_vec = self.vec_net(x)
        assert scene_tokens is not None and goal_tokens is not None
        s_emb = self.scene_proj(scene_tokens.float()) + self.type_embed[0].view(1, 1, -1)
        g_emb = self.goal_proj(goal_tokens.float()) + self.type_embed[1].view(1, 1, -1)
        mem = self.mem_norm(torch.cat([s_emb, g_emb], dim=1))
        if keep_mask is not None:
            m1 = keep_mask.bool().view(B, 1)
            m2 = keep_mask.bool().view(B, 1, 1)
            cond_vec = torch.where(m1, cond_vec, self.null_cond.expand(B, -1))
            mem = torch.where(m2, mem, self.null_mem.expand(B, -1, -1))
        return cond_vec, mem


class TemporalSpatialCrossAttnBlock(nn.Module):
    """Multi-head cross-attention from 1D UNet temporal features to 3D scene+goal tokens."""

    def __init__(self, ch: int, mem_dim: int, num_heads: int = 4, max_len: int = 32):
        super().__init__()
        self.q_norm = nn.LayerNorm(ch)
        self.kv_norm = nn.LayerNorm(mem_dim)
        self.q_proj = nn.Linear(ch, mem_dim)
        self.attn = nn.MultiheadAttention(mem_dim, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.out_proj = nn.Linear(mem_dim, ch)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, mem_dim))

    def forward(self, h_1d: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        # h_1d: (B, C, L) -> (B, L, C)
        x = h_1d.transpose(1, 2)
        L = x.shape[1]
        q = self.q_proj(self.q_norm(x)) + self.pos_emb[:, :L, :]
        kv = self.kv_norm(mem)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        return (x + self.out_proj(attn_out)).transpose(1, 2)


class SpatialGoalCrossAttnUNet1D(nn.Module):
    """FiLM-conditioned 1D U-Net augmented with 3D spatial scene & goal-change cross-attention."""

    def __init__(self, action_dim: int = ACTION_DIM, cond_dim: int = 256, down_dims: tuple[int, int, int] = (128, 256, 384)):
        super().__init__()
        self.action_dim = int(action_dim)
        self.cond_dim = int(cond_dim)
        d0, d1, d2 = down_dims
        t_dim = 64
        self.step_mlp = nn.Sequential(
            SinusoidalStepEmbedding(t_dim),
            nn.Linear(t_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_proj = nn.Conv1d(self.action_dim, d0, 3, padding=1)
        self.enc1 = CondResBlock1D(d0, d0, cond_dim)
        self.down1 = nn.Conv1d(d0, d1, 3, stride=2, padding=1)
        self.enc2 = CondResBlock1D(d1, d1, cond_dim)
        self.xattn_enc2 = TemporalSpatialCrossAttnBlock(d1, cond_dim, num_heads=4, max_len=16)
        self.down2 = nn.Conv1d(d1, d2, 3, stride=2, padding=1)

        self.mid1 = CondResBlock1D(d2, d2, cond_dim)
        self.xattn_mid = TemporalSpatialCrossAttnBlock(d2, cond_dim, num_heads=4, max_len=16)
        self.mid2 = CondResBlock1D(d2, d2, cond_dim)

        self.up2 = nn.ConvTranspose1d(d2, d1, 4, stride=2, padding=1)
        self.dec2 = CondResBlock1D(d1 * 2, d1, cond_dim)
        self.xattn_dec2 = TemporalSpatialCrossAttnBlock(d1, cond_dim, num_heads=4, max_len=16)
        self.up1 = nn.ConvTranspose1d(d1, d0, 4, stride=2, padding=1)
        self.dec1 = CondResBlock1D(d0 * 2, d0, cond_dim)
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, d0),
            nn.SiLU(),
            nn.Conv1d(d0, self.action_dim, 3, padding=1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, cond: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cond_vec, mem_tokens = cond
        T_orig = sample.shape[1]
        x = sample.float().transpose(1, 2)
        pad_r = (4 - (T_orig % 4)) % 4
        if pad_r > 0:
            x = F.pad(x, (0, pad_r), mode="replicate")
        c = F.silu(cond_vec.float() + self.step_mlp(timestep))
        mem = mem_tokens.float()

        h0 = self.in_proj(x)
        s1 = self.enc1(h0, c)
        h1 = self.down1(s1)
        s2 = self.xattn_enc2(self.enc2(h1, c), mem)
        h2 = self.down2(s2)

        m = self.mid1(h2, c)
        m = self.xattn_mid(m, mem)
        m = self.mid2(m, c)

        u2 = self.xattn_dec2(self.dec2(torch.cat([self.up2(m), s2], dim=1), c), mem)
        u1 = self.dec1(torch.cat([self.up1(u2), s1], dim=1), c)
        out = self.out_proj(u1)[:, :, :T_orig]
        return out.transpose(1, 2)


@torch.no_grad()
def compute_leakfree_goal_trajectory_cost(
    pred_final_world_k: torch.Tensor,
    p0_world: torch.Tensor,
    p_goal_world: torch.Tensor,
    ee0: torch.Tensor,
    q_k: torch.Tensor,
    ee_k: torch.Tensor,
    g_k: torch.Tensor | None = None,
    pred_chunk_ends: torch.Tensor | None = None,
    pred_var_final: torch.Tensor | None = None,
    goal_regions: dict[str, torch.Tensor] | None = None,
    weights: dict[str, float] | None = None,
    p0_sensor_ref: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-leakage physical reranking cost strictly from `(P_0, P_goal, ee0)` and WM rollout predictions."""
    dev = pred_final_world_k.device
    K = pred_final_world_k.shape[0]
    p0 = p0_world.float().to(dev)
    pg = p_goal_world.float().to(dev)
    if goal_regions is None:
        goal_regions = extract_leakfree_goal_regions(p0, pg, ee0.to(dev), p0_sensor_ref=p0_sensor_ref)

    w_cfg = dict(DEFAULT_RERANK_WEIGHTS)
    if weights:
        w_cfg.update({k: float(v) for k, v in weights.items()})

    m_src_idx = goal_regions["m_src_idx"]
    m_tgt_pts = goal_regions["m_tgt_pts"]
    m_tgt_w = goal_regions["m_tgt_weights"]
    s_stat_idx = goal_regions["s_stat_idx"]
    qk_d = q_k.float().to(dev)
    eek_d = ee_k.float().to(dev)

    costs = torch.zeros(K, dtype=torch.float32, device=dev)
    for k in range(K):
        pk = pred_final_world_k[k].float()
        disp_k = (pk - p0).norm(dim=-1)
        if pred_var_final is not None:
            w_conf = (1.0 / (1.0 + pred_var_final[k].float().to(dev).clamp(min=0.0, max=2.0))).clamp(min=0.20, max=1.0)
        else:
            w_conf = torch.ones_like(disp_k)

        # 1. Terminal coverage of newly occupied M_tgt + precision of moved cloud toward P_goal
        c_tgt_cov = 0.0
        if m_tgt_pts.shape[0] > 0:
            ws_k = (disp_k > 0.012) | ((pk - e0_view(ee0, dev)).norm(dim=-1) < 0.35)
            d_all = torch.cdist(m_tgt_pts, pk).min(dim=1).values
            if int(ws_k.sum().item()) >= 8:
                d_ws = torch.cdist(m_tgt_pts, pk[ws_k]).min(dim=1).values
                d_cov = 0.65 * d_all + 0.35 * d_ws
            else:
                d_cov = d_all
            c_tgt_cov = float(((m_tgt_w * d_cov).sum() / m_tgt_w.sum().clamp(min=1.0)).item())

        c_mov_align = 0.0
        mov_k = disp_k > 0.012
        if int(mov_k.sum().item()) >= 4 and pg.shape[0] > 0:
            pk_mov = pk[mov_k]
            w_soft = torch.sigmoid((disp_k[mov_k] - 0.018) / 0.004)
            wk_mov = w_conf[mov_k] * w_soft
            pg_sub = pg if pg.shape[0] <= 2048 else pg[torch.linspace(0, pg.shape[0] - 1, 2048, dtype=torch.long, device=dev)]
            d_m2g = torch.cdist(pk_mov, pg_sub).min(dim=1).values
            if m_tgt_pts.shape[0] > 0:
                d_m2t = torch.cdist(pk_mov, m_tgt_pts).min(dim=1).values
                d_align = torch.minimum(d_m2g, 0.85 * d_m2t)
            else:
                d_align = d_m2g
            c_mov_align = float(((wk_mov * d_align).sum() / wk_mov.sum().clamp(min=1.0)).item())
        elif m_src_idx.shape[0] > 0 and m_tgt_pts.shape[0] > 0:
            d_s2t = torch.cdist(pk[m_src_idx], m_tgt_pts).min(dim=1).values
            c_mov_align = float(d_s2t.mean().item())

        # 2. Multi-stage monotonic progress across chunk ends (when H=20 or H=30 available)
        c_progress = 0.0
        if pred_chunk_ends is not None and pred_chunk_ends.shape[1] >= 2 and m_tgt_pts.shape[0] > 0:
            n_c = pred_chunk_ends.shape[1]
            stage_dists = []
            for c_idx in range(n_c):
                p_c = pred_chunk_ends[k, c_idx].float()
                d_c = torch.cdist(m_tgt_pts, p_c).min(dim=1).values
                stage_dists.append(float(((m_tgt_w * d_c).sum() / m_tgt_w.sum().clamp(min=1.0)).item()))
            regress = sum(max(0.0, stage_dists[c_idx + 1] - stage_dists[c_idx]) for c_idx in range(n_c - 1))
            c_progress = 0.5 * float(np.mean(stage_dists)) + 1.0 * regress

        # 3. Static background stability on S_stat
        c_static = 0.0
        if s_stat_idx.shape[0] > 0:
            c_static = float((pk[s_stat_idx] - p0[s_stat_idx]).norm(dim=-1).mean().item())

        # 4. Pre-contact physical affordance: does EE visit near removed object set M_src?
        c_afford = 0.0
        src_pts = goal_regions["m_src_pts"]
        if src_pts.shape[0] > 0:
            t_lim = min(26, eek_d.shape[1])
            d_ee_src = torch.cdist(eek_d[k, 1:t_lim], src_pts)  # (T, Ns_src)
            min_src_per_t = d_ee_src.min(dim=1).values
            c_afford = float(min_src_per_t.min().item())

        # 5. Joint trajectory smoothness + mild chattering guard
        acc_q = qk_d[k, 2:] - 2.0 * qk_d[k, 1:-1] + qk_d[k, :-2]
        c_smooth = float(acc_q.pow(2).mean().sqrt().item())
        if g_k is not None:
            gk_d = g_k[k].float().to(dev)
            c_smooth += 0.25 * float((gk_d[1:] - gk_d[:-1]).abs().mean().item())

        costs[k] = (
            w_cfg["tgt_cov"] * c_tgt_cov
            + w_cfg["mov_align"] * c_mov_align
            + w_cfg["progress"] * c_progress
            + w_cfg["static"] * c_static
            + w_cfg["afford"] * c_afford
            + w_cfg["smooth"] * c_smooth
        )
    return costs


def e0_view(ee0: torch.Tensor, device: torch.device) -> torch.Tensor:
    return ee0.float().to(device).view(1, 3)


@torch.no_grad()
def plan_cem_warmstarted_16(
    pw_model: nn.Module,
    adapter: Any,
    base_batch0: dict[str, Any],
    knn_idx: torch.Tensor,
    synth: BatchedRobotFlowSynthesizer,
    q_init8: torch.Tensor,
    g_init8: torch.Tensor,
    p_goal_world: torch.Tensor,
    ee0: torch.Tensor,
    goal_regions: dict[str, torch.Tensor] | None = None,
    reranker_mode: str = "ours_recurrent_contact_3chunk_ar_h30",
    weights: dict[str, float] | None = None,
    seed: int = 42,
    use_bf16: bool = True,
    dino_feat0: torch.Tensor | None = None,
    p0_sensor_ref: torch.Tensor | None = None,
) -> dict[str, Any]:
    """2-round warm-started CEM (8 initial + 8 elite-refined = 16 exact world-model rollouts)."""
    device = base_batch0["scene_flows"].device
    q_r1 = q_init8[:8].to(device=device, dtype=torch.float32)
    g_r1 = g_init8[:8].to(device=device, dtype=torch.float32)
    shift0 = base_batch0["__shift_amount__"][0].float()
    p0_w = uncenter_to_world(base_batch0["scene_flows"][0, 0], shift0)
    if goal_regions is None:
        goal_regions = extract_leakfree_goal_regions(p0_w, p_goal_world, ee0, p0_sensor_ref=p0_sensor_ref)

    # Round 1: B=8 parallel rollout
    r_chunks_r1 = synth.synthesize_3chunk_robot_batches(q_r1, g_r1)
    out_r1 = rollout_batched_candidates_stageD(
        pw_model, reranker_mode, adapter, base_batch0, knn_idx, r_chunks_r1, use_bf16=use_bf16, dino_feat0=dino_feat0
    )
    ee_r1 = synth.compute_ee_tcp_world(q_r1, g_r1)
    costs_r1 = compute_leakfree_goal_trajectory_cost(
        out_r1["pred_final_world"],
        p0_w,
        p_goal_world,
        ee0,
        q_r1,
        ee_r1,
        g_k=g_r1,
        pred_chunk_ends=out_r1["pred_chunk_ends"],
        pred_var_final=out_r1["pred_var_final"],
        goal_regions=goal_regions,
        weights=weights,
    )

    # Select Top-3 elites and generate 8 smooth local spline perturbations
    elite_idx = torch.argsort(costs_r1)[:3]
    parent_map = [0, 0, 0, 1, 1, 1, 2, 2]
    gen = torch.Generator(device=device).manual_seed(int(seed) + 777)

    raw_noise = torch.randn((8, HORIZON_STEPS, 7), generator=gen, device=device, dtype=torch.float32)
    # Double box-filter approximates smooth cubic spline perturbation zero-clamped at t=0
    sm1 = F.avg_pool1d(raw_noise.transpose(1, 2), kernel_size=9, stride=1, padding=4)
    sm2 = F.avg_pool1d(sm1, kernel_size=7, stride=1, padding=3).transpose(1, 2)
    sm2 = sm2 / sm2.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    ramp = torch.linspace(0.15, 1.0, HORIZON_STEPS, device=device).view(1, HORIZON_STEPS, 1)
    scales = torch.tensor([0.035, 0.055, 0.075, 0.040, 0.060, 0.075, 0.045, 0.065], device=device).view(8, 1, 1)

    q_parents = torch.stack([q_r1[elite_idx[p]] for p in parent_map], dim=0)
    g_parents = torch.stack([g_r1[elite_idx[p]] for p in parent_map], dim=0)
    q_r2 = q_parents.clone()
    q_r2[:, 1:] = q_parents[:, 1:] + sm2 * ramp * scales
    q_lo = torch.tensor(FRANKA_JOINT_LOWER, device=device, dtype=torch.float32).view(1, 1, 7)
    q_hi = torch.tensor(FRANKA_JOINT_UPPER, device=device, dtype=torch.float32).view(1, 1, 7)
    q_r2[:, 1:] = torch.clamp(q_r2[:, 1:], q_lo, q_hi)
    g_r2 = g_parents.clone()

    # Round 2: B=8 parallel rollout of refined elite children (total rollouts = 16)
    r_chunks_r2 = synth.synthesize_3chunk_robot_batches(q_r2, g_r2)
    out_r2 = rollout_batched_candidates_stageD(
        pw_model, reranker_mode, adapter, base_batch0, knn_idx, r_chunks_r2, use_bf16=use_bf16, dino_feat0=dino_feat0
    )
    ee_r2 = synth.compute_ee_tcp_world(q_r2, g_r2)
    costs_r2 = compute_leakfree_goal_trajectory_cost(
        out_r2["pred_final_world"],
        p0_w,
        p_goal_world,
        ee0,
        q_r2,
        ee_r2,
        g_k=g_r2,
        pred_chunk_ends=out_r2["pred_chunk_ends"],
        pred_var_final=out_r2["pred_var_final"],
        goal_regions=goal_regions,
        weights=weights,
    )

    all_q = torch.cat([q_r1, q_r2], dim=0)
    all_g = torch.cat([g_r1, g_r2], dim=0)
    all_ee = torch.cat([ee_r1, ee_r2], dim=0)
    all_costs = torch.cat([costs_r1, costs_r2], dim=0)
    all_preds = torch.cat([out_r1["pred_final_world"], out_r2["pred_final_world"]], dim=0)
    best_i = int(torch.argmin(all_costs).item())
    return {
        "q_16": all_q,
        "g_16": all_g,
        "ee_16": all_ee,
        "costs_16": all_costs,
        "pred_final_world_16": all_preds,
        "best_idx": best_i,
        "q_best": all_q[best_i],
        "g_best": all_g[best_i],
        "ee_best": all_ee[best_i],
        "rollout_budget": 16,
    }
