"""Stage B: Rigid-gated Kabsch SVD normals, persistent ContactLatchState, and Zero-Linear adapter."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from experiment.multichunk_advection import (
    SCENE_FEAT_GRIPPER_SLICE,
    build_advected_chunk_inputs,
    uncenter_to_world,
)
from experiment.query_points import compute_min_dist_to_robot_chunked

CONTACT_HISTORY_DIM = 26
NAIVE_VELOCITY_DIM = 11


@torch.no_grad()
def build_knn_graph(
    points_world: torch.Tensor,
    k: int = 16,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Build `(Ns, k_eff)` k-nearest neighbor indices at t=0 in bounded memory."""
    pts = points_world.float()
    ns = pts.shape[0]
    k_eff = min(max(int(k), 1), ns)
    if ns == 0:
        return torch.empty((0, 0), dtype=torch.long, device=pts.device)

    out = []
    for start in range(0, ns, chunk_size):
        dists = torch.cdist(pts[start : start + chunk_size], pts)
        _, idx = torch.topk(dists, k=k_eff, dim=-1, largest=False)
        out.append(idx)
    return torch.cat(out, dim=0)


@torch.no_grad()
def _batched_min_dist_and_idx(
    scene_pts_seq: torch.Tensor,
    robot_pts_seq: torch.Tensor,
    robot_exists_seq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(min_dists, nearest_robot_idx)` across `(T, Ns, 3)` vs `(T, Nr, 3)`."""
    sp = scene_pts_seq.float()
    rp = robot_pts_seq.float()
    T, ns, _ = sp.shape
    nr = rp.shape[1]
    device = sp.device
    ex = robot_exists_seq.bool().to(device) if robot_exists_seq is not None else torch.ones((T, nr), dtype=torch.bool, device=device)

    if ns * nr <= 2_500_000 and ex.any(dim=1).all():
        dists = torch.cdist(sp, rp)  # (T, Ns, Nr)
        dists = dists.masked_fill(~ex.unsqueeze(1), float("inf"))
        min_d, min_j = dists.min(dim=-1)
        return min_d, min_j

    d_list, j_list = [], []
    for t in range(T):
        if not ex[t].any():
            d_list.append(torch.zeros(ns, dtype=sp.dtype, device=device))
            j_list.append(torch.zeros(ns, dtype=torch.long, device=device))
            continue
        valid_idx = torch.where(ex[t])[0]
        rp_v = rp[t, valid_idx]
        min_d_t, min_j_t = [], []
        for s in range(0, ns, 2048):
            dt, it = torch.cdist(sp[t, s : s + 2048], rp_v).min(dim=-1)
            min_d_t.append(dt)
            min_j_t.append(valid_idx[it])
        d_list.append(torch.cat(min_d_t, dim=0))
        j_list.append(torch.cat(min_j_t, dim=0))
    return torch.stack(d_list, dim=0), torch.stack(j_list, dim=0)


@torch.no_grad()
def transport_normals_kabsch_svd(
    prev_start_world: torch.Tensor,
    prev_end_world: torch.Tensor,
    normals_prev: torch.Tensor,
    knn_idx: torch.Tensor,
    active_disp_thresh_m: float = 0.025,
    locality_sigma_m: float = 0.04,
    max_rmse_m: float = 0.010,
    robot_corridor_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate surface normals strictly on low-RMSE rigid moving patches near robot contact."""
    p0_all = prev_start_world.float()
    q0_all = prev_end_world.float()
    n_out = normals_prev.float().clone()
    ns = p0_all.shape[0]
    if ns == 0 or knn_idx.numel() == 0 or knn_idx.shape[1] < 3:
        return n_out

    nbr_p = p0_all[knn_idx]  # (Ns, k, 3)
    nbr_q = q0_all[knn_idx]  # (Ns, k, 3)
    mean_disp = (nbr_q - nbr_p).norm(dim=-1).mean(dim=-1)
    finite_ok = (
        torch.isfinite(nbr_p).all(dim=-1).all(dim=-1)
        & torch.isfinite(nbr_q).all(dim=-1).all(dim=-1)
        & torch.isfinite(n_out).all(dim=-1)
    )
    active = (mean_disp >= active_disp_thresh_m) & finite_ok
    if robot_corridor_mask is not None:
        active = active & robot_corridor_mask.bool().to(active.device)
    if not active.any():
        return n_out

    p_act = p0_all[active].unsqueeze(1)
    ps = nbr_p[active]
    qs = nbr_q[active]

    d2 = ((ps - p_act) ** 2).sum(dim=-1)
    w = torch.exp(-d2 / (2.0 * locality_sigma_m * locality_sigma_m))
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    p_bar = (w.unsqueeze(-1) * ps).sum(dim=1, keepdim=True)
    q_bar = (w.unsqueeze(-1) * qs).sum(dim=1, keepdim=True)
    P = ps - p_bar
    Q = qs - q_bar

    H = torch.einsum("nki,nk,nkj->nij", P.float(), w.float(), Q.float())
    # Run batched 3x3 SVD and det cleanly in FP32 on CPU to avoid CUDA cuSOLVER hangs & BF16 ops
    H_cpu = H.detach().float().cpu()
    U_c, _, Vh_c = torch.linalg.svd(H_cpu)
    U = U_c.to(device=H.device, dtype=torch.float32)
    Vh = Vh_c.to(device=H.device, dtype=torch.float32)
    with torch.autocast("cuda", enabled=False):
        vt_ut = Vh.transpose(-2, -1) @ U.transpose(-2, -1)
        det_sign = torch.where(torch.linalg.det(vt_ut) < 0.0, -1.0, 1.0)
        eye = torch.eye(3, dtype=torch.float32, device=H.device).unsqueeze(0).repeat(H.shape[0], 1, 1)
        eye[:, 2, 2] = det_sign
        R = Vh.transpose(-2, -1) @ eye @ U.transpose(-2, -1)
        pred_Q = torch.bmm(P.float(), R.transpose(-2, -1))
        rmse = (pred_Q - Q.float()).norm(dim=-1).mean(dim=-1)
        rigid_ok = rmse < max_rmse_m
        if not rigid_ok.any():
            return n_out
        rot_n = torch.bmm(R[rigid_ok], n_out[active][rigid_ok].unsqueeze(-1)).squeeze(-1)
    norm_mag = rot_n.norm(dim=-1, keepdim=True)
    safe_rot_n = torch.where(norm_mag > 1e-8, rot_n / norm_mag.clamp(min=1e-8), n_out[active][rigid_ok])
    active_idx = torch.where(active)[0][rigid_ok]
    n_out[active_idx] = safe_rot_n
    return n_out


def _normalize_gripper_seq(gripper_open: torch.Tensor, expected_t: int, device: torch.device) -> torch.Tensor:
    g = gripper_open.float().to(device)
    if g.ndim == 0:
        return g.view(1).expand(expected_t)
    g_flat = g.reshape(-1)
    if g_flat.numel() >= expected_t:
        return g_flat[:expected_t]
    pad = g_flat[-1:].expand(expected_t - g_flat.numel())
    return torch.cat([g_flat, pad], dim=0)


def init_contact_latch_state(ns: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Initialize persistent kinematic contact-latch state at Chunk 0 start."""
    return {
        "latch_prob": torch.zeros(ns, dtype=torch.float32, device=device),
        "anchor_robot_idx": torch.zeros(ns, dtype=torch.long, device=device),
        "anchor_offset": torch.zeros((ns, 3), dtype=torch.float32, device=device),
    }


@torch.no_grad()
def extract_contact_history_features(
    prev_pred_world_seq: torch.Tensor,
    prev_robot_world_seq: torch.Tensor,
    prev_robot_exists: torch.Tensor | None,
    prev_gripper_open: torch.Tensor,
    next_robot_world_seq: torch.Tensor,
    next_robot_exists: torch.Tensor | None,
    next_gripper_open: torch.Tensor,
    latch_state: dict[str, torch.Tensor] | None = None,
    trailing_steps: int = 4,
    comotion_tau_m: float = 0.02,
    latch_radius_m: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Build fixed-scale `(1, Ns, 26)` contact descriptors, `(1, 10, Ns, 2, 3)` basis, and next latch state."""
    x_seq = prev_pred_world_seq.float()
    r_prev = prev_robot_world_seq.float()
    r_next = next_robot_world_seq.float()
    T_prev, Ns, _ = x_seq.shape
    T_next = r_next.shape[0]
    device = x_seq.device
    t_start = max(0, T_prev - int(trailing_steps))

    prev_latch = init_contact_latch_state(Ns, device) if latch_state is None else latch_state

    # 1. Vectorized all-step min dist & closest approach timestep t*_i across Chunk m-1
    d_seq, j_seq = _batched_min_dist_and_idx(x_seq, r_prev, prev_robot_exists)
    d_chunk_min, t_star = d_seq.min(dim=0)  # (Ns,)
    ar_ns = torch.arange(Ns, device=device)
    j_star = j_seq[t_star, ar_ns]
    d_end = d_seq[-1]
    j_end = j_seq[-1]

    d_next_min = compute_min_dist_to_robot_chunked(
        x_seq[-1], r_next, robot_exists=next_robot_exists, chunk_size=2048
    )
    prox_exp = torch.exp(-d_chunk_min / float(latch_radius_m))
    next_prox_exp = torch.exp(-d_next_min / float(latch_radius_m))

    # 2. Scene vs nearest-robot link displacement & directional alignment
    dx_trail = x_seq[-1] - x_seq[t_start]
    dr_trail = r_prev[-1, j_end] - r_prev[t_start, j_end]
    dx_full = x_seq[-1] - x_seq[0]
    dr_full = r_prev[-1, j_end] - r_prev[0, j_end]
    if prev_robot_exists is not None:
        ex_p = prev_robot_exists.bool().to(device)
        v_tr = ex_p[-1, j_end] & ex_p[t_start, j_end]
        v_fl = ex_p[-1, j_end] & ex_p[0, j_end]
        dr_trail = torch.where(v_tr.unsqueeze(-1), dr_trail, torch.zeros_like(dr_trail))
        dr_full = torch.where(v_fl.unsqueeze(-1), dr_full, torch.zeros_like(dr_full))

    slip_norm = (dx_trail - dr_trail).norm(dim=-1, keepdim=True)
    comotion = torch.exp(-slip_norm / float(comotion_tau_m))
    disp_total = dx_full.norm(dim=-1)
    r_disp_norm = dr_full.norm(dim=-1)
    motion_ratio = torch.clamp(disp_total / (r_disp_norm + 0.005), 0.0, 2.0)

    dx_n = dx_full.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dr_n = dr_full.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dir_cos = torch.where(
        (disp_total > 0.005) & (r_disp_norm > 0.005),
        ((dx_full / dx_n) * (dr_full / dr_n)).sum(dim=-1),
        torch.zeros_like(disp_total),
    )

    # 3. Persistent kinematic ContactLatchState update across chunk boundary
    g_prev = _normalize_gripper_seq(prev_gripper_open, T_prev, device)
    g_next = _normalize_gripper_seq(next_gripper_open, T_next, device)
    g_prev_val = float(g_prev[-1].item())
    dg_prev_val = float((g_prev[-1] - g_prev[t_start]).item())
    dg_next_val = float((g_next[-1] - g_next[0]).item())
    g_next_val = float(g_next[-1].item())

    ex_next0 = next_robot_exists[0] if next_robot_exists is not None else None
    _, map_prev_to_next = _batched_min_dist_and_idx(
        r_prev[-1].unsqueeze(0),
        r_next[0].unsqueeze(0),
        ex_next0.unsqueeze(0) if ex_next0 is not None else None,
    )
    map_prev_to_next = map_prev_to_next.squeeze(0)  # (Nr,)

    e_grasp = torch.exp(-d_chunk_min / 0.045) * torch.maximum(
        torch.full_like(d_chunk_min, 1.0 - g_prev_val),
        torch.exp(-slip_norm.squeeze(-1) / 0.03) * (disp_total > 0.012).float(),
    )
    release = ((g_prev_val > 0.75) and ((float((g_prev[-1] - g_prev[0]).item())) > 0.15)) or (g_next_val > 0.85)
    prev_prob = prev_latch["latch_prob"] * (0.15 if release else 0.95)
    refresh = e_grasp > prev_prob

    raw_anchor_off = torch.clamp(x_seq[t_star, ar_ns] - r_prev[t_star, j_star], -0.12, 0.12)
    # anchor_robot_idx in prev_latch already indexes r_prev[0] (closest match from chunk m-2); map forward across r_next[0]
    mapped_old_anc = map_prev_to_next[prev_latch["anchor_robot_idx"].clamp(0, r_prev.shape[1] - 1)]
    mapped_new_anc = map_prev_to_next[j_star.clamp(0, r_prev.shape[1] - 1)]
    next_anchor_idx = torch.where(refresh, mapped_new_anc, mapped_old_anc)
    next_anchor_off = torch.where(refresh.unsqueeze(-1), raw_anchor_off, prev_latch["anchor_offset"])
    latch_prob = torch.maximum(prev_prob, e_grasp)
    next_latch_state = {
        "latch_prob": latch_prob.detach(),
        "anchor_robot_idx": next_anchor_idx.detach(),
        "anchor_offset": next_anchor_off.detach(),
    }

    # 4. Two physical kinematic bases: (0) nearest robot link motion, (1) persistent latch anchor snap-back
    d_next0, j_next0 = _batched_min_dist_and_idx(
        x_seq[-1].unsqueeze(0),
        r_next[0].unsqueeze(0),
        ex_next0.unsqueeze(0) if ex_next0 is not None else None,
    )
    j_next0 = j_next0.squeeze(0)
    rel_next0 = torch.clamp(x_seq[-1] - r_next[0, j_next0], -0.25, 0.25)

    basis0 = r_next[1:, j_next0] - r_next[0:1, j_next0]  # (T_next-1, Ns, 3)
    if next_robot_exists is not None:
        ex_n = next_robot_exists.bool().to(device)
        v_b0 = ex_n[1:, j_next0] & ex_n[0:1, j_next0]
        basis0 = torch.where(v_b0.unsqueeze(-1), basis0, torch.zeros_like(basis0))
    next_link_disp_norm = basis0[-1].norm(dim=-1, keepdim=True)

    anchor_lag = torch.clamp((r_next[0, next_anchor_idx] + next_anchor_off) - x_seq[-1], -0.15, 0.15)
    anchor_lag_norm = anchor_lag.norm(dim=-1, keepdim=True)
    anc_disp = r_next[1:, next_anchor_idx] - r_next[0:1, next_anchor_idx]
    if next_robot_exists is not None:
        v_anc = ex_n[1:, next_anchor_idx] & ex_n[0:1, next_anchor_idx]
        anc_disp = torch.where(v_anc.unsqueeze(-1), anc_disp, torch.zeros_like(anc_disp))
    t_frac = torch.linspace(1.0 / max(1, T_next - 1), 1.0, T_next - 1, device=device).view(-1, 1, 1)
    basis1 = latch_prob.view(1, Ns, 1) * (t_frac * anchor_lag.unsqueeze(0) + anc_disp)
    basis_traj = torch.stack([basis0, basis1], dim=-2)  # (T_next-1, Ns, 2, 3)

    g_prev_end = torch.full((Ns, 1), g_prev_val, dtype=x_seq.dtype, device=device)
    dg_prev = torch.full((Ns, 1), dg_prev_val, dtype=x_seq.dtype, device=device)
    dg_next = torch.full((Ns, 1), dg_next_val, dtype=x_seq.dtype, device=device)
    g_next_end = torch.full((Ns, 1), g_next_val, dtype=x_seq.dtype, device=device)

    desc = torch.cat(
        [
            (d_end / 0.20).unsqueeze(-1),
            (d_chunk_min / 0.20).unsqueeze(-1),
            (d_next_min / 0.20).unsqueeze(-1),
            prox_exp.unsqueeze(-1),
            next_prox_exp.unsqueeze(-1),
            dx_trail / 0.05,
            dr_trail / 0.05,
            slip_norm / 0.05,
            comotion,
            (disp_total / 0.05).unsqueeze(-1),
            motion_ratio.unsqueeze(-1),
            dir_cos.unsqueeze(-1),
            g_prev_end,
            dg_prev,
            dg_next,
            g_next_end,
            latch_prob.unsqueeze(-1),
            rel_next0 / 0.10,
            next_link_disp_norm / 0.05,
            anchor_lag_norm / 0.05,
        ],
        dim=-1,
    )
    assert desc.shape == (Ns, CONTACT_HISTORY_DIM), f"Unexpected contact desc shape {tuple(desc.shape)}"
    return desc.unsqueeze(0), basis_traj.unsqueeze(0), next_latch_state


@torch.no_grad()
def extract_naive_velocity_features(
    prev_pred_world_seq: torch.Tensor,
    trailing_steps: int = 4,
    pred_steps: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed-scale Newtonian `(1, Ns, 11)` descriptor and `(1, 10, Ns, 1, 3)` velocity basis."""
    x_seq = prev_pred_world_seq.float()
    T_prev, Ns, _ = x_seq.shape
    t_start = max(0, T_prev - int(trailing_steps))
    denom = float(max(1, (T_prev - 1) - t_start))

    v1 = x_seq[-1] - x_seq[-2]
    v1_norm = v1.norm(dim=-1, keepdim=True)
    v3 = (x_seq[-1] - x_seq[t_start]) / denom
    v3_norm = v3.norm(dim=-1, keepdim=True)
    d_total = x_seq[-1] - x_seq[0]

    desc = torch.cat(
        [v1 / 0.02, v1_norm / 0.02, v3 / 0.02, v3_norm / 0.02, d_total / 0.05],
        dim=-1,
    )
    assert desc.shape == (Ns, NAIVE_VELOCITY_DIM), f"Unexpected velocity desc shape {tuple(desc.shape)}"

    steps = torch.arange(1, pred_steps + 1, dtype=x_seq.dtype, device=x_seq.device).view(pred_steps, 1, 1, 1)
    basis_traj = steps * v3.view(1, Ns, 1, 3)  # (pred_steps, Ns, 1, 3)
    return desc.unsqueeze(0), basis_traj.unsqueeze(0)


class BoundaryStateAdapter(nn.Module):
    """adaLN-Zero / ControlNet zero-linear boundary adapter on frozen PointWorld backbone."""

    def __init__(self, desc_dim: int, num_bases: int = 2, hidden_dim: int = 128, pred_steps: int = 10):
        super().__init__()
        self.desc_dim = int(desc_dim)
        self.num_bases = int(num_bases)
        self.hidden_dim = int(hidden_dim)
        self.pred_steps = int(pred_steps)

        self.mlp_in_stem = nn.Sequential(
            nn.Linear(self.desc_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.mlp_in_zero_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        nn.init.zeros_(self.mlp_in_zero_proj.weight)
        nn.init.zeros_(self.mlp_in_zero_proj.bias)

        self.mlp_post = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.gate_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

        self.kin_head = nn.Linear(self.hidden_dim, self.num_bases)
        nn.init.zeros_(self.kin_head.weight)
        nn.init.zeros_(self.kin_head.bias)

        self.res_head = nn.Linear(self.hidden_dim, 3 * self.pred_steps)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def encode_input(self, desc: torch.Tensor, base_enc_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(tilde_enc, h_desc)` with exact identity at initialization."""
        h_desc = self.mlp_in_stem(desc.float())
        tilde_enc = base_enc_feat.float() + self.mlp_in_zero_proj(h_desc)
        return tilde_enc, h_desc

    def modulate_output(
        self,
        padded_scene_feat: torch.Tensor,
        h_desc: torch.Tensor,
        base_pred_rel: torch.Tensor,
        basis_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Modulate frozen single-chunk displacements via static suppression and kinematic basis."""
        B, Ns, _ = padded_scene_feat.shape
        z = self.mlp_post(torch.cat([padded_scene_feat.float(), h_desc], dim=-1))

        # Initial s_keep = 1.0 strictly interior to (0.0, 1.2) -> full non-zero step-0 gradient
        s_keep = torch.clamp(1.0 + self.gate_head(z), 0.0, 1.2).unsqueeze(1)  # (B, 1, Ns, 1)
        w_kin = torch.tanh(self.kin_head(z)).view(B, 1, Ns, self.num_bases, 1)
        kin_term = (w_kin * basis_traj.float()).sum(dim=-2)  # (B, pred_steps, Ns, 3)
        res = self.res_head(z).view(B, Ns, self.pred_steps, 3).permute(0, 2, 1, 3)

        base_rel = base_pred_rel[:, 1:].float()
        delta_final = s_keep * base_rel + kin_term + res
        return delta_final, {"s_keep": s_keep, "w_kin": w_kin}

    def forward(
        self,
        desc: torch.Tensor,
        base_enc_feat: torch.Tensor,
        padded_scene_feat: torch.Tensor,
        base_pred_rel: torch.Tensor,
        basis_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        tilde_enc, h_desc = self.encode_input(desc, base_enc_feat)
        delta_final, aux = self.modulate_output(padded_scene_feat, h_desc, base_pred_rel, basis_traj)
        return tilde_enc, delta_final, aux


class DynamicsFeatureHook:
    """Non-invasive forward pre-hook capturing `padded_scene_feat` before `dynamics_head`."""

    def __init__(self, model: nn.Module):
        self.dynamics_head = model.dynamics_predictor.dynamics_head
        self._handle = None
        self.last_feat: torch.Tensor | None = None

    def _hook(self, _module, inputs):
        self.last_feat = inputs[0]

    def __enter__(self) -> "DynamicsFeatureHook":
        self._handle = self.dynamics_head.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


def _rotate_xy_tensor(tensor: torch.Tensor, cos_a: float, sin_a: float) -> torch.Tensor:
    out = tensor.clone()
    x = tensor[..., 0]
    y = tensor[..., 1]
    out[..., 0] = cos_a * x - sin_a * y
    out[..., 1] = sin_a * x + cos_a * y
    return out


def _rotate_quat_z(quat_xyzw: torch.Tensor, angle_rad: float) -> torch.Tensor:
    """Left-multiply quaternion `(..., 4)` `[qx, qy, qz, qw]` by `R_z(angle_rad)`."""
    half = 0.5 * float(angle_rad)
    cz = math.cos(half)
    sz = math.sin(half)
    qx, qy, qz, qw = quat_xyzw.unbind(dim=-1)
    return torch.stack(
        [
            cz * qx - sz * qy,
            sz * qx + cz * qy,
            cz * qz + sz * qw,
            cz * qw - sz * qz,
        ],
        dim=-1,
    )


def rotate_chunk_batch_z(batch: dict, angle_rad: float) -> dict:
    """Apply exact world-frame Z-rotation to robot kinematics, EE pose, and chunk shift."""
    if abs(angle_rad) < 1e-8:
        return batch
    cos_a = float(torch.cos(torch.tensor(angle_rad)).item())
    sin_a = float(torch.sin(torch.tensor(angle_rad)).item())
    out = dict(batch)
    out["robot_flows"] = _rotate_xy_tensor(batch["robot_flows"], cos_a, sin_a)
    out["__shift_amount__"] = _rotate_xy_tensor(batch["__shift_amount__"], cos_a, sin_a)
    if "right_gripper_pose" in batch:
        gp = batch["right_gripper_pose"].clone()
        gp[..., :3] = _rotate_xy_tensor(gp[..., :3], cos_a, sin_a)
        gp[..., 3:7] = _rotate_quat_z(gp[..., 3:7], angle_rad)
        out["right_gripper_pose"] = gp
    rf = batch["robot_features"].clone()
    rf[..., 0:3] = _rotate_xy_tensor(rf[..., 0:3], cos_a, sin_a)
    rf[..., 6:9] = _rotate_xy_tensor(rf[..., 6:9], cos_a, sin_a)
    rf[..., 10:13] = _rotate_xy_tensor(rf[..., 10:13], cos_a, sin_a)
    rf[..., 13:16] = _rotate_xy_tensor(rf[..., 13:16], cos_a, sin_a)
    out["robot_features"] = rf
    return out


def rotate_world_vectors_z(tensor: torch.Tensor, angle_rad: float) -> torch.Tensor:
    """Rotate 3D world positions or unit normals `(..., 3)` around the Z axis."""
    if abs(angle_rad) < 1e-8:
        return tensor
    cos_a = float(torch.cos(torch.tensor(angle_rad)).item())
    sin_a = float(torch.sin(torch.tensor(angle_rad)).item())
    return _rotate_xy_tensor(tensor, cos_a, sin_a)


def rollout_chunk_stageB(
    model: nn.Module,
    adapter: BoundaryStateAdapter | None,
    mode: str,
    base_in0: dict,
    dino_feat0: torch.Tensor,
    knn_idx: torch.Tensor,
    prev_batch: dict,
    next_batch: dict,
    prev_pred_world_seq: torch.Tensor,
    carried_normals: torch.Tensor,
    latch_state: dict[str, torch.Tensor] | None = None,
    trailing_steps: int = 4,
    comotion_tau_m: float = 0.02,
    latch_radius_m: float = 0.04,
    use_bf16: bool = True,
    require_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None, dict[str, torch.Tensor]]:
    """Shared train/eval single-chunk transition for Stage B adapters and baselines."""
    use_svd = mode in ("svd_normals_only", "svd_normals_plus_contact_history")
    r_prev_w = uncenter_to_world(prev_batch["robot_flows"][0], prev_batch["__shift_amount__"][0])
    if use_svd:
        d_prev, _ = _batched_min_dist_and_idx(
            prev_pred_world_seq.detach(), r_prev_w, prev_batch["robot_exists"][0]
        )
        corridor = d_prev.min(dim=0).values < 0.12
        next_normals = transport_normals_kabsch_svd(
            prev_pred_world_seq[0],
            prev_pred_world_seq[-1],
            carried_normals,
            knn_idx,
            active_disp_thresh_m=0.025,
            max_rmse_m=0.010,
            robot_corridor_mask=corridor,
        )
    else:
        next_normals = carried_normals

    world_start = torch.nan_to_num(prev_pred_world_seq[-1].detach(), nan=0.0).clamp(-3.0, 3.0)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast("cuda", enabled=False)
    )

    next_latch = latch_state
    with torch.no_grad(), amp_ctx:
        in_m, base_enc_m, _ = build_advected_chunk_inputs(
            model,
            base_in0,
            dino_feat0,
            world_start,
            next_batch,
            carried_normals=next_normals,
        )

        desc, basis_traj = None, None
        if adapter is not None:
            if mode == "naive_newton_velocity_v10":
                desc, basis_traj = extract_naive_velocity_features(
                    prev_pred_world_seq.detach(), trailing_steps=trailing_steps
                )
            elif mode in ("contact_history_only", "svd_normals_plus_contact_history"):
                r_next_w = uncenter_to_world(
                    next_batch["robot_flows"][0], next_batch["__shift_amount__"][0]
                )
                g_prev = prev_batch["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE]
                g_next = next_batch["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE]
                desc, basis_traj, next_latch = extract_contact_history_features(
                    prev_pred_world_seq.detach(),
                    r_prev_w,
                    prev_batch["robot_exists"][0],
                    g_prev,
                    r_next_w,
                    next_batch["robot_exists"][0],
                    g_next,
                    latch_state=latch_state,
                    trailing_steps=trailing_steps,
                    comotion_tau_m=comotion_tau_m,
                    latch_radius_m=latch_radius_m,
                )
            else:
                raise ValueError(f"Adapter passed for baseline mode '{mode}'")

    grad_ctx = torch.enable_grad() if require_grad else torch.no_grad()
    aux: dict[str, torch.Tensor] = {}
    with grad_ctx:
        if adapter is not None:
            tilde_enc, h_desc = adapter.encode_input(desc, base_enc_m)
        else:
            tilde_enc = base_enc_m

        with DynamicsFeatureHook(model) as hook, amp_ctx:
            out_m = model(in_m, training=False, encoded_scene_feat0=tilde_enc)
            padded_scene_feat = hook.last_feat
            assert padded_scene_feat is not None, "Failed to capture padded_scene_feat via pre-hook"

        base_rel = out_m["scene_relative"]
        if adapter is not None:
            delta_final, aux = adapter.modulate_output(padded_scene_feat, h_desc, base_rel, basis_traj)
        else:
            delta_final = base_rel[:, 1:].float()
        delta_final = torch.clamp(delta_final, -0.75, 0.75)

        pred_world_seq = torch.cat(
            [world_start.unsqueeze(0), world_start.unsqueeze(0) + delta_final[0]], dim=0
        )
    return pred_world_seq, next_normals, next_latch, aux
