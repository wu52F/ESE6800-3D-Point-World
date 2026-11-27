"""Stage C-v2: Persistent Non-Collapsible Object-Slot SE(3) & Canonical Gripper Action Cross-Attention."""

from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.contact_kinematic_adapter import (
    CONTACT_HISTORY_DIM,
    _batched_min_dist_and_idx,
    extract_contact_history_features,
    init_contact_latch_state,
    transport_normals_kabsch_svd,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_DIST2ROBOT_SLICE,
    SCENE_FEAT_GRIPPER_SLICE,
    SCENE_FEAT_NORMAL_SLICE,
    SCENE_FEAT_RGB_SLICE,
    build_advected_chunk_inputs,
    uncenter_to_world,
)
from experiment.recurrent_rollout import (
    SingleChunkControlAdapter,
    _forward_ptv3_with_latent,
    encode_from_cached_dino,
)


def quat_xyzw_to_rotmat(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert `[qx, qy, qz, qw]` quaternions `(..., 4)` to `(..., 3, 3)` $SO(3)$ matrices."""
    q = F.normalize(quat_xyzw.float(), dim=-1, eps=1e-8)
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def rodrigues_so3(omega: torch.Tensor) -> torch.Tensor:
    """Map axis-angle twist `omega (..., 3)` smoothly to `(..., 3, 3)` $SO(3)$ rotation matrices."""
    w = omega.float()
    wx, wy, wz = w.unbind(dim=-1)
    zeros = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([zeros, -wz, wy], dim=-1),
            torch.stack([wz, zeros, -wx], dim=-1),
            torch.stack([-wy, wx, zeros], dim=-1),
        ],
        dim=-2,
    )
    theta = torch.linalg.vector_norm(w, dim=-1, keepdim=True).unsqueeze(-1)
    theta2 = theta * theta
    small = theta < 1e-4
    safe_t = torch.where(small, torch.ones_like(theta), theta)
    c1 = torch.sin(safe_t) / safe_t
    c2 = (1.0 - torch.cos(safe_t)) / (safe_t * safe_t)
    c1_taylor = 1.0 - theta2 / 6.0
    c2_taylor = 0.5 - theta2 / 24.0
    eye = torch.eye(3, dtype=torch.float32, device=w.device).view(*([1] * (w.ndim - 1)), 3, 3)
    return eye + torch.where(small, c1_taylor, c1) * K + torch.where(small, c2_taylor, c2) * (K @ K)


@torch.no_grad()
def extract_world_ee_se3(
    batch: dict[str, Any], device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract world `(p_ee, R_ee, g_open)` and canonical start-gripper-frame `ee_tokens_body (T, 22)`."""
    dev = batch["robot_flows"].device if device is None else device
    shift = batch["__shift_amount__"][0].float().to(dev)
    T = int(batch["robot_flows"].shape[1])

    if "right_gripper_pose" in batch:
        gp = batch["right_gripper_pose"][0].float().to(dev)
        p_ee = gp[:T, :3] - shift.unsqueeze(0)
        R_ee = quat_xyzw_to_rotmat(gp[:T, 3:7])
    else:
        r_w = uncenter_to_world(batch["robot_flows"][0].to(dev), shift)
        p_ee = r_w[:, -32:].mean(dim=1)
        R_ee = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 3, 3).clone()

    if "right_gripper_open" in batch:
        g_open = batch["right_gripper_open"][0].float().to(dev).reshape(T, 1)
    else:
        g_open = batch["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE].float().to(dev).reshape(T, 1)

    R0 = R_ee[0]
    R0_T = R0.transpose(-2, -1)
    dp_cum_body = ((p_ee - p_ee[0:1]) @ R0) / 0.15
    dp_step_body = torch.zeros_like(p_ee)
    if T > 1:
        dp_step_body[1:] = ((p_ee[1:] - p_ee[:-1]) @ R0) / 0.05

    R_body = torch.bmm(R0_T.unsqueeze(0).expand(T, -1, -1), R_ee)
    rot6_body = R_body[:, :, :2].reshape(T, 6)

    step_omega_body = torch.zeros_like(p_ee)
    if T > 1:
        R_step = torch.bmm(R_body[1:], R_body[:-1].transpose(-2, -1))
        skew = 0.5 * (R_step - R_step.transpose(-2, -1))
        step_omega_body[1:] = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], dim=-1) * 5.0

    ee_speed = dp_step_body.norm(dim=-1, keepdim=True)
    ee_dist_from_0 = dp_cum_body.norm(dim=-1, keepdim=True)

    dg_step = torch.zeros_like(g_open)
    if T > 1:
        dg_step[1:] = g_open[1:] - g_open[:-1]
    closed_flag = (g_open < 0.5).float()
    t_norm = torch.linspace(0.0, 1.0, T, device=dev, dtype=torch.float32).unsqueeze(-1)
    t_sin = torch.sin(math.pi * t_norm)
    t_cos = torch.cos(math.pi * t_norm)

    ee_tokens_body = torch.cat(
        [
            dp_cum_body,
            dp_step_body,
            rot6_body,
            step_omega_body,
            ee_speed,
            ee_dist_from_0,
            g_open,
            dg_step,
            closed_flag,
            t_sin,
            t_cos,
        ],
        dim=-1,
    )
    return p_ee, R_ee, g_open, ee_tokens_body


def compute_ee_rigid_transport(
    x_world_start: torch.Tensor, p_ee: torch.Tensor, R_ee: torch.Tensor
) -> torch.Tensor:
    """Exact $SE(3)$ rigid-body displacement `(T-1, Ns, 3)` driven by end-effector pose trajectory."""
    pts = x_world_start.float()
    T = p_ee.shape[0]
    R_rel = torch.bmm(R_ee[1:], R_ee[0].transpose(-2, -1).unsqueeze(0).expand(T - 1, -1, -1))
    eye = torch.eye(3, dtype=torch.float32, device=pts.device).unsqueeze(0)
    arm = pts - p_ee[0:1]
    rot_part = torch.einsum("tab,nb->tna", R_rel - eye, arm)
    trans_part = (p_ee[1:] - p_ee[0:1]).unsqueeze(1)
    return rot_part + trans_part


@torch.no_grad()
def build_static_edge_features(
    w0: torch.Tensor,
    dino0_norm: torch.Tensor,
    rgb0: torch.Tensor,
    normals0: torch.Tensor,
    knn_idx: torch.Tensor,
) -> torch.Tensor:
    """Build `(Ns, k, 4)` $SO(3)$-invariant 3D-distance + DINO + color + normal implicit-mesh edge features."""
    dist_scaled = torch.linalg.vector_norm(w0[knn_idx] - w0.unsqueeze(1), dim=-1, keepdim=True).float() / 0.04
    dino_sim = (dino0_norm.unsqueeze(1) * dino0_norm[knn_idx]).sum(dim=-1, keepdim=True)
    rgb_diff = torch.linalg.vector_norm(rgb0.unsqueeze(1) - rgb0[knn_idx], dim=-1, keepdim=True)
    norm_dot = (normals0.unsqueeze(1) * normals0[knn_idx]).sum(dim=-1, keepdim=True)
    return torch.cat([dist_scaled, dino_sim, rgb_diff, norm_dot], dim=-1)


@torch.no_grad()
def salience_fps_indices(
    points: torch.Tensor,
    dino_norm: torch.Tensor,
    salience: torch.Tensor,
    num_slots: int = 32,
    pool_size: int = 2560,
) -> torch.Tensor:
    """Deterministic FPS over salient points in `[points / 0.06, dino_norm * 0.5]` space."""
    ns = points.shape[0]
    device = points.device
    if ns == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    if ns <= num_slots:
        return torch.arange(num_slots, device=device) % ns

    sal_f = salience.float()
    sal_max = float(sal_f.max().item())
    n_sal = int((sal_f > max(1e-6, 0.15 * sal_max)).sum().item())
    m = min(int(pool_size), max(int(num_slots), n_sal), ns)
    pool = torch.topk(sal_f, k=m, sorted=True).indices
    joint = torch.cat([points[pool].float() / 0.06, dino_norm[pool].float() * 0.5], dim=-1)

    sel = torch.empty(num_slots, dtype=torch.long, device=device)
    cur = 0
    sel[0] = pool[cur]
    min_d = torch.linalg.vector_norm(joint - joint[cur : cur + 1], dim=-1)
    for i in range(1, num_slots):
        cur = int(torch.argmax(min_d).item())
        sel[i] = pool[cur]
        d_new = torch.linalg.vector_norm(joint - joint[cur : cur + 1], dim=-1)
        min_d = torch.minimum(min_d, d_new)
    return sel


class ImplicitMeshGraph(nn.Module):
    """DINO-3D cleavage-prior implicit-mesh graph for inter-chunk contact latch diffusion."""

    def __init__(self, edge_dim: int = 4):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.edge_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.edge_mlp[-1].bias)

    def predict_edges(self, edge_feat0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ef = edge_feat0.float()
        dist_scaled = ef[..., 0]
        dino_sim = ef[..., 1]
        prior = 4.0 * (dino_sim - 0.72) - (dist_scaled ** 2)
        logits = prior + self.edge_mlp(ef).squeeze(-1)
        return logits, torch.sigmoid(logits)

    @staticmethod
    def propagate_contact_latch(
        latch_prob: torch.Tensor,
        knn_idx: torch.Tensor,
        edge_aff: torch.Tensor,
        steps: int = 3,
        decay: float = 0.88,
    ) -> torch.Tensor:
        cur = latch_prob.float()
        if cur.numel() == 0 or knn_idx.numel() == 0:
            return cur
        for _ in range(steps):
            nbr_max = (edge_aff * cur[knn_idx]).max(dim=-1).values
            cur = torch.maximum(cur, decay * nbr_max)
        return cur


class _ActionCrossSelfBlock(nn.Module):
    """Pre-LN Multi-Head EE Action Cross-Attention + DINO-Biased Slot Self-Attention + FFN."""

    def __init__(self, dim: int = 96, num_heads: int = 4):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        self.norm_cross_q = nn.LayerNorm(self.dim)
        self.norm_cross_kv = nn.LayerNorm(self.dim)
        self.cross_q = nn.Linear(self.dim, self.dim)
        self.cross_kv = nn.Linear(self.dim, self.dim * 2)
        self.cross_out = nn.Linear(self.dim, self.dim)

        self.norm_self = nn.LayerNorm(self.dim)
        self.self_qkv = nn.Linear(self.dim, self.dim * 3)
        self.self_out = nn.Linear(self.dim, self.dim)
        self.dino_bias_scale = nn.Parameter(torch.tensor(0.5))

        self.norm_ffn = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.SiLU(),
            nn.Linear(self.dim * 2, self.dim),
        )

    def forward(
        self, slots: torch.Tensor, ee_tokens: torch.Tensor, dino_sim_slots: torch.Tensor
    ) -> torch.Tensor:
        K, D = slots.shape
        T = ee_tokens.shape[0]
        H, Dh = self.num_heads, self.head_dim

        q_in = self.norm_cross_q(slots)
        kv_in = self.norm_cross_kv(ee_tokens)
        q = self.cross_q(q_in).view(1, K, H, Dh).transpose(1, 2)
        k, v = self.cross_kv(kv_in).chunk(2, dim=-1)
        k = k.view(1, T, H, Dh).transpose(1, 2)
        v = v.view(1, T, H, Dh).transpose(1, 2)
        cross = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(K, D)
        x = slots + self.cross_out(cross)

        s_in = self.norm_self(x)
        sq, sk, sv = self.self_qkv(s_in).chunk(3, dim=-1)
        sq = sq.view(1, K, H, Dh).transpose(1, 2)
        sk = sk.view(1, K, H, Dh).transpose(1, 2)
        sv = sv.view(1, K, H, Dh).transpose(1, 2)
        attn_bias = (self.dino_bias_scale * dino_sim_slots).view(1, 1, K, K).expand(1, H, K, K)
        sa = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=attn_bias).transpose(1, 2).reshape(K, D)
        x = x + self.self_out(sa)

        x = x + self.ffn(self.norm_ffn(x))
        return x


class ObjectSlotSE3RolloutModule(nn.Module):
    """Deterministic Persistent Object-Slot SE(3), Per-Point Foreground Gate & EE Cross-Attn."""

    def __init__(
        self,
        dim: int = 128,
        slot_dim: int = 96,
        num_slots: int = 32,
        contact_dim: int = CONTACT_HISTORY_DIM,
        num_bases: int = 3,
        pred_steps: int = 10,
        gate_bias_init: float = -3.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.slot_dim = int(slot_dim)
        self.num_slots = int(num_slots)
        self.contact_dim = int(contact_dim)
        self.num_bases = int(num_bases)
        self.pred_steps = int(pred_steps)

        # 1. Implicit-mesh contact diffusion graph
        self.mesh_graph = ImplicitMeshGraph(edge_dim=4)

        # 2. Inter-chunk contact + slot + PTv3 latent boundary fusion (Chunk m >= 1)
        self.contact_mlp = nn.Sequential(
            nn.Linear(self.contact_dim + 1, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
        )
        self.lat_norm_proj = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
        )
        self.slot_pt_proj = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.dim),
        )
        with torch.no_grad():
            nn.init.normal_(self.lat_norm_proj[1].weight, std=0.02)
            self.lat_norm_proj[1].bias.zero_()
            nn.init.normal_(self.slot_pt_proj[1].weight, std=0.02)
            self.slot_pt_proj[1].bias.zero_()

        self.W_r = nn.Linear(self.dim * 3, self.dim)
        self.W_h = nn.Linear(self.dim * 3, self.dim)
        self.W_z = nn.Linear(self.dim * 3, self.dim)
        with torch.no_grad():
            nn.init.normal_(self.W_h.weight, std=0.02)
            self.W_h.bias.zero_()
            nn.init.normal_(self.W_z.weight, std=0.02)
            nn.init.constant_(self.W_z.bias, float(gate_bias_init))

        # 3. Canonical SE(3)-equivariant Slot-GRU + EE Action Cross-Attention
        self.slot_init_proj = nn.Sequential(
            nn.LayerNorm(self.dim * 2),
            nn.Linear(self.dim * 2, self.slot_dim),
            nn.SiLU(),
        )
        self.slot_obs_mlp = nn.Sequential(
            nn.LayerNorm(self.dim * 2 + 12),
            nn.Linear(self.dim * 2 + 12, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
            nn.SiLU(),
        )
        self.slot_gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        self.ee_token_mlp = nn.Sequential(
            nn.Linear(22, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.slot_block = _ActionCrossSelfBlock(self.slot_dim, num_heads=4)

        # Zero-initialized body-frame Piecewise-SE(3) LBS + EE rigid transport heads
        self.slot_omega_head = nn.Linear(self.slot_dim, 3 * self.pred_steps)
        self.slot_vel_head = nn.Linear(self.slot_dim, 3 * self.pred_steps)
        self.slot_ee_gamma_head = nn.Linear(self.slot_dim, 1)

        # 4. Fine point modulation + 3-basis kinematic synthesis + per-point foreground slot gate
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(self.dim * 2 + self.slot_dim),
            nn.Linear(self.dim * 2 + self.slot_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
        )
        self.slot_gate_head = nn.Linear(self.dim + 4, 1)
        self.gate_head = nn.Linear(self.dim, 1)
        self.kin_head = nn.Linear(self.dim, self.num_bases)
        self.res_head = nn.Linear(self.dim, 3 * self.pred_steps)

        for zero_head in (
            self.slot_omega_head,
            self.slot_vel_head,
            self.slot_ee_gamma_head,
            self.slot_gate_head,
            self.gate_head,
            self.kin_head,
            self.res_head,
        ):
            nn.init.zeros_(zero_head.weight)
            nn.init.zeros_(zero_head.bias)

    def init_persistent_slots(
        self,
        w0_start: torch.Tensor,
        dino0_norm: torch.Tensor,
        rgb0: torch.Tensor,
        normals0: torch.Tensor,
        d2r0_min: torch.Tensor,
        chunk0_disp_mag: torch.Tensor,
        h_lat0: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Anchor non-collapsible fixed t=0 superpoint slots once after Chunk 0."""
        ws = w0_start.float()
        dn = dino0_norm.float()
        rgb = rgb0.float()
        nrm = normals0.float()

        with torch.no_grad():
            z_med = ws[:, 2].median()
            table_mask = (nrm[:, 2].abs() > 0.88) & (ws[:, 2] <= z_med)
            dino_table = F.normalize(
                dn[table_mask].mean(dim=0, keepdim=True) if table_mask.any() else dn.mean(dim=0, keepdim=True),
                dim=-1,
                eps=1e-6,
            )
            obj_ness = (1.0 - (dn @ dino_table.T).squeeze(-1)).clamp(0.0, 1.5)
            sal0 = torch.tanh(chunk0_disp_mag.float().detach() / 0.015) + 0.65 * torch.exp(
                -d2r0_min.float().detach() / 0.25
            ) * (0.35 + obj_ness)

            anc_idx = salience_fps_indices(ws, dn, sal0, num_slots=self.num_slots, pool_size=2560)
            K = anc_idx.shape[0]

            sp_d2 = ((ws.unsqueeze(1) - ws[anc_idx].unsqueeze(0)) / 0.075).pow(2).sum(dim=-1)
            d_sim = (dn @ dn[anc_idx].T) / 0.05
            n_sim = 1.5 * (nrm @ nrm[anc_idx].T)
            c_diff = 1.5 * torch.cdist(rgb, rgb[anc_idx])
            slot_logits = -sp_d2 + d_sim + n_sim - c_diff

            k_top = min(3, K)
            top_v, top_i = torch.topk(slot_logits, k=k_top, dim=-1)
            d_anc_min = torch.cdist(ws, ws[anc_idx]).min(dim=-1).values
            eta_ws = (
                torch.sigmoid((0.22 - d_anc_min) / 0.035)
                * torch.sigmoid((0.45 - d2r0_min.float().detach()) / 0.05)
            ).unsqueeze(-1)
            w_top = eta_ws * F.softmax(top_v, dim=-1)
            A0 = torch.zeros_like(slot_logits).scatter_(1, top_i, w_top)

            act_w = (0.05 + sal0).unsqueeze(-1)
            W_mass = A0 * act_w
            W0 = W_mass / W_mass.sum(dim=0, keepdim=True).clamp(min=1e-5)
            d_k0 = F.normalize(W0.T @ dn, dim=-1, eps=1e-6)
            dino_sim_slots = d_k0 @ d_k0.T

        h_lat_det = F.layer_norm(h_lat0[0].detach().float(), (self.dim,))
        aff_in = torch.cat([dn, h_lat_det], dim=-1)  # (Ns, 256)
        s_slot0 = self.slot_init_proj(W0.T @ aff_in)

        slot_ctx = {
            "A0": A0,
            "W0": W0,
            "top_i": top_i,
            "w_top": w_top,
            "dino_sim_slots": dino_sim_slots.detach(),
        }
        return slot_ctx, s_slot0

    def predict_chunk0(
        self, h_lat0: torch.Tensor, base_pred_rel0: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Pristine Chunk-0 head (preserves t=0 camera calibration without slot/contact noise)."""
        Ns = h_lat0.shape[1]
        device = h_lat0.device
        h0 = h_lat0[0].float()
        z0 = self.post_mlp(
            torch.cat(
                [
                    h0,
                    torch.zeros_like(h0),
                    torch.zeros((Ns, self.slot_dim), dtype=torch.float32, device=device),
                ],
                dim=-1,
            )
        )
        s_keep0 = torch.clamp(1.0 + self.gate_head(z0), 0.0, 1.3)
        res0 = self.res_head(z0).view(Ns, self.pred_steps, 3).permute(1, 0, 2)
        delta0 = s_keep0.unsqueeze(0) * base_pred_rel0[0, 1:].float() + res0
        return delta0, float(s_keep0.detach().mean().item())

    def fuse_boundary(
        self,
        base_enc_feat: torch.Tensor,
        prev_latent_feat: torch.Tensor,
        prev_s_slot: torch.Tensor,
        A0: torch.Tensor,
        contact_desc: torch.Tensor,
        diffused_latch: torch.Tensor,
        use_slot_xattn: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inject live PTv3 latent, persistent object-slot state, and diffused contact into Chunk m>=1."""
        desc_in = torch.cat([contact_desc.float(), diffused_latch.view(1, -1, 1)], dim=-1)
        h_c = self.contact_mlp(desc_in)
        if use_slot_xattn:
            h_slot = self.slot_pt_proj((A0 @ prev_s_slot).unsqueeze(0))
            h_ctx = h_c + h_slot
        else:
            h_ctx = h_c

        h_lat = self.lat_norm_proj(prev_latent_feat.float())
        cat_in = torch.cat([base_enc_feat.float(), h_lat, h_ctx], dim=-1)
        r_gate = torch.sigmoid(self.W_r(cat_in))
        cand = torch.tanh(self.W_h(torch.cat([base_enc_feat.float(), r_gate * h_lat, h_ctx], dim=-1)))
        z_gate = torch.sigmoid(self.W_z(cat_in))
        tilde_enc = base_enc_feat.float() + z_gate * (r_gate * h_lat + cand)
        return tilde_enc, h_c, z_gate

    def predict_chunk_m(
        self,
        padded_scene_feat: torch.Tensor,
        h_c: torch.Tensor,
        slot_ctx: dict[str, torch.Tensor],
        prev_s_slot: torch.Tensor,
        x_start: torch.Tensor,
        base_pred_rel: torch.Tensor,
        basis_traj: torch.Tensor,
        p_ee: torch.Tensor,
        R_ee: torch.Tensor,
        g_open: torch.Tensor,
        ee_tokens_body: torch.Tensor,
        diffused_latch: torch.Tensor,
        anchor_lag_norm: torch.Tensor,
        prev_chunk_disp_norm: torch.Tensor,
        d2r_chunk_min: torch.Tensor,
        use_slot_xattn: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Run canonical gripper-frame Slot-GRU, EE Action Cross-Attn, LBS SE(3), and per-point foreground gate."""
        A0 = slot_ctx["A0"]
        W0 = slot_ctx["W0"]
        top_i = slot_ctx["top_i"]
        w_top = slot_ctx["w_top"]
        dino_sim_slots = slot_ctx["dino_sim_slots"]

        Ns, K = A0.shape
        device = x_start.device
        xs = x_start.float()
        R0 = R_ee[0].float()

        # 1. Advect persistent slot centroids cleanly and construct SE(3)-invariant gripper-slot descriptors
        c_k = W0.T @ xs
        ee_dist_k = torch.cdist(c_k, p_ee.float()).min(dim=1).values
        slot_latch = W0.T @ diffused_latch.float().view(Ns, 1)
        slot_lag = W0.T @ (anchor_lag_norm.float().view(Ns, 1) / 0.05)
        slot_prev_disp = W0.T @ (prev_chunk_disp_norm.float().view(Ns, 1) / 0.05)

        c_rel_body = ((c_k - p_ee[0:1].float()) @ R0) / 0.15
        ee_disp_body = (((p_ee[-1] - p_ee[0]).float().view(1, 3) @ R0) / 0.15).expand(K, -1)
        g_end = g_open[-1].float().view(1, 1).expand(K, 1)

        rel_ee_inv = torch.cat(
            [
                c_rel_body,
                ee_disp_body,
                (ee_dist_k / 0.15).unsqueeze(-1),
                torch.exp(-ee_dist_k / 0.05).unsqueeze(-1),
                slot_latch,
                slot_lag,
                slot_prev_disp,
                g_end,
            ],
            dim=-1,
        )  # (K, 12), 100% invariant to world SE(3)

        slot_lat_in = W0.T @ padded_scene_feat[0].float()
        slot_c_in = W0.T @ h_c[0].float()
        u_m = self.slot_obs_mlp(torch.cat([slot_lat_in, slot_c_in, rel_ee_inv], dim=-1))
        s_gru = self.slot_gru(u_m, prev_s_slot)

        ee_tokens = self.ee_token_mlp(ee_tokens_body.float())
        s_slot = self.slot_block(s_gru, ee_tokens, dino_sim_slots)

        # 2. Body-frame Piecewise-SE(3) LBS + Exact EE SE(3) Rigid Transport rotated to world via R0
        delta_ee_pt = compute_ee_rigid_transport(xs, p_ee, R_ee)  # (T-1, Ns, 3)
        k_top = top_i.shape[1]

        if use_slot_xattn:
            omega_body = 0.35 * torch.tanh(self.slot_omega_head(s_slot)).view(K, self.pred_steps, 3)
            v_body = 0.25 * torch.tanh(self.slot_vel_head(s_slot)).view(K, self.pred_steps, 3)
            omega_world = torch.einsum("ab,ktb->kta", R0, omega_body)
            v_world = torch.einsum("ab,ktb->kta", R0, v_body)
            gamma_k = 0.85 * torch.tanh(self.slot_ee_gamma_head(s_slot)).view(K, 1)

            R_k = rodrigues_so3(omega_world)
            eye3 = torch.eye(3, dtype=torch.float32, device=device).view(1, 1, 1, 3, 3)

            arm_sub = xs.unsqueeze(1) - c_k[top_i]  # (Ns, k_top, 3)
            R_sub = R_k[top_i].permute(2, 0, 1, 3, 4)  # (T-1, Ns, k_top, 3, 3)
            v_sub = v_world[top_i].permute(2, 0, 1, 3)  # (T-1, Ns, k_top, 3)
            rot_disp = torch.einsum("tnkab,nkb->tnka", R_sub - eye3, arm_sub) + v_sub
            delta_lbs_raw = (w_top.view(1, Ns, k_top, 1) * rot_disp).sum(dim=2) + (A0 @ gamma_k).view(1, Ns, 1) * delta_ee_pt

            slot_ee_disp = torch.einsum("nk,tnx->ktx", W0, delta_ee_pt)
            slot_pred_disp = v_world + gamma_k.unsqueeze(1) * slot_ee_disp
            pt_slot_feat = A0 @ s_slot
        else:
            omega_world = torch.zeros((K, self.pred_steps, 3), dtype=torch.float32, device=device)
            v_world = torch.zeros((K, self.pred_steps, 3), dtype=torch.float32, device=device)
            gamma_k = torch.zeros((K, 1), dtype=torch.float32, device=device)
            delta_lbs_raw = torch.zeros_like(delta_ee_pt)
            slot_pred_disp = torch.zeros((K, self.pred_steps, 3), dtype=torch.float32, device=device)
            pt_slot_feat = torch.zeros((Ns, self.slot_dim), dtype=torch.float32, device=device)

        # 3. 3-Basis kinematic modulation + per-point SO(3)-invariant foreground slot gate
        latch_ee_basis = diffused_latch.view(1, Ns, 1, 1) * delta_ee_pt.unsqueeze(-2)
        basis3 = torch.cat([basis_traj[0].float(), latch_ee_basis], dim=-2)  # (T-1, Ns, 3, 3)

        z_pt = self.post_mlp(torch.cat([padded_scene_feat[0].float(), h_c[0].float(), pt_slot_feat], dim=-1))
        gate_in = torch.cat(
            [
                z_pt,
                diffused_latch.float().view(Ns, 1),
                base_pred_rel[0, -1].float().norm(dim=-1, keepdim=True) / 0.03,
                prev_chunk_disp_norm.float().view(Ns, 1) / 0.03,
                d2r_chunk_min.float().view(Ns, 1) / 0.15,
            ],
            dim=-1,
        )
        if use_slot_xattn:
            g_slot = torch.sigmoid(self.slot_gate_head(gate_in))  # starts at 0.50 on Step 0!
            delta_lbs = g_slot.unsqueeze(0) * delta_lbs_raw
        else:
            g_slot = torch.zeros((Ns, 1), dtype=torch.float32, device=device)
            delta_lbs = torch.zeros_like(delta_ee_pt)

        s_keep = torch.clamp(1.0 + self.gate_head(z_pt), 0.0, 1.3)
        w_kin = torch.tanh(self.kin_head(z_pt)).view(1, Ns, self.num_bases, 1)
        kin_term = (w_kin * basis3).sum(dim=-2)
        res = self.res_head(z_pt).view(Ns, self.pred_steps, 3).permute(1, 0, 2)

        delta_final = s_keep.unsqueeze(0) * base_pred_rel[0, 1:].float() + kin_term + delta_lbs + res
        aux_stats = {
            "s_keep_mean": float(s_keep.detach().mean().item()),
            "gamma_mean": float(gamma_k.detach().abs().mean().item()),
            "omega_mean": float(omega_world.detach().norm(dim=-1).mean().item()),
            "vel_mean": float(v_world.detach().norm(dim=-1).mean().item()),
            "wsum_mean": float(w_top.sum(dim=-1).detach().mean().item()),
            "g_slot_mean": float(g_slot.detach().mean().item()),
        }
        return delta_final, s_slot, slot_pred_disp, aux_stats


def solve_matched_control_dims(
    target_adapter_params: int,
    dim: int = 128,
    raw_dim: int = 31,
    pred_steps: int = 10,
) -> tuple[int, int]:
    """Find `(post_hidden, in_hidden)` matching `SingleChunkControlAdapter` param count to `< 0.1%`."""
    best: tuple[int, int, int] | None = None
    for in_h in range(256, 513, 8):
        for post_h in range(320, 641, 2):
            ctrl = SingleChunkControlAdapter(
                dim=dim, raw_dim=raw_dim, pred_steps=pred_steps, post_hidden=post_h, in_hidden=in_h
            )
            cnt = sum(p.numel() for p in ctrl.parameters())
            diff = abs(cnt - int(target_adapter_params))
            if best is None or diff < best[0]:
                best = (diff, post_h, in_h)
    assert best is not None
    return best[1], best[2]


def rollout_chain_stageC_v2(
    model: nn.Module,
    adapter: ObjectSlotSE3RolloutModule,
    mode: str,
    base_in0: dict[str, Any],
    dino_feat0: torch.Tensor,
    knn_idx: torch.Tensor,
    chunk_batches: list[dict[str, Any]],
    gt_trajs: list[torch.Tensor] | None = None,
    self_rollout_prob: float = 1.0,
    rng: random.Random | None = None,
    trailing_steps: int = 4,
    comotion_tau_m: float = 0.02,
    latch_radius_m: float = 0.04,
    use_bf16: bool = True,
    require_grad: bool = False,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Roll out an M-chunk chain for Persistent Object-Slot SE(3) & its No-Slot/XAttn ablation."""
    M = len(chunk_batches)
    b0 = chunk_batches[0]
    Ns0 = base_in0["scene_flows"].shape[2]
    device = dino_feat0.device
    shift0 = b0["__shift_amount__"][0].float()

    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast("cuda", enabled=False)
    )
    grad_ctx = torch.enable_grad() if require_grad else torch.no_grad()

    use_slot_xattn = mode != "object_slot_no_xattn"
    preds_world: list[torch.Tensor] = []
    slot_pred_disps: list[torch.Tensor] = []
    world_starts: list[torch.Tensor] = []
    stats: dict[str, Any] = {
        "z_gate_mean": [],
        "s_keep_mean": [],
        "gamma_mean": [],
        "omega_mean": [],
        "vel_mean": [],
        "wsum_mean": [],
        "g_slot_mean": [],
    }

    with grad_ctx:
        dino0_norm = F.normalize(dino_feat0[0].float(), dim=-1, eps=1e-6).detach()
        w0_start = uncenter_to_world(base_in0["scene_flows"][0, 0], shift0)
        rgb0 = base_in0["scene_features"][0, 0, :, SCENE_FEAT_RGB_SLICE].float()
        normals = base_in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()

        with torch.no_grad():
            edge_feat0 = build_static_edge_features(w0_start, dino0_norm, rgb0, normals, knn_idx)
        _, edge_aff = adapter.mesh_graph.predict_edges(edge_feat0)

        with torch.no_grad(), amp_ctx:
            base_enc0 = encode_from_cached_dino(
                model, base_in0["scene_features"][:, 0], dino_feat0, b0["__domain__"]
            ).detach()

        out0, h_lat = _forward_ptv3_with_latent(model, base_in0, base_enc0.float(), use_bf16)
        delta0, s_keep0_m = adapter.predict_chunk0(h_lat, out0["scene_relative"])
        delta0 = torch.clamp(delta0, -0.75, 0.75)
        pred_seq = torch.cat([w0_start.unsqueeze(0), w0_start.unsqueeze(0) + delta0], dim=0)
        preds_world.append(pred_seq)
        stats["s_keep_mean"].append(s_keep0_m)

        # Anchor Non-Collapsible Persistent Object-Part Slots ONCE right after Chunk 0
        d2r0_min = base_in0["scene_features"][0, 0, :, SCENE_FEAT_DIST2ROBOT_SLICE].float().min(dim=-1).values
        slot_ctx, s_slot = adapter.init_persistent_slots(
            w0_start=w0_start,
            dino0_norm=dino0_norm,
            rgb0=rgb0,
            normals0=normals,
            d2r0_min=d2r0_min,
            chunk0_disp_mag=delta0[-1].detach().norm(dim=-1),
            h_lat0=h_lat,
        )
        latch_state = init_contact_latch_state(Ns0, device)

        for m in range(1, M):
            use_self = (gt_trajs is None) or (self_rollout_prob >= 1.0) or (
                (rng.random() if rng is not None else torch.rand(1).item()) < self_rollout_prob
            )
            prev_for_feat = pred_seq.detach() if use_self else gt_trajs[m - 1].detach()
            world_start = torch.nan_to_num(prev_for_feat[-1], nan=0.0).clamp(-3.0, 3.0)
            prev_disp_norm = (prev_for_feat[-1] - prev_for_feat[0]).norm(dim=-1)

            bm = chunk_batches[m]
            bprev = chunk_batches[m - 1]
            r_prev_w = uncenter_to_world(bprev["robot_flows"][0], bprev["__shift_amount__"][0])
            r_next_w = uncenter_to_world(bm["robot_flows"][0], bm["__shift_amount__"][0])

            with torch.no_grad():
                d_prev, _ = _batched_min_dist_and_idx(prev_for_feat, r_prev_w, bprev["robot_exists"][0])
                corridor = d_prev.min(dim=0).values < 0.12
                normals = transport_normals_kabsch_svd(
                    prev_for_feat[0],
                    world_start,
                    normals,
                    knn_idx,
                    active_disp_thresh_m=0.025,
                    max_rmse_m=0.010,
                    robot_corridor_mask=corridor,
                )
                with amp_ctx:
                    in_m, base_enc_m, _ = build_advected_chunk_inputs(
                        model, base_in0, dino_feat0, world_start, bm, carried_normals=normals
                    )
                g_prev = bprev["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE]
                g_next = bm["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE]
                desc, basis_traj, latch_state = extract_contact_history_features(
                    prev_for_feat,
                    r_prev_w,
                    bprev["robot_exists"][0],
                    g_prev,
                    r_next_w,
                    bm["robot_exists"][0],
                    g_next,
                    latch_state=latch_state,
                    trailing_steps=trailing_steps,
                    comotion_tau_m=comotion_tau_m,
                    latch_radius_m=latch_radius_m,
                )
                p_eem, R_eem, g_openm, ee_tokm = extract_world_ee_se3(bm, device=device)

            diff_latch = adapter.mesh_graph.propagate_contact_latch(
                latch_state["latch_prob"], knn_idx, edge_aff, steps=3, decay=0.88
            )
            lag_norm = desc[0, :, -1] * 0.05
            d2r_m_min = in_m["scene_features"][0, 0, :, SCENE_FEAT_DIST2ROBOT_SLICE].float().min(dim=-1).values

            tilde_m, h_c, z_gate = adapter.fuse_boundary(
                base_enc_m, h_lat, s_slot, slot_ctx["A0"], desc, diff_latch, use_slot_xattn=use_slot_xattn
            )
            out_m, h_lat = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)

            delta_m, s_slot, slot_pred_disp_m, aux_m = adapter.predict_chunk_m(
                padded_scene_feat=h_lat,
                h_c=h_c,
                slot_ctx=slot_ctx,
                prev_s_slot=s_slot,
                x_start=world_start,
                base_pred_rel=out_m["scene_relative"],
                basis_traj=basis_traj,
                p_ee=p_eem,
                R_ee=R_eem,
                g_open=g_openm,
                ee_tokens_body=ee_tokm,
                diffused_latch=diff_latch,
                anchor_lag_norm=lag_norm,
                prev_chunk_disp_norm=prev_disp_norm,
                d2r_chunk_min=d2r_m_min,
                use_slot_xattn=use_slot_xattn,
            )
            delta_m = torch.clamp(delta_m, -0.75, 0.75)
            pred_seq = torch.cat([world_start.unsqueeze(0), world_start.unsqueeze(0) + delta_m], dim=0)
            preds_world.append(pred_seq)
            slot_pred_disps.append(slot_pred_disp_m)
            world_starts.append(world_start)
            stats["z_gate_mean"].append(float(z_gate.detach().mean().item()))
            for k in ("s_keep_mean", "gamma_mean", "omega_mean", "vel_mean", "wsum_mean", "g_slot_mean"):
                stats[k].append(aux_m[k])

    stats["slot_A0"] = slot_ctx["A0"]
    stats["slot_pred_disps"] = slot_pred_disps
    stats["world_starts"] = world_starts
    return preds_world, stats
