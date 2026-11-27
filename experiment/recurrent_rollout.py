"""Stage C: Lightweight PTv3 LoRA/Norm/FiLM adaptation, GRU latent carry-over, and Single-Chunk FT control."""

from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn

from experiment.contact_kinematic_adapter import (
    CONTACT_HISTORY_DIM,
    DynamicsFeatureHook,
    build_knn_graph,
    extract_contact_history_features,
    init_contact_latch_state,
    transport_normals_kabsch_svd,
    _batched_min_dist_and_idx,
    _rotate_quat_z,
)
from experiment.multichunk_advection import (
    SCENE_FEAT_GRIPPER_SLICE,
    SCENE_FEAT_NORMAL_SLICE,
    SCENE_FEAT_XYZ_SLICE,
    build_advected_chunk_inputs,
    uncenter_to_world,
)
from experiment.pointworld_adapter import model_inputs


class LoRALinear(nn.Module):
    """Rank-decomposed zero-init additive adapter around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=device, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lx = (x.float() @ self.lora_A.T) @ self.lora_B.T
        return out + (lx * self.scale).to(out.dtype)


def inject_ptv3_lightweight_adaptation(
    model: nn.Module,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    unfreeze_norm_and_film: bool = True,
) -> dict[str, torch.Tensor]:
    """Freeze full model except PTv3 attention LoRA, Norm/FiLM, and dynamics_head; return L2-SP anchors."""
    for p in model.parameters():
        p.requires_grad_(False)

    dp = model.dynamics_predictor
    for mod in dp.predictor_model.modules():
        if hasattr(mod, "shuffle_orders"):
            mod.shuffle_orders = False
        if hasattr(mod, "qkv") and hasattr(mod, "proj"):
            if isinstance(mod.qkv, LoRALinear):
                mod.qkv.reset_parameters()
            elif isinstance(mod.qkv, nn.Linear):
                mod.qkv = LoRALinear(mod.qkv, rank=lora_rank, alpha=lora_alpha)
            if isinstance(mod.proj, LoRALinear):
                mod.proj.reset_parameters()
            elif isinstance(mod.proj, nn.Linear):
                mod.proj = LoRALinear(mod.proj, rank=lora_rank, alpha=lora_alpha)

    for n, p in dp.named_parameters():
        is_lora = "lora_" in n
        is_norm_film = unfreeze_norm_and_film and (("norm" in n) or ("film" in n))
        is_head = n.startswith("dynamics_head.")
        if is_lora or is_norm_film or is_head:
            p.requires_grad_(True)

    model.eval()
    anchor_state = {
        n: p.detach().cpu().clone()
        for n, p in dp.named_parameters()
        if p.requires_grad and ("lora_" not in n)
    }
    return anchor_state


def reset_adapted_backbone(model: nn.Module, anchor_state: dict[str, torch.Tensor]) -> None:
    """Restore adapted PTv3 Norm/FiLM/dynamics_head to exact pretrained anchor and zero LoRA_B."""
    dp = model.dynamics_predictor
    for mod in dp.predictor_model.modules():
        if isinstance(mod, LoRALinear):
            mod.reset_parameters()
    param_map = dict(dp.named_parameters())
    with torch.no_grad():
        for name, anc in anchor_state.items():
            param_map[name].copy_(anc.to(device=param_map[name].device, dtype=param_map[name].dtype))


def extract_backbone_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return lightweight CPU copy of only trainable DynamicsPredictor parameters (~1.1 MB)."""
    return {
        n: p.detach().cpu().clone()
        for n, p in model.dynamics_predictor.named_parameters()
        if p.requires_grad
    }


def load_backbone_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load saved lightweight DynamicsPredictor trainable parameters into adapted model."""
    param_map = dict(model.dynamics_predictor.named_parameters())
    with torch.no_grad():
        for name, val in state.items():
            if name not in param_map:
                raise KeyError(f"Missing adapted parameter '{name}' in model.dynamics_predictor")
            param_map[name].copy_(val.to(device=param_map[name].device, dtype=param_map[name].dtype))


def compute_l2_sp_loss(model: nn.Module, anchor_state: dict[str, torch.Tensor]) -> torch.Tensor:
    """L2-SP regularization anchoring unfrozen Norm/FiLM/head to pretrained weights + LoRA weight decay."""
    dp = model.dynamics_predictor
    device = next(dp.parameters()).device
    loss = torch.zeros((), device=device, dtype=torch.float32)
    param_map = dict(dp.named_parameters())
    for name, anc in anchor_state.items():
        diff = param_map[name].float() - anc.to(device=device, dtype=torch.float32)
        loss = loss + (diff * diff).sum()
    for mod in dp.predictor_model.modules():
        if isinstance(mod, LoRALinear):
            dw = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
            loss = loss + (dw * dw).sum()
    return loss


class RecurrentRolloutModule(nn.Module):
    """GRU-gated cross-chunk padded_scene_feat fusion + Zero-Linear post-PTv3 snap-back head."""

    def __init__(
        self,
        dim: int = 128,
        contact_dim: int = CONTACT_HISTORY_DIM,
        num_bases: int = 2,
        pred_steps: int = 10,
        gate_bias_init: float = -3.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.contact_dim = int(contact_dim)
        self.num_bases = int(num_bases)
        self.pred_steps = int(pred_steps)

        self.contact_mlp = nn.Sequential(
            nn.Linear(self.contact_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
        )
        self.lat_norm_proj = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
        )
        with torch.no_grad():
            nn.init.normal_(self.lat_norm_proj[1].weight, std=0.02)
            self.lat_norm_proj[1].bias.zero_()

        self.W_r = nn.Linear(self.dim * 3, self.dim)
        self.W_h = nn.Linear(self.dim * 3, self.dim)
        with torch.no_grad():
            nn.init.normal_(self.W_h.weight, std=0.02)
            self.W_h.bias.zero_()

        self.W_z = nn.Linear(self.dim * 3, self.dim)
        with torch.no_grad():
            nn.init.normal_(self.W_z.weight, std=0.02)
            nn.init.constant_(self.W_z.bias, float(gate_bias_init))

        self.post_mlp = nn.Sequential(
            nn.LayerNorm(self.dim * 2),
            nn.Linear(self.dim * 2, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
        )
        self.gate_head = nn.Linear(self.dim, 1)
        self.kin_head = nn.Linear(self.dim, self.num_bases)
        self.res_head = nn.Linear(self.dim, 3 * self.pred_steps)
        for head in (self.gate_head, self.kin_head, self.res_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def fuse_boundary(
        self,
        base_enc_feat: torch.Tensor,
        prev_latent_feat: torch.Tensor,
        contact_desc: torch.Tensor,
        use_gru: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse live prev_latent_feat and contact descriptor into next chunk's input representation."""
        h_c = self.contact_mlp(contact_desc.float())
        if not use_gru:
            z_zero = torch.zeros_like(base_enc_feat, dtype=torch.float32)
            return base_enc_feat.float(), h_c, z_zero

        h_lat = self.lat_norm_proj(prev_latent_feat.float())
        cat_in = torch.cat([base_enc_feat.float(), h_lat, h_c], dim=-1)
        r_gate = torch.sigmoid(self.W_r(cat_in))
        cand = torch.tanh(self.W_h(torch.cat([base_enc_feat.float(), r_gate * h_lat, h_c], dim=-1)))
        z_gate = torch.sigmoid(self.W_z(cat_in))
        tilde_enc = base_enc_feat.float() + z_gate * (r_gate * h_lat + cand)
        return tilde_enc, h_c, z_gate

    def modulate_output(
        self,
        padded_scene_feat: torch.Tensor,
        h_c: torch.Tensor,
        base_pred_rel: torch.Tensor,
        basis_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Refine predicted displacement via static gating, dual kinematic basis, and residual."""
        B, Ns, _ = padded_scene_feat.shape
        z = self.post_mlp(torch.cat([padded_scene_feat.float(), h_c], dim=-1))
        s_keep = torch.clamp(1.0 + self.gate_head(z), 0.0, 1.3).unsqueeze(1)
        w_kin = torch.tanh(self.kin_head(z)).view(B, 1, Ns, self.num_bases, 1)
        kin_term = (w_kin * basis_traj.float()).sum(dim=-2)
        res = self.res_head(z).view(B, Ns, self.pred_steps, 3).permute(0, 2, 1, 3)

        delta_final = s_keep * base_pred_rel[:, 1:].float() + kin_term + res
        return delta_final, {"s_keep": s_keep, "w_kin": w_kin}


class SingleChunkControlAdapter(nn.Module):
    """Parameter-matched single-chunk FT control (zero cross-chunk memory, T=10 supervision only)."""

    def __init__(
        self,
        dim: int = 128,
        raw_dim: int = 31,
        pred_steps: int = 10,
        post_hidden: int = 240,
        in_hidden: int = 192,
    ):
        super().__init__()
        self.dim = int(dim)
        self.raw_dim = int(raw_dim)
        self.pred_steps = int(pred_steps)

        self.in_mlp = nn.Sequential(
            nn.Linear(self.dim + self.raw_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, int(in_hidden)),
            nn.SiLU(),
            nn.Linear(int(in_hidden), self.dim),
            nn.SiLU(),
        )
        self.in_zero_proj = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.in_zero_proj.weight)
        nn.init.zeros_(self.in_zero_proj.bias)

        self.post_mlp = nn.Sequential(
            nn.LayerNorm(self.dim * 2),
            nn.Linear(self.dim * 2, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, self.dim),
            nn.SiLU(),
        )
        self.gate_head = nn.Linear(self.dim, 1)
        self.res_head = nn.Linear(self.dim, 3 * self.pred_steps)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def encode_input(self, base_enc_feat: torch.Tensor, norm_raw_sf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_in = self.in_mlp(torch.cat([base_enc_feat.float(), norm_raw_sf.float()], dim=-1))
        tilde_enc = base_enc_feat.float() + self.in_zero_proj(h_in)
        return tilde_enc, h_in

    def modulate_output(
        self,
        padded_scene_feat: torch.Tensor,
        h_in: torch.Tensor,
        base_pred_rel: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, Ns, _ = padded_scene_feat.shape
        z = self.post_mlp(torch.cat([padded_scene_feat.float(), h_in], dim=-1))
        s_keep = torch.clamp(1.0 + self.gate_head(z), 0.0, 1.3).unsqueeze(1)
        res = self.res_head(z).view(B, Ns, self.pred_steps, 3).permute(0, 2, 1, 3)
        delta_final = s_keep * base_pred_rel[:, 1:].float() + res
        return delta_final, {"s_keep": s_keep}


def encode_from_cached_dino(
    model: nn.Module,
    raw_sf0: torch.Tensor,
    dino_feat0: torch.Tensor,
    domains: list[str],
) -> torch.Tensor:
    """Recompute SceneFeatureEncoder output from cached frozen DINOv3 tokens and rotated raw_sf."""
    device = raw_sf0.device
    model._current_domain_indices = torch.tensor(
        [model._domain_to_index[d] for d in domains],
        device=device,
        dtype=torch.long,
    )
    se_mod = model.scene_feature_encoder
    norm_raw = model.normalize_scene_features(raw_sf0.float())
    cat = torch.cat(
        [
            se_mod.scene_encoder_norm(dino_feat0.to(norm_raw.dtype)),
            se_mod.scene_raw_norm(se_mod.scene_raw_feat_proj(norm_raw)),
        ],
        dim=-1,
    )
    return se_mod.scene_proj(cat)


def rotate_single_clip_batch_z(batch: dict[str, Any], angle_rad: float) -> dict[str, Any]:
    """Rotate all 3D scene and robot vectors of a single clip around Z consistently."""
    if abs(angle_rad) < 1e-8:
        return batch
    cos_a = float(math.cos(angle_rad))
    sin_a = float(math.sin(angle_rad))

    def _rot(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        x, y = t[..., 0], t[..., 1]
        out[..., 0] = cos_a * x - sin_a * y
        out[..., 1] = sin_a * x + cos_a * y
        return out

    out = dict(batch)
    for k in ("scene_flows", "gt_scene_flows", "robot_flows", "__shift_amount__"):
        if k in batch:
            out[k] = _rot(batch[k])
    if "right_gripper_pose" in batch:
        gp = batch["right_gripper_pose"].clone()
        gp[..., :3] = _rot(gp[..., :3])
        gp[..., 3:7] = _rotate_quat_z(gp[..., 3:7], angle_rad)
        out["right_gripper_pose"] = gp
    if "scene_features" in batch:
        sf = batch["scene_features"].clone()
        sf[..., SCENE_FEAT_XYZ_SLICE] = _rot(sf[..., SCENE_FEAT_XYZ_SLICE])
        sf[..., SCENE_FEAT_NORMAL_SLICE] = _rot(sf[..., SCENE_FEAT_NORMAL_SLICE])
        out["scene_features"] = sf
    if "robot_features" in batch:
        rf = batch["robot_features"].clone()
        rf[..., 0:3] = _rot(rf[..., 0:3])
        rf[..., 6:9] = _rot(rf[..., 6:9])
        rf[..., 10:13] = _rot(rf[..., 10:13])
        rf[..., 13:16] = _rot(rf[..., 13:16])
        out["robot_features"] = rf
    return out


def _forward_ptv3_with_latent(
    model: nn.Module,
    data_dict: dict[str, Any],
    enc_feat0: torch.Tensor,
    use_bf16: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast("cuda", enabled=False)
    )
    with DynamicsFeatureHook(model) as hook, amp_ctx:
        out = model(data_dict, training=False, encoded_scene_feat0=enc_feat0)
        psf = hook.last_feat
        assert psf is not None, "Failed to capture padded_scene_feat"
    return out, psf.float()


def rollout_chain_stageC(
    model: nn.Module,
    adapter: RecurrentRolloutModule | SingleChunkControlAdapter,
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
) -> tuple[list[torch.Tensor], dict[str, list[float]]]:
    """Roll out an M-chunk chain for Stage C recurrent or Single-Chunk FT control."""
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

    preds_world: list[torch.Tensor] = []
    stats = {"z_gate_mean": [], "s_keep_mean": []}

    with grad_ctx:
        # Chunk 0 (use precomputed DINOv3 tokens directly to keep Chunk-0 fast & Z-rotation consistent)
        with torch.no_grad(), amp_ctx:
            base_enc0 = encode_from_cached_dino(
                model, base_in0["scene_features"][:, 0], dino_feat0, b0["__domain__"]
            ).detach()

        if mode == "single_chunk_ft":
            assert isinstance(adapter, SingleChunkControlAdapter)
            with torch.no_grad():
                model._current_domain_indices = torch.tensor(
                    [model._domain_to_index[d] for d in b0["__domain__"]],
                    device=device,
                    dtype=torch.long,
                )
                norm_raw0 = model.normalize_scene_features(base_in0["scene_features"][:, 0].float())
            tilde0, h_in0 = adapter.encode_input(base_enc0, norm_raw0)
            out0, psf0 = _forward_ptv3_with_latent(model, base_in0, tilde0, use_bf16)
            delta0, aux0 = adapter.modulate_output(psf0, h_in0, out0["scene_relative"])
            w0_start = uncenter_to_world(base_in0["scene_flows"][0, 0], shift0)
            pred_seq = torch.cat([w0_start.unsqueeze(0), w0_start.unsqueeze(0) + torch.clamp(delta0[0], -0.75, 0.75)], dim=0)
            preds_world.append(pred_seq)
            stats["s_keep_mean"].append(float(aux0["s_keep"].detach().mean().item()))

            normals = base_in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()
            for m in range(1, M):
                world_start = torch.nan_to_num(pred_seq[-1].detach(), nan=0.0).clamp(-3.0, 3.0)
                with torch.no_grad(), amp_ctx:
                    in_m, base_enc_m, _ = build_advected_chunk_inputs(
                        model, base_in0, dino_feat0, world_start, chunk_batches[m], carried_normals=normals
                    )
                    norm_raw_m = model.normalize_scene_features(in_m["scene_features"][:, 0].float())
                tilde_m, h_in_m = adapter.encode_input(base_enc_m, norm_raw_m)
                out_m, psf_m = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)
                delta_m, aux_m = adapter.modulate_output(psf_m, h_in_m, out_m["scene_relative"])
                pred_seq = torch.cat(
                    [world_start.unsqueeze(0), world_start.unsqueeze(0) + torch.clamp(delta_m[0], -0.75, 0.75)], dim=0
                )
                preds_world.append(pred_seq)
                stats["s_keep_mean"].append(float(aux_m["s_keep"].detach().mean().item()))
            return preds_world, stats

        # Recurrent / Ablation modes
        assert isinstance(adapter, RecurrentRolloutModule)
        out0, h_lat = _forward_ptv3_with_latent(model, base_in0, base_enc0.float(), use_bf16)
        h_c0 = adapter.contact_mlp(torch.zeros((1, Ns0, adapter.contact_dim), dtype=torch.float32, device=device))
        basis0 = torch.zeros((1, 10, Ns0, adapter.num_bases, 3), dtype=torch.float32, device=device)
        delta0, aux0 = adapter.modulate_output(h_lat, h_c0, out0["scene_relative"], basis0)
        w0_start = uncenter_to_world(base_in0["scene_flows"][0, 0], shift0)
        pred_seq = torch.cat([w0_start.unsqueeze(0), w0_start.unsqueeze(0) + torch.clamp(delta0[0], -0.75, 0.75)], dim=0)
        preds_world.append(pred_seq)
        stats["s_keep_mean"].append(float(aux0["s_keep"].detach().mean().item()))

        normals = base_in0["scene_features"][0, 0, :, SCENE_FEAT_NORMAL_SLICE].float()
        latch_state = init_contact_latch_state(Ns0, device)
        use_gru = mode != "recurrent_no_gru_ablation"

        for m in range(1, M):
            use_self = (gt_trajs is None) or (self_rollout_prob >= 1.0) or (
                (rng.random() if rng is not None else torch.rand(1).item()) < self_rollout_prob
            )
            if use_self:
                prev_for_feat = pred_seq.detach()
            else:
                prev_for_feat = gt_trajs[m - 1].detach()

            world_start = torch.nan_to_num(prev_for_feat[-1], nan=0.0).clamp(-3.0, 3.0)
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

            tilde_m, h_c, z_gate = adapter.fuse_boundary(base_enc_m, h_lat, desc, use_gru=use_gru)
            out_m, h_lat = _forward_ptv3_with_latent(model, in_m, tilde_m, use_bf16)
            delta_m, aux_m = adapter.modulate_output(h_lat, h_c, out_m["scene_relative"], basis_traj)
            delta_m = torch.clamp(delta_m, -0.75, 0.75)

            pred_seq = torch.cat([world_start.unsqueeze(0), world_start.unsqueeze(0) + delta_m[0]], dim=0)
            preds_world.append(pred_seq)
            stats["z_gate_mean"].append(float(z_gate.detach().mean().item()))
            stats["s_keep_mean"].append(float(aux_m["s_keep"].detach().mean().item()))

    return preds_world, stats
