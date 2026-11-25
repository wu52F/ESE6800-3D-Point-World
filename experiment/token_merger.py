"""Stage B: Zero-shot multi-resolution background Super-Token merging and unpooling.

Preserves fine 1.5 cm resolution on selected foreground tokens and 100% of
full-arm robot tokens while scatter-mean pooling background scene points into
coarse Super-Tokens (6-12 cm). Eliminates SubMConv3d density holes, locks
per-candidate voxel grid origins to the full scene bounds, and runs PTv3 +
prediction heads over merged tokens before zero-copy flow unpooling.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
import torch
from torch_scatter import segment_csr

from .factorized_inference import (
    ObservationCache,
    _autocast_ctx,
    _sync_domain_indices,
    compute_per_step_dist2robot,
    fuse_action_scene_features,
)

ZERO_SHOT_SELECTORS = ("full", "uniform", "action_hard", "action_soft_exp", "action_near")


@dataclass
class MergedSceneBatch:
    """Merged multi-resolution scene tokens and reverse mapping to original points."""

    coord: torch.Tensor         # (M_total, 3) float32
    feat: torch.Tensor          # (M_total, C)
    batch: torch.Tensor         # (M_total,) int64 monotonic 0..K-1
    inv_map: torch.Tensor       # (K, Ns) int64 row index in coord/feat (-1 if dropped)
    fg_counts: torch.Tensor     # (K,) int64
    super_counts: torch.Tensor  # (K,) int64
    scene_counts: torch.Tensor  # (K,) int64


def _normalize_fg_mask(
    fg_mask: torch.Tensor,
    num_candidates: int,
    num_points: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(fg_mask, torch.Tensor):
        raise TypeError("fg_mask must be a torch.Tensor")
    mask = fg_mask.to(device=device, dtype=torch.bool)
    if mask.ndim == 1:
        if mask.shape[0] != num_points:
            raise ValueError(f"Expected 1D fg_mask of length {num_points}, got {tuple(mask.shape)}")
        mask = mask.unsqueeze(0).expand(num_candidates, num_points)
    elif mask.ndim == 2:
        if mask.shape[1] != num_points:
            raise ValueError(f"Expected fg_mask width {num_points}, got {tuple(mask.shape)}")
        if mask.shape[0] == 1 and num_candidates > 1:
            mask = mask.expand(num_candidates, num_points)
        elif mask.shape[0] != num_candidates:
            raise ValueError(f"Expected fg_mask batch {num_candidates} or 1, got {mask.shape[0]}")
    else:
        raise ValueError(f"Expected 1D or 2D fg_mask, got shape {tuple(mask.shape)}")
    return mask.contiguous()


def indices_to_fg_mask(indices: torch.Tensor, num_points: int) -> torch.Tensor:
    """Convert 1D (M,) or 2D (K, M) kept indices into a boolean foreground mask."""
    if indices.ndim == 1:
        mask = torch.zeros(num_points, dtype=torch.bool, device=indices.device)
        if indices.numel() > 0:
            mask[indices.long()] = True
        return mask.unsqueeze(0)
    if indices.ndim == 2:
        K = indices.shape[0]
        mask = torch.zeros((K, num_points), dtype=torch.bool, device=indices.device)
        if indices.shape[1] > 0:
            mask.scatter_(1, indices.long(), True)
        return mask
    raise ValueError(f"Expected 1D or 2D indices tensor, got {tuple(indices.shape)}")


@torch.no_grad()
def select_zero_shot_foreground_mask(
    scene_coord0: torch.Tensor,
    robot_flows_k: torch.Tensor,
    budget_ratio: float,
    selector: str = "action_hard",
    seed: int = 0,
    contact_radius: float = 0.10,
    near_fraction: float = 0.70,
    tau: float = 0.06,
    gamma: float = 0.85,
    precomputed_dists: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select query-blind fine-resolution scene points (K, Ns) for Stage B.

    Args:
        scene_coord0: (Ns, 3) or (1, Ns, 3) initial scene coordinates in meters.
        robot_flows_k: (K, T, Nr, 3) candidate robot trajectories.
        budget_ratio: fraction in (0, 1] of points retained at fine 1.5 cm resolution.
        selector: one of ``full``, ``uniform``, ``action_hard``, ``action_soft_exp``, ``action_near``.
        seed: local generator seed (does not touch global PyTorch RNG state).
    """
    if selector not in ZERO_SHOT_SELECTORS:
        raise ValueError(f"Unknown selector {selector!r}; expected one of {ZERO_SHOT_SELECTORS}")
    if not 0.0 < float(budget_ratio) <= 1.0:
        raise ValueError(f"budget_ratio must be in (0, 1], got {budget_ratio}")

    sc = scene_coord0[0] if scene_coord0.ndim == 3 else scene_coord0
    if sc.ndim != 2 or sc.shape[-1] != 3:
        raise ValueError(f"Expected scene_coord0 [Ns, 3] or [1, Ns, 3], got {tuple(scene_coord0.shape)}")
    K = robot_flows_k.shape[0]
    Ns = sc.shape[0]
    device = sc.device

    if selector == "full" or float(budget_ratio) == 1.0:
        return torch.ones((K, Ns), dtype=torch.bool, device=device)

    keep_count = max(0, min(Ns, math.floor(Ns * float(budget_ratio))))
    mask = torch.zeros((K, Ns), dtype=torch.bool, device=device)
    if keep_count == 0:
        return mask
    if keep_count == Ns:
        mask.fill_(True)
        return mask

    gen = torch.Generator(device=device).manual_seed(int(seed))
    if selector == "uniform":
        scores = torch.rand((K, Ns), generator=gen, device=device)
        idx = torch.topk(scores, k=keep_count, dim=1, largest=True, sorted=False).indices
        mask.scatter_(1, idx, True)
        return mask

    if precomputed_dists is not None:
        min_dists = precomputed_dists.to(device=device, dtype=torch.float32)
        if min_dists.ndim == 1:
            min_dists = min_dists.unsqueeze(0).expand(K, Ns)
        elif min_dists.ndim == 2 and min_dists.shape[0] == 1 and K > 1:
            min_dists = min_dists.expand(K, Ns)
    else:
        per_step = compute_per_step_dist2robot(sc, robot_flows_k)  # (K, Ns, T)
        min_dists = per_step.amin(dim=-1)  # (K, Ns)

    if selector == "action_near":
        idx = torch.topk(min_dists, k=keep_count, dim=1, largest=False, sorted=False).indices
        mask.scatter_(1, idx, True)
        return mask

    if selector == "action_hard":
        if contact_radius <= 0 or not 0.0 <= near_fraction <= 1.0:
            raise ValueError("action_hard requires contact_radius > 0 and near_fraction in [0, 1]")
        desired_near = round(keep_count * float(near_fraction))
        near_mask = min_dists < float(contact_radius)
        for k in range(K):
            near = near_mask[k].nonzero(as_tuple=True)[0]
            far = (~near_mask[k]).nonzero(as_tuple=True)[0]
            near_cnt = min(desired_near, near.numel())
            far_cnt = min(keep_count - near_cnt, far.numel())
            rem = keep_count - near_cnt - far_cnt
            if rem > 0:
                extra_near = min(rem, near.numel() - near_cnt)
                near_cnt += extra_near
                far_cnt += rem - extra_near
            if near_cnt > 0:
                perm_n = torch.randperm(near.numel(), generator=gen, device=device)[:near_cnt]
                mask[k, near[perm_n]] = True
            if far_cnt > 0:
                perm_f = torch.randperm(far.numel(), generator=gen, device=device)[:far_cnt]
                mask[k, far[perm_f]] = True
        return mask

    # action_soft_exp
    if tau <= 0 or not 0.0 <= gamma < 1.0:
        raise ValueError("action_soft_exp requires tau > 0 and 0 <= gamma < 1")
    weights = (1.0 - float(gamma)) + float(gamma) * torch.exp(-min_dists.float() / float(tau))
    idx = torch.multinomial(weights, keep_count, replacement=False, generator=gen)
    mask.scatter_(1, idx, True)
    return mask


def merge_scene_tokens_batched(
    scene_coord0: torch.Tensor,
    scene_feat0: torch.Tensor,
    fg_mask: torch.Tensor,
    coarse_voxel_size: float | None,
    origin_min: torch.Tensor | None = None,
) -> MergedSceneBatch:
    """Keep foreground tokens at 1.5 cm and scatter-mean pool background into Super-Tokens.

    When ``coarse_voxel_size is None``, background points are dropped instead of merged
    (``inv_map == -1`` for dropped positions), supporting matched drop ablations.
    """
    if scene_feat0.ndim != 3:
        raise ValueError(f"Expected scene_feat0 [K, Ns, C], got {tuple(scene_feat0.shape)}")
    K, Ns, C = scene_feat0.shape
    device = scene_feat0.device

    if scene_coord0.ndim == 2:
        coord_k = scene_coord0.unsqueeze(0).expand(K, Ns, 3)
    elif scene_coord0.ndim == 3 and scene_coord0.shape[0] == 1 and K > 1:
        coord_k = scene_coord0.expand(K, Ns, 3)
    elif scene_coord0.ndim == 3 and scene_coord0.shape[0] == K:
        coord_k = scene_coord0
    else:
        raise ValueError(f"Incompatible scene_coord0 shape {tuple(scene_coord0.shape)} for K={K}")
    coord_k = coord_k.to(device=device, dtype=torch.float32)

    fg = _normalize_fg_mask(fg_mask, K, Ns, device)
    if coarse_voxel_size is not None and float(coarse_voxel_size) <= 0:
        raise ValueError(f"coarse_voxel_size must be positive or None, got {coarse_voxel_size}")

    fg_k, fg_i = fg.nonzero(as_tuple=True)
    n_fg = fg_k.numel()
    fg_coord = coord_k[fg_k, fg_i]        # (n_fg, 3)
    fg_feat = scene_feat0[fg_k, fg_i]     # (n_fg, C)
    fg_counts = fg.sum(dim=1, dtype=torch.long)

    # Drop mode (no coarse Super-Tokens)
    if coarse_voxel_size is None:
        inv_map = torch.full((K, Ns), -1, dtype=torch.long, device=device)
        if n_fg > 0:
            inv_map[fg_k, fg_i] = torch.arange(n_fg, dtype=torch.long, device=device)
        super_counts = torch.zeros(K, dtype=torch.long, device=device)
        return MergedSceneBatch(
            coord=fg_coord,
            feat=fg_feat,
            batch=fg_k,
            inv_map=inv_map,
            fg_counts=fg_counts,
            super_counts=super_counts,
            scene_counts=fg_counts,
        )

    bg = ~fg
    bg_k, bg_i = bg.nonzero(as_tuple=True)
    if bg_k.numel() == 0:
        # All points kept fine -> fast identity layout without extra sort
        inv_map = torch.arange(K * Ns, dtype=torch.long, device=device).view(K, Ns)
        super_counts = torch.zeros(K, dtype=torch.long, device=device)
        return MergedSceneBatch(
            coord=fg_coord,
            feat=fg_feat,
            batch=fg_k,
            inv_map=inv_map,
            fg_counts=fg_counts,
            super_counts=super_counts,
            scene_counts=fg_counts,
        )

    if origin_min is None:
        ref_min = coord_k.amin(dim=1)  # (K, 3)
    elif origin_min.ndim == 1:
        ref_min = origin_min.to(device=device, dtype=torch.float32).unsqueeze(0).expand(K, 3)
    elif origin_min.ndim == 2:
        ref_min = origin_min.to(device=device, dtype=torch.float32)
        if ref_min.shape[0] == 1 and K > 1:
            ref_min = ref_min.expand(K, 3)
    else:
        raise ValueError(f"Expected 1D or 2D origin_min, got {tuple(origin_min.shape)}")

    bg_coord = coord_k[bg_k, bg_i]
    vc = torch.div(
        (bg_coord - ref_min[bg_k]).clamp_min(0.0),
        float(coarse_voxel_size),
        rounding_mode="trunc",
    ).long().clamp(0, 65535)
    keys = (bg_k.long() << 48) | (vc[:, 0] << 32) | (vc[:, 1] << 16) | vc[:, 2]

    uniq_keys, bg_inv, bg_counts = torch.unique(
        keys, sorted=True, return_inverse=True, return_counts=True
    )
    order = torch.argsort(bg_inv, stable=True)
    pointers = torch.cat((bg_counts.new_zeros(1), bg_counts.cumsum(dim=0)))

    super_coord = segment_csr(bg_coord[order].float(), pointers, reduce="mean")
    bg_feat_float = scene_feat0[bg_k, bg_i][order].float()
    super_feat = segment_csr(bg_feat_float, pointers, reduce="mean").to(scene_feat0.dtype)
    super_k = uniq_keys >> 48
    super_counts = torch.bincount(super_k, minlength=K)

    if n_fg == 0:
        inv_map = torch.empty((K, Ns), dtype=torch.long, device=device)
        inv_map[bg_k, bg_i] = bg_inv
        return MergedSceneBatch(
            coord=super_coord,
            feat=super_feat,
            batch=super_k,
            inv_map=inv_map,
            fg_counts=fg_counts,
            super_counts=super_counts,
            scene_counts=super_counts,
        )

    # Interleave per candidate: [fg tokens of batch k, super tokens of batch k]
    comb_k = torch.cat((fg_k, super_k), dim=0)
    comb_tag = torch.cat((torch.zeros_like(fg_k), torch.ones_like(super_k)), dim=0)
    perm = torch.argsort(comb_k * 2 + comb_tag, stable=True)

    merged_coord = torch.cat((fg_coord, super_coord), dim=0)[perm]
    merged_feat = torch.cat((fg_feat, super_feat), dim=0)[perm]
    merged_batch = comb_k[perm]

    pos_in_merged = torch.empty_like(perm)
    pos_in_merged[perm] = torch.arange(perm.numel(), dtype=torch.long, device=device)

    inv_map = torch.empty((K, Ns), dtype=torch.long, device=device)
    inv_map[fg_k, fg_i] = pos_in_merged[:n_fg]
    inv_map[bg_k, bg_i] = pos_in_merged[n_fg:][bg_inv]

    return MergedSceneBatch(
        coord=merged_coord,
        feat=merged_feat,
        batch=merged_batch,
        inv_map=inv_map,
        fg_counts=fg_counts,
        super_counts=super_counts,
        scene_counts=fg_counts + super_counts,
    )


def _compute_origin_per_candidate(
    scene_coord0: torch.Tensor,
    scene_exists0: torch.Tensor,
    robot_flows_k: torch.Tensor,
    robot_exists_k: torch.Tensor,
    merged: MergedSceneBatch,
    preserve_full_origin: bool,
) -> torch.Tensor:
    """Compute per-candidate coordinate origin so grid phase matches full cloud when locked."""
    K, T, Nr, _ = robot_flows_k.shape
    device = robot_flows_k.device
    rob_flat = robot_flows_k.reshape(K, T * Nr, 3).float()
    rob_ex = robot_exists_k.reshape(K, T * Nr)
    big = torch.full_like(rob_flat, 1e9)
    rob_min_k = torch.where(rob_ex.unsqueeze(-1), rob_flat, big).amin(dim=1)  # (K, 3)
    has_rob = rob_ex.any(dim=1)

    if preserve_full_origin:
        valid_sc = scene_coord0[scene_exists0].float()
        if valid_sc.numel() > 0:
            sc_min = valid_sc.amin(dim=0).unsqueeze(0).expand(K, 3)
            return torch.where(has_rob.unsqueeze(-1), torch.minimum(sc_min, rob_min_k), sc_min)
        return rob_min_k

    # Unanchored origin computed purely from surviving tokens per batch item
    big_pts = torch.full((K, 3), 1e9, device=device, dtype=torch.float32)
    if merged.coord.numel() > 0:
        sc_min_k = big_pts.clone()
        sc_min_k.scatter_reduce_(
            0,
            merged.batch.unsqueeze(-1).expand(-1, 3),
            merged.coord.float(),
            reduce="amin",
            include_self=True,
        )
        has_sc = merged.scene_counts > 0
        origin = torch.where(has_sc.unsqueeze(-1), sc_min_k, rob_min_k)
        return torch.where(has_rob.unsqueeze(-1), torch.minimum(origin, rob_min_k), origin)
    return rob_min_k


@torch.no_grad()
def batched_merged_rollout(
    model,
    obs_cache: ObservationCache,
    robot_flows_k: torch.Tensor,
    robot_features_k: torch.Tensor,
    robot_exists_k: torch.Tensor,
    gripper_open_k: torch.Tensor,
    fg_mask: torch.Tensor | None = None,
    selector: str = "action_near",
    budget_ratio: float = 0.25,
    coarse_voxel_size: float | None = 0.06,
    sampling_seed: int = 0,
    action_scene_features_k: torch.Tensor | None = None,
    scene_feat0: torch.Tensor | None = None,
    preserve_full_origin: bool = True,
    drop_unpool: str = "zero",
    model_seed: int | None = 42,
    return_stage_events: bool = False,
) -> dict:
    """Run K candidate actions with merged multi-resolution scene tokens and full robot tokens."""
    if drop_unpool not in ("zero", "nearest"):
        raise ValueError(f"drop_unpool must be 'zero' or 'nearest', got {drop_unpool!r}")

    K, T, Nr, _ = robot_flows_k.shape
    device = obs_cache.scene_coord0.device
    domains = [obs_cache.domain] * K
    _sync_domain_indices(model, domains)

    ev_start = ev_fused = ev_merged = ev_end = None
    if return_stage_events and device.type == "cuda":
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_fused = torch.cuda.Event(enable_timing=True)
        ev_merged = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()

    sc0 = obs_cache.scene_coord0[0]       # (Ns, 3)
    ex0 = obs_cache.scene_exists0[0]      # (Ns,)
    Ns = sc0.shape[0]

    precomputed_min_dists = None
    if scene_feat0 is None:
        if action_scene_features_k is None:
            dists = compute_per_step_dist2robot(sc0, robot_flows_k)  # (K, Ns, T)
            precomputed_min_dists = dists.amin(dim=-1)
            g_exp = gripper_open_k.unsqueeze(1).expand(-1, Ns, -1)
            action_scene_features_k = torch.cat((g_exp, dists), dim=-1)
        elif fg_mask is None and selector in ("action_near", "action_soft_exp"):
            precomputed_min_dists = action_scene_features_k[:, :, T:].amin(dim=-1)

        scene_feat0 = fuse_action_scene_features(
            model,
            obs_cache,
            robot_flows_k,
            gripper_open_k,
            action_scene_features_k=action_scene_features_k,
        )  # (K, Ns, C)
    elif fg_mask is None and selector in ("action_near", "action_soft_exp") and action_scene_features_k is not None:
        precomputed_min_dists = action_scene_features_k[:, :, T:].amin(dim=-1)

    if ev_fused is not None:
        ev_fused.record()

    if fg_mask is None:
        fg_mask_k = select_zero_shot_foreground_mask(
            sc0,
            robot_flows_k,
            budget_ratio=budget_ratio,
            selector=selector,
            seed=sampling_seed,
            precomputed_dists=precomputed_min_dists,
        )
    else:
        fg_mask_k = _normalize_fg_mask(fg_mask, K, Ns, device)

    # Zero-shot Stage B always assumes all points in obs_cache.scene_coord0 exist unless masked out
    if not bool(ex0.all().item()):
        fg_mask_k = fg_mask_k & ex0.unsqueeze(0)

    valid_sc = sc0[ex0].float()
    scene_min = valid_sc.amin(dim=0) if valid_sc.numel() > 0 else torch.zeros(3, device=device)

    with _autocast_ctx(device, obs_cache.use_bf16):
        merged = merge_scene_tokens_batched(
            sc0,
            scene_feat0,
            fg_mask=fg_mask_k,
            coarse_voxel_size=coarse_voxel_size,
            origin_min=scene_min if preserve_full_origin else None,
        )

        if ev_merged is not None:
            ev_merged.record()

        robot_feat_norm = model.normalize_robot_features(robot_features_k)
        with torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext():
            robot_raw = model.robot_proj(robot_feat_norm.float())
            time_emb = model.time_embed(model.time_steps.view(1, T)).unsqueeze(2).expand(K, T, Nr, -1)
            robot_feat = robot_raw + time_emb + model.robot_type_emb.view(1, 1, 1, -1)

        dp = model.dynamics_predictor
        rob_ex_flat = robot_exists_k.reshape(K, T * Nr)
        rob_k, rob_idx = rob_ex_flat.nonzero(as_tuple=True)
        rob_coord = robot_flows_k.reshape(K, T * Nr, 3)[rob_k, rob_idx].float()
        rob_feat_valid = robot_feat.reshape(K, T * Nr, dp.in_c)[rob_k, rob_idx]

        # Interleave per candidate: [merged scene tokens (tag=0), valid robot tokens (tag=1)]
        all_k = torch.cat((merged.batch, rob_k), dim=0)
        all_tag = torch.cat((torch.zeros_like(merged.batch), torch.ones_like(rob_k)), dim=0)
        pt_perm = torch.argsort(all_k * 2 + all_tag, stable=True)

        pt_coord = torch.cat((merged.coord, rob_coord), dim=0)[pt_perm]
        pt_feat = torch.cat((merged.feat.to(rob_feat_valid.dtype), rob_feat_valid), dim=0)[pt_perm]
        pt_batch = all_k[pt_perm]
        pt_is_robot = all_tag[pt_perm] == 1

        origin_per_k = _compute_origin_per_candidate(
            sc0, ex0, robot_flows_k, robot_exists_k, merged, preserve_full_origin
        )
        grid_coord = torch.div(
            (pt_coord - origin_per_k[pt_batch]).clamp_min(0.0),
            dp._grid_size,
            rounding_mode="trunc",
        ).int()

        data_dict = {
            "coord": pt_coord,
            "feat": pt_feat,
            "batch": pt_batch,
            "grid_coord": grid_coord,
            "is_robot": pt_is_robot,
            "grid_size": dp._grid_size,
        }

        if model_seed is not None:
            torch.manual_seed(int(model_seed))

        point = dp.predictor_model(data_dict)

        with torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext():
            scene_out_feat = point.feat[~pt_is_robot].float()
            robot_out_feat = point.feat[pt_is_robot].float()

            skip_modulated = (
                merged.feat.float() * dp.skip_film_gamma.view(1, dp.in_c)
                + dp.skip_film_beta.view(1, dp.in_c)
            )

            padded_robot = torch.full(
                (K, T * Nr, dp.in_c), -1e9, device=point.feat.device, dtype=torch.float32
            )
            padded_robot[rob_k, rob_idx] = robot_out_feat
            has_rob = rob_ex_flat.any(dim=1)
            robot_summary = padded_robot.amax(dim=1)  # (K, C)
            if not bool(has_rob.all().item()):
                robot_summary = torch.where(has_rob.unsqueeze(-1), robot_summary, torch.zeros_like(robot_summary))
            robot_modulated = (
                robot_summary * dp.robot_film_gamma.view(1, dp.in_c)
                + dp.robot_film_beta.view(1, dp.in_c)
            )[merged.batch]

            merged_hidden = scene_out_feat + skip_modulated + robot_modulated
            dyn_merged = dp.dynamics_head(merged_hidden).view(-1, dp.T - 1, 3)
            var_merged = dp.log_var_head(merged_hidden).view(-1, dp.T - 1, dp.u_dim)

            # Unpool back to full [K, T, Ns, 3]
            inv_map = merged.inv_map
            if bool((inv_map >= 0).all().item()):
                valid_mask = None
                gather_inv = inv_map.reshape(-1)
            elif drop_unpool == "nearest" and merged.coord.numel() > 0:
                fill_inv = inv_map.clone()
                for k in range(K):
                    miss = fill_inv[k] < 0
                    kept = ~miss
                    if bool(miss.any().item()) and bool(kept.any().item()):
                        dists_nn = torch.cdist(
                            sc0[miss].float(),
                            sc0[kept].float(),
                            p=2.0,
                            compute_mode="use_mm_for_euclid_dist",
                        )
                        fill_inv[k, miss] = fill_inv[k, kept][dists_nn.argmin(dim=-1)]
                valid_mask = None if bool((fill_inv >= 0).all().item()) else (fill_inv >= 0)
                gather_inv = fill_inv.clamp_min(0).reshape(-1)
            else:
                valid_mask = inv_map >= 0
                gather_inv = inv_map.clamp_min(0).reshape(-1)

            dyn_full = dyn_merged[gather_inv].view(K, Ns, dp.T - 1, 3).permute(0, 2, 1, 3)
            var_full = var_merged[gather_inv].view(K, Ns, dp.T - 1, dp.u_dim).permute(0, 2, 1, 3)
            pred_norm = torch.cat(
                (torch.zeros(K, 1, Ns, 3, device=dyn_full.device, dtype=dyn_full.dtype), dyn_full),
                dim=1,
            )
            log_var = torch.cat(
                (torch.zeros(K, 1, Ns, dp.u_dim, device=var_full.device, dtype=var_full.dtype), var_full),
                dim=1,
            )
            pred = model.unnormalize(pred_norm)
            if valid_mask is not None and not bool(valid_mask.all().item()):
                pred = pred * valid_mask.unsqueeze(1).unsqueeze(-1).to(pred.dtype)
                pred_norm = model.normalize(pred)

        scene_flows = sc0.view(1, 1, Ns, 3) + pred

    if ev_end is not None:
        ev_end.record()

    out = {
        "scene_relative_norm": pred_norm,
        "scene_relative": pred,
        "scene_flows": scene_flows,
        "log_var": log_var,
        "fg_mask": fg_mask_k,
        "merge_stats": {
            "fg_tokens": float(merged.fg_counts.float().mean()),
            "super_tokens": float(merged.super_counts.float().mean()),
            "scene_tokens": float(merged.scene_counts.float().mean()),
            "scene_token_ratio": float(merged.scene_counts.float().mean() / max(1, Ns)),
        },
    }
    if ev_start is not None:
        out["_events"] = (ev_start, ev_fused, ev_merged, ev_end)
    return out
