"""World-frame coordinate advection, stitched multi-chunk GT, and 3D Chamfer metrics."""

from __future__ import annotations

import torch

from experiment.evaluate import score_queries
from experiment.pointworld_adapter import model_inputs
from experiment.query_points import compute_min_dist_to_robot_chunked

SCENE_FEAT_XYZ_SLICE = slice(0, 3)
SCENE_FEAT_RGB_SLICE = slice(3, 6)
SCENE_FEAT_NORMAL_SLICE = slice(6, 9)
SCENE_FEAT_GRIPPER_SLICE = slice(9, 20)
SCENE_FEAT_DIST2ROBOT_SLICE = slice(20, 31)


def uncenter_to_world(centered: torch.Tensor, shift_amount: torch.Tensor) -> torch.Tensor:
    """Invert transforms.center_shift (`centered = world + __shift_amount__`)."""
    return centered.float() - shift_amount.float()


def recenter_for_chunk(
    world_scene0: torch.Tensor, world_robot_seq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-center world scene and robot clouds using exact release `center_shift` convention."""
    s0 = world_scene0.float()
    rseq = world_robot_seq.float()
    comb_center = torch.cat([s0, rseq[0]], dim=0).mean(dim=0)
    return s0 - comb_center, rseq - comb_center, comb_center


def extract_initial_dino_features(model, in0: dict) -> torch.Tensor:
    """Extract per-point DINOv3 visual features `(1, Ns, C)` once from t=0 RGB-D cameras."""
    se_mod = model.scene_feature_encoder
    device = in0["scene_flows"].device
    domains = in0["__domain__"]
    model._current_domain_indices = torch.tensor(
        [model._domain_to_index[d] for d in domains], device=device, dtype=torch.long
    )
    cam_data = se_mod.scene_encoder._extract_camera_data(in0)
    return se_mod.scene_encoder(in0["scene_flows"][:, 0], in0["scene_exists"][:, 0], cam_data)


def build_advected_chunk_inputs(
    model,
    base_in0: dict,
    dino_feat0: torch.Tensor,
    world_scene_start: torch.Tensor,
    next_batch: dict,
    carried_normals: torch.Tensor | None = None,
    carried_rgb: torch.Tensor | None = None,
    stale_raw_enc_feat: torch.Tensor | None = None,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Assemble leak-free Chunk m>=1 inputs by advecting geometry and carrying t=0 visual tokens."""
    Ns = base_in0["scene_flows"].shape[2]
    T = next_batch["robot_flows"].shape[1]
    shift_m = next_batch["__shift_amount__"][0].float()
    r_world = uncenter_to_world(next_batch["robot_flows"][0], shift_m)
    sc_cent, rc_cent, comb_center = recenter_for_chunk(world_scene_start, r_world)

    # Align centered xyz inside robot_features[..., :3] to the new comb_center
    r_feat = next_batch["robot_features"].clone().float()
    r_feat[..., :3] = r_feat[..., :3] + (-shift_m - comb_center).view(1, 1, 1, 3)

    in_m = {
        "scene_flows": sc_cent.view(1, 1, Ns, 3),
        "scene_features": base_in0["scene_features"][:, :1].clone(),
        "scene_exists": base_in0["scene_exists"][:, :1],
        "robot_flows": rc_cent.unsqueeze(0),
        "robot_features": r_feat,
        "robot_exists": next_batch["robot_exists"],
        "__domain__": next_batch["__domain__"],
    }

    if stale_raw_enc_feat is not None:
        return in_m, stale_raw_enc_feat, comb_center

    raw_sf = base_in0["scene_features"][:, 0].clone().float()  # (1, Ns, 31)
    raw_sf[0, :, SCENE_FEAT_XYZ_SLICE] = sc_cent
    if carried_rgb is not None:
        raw_sf[0, :, SCENE_FEAT_RGB_SLICE] = carried_rgb.float()
    if carried_normals is not None:
        raw_sf[0, :, SCENE_FEAT_NORMAL_SLICE] = carried_normals.float()
    raw_sf[0, :, SCENE_FEAT_GRIPPER_SLICE] = (
        next_batch["scene_features"][0, 0, 0, SCENE_FEAT_GRIPPER_SLICE]
        .float()
        .view(1, -1)
        .expand(Ns, -1)
    )
    r_ex = next_batch["robot_exists"][0].bool()
    nr = rc_cent.shape[1]
    if Ns * nr <= 2_500_000 and r_ex.all(dim=1).any():
        dists = torch.cdist(sc_cent.unsqueeze(0).expand(T, -1, -1), rc_cent)  # (T, Ns, Nr)
        valid_r = r_ex.unsqueeze(1).expand(-1, Ns, -1)
        dists = dists.masked_fill(~valid_r, float("inf"))
        d2r_mat = dists.min(dim=-1).values  # (T, Ns)
        empty_t = ~r_ex.any(dim=1)
        if empty_t.any():
            d2r_mat = torch.where(empty_t.unsqueeze(1), torch.zeros_like(d2r_mat), d2r_mat)
        raw_sf[0, :, SCENE_FEAT_DIST2ROBOT_SLICE] = d2r_mat.transpose(0, 1)
    else:
        d2r_steps = [
            compute_min_dist_to_robot_chunked(
                sc_cent,
                rc_cent[t],
                robot_exists=r_ex[t],
                chunk_size=2048,
            )
            for t in range(T)
        ]
        raw_sf[0, :, SCENE_FEAT_DIST2ROBOT_SLICE] = torch.stack(d2r_steps, dim=-1)

    model._current_domain_indices = torch.tensor(
        [model._domain_to_index[d] for d in next_batch["__domain__"]],
        device=sc_cent.device,
        dtype=torch.long,
    )
    se_mod = model.scene_feature_encoder
    norm_raw = model.normalize_scene_features(raw_sf)
    cat = torch.cat(
        [
            se_mod.scene_encoder_norm(dino_feat0.to(norm_raw.dtype)),
            se_mod.scene_raw_norm(se_mod.scene_raw_feat_proj(norm_raw)),
        ],
        dim=-1,
    )
    enc_feat = se_mod.scene_proj(cat)
    in_m["scene_features"] = raw_sf.unsqueeze(1)
    return in_m, enc_feat, comb_center


def _valid_chunk_end_mask(batch: dict) -> torch.Tensor:
    """Boolean mask `(Ns,)` of points valid, supervised, and confidence-filtered at t=10.

    Note: ``scene_filter_mask[:, 0]`` corresponds to the dummy ``log_var[:, 0] = 0``
    context placeholder and is intentionally excluded by upstream ``tester.py`` and
    ``evaluate.py`` (`[0, 1:]`). Only ``t=10`` confidence filtering is meaningful.
    """
    m0 = batch["scene_exists"][0, 0].bool() & batch["scene_supervised_mask"][0, 0].bool()
    m10 = batch["scene_exists"][0, 10].bool() & batch["scene_supervised_mask"][0, 10].bool()
    if "scene_filter_mask" in batch:
        fm = batch["scene_filter_mask"]
        m10 = m10 & fm[0, 10].bool()
    return m0 & m10


def stitch_multichunk_gt(
    chunk_batches: list[dict],
    match_radius_m: float = 0.015,
    active_mover_threshold_m: float = 0.015,
) -> dict:
    """Track Chunk-0 initial valid points continuously forward across consecutive 10-step chunks.

    Also records `semi_oracle_transfers` mapping each Chunk m>=1's point cloud back to the
    nearest valid Chunk-0 point so visual-advection ablation matches Chunk-m cloud density.
    """
    M = len(chunk_batches)
    w_chunks = []
    v_chunks = []
    for b in chunk_batches:
        shift = b["__shift_amount__"][0].float()
        w_chunks.append(uncenter_to_world(b["gt_scene_flows"][0], shift))  # (11, Ns_m, 3)
        v_chunks.append(_valid_chunk_end_mask(b))

    Ns0 = w_chunks[0].shape[1]
    device = w_chunks[0].device

    alive = v_chunks[0].clone()
    gt_positions = {0: w_chunks[0][0].clone(), 10: w_chunks[0][10].clone()}
    boundary_v1 = {}
    boundary_v3 = {}
    matched_idx_per_chunk = {0: torch.arange(Ns0, device=device)}
    boundary_v1[10] = w_chunks[0][10] - w_chunks[0][9]
    boundary_v3[10] = (w_chunks[0][10] - w_chunks[0][7]) / 3.0

    # For visual-advection density-matched semi-oracle: map each Chunk m point to Chunk 0 index
    semi_oracle_c0_idx = {}
    semi_oracle_valid = {}
    cum_to_c0 = torch.arange(Ns0, device=device)

    for m in range(1, M):
        valid_m_idx = torch.where(v_chunks[m])[0]
        cur_end = gt_positions[10 * m]
        # Track Chunk-0 initial points forward across boundary 10*m
        new_pos = cur_end.clone()
        new_alive = alive.clone()
        new_v1 = torch.zeros_like(cur_end)
        new_v3 = torch.zeros_like(cur_end)

        alive_idx = torch.where(alive)[0]
        if alive_idx.numel() > 0 and valid_m_idx.numel() > 0:
            d, nn = torch.cdist(cur_end[alive_idx], w_chunks[m][0, valid_m_idx]).min(dim=1)
            ok = d < match_radius_m
            ok_idx = alive_idx[ok]
            fail_idx = alive_idx[~ok]
            j_match = valid_m_idx[nn[ok]]
            delta_m = w_chunks[m][10, j_match] - w_chunks[m][0, j_match]
            new_pos[ok_idx] = cur_end[ok_idx] + delta_m
            new_alive[fail_idx] = False
            new_v1[ok_idx] = w_chunks[m][10, j_match] - w_chunks[m][9, j_match]
            new_v3[ok_idx] = (w_chunks[m][10, j_match] - w_chunks[m][7, j_match]) / 3.0
            m_map = torch.full((Ns0,), -1, dtype=torch.long, device=device)
            m_map[ok_idx] = j_match
            matched_idx_per_chunk[m] = m_map
        else:
            new_alive.zero_()
            matched_idx_per_chunk[m] = torch.full((Ns0,), -1, dtype=torch.long, device=device)

        gt_positions[10 * (m + 1)] = new_pos
        alive = new_alive
        boundary_v1[10 * (m + 1)] = new_v1
        boundary_v3[10 * (m + 1)] = new_v3

        # Map Chunk m's points back to previous chunk's end cloud for Semi-Oracle visual advection
        prev_valid_idx = torch.where(v_chunks[m - 1])[0]
        if prev_valid_idx.numel() > 0 and cum_to_c0.numel() > 0:
            d_rev, nn_rev = torch.cdist(w_chunks[m][0], w_chunks[m - 1][10, prev_valid_idx]).min(dim=1)
            src_prev = prev_valid_idx[nn_rev]
            mapped_c0 = cum_to_c0[src_prev]
            semi_oracle_valid[m] = (d_rev < 0.03) & (mapped_c0 >= 0)
            cum_to_c0_next = torch.where(semi_oracle_valid[m], mapped_c0, torch.full_like(mapped_c0, -1))
            semi_oracle_c0_idx[m] = cum_to_c0_next
            cum_to_c0 = cum_to_c0_next
        else:
            semi_oracle_valid[m] = torch.zeros(w_chunks[m].shape[1], dtype=torch.bool, device=device)
            semi_oracle_c0_idx[m] = torch.full((w_chunks[m].shape[1],), -1, dtype=torch.long, device=device)
            cum_to_c0 = semi_oracle_c0_idx[m]

        # Recompute alive mask per horizon cleanly
        # Wait: gt_positions keys already track cumulative stitched points; store alive mask at each H!
        if m == 1:
            alive_at_h = {10: v_chunks[0].clone(), 20: alive.clone()}
        else:
            alive_at_h[10 * (m + 1)] = alive.clone()

    if M == 1:
        alive_at_h = {10: v_chunks[0].clone()}

    # Build active mover masks at each horizon H (points valid up to H whose total displacement > threshold)
    mover_mask_at_h = {}
    for m in range(M):
        H = 10 * (m + 1)
        al = alive_at_h[H]
        disp = (gt_positions[H] - gt_positions[0]).norm(dim=-1)
        mover_mask_at_h[H] = al & (disp > active_mover_threshold_m)

    # Full-horizon survival mask across ALL M chunks
    all_alive = alive_at_h[10 * M]
    return {
        "w_chunks": w_chunks,
        "v_chunks": v_chunks,
        "gt_positions": gt_positions,
        "alive_at_h": alive_at_h,
        "all_alive": all_alive,
        "mover_mask_at_h": mover_mask_at_h,
        "boundary_v1": boundary_v1,
        "boundary_v3": boundary_v3,
        "semi_oracle_c0_idx": semi_oracle_c0_idx,
        "semi_oracle_valid": semi_oracle_valid,
    }


def stitch_multichunk_gt_dense(
    chunk_batches: list[dict],
    match_radius_m: float = 0.025,
    true_mover_threshold_m: float = 0.05,
    static_threshold_m: float = 0.015,
) -> dict:
    """Stitch full `(11, Ns0, 3)` GT trajectories per chunk for dense supervision and fixed-cohort audit."""
    M = len(chunk_batches)
    w_chunks = []
    v_chunks = []
    for b in chunk_batches:
        shift = b["__shift_amount__"][0].float()
        w_chunks.append(uncenter_to_world(b["gt_scene_flows"][0], shift))
        v_chunks.append(_valid_chunk_end_mask(b))

    Ns0 = w_chunks[0].shape[1]
    device = w_chunks[0].device

    alive = v_chunks[0].clone()
    gt_trajs = [w_chunks[0].clone()]
    gt_positions = {0: w_chunks[0][0].clone(), 10: w_chunks[0][10].clone()}
    alive_at_h = {10: alive.clone()}

    for m in range(1, M):
        valid_m_idx = torch.where(v_chunks[m])[0]
        cur_end = gt_positions[10 * m]
        traj_m = cur_end.unsqueeze(0).expand(w_chunks[m].shape[0], -1, -1).clone()
        new_alive = alive.clone()

        alive_idx = torch.where(alive)[0]
        if alive_idx.numel() > 0 and valid_m_idx.numel() > 0:
            d, nn = torch.cdist(cur_end[alive_idx], w_chunks[m][0, valid_m_idx]).min(dim=1)
            ok = d < match_radius_m
            ok_idx = alive_idx[ok]
            fail_idx = alive_idx[~ok]
            j_match = valid_m_idx[nn[ok]]
            delta_seq = w_chunks[m][:, j_match] - w_chunks[m][0:1, j_match]
            traj_m[:, ok_idx] = cur_end[ok_idx].unsqueeze(0) + delta_seq
            new_alive[fail_idx] = False
        else:
            new_alive.zero_()

        gt_trajs.append(traj_m)
        alive = new_alive
        gt_positions[10 * (m + 1)] = traj_m[-1].clone()
        alive_at_h[10 * (m + 1)] = alive.clone()

    all_alive = alive_at_h[10 * M]
    disp_full = (gt_positions[10 * M] - gt_positions[0]).norm(dim=-1)
    true_mover_mask = all_alive & (disp_full > true_mover_threshold_m)
    mover_mask_at_h = {}
    static_mask_at_h = {}
    for m in range(M):
        H = 10 * (m + 1)
        al = alive_at_h[H]
        disp = (gt_positions[H] - gt_positions[0]).norm(dim=-1)
        mover_mask_at_h[H] = al & (disp > static_threshold_m)
        static_mask_at_h[H] = al & (disp <= static_threshold_m)

    return {
        "w_chunks": w_chunks,
        "v_chunks": v_chunks,
        "gt_trajs": gt_trajs,
        "gt_positions": gt_positions,
        "alive_at_h": alive_at_h,
        "all_alive": all_alive,
        "true_mover_mask": true_mover_mask,
        "mover_mask_at_h": mover_mask_at_h,
        "static_mask_at_h": static_mask_at_h,
    }


@torch.no_grad()
def bidirectional_chamfer_cm(pred_world: torch.Tensor, gt_world: torch.Tensor, chunk_size: int = 2048) -> float | None:
    """Compute symmetric bidirectional nearest-neighbor Chamfer distance in centimeters."""
    p = pred_world.float()
    g = gt_world.float()
    if p.shape[0] == 0 or g.shape[0] == 0:
        return None

    min_p2g = []
    for s in range(0, p.shape[0], chunk_size):
        min_p2g.append(torch.cdist(p[s : s + chunk_size], g).min(dim=1).values)
    d_p2g = torch.cat(min_p2g, dim=0).mean()

    min_g2p = []
    for s in range(0, g.shape[0], chunk_size):
        min_g2p.append(torch.cdist(g[s : s + chunk_size], p).min(dim=1).values)
    d_g2p = torch.cat(min_g2p, dim=0).mean()
    return float(0.5 * (d_p2g + d_g2p) * 100.0)


@torch.no_grad()
def audit_boundary_velocity_cosine(
    gt_data: dict, active_step_thresh_m: float = 0.015
) -> dict:
    """Measure cosine similarity between boundary velocity v_{10m} and next-chunk GT displacement."""
    M = len(gt_data["w_chunks"])
    cos1_vals, cos3_vals = [], []
    per_boundary = {}
    for m in range(1, M):
        H_prev, H_next = 10 * m, 10 * (m + 1)
        al = gt_data["alive_at_h"][H_next]
        next_disp = gt_data["gt_positions"][H_next] - gt_data["gt_positions"][H_prev]
        mov = al & (next_disp.norm(dim=-1) > active_step_thresh_m)
        if mov.sum() == 0:
            continue
        v1 = gt_data["boundary_v1"][H_prev][mov]
        v3 = gt_data["boundary_v3"][H_prev][mov]
        dx = next_disp[mov]
        valid1 = v1.norm(dim=-1) > 1e-4
        valid3 = v3.norm(dim=-1) > 1e-4
        c1 = torch.nn.functional.cosine_similarity(v1[valid1], dx[valid1], dim=-1) if valid1.any() else None
        c3 = torch.nn.functional.cosine_similarity(v3[valid3], dx[valid3], dim=-1) if valid3.any() else None
        if c1 is not None:
            cos1_vals.extend(c1.tolist())
        if c3 is not None:
            cos3_vals.extend(c3.tolist())
        per_boundary[str(H_prev)] = {
            "cos1_mean": float(c1.mean()) if c1 is not None else None,
            "cos3_mean": float(c3.mean()) if c3 is not None else None,
            "active_points": int(mov.sum()),
        }
    return {
        "cos1_mean": float(sum(cos1_vals) / len(cos1_vals)) if cos1_vals else None,
        "cos3_mean": float(sum(cos3_vals) / len(cos3_vals)) if cos3_vals else None,
        "per_boundary": per_boundary,
    }


@torch.no_grad()
def evaluate_chain_stageA(
    model,
    chunk_batches: list[dict],
    match_radius_m: float = 0.015,
    active_mover_threshold_m: float = 0.015,
    use_bf16: bool = True,
) -> dict:
    """Evaluate all Stage A multi-chunk modes and metrics on one 10*M-step episode chain."""
    M = len(chunk_batches)
    gt = stitch_multichunk_gt(
        chunk_batches, match_radius_m=match_radius_m, active_mover_threshold_m=active_mover_threshold_m
    )
    b0 = chunk_batches[0]
    Ns0 = b0["scene_flows"].shape[2]
    device = b0["scene_flows"].device
    shift0 = b0["__shift_amount__"][0].float()

    in0 = model_inputs(b0, torch.arange(Ns0, device=device))
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)

    # Workspace corridor mask at t=0 (known robot action corridor R_{0..10M} without future scene leakage)
    r_all_world = torch.cat(
        [uncenter_to_world(b["robot_flows"][0], b["__shift_amount__"][0]).reshape(-1, 3) for b in chunk_batches],
        dim=0,
    )
    ws_init_mask0 = gt["v_chunks"][0] & (compute_min_dist_to_robot_chunked(gt["w_chunks"][0][0], r_all_world) < 0.25)

    with amp_ctx:
        dino_feat0 = extract_initial_dino_features(model, in0)
        enc_feat0 = model.scene_feature_encoder(in0)
        out0 = model(in0, training=False, encoded_scene_feat0=enc_feat0)
    pred_w10 = uncenter_to_world(out0["scene_flows"][0, 10], shift0)

    # Track world coordinates for each open-loop mode across chunks
    preds_by_mode: dict[str, dict[int, torch.Tensor]] = {
        "zero_motion": {10: gt["w_chunks"][0][0]},
        "truncated_hold_10": {10: pred_w10},
        "zero_shot_stale_raw_features": {10: pred_w10},
        "zero_shot_kinematic_advection": {10: pred_w10},
        "oracle_fresh_camera_upper_bound": {10: pred_w10},
    }

    # Precompute semi-oracle chunk outputs cleanly
    semi_oracle_deltas: dict[int, torch.Tensor] = {}

    cur_stale = pred_w10
    cur_kin = pred_w10
    for m in range(1, M):
        H = 10 * (m + 1)
        bm = chunk_batches[m]
        shift_m = bm["__shift_amount__"][0].float()
        preds_by_mode["zero_motion"][H] = gt["w_chunks"][0][0]
        preds_by_mode["truncated_hold_10"][H] = pred_w10

        with amp_ctx:
            # 1. Zero-shot stale raw features
            in_stale, enc_stale, cc_stale = build_advected_chunk_inputs(
                model, in0, dino_feat0, cur_stale, bm, stale_raw_enc_feat=enc_feat0
            )
            out_stale = model(in_stale, training=False, encoded_scene_feat0=enc_stale)
            cur_stale = out_stale["scene_flows"][0, 10].float() + cc_stale
            preds_by_mode["zero_shot_stale_raw_features"][H] = cur_stale

            # 2. Zero-shot kinematic advection (recomputed xyz, gripper_open, dist2robot + advected t=0 DINOv3)
            in_kin, enc_kin, cc_kin = build_advected_chunk_inputs(model, in0, dino_feat0, cur_kin, bm)
            out_kin = model(in_kin, training=False, encoded_scene_feat0=enc_kin)
            cur_kin = out_kin["scene_flows"][0, 10].float() + cc_kin
            preds_by_mode["zero_shot_kinematic_advection"][H] = cur_kin

            # 3. Oracle fresh RGB-D camera upper bound on Chunk m
            Nsm = bm["scene_flows"].shape[2]
            in_ora = model_inputs(bm, torch.arange(Nsm, device=device))
            out_ora = model(in_ora, training=False)
            ora_delta = (out_ora["scene_flows"][0, 10] - bm["scene_flows"][0, 0]).float()

            # 4. Semi-oracle: real W_m[0] geometry + advected t=0 DINOv3 (tests visual persistence loss cleanly)
            c0_idx = gt["semi_oracle_c0_idx"][m]
            c0_ok = gt["semi_oracle_valid"][m]
            safe_idx = c0_idx.clamp(min=0)
            adv_dino_m = torch.where(
                c0_ok.view(1, Nsm, 1),
                dino_feat0.index_select(1, safe_idx),
                torch.zeros((1, Nsm, dino_feat0.shape[-1]), device=device, dtype=dino_feat0.dtype),
            )
            adv_raw_m = in_ora["scene_features"][:, 0].clone().float()
            # Carry t=0 rgb and normals for matched points (recompute only xyz, gripper_open, dist2robot are already exact in in_ora!)
            src_sf0 = in0["scene_features"][0, 0]
            adv_raw_m[0, c0_ok, SCENE_FEAT_RGB_SLICE] = src_sf0[c0_idx[c0_ok], SCENE_FEAT_RGB_SLICE].float()
            adv_raw_m[0, c0_ok, SCENE_FEAT_NORMAL_SLICE] = src_sf0[c0_idx[c0_ok], SCENE_FEAT_NORMAL_SLICE].float()
            norm_adv_m = model.normalize_scene_features(adv_raw_m)
            se_mod = model.scene_feature_encoder
            enc_semi = se_mod.scene_proj(
                torch.cat(
                    [
                        se_mod.scene_encoder_norm(adv_dino_m.to(norm_adv_m.dtype)),
                        se_mod.scene_raw_norm(se_mod.scene_raw_feat_proj(norm_adv_m)),
                    ],
                    dim=-1,
                )
            )
            out_semi = model(in_ora, training=False, encoded_scene_feat0=enc_semi)
            semi_delta = (out_semi["scene_flows"][0, 10] - bm["scene_flows"][0, 0]).float()
            semi_oracle_deltas[m] = (ora_delta, semi_delta)

    # Compute stitched mover L2 error, full-cloud Chamfer, and workspace Chamfer per mode & horizon
    metrics_by_mode: dict[str, dict[str, dict[str, float | None]]] = {}
    for mode in [
        "zero_motion",
        "truncated_hold_10",
        "zero_shot_stale_raw_features",
        "zero_shot_kinematic_advection",
        "semi_oracle_gt_coord_advection",
        "oracle_fresh_camera_upper_bound",
    ]:
        metrics_by_mode[mode] = {}
        for m in range(M):
            H = 10 * (m + 1)
            mov = gt["mover_mask_at_h"][H]
            gt_H = gt["gt_positions"][H]
            v0 = gt["v_chunks"][0]
            vm = gt["v_chunks"][m]
            gt_cloud_H = gt["w_chunks"][m][10][vm]
            ws_gt_mask = vm & (compute_min_dist_to_robot_chunked(gt["w_chunks"][m][0], r_all_world) < 0.25)

            if mode in ("oracle_fresh_camera_upper_bound", "semi_oracle_gt_coord_advection"):
                if m == 0:
                    pred_step = pred_w10
                    l2_cm = float((pred_step[mov] - gt_H[mov]).norm(dim=-1).mean() * 100.0) if mov.any() else None
                    full_ch = bidirectional_chamfer_cm(pred_step[v0], gt_cloud_H)
                    ws_ch = bidirectional_chamfer_cm(pred_step[ws_init_mask0], gt["w_chunks"][m][10][ws_gt_mask])
                else:
                    # Single-chunk incremental mover error from GT W_m[0] AND exact chunk-end Chamfer
                    ora_d, semi_d = semi_oracle_deltas[m]
                    delta_use = ora_d if mode == "oracle_fresh_camera_upper_bound" else semi_d
                    pred_m_end = gt["w_chunks"][m][0] + delta_use
                    # Match Chunk-m active movers (>1.5 cm within Chunk m or cumulative)
                    gt_d_m = gt["w_chunks"][m][10] - gt["w_chunks"][m][0]
                    mov_m = vm & (gt_d_m.norm(dim=-1) > active_mover_threshold_m)
                    l2_cm = (
                        float((pred_m_end[mov_m] - gt["w_chunks"][m][10][mov_m]).norm(dim=-1).mean() * 100.0)
                        if mov_m.any()
                        else None
                    )
                    full_ch = bidirectional_chamfer_cm(pred_m_end[vm], gt_cloud_H)
                    ws_ch = bidirectional_chamfer_cm(pred_m_end[ws_gt_mask], gt["w_chunks"][m][10][ws_gt_mask])
            else:
                pred_step = preds_by_mode[mode][H]
                l2_cm = float((pred_step[mov] - gt_H[mov]).norm(dim=-1).mean() * 100.0) if mov.any() else None
                full_ch = bidirectional_chamfer_cm(pred_step[v0], gt_cloud_H)
                ws_ch = bidirectional_chamfer_cm(pred_step[ws_init_mask0], gt["w_chunks"][m][10][ws_gt_mask])

            metrics_by_mode[mode][str(H)] = {
                "stitched_mover_l2_cm": l2_cm,
                "full_chamfer_cm": full_ch,
                "workspace_chamfer_cm": ws_ch,
                "mover_count": int(mov.sum()),
            }

    return {
        "metrics_by_mode": metrics_by_mode,
        "velocity_audit": audit_boundary_velocity_cosine(gt, active_step_thresh_m=active_mover_threshold_m),
        "survivor_counts": {str(10 * (m + 1)): int(gt["alive_at_h"][10 * (m + 1)].sum()) for m in range(M)},
    }
