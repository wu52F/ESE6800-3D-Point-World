"""Stage A: Observation-action algebraic factorization and batched K-action rollout.

Separates action-invariant t=0 visual encoding (DINOv3 + 3D-2D projection +
static geometry projection) from per-candidate kinematics delta and executes
all K candidate actions in parallel through PTv3 + spconv while preserving
100% of full-arm robot tokens.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

STATIC_SCENE_DIM = 9
GRIPPER_OPEN_START = 9
GRIPPER_OPEN_END = 20
DIST2ROBOT_START = 20
DIST2ROBOT_END = 31


@dataclass
class ObservationCache:
    """Action-invariant observation features cached once per camera frame."""

    scene_coord0: torch.Tensor       # (1, Ns, 3)
    scene_exists0: torch.Tensor      # (1, Ns) bool
    vis_proj: torch.Tensor           # (1, Ns, C)
    raw_proj_stat: torch.Tensor      # (1, Ns, C)
    mean_act: torch.Tensor           # (1, 1, 22)
    sigma_act: torch.Tensor          # (1, 1, 22)
    domain: str
    use_bf16: bool
    vis_norm: torch.Tensor | None = None             # (1, Ns, C)
    dino_semantic_norm: torch.Tensor | None = None   # (1, Ns, D_dino) silhouette-imputed L2-norm
    scene_static_raw: torch.Tensor | None = None     # (1, Ns, 9)
    affinity_nbr_idx: torch.Tensor | None = None     # (Ns, K_aff) int64 precomputed hubs
    affinity_nbr_weight: torch.Tensor | None = None  # (Ns, K_aff) float/bf16 affinity weights
    anchor_vox_inv: torch.Tensor | None = None       # (Ns,) int64 coarse 8.5 cm cell IDs
    anchor_num_cells: int = 0
    scene_valid_count: int = 0


@torch.no_grad()
def _impute_missing_dino_features(
    scene_coord0: torch.Tensor,
    dino_norm: torch.Tensor,
    scene_exists0: torch.Tensor,
    impute_radius_m: float = 0.08,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Fill silhouette points with zero DINOv3 vectors from nearest valid neighbor <= 8 cm."""
    sc0 = (scene_coord0[0] if scene_coord0.ndim == 3 else scene_coord0).float()
    ex0 = scene_exists0.view(sc0.shape[0]).to(dtype=torch.bool)
    dn = (dino_norm[0] if dino_norm.ndim == 3 else dino_norm).float().clone()

    has_d = ex0 & (dn.norm(dim=-1) > 0.5)
    miss = ex0 & (~has_d)
    if bool(has_d.any().item()) and bool(miss.any().item()):
        valid_pts = sc0[has_d]
        valid_feat = dn[has_d]
        miss_idx = miss.nonzero(as_tuple=True)[0]
        miss_pts = sc0[miss_idx]
        for start in range(0, miss_idx.numel(), chunk_size):
            end = min(start + chunk_size, miss_idx.numel())
            d_blk = torch.cdist(miss_pts[start:end], valid_pts, p=2.0, compute_mode="use_mm_for_euclid_dist")
            nn_d, nn_i = d_blk.min(dim=-1)
            fill = torch.where(
                (nn_d <= float(impute_radius_m)).unsqueeze(-1),
                valid_feat[nn_i],
                torch.zeros_like(valid_feat[nn_i]),
            )
            dn[miss_idx[start:end]] = fill
    dn = torch.where(ex0.unsqueeze(-1), dn, torch.zeros_like(dn))
    return dn.unsqueeze(0) if dino_norm.ndim == 3 else dn


@torch.no_grad()
def build_observation_affinity_graph(
    scene_coord0: torch.Tensor,
    dino_semantic_norm: torch.Tensor,
    scene_exists0: torch.Tensor | None = None,
    hub_voxel_m: float = 0.035,
    affinity_radius_m: float = 0.26,
    distance_decay_m: float = 0.45,
    cosine_threshold: float = 0.80,
    cosine_midpoint: float = 0.82,
    cosine_temp: float = 0.035,
    k_aff: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sparse O(1) t=0 semantic-spatial hub neighbor table (Ns, K_aff)."""
    sc0 = (scene_coord0[0] if scene_coord0.ndim == 3 else scene_coord0).float()
    dino = (dino_semantic_norm[0] if dino_semantic_norm.ndim == 3 else dino_semantic_norm).float()
    Ns = sc0.shape[0]
    device = sc0.device

    ex0 = scene_exists0.view(Ns).to(device=device, dtype=torch.bool) if scene_exists0 is not None else torch.ones(Ns, device=device, dtype=torch.bool)
    has_d = ex0 & (dino.norm(dim=-1) > 0.5)
    valid_idx = has_d.nonzero(as_tuple=True)[0]
    if valid_idx.numel() <= 1:
        return torch.zeros((Ns, 0), dtype=torch.long, device=device), torch.zeros((Ns, 0), dtype=torch.float32, device=device)

    if Ns <= 512 or float(hub_voxel_m) <= 0:
        hub_idx = valid_idx
    else:
        origin = sc0[valid_idx].amin(dim=0, keepdim=True)
        vc = torch.div((sc0[valid_idx] - origin).clamp_min(0.0), float(hub_voxel_m), rounding_mode="trunc").long().clamp(0, 65535)
        keys = (vc[:, 0] << 32) | (vc[:, 1] << 16) | vc[:, 2]
        _, inv, _ = torch.unique(keys, sorted=True, return_inverse=True, return_counts=True)
        num_vox = int(inv.max().item()) + 1
        hub_pos = torch.zeros(num_vox, dtype=torch.long, device=device)
        hub_pos.scatter_(0, inv, torch.arange(valid_idx.numel(), device=device, dtype=torch.long))
        hub_idx = valid_idx[hub_pos]

    dists = torch.cdist(sc0, sc0[hub_idx], p=2.0, compute_mode="use_mm_for_euclid_dist")  # (Ns, M_hub)
    if dino.is_cuda:
        dino_bf16 = dino.to(torch.bfloat16)
        cos_sim = torch.matmul(dino_bf16, dino_bf16[hub_idx].T).float()
    else:
        cos_sim = torch.matmul(dino, dino[hub_idx].T)  # (Ns, M_hub)
    edge_mask = (
        (dists > 1e-6)
        & (dists <= float(affinity_radius_m))
        & (cos_sim >= float(cosine_threshold))
        & has_d.unsqueeze(-1)
    )
    cos_w = torch.sigmoid((cos_sim - float(cosine_midpoint)) / float(cosine_temp))
    weights = torch.where(
        edge_mask,
        cos_w * torch.exp(-dists / float(distance_decay_m)),
        torch.zeros_like(cos_sim),
    )

    k_keep = min(int(k_aff), int(hub_idx.numel()))
    top_w, top_pos = torch.topk(weights, k=k_keep, dim=1, largest=True, sorted=False)
    nbr_idx = hub_idx[top_pos]
    return nbr_idx, top_w


@torch.no_grad()
def build_anchor_voxel_map(
    scene_coord0: torch.Tensor,
    anchor_voxel_m: float = 0.085,
) -> tuple[torch.Tensor, int]:
    """Precompute coarse 3D cell indices (Ns,) once at t=0 for sync-free stratified anchors."""
    sc0 = (scene_coord0[0] if scene_coord0.ndim == 3 else scene_coord0).float()
    if sc0.numel() == 0 or float(anchor_voxel_m) <= 0:
        return torch.zeros(sc0.shape[0], dtype=torch.long, device=sc0.device), 0
    origin = sc0.amin(dim=0, keepdim=True)
    vc = torch.div((sc0 - origin).clamp_min(0.0), float(anchor_voxel_m), rounding_mode="trunc").long().clamp(0, 65535)
    vox_keys = (vc[:, 0] << 32) | (vc[:, 1] << 16) | vc[:, 2]
    _, vox_inv, _ = torch.unique(vox_keys, sorted=True, return_inverse=True, return_counts=True)
    num_cells = int(vox_inv.max().item()) + 1 if vox_inv.numel() > 0 else 0
    return vox_inv, num_cells


def _sync_domain_indices(model, domains: list[str]) -> torch.Tensor:
    idx = torch.tensor(
        [model._domain_to_index[d] for d in domains],
        device=model.device,
        dtype=torch.long,
    )
    model._current_domain_indices = idx
    return idx


def _autocast_ctx(device: torch.device, use_bf16: bool):
    if use_bf16 and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def compute_per_step_dist2robot(
    scene_coord0: torch.Tensor,
    robot_flows_k: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute per-timestep Euclidean distance from scene points to K robot trajectories.

    Args:
        scene_coord0: (Ns, 3) initial scene coordinates in meters.
        robot_flows_k: (K, T, Nr, 3) full-arm robot point trajectories.
        chunk_size: scene chunk size to bound intermediate cdist memory.

    Returns:
        (K, Ns, T) tensor matching SceneFeatureEncoder's dist2robot[0:T] order.
    """
    if scene_coord0.ndim != 2 or scene_coord0.shape[-1] != 3:
        raise ValueError(f"Expected scene_coord0 [Ns, 3], got {tuple(scene_coord0.shape)}")
    if robot_flows_k.ndim != 4 or robot_flows_k.shape[-1] != 3:
        raise ValueError(f"Expected robot_flows_k [K, T, Nr, 3], got {tuple(robot_flows_k.shape)}")

    K, T, Nr, _ = robot_flows_k.shape
    Ns = scene_coord0.shape[0]
    dtype = torch.float32
    scene = scene_coord0.to(dtype=dtype)
    robot = robot_flows_k.to(dtype=dtype)  # (K, T, Nr, 3)

    out = torch.empty((K, Ns, T), device=scene_coord0.device, dtype=dtype)
    # Reshape robot into (K*T, Nr, 3) and broadcast scene -> batched cdist when small,
    # or chunk over scene points to prevent peak VRAM spikes.
    robot_bt = robot.reshape(K * T, Nr, 3)
    for start in range(0, Ns, chunk_size):
        end = min(start + chunk_size, Ns)
        sc_blk = scene[start:end].unsqueeze(0).expand(K * T, -1, -1)  # (K*T, blk, 3)
        dists = torch.cdist(
            sc_blk, robot_bt, p=2.0, compute_mode="use_mm_for_euclid_dist"
        )  # (K*T, blk, Nr)
        min_d = dists.min(dim=-1).values.view(K, T, end - start).permute(0, 2, 1)  # (K, blk, T)
        out[:, start:end, :] = min_d
    return out


def compute_flow_derivatives_torch(flows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch match to upstream transforms.compute_flow_derivatives along time dim=1."""
    if flows.ndim != 4 or flows.shape[-1] != 3:
        raise ValueError(f"Expected flows [K, T, Nr, 3], got {tuple(flows.shape)}")
    K, T, Nr, _ = flows.shape

    def _diff(arr: torch.Tensor) -> torch.Tensor:
        d = torch.zeros_like(arr)
        if T >= 2:
            d[:, 0] = arr[:, 1] - arr[:, 0]
            if T >= 3:
                d[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
                d[:, -1] = arr[:, -1] - arr[:, -2]
        return d

    vel = _diff(flows)
    acc = _diff(vel) if T >= 3 else torch.zeros_like(flows)
    return vel, acc


@torch.no_grad()
def build_candidate_action_batch(
    single_inputs: dict,
    num_candidates: int,
    seed: int = 42,
    max_yaw_deg: float = 18.0,
    translation_scale_range: tuple[float, float] = (0.7, 1.3),
    gripper_toggle_prob: float = 0.35,
) -> dict:
    """Build K candidate actions sharing exact t=0 robot pose while varying future trajectories.

    Candidate k=0 is identical to the clip's original trajectory. All candidates
    retain 100% of full-arm robot tokens.
    """
    if num_candidates < 1:
        raise ValueError("num_candidates must be >= 1")

    sc_coord0 = single_inputs["scene_flows"][0, 0]       # (Ns, 3)
    sc_feat0 = single_inputs["scene_features"][0, 0]     # (Ns, 31)
    r_flows0 = single_inputs["robot_flows"]              # (1, T, Nr, 3)
    r_feats0 = single_inputs["robot_features"]           # (1, T, Nr, 16)
    r_exists0 = single_inputs["robot_exists"]            # (1, T, Nr)
    _, T, Nr, _ = r_flows0.shape
    device = r_flows0.device

    r_flows_k = r_flows0.expand(num_candidates, -1, -1, -1).clone()
    r_feats_k = r_feats0.expand(num_candidates, -1, -1, -1).clone()
    r_exists_k = r_exists0.expand(num_candidates, -1, -1).clone()
    sc_feat_k = sc_feat0.unsqueeze(0).expand(num_candidates, -1, -1).clone()  # (K, Ns, 31)
    gripper_open_k = sc_feat_k[:, 0, GRIPPER_OPEN_START:GRIPPER_OPEN_END].clone()  # (K, T)

    if num_candidates > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        pivot = r_flows0[0, 0].mean(dim=0, keepdim=True)  # (1, 3) at t=0
        t_frac = torch.linspace(0.0, 1.0, T, device=device, dtype=r_flows0.dtype).view(T, 1, 1)
        rel_r0 = r_flows0[0] - r_flows0[0, :1]  # (T, Nr, 3), zero at t=0
        base_normals = r_feats0[0, :, :, 6:9]   # (T, Nr, 3)

        lo_s, hi_s = float(translation_scale_range[0]), float(translation_scale_range[1])
        for k in range(1, num_candidates):
            yaw_deg = (2.0 * torch.rand((), generator=gen).item() - 1.0) * float(max_yaw_deg)
            scale = lo_s + (hi_s - lo_s) * torch.rand((), generator=gen).item()
            yaw_rad = math.radians(yaw_deg) * t_frac.squeeze(-1).squeeze(-1)  # (T,)
            cos_a = torch.cos(yaw_rad)
            sin_a = torch.sin(yaw_rad)

            # Rotate delta trajectory around t=0 robot centroid and scale displacement
            pts_k = r_flows0[0, :1] + scale * rel_r0  # exact match at t=0
            shifted = pts_k - pivot.unsqueeze(0)      # (T, Nr, 3)
            rx = cos_a[:, None] * shifted[..., 0] - sin_a[:, None] * shifted[..., 1] + pivot[0, 0]
            ry = sin_a[:, None] * shifted[..., 0] + cos_a[:, None] * shifted[..., 1] + pivot[0, 1]
            rz = shifted[..., 2] + pivot[0, 2]
            new_flows = torch.stack([rx, ry, rz], dim=-1)
            r_flows_k[k] = new_flows

            # Rotate robot normals consistently
            nx = cos_a[:, None] * base_normals[..., 0] - sin_a[:, None] * base_normals[..., 1]
            ny = sin_a[:, None] * base_normals[..., 0] + cos_a[:, None] * base_normals[..., 1]
            nz = base_normals[..., 2]
            new_normals = torch.stack([nx, ny, nz], dim=-1)

            # Optionally perturb gripper opening after t=0
            g_k = gripper_open_k[0].clone()
            if torch.rand((), generator=gen).item() < gripper_toggle_prob:
                toggle_t = int(torch.randint(1, T, (1,), generator=gen).item())
                g_k[toggle_t:] = 1.0 - g_k[toggle_t:]
            gripper_open_k[k] = g_k

            vel_k, acc_k = compute_flow_derivatives_torch(new_flows.unsqueeze(0))
            r_feats_k[k, :, :, 0:3] = new_flows
            r_feats_k[k, :, :, 6:9] = new_normals
            r_feats_k[k, :, :, 9] = g_k.view(T, 1).expand(T, Nr)
            r_feats_k[k, :, :, 10:13] = vel_k[0]
            r_feats_k[k, :, :, 13:16] = acc_k[0]

        dists_rest = compute_per_step_dist2robot(sc_coord0, r_flows_k[1:])  # (K-1, Ns, T)
        sc_feat_k[1:, :, GRIPPER_OPEN_START:GRIPPER_OPEN_END] = gripper_open_k[1:].unsqueeze(1).expand(-1, sc_coord0.shape[0], -1)
        sc_feat_k[1:, :, DIST2ROBOT_START:DIST2ROBOT_END] = dists_rest

    return {
        "robot_flows": r_flows_k,
        "robot_features": r_feats_k,
        "robot_exists": r_exists_k,
        "scene_features_action": sc_feat_k[:, :, GRIPPER_OPEN_START:DIST2ROBOT_END].contiguous(),  # (K, Ns, 22)
        "gripper_open": gripper_open_k,  # (K, T)
        "scene_features_full": sc_feat_k.unsqueeze(1).contiguous(),  # (K, 1, Ns, 31)
    }


@torch.no_grad()
def encode_observation_once(
    model,
    obs_inputs: dict,
    use_bf16: bool = True,
    cache_router_features: bool = False,
    affinity_cfg: dict | None = None,
    anchor_voxel_m: float = 0.085,
) -> ObservationCache:
    """Compute and cache action-invariant t=0 visual & static geometry projections once.

    When ``cache_router_features=True``, also captures the frozen final-layer
    DINOv3 semantic patch embeddings via a temporary forward pre-hook on
    ``scene_encoder.feat_proj`` (zero extra DINOv3 passes, zero upstream edits),
    imputes boundary points within 8 cm, and builds the O(1) sparse t=0 affinity graph.
    """
    if obs_inputs["scene_flows"].shape[0] != 1:
        raise ValueError("ObservationCache requires batch size 1 at observation encoding")
    domains = list(obs_inputs["__domain__"])
    dom_idx = _sync_domain_indices(model, domains)

    se = model.scene_feature_encoder
    se2d = se.scene_encoder
    scene_coord0 = obs_inputs["scene_flows"][:, 0]      # (1, Ns, 3)
    scene_exists0 = obs_inputs["scene_exists"][:, 0]    # (1, Ns)
    scene_feat_stat = obs_inputs["scene_features"][:, 0, :, :STATIC_SCENE_DIM]  # (1, Ns, 9)

    mean_all = model.scene_norm_mean[dom_idx].unsqueeze(1)  # (1, 1, 31)
    sigma_all = model.scene_norm_var[dom_idx].sqrt().unsqueeze(1)

    captured: list[torch.Tensor] = []
    hook_handle = None
    if cache_router_features and hasattr(se2d, "feat_proj"):
        def _capture_dino_hook(_module, hook_inputs):
            agg = hook_inputs[0]
            feat_last = agg[..., -1024:] if agg.shape[-1] >= 1024 else agg
            captured.append(feat_last.detach())

        hook_handle = se2d.feat_proj.register_forward_pre_hook(_capture_dino_hook)

    try:
        with _autocast_ctx(scene_coord0.device, use_bf16):
            camera_data = se2d._extract_camera_data(obs_inputs)
            vis_feat = se2d(scene_coord0, scene_exists0, camera_data)  # (1, Ns, C)
            vis_norm = se.scene_encoder_norm(vis_feat.to(scene_feat_stat.dtype))
            channels = model.channels
            vis_proj = F.linear(
                vis_norm,
                se.scene_proj.weight[:, :channels],
                se.scene_proj.bias,
            )

            stat_norm = (scene_feat_stat - mean_all[:, :, :STATIC_SCENE_DIM]) / sigma_all[:, :, :STATIC_SCENE_DIM]
            raw_proj_stat = F.linear(
                stat_norm,
                se.scene_raw_feat_proj.weight[:, :STATIC_SCENE_DIM],
                se.scene_raw_feat_proj.bias,
            )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    dino_semantic_norm = None
    cached_vis_norm = None
    cached_static = None
    affinity_nbr_idx = None
    affinity_nbr_weight = None
    anchor_vox_inv = None
    anchor_num_cells = 0
    scene_valid_count = 0
    if cache_router_features:
        cached_vis_norm = vis_norm
        cached_static = scene_feat_stat
        scene_valid_count = int(scene_exists0[0].sum().item())
        if captured:
            raw_dino = captured[0].float()
            raw_mag = raw_dino.norm(dim=-1, keepdim=True)
            dino_norm = torch.where(raw_mag > 1e-6, raw_dino / raw_mag.clamp_min(1e-6), torch.zeros_like(raw_dino))
        else:
            raw_vis = vis_norm.float()
            vis_mag = raw_vis.norm(dim=-1, keepdim=True)
            dino_norm = torch.where(vis_mag > 1e-6, raw_vis / vis_mag.clamp_min(1e-6), torch.zeros_like(raw_vis))
        dino_norm = _impute_missing_dino_features(scene_coord0, dino_norm, scene_exists0)

        acfg = affinity_cfg or {}
        affinity_nbr_idx, aff_w = build_observation_affinity_graph(
            scene_coord0=scene_coord0,
            dino_semantic_norm=dino_norm,
            scene_exists0=scene_exists0,
            hub_voxel_m=float(acfg.get("hub_voxel_m", 0.035)),
            affinity_radius_m=float(acfg.get("affinity_radius_m", 0.26)),
            distance_decay_m=float(acfg.get("distance_decay_m", 0.45)),
            cosine_threshold=float(acfg.get("cosine_threshold", 0.80)),
            cosine_midpoint=float(acfg.get("cosine_midpoint", 0.82)),
            cosine_temp=float(acfg.get("cosine_temp", 0.035)),
            k_aff=int(acfg.get("k_aff", 12)),
        )
        anchor_vox_inv, anchor_num_cells = build_anchor_voxel_map(scene_coord0, anchor_voxel_m=anchor_voxel_m)
        if use_bf16 and scene_coord0.device.type == "cuda":
            dino_semantic_norm = dino_norm.to(torch.bfloat16)
            affinity_nbr_weight = aff_w.to(torch.bfloat16)
        else:
            dino_semantic_norm = dino_norm
            affinity_nbr_weight = aff_w

    return ObservationCache(
        scene_coord0=scene_coord0,
        scene_exists0=scene_exists0,
        vis_proj=vis_proj,
        raw_proj_stat=raw_proj_stat,
        mean_act=mean_all[:, :, STATIC_SCENE_DIM:],
        sigma_act=sigma_all[:, :, STATIC_SCENE_DIM:],
        domain=domains[0],
        use_bf16=use_bf16,
        vis_norm=cached_vis_norm,
        dino_semantic_norm=dino_semantic_norm,
        scene_static_raw=cached_static,
        affinity_nbr_idx=affinity_nbr_idx,
        affinity_nbr_weight=affinity_nbr_weight,
        anchor_vox_inv=anchor_vox_inv,
        anchor_num_cells=anchor_num_cells,
        scene_valid_count=scene_valid_count,
    )


@torch.no_grad()
def fuse_action_scene_features(
    model,
    obs_cache: ObservationCache,
    robot_flows_k: torch.Tensor,
    gripper_open_k: torch.Tensor,
    action_scene_features_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute action-conditioned scene features (K, Ns, C) from cached observation terms."""
    K = robot_flows_k.shape[0]
    Ns = obs_cache.scene_coord0.shape[1]
    se = model.scene_feature_encoder
    channels = model.channels

    if action_scene_features_k is None:
        dists = compute_per_step_dist2robot(obs_cache.scene_coord0[0], robot_flows_k)  # (K, Ns, T)
        g_exp = gripper_open_k.unsqueeze(1).expand(-1, Ns, -1)
        action_scene_features_k = torch.cat([g_exp, dists], dim=-1)  # (K, Ns, 22)

    with _autocast_ctx(obs_cache.scene_coord0.device, obs_cache.use_bf16):
        act_norm = (action_scene_features_k - obs_cache.mean_act) / obs_cache.sigma_act
        raw_proj = obs_cache.raw_proj_stat + F.linear(
            act_norm,
            se.scene_raw_feat_proj.weight[:, STATIC_SCENE_DIM:],
            None,
        )
        raw_norm = se.scene_raw_norm(raw_proj)
        scene_feat0 = obs_cache.vis_proj + F.linear(
            raw_norm,
            se.scene_proj.weight[:, channels:],
            None,
        )
    return scene_feat0


def _aligned_grid_coords(
    coord: torch.Tensor,
    exists: torch.Tensor,
    grid_size: torch.Tensor,
) -> torch.Tensor:
    """Compute per-batch-item voxel coordinates so batching matches B=1 grid alignment."""
    B = coord.shape[0]
    chunks = []
    for k in range(B):
        ck = coord[k][exists[k]]
        gk = torch.div(ck - ck.min(dim=0).values, grid_size, rounding_mode="trunc").int()
        chunks.append(gk)
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def batched_action_rollout(
    model,
    obs_cache: ObservationCache,
    robot_flows_k: torch.Tensor,
    robot_features_k: torch.Tensor,
    robot_exists_k: torch.Tensor,
    gripper_open_k: torch.Tensor,
    action_scene_features_k: torch.Tensor | None = None,
    align_per_candidate_grid: bool = True,
    model_seed: int | None = 42,
    return_stage_events: bool = False,
) -> dict:
    """Run K candidate action trajectories in parallel through PTv3 using cached observation."""
    K, T, Nr, _ = robot_flows_k.shape
    device = obs_cache.scene_coord0.device
    domains = [obs_cache.domain] * K
    _sync_domain_indices(model, domains)

    ev_start = ev_fused = ev_end = None
    if return_stage_events and device.type == "cuda":
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_fused = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()

    scene_feat0 = fuse_action_scene_features(
        model,
        obs_cache,
        robot_flows_k,
        gripper_open_k,
        action_scene_features_k=action_scene_features_k,
    )  # (K, Ns, C)

    if ev_fused is not None:
        ev_fused.record()

    scene_coord0 = obs_cache.scene_coord0.expand(K, -1, -1)
    scene_exists0 = obs_cache.scene_exists0.expand(K, -1)
    Ns = scene_coord0.shape[1]

    with _autocast_ctx(device, obs_cache.use_bf16):
        robot_feat_norm = model.normalize_robot_features(robot_features_k)
        with torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext():
            robot_raw = model.robot_proj(robot_feat_norm.float())
            time_emb = model.time_embed(model.time_steps.view(1, T)).unsqueeze(2).expand(K, T, Nr, -1)
            robot_feat = robot_raw + time_emb + model.robot_type_emb.view(1, 1, 1, -1)

        dp = model.dynamics_predictor
        coord = torch.cat([scene_coord0, robot_flows_k.reshape(K, T * Nr, 3)], dim=1)
        feat = torch.cat([scene_feat0.to(robot_feat.dtype), robot_feat.reshape(K, T * Nr, dp.in_c)], dim=1)
        exists = torch.cat([scene_exists0, robot_exists_k.reshape(K, T * Nr)], dim=1)
        is_robot = torch.cat(
            [
                torch.zeros(K, Ns, 1, dtype=torch.bool, device=device),
                torch.ones(K, T * Nr, 1, dtype=torch.bool, device=device),
            ],
            dim=1,
        ).flatten()
        batch_idx = torch.arange(K, device=device).repeat_interleave(Ns + T * Nr)

        data_dict = {
            "coord": coord[exists],
            "feat": feat[exists],
            "batch": batch_idx[exists.flatten()],
            "is_robot": is_robot[exists.flatten()],
            "grid_size": dp._grid_size,
        }
        if align_per_candidate_grid:
            data_dict["grid_coord"] = _aligned_grid_coords(coord, exists, dp._grid_size)

        if model_seed is not None:
            torch.manual_seed(int(model_seed))

        point = dp.predictor_model(data_dict)

        with torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext():
            scene_mask = ~is_robot[exists.flatten()]
            robot_mask = is_robot[exists.flatten()]

            scene_feat_output = point.feat.new_zeros(K, Ns, dp.in_c)
            scene_feat_output[scene_exists0] = point.feat[scene_mask]

            skip_modulated = scene_feat0.float() * dp.skip_film_gamma + dp.skip_film_beta

            padded_robot_features = torch.zeros(K, T * Nr, dp.in_c, device=point.feat.device, dtype=torch.float32)
            padded_robot_features[robot_exists_k.reshape(K, T * Nr)] = point.feat[robot_mask].float()
            padded_robot_features = padded_robot_features.view(K, T, Nr, dp.in_c)

            robot_global_summaries = []
            for k in range(K):
                valid_rf = padded_robot_features[k][robot_exists_k[k]]
                if valid_rf.shape[0] > 0:
                    robot_global_summaries.append(valid_rf.max(dim=0, keepdim=True)[0])
                else:
                    robot_global_summaries.append(torch.zeros(1, dp.in_c, device=point.feat.device))
            robot_global_summary = torch.stack(robot_global_summaries, dim=0).expand(-1, Ns, -1)
            robot_modulated = robot_global_summary * dp.robot_film_gamma + dp.robot_film_beta

            padded_scene_feat = scene_feat_output.float() + skip_modulated + robot_modulated
            dynamics_partial = dp.dynamics_head(padded_scene_feat).view(K, Ns, dp.T - 1, 3).permute(0, 2, 1, 3)
            zeros_first = torch.zeros(K, 1, Ns, 3, device=dynamics_partial.device, dtype=dynamics_partial.dtype)
            pred_norm = torch.cat([zeros_first, dynamics_partial], dim=1)

            log_var_partial = dp.log_var_head(padded_scene_feat).view(K, Ns, dp.T - 1, dp.u_dim).permute(0, 2, 1, 3)
            zeros_var = torch.zeros(K, 1, Ns, dp.u_dim, device=log_var_partial.device, dtype=log_var_partial.dtype)
            log_var = torch.cat([zeros_var, log_var_partial], dim=1)

        pred = model.unnormalize(pred_norm)
        scene_flows = scene_coord0.unsqueeze(1) + pred

    if ev_end is not None:
        ev_end.record()

    out = {
        "scene_relative_norm": pred_norm,
        "scene_relative": pred,
        "scene_flows": scene_flows,
        "log_var": log_var,
    }
    if ev_start is not None:
        out["_events"] = (ev_start, ev_fused, ev_end)
    return out
