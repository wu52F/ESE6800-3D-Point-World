"""Inference-time scene-point selection with an exact budget and mandatory queries."""

import math

import torch

from .query_points import (
    InsufficientPointsError,
    _integer,
    _local_generator,
    _real,
    _sample_strata,
    _validate_distances,
)


MODES = ("full", "uniform", "action_hard", "action_soft_exp")


def _validate_geometry(scene_points, robot_points):
    for points, name, dimensions in ((scene_points, "scene points", 2), (robot_points, "robot points", 3)):
        if not isinstance(points, torch.Tensor) or points.ndim != dimensions or points.shape[-1] != 3:
            shape = "[N, 3]" if dimensions == 2 else "[T, R, 3]"
            raise ValueError(f"{name} must be a tensor with shape {shape}")
        if not points.is_floating_point() or points.device.type not in ("cpu", "cuda"):
            raise ValueError(f"{name} must be floating-point coordinates on CPU or CUDA")
        if not torch.isfinite(points).all().item():
            raise ValueError(f"{name} must contain only finite coordinates")
    if scene_points.device != robot_points.device:
        raise ValueError("scene and robot points must be on the same device")
    if robot_points.shape[0] == 0 or robot_points.shape[1] == 0:
        raise ValueError("robot trajectory must contain at least one timestep and one point")


@torch.no_grad()
def compute_min_dist_to_robot_chunked(pts, robot_pts_seq, chunk_size=4096):
    """Minimum Euclidean distance to absolute robot positions in matching units.

    Both scene and flattened robot dimensions are chunked, bounding each distance
    matrix by ``chunk_size ** 2`` elements. FP16/BF16 inputs compute in FP32;
    a float64 input preserves float64 precision. Direct distance computation
    avoids the squared-norm cancellation of the matrix-multiplication shortcut.
    Empty scene pools return an empty distance tensor.
    """
    _validate_geometry(pts, robot_pts_seq)
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    dtype = torch.float64 if torch.float64 in (pts.dtype, robot_pts_seq.dtype) else torch.float32
    scene = pts.to(dtype=dtype)
    robot = robot_pts_seq.reshape(-1, 3).to(dtype=dtype)
    result = torch.empty(scene.shape[0], dtype=dtype, device=pts.device)
    for start in range(0, scene.shape[0], chunk_size):
        block = scene[start:start + chunk_size]
        closest = torch.full((block.shape[0],), float("inf"), device=pts.device, dtype=dtype)
        for robot_start in range(0, robot.shape[0], chunk_size):
            distances = torch.cdist(block, robot[robot_start:robot_start + chunk_size], p=2,
                                    compute_mode="donot_use_mm_for_euclid_dist")
            closest = torch.minimum(closest, distances.min(dim=1).values)
        result[start:start + block.shape[0]] = closest
    if not torch.isfinite(result).all().item():
        raise ValueError("Distance computation overflowed; check coordinate units or use float64 inputs")
    return result


def _validate_queries(q_indices, count, device):
    integer_types = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if not isinstance(q_indices, torch.Tensor) or q_indices.ndim != 1 or q_indices.dtype not in integer_types:
        raise ValueError("q_indices must be a one-dimensional integer tensor")
    if q_indices.device != device:
        raise ValueError("query indices and scene points must be on the same device")
    queries = q_indices.to(dtype=torch.long)
    if (queries < 0).any().item() or (queries >= count).any().item():
        raise ValueError("query indices are outside the scene-point pool")
    if queries.unique().numel() != queries.numel():
        raise ValueError("query indices must be unique")
    return queries


@torch.no_grad()
def allocate_point_budget(
    scene_pts_t0,
    robot_pts_seq,
    q_indices,
    budget_ratio,
    mode,
    contact_radius=0.1,
    near_fraction=0.7,
    tau=0.06,
    gamma=0.85,
    seed=0,
    distances=None,
):
    """Return ascending original point indices for an exact scene-point budget.

    All queries count toward ``floor(budget_ratio * N)`` and are retained. A
    smaller budget raises ``InsufficientPointsError`` rather than expanding it.
    Hard sampling allocates ``round(near_fraction * remaining_budget)`` near the
    action, then transfers stratum shortages. Soft sampling draws without
    replacement with weights ``(1-gamma) + gamma * exp(-distance/tau)``. Requiring
    ``gamma < 1`` preserves a positive background floor.

    Cached ``distances`` must describe this exact scene/action pair in meters;
    their provenance is the caller's responsibility. Seeds reproduce samples
    on the same device/software stack, not necessarily across CPU and CUDA.
    """
    _validate_geometry(scene_pts_t0, robot_pts_seq)
    count = scene_pts_t0.shape[0]
    queries = _validate_queries(q_indices, count, scene_pts_t0.device)
    if mode not in MODES:
        raise ValueError(f"Unknown sampling mode {mode!r}; expected one of {MODES}")
    budget_ratio = _real(budget_ratio, "budget_ratio")
    contact_radius = _real(contact_radius, "contact_radius")
    near_fraction = _real(near_fraction, "near_fraction")
    tau = _real(tau, "tau")
    gamma = _real(gamma, "gamma")
    if not 0 < budget_ratio <= 1:
        raise ValueError("budget_ratio must be in (0, 1]")
    if mode == "full" and budget_ratio != 1.0:
        raise ValueError("full mode requires budget_ratio=1.0")
    if contact_radius <= 0 or tau <= 0:
        raise ValueError("contact_radius and tau must be positive")
    if not 0 <= near_fraction <= 1:
        raise ValueError("near_fraction must be in [0, 1]")
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1) to retain a positive background floor")
    generator = _local_generator(scene_pts_t0.device, seed)
    if distances is not None:
        _validate_distances(distances, count=count, device=scene_pts_t0.device)

    target = math.floor(count * budget_ratio)
    if target < queries.numel():
        raise InsufficientPointsError(f"Exact budget {target} is smaller than the {queries.numel()} mandatory queries")
    if target == count:
        return torch.arange(count, dtype=torch.long, device=scene_pts_t0.device)
    remaining_budget = target - queries.numel()
    if remaining_budget == 0:
        return queries.sort().values
    available = torch.ones(count, dtype=torch.bool, device=scene_pts_t0.device)
    available[queries] = False
    remaining = available.nonzero(as_tuple=True)[0]

    if mode == "uniform":
        permutation = torch.randperm(remaining.numel(), generator=generator, device=remaining.device)
        chosen = remaining[permutation[:remaining_budget]]
    else:
        if distances is None:
            context_distances = compute_min_dist_to_robot_chunked(scene_pts_t0[remaining], robot_pts_seq)
        else:
            context_distances = distances[remaining]
        # FP32 avoids FP16 weight underflow; preserve supplied FP64 distances.
        context_distances = context_distances.to(dtype=torch.float64 if context_distances.dtype == torch.float64 else torch.float32)
        if mode == "action_hard":
            desired_near = round(remaining_budget * near_fraction)
            chosen = _sample_strata(remaining, context_distances, remaining_budget,
                                    desired_near, contact_radius, generator)
        else:
            weights = (1.0 - gamma) + gamma * torch.exp(-context_distances / tau)
            sampled = torch.multinomial(weights, remaining_budget, replacement=False, generator=generator)
            chosen = remaining[sampled]
    return torch.cat((queries, chosen)).sort().values
