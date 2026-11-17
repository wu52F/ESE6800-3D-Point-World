"""Select fixed evaluation queries using initial geometry and known actions only."""

import math
from numbers import Integral, Real

import torch


class InsufficientPointsError(ValueError):
    """The requested query set or exact point budget cannot fit the point pool."""


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _local_generator(device, seed):
    seed = _integer(seed, "seed")
    if seed > 2**63 - 1:
        raise ValueError("seed must be <= 2**63 - 1")
    return torch.Generator(device=device).manual_seed(seed)


def _validate_distances(distances, count=None, device=None):
    if not isinstance(distances, torch.Tensor) or distances.ndim != 1 or not distances.is_floating_point():
        raise ValueError("distances must be a floating-point tensor with shape [N]")
    if distances.device.type not in ("cpu", "cuda"):
        raise ValueError("distances must be on CPU or CUDA")
    if count is not None and distances.numel() != count:
        raise ValueError(f"distances must contain exactly {count} values")
    if device is not None and distances.device != device:
        raise ValueError("distances and scene points must be on the same device")
    if not torch.isfinite(distances).all().item() or (distances < 0).any().item():
        raise ValueError("distances must be finite and nonnegative")


def _sample_strata(indices, distances, count, desired_near, radius, generator):
    """Draw without replacement, transferring shortages to the other stratum."""
    near = indices[distances < radius]
    far = indices[distances >= radius]
    near_count = min(desired_near, near.numel())
    far_count = min(count - desired_near, far.numel())
    remaining = count - near_count - far_count
    extra_near = min(remaining, near.numel() - near_count)
    near_count += extra_near
    far_count += remaining - extra_near

    def draw(pool, amount):
        if amount == 0:
            return pool[:0]
        return pool[torch.randperm(pool.numel(), generator=generator, device=pool.device)[:amount]]

    return torch.cat((draw(near, near_count), draw(far, far_count)))


@torch.no_grad()
def select_query_indices(distances, count=256, near_count=192, near_radius=0.1, seed=42):
    """Return ascending unique query indices, retaining the same set across methods.

    ``distances`` contains distances in meters from the initial scene points to
    the known action trajectory. The near stratum uses ``distance < near_radius``.
    Insufficient near/far capacity is transferred to the other stratum. A pool
    smaller than ``count`` raises ``InsufficientPointsError``; queries are never
    duplicated or silently dropped. Sampling uses a device-local generator and
    does not modify the global PyTorch random state.
    """
    _validate_distances(distances)
    count = _integer(count, "count")
    near_count = _integer(near_count, "near_count")
    near_radius = _real(near_radius, "near_radius")
    if near_count > count:
        raise ValueError("near_count must not exceed count")
    if near_radius <= 0:
        raise ValueError("near_radius must be positive")
    generator = _local_generator(distances.device, seed)
    if count > distances.numel():
        raise InsufficientPointsError(f"Query set needs {count} points, but the pool contains {distances.numel()}")
    indices = torch.arange(distances.numel(), device=distances.device, dtype=torch.long)
    return _sample_strata(indices, distances, count, near_count, near_radius, generator).sort().values
