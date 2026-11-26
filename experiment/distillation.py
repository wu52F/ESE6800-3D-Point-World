"""Stage D: Differentiable mixed-resolution self-distillation for PointWorld PTv3.

Adapts a lightweight (~130K, <0.3% of PTv3) in-place parameter subset inside
``model.dynamics_predictor`` (all LayerNorms, FiLM modulations, embedding stem,
shallow enc0/enc1/dec0/dec1 post-SubMConv3d linear projections & biases, and the
final dynamics head linear layer) under frozen Stage C routed 1.5 cm / 4-6 cm
inputs so predictions match the frozen 100% Full-Cloud Teacher with zero extra
inference latency.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import segment_csr

from .factorized_inference import (
    _autocast_ctx,
    _sync_domain_indices,
)
from .sparse_coalesce import _align_output
from .token_merger import (
    _compute_origin_per_candidate,
    _normalize_fg_mask,
    merge_scene_tokens_batched,
)


class DifferentiableSparseCoalesce:
    """Differentiable mean-voxel SubMConv3d wrapper for Student distillation.

    Mirrors ``DeterministicSparseConvolution``'s ``segment_csr`` voxel-mean
    coalescing with autograd enabled. Because ``spconv.SubMConv3d`` omits
    ``grad_fn`` when ``training=False``, this context sets ``SubMConv3d``
    modules to ``train(True)`` while pinning all ``DropPath`` and ``Dropout``
    modules to ``eval()`` so Student rollouts remain deterministic.
    """

    def __init__(self, model: nn.Module) -> None:
        import spconv.pytorch as spconv

        self.model = model
        self._convolution_type = spconv.SubMConv3d
        self._tensor_type = spconv.SparseConvTensor
        self._originals: list[tuple[nn.Module, bool, object, bool]] = []
        self._eval_pinned: list[tuple[nn.Module, bool]] = []

    def __enter__(self):
        if self._originals:
            raise RuntimeError("DifferentiableSparseCoalesce context is already active")
        conv_modules = [m for m in self.model.modules() if isinstance(m, self._convolution_type)]
        if not conv_modules:
            raise ValueError("No spconv.SubMConv3d instances found")
        for module in conv_modules:
            if getattr(module.forward, "_mean_coalesced_sparse_forward", False):
                raise RuntimeError("Sparse-coalescing contexts must not overlap")

        drop_modules = [
            m
            for m in self.model.modules()
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) or "DropPath" in m.__class__.__name__
        ]
        try:
            for dm in drop_modules:
                self._eval_pinned.append((dm, bool(dm.training)))
                dm.train(False)
            for module in conv_modules:
                was_training = bool(module.training)
                module.train(True)
                original = module.forward
                self._originals.append(
                    (module, "forward" in vars(module), vars(module).get("forward"), was_training)
                )
                module.forward = self._make_forward(original)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for module, had_instance, original, was_training in reversed(self._originals):
            if had_instance:
                module.forward = original
            elif "forward" in vars(module):
                delattr(module, "forward")
            module.train(was_training)
        self._originals.clear()

        for dm, was_training in reversed(self._eval_pinned):
            dm.train(was_training)
        self._eval_pinned.clear()
        return False

    def _make_forward(self, original):
        tensor_type = self._tensor_type

        def forward(input, add_input=None):
            if add_input is not None:
                raise ValueError("Mean-coalesced sparse convolution does not support add_input")
            if not isinstance(input, tensor_type) or input.is_quantized:
                raise ValueError("Expected a non-quantized spconv.SparseConvTensor")
            indices, features = input.indices, input.features
            if indices.ndim != 2 or indices.shape[1] != 4 or indices.shape[0] != features.shape[0]:
                raise ValueError("Expected aligned sparse features and batch/xyz index rows")

            unique, inverse, counts = torch.unique(
                indices, sorted=True, dim=0, return_inverse=True, return_counts=True
            )
            if indices.shape[0] == unique.shape[0]:
                return original(input)

            order = torch.argsort(inverse, stable=True)
            pointers = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            mean_features = segment_csr(features.index_select(0, order), pointers, reduce="mean")
            temporary = tensor_type(
                mean_features,
                unique,
                input.spatial_shape,
                input.batch_size,
                force_algo=input.force_algo,
            )
            output = original(temporary)
            if output.spatial_shape != input.spatial_shape or output.batch_size != input.batch_size:
                raise RuntimeError("SubMConv3d changed the sparse spatial extent")
            aligned = _align_output(output, unique)
            expanded = aligned.index_select(0, inverse)
            return input.replace_feature(expanded)

        forward._mean_coalesced_sparse_forward = True
        return forward


def select_mixedres_param_names(
    model: nn.Module,
    adapt_shallow_cpe: bool = True,
    adapt_head_last: bool = True,
) -> list[str]:
    """Identify lightweight density-sensitive parameters inside ``dynamics_predictor``.

    Covers:
      1. All ``nn.LayerNorm`` parameters inside ``dynamics_predictor``,
      2. ``skip_film_gamma/beta`` and ``robot_film_gamma/beta``,
      3. ``predictor_model.embedding.stem`` parameters,
      4. (Optional) Shallow ``enc0/enc1/dec0/dec1`` ``cpe[1]`` Linear + ``cpe[0].bias``
         which directly straddle the 1.5 cm <-> 4/6 cm boundary,
      5. (Optional) Final linear layer of ``dynamics_head``.
    Never selects ``DINOv3``, ``scene_feature_encoder``, ``robot_proj``, or ``SubMConv3d.weight``.
    """
    dp = model.dynamics_predictor
    modules = dict(dp.named_modules())
    selected: list[str] = []
    shallow_stages = ("enc.enc0.", "enc.enc1.", "dec.dec0.", "dec.dec1.")

    for name, param in dp.named_parameters():
        mod_name = name.rsplit(".", 1)[0] if "." in name else ""
        mod = modules.get(mod_name)
        is_ln = isinstance(mod, nn.LayerNorm)
        is_film = name in (
            "skip_film_gamma",
            "skip_film_beta",
            "robot_film_gamma",
            "robot_film_beta",
        )
        is_stem = name.startswith("predictor_model.embedding.stem.")
        is_shallow_cpe = False
        if adapt_shallow_cpe and any(st in name for st in shallow_stages):
            is_shallow_cpe = (".cpe.1." in name) or name.endswith(".cpe.0.bias")
        is_head_last = adapt_head_last and name.startswith("dynamics_head.1.")

        if is_ln or is_film or is_stem or is_shallow_cpe or is_head_last:
            selected.append(f"dynamics_predictor.{name}")
    return selected


def configure_mixedres_student(
    model: nn.Module,
    adapt_shallow_cpe: bool = True,
    adapt_head_last: bool = True,
) -> tuple[list[tuple[str, nn.Parameter]], dict[str, torch.Tensor]]:
    """Freeze entire model except the selected density-adaptation Student subset.

    Sets ``model.eval()`` so stochastic DropPath/Dropout never perturbs rollouts,
    and returns ``(trainable_named_params, theta0_snapshot)`` for L2-SP anchoring.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    target_names = set(
        select_mixedres_param_names(
            model,
            adapt_shallow_cpe=adapt_shallow_cpe,
            adapt_head_last=adapt_head_last,
        )
    )
    if not target_names:
        raise ValueError("No trainable Stage D Student parameters matched model.dynamics_predictor")

    named_trainable: list[tuple[str, nn.Parameter]] = []
    theta0: dict[str, torch.Tensor] = {}
    for full_name, param in model.named_parameters():
        if full_name in target_names:
            param.requires_grad_(True)
            named_trainable.append((full_name, param))
            theta0[full_name] = param.detach().clone()
    return named_trainable, theta0


def student_merged_rollout_train(
    model: nn.Module,
    domain: str,
    scene_coord0: torch.Tensor,
    scene_exists0: torch.Tensor,
    scene_feat0: torch.Tensor,
    fg_mask_k: torch.Tensor,
    robot_flows_k: torch.Tensor,
    robot_features_k: torch.Tensor,
    robot_exists_k: torch.Tensor,
    coarse_voxel_size: float | None = 0.06,
    preserve_full_origin: bool = True,
    use_bf16: bool = True,
    model_seed: int | None = 42,
) -> dict:
    """Differentiable Stage B/C mixed-resolution PTv3 + head rollout for Student training."""
    K, T, Nr, _ = robot_flows_k.shape
    sc0 = scene_coord0[0] if scene_coord0.ndim == 3 else scene_coord0
    ex0 = scene_exists0[0] if scene_exists0.ndim == 2 else scene_exists0
    Ns = sc0.shape[0]
    device = sc0.device

    _sync_domain_indices(model, [domain] * K)

    with torch.no_grad():
        fg_mask = _normalize_fg_mask(fg_mask_k, K, Ns, device)
        if not bool(ex0.all().item()):
            fg_mask = fg_mask & ex0.unsqueeze(0)
        valid_sc = sc0[ex0].float()
        scene_min = valid_sc.amin(dim=0) if valid_sc.numel() > 0 else torch.zeros(3, device=device)

        with _autocast_ctx(device, use_bf16):
            robot_feat_norm = model.normalize_robot_features(robot_features_k)
            with torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext():
                robot_raw = model.robot_proj(robot_feat_norm.float())
                time_emb = model.time_embed(model.time_steps.view(1, T)).unsqueeze(2).expand(K, T, Nr, -1)
                robot_feat = robot_raw + time_emb + model.robot_type_emb.view(1, 1, 1, -1)

    dp = model.dynamics_predictor
    with _autocast_ctx(device, use_bf16):
        merged = merge_scene_tokens_batched(
            sc0,
            scene_feat0,
            fg_mask=fg_mask,
            coarse_voxel_size=coarse_voxel_size,
            origin_min=scene_min if preserve_full_origin else None,
        )

        rob_ex_flat = robot_exists_k.reshape(K, T * Nr)
        rob_k, rob_idx = rob_ex_flat.nonzero(as_tuple=True)
        rob_coord = robot_flows_k.reshape(K, T * Nr, 3)[rob_k, rob_idx].float()
        rob_feat_valid = robot_feat.reshape(K, T * Nr, dp.in_c)[rob_k, rob_idx]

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

            # Use scatter_reduce so autograd propagates cleanly through max robot summary.
            has_rob = rob_ex_flat.any(dim=1)
            robot_summary = torch.full((K, dp.in_c), -1e9, device=point.feat.device, dtype=torch.float32)
            if rob_k.numel() > 0:
                robot_summary.scatter_reduce_(
                    0,
                    rob_k.unsqueeze(-1).expand(-1, dp.in_c),
                    robot_out_feat,
                    reduce="amax",
                    include_self=True,
                )
            if not bool(has_rob.all().item()):
                robot_summary = torch.where(has_rob.unsqueeze(-1), robot_summary, torch.zeros_like(robot_summary))
            robot_modulated = (
                robot_summary * dp.robot_film_gamma.view(1, dp.in_c)
                + dp.robot_film_beta.view(1, dp.in_c)
            )[merged.batch]

            merged_hidden = scene_out_feat + skip_modulated + robot_modulated
            dyn_merged = dp.dynamics_head(merged_hidden).view(-1, dp.T - 1, 3)

            inv_map = merged.inv_map
            valid_mask = None if bool((inv_map >= 0).all().item()) else (inv_map >= 0)
            gather_inv = inv_map.clamp_min(0).reshape(-1)
            dyn_full = dyn_merged[gather_inv].view(K, Ns, dp.T - 1, 3).permute(0, 2, 1, 3)

            pred_norm = torch.cat(
                (torch.zeros(K, 1, Ns, 3, device=dyn_full.device, dtype=dyn_full.dtype), dyn_full),
                dim=1,
            )
            pred = model.unnormalize(pred_norm)
            if valid_mask is not None and not bool(valid_mask.all().item()):
                pred = pred * valid_mask.unsqueeze(1).unsqueeze(-1).to(pred.dtype)

        scene_flows = sc0.view(1, 1, Ns, 3) + pred

    return {
        "scene_relative": pred,
        "scene_flows": scene_flows,
        "fg_tokens": float(merged.fg_counts.float().mean().item()),
        "super_tokens": float(merged.super_counts.float().mean().item()),
        "scene_tokens": float(merged.scene_counts.float().mean().item()),
    }


def compute_self_distillation_loss(
    student_rel_m: torch.Tensor,
    teacher_rel_m: torch.Tensor,
    scene_exists0: torch.Tensor,
    fg_mask_k: torch.Tensor,
    trainable_named_params: list[tuple[str, nn.Parameter]],
    theta0_snapshot: dict[str, torch.Tensor],
    *,
    gt_rel_m0: torch.Tensor | None = None,
    gt_valid0: torch.Tensor | None = None,
    mover_threshold_cm: float = 1.5,
    mover_weight: float = 6.0,
    fg_weight: float = 2.0,
    huber_delta_cm: float = 1.5,
    gt_anchor_weight: float = 0.15,
    anchor_l2_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted trajectory distillation + GT anchor + L2-SP parameter anchoring loss."""
    s_cm = student_rel_m[:, 1:].float() * 100.0  # (K, T-1, Ns, 3)
    t_cm = teacher_rel_m[:, 1:].float() * 100.0  # (K, T-1, Ns, 3)
    K, Tm1, Ns, _ = s_cm.shape

    ex0 = scene_exists0.view(1, 1, Ns, 1).bool()
    fg = fg_mask_k.view(K, 1, Ns, 1).bool()

    t_max_disp_cm = torch.linalg.vector_norm(t_cm, dim=-1).amax(dim=1, keepdim=True).unsqueeze(-1)  # (K, 1, Ns, 1)
    is_mover = t_max_disp_cm >= float(mover_threshold_cm)

    weights = torch.where(fg, torch.full_like(t_max_disp_cm, float(fg_weight)), torch.ones_like(t_max_disp_cm))
    weights = torch.where(is_mover, torch.full_like(weights, float(mover_weight)), weights)
    weights = weights * ex0.to(weights.dtype)
    weights_3d = weights.expand(K, Tm1, Ns, 3)

    per_elem = F.smooth_l1_loss(s_cm, t_cm, reduction="none", beta=float(huber_delta_cm))
    denom = weights_3d.sum().clamp_min(1.0)
    distill_loss = (per_elem * weights_3d).sum() / denom

    gt_loss = s_cm.new_tensor(0.0)
    if gt_rel_m0 is not None and gt_valid0 is not None and float(gt_anchor_weight) > 0.0:
        valid_mask = gt_valid0.bool() & torch.isfinite(gt_rel_m0).all(dim=-1)
        if bool(valid_mask.any().item()):
            gt_cm = gt_rel_m0.float() * 100.0
            s_k0_cm = s_cm[0]
            gt_disp = torch.linalg.vector_norm(gt_cm, dim=-1).amax(dim=0, keepdim=True)
            gt_w = torch.where(
                gt_disp >= float(mover_threshold_cm),
                torch.full_like(gt_disp, float(mover_weight)),
                torch.ones_like(gt_disp),
            ) * valid_mask.to(s_k0_cm.dtype)
            gt_err = F.smooth_l1_loss(
                s_k0_cm[valid_mask], gt_cm[valid_mask], reduction="none", beta=float(huber_delta_cm)
            )
            gt_w_elem = gt_w[valid_mask].unsqueeze(-1).expand_as(gt_err)
            gt_loss = (gt_err * gt_w_elem).sum() / gt_w_elem.sum().clamp_min(1.0)

    anchor_loss = s_cm.new_tensor(0.0)
    if float(anchor_l2_weight) > 0.0 and trainable_named_params:
        diffs = [(param.float() - theta0_snapshot[name].float()).pow(2).sum() for name, param in trainable_named_params]
        total_elems = max(1, sum(int(param.numel()) for _, param in trainable_named_params))
        # Scale by parameter count mean-square * 1e3 so L2-SP magnitude stays well-conditioned in cm units.
        anchor_loss = (torch.stack(diffs).sum() / float(total_elems)) * 1000.0

    total_loss = (
        distill_loss
        + float(gt_anchor_weight) * gt_loss
        + float(anchor_l2_weight) * anchor_loss
    )
    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "distill_loss": float(distill_loss.detach().item()),
        "gt_loss": float(gt_loss.detach().item()),
        "anchor_loss": float(anchor_loss.detach().item()),
    }
    return total_loss, metrics


def save_distilled_adapter(
    path: str | Path,
    model: nn.Module,
    param_names: list[str],
    metadata: dict | None = None,
) -> Path:
    """Save only the adapted parameter subset (< 1 MB) for zero-overhead inference loading."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    param_map = dict(model.named_parameters())
    missing = [n for n in param_names if n not in param_map]
    if missing:
        raise KeyError(f"Unknown parameter names in save_distilled_adapter: {missing[:5]}")

    adapter_state = {name: param_map[name].detach().cpu().clone() for name in param_names}
    payload = {
        "schema_version": 1,
        "param_count": sum(int(t.numel()) for t in adapter_state.values()),
        "param_names": list(param_names),
        "state_dict": adapter_state,
        "metadata": metadata or {},
    }
    torch.save(payload, out)
    return out


def load_distilled_adapter(path: str | Path, model: nn.Module) -> tuple[dict[str, torch.Tensor], dict]:
    """Load and apply Stage D adapted weights onto ``model`` in-place, returning originals."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    adapter_sd: dict[str, torch.Tensor] = payload["state_dict"]
    param_map = dict(model.named_parameters())

    missing = [n for n in adapter_sd if n not in param_map]
    if missing:
        raise KeyError(f"Distilled adapter keys missing in model: {missing[:5]}")

    originals: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, tensor in adapter_sd.items():
            target = param_map[name]
            originals[name] = target.detach().clone()
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
    return originals, payload.get("metadata", {})


@contextmanager
def applied_distilled_adapter(model: nn.Module, path: str | Path):
    """Temporarily apply Stage D distilled weights to ``model`` and restore originals on exit."""
    originals, metadata = load_distilled_adapter(path, model)
    param_map = dict(model.named_parameters())
    try:
        yield metadata
    finally:
        with torch.no_grad():
            for name, orig in originals.items():
                param_map[name].copy_(orig.to(device=param_map[name].device, dtype=param_map[name].dtype))
