"""Initial-observation-only inputs around the pinned PointWorld evaluator."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch


def _select_scene(sample, keep):
    n = sample['scene_flows'].shape[1]
    if not np.any(keep):
        raise ValueError('Initial scene point pool is empty')
    for key, value in list(sample.items()):
        if ('scene' in key and isinstance(value, np.ndarray)
                and value.ndim >= 2 and value.shape[1] == n):
            sample[key] = value[:, keep]
    return sample


def filter_initial_bounds(sample, bounds_min=(-3., -3., -3.), bounds_max=(3., 3., 3.)):
    """Use only t=0 geometry; future coordinates and validity never select inputs."""
    xyz = sample['scene_flows'][0]
    keep = (np.isfinite(xyz).all(axis=-1)
            & (xyz > np.asarray(bounds_min)).all(axis=-1)
            & (xyz < np.asarray(bounds_max)).all(axis=-1))
    sample['__out_of_bounds__'] = not bool(keep.all())
    return _select_scene(sample, keep)


@contextmanager
def initial_observation_pipeline():
    """Scope two replacements to loader construction/iteration with zero workers.

    The release test pipeline otherwise remains intact: camera selection, grid
    sampling, deterministic 12k cap, coordinate transforms and feature assembly.
    Sphere cropping is a training augmentation, not part of release evaluation.
    """
    from dataset_components import pipeline
    original_center = pipeline.center_shift
    original_filter = pipeline.filter_within_bounds

    def finite_center(sample):
        _select_scene(sample, np.isfinite(sample['scene_flows'][0]).all(axis=-1))
        if not np.isfinite(sample['robot_flows']).all():
            raise ValueError('Known robot action must contain finite absolute positions')
        return original_center(sample)

    pipeline.center_shift = finite_center
    pipeline.filter_within_bounds = filter_initial_bounds
    try:
        yield
    finally:
        pipeline.center_shift = original_center
        pipeline.filter_within_bounds = original_filter


def model_inputs(batch, indices):
    """Expose only initial scene data, known actions and camera observations.

    Targets, visibility, motion labels and expert masks remain outside the model.
    Batch size one avoids padded-point ambiguity in persistent point identities.
    """
    if batch['scene_flows'].shape[0] != 1:
        raise ValueError('The study adapter requires batch size one')
    result = {name: batch[name][:, :1].index_select(2, indices)
              for name in ('scene_flows', 'scene_features', 'scene_exists')}
    for name in ('robot_flows', 'robot_features', 'robot_exists', '__domain__'):
        result[name] = batch[name]
    for name, value in batch.items():
        if name.startswith('cam') and name.endswith(
                ('_initial_rgb', '_initial_depth', '_intrinsic', '_extrinsic', '_exists')):
            result[name] = value
    return result


def load_model(root: Path, device='cuda'):
    """Strictly load the same checkpoint contract as the established smoke test."""
    from arguments import parse_args
    from pointworld.base import BaseModel
    from pointworld.checkpoint_contract import apply_model_contract_to_args, read_checkpoint_contract

    weight_specs = json.loads((root / 'configs/checkpoints.lock.json').read_text())
    for name in ('pointworld', 'dinov3'):
        entry = weight_specs[name]
        path = root / entry['local_directory'] / entry['filename']
        if path.stat().st_size != entry['size_bytes'] or not (root / entry['upstream_path']).samefile(path):
            raise ValueError(f'{name} checkpoint size/link differs from the verified lock')
    spec = weight_specs['pointworld']
    weights = root / spec['local_directory'] / spec['filename']
    if weights.stat().st_size != spec['size_bytes']:
        raise ValueError('Checkpoint size differs from the verified lock')
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    contract, data_contract = read_checkpoint_contract(checkpoint, context='point budget study')
    args = parse_args(skip_command_line=True)
    apply_model_contract_to_args(args, contract, context='point budget study', explicit_cli_dests=set())
    args.domains = data_contract['domains']
    if args.domains != ['droid']:
        raise ValueError('This adapter currently supports the pinned small-droid model')
    args.norm_stats_path = str(root / 'PointWorld' / contract['norm_stats_path'])
    args.device, args.distributed, args.disable_compile, args.seed = device, False, True, 42
    args.batch_size, args.num_workers, args.eval_num_workers = 1, 0, 0
    args.data_dirs = [str(root / 'data/phase2/processed/wds_dev')]
    state = checkpoint['model']
    info = {'scene_features_dim': state['scene_feature_encoder.scene_raw_feat_proj.weight'].shape[1],
            'robot_features_dim': state['robot_proj.fc1.weight'].shape[1]}
    model = BaseModel(args, info)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, args, contract
