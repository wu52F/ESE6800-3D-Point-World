#!/usr/bin/env python3
"""Diagnose repeated original or mean-coalesced forwards on one development clip."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from check_environment import CACHE_DIRS, save_report

ROOT = Path(__file__).resolve().parents[1]


def run(cli):
    for key, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    sys.path[:0] = [str(ROOT), str(ROOT / 'PointWorld')]
    revision = subprocess.check_output(['git', '-C', str(ROOT / 'PointWorld'), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != json.loads((ROOT / 'configs/upstream.lock.json').read_text())['model']['revision']:
        raise ValueError('Upstream revision differs from lock')
    subprocess.run(['git', '-C', str(ROOT / 'PointWorld'), 'diff', '--quiet', 'HEAD', '--'], check=True)
    # The release robot mesh loader resolves assets against cwd.
    os.chdir(ROOT / 'PointWorld')
    import torch
    import spconv.pytorch as spconv
    from dataset_components.dataloader import build_dataloader
    from experiment.pointworld_adapter import load_model, initial_observation_pipeline, model_inputs
    from experiment.instrumentation import GeometryRecorder
    from experiment.feature_cache import ImageFeatureCache

    torch.set_float32_matmul_precision('high')
    model, args, _ = load_model(ROOT)
    with initial_observation_pipeline():
        loader, _ = build_dataloader(args, 'test', override_splits='test')
        batch = next(iter(loader))
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
    inputs = model_inputs(batch, torch.arange(batch['scene_flows'].shape[2], device='cuda'))
    original = {k: v.clone() for k, v in inputs.items() if torch.is_tensor(v)}
    report = {'schema_version': 1, 'clip_key': batch['__key__'][0], 'model_seed': 42,
              'mode': 'mean_coalesce_proposal' if cli.coalesce_sparse else 'upstream_original',
              'checks': [], 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'upstream_revision': revision, 'torch_version': torch.__version__,
              'gpu': torch.cuda.get_device_name(), 'dataset_role': 'one_development_clip',
              'source_hashes': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted((ROOT / 'experiment').glob('*.py'))}}
    first_conv = next(module for module in model.modules() if isinstance(module, spconv.SubMConv3d))
    conv_outputs = []
    hook = first_conv.register_forward_hook(lambda module, args, output: conv_outputs.append(output.features.clone()))
    try:
        with torch.inference_mode(), ExitStack() as stack, GeometryRecorder(model) as geometry:
            if cli.coalesce_sparse:
                from experiment.sparse_coalesce import DeterministicSparseConvolution
                stack.enter_context(DeterministicSparseConvolution(model))
            features = model.encode_scene_features(inputs).clone()
            outputs = []
            for label in ('uncached1', 'uncached2', 'encoded1', 'encoded2', 'cached1', 'cached2'):
                torch.manual_seed(42)
                if label.startswith('cached'):
                    if label == 'cached1':
                        cache = stack.enter_context(ImageFeatureCache(model.scene_feature_encoder.scene_encoder.dinov3))
                    output = model(inputs, training=False)['scene_flows'].clone()
                else:
                    output = model(inputs, training=False,
                                   encoded_scene_feat0=features if label.startswith('encoded') else None)['scene_flows'].clone()
                row = {'label': label,
                       'changed_inputs': [k for k, v in original.items() if not torch.equal(v, inputs[k])],
                       'max_diff_from_first_m': float((output - outputs[0]).abs().max()) if outputs else 0.,
                       'mean_component_diff_from_first_m': float((output - outputs[0]).abs().mean()) if outputs else 0.,
                       'first_sparse_conv_max_diff': float((conv_outputs[-1] - conv_outputs[0]).abs().max()),
                       'cpu_rng_sha256': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                       'input_sparse_rows': geometry.stats['input_sparse_rows'],
                       'input_unique_voxels': geometry.stats['input_unique_voxels']}
                outputs.append(output)
                report['checks'].append(row)
                print(json.dumps(row), flush=True)
            report['encoded_repeated_max_diff_m'] = float((outputs[3] - outputs[2]).abs().max())
            report['cached_repeated_max_diff_m'] = float((outputs[5] - outputs[4]).abs().max())
            report['cache'] = cache.stats
            if (cache.hits, cache.misses) != (1, 1):
                raise AssertionError(f'Expected one cold and one warm cached forward: {cache.stats}')
            report['all_outputs_exactly_equal'] = all(torch.equal(output, outputs[0]) for output in outputs)
            report['status'] = 'repeatable' if report['all_outputs_exactly_equal'] else 'variation_detected'
    finally:
        hook.remove()
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    save_report(cli.output, report)
    return 0 if report['status'] == 'repeatable' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'logs/phase3/repeatability.json')
    parser.add_argument('--coalesce-sparse', action='store_true')
    cli = parser.parse_args()
    cli.output = cli.output.resolve()
    raise SystemExit(run(cli))
