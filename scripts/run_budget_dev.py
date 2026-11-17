#!/usr/bin/env python3
"""Validate paired scene-point budgets on the five frozen development clips."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import traceback

from check_environment import CACHE_DIRS, save_report

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_check(model, batch, full_ids, small_ids, config, record):
    import torch
    from experiment.feature_cache import ImageFeatureCache
    from experiment.pointworld_adapter import model_inputs

    full = model_inputs(batch, full_ids)
    small = model_inputs(batch, small_ids)
    changed = dict(small)
    image_key = sorted(k for k in small if k.endswith('_initial_rgb'))[0]
    changed[image_key] = small[image_key].clone()
    changed[image_key].flatten()[0] = (changed[image_key].flatten()[0].float() + 50) % 255
    encoder = model.scene_feature_encoder.scene_encoder.dinov3
    # All references are computed with the original encoder method.
    reference = [model.encode_scene_features(value).clone() for value in (full, small, changed)]
    torch.manual_seed(config['model_seed_per_forward'])
    original_prediction = model(full, training=False)['scene_flows'].clone()
    with ImageFeatureCache(encoder) as cache:
        actual = [model.encode_scene_features(value) for value in (full, small, changed)]
        feature_errors = [float((a - b).abs().max()) for a, b in zip(actual, reference)]
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        record.update(status='features_passed_prediction_pending',
                      feature_max_abs_differences=feature_errors,
                      changed_rgb_invalidated=(cache.hits, cache.misses) == (1, 2))
        if (cache.hits, cache.misses) != (1, 2):
            raise AssertionError(f'Expected reuse across point budgets and invalidation on RGB change: {cache.stats}')
        # Restore the original observation after the changed-RGB check, so the
        # subsequent complete prediction exercises a cache HIT, not a cold fill.
        torch.testing.assert_close(model.encode_scene_features(full), reference[0], rtol=0, atol=0)
        torch.manual_seed(config['model_seed_per_forward'])
        prediction = model(full, training=False)['scene_flows']
        tolerance = config['cache_check']
        record['prediction_max_abs_difference_m'] = float((prediction - original_prediction).abs().max())
        record['status'] = 'prediction_comparison_pending'
        torch.testing.assert_close(prediction, original_prediction,
                                   atol=tolerance['prediction_atol_m'], rtol=tolerance['prediction_rtol'])
        if (cache.hits, cache.misses) != (2, 3):
            raise AssertionError(f'The complete prediction did not reuse cached features: {cache.stats}')
        record.update({'status': 'passed', 'feature_max_abs_differences': feature_errors,
                'prediction_max_abs_difference_m': float((prediction - original_prediction).abs().max()),
                'stats': cache.stats, 'changed_rgb_invalidated': True,
                'scope': 'Same observation across scene budgets; changed RGB; one full prediction comparison',
                'distinct_candidate_actions_tested': False})


def run(cli):
    import numpy as np
    import torch

    config_path = ROOT / 'configs/phase3_dev.json'
    config = json.loads(config_path.read_text())
    config['sparse_convolution_mode'] = 'mean_coalesce_proposal' if cli.coalesce_sparse else 'upstream_original'
    name = cli.run_name or datetime.now(timezone.utc).strftime('dev_%Y%m%dT%H%M%S_%fZ')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Invalid run name')
    run_dir = ROOT / 'outputs/phase3/budgeting' / name
    lock = json.loads((ROOT / 'configs/upstream.lock.json').read_text())
    upstream = ROOT / lock['model']['path']
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != lock['model']['revision']:
        raise ValueError('Upstream revision differs from lock')
    subprocess.run(['git', '-C', str(upstream), 'diff', '--quiet', 'HEAD', '--'], check=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run in a process with GPU access')
    run_dir.mkdir(parents=True, exist_ok=False)
    for resource in ('assets', 'stats'):
        (run_dir / resource).symlink_to(os.path.relpath(upstream / resource, run_dir), target_is_directory=True)
    sys.path[:0] = [str(ROOT), str(upstream)]
    os.chdir(run_dir)
    torch.manual_seed(config['model_seed_per_forward'])
    np.random.seed(42)
    random.seed(42)
    torch.set_float32_matmul_precision('high')
    report = {'schema_version': 1, 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'dataset_role': 'development_only', 'formal_study_validated': False,
              'run_directory': str(run_dir.relative_to(ROOT)), 'configuration': config,
              'upstream_revision': revision, 'torch_version': torch.__version__,
              'gpu': torch.cuda.get_device_name(), 'clips': [],
              'source_hashes': {str(path.relative_to(ROOT)): sha256(path)
                                for path in sorted((ROOT / 'experiment').glob('*.py'))},
              'runner_sha256': sha256(Path(__file__)), 'config_sha256': sha256(config_path),
              'split_sha256': sha256(ROOT / 'configs/splits/dev_episodes.json'),
              'lock_hashes': {name: sha256(ROOT / 'configs' / name) for name in
                              ('upstream.lock.json', 'checkpoints.lock.json', 'droid_subset.lock.json')},
              'development_shards': [{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                                     for path in sorted((ROOT / 'data/phase2/processed/wds_dev/test').glob('*.tar'))],
              'full_reference': 'Initial-only corrected test preprocessing, not the historical Phase 2 pool',
              'baseline_review_required': bool(cli.coalesce_sparse),
              'checkpoint_integrity_scope': 'Previously hashed weights; this run verifies locked sizes and relative links',
              'prior_integrity_evidence_sha256': sha256(ROOT / 'results/setup/model_check.json'),
              'confidence_preparation_evidence_sha256': sha256(ROOT / 'results/phase2/subset_preparation.json'),
              'timing_scope': 'No latency claim; instrumentation and cache validation included'}
    manifest = run_dir / 'run.json'
    save_report(manifest, report)
    try:
        from dataset_components.dataloader import build_dataloader
        from evaluation.annotation import ConfidenceHelper
        from experiment.evaluate import query_targets, score_queries, summarize_clips
        from experiment.feature_cache import ImageFeatureCache
        from experiment.instrumentation import GeometryRecorder
        from experiment.point_budget_allocator import allocate_point_budget, compute_min_dist_to_robot_chunked
        from experiment.pointworld_adapter import initial_observation_pipeline, load_model, model_inputs
        from experiment.query_points import select_query_indices

        model, args, contract = load_model(ROOT)
        report['model_contract'] = contract
        episodes = json.loads((ROOT / 'configs/splits/dev_episodes.json').read_text())['episodes']
        expected = {item['wds_key']: item['episode_id'] for item in episodes}
        held_out = json.loads((ROOT / 'configs/splits/eval_episodes.json').read_text())['episodes']
        if len(expected) != 5 or len(set(expected.values())) != 5 or set(expected.values()) & {item['episode_id'] for item in held_out}:
            raise ValueError('Expected five distinct development episodes disjoint from evaluation')
        seen = set()
        helper = ConfidenceHelper(args, 'cuda', {'droid': args.data_dirs[0]}, [], None, model)
        files = helper.open_conf_files('test', 'r')
        if files.get('droid') is None:
            raise ValueError('Released expert confidence file is required')
        try:
            with initial_observation_pipeline(), torch.inference_mode(), ExitStack() as adapters:
                if cli.coalesce_sparse:
                    from experiment.sparse_coalesce import DeterministicSparseConvolution
                    sparse_mode = adapters.enter_context(DeterministicSparseConvolution(model))
                loader, _ = build_dataloader(args, mode='test', override_splits='test')
                for cpu_batch in loader:
                    key = cpu_batch['__key__'][0]
                    if key not in expected or key in seen:
                        raise ValueError(f'Unexpected or repeated development clip: {key}')
                    seen.add(key)
                    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cpu_batch.items()}
                    helper.inject_confidence_mask(batch, files)
                    x0, robot = batch['scene_flows'][0, 0], batch['robot_flows'][0]
                    n = len(x0)
                    distances = compute_min_dist_to_robot_chunked(x0, robot, config['sampling']['distance_chunk_size'])
                    query = select_query_indices(distances, count=config['queries']['count'],
                                                 near_count=config['queries']['near_count'],
                                                 near_radius=config['queries']['near_radius_m'], seed=config['query_seed'])
                    target, mask = query_targets(batch, query)
                    selections = {}
                    params = config['sampling']
                    for method in config['methods']:
                        selections[method['name']] = allocate_point_budget(
                            x0, robot, query, method['ratio'], method['mode'], distances=distances,
                            contact_radius=params['hard_radius_m'], near_fraction=params['hard_near_fraction'],
                            tau=params['soft_tau_m'], gamma=params['soft_gamma'], seed=config['sampling_seed'])
                    if not report.get('cache_validation'):
                        report['cache_validation'] = {}
                        cache_check(model, batch, selections['full'], selections['uniform25'], config, report['cache_validation'])
                        print('Cache equivalence and invalidation passed', flush=True)
                    clip_number = len(report['clips'])
                    pool_dir = ROOT / 'data/phase3/point_pools' / name
                    query_dir = ROOT / 'data/phase3/queries' / name
                    pool_dir.mkdir(parents=True, exist_ok=True)
                    query_dir.mkdir(parents=True, exist_ok=True)
                    pool_path = pool_dir / f'clip_{clip_number:02d}.npz'
                    query_path = query_dir / f'clip_{clip_number:02d}.npz'
                    np.savez_compressed(pool_path, xyz0=x0.cpu().numpy(), robot_absolute_m=robot.cpu().numpy(),
                                        point_ids=np.arange(n), clip_key=np.array(key))
                    np.savez_compressed(query_path, query_ids=query.cpu().numpy(), scoring_mask=mask.cpu().numpy(),
                                        targets_m=target.cpu().numpy(),
                                        **{k: v.cpu().numpy() for k, v in selections.items()})
                    clip = {'key': key, 'episode_id': expected[key], 'pool_count': n, 'query_count': len(query),
                            'query_near_count': int((distances[query] < config['queries']['near_radius_m']).sum()),
                            'point_pool': str(pool_path.relative_to(ROOT)), 'point_pool_sha256': sha256(pool_path),
                            'query_artifact': str(query_path.relative_to(ROOT)), 'query_artifact_sha256': sha256(query_path),
                            'robot_coordinate_contract': 'Absolute xyz meters, 11 known-action frames',
                            'methods': {}}
                    no_motion = x0[query].unsqueeze(0).expand_as(target)
                    clip['methods']['no_motion'] = score_queries(no_motion, target, mask)
                    prediction_arrays = {'query_ids': query.cpu().numpy(), 'targets_m': target.cpu().numpy(),
                                         'scoring_mask': mask.cpu().numpy(), 'no_motion': no_motion.cpu().numpy()}
                    with ImageFeatureCache(model.scene_feature_encoder.scene_encoder.dinov3) as cache, GeometryRecorder(model) as geometry:
                        for method in config['methods']:
                            method_name = method['name']
                            selected = selections[method_name]
                            positions = torch.searchsorted(selected, query)
                            if not torch.equal(selected[positions], query):
                                raise AssertionError('A method lost a mandatory query')
                            # PTv3 shuffles serialization orders even in eval mode.
                            # Reset for every method so comparisons share that random choice.
                            torch.manual_seed(config['model_seed_per_forward'])
                            geometry.reset()
                            inputs = model_inputs(batch, selected)
                            output = model(inputs, training=False)
                            prediction = output['scene_flows'][0, 1:].index_select(1, positions)
                            score = score_queries(prediction, target, mask)
                            score.update(scene_points=len(selected), budget_ratio=method['ratio'], geometry=geometry.stats)
                            clip['methods'][method_name] = score
                            prediction_arrays[method_name] = prediction.cpu().numpy()
                            print(f'{clip_number + 1}/5 {method_name}: {len(selected)} points, mover L2={score["mover_l2_mean_cm"]} cm', flush=True)
                        clip['cache'] = cache.stats
                    np.savez_compressed(run_dir / f'clip_{clip_number:02d}_predictions.npz', **prediction_arrays)
                    report['clips'].append(clip)
                    save_report(manifest, report)
                if cli.coalesce_sparse:
                    report['sparse_convolution_adapter'] = sparse_mode.stats
            if seen != set(expected):
                raise ValueError(f'Development loader omitted clips: {set(expected) - seen}')
        finally:
            helper.close_conf_files(files)
        report.update(status='passed', summary=summarize_clips(report['clips']),
                      completed_clips=len(seen), held_out_evaluation_used=False)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print(report['traceback'], file=sys.stderr)
    finally:
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        save_report(manifest, report)
    print(f'Development study {report["status"]}: {manifest}', flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name')
    parser.add_argument('--coalesce-sparse', action='store_true',
                        help='Test the proposed mean-coalesced sparse baseline; changes spatial feature aggregation')
    for variable, path in CACHE_DIRS.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['WANDB_MODE'] = 'disabled'
    raise SystemExit(run(parser.parse_args()))
