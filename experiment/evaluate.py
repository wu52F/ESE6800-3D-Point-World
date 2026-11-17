"""Paired shared-query scores in centimeters, with fixed ground-truth masks."""

import torch


def query_targets(batch, query_indices):
    """Return ten future targets and one method-independent eligible-point mask."""
    target = batch['gt_scene_flows'][0, 1:].index_select(1, query_indices)
    mask = torch.ones(target.shape[:2], dtype=torch.bool, device=target.device)
    for name in ('scene_exists', 'scene_supervised_mask', 'scene_filter_mask', 'scene_moved_mask',
                 'scene_context_mask'):
        value = batch[name]
        if value.ndim == 4 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.ndim != 3 or value.shape[:3] != batch['gt_scene_flows'].shape[:3]:
            raise ValueError(f'Unexpected scoring mask shape for {name}: {value.shape}')
        selected = value[0, 1:].bool().index_select(1, query_indices)
        mask &= ~selected if name == 'scene_context_mask' else selected
    mask &= torch.isfinite(target).all(dim=-1)
    return target, mask


def score_queries(predicted, target, mask):
    """Pool eligible query-time pairs within a clip; episodes receive equal weight.

    Empty mover sets are null, never zero. Final-step scoring uses its own eligible
    set. The initial frame is excluded. Inputs and outputs are absolute meters.
    """
    if predicted.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError('Query prediction, target and mask shapes must align')
    if not torch.isfinite(predicted).all():
        raise ValueError('Nonfinite query prediction')
    errors = torch.linalg.vector_norm(predicted - target, dim=-1) * 100.0
    count, final_count = int(mask.sum()), int(mask[-1].sum())
    return {'mover_l2_mean_cm': float(errors[mask].mean()) if count else None,
            'mover_l2_final_cm': float(errors[-1][mask[-1]].mean()) if final_count else None,
            'eligible_query_time_pairs': count, 'eligible_final_queries': final_count,
            'eligible_unique_queries': int(mask.any(dim=0).sum())}


def summarize_clips(clips):
    names = sorted({name for clip in clips for name in clip['methods']})
    result = {}
    for name in names:
        rows = [clip['methods'][name] for clip in clips if name in clip['methods']]
        summary = {'clips': len(rows)}
        for key in ('mover_l2_mean_cm', 'mover_l2_final_cm'):
            values = [row[key] for row in rows if row[key] is not None]
            paired = [(clip['methods'][name][key], clip['methods']['full'][key])
                      for clip in clips if name in clip['methods']]
            differences = [value - full for value, full in paired if value is not None and full is not None]
            summary[key] = sum(values) / len(values) if values else None
            summary[key + '_eligible_episodes'] = len(values)
            summary[key + '_paired_difference_from_full'] = (
                sum(differences) / len(differences) if differences else None)
        result[name] = summary
    return result
