"""CPU checks for selection leakage, query alignment, units and empty metrics."""

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment.pointworld_adapter import filter_initial_bounds, model_inputs
from experiment.evaluate import query_targets, score_queries


class AdapterTests(unittest.TestCase):
    def test_future_coordinates_do_not_select_initial_pool(self):
        flow = np.zeros((11, 4, 3), dtype=np.float32)
        flow[0, :, 0] = [0., 1., 9., np.nan]
        sample = {'scene_flows': flow, 'scene_visibility': np.ones((11, 4), bool)}
        changed = copy.deepcopy(sample)
        changed['scene_flows'][1:] = np.nan
        first = filter_initial_bounds(sample)
        second = filter_initial_bounds(changed)
        np.testing.assert_array_equal(first['scene_flows'][0], second['scene_flows'][0])
        self.assertEqual(first['scene_flows'].shape, (11, 2, 3))
        self.assertEqual(second['scene_visibility'].shape, (11, 2))

    def test_only_initial_observation_reaches_model(self):
        batch = {'scene_flows': torch.zeros(1, 11, 4, 3),
                 'scene_features': torch.zeros(1, 1, 4, 31),
                 'scene_exists': torch.ones(1, 11, 4, dtype=torch.bool),
                 'robot_flows': torch.ones(1, 11, 2, 3),
                 'robot_features': torch.zeros(1, 11, 2, 16),
                 'robot_exists': torch.ones(1, 11, 2, dtype=torch.bool),
                 '__domain__': ['droid'], 'gt_scene_flows': torch.zeros(1, 11, 4, 3)}
        q = torch.tensor([0, 2])
        first = model_inputs(batch, q)
        batch['scene_flows'][:, 1:] = float('nan')
        batch['gt_scene_flows'].fill_(999.)
        second = model_inputs(batch, q)
        self.assertNotIn('gt_scene_flows', second)
        for key in first:
            if torch.is_tensor(first[key]):
                self.assertTrue(torch.equal(first[key], second[key]), key)
        self.assertEqual(second['scene_flows'].shape, (1, 1, 2, 3))


class MetricTests(unittest.TestCase):
    def test_centimeters_mask_and_final_step(self):
        target = torch.zeros(10, 2, 3)
        pred = target.clone()
        pred[:, 0, 0] = .02
        pred[:, 1, 0] = 100.
        mask = torch.zeros(10, 2, dtype=torch.bool)
        mask[:, 0] = True
        score = score_queries(pred, target, mask)
        self.assertAlmostEqual(score['mover_l2_mean_cm'], 2.)
        self.assertAlmostEqual(score['mover_l2_final_cm'], 2.)
        self.assertEqual(score['eligible_query_time_pairs'], 10)
        mask.zero_()
        self.assertIsNone(score_queries(pred, target, mask)['mover_l2_mean_cm'])

    def test_ground_truth_mask_and_query_order(self):
        batch = {'gt_scene_flows': torch.zeros(1, 11, 4, 3),
                 'scene_context_mask': torch.zeros(1, 11, 4, 1, dtype=torch.bool)}
        for key in ('scene_exists', 'scene_supervised_mask', 'scene_filter_mask', 'scene_moved_mask'):
            batch[key] = torch.ones(1, 11, 4, dtype=torch.bool)
        batch['gt_scene_flows'][:, :, 3] = .3
        batch['scene_filter_mask'][:, :, 1] = False
        target, mask = query_targets(batch, torch.tensor([3, 1]))
        self.assertEqual(target.shape, (10, 2, 3))
        self.assertTrue(torch.all(target[:, 0] == .3))
        self.assertTrue(mask[:, 0].all())
        self.assertFalse(mask[:, 1].any())


if __name__ == '__main__':
    unittest.main()
