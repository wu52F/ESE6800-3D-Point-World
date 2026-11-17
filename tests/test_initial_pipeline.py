"""Counterfactual leakage checks through the actual pinned release preprocessing."""

import copy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "PointWorld")]

from dataset_components import pipeline
from dataset_components.collate import custom_collate_fn
from experiment.evaluate import query_targets, score_queries
from experiment.point_budget_allocator import allocate_point_budget, compute_min_dist_to_robot_chunked
from experiment.pointworld_adapter import initial_observation_pipeline, model_inputs
from experiment.query_points import select_query_indices


def sample_fixture():
    """Small initial observation, known action, and replaceable future labels."""
    timesteps, scene_count, robot_count = 11, 80, 8
    ids = np.arange(scene_count)
    initial = np.stack(((ids % 10) * .04, (ids // 10) * .04, np.full(scene_count, .5)), axis=-1).astype(np.float32)
    scene = np.broadcast_to(initial, (timesteps, scene_count, 3)).copy()
    scene[:, :, 0] += np.arange(timesteps, dtype=np.float32)[:, None] * .02
    robot = np.zeros((timesteps, robot_count, 3), dtype=np.float32)
    robot[:, :, 0] = np.arange(robot_count, dtype=np.float32)[None, :] * .02
    robot[:, :, 1] = np.arange(timesteps, dtype=np.float32)[:, None] * .005
    robot[:, :, 2] = .45
    normals = np.zeros_like(scene)
    normals[:, :, 2] = 1.
    robot_normals = np.zeros_like(robot)
    robot_normals[:, :, 2] = 1.
    pose = np.zeros((timesteps, 7), dtype=np.float32)
    pose[:, :3] = robot.mean(axis=1)
    pose[:, 6] = 1.
    return {
        "__key__": "counterfactual-fixture-0:11",
        "scene_flows": scene,
        "scene_colors": np.broadcast_to((ids[:, None] * np.array([1, 2, 3])) % 256,
                                         (timesteps, scene_count, 3)).astype(np.uint8).copy(),
        "scene_normals": normals,
        "scene_visibility": np.ones((timesteps, scene_count), dtype=bool),
        "scene_depth_valid_mask": np.ones((timesteps, scene_count), dtype=bool),
        "robot_flows": robot,
        "robot_colors": np.zeros((timesteps, robot_count, 3), dtype=np.uint8),
        "robot_normals": robot_normals,
        "right_gripper_open": np.zeros((timesteps, 1), dtype=np.float32),
        "right_gripper_pose": pose,
        "joint_positions": np.zeros((timesteps, 7), dtype=np.float32),
        "gripper_positions": np.zeros((timesteps, 1), dtype=np.float32),
        "cam0_initial_rgb": np.full((180, 320, 3), 127, dtype=np.uint8),
        "cam0_initial_depth": np.full((180, 320), 1000, dtype=np.uint16),
        "cam0_intrinsic": np.array([[200., 0., 160.], [0., 200., 90.], [0., 0., 1.]], dtype=np.float32),
        "cam0_extrinsic": np.eye(4, dtype=np.float32),
    }


def arguments():
    return SimpleNamespace(
        grid_size=.015, max_scene_points=40, seed=42,
        robot_features=["robot_flows", "robot_colors", "robot_normals", "gripper_open", "robot_velocity", "robot_acceleration"],
        scene_features=["scene_flows", "scene_colors", "scene_normals", "gripper_open", "dist2robot"],
    )


class InitialPipelineTests(unittest.TestCase):
    def apply_pipeline(self, sample):
        args = arguments()
        with initial_observation_pipeline():
            processed = pipeline.apply_release_pipeline_to_sample(
                copy.deepcopy(sample), "droid", "test", args,
            )
        return custom_collate_fn([processed], args)

    def assert_same_model_inputs(self, first, second):
        ids = torch.arange(first["scene_flows"].shape[2])
        initial_first = model_inputs(first, ids)
        initial_second = model_inputs(second, ids)
        self.assertEqual(set(initial_first), set(initial_second))
        for name, value in initial_first.items():
            with self.subTest(input=name):
                if torch.is_tensor(value):
                    self.assertTrue(torch.isfinite(value).all().item(), name)
                    torch.testing.assert_close(value, initial_second[name], atol=0, rtol=0)
                else:
                    self.assertEqual(value, initial_second[name])
        for name in ("gt_scene_flows", "scene_visibility", "scene_depth_valid_mask", "scene_moved_mask"):
            self.assertNotIn(name, initial_first)

    def test_actual_release_pipeline_ignores_counterfactual_future_labels(self):
        original = sample_fixture()
        changed = copy.deepcopy(original)
        changed["scene_flows"][1:, :, 0] += 1000.  # All future positions leave release bounds.
        changed["scene_visibility"][1:] = False
        changed["scene_depth_valid_mask"][1:] = False
        changed["scene_colors"][1:] = 200
        changed["scene_normals"][1:] = np.array([1., 0., 0.], dtype=np.float32)

        first, second = self.apply_pipeline(original), self.apply_pipeline(changed)
        self.assertEqual(first["scene_flows"].shape, (1, 11, 40, 3))
        self.assertEqual(second["scene_flows"].shape, first["scene_flows"].shape)
        self.assert_same_model_inputs(first, second)
        self.assertFalse(torch.equal(first["gt_scene_flows"][:, 1:], second["gt_scene_flows"][:, 1:]))
        self.assertTrue(first["scene_supervised_mask"][:, 1:].all().item())
        self.assertFalse(second["scene_supervised_mask"][:, 1:].any().item())
        self.assertEqual(first["scene_context_mask"].shape, (1, 11, 40, 1))

        selected = []
        for batch in (first, second):
            scene, robot = batch["scene_flows"][0, 0], batch["robot_flows"][0]
            distances = compute_min_dist_to_robot_chunked(scene, robot, chunk_size=7)
            queries = select_query_indices(distances, count=8, near_count=6)
            selected.append((queries, {
                mode: allocate_point_budget(scene, robot, queries, .5, mode, distances=distances)
                for mode in ("uniform", "action_hard", "action_soft_exp")
            }))
        self.assertTrue(torch.equal(selected[0][0], selected[1][0]))
        for mode in selected[0][1]:
            self.assertTrue(torch.equal(selected[0][1][mode], selected[1][1][mode]), mode)
        # Scoring may use future labels, while selection and model inputs cannot.
        for batch in (first, second):
            batch["scene_filter_mask"] = torch.ones_like(batch["scene_exists"])
        target, eligible = query_targets(first, selected[0][0])
        changed_target, changed_eligible = query_targets(second, selected[1][0])
        self.assertEqual(target.shape, (10, 8, 3))
        self.assertTrue(eligible.any().item())
        self.assertFalse(changed_eligible.any().item())
        self.assertEqual(score_queries(target, target, eligible)["mover_l2_mean_cm"], 0.)
        self.assertIsNone(score_queries(changed_target, changed_target, changed_eligible)["mover_l2_mean_cm"])

    def test_initial_nonfinite_point_is_removed_before_mean_centering(self):
        original = sample_fixture()
        original["scene_flows"][0, -1] = np.nan
        batch = self.apply_pipeline(original)
        self.assert_same_model_inputs(batch, batch)
        self.assertEqual(batch["scene_flows"].shape[2], 40)

    def test_scoped_pipeline_replacements_restore_after_exception(self):
        center, bounds = pipeline.center_shift, pipeline.filter_within_bounds
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with initial_observation_pipeline():
                self.assertIsNot(pipeline.center_shift, center)
                self.assertIsNot(pipeline.filter_within_bounds, bounds)
                raise RuntimeError("sentinel")
        self.assertIs(pipeline.center_shift, center)
        self.assertIs(pipeline.filter_within_bounds, bounds)


if __name__ == "__main__":
    unittest.main()
