"""CPU checks for fair query retention and exact inference-time scene budgets."""

import math
import unittest

import torch

from experiment.point_budget_allocator import (
    InsufficientPointsError,
    allocate_point_budget,
    compute_min_dist_to_robot_chunked,
)
from experiment.query_points import select_query_indices


class DistanceTests(unittest.TestCase):
    def test_chunked_distance_matches_geometric_reference(self):
        points = torch.tensor([[0., 0., 0.], [1., 1., 0.], [2., 0., 0.], [3., 4., 0.]], dtype=torch.float64)
        robot = torch.tensor([[[0., 1., 0.], [1., 0., 0.]], [[2., 0., 0.], [0., 0., 0.]]], dtype=torch.float64)
        expected = torch.tensor([0., 1., 0., math.sqrt(17)], dtype=torch.float64)
        for chunk_size in (1, 2, 3, 100):
            with self.subTest(chunk_size=chunk_size):
                result = compute_min_dist_to_robot_chunked(points, robot, chunk_size)
                torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)

    def test_low_precision_cpu_coordinates_compute_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                points = torch.tensor([[0.25, 0., 0.], [0., 0.5, 0.]], dtype=dtype)
                robot = torch.zeros(1, 1, 3, dtype=dtype)
                result = compute_min_dist_to_robot_chunked(points, robot)
                self.assertEqual(result.dtype, torch.float32)
                torch.testing.assert_close(result, torch.tensor([0.25, 0.5]))

    def test_small_distances_at_large_coordinates_are_preserved(self):
        points = torch.tensor([[1000.00001, 1000., 1000.]], dtype=torch.float64)
        robot = torch.tensor([[[1000., 1000., 1000.]]], dtype=torch.float64)
        result = compute_min_dist_to_robot_chunked(points, robot)
        self.assertGreater(result.item(), 0)
        self.assertAlmostEqual(result.item(), 1e-5, places=10)

    def test_empty_scene_and_invalid_robot_geometry(self):
        result = compute_min_dist_to_robot_chunked(torch.empty(0, 3), torch.zeros(1, 1, 3))
        self.assertEqual(result.shape, (0,))
        for robot in (torch.empty(0, 2, 3), torch.empty(1, 0, 3), torch.zeros(3, 3),
                      torch.full((1, 1, 3), float("nan"))):
            with self.subTest(robot_shape=robot.shape), self.assertRaises(ValueError):
                compute_min_dist_to_robot_chunked(torch.zeros(2, 3), robot)
        with self.assertRaises(ValueError):
            compute_min_dist_to_robot_chunked(torch.full((1, 3), float("inf")), torch.zeros(1, 1, 3))
        with self.assertRaises(ValueError):
            compute_min_dist_to_robot_chunked(torch.zeros(1, 3), torch.zeros(1, 1, 3), chunk_size=0)


class QuerySelectionTests(unittest.TestCase):
    def test_fixed_near_far_queries_are_unique_and_reproducible(self):
        distances = torch.cat((torch.full((300,), 0.02), torch.full((300,), 0.2)))
        first = select_query_indices(distances)
        second = select_query_indices(distances)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, select_query_indices(distances, seed=43)))
        self.assertEqual(first.dtype, torch.long)
        self.assertEqual(first.numel(), 256)
        self.assertEqual(first.unique().numel(), 256)
        self.assertEqual((distances[first] < 0.1).sum().item(), 192)
        self.assertTrue((first[1:] > first[:-1]).all().item())

    def test_shortage_transfers_preserve_total_and_available_strata(self):
        for near, far, expected_near in ((2, 8, 2), (9, 1, 5), (10, 0, 6), (0, 10, 0)):
            with self.subTest(near=near, far=far):
                distances = torch.tensor([0.01] * near + [0.2] * far)
                selected = select_query_indices(distances, count=6, near_count=4)
                self.assertEqual(selected.unique().numel(), 6)
                self.assertEqual((distances[selected] < 0.1).sum().item(), expected_near)

    def test_radius_boundary_belongs_to_far_stratum(self):
        distances = torch.tensor([0.01, 0.099, 0.1, 0.2, 0.3])
        selected = select_query_indices(distances, count=4, near_count=2)
        self.assertTrue({0, 1}.issubset(set(selected.tolist())))
        self.assertEqual((selected >= 2).sum().item(), 2)

    def test_query_shortage_is_reported_without_duplicates(self):
        with self.assertRaises(InsufficientPointsError):
            select_query_indices(torch.zeros(255))
        self.assertEqual(select_query_indices(torch.empty(0), count=0, near_count=0).numel(), 0)

    def test_invalid_distance_and_query_parameters_are_rejected(self):
        for distances in (torch.tensor([-1.]), torch.tensor([float("nan")]), torch.tensor([float("inf")]),
                          torch.ones(3, 1), torch.ones(3, dtype=torch.long)):
            with self.subTest(distances=distances), self.assertRaises(ValueError):
                select_query_indices(distances, count=1, near_count=1)
        for kwargs in ({"near_count": 4}, {"count": True}, {"near_radius": 0}, {"seed": -1}):
            options = {"count": 3, "near_count": 2, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_query_indices(torch.zeros(5), **options)


class PointBudgetTests(unittest.TestCase):
    def setUp(self):
        self.scene = torch.zeros(37, 3)
        self.scene[:, 0] = torch.arange(37) / 100
        self.robot = torch.zeros(2, 3, 3)
        self.queries = torch.tensor([36, 0, 17, 9])
        self.distances = self.scene[:, 0].clone()

    def allocate(self, mode="uniform", ratio=0.25, **kwargs):
        return allocate_point_budget(self.scene, self.robot, self.queries, ratio, mode, **kwargs)

    def test_every_method_keeps_same_queries_at_exact_floor_budget(self):
        for mode in ("uniform", "action_hard", "action_soft_exp"):
            with self.subTest(mode=mode):
                selected = self.allocate(mode)
                self.assertEqual(selected.numel(), 9)  # floor(37 / 4), not ceil or query expansion.
                self.assertEqual(selected.unique().numel(), 9)
                self.assertTrue(set(self.queries.tolist()).issubset(selected.tolist()))
                self.assertTrue((selected[1:] > selected[:-1]).all().item())
                self.assertEqual(selected.dtype, torch.long)
                self.assertEqual(selected.device, self.scene.device)
                self.assertTrue(torch.equal(selected, self.allocate(mode)))

    def test_queries_exhaust_budget_and_insufficient_budget_fails(self):
        selected = allocate_point_budget(self.scene[:16], self.robot, torch.tensor([7, 2, 1, 0]), 0.25, "uniform")
        self.assertEqual(selected.tolist(), [0, 1, 2, 7])
        with self.assertRaises(InsufficientPointsError):
            allocate_point_budget(self.scene[:15], self.robot, torch.tensor([0, 1, 2, 7]), 0.25, "uniform")

    def test_full_mode_preserves_original_indices_and_requires_full_ratio(self):
        self.assertTrue(torch.equal(self.allocate("full", ratio=1), torch.arange(37)))
        with self.assertRaisesRegex(ValueError, "full mode"):
            self.allocate("full", ratio=0.5)

    def test_hard_sampling_allocates_context_after_excluding_queries(self):
        points = torch.zeros(30, 3)
        distances = torch.tensor([0.01] * 15 + [0.2] * 15)
        selected = allocate_point_budget(points, self.robot, torch.tensor([0, 29]), 0.5, "action_hard",
                                         distances=distances, near_fraction=0.7)
        # 15 total - 2 queries = 13 context; round(13 * .7) = 9 near context.
        self.assertEqual((selected < 15).sum().item(), 10)
        for all_distance in (0., 1.):
            selected = allocate_point_budget(points, self.robot, torch.tensor([0, 29]), 0.5, "action_hard",
                                             distances=torch.full((30,), all_distance))
            self.assertEqual(selected.unique().numel(), 15)

    def test_soft_sampling_bias_and_background_floor(self):
        scene = torch.zeros(200, 3)
        queries = torch.tensor([199])
        distances = torch.cat((torch.zeros(100), torch.full((100,), 1000.)))
        near_total = 0
        for seed in range(16):
            selected = allocate_point_budget(scene, self.robot, queries, 0.2, "action_soft_exp",
                                             gamma=0.99, tau=1e-6, seed=seed, distances=distances)
            self.assertEqual(selected.unique().numel(), 40)
            self.assertIn(199, selected.tolist())
            near_total += (selected < 100).sum().item()
        # Fixed seeds and a broad margin check the intended allocation behavior.
        self.assertGreater(near_total, 16 * 30)
        far_only = torch.full((37,), 1000.)
        self.assertEqual(self.allocate("action_soft_exp", distances=far_only, tau=1e-6).numel(), 9)

    def test_cached_distances_match_recomputed_selection(self):
        for mode in ("action_hard", "action_soft_exp"):
            with self.subTest(mode=mode):
                self.assertTrue(torch.equal(self.allocate(mode), self.allocate(mode, distances=self.distances)))

    def test_global_random_state_and_input_tensors_are_unchanged(self):
        before = torch.get_rng_state().clone()
        inputs = [self.scene, self.robot, self.queries, self.distances]
        copies = [tensor.clone() for tensor in inputs]
        select_query_indices(self.distances, count=10, near_count=6)
        for mode in ("full", "uniform", "action_hard", "action_soft_exp"):
            self.allocate(mode, ratio=1 if mode == "full" else 0.5, distances=self.distances)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for original, saved in zip(inputs, copies):
            self.assertTrue(torch.equal(original, saved))

    def test_invalid_queries_geometry_and_cached_distances_are_rejected(self):
        for queries in (torch.tensor([0, 0]), torch.tensor([-1]), torch.tensor([37]), torch.tensor([0.0])):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                allocate_point_budget(self.scene, self.robot, queries, 0.5, "uniform")
        for distances in (torch.zeros(36), torch.full((37,), -1.), torch.full((37,), float("nan"))):
            with self.subTest(distances=distances), self.assertRaises(ValueError):
                self.allocate(distances=distances)
        bad_scene = self.scene.clone()
        bad_scene[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            allocate_point_budget(bad_scene, self.robot, self.queries, 0.5, "uniform")

    def test_invalid_mode_and_sampling_parameters_are_rejected(self):
        for mode in ("typo", ""):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.allocate(mode)
        for ratio in (0, -1, 1.1, float("nan"), True):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                self.allocate(ratio=ratio)
        for options in ({"contact_radius": 0}, {"near_fraction": -0.1}, {"near_fraction": 1.1},
                        {"tau": 0}, {"gamma": 1}, {"gamma": -1}, {"seed": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.allocate(**options)


if __name__ == "__main__":
    unittest.main()
