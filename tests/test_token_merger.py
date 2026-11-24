"""CPU unit tests for Stage B multi-resolution Super-Token merging and rollout."""

from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.factorized_inference import (
    batched_action_rollout,
    build_candidate_action_batch,
    encode_observation_once,
)
from experiment.token_merger import (
    batched_merged_rollout,
    indices_to_fg_mask,
    merge_scene_tokens_batched,
    select_zero_shot_foreground_mask,
)


class _Dummy2DEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Linear(3, channels)

    @staticmethod
    def _extract_camera_data(data_dict):
        return {"cam0": {"rgb": data_dict["cam0_initial_rgb"]}}

    def forward(self, scene_coord, scene_exists, camera_data):
        img_bias = camera_data["cam0"]["rgb"].float().mean() * 0.01
        out = self.proj(scene_coord) + img_bias
        out[~scene_exists] = 0.0
        return out


class _DummySceneFeatureEncoder(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.scene_encoder = _Dummy2DEncoder(channels)
        self.scene_raw_feat_proj = nn.Linear(31, channels)
        self.scene_encoder_norm = nn.LayerNorm(channels)
        self.scene_raw_norm = nn.LayerNorm(channels)
        self.scene_proj = nn.Linear(channels * 2, channels)


class _DummyPoint(dict):
    def __getattr__(self, name):
        return self[name]


class _DummyPredictorModel(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.mix = nn.Linear(channels, channels)

    def forward(self, data_dict):
        coord = data_dict["coord"]
        grid = data_dict["grid_coord"].float() * 0.01
        feat = self.mix(data_dict["feat"]) + coord[:, :1] * 0.05 + grid[:, :1] * 0.02
        return _DummyPoint(feat=feat)


class _DummyDynamicsPredictor(nn.Module):
    def __init__(self, channels: int = 16, T: int = 11):
        super().__init__()
        self.in_c = channels
        self.T = T
        self.u_dim = 1
        self.predictor_model = _DummyPredictorModel(channels)
        self.dynamics_head = nn.Linear(channels, 3 * (T - 1))
        self.log_var_head = nn.Linear(channels, T - 1)
        self.skip_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        self.skip_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        self.robot_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        self.robot_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        self.register_buffer("_grid_size", torch.tensor([0.015]))
        self.seen_is_robot = None

    def record_predictor(self):
        orig = self.predictor_model.forward

        def wrapped(data_dict):
            self.seen_is_robot = data_dict["is_robot"].clone()
            return orig(data_dict)

        return wrapped


class _DummyFullModel(nn.Module):
    def __init__(self, channels: int = 16, T: int = 11):
        super().__init__()
        self.channels = channels
        self.T = T
        self.device = torch.device("cpu")
        self._domain_to_index = {"droid": 0}
        self.scene_feature_encoder = _DummySceneFeatureEncoder(channels)
        self.robot_proj = nn.Linear(16, channels)
        self.time_embed = lambda t: torch.zeros(t.shape[0], t.shape[1], channels)
        self.robot_type_emb = nn.Parameter(torch.zeros(1, channels))
        self.register_buffer("time_steps", torch.linspace(0, 1, T))
        self.dynamics_predictor = _DummyDynamicsPredictor(channels, T)
        self.register_buffer("scene_norm_mean", torch.zeros(1, 31))
        self.register_buffer("scene_norm_var", torch.ones(1, 31))
        self.register_buffer("robot_norm_mean", torch.zeros(1, 16))
        self.register_buffer("robot_norm_var", torch.ones(1, 16))
        self.register_buffer("norm_stats_per_step_mean", torch.zeros(1, T, 3))
        self.register_buffer("norm_stats_per_step_var", torch.ones(1, T, 3))

    def normalize_robot_features(self, rf):
        return (rf - self.robot_norm_mean.view(1, 1, 1, -1)) / self.robot_norm_var.sqrt().view(1, 1, 1, -1)

    def normalize(self, pred):
        m = self.norm_stats_per_step_mean[0].view(1, self.T, 1, 3)
        s = self.norm_stats_per_step_var[0].sqrt().view(1, self.T, 1, 3)
        return (pred - m) / s

    def unnormalize(self, norm):
        m = self.norm_stats_per_step_mean[0].view(1, self.T, 1, 3)
        s = self.norm_stats_per_step_var[0].sqrt().view(1, self.T, 1, 3)
        return norm * s + m


class TokenMergerTests(unittest.TestCase):
    def test_conservation_mean_pooling_and_ragged_batch_order(self):
        torch.manual_seed(3)
        K, Ns, C = 2, 40, 8
        coords = torch.rand(Ns, 3) * 0.4
        feats = torch.randn(K, Ns, C)
        # Ragged foreground counts per batch item: k=0 keeps 10, k=1 keeps 23
        fg_mask = torch.zeros(K, Ns, dtype=torch.bool)
        fg_mask[0, :10] = True
        fg_mask[1, 10:33] = True

        merged = merge_scene_tokens_batched(coords, feats, fg_mask, coarse_voxel_size=0.1)

        self.assertEqual(merged.fg_counts.tolist(), [10, 23])
        self.assertEqual(merged.scene_counts.tolist(), (merged.fg_counts + merged.super_counts).tolist())
        # Batch tensor must be non-decreasing 0..0, 1..1
        self.assertTrue(torch.all(merged.batch[1:] >= merged.batch[:-1]).item())
        self.assertEqual(merged.coord.shape[0], int(merged.scene_counts.sum()))

        # Foreground tokens must match exact coordinates and features
        for k in range(K):
            fg_idx = fg_mask[k].nonzero(as_tuple=True)[0]
            rows = merged.inv_map[k, fg_idx]
            torch.testing.assert_close(merged.coord[rows], coords[fg_idx])
            torch.testing.assert_close(merged.feat[rows], feats[k, fg_idx])
            self.assertTrue(torch.all(merged.batch[rows] == k).item())

            # Background Super-Tokens must match exact arithmetic mean of their mapped members
            bg_idx = (~fg_mask[k]).nonzero(as_tuple=True)[0]
            bg_rows = merged.inv_map[k, bg_idx]
            for uniq_row in bg_rows.unique():
                members = bg_idx[bg_rows == uniq_row]
                torch.testing.assert_close(merged.coord[uniq_row], coords[members].mean(dim=0))
                torch.testing.assert_close(merged.feat[uniq_row], feats[k, members].mean(dim=0))

    def test_edge_cases_all_fg_all_bg_and_bf16(self):
        torch.manual_seed(5)
        K, Ns, C = 3, 24, 6
        coords = torch.randn(Ns, 3) * 0.25
        feats_bf16 = torch.randn(K, Ns, C, dtype=torch.bfloat16)

        all_fg = torch.ones(K, Ns, dtype=torch.bool)
        m_fg = merge_scene_tokens_batched(coords, feats_bf16, all_fg, coarse_voxel_size=0.06)
        self.assertEqual(m_fg.super_counts.sum().item(), 0)
        self.assertTrue(torch.equal(m_fg.inv_map, torch.arange(K * Ns).view(K, Ns)))
        self.assertEqual(m_fg.feat.dtype, torch.bfloat16)

        all_bg = torch.zeros(K, Ns, dtype=torch.bool)
        m_bg = merge_scene_tokens_batched(coords, feats_bf16, all_bg, coarse_voxel_size=0.08)
        self.assertEqual(m_bg.fg_counts.sum().item(), 0)
        self.assertGreater(m_bg.super_counts.sum().item(), 0)
        self.assertTrue(torch.all(m_bg.inv_map >= 0).item())
        self.assertEqual(m_bg.feat.dtype, torch.bfloat16)

        idx_mask = indices_to_fg_mask(torch.tensor([1, 5, 7]), Ns)
        self.assertEqual(idx_mask.shape, (1, Ns))
        self.assertEqual(int(idx_mask.sum()), 3)

    def test_zero_shot_selectors_budget_and_rng_isolation(self):
        torch.manual_seed(99)
        expected_rand = torch.rand(3).clone()
        torch.manual_seed(99)

        K, T, Nr, Ns = 3, 4, 5, 30
        coords = torch.linspace(0.0, 2.0, Ns * 3).view(Ns, 3)
        r_flows = torch.zeros(K, T, Nr, 3)
        r_flows[1] = 2.0  # k=1 robot near the far end of the coordinate range

        for sel in ("uniform", "action_hard", "action_soft_exp", "action_near"):
            mask = select_zero_shot_foreground_mask(
                coords, r_flows, budget_ratio=0.3, selector=sel, seed=12
            )
            self.assertEqual(mask.shape, (K, Ns))
            self.assertEqual(mask.sum(dim=1).tolist(), [9, 9, 9])

        # Verify action_hard transfers shortage cleanly when near stratum is empty
        far_dists = torch.full((K, Ns), 5.0)
        hard_far = select_zero_shot_foreground_mask(
            coords, r_flows, budget_ratio=0.3, selector="action_hard", seed=12, precomputed_dists=far_dists
        )
        self.assertEqual(hard_far.sum(dim=1).tolist(), [9, 9, 9])

        # Verify action_near picks closest points per candidate independently
        near_mask = select_zero_shot_foreground_mask(
            coords, r_flows, budget_ratio=0.2, selector="action_near"
        )
        self.assertEqual(near_mask[0].nonzero(as_tuple=True)[0].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(near_mask[1].nonzero(as_tuple=True)[0].tolist(), [24, 25, 26, 27, 28, 29])

        # Global RNG must be unchanged
        after_rand = torch.rand(3)
        torch.testing.assert_close(after_rand, expected_rand)

    def test_batched_merged_rollout_matches_stageA_at_full_and_preserves_robot(self):
        torch.manual_seed(11)
        Ns, Nr, T, K = 36, 10, 11, 4
        model = _DummyFullModel(channels=16, T=T).eval()
        sc_coord = torch.rand(1, 1, Ns, 3) * 0.6
        sc_feat = torch.randn(1, 1, Ns, 31)
        sc_exists = torch.ones(1, 1, Ns, dtype=torch.bool)
        rgb = torch.randint(0, 255, (1, 16, 16, 3), dtype=torch.uint8)
        r_flows = torch.rand(1, T, Nr, 3) * 0.6
        r_feats = torch.randn(1, T, Nr, 16)
        r_exists = torch.ones(1, T, Nr, dtype=torch.bool)

        single = {
            "scene_flows": sc_coord,
            "scene_features": sc_feat,
            "scene_exists": sc_exists,
            "robot_flows": r_flows,
            "robot_features": r_feats,
            "robot_exists": r_exists,
            "cam0_initial_rgb": rgb,
            "__domain__": ["droid"],
        }
        cands = build_candidate_action_batch(single, num_candidates=K, seed=42)
        obs = encode_observation_once(model, single, use_bf16=False)

        ref = batched_action_rollout(
            model, obs, cands["robot_flows"], cands["robot_features"],
            cands["robot_exists"], cands["gripper_open"],
            action_scene_features_k=cands["scene_features_action"],
            align_per_candidate_grid=True, model_seed=42,
        )

        # Full foreground must match Stage A rollout within 1e-5
        merged_full = batched_merged_rollout(
            model, obs, cands["robot_flows"], cands["robot_features"],
            cands["robot_exists"], cands["gripper_open"],
            fg_mask=torch.ones(K, Ns, dtype=torch.bool),
            coarse_voxel_size=0.06,
            action_scene_features_k=cands["scene_features_action"],
            preserve_full_origin=True, model_seed=42,
        )
        torch.testing.assert_close(merged_full["scene_flows"], ref["scene_flows"], atol=1e-5, rtol=1e-5)
        self.assertEqual(merged_full["merge_stats"]["super_tokens"], 0.0)

        # Super-Token merge + zero-shot selector must preserve 100% of robot tokens and t=0 coord
        orig_fwd = model.dynamics_predictor.predictor_model.forward
        model.dynamics_predictor.predictor_model.forward = model.dynamics_predictor.record_predictor()
        try:
            merged_sub = batched_merged_rollout(
                model, obs, cands["robot_flows"], cands["robot_features"],
                cands["robot_exists"], cands["gripper_open"],
                selector="action_near", budget_ratio=0.25, coarse_voxel_size=0.08,
                action_scene_features_k=cands["scene_features_action"],
                preserve_full_origin=True, model_seed=42,
            )
        finally:
            model.dynamics_predictor.predictor_model.forward = orig_fwd

        self.assertEqual(int(model.dynamics_predictor.seen_is_robot.sum()), K * T * Nr)
        self.assertGreater(merged_sub["merge_stats"]["super_tokens"], 0.0)
        torch.testing.assert_close(merged_sub["scene_flows"][:, 0], sc_coord[0].expand(K, Ns, 3))

        # Drop fallback modes (zero & nearest) must run cleanly and keep exact shapes
        for drop_mode in ("zero", "nearest"):
            dropped = batched_merged_rollout(
                model, obs, cands["robot_flows"], cands["robot_features"],
                cands["robot_exists"], cands["gripper_open"],
                selector="action_near", budget_ratio=0.25, coarse_voxel_size=None,
                drop_unpool=drop_mode, model_seed=42,
            )
            self.assertEqual(dropped["scene_flows"].shape, (K, T, Ns, 3))
            torch.testing.assert_close(dropped["scene_flows"][:, 0], sc_coord[0].expand(K, Ns, 3))


if __name__ == "__main__":
    unittest.main()
