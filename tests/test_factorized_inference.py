"""CPU unit tests for Stage A observation-action algebraic factorization."""

from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.factorized_inference import (
    ObservationCache,
    _aligned_grid_coords,
    build_candidate_action_batch,
    compute_per_step_dist2robot,
    encode_observation_once,
    fuse_action_scene_features,
)


class _Dummy2DEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Linear(3, channels)

    @staticmethod
    def _extract_camera_data(data_dict):
        return {"cam0": {"rgb": data_dict["cam0_initial_rgb"]}}

    def forward(self, scene_coord, scene_exists, camera_data):
        # Deterministic visual embedding combining coords + image sum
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

    @staticmethod
    def normalize_scene_features(x):
        return (x - 0.5) / 2.0

    def forward(self, data_dict):
        sc0 = data_dict["scene_flows"][:, 0]
        sf0 = self.normalize_scene_features(data_dict["scene_features"][:, 0])
        ex0 = data_dict["scene_exists"][:, 0]
        cam = self.scene_encoder._extract_camera_data(data_dict)
        vis = self.scene_encoder(sc0, ex0, cam)
        cat = torch.cat(
            [self.scene_encoder_norm(vis), self.scene_raw_norm(self.scene_raw_feat_proj(sf0))],
            dim=-1,
        )
        return self.scene_proj(cat)


class _DummyModel(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.channels = channels
        self.device = torch.device("cpu")
        self._domain_to_index = {"droid": 0}
        self.scene_feature_encoder = _DummySceneFeatureEncoder(channels)
        self.register_buffer("scene_norm_mean", torch.full((1, 31), 0.5))
        self.register_buffer("scene_norm_var", torch.full((1, 31), 4.0))


class FactorizedInferenceTests(unittest.TestCase):
    def test_dist2robot_matches_reference(self):
        torch.manual_seed(0)
        sc = torch.randn(25, 3)
        rf = torch.randn(3, 11, 17, 3)
        actual = compute_per_step_dist2robot(sc, rf, chunk_size=7)
        ref = torch.empty(3, 25, 11)
        for k in range(3):
            for t in range(11):
                ref[k, :, t] = torch.cdist(sc, rf[k, t]).min(dim=1).values
        torch.testing.assert_close(actual, ref, atol=2e-4, rtol=1e-4)

    def test_observation_action_algebraic_equivalence(self):
        torch.manual_seed(7)
        model = _DummyModel(channels=16).eval()
        Ns, Nr, T, K = 32, 12, 11, 4
        sc_coord = torch.randn(1, 1, Ns, 3)
        sc_feat = torch.randn(1, 1, Ns, 31)
        sc_exists = torch.ones(1, 1, Ns, dtype=torch.bool)
        rgb = torch.randint(0, 255, (1, 16, 16, 3), dtype=torch.uint8)
        r_flows = torch.randn(1, T, Nr, 3)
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
        obs_cache = encode_observation_once(model, single, use_bf16=False)
        fused_k = fuse_action_scene_features(
            model,
            obs_cache,
            cands["robot_flows"],
            cands["gripper_open"],
            action_scene_features_k=cands["scene_features_action"],
        )

        # Compare against running full SceneFeatureEncoder independently for each candidate
        refs = []
        for k in range(K):
            inp_k = {
                "scene_flows": sc_coord,
                "scene_features": cands["scene_features_full"][k : k + 1],
                "scene_exists": sc_exists,
                "cam0_initial_rgb": rgb,
            }
            refs.append(model.scene_feature_encoder(inp_k))
        ref_k = torch.cat(refs, dim=0)
        torch.testing.assert_close(fused_k, ref_k, atol=1e-5, rtol=1e-5)

    def test_candidate_generator_preserves_k0_and_t0_pose(self):
        torch.manual_seed(11)
        Ns, Nr, T = 20, 8, 11
        r_flows = torch.randn(1, T, Nr, 3)
        sc_coord = torch.randn(1, 1, Ns, 3)
        sc_feat = torch.randn(1, 1, Ns, 31)
        sc_feat[0, 0, :, 9:20] = 1.0
        sc_feat[0, 0, :, 20:31] = compute_per_step_dist2robot(sc_coord[0, 0], r_flows)[0]
        single = {
            "scene_flows": sc_coord,
            "scene_features": sc_feat,
            "scene_exists": torch.ones(1, 1, Ns, dtype=torch.bool),
            "robot_flows": r_flows,
            "robot_features": torch.randn(1, T, Nr, 16),
            "robot_exists": torch.ones(1, T, Nr, dtype=torch.bool),
        }
        cands = build_candidate_action_batch(single, num_candidates=4, seed=42)
        torch.testing.assert_close(cands["robot_flows"][0], r_flows[0])
        torch.testing.assert_close(cands["scene_features_full"][0], sc_feat[0])
        for k in range(1, 4):
            torch.testing.assert_close(cands["robot_flows"][k, 0], r_flows[0, 0])
            self.assertGreater((cands["robot_flows"][k, -1] - r_flows[0, -1]).abs().max().item(), 1e-4)

    def test_aligned_grid_coords_matches_per_item_origin(self):
        c0 = torch.tensor([[0.0, 0.0, 0.0], [0.032, 0.032, 0.032]])
        c1 = torch.tensor([[10.0, 10.0, 10.0], [10.032, 10.032, 10.032]])
        coord = torch.stack([c0, c1], dim=0)
        exists = torch.ones(2, 2, dtype=torch.bool)
        grid = _aligned_grid_coords(coord, exists, torch.tensor([0.015]))
        self.assertTrue(torch.equal(grid[:2], grid[2:]))


if __name__ == "__main__":
    unittest.main()
