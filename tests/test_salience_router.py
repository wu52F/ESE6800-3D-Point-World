"""CPU unit tests for Stage C salience router, affinity propagation, and split disjointness."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.factorized_inference import (
    batched_action_rollout,
    build_candidate_action_batch,
    build_observation_affinity_graph,
    encode_observation_once,
)
from experiment.salience_router import (
    AffinityConfig,
    SalienceRouterMLP,
    batched_routed_rollout,
    count_parameters,
    load_router_checkpoint,
    propagate_dino_affinity,
    save_router_checkpoint,
    select_routed_foreground_mask,
)


class _Dummy2DEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Linear(3, channels)
        self.feat_proj = nn.Linear(32, channels)

    @staticmethod
    def _extract_camera_data(data_dict):
        return {"cam0": {"rgb": data_dict["cam0_initial_rgb"]}}

    def forward(self, scene_coord, scene_exists, camera_data):
        img_bias = camera_data["cam0"]["rgb"].float().mean() * 0.01
        raw_agg = self.proj(scene_coord).repeat(1, 1, 2)[:, :, :32] + img_bias
        out = self.feat_proj(raw_agg)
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


def _make_dummy_inputs(Ns: int = 80, T: int = 11, Nr: int = 16) -> dict:
    return {
        "scene_flows": torch.rand(1, 1, Ns, 3) * 0.6,
        "scene_features": torch.randn(1, 1, Ns, 31),
        "scene_exists": torch.ones(1, 1, Ns, dtype=torch.bool),
        "robot_flows": torch.rand(1, T, Nr, 3) * 0.6,
        "robot_features": torch.randn(1, T, Nr, 16),
        "robot_exists": torch.ones(1, T, Nr, dtype=torch.bool),
        "cam0_initial_rgb": torch.randint(0, 255, (1, 16, 16, 3), dtype=torch.uint8),
        "__domain__": ["droid"],
    }


class SalienceRouterTests(unittest.TestCase):
    def test_parameter_count_and_checkpoint_roundtrip(self):
        router = SalienceRouterMLP(
            in_dim=264, vis_dim=32, act_dim=32, kin_dim=16, hidden_dim=64, dropout=0.15, residual_scale=0.75
        )
        self.assertEqual(count_parameters(router), 14309)

        x = torch.randn(2, 50, 264)
        router.eval()
        expected = router.predict_probs(x)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "router.pt"
            save_router_checkpoint(ckpt, router, {"epoch": 3})
            loaded, meta = load_router_checkpoint(ckpt, device="cpu")
            self.assertEqual(meta["epoch"], 3)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            torch.testing.assert_close(loaded.predict_probs(x), expected, atol=1e-6, rtol=1e-6)

    def test_dino_affinity_propagates_rigid_object_not_table(self):
        coords = torch.tensor(
            [
                [0.00, 0.00, 0.20],  # 0: contacted seed end of rigid tool
                [0.08, 0.00, 0.20],  # 1: middle of rigid tool
                [0.16, 0.00, 0.20],  # 2: outer half of tool
                [0.24, 0.00, 0.20],  # 3: far tip (24 cm away from seed)
                [0.00, 0.03, 0.20],  # 4: nearby table (3 cm away, orthogonal semantics)
                [0.60, 0.60, 0.20],  # 5: far same-semantics distractor outside radius
            ],
            dtype=torch.float32,
        )
        e0 = torch.zeros(16, dtype=torch.float32)
        e0[0] = 1.0
        e1 = torch.zeros(16, dtype=torch.float32)
        e1[1] = 1.0
        dino = torch.stack([e0, e0, e0, e0, e1, e0], dim=0)
        scores = torch.tensor(
            [
                [0.95, 0.10, 0.05, 0.02, 0.01, 0.01],
                [0.05, 0.05, 0.05, 0.05, 0.01, 0.01],  # candidate 1 has no active seed
            ],
            dtype=torch.float32,
        )

        # Direct geometry path
        out_direct = propagate_dino_affinity(
            scores=scores,
            scene_coord0=coords,
            dino_semantic_norm=dino,
            seed_ratio=0.5,
            seed_threshold=0.5,
            affinity_radius_m=0.26,
            distance_decay_m=0.45,
            cosine_threshold=0.80,
            cosine_midpoint=0.82,
            cosine_temp=0.035,
            k_aff=4,
            prop_scale=0.94,
            num_hops=1,
        )
        self.assertGreater(float(out_direct[0, 3]), 0.45)
        self.assertLess(float(out_direct[0, 4]), 0.02)
        self.assertLess(float(out_direct[0, 5]), 0.02)
        torch.testing.assert_close(out_direct[1], scores[1])

        # Precomputed O(1) graph path must match direct geometry path identically
        nbr_idx, nbr_w = build_observation_affinity_graph(
            coords, dino, affinity_radius_m=0.26, distance_decay_m=0.45,
            cosine_threshold=0.80, cosine_midpoint=0.82, cosine_temp=0.035, k_aff=4,
        )
        out_cached = propagate_dino_affinity(
            scores=scores,
            affinity_nbr_idx=nbr_idx,
            affinity_nbr_weight=nbr_w,
            seed_ratio=0.5,
            seed_threshold=0.5,
            prop_scale=0.94,
            num_hops=1,
        )
        torch.testing.assert_close(out_cached, out_direct, atol=1e-6, rtol=1e-6)

    def test_stratified_budget_and_anchor_floor_conservation(self):
        K, Ns = 3, 120
        coords = torch.linspace(0.0, 0.8, Ns * 3).view(Ns, 3)
        salience = torch.linspace(0.0, 1.0, Ns).unsqueeze(0).expand(K, Ns).clone()
        rng_state = torch.get_rng_state()
        mask = select_routed_foreground_mask(
            salience,
            budget_ratio=0.25,
            anchor_floor_ratio=0.09,
            scene_coord0=coords,
            anchor_voxel_m=0.085,
            seed=7,
        )
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
        self.assertEqual(mask.sum(dim=1).tolist(), [30, 30, 30])
        # floor(120 * 0.25) - floor(120 * 0.09) = 30 - 10 = 20 top salience tokens always preserved
        self.assertTrue(bool(mask[:, -20:].all().item()))

        mask_zero_floor = select_routed_foreground_mask(salience, budget_ratio=0.25, anchor_floor_ratio=0.0, seed=7)
        self.assertEqual(mask_zero_floor.sum(dim=1).tolist(), [30, 30, 30])
        self.assertTrue(bool(mask_zero_floor[:, -30:].all().item()))

    def test_end_to_end_batched_routed_rollout(self):
        torch.manual_seed(0)
        model = _DummyFullModel(channels=16, T=11).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        inputs = _make_dummy_inputs(Ns=80, T=11, Nr=16)

        obs_cache = encode_observation_once(model, inputs, use_bf16=False, cache_router_features=True)
        self.assertIsNotNone(obs_cache.vis_norm)
        self.assertIsNotNone(obs_cache.dino_semantic_norm)
        self.assertIsNotNone(obs_cache.scene_static_raw)
        self.assertIsNotNone(obs_cache.affinity_nbr_idx)
        self.assertIsNotNone(obs_cache.affinity_nbr_weight)

        router = SalienceRouterMLP(in_dim=40, vis_dim=12, act_dim=12, kin_dim=8, hidden_dim=16, dropout=0.0).eval()
        batch = build_candidate_action_batch(inputs, num_candidates=3, seed=12)

        out = batched_routed_rollout(
            model=model,
            obs_cache=obs_cache,
            router=router,
            robot_flows_k=batch["robot_flows"],
            robot_features_k=batch["robot_features"],
            robot_exists_k=batch["robot_exists"],
            gripper_open_k=batch["gripper_open"],
            budget_ratio=0.25,
            anchor_floor_ratio=0.09,
            coarse_voxel_size=0.06,
            use_affinity_prop=True,
            affinity_cfg=AffinityConfig(seed_ratio=0.1, seed_threshold=0.2),
            action_scene_features_k=batch["scene_features_action"],
            model_seed=42,
        )
        self.assertEqual(tuple(out["scene_flows"].shape), (3, 11, 80, 3))
        self.assertEqual(out["fg_mask"].sum(dim=1).tolist(), [20, 20, 20])
        self.assertEqual(float(out["merge_stats"]["fg_tokens"]), 20.0)

        ref = batched_action_rollout(
            model=model,
            obs_cache=obs_cache,
            robot_flows_k=batch["robot_flows"],
            robot_features_k=batch["robot_features"],
            robot_exists_k=batch["robot_exists"],
            gripper_open_k=batch["gripper_open"],
            action_scene_features_k=batch["scene_features_action"],
            model_seed=42,
        )
        full = batched_routed_rollout(
            model=model,
            obs_cache=obs_cache,
            router=router,
            robot_flows_k=batch["robot_flows"],
            robot_features_k=batch["robot_features"],
            robot_exists_k=batch["robot_exists"],
            gripper_open_k=batch["gripper_open"],
            budget_ratio=1.0,
            anchor_floor_ratio=0.0,
            coarse_voxel_size=0.06,
            use_affinity_prop=False,
            action_scene_features_k=batch["scene_features_action"],
            model_seed=42,
        )
        torch.testing.assert_close(full["scene_flows"], ref["scene_flows"], atol=1e-5, rtol=1e-5)

    def test_disjoint_train_split_has_zero_dev_eval_overlap(self):
        split_path = ROOT / "configs/splits/router_train_clips.json"
        self.assertTrue(split_path.is_file())
        router_split = json.loads(split_path.read_text(encoding="utf-8"))
        dev_eps = {r["episode_id"] for r in json.loads((ROOT / "configs/splits/dev_episodes.json").read_text())["episodes"]}
        eval_eps = {r["episode_id"] for r in json.loads((ROOT / "configs/splits/eval_episodes.json").read_text())["episodes"]}

        train_eps = set(router_split["train_episodes"])
        val_eps = set(router_split["val_episodes"])
        self.assertEqual(len(train_eps & val_eps), 0)
        self.assertEqual(len((train_eps | val_eps) & dev_eps), 0)
        self.assertEqual(len((train_eps | val_eps) & eval_eps), 0)
        self.assertEqual(router_split["overlap_with_dev_episodes"], 0)
        self.assertEqual(router_split["overlap_with_eval_episodes"], 0)


if __name__ == "__main__":
    unittest.main()
