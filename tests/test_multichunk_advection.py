"""Unit tests for Stage A world-frame advection, trajectory stitching, and Chamfer metrics."""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "PointWorld")]

from experiment.multichunk_advection import (
    audit_boundary_velocity_cosine,
    bidirectional_chamfer_cm,
    build_advected_chunk_inputs,
    recenter_for_chunk,
    stitch_multichunk_gt,
    uncenter_to_world,
)


class _DummySceneEncoder2D:
    def _extract_camera_data(self, data_dict):
        return {}

    def __call__(self, scene_coord, scene_exists, camera_data):
        return torch.ones((1, scene_coord.shape[1], 8), dtype=torch.float32, device=scene_coord.device)


class _DummySceneFeatureEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scene_encoder = _DummySceneEncoder2D()
        self.scene_raw_feat_proj = torch.nn.Linear(31, 8)
        self.scene_encoder_norm = torch.nn.Identity()
        self.scene_raw_norm = torch.nn.Identity()
        self.scene_proj = torch.nn.Linear(16, 8)


class _DummyModel:
    def __init__(self):
        self._domain_to_index = {"droid": 0}
        self._current_domain_indices = None
        self.scene_feature_encoder = _DummySceneFeatureEncoder()

    def normalize_scene_features(self, feat):
        return feat


def _make_chunk_batch(world_scene: torch.Tensor, world_robot: torch.Tensor, gripper_val: float) -> dict:
    comb_center = torch.cat([world_scene[0], world_robot[0]], dim=0).mean(dim=0)
    shift = -comb_center  # matches transforms.center_shift: centered = world - comb_center = world + shift
    Ns, Nr, T = world_scene.shape[1], world_robot.shape[1], world_scene.shape[0]
    raw_sf = torch.zeros((1, 1, Ns, 31), dtype=torch.float32)
    raw_sf[0, 0, :, :3] = world_scene[0] + shift
    raw_sf[0, 0, :, 3:6] = 0.5
    raw_sf[0, 0, :, 6:9] = torch.tensor([0.0, 0.0, 1.0])
    raw_sf[0, 0, :, 9:20] = gripper_val

    rf = torch.zeros((1, T, Nr, 16), dtype=torch.float32)
    rf[0, :, :, :3] = world_robot + shift
    return {
        "scene_flows": (world_scene + shift).unsqueeze(0),
        "gt_scene_flows": (world_scene + shift).unsqueeze(0),
        "scene_features": raw_sf,
        "scene_exists": torch.ones((1, T, Ns), dtype=torch.bool),
        "scene_supervised_mask": torch.ones((1, T, Ns), dtype=torch.bool),
        "scene_filter_mask": torch.ones((1, T, Ns), dtype=torch.bool),
        "robot_flows": (world_robot + shift).unsqueeze(0),
        "robot_features": rf,
        "robot_exists": torch.ones((1, T, Nr), dtype=torch.bool),
        "__shift_amount__": shift.unsqueeze(0),
        "__domain__": ["droid"],
    }


class MultiChunkAdvectionTests(unittest.TestCase):
    def test_uncenter_recenter_roundtrip(self):
        w_scene = torch.tensor([[1.0, 2.0, 0.5], [1.2, 2.1, 0.6]])
        w_robot = torch.tensor([[[0.8, 1.8, 0.7]]])
        shift = torch.tensor([-1.0, -2.0, -0.55])
        centered = w_scene + shift
        torch.testing.assert_close(uncenter_to_world(centered, shift), w_scene)

        sc, rc, cc = recenter_for_chunk(w_scene, w_robot)
        expected_cc = torch.cat([w_scene, w_robot[0]], dim=0).mean(dim=0)
        torch.testing.assert_close(cc, expected_cc)
        torch.testing.assert_close(sc + cc, w_scene)
        torch.testing.assert_close(rc + cc, w_robot)

    def test_build_advected_chunk_inputs_layout_and_dist2robot(self):
        torch.manual_seed(0)
        Ns, Nr, T = 6, 4, 11
        w_s1 = torch.zeros((T, Ns, 3))
        w_s1[0, :, 0] = torch.linspace(0.0, 0.5, Ns)
        w_r1 = torch.zeros((T, Nr, 3))
        w_r1[:, :, 1] = 0.2
        w_r1[:, :, 0] = torch.linspace(0.0, 0.3, T).unsqueeze(1)
        b0 = _make_chunk_batch(w_s1, w_r1, gripper_val=1.0)
        b1 = _make_chunk_batch(w_s1 + 0.05, w_r1 + 0.05, gripper_val=0.0)

        model = _DummyModel()
        dino0 = torch.randn((1, Ns, 8))
        adv_world_start = torch.full((Ns, 3), 0.3)
        adv_world_start[0] = (w_r1 + 0.05)[5, 0]  # zero distance to robot at step 5

        in_m, enc_m, cc = build_advected_chunk_inputs(model, b0, dino0, adv_world_start, b1)
        self.assertEqual(in_m["scene_features"].shape, (1, 1, Ns, 31))
        self.assertEqual(enc_m.shape, (1, Ns, 8))
        # Verify robot_features[..., :3] matches recentered robot_flows exactly
        torch.testing.assert_close(in_m["robot_features"][..., :3], in_m["robot_flows"], atol=1e-5, rtol=1e-5)
        # Verify dist2robot at step 5 for point 0 is 0 and gripper_open updated to b1's 0.0
        self.assertAlmostEqual(float(in_m["scene_features"][0, 0, 0, 20 + 5]), 0.0, places=5)
        self.assertTrue((in_m["scene_features"][0, 0, :, 9:20] == 0.0).all().item())

    def test_stitch_multichunk_gt_and_velocity_cosine_reversal(self):
        T, Ns, Nr = 11, 12, 3
        w0 = torch.zeros((T, Ns, 3))
        base = torch.stack([torch.arange(Ns).float() * 0.05, torch.zeros(Ns), torch.zeros(Ns)], dim=-1)
        w0[:] = base.unsqueeze(0)
        # Chunk 0 moves first 4 points forward (+X by +0.05m over 10 steps)
        for t in range(T):
            w0[t, :4, 0] += 0.005 * t

        # Chunk 1 re-initializes near t=10 (+3mm offset) and reverses direction (-X by -0.06m)
        w1 = w0[10:11].repeat(T, 1, 1).clone()
        w1 += 0.003
        for t in range(T):
            w1[t, :4, 0] -= 0.006 * t
        # Break last point beyond 1.5 cm match radius to verify survivor filtering
        w1[:, -1, 2] += 0.10

        r0 = torch.zeros((T, Nr, 3))
        b0 = _make_chunk_batch(w0, r0, 1.0)
        b1 = _make_chunk_batch(w1, r0, 0.0)
        # Dummy t=0 confidence mask can be all False upstream (since log_var[:, 0] == 0);
        # verify stitch_multichunk_gt ignores scene_filter_mask[:, 0] and uses t=10 only.
        b0["scene_filter_mask"][0, 0] = False
        b1["scene_filter_mask"][0, 0] = False

        stitched = stitch_multichunk_gt([b0, b1], match_radius_m=0.015, active_mover_threshold_m=0.015)
        self.assertEqual(int(stitched["alive_at_h"][20].sum()), Ns - 1)
        # Reversing velocity produces cos = -1.0
        vel_audit = audit_boundary_velocity_cosine(stitched, active_step_thresh_m=0.015)
        self.assertLess(vel_audit["cos1_mean"], -0.9)
        self.assertLess(vel_audit["cos3_mean"], -0.9)

    def test_bidirectional_chamfer_exact(self):
        p = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        g = torch.tensor([[0.03, 0.0, 0.0], [1.03, 0.0, 0.0]])
        ch = bidirectional_chamfer_cm(p, g)
        self.assertAlmostEqual(ch, 3.0, places=4)
        self.assertIsNone(bidirectional_chamfer_cm(p[:0], g))


if __name__ == "__main__":
    unittest.main()
