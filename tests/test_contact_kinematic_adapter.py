"""Unit tests for Stage B rigid-gated SVD normals, ContactLatchState, and Zero-Linear adapter."""

import math
import unittest

import torch

from experiment.contact_kinematic_adapter import (
    CONTACT_HISTORY_DIM,
    NAIVE_VELOCITY_DIM,
    BoundaryStateAdapter,
    build_knn_graph,
    extract_contact_history_features,
    extract_naive_velocity_features,
    init_contact_latch_state,
    rotate_chunk_batch_z,
    rotate_world_vectors_z,
    transport_normals_kabsch_svd,
)
from experiment.multichunk_advection import stitch_multichunk_gt_dense, uncenter_to_world


class KabschNormalTransportTests(unittest.TestCase):
    def test_exact_so3_rotation_recovery_and_noise_rejection(self):
        torch.manual_seed(0)
        ns = 64
        # 1) Rigid moving object patch (disp > 2.5 cm, low RMSE)
        p_move = torch.randn(ns // 2, 3) * 0.08 + torch.tensor([0.5, 0.0, 0.2])
        # 2) Noisy static background drifting ~1.5 cm coherently -> rejected by 2.5 cm gate
        p_stat = torch.randn(ns // 2, 3) * 0.08 + torch.tensor([-1.0, -1.0, 0.0])
        pts0 = torch.cat([p_move, p_stat], dim=0)

        ang = math.radians(37.0)
        axis = torch.tensor([0.3, -0.5, 0.8])
        axis = axis / axis.norm()
        K = torch.tensor(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        R_gt = torch.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)

        t_vec = torch.tensor([0.12, -0.07, 0.05])
        q_move = (R_gt @ p_move.T).T + t_vec
        q_stat = p_stat + torch.tensor([0.012, -0.008, 0.005])
        pts1 = torch.cat([q_move, q_stat], dim=0)

        n0 = torch.randn(ns, 3)
        n0 = n0 / n0.norm(dim=-1, keepdim=True)
        knn_idx = build_knn_graph(pts0, k=16)
        n1 = transport_normals_kabsch_svd(pts0, pts1, n0, knn_idx, active_disp_thresh_m=0.025, max_rmse_m=0.010)

        n_move_gt = (R_gt @ n0[: ns // 2].T).T
        self.assertTrue(torch.allclose(n1[: ns // 2], n_move_gt, atol=1e-4))
        self.assertTrue(torch.allclose(n1[ns // 2 :], n0[ns // 2 :], atol=1e-6))

        # 3) Large non-rigid shear (> 2.5 cm) must be rejected by RMSE gate (< 1.0 cm)
        q_shear = p_move + torch.randn_like(p_move) * 0.04 + torch.tensor([0.05, 0.0, 0.0])
        n_shear = transport_normals_kabsch_svd(
            p_move, q_shear, n0[: ns // 2], build_knn_graph(p_move, k=16), active_disp_thresh_m=0.025, max_rmse_m=0.010
        )
        self.assertTrue(torch.allclose(n_shear, n0[: ns // 2], atol=1e-6))


class BoundaryStateAdapterTests(unittest.TestCase):
    def test_zero_linear_identity_and_non_zero_step0_gradients(self):
        torch.manual_seed(7)
        B, Ns, D, T_pred = 1, 32, 128, 10
        adapter = BoundaryStateAdapter(CONTACT_HISTORY_DIM, num_bases=2, hidden_dim=128, pred_steps=T_pred)

        desc = torch.randn(B, Ns, CONTACT_HISTORY_DIM)
        base_enc = torch.randn(B, Ns, D)
        basis = torch.randn(B, T_pred, Ns, 2, 3)

        W_fake = torch.randn(D, D) * 0.2
        W_head = torch.randn(D, 3 * (T_pred + 1)) * 0.1

        tilde_enc, h_desc = adapter.encode_input(desc, base_enc)
        self.assertTrue(torch.allclose(tilde_enc, base_enc, atol=1e-6))

        psf = torch.tanh(tilde_enc @ W_fake)
        base_rel = (psf @ W_head).view(B, Ns, T_pred + 1, 3).permute(0, 2, 1, 3)
        delta_final, aux = adapter.modulate_output(psf, h_desc, base_rel, basis)
        self.assertTrue(torch.allclose(delta_final, base_rel[:, 1:], atol=1e-6))
        self.assertTrue(torch.allclose(aux["s_keep"], torch.ones_like(aux["s_keep"]), atol=1e-6))

        target = torch.randn_like(delta_final)
        loss = (delta_final - target).pow(2).mean()
        loss.backward()

        for pname, param in [
            ("mlp_in_zero_proj.weight", adapter.mlp_in_zero_proj.weight),
            ("gate_head.weight", adapter.gate_head.weight),
            ("kin_head.weight", adapter.kin_head.weight),
            ("res_head.weight", adapter.res_head.weight),
        ]:
            g_norm = float(param.grad.norm().item())
            self.assertGreater(g_norm, 0.0, f"Zero gradient at step 0 on {pname}")
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_contact_latch_persistence_and_naive_velocity_shapes(self):
        torch.manual_seed(1)
        T, Ns, Nr = 11, 24, 10
        pred_seq = torch.zeros(T, Ns, 3)
        r_prev = torch.zeros(T, Nr, 3)
        # First 4 scene points close to closed gripper and moving together (+4 cm)
        pred_seq[:, :4, 0] = torch.linspace(0.0, 0.04, T).unsqueeze(-1)
        r_prev[:, :, 0] = torch.linspace(0.0, 0.04, T).unsqueeze(-1)
        ex_prev = torch.ones(T, Nr, dtype=torch.bool)
        g_prev = torch.zeros(T, 1)  # closed

        r_next = r_prev[-1:].repeat(T, 1, 1) + torch.linspace(0.0, 0.05, T).view(T, 1, 1)
        ex_next = torch.ones(T, Nr, dtype=torch.bool)
        g_next = torch.zeros(T, 1)

        st0 = init_contact_latch_state(Ns, pred_seq.device)
        desc_c, basis_c, st1 = extract_contact_history_features(
            pred_seq, r_prev, ex_prev, g_prev, r_next, ex_next, g_next, latch_state=st0
        )
        desc_v, basis_v = extract_naive_velocity_features(pred_seq)
        self.assertEqual(tuple(desc_c.shape), (1, Ns, CONTACT_HISTORY_DIM))
        self.assertEqual(tuple(basis_c.shape), (1, 10, Ns, 2, 3))
        self.assertEqual(tuple(desc_v.shape), (1, Ns, NAIVE_VELOCITY_DIM))
        self.assertEqual(tuple(basis_v.shape), (1, 10, Ns, 1, 3))
        self.assertGreater(float(st1["latch_prob"][:4].mean()), 0.8)
        self.assertTrue(torch.isfinite(desc_c).all())
        self.assertTrue(torch.isfinite(desc_v).all())

    def test_dense_gt_stitcher(self):
        T, Ns = 11, 16
        w0 = torch.zeros(T, Ns, 3)
        for t in range(T):
            w0[t, :6, 0] = 0.01 * t
        w1 = w0[-1:].repeat(T, 1, 1).clone()
        for t in range(T):
            w1[t, :6, 0] += 0.01 * t

        def _mk(w):
            return {
                "__shift_amount__": torch.zeros(1, 3),
                "gt_scene_flows": w.unsqueeze(0),
                "scene_exists": torch.ones(1, T, Ns, dtype=torch.bool),
                "scene_supervised_mask": torch.ones(1, T, Ns, dtype=torch.bool),
                "scene_filter_mask": torch.ones(1, T, Ns, dtype=torch.bool),
            }

        res = stitch_multichunk_gt_dense([_mk(w0), _mk(w1)], match_radius_m=0.025, true_mover_threshold_m=0.05)
        self.assertEqual(len(res["gt_trajs"]), 2)
        self.assertEqual(int(res["true_mover_mask"].sum()), 6)
        self.assertEqual(int(res["static_mask_at_h"][20].sum()), 10)
        self.assertTrue(torch.allclose(res["gt_trajs"][1][:, :6, 0], (0.10 + 0.01 * torch.arange(T)).unsqueeze(-1).expand(-1, 6), atol=1e-5))

    def test_z_rotation_consistency(self):
        torch.manual_seed(3)
        batch = {
            "robot_flows": torch.randn(1, 11, 8, 3),
            "robot_features": torch.randn(1, 11, 8, 16),
            "__shift_amount__": torch.randn(1, 3),
        }
        ang = 0.73
        r_orig = uncenter_to_world(batch["robot_flows"][0], batch["__shift_amount__"][0])
        rot_batch = rotate_chunk_batch_z(batch, ang)
        r_rot = uncenter_to_world(rot_batch["robot_flows"][0], rot_batch["__shift_amount__"][0])
        r_expected = rotate_world_vectors_z(r_orig, ang)
        self.assertTrue(torch.allclose(r_rot, r_expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
