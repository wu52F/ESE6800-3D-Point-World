"""Unit tests for Stage C-v2 Non-Collapsible Persistent Object-Slot SE(3) & Equivariance."""

import math
import unittest

import torch

from experiment.contact_kinematic_adapter import _rotate_quat_z, build_knn_graph, rotate_chunk_batch_z
from experiment.object_slot_se3 import (
    ImplicitMeshGraph,
    ObjectSlotSE3RolloutModule,
    build_static_edge_features,
    compute_ee_rigid_transport,
    extract_world_ee_se3,
    quat_xyzw_to_rotmat,
    rodrigues_so3,
    solve_matched_control_dims,
)
from experiment.recurrent_rollout import SingleChunkControlAdapter


class ObjectSlotSE3Tests(unittest.TestCase):
    def test_z_rotation_quaternion_ee_tokens_and_se3_transport_equivariance(self):
        torch.manual_seed(0)
        T, Nr = 11, 24
        q = torch.randn(T, 4)
        q = q / q.norm(dim=-1, keepdim=True)
        R_orig = quat_xyzw_to_rotmat(q)
        angle = 0.73
        q_rot = _rotate_quat_z(q, angle)
        R_rot = quat_xyzw_to_rotmat(q_rot)

        c, s = math.cos(angle), math.sin(angle)
        Rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(R_rot, Rz.unsqueeze(0) @ R_orig, atol=1e-5))

        p_ee = torch.randn(T, 3)
        pts = torch.randn(32, 3)
        disp = compute_ee_rigid_transport(pts, p_ee, R_orig)
        p_ee_z = p_ee @ Rz.T
        pts_z = pts @ Rz.T
        disp_z = compute_ee_rigid_transport(pts_z, p_ee_z, R_rot)
        self.assertTrue(torch.allclose(disp_z, disp @ Rz.T, atol=1e-5))

        shift = torch.randn(1, 3)
        batch = {
            "robot_flows": torch.randn(1, T, Nr, 3),
            "robot_features": torch.randn(1, T, Nr, 16),
            "__shift_amount__": shift,
            "right_gripper_pose": torch.cat([p_ee + shift, q], dim=-1).unsqueeze(0),
            "right_gripper_open": torch.linspace(1.0, 0.0, T).unsqueeze(0),
        }
        p1, R1, g1, tok1 = extract_world_ee_se3(batch)
        batch_z = rotate_chunk_batch_z(batch, angle)
        p2, R2, g2, tok2 = extract_world_ee_se3(batch_z)
        self.assertEqual(tok1.shape, (T, 22))
        self.assertTrue(torch.allclose(tok1, tok2, atol=1e-5))
        self.assertTrue(torch.allclose(p2, p1 @ Rz.T, atol=1e-5))
        self.assertTrue(torch.allclose(R2, Rz.unsqueeze(0) @ R1, atol=1e-5))
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))

    def test_rodrigues_so3_smooth_at_zero_and_orthonormal(self):
        omega = torch.cat(
            [
                torch.zeros(4, 3),
                torch.randn(12, 3) * 1e-6,
                torch.randn(16, 3) * 0.4,
            ],
            dim=0,
        ).requires_grad_(True)
        R = rodrigues_so3(omega)
        eye = torch.eye(3).unsqueeze(0).expand_as(R)
        self.assertTrue(torch.allclose(R @ R.transpose(-2, -1), eye, atol=1e-5))
        self.assertTrue(torch.allclose(R[:4], eye[:4], atol=1e-6))
        loss = (R * torch.randn_like(R)).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(omega.grad).all())
        self.assertGreater(float(omega.grad[:4].norm()), 0.0)

    def test_object_slot_zero_init_noncollapsible_and_equivariance(self):
        torch.manual_seed(7)
        Ns, K, D, Ds = 72, 16, 128, 96
        w0 = torch.cat(
            [torch.randn(48, 3) * 0.05, torch.randn(Ns - 48, 3) * 0.06 + torch.tensor([1.0, 0.8, 0.0])],
            dim=0,
        )
        w0[0] = 0.0  # Place seed point at foreground centroid so k-NN propagation always connects
        mod = ObjectSlotSE3RolloutModule(
            dim=D, slot_dim=Ds, num_slots=K, contact_dim=26, num_bases=3, pred_steps=10, gate_bias_init=-3.0
        )
        dino0_norm = torch.nn.functional.normalize(torch.randn(Ns, D), dim=-1)
        rgb0 = torch.rand(Ns, 3)
        normals0 = torch.nn.functional.normalize(torch.randn(Ns, 3), dim=-1)
        knn_idx = build_knn_graph(w0, k=8)

        edge_feat0 = build_static_edge_features(w0, dino0_norm, rgb0, normals0, knn_idx)
        _, edge_aff = mod.mesh_graph.predict_edges(edge_feat0)

        w_c0 = torch.randn(D, D, requires_grad=True)
        h_lat0 = torch.tanh(torch.randn(1, Ns, D) @ w_c0)
        base_rel0 = torch.randn(1, 11, Ns, 3) * 0.02

        delta0, _ = mod.predict_chunk0(h_lat0, base_rel0)
        self.assertTrue(torch.allclose(delta0, base_rel0[0, 1:], atol=1e-6))

        # Non-collapsible workspace superpoint check: active foreground > 0.85, far background < 0.01
        d2r0_min = torch.cat([torch.rand(48) * 0.04, torch.full((Ns - 48,), 1.2)], dim=0)
        disp0_mag = torch.cat([torch.rand(48) * 0.03 + 0.01, torch.zeros(Ns - 48)], dim=0)
        slot_ctx, s_slot0 = mod.init_persistent_slots(
            w0_start=w0,
            dino0_norm=dino0_norm,
            rgb0=rgb0,
            normals0=normals0,
            d2r0_min=d2r0_min,
            chunk0_disp_mag=disp0_mag,
            h_lat0=h_lat0,
        )
        self.assertGreater(float(slot_ctx["w_top"][:48].sum(dim=-1).mean().item()), 0.85)
        self.assertLess(float(slot_ctx["w_top"][48:].sum(dim=-1).max().item()), 0.01)

        latch0 = torch.zeros(Ns)
        latch0[0] = 0.9
        diff_latch = ImplicitMeshGraph.propagate_contact_latch(latch0, knn_idx, edge_aff, steps=2)
        self.assertGreater(float(diff_latch[1:48].detach().sum()), 0.0)

        base_enc1 = torch.randn(1, Ns, D)
        desc1 = torch.randn(1, Ns, 26)
        basis1 = torch.randn(1, 10, Ns, 2, 3) * 0.01
        x_start1 = (w0 + delta0[-1]).detach()
        h_lat1 = torch.tanh(
            mod.fuse_boundary(base_enc1, h_lat0, s_slot0, slot_ctx["A0"], desc1, diff_latch, use_slot_xattn=True)[0]
        )
        base_rel1 = torch.randn(1, 11, Ns, 3) * 0.02

        shift = torch.zeros(1, 3)
        q_ee = torch.nn.functional.normalize(torch.randn(11, 4), dim=-1)
        p_ee = torch.randn(11, 3) * 0.1
        ee_batch = {
            "robot_flows": torch.zeros(1, 11, 8, 3),
            "robot_features": torch.zeros(1, 11, 8, 16),
            "__shift_amount__": shift,
            "right_gripper_pose": torch.cat([p_ee, q_ee], dim=-1).unsqueeze(0),
            "right_gripper_open": torch.linspace(1.0, 0.0, 11).unsqueeze(0),
        }
        p_ee1, R_ee1, g_open1, ee_tok1 = extract_world_ee_se3(ee_batch)

        _, h_c1, z1 = mod.fuse_boundary(base_enc1, h_lat0, s_slot0, slot_ctx["A0"], desc1, diff_latch)
        self.assertLess(float(z1.detach().mean()), 0.1)
        delta1_zero, _, _, aux_zero = mod.predict_chunk_m(
            padded_scene_feat=h_lat1,
            h_c=h_c1,
            slot_ctx=slot_ctx,
            prev_s_slot=s_slot0,
            x_start=x_start1,
            base_pred_rel=base_rel1,
            basis_traj=basis1,
            p_ee=p_ee1,
            R_ee=R_ee1,
            g_open=g_open1,
            ee_tokens_body=ee_tok1,
            diffused_latch=diff_latch,
            anchor_lag_norm=torch.zeros(Ns),
            prev_chunk_disp_norm=disp0_mag,
            d2r_chunk_min=d2r0_min,
        )
        self.assertTrue(torch.allclose(delta1_zero, base_rel1[0, 1:], atol=1e-6))
        self.assertAlmostEqual(aux_zero["g_slot_mean"], 0.5, places=4)

        with torch.no_grad():
            mod.slot_vel_head.weight.normal_(std=0.05)
            mod.slot_omega_head.weight.normal_(std=0.05)
            mod.slot_ee_gamma_head.weight.normal_(std=0.05)
            mod.slot_gate_head.weight.normal_(std=0.05)
            mod.kin_head.weight.normal_(std=0.02)
            mod.gate_head.weight.normal_(std=0.02)

        ang = 1.17
        ca, sa = math.cos(ang), math.sin(ang)
        Rz = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        with torch.no_grad():
            slot_ctx_z, s_slot0_z = mod.init_persistent_slots(
                w0_start=w0 @ Rz.T,
                dino0_norm=dino0_norm,
                rgb0=rgb0,
                normals0=normals0 @ Rz.T,
                d2r0_min=d2r0_min,
                chunk0_disp_mag=disp0_mag,
                h_lat0=h_lat0,
            )
            p_eez, R_eez, g_openz, ee_tokz = extract_world_ee_se3(rotate_chunk_batch_z(ee_batch, ang))
            delta1_z, _, spred1_z, _ = mod.predict_chunk_m(
                padded_scene_feat=h_lat1,
                h_c=h_c1,
                slot_ctx=slot_ctx_z,
                prev_s_slot=s_slot0_z,
                x_start=x_start1 @ Rz.T,
                base_pred_rel=base_rel1 @ Rz.T,
                basis_traj=basis1 @ Rz.T,
                p_ee=p_eez,
                R_ee=R_eez,
                g_open=g_openz,
                ee_tokens_body=ee_tokz,
                diffused_latch=diff_latch,
                anchor_lag_norm=torch.zeros(Ns),
                prev_chunk_disp_norm=disp0_mag,
                d2r_chunk_min=d2r0_min,
            )
            delta1_0lag, _, spred1_0lag, _ = mod.predict_chunk_m(
                padded_scene_feat=h_lat1,
                h_c=h_c1,
                slot_ctx=slot_ctx,
                prev_s_slot=s_slot0,
                x_start=x_start1,
                base_pred_rel=base_rel1,
                basis_traj=basis1,
                p_ee=p_ee1,
                R_ee=R_ee1,
                g_open=g_open1,
                ee_tokens_body=ee_tok1,
                diffused_latch=diff_latch,
                anchor_lag_norm=torch.zeros(Ns),
                prev_chunk_disp_norm=disp0_mag,
                d2r_chunk_min=d2r0_min,
            )
        self.assertTrue(torch.allclose(spred1_z, spred1_0lag @ Rz.T, atol=1e-5))
        self.assertTrue(torch.allclose(delta1_z, delta1_0lag @ Rz.T, atol=1e-5))

        with torch.no_grad():
            mod.res_head.weight.normal_(std=0.02)

        delta1, _, spred1, _ = mod.predict_chunk_m(
            padded_scene_feat=h_lat1,
            h_c=h_c1,
            slot_ctx=slot_ctx,
            prev_s_slot=s_slot0,
            x_start=x_start1,
            base_pred_rel=base_rel1,
            basis_traj=basis1,
            p_ee=p_ee1,
            R_ee=R_ee1,
            g_open=g_open1,
            ee_tokens_body=ee_tok1,
            diffused_latch=diff_latch,
            anchor_lag_norm=torch.rand(Ns) * 0.03,
            prev_chunk_disp_norm=disp0_mag,
            d2r_chunk_min=d2r0_min,
        )
        loss = (delta1 - torch.randn_like(delta1)).pow(2).mean() + (spred1 - torch.randn_like(spred1)).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(w_c0.grad)
        self.assertGreater(float(w_c0.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_block.cross_q.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_gru.weight_hh.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_omega_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_vel_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_ee_gamma_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.slot_gate_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.mesh_graph.edge_mlp[0].weight.grad.norm()), 0.0)

    def test_stageC_v2_control_parameter_parity(self):
        mod = ObjectSlotSE3RolloutModule(dim=128, slot_dim=96, num_slots=32, contact_dim=26, num_bases=3, pred_steps=10)
        mod_params = sum(p.numel() for p in mod.parameters())
        post_h, in_h = solve_matched_control_dims(mod_params, dim=128, raw_dim=31, pred_steps=10)
        ctrl = SingleChunkControlAdapter(dim=128, raw_dim=31, pred_steps=10, post_hidden=post_h, in_hidden=in_h)
        bb = 279_326
        t_v2 = bb + mod_params
        t_ct = bb + sum(p.numel() for p in ctrl.parameters())
        self.assertLess(abs(t_ct - t_v2) / t_v2, 0.002)


if __name__ == "__main__":
    unittest.main()
