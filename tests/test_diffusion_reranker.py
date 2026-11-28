"""Unit tests for Stage D Conditional Diffusion Policy, batched GPU FK, and Best-of-K reranking."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "PointWorld") not in sys.path:
    sys.path.insert(0, str(ROOT / "PointWorld"))

from experiment.contact_kinematic_adapter import build_knn_graph
from experiment.diffusion_reranker import (
    ACTION_DIM,
    GOAL_TOKEN_DIM,
    HIST_DIM,
    HORIZON_STEPS,
    N_GOAL_TOKENS,
    N_SCENE_TOKENS,
    OBS_DIM,
    OBS_HIST_DIM,
    SCENE_TOKEN_DIM,
    ActionNormalizer,
    BatchedRobotFlowSynthesizer,
    ConditionalUNet1D,
    CosineNoiseScheduler,
    SceneObservationEncoder,
    SpatialGoalCrossAttnUNet1D,
    SpatialGoalPolicyEncoder,
    compute_leakfree_goal_trajectory_cost,
    extract_leakfree_goal_regions,
    extract_spatial_scene_goal_tokens,
    gripper_pos_to_open,
    plan_cem_warmstarted_16,
    rollout_batched_candidates_stageD,
    spearman_rank_correlation,
)
from experiment.multichunk_advection import uncenter_to_world
from experiment.pointworld_adapter import load_model
from experiment.recurrent_rollout import (
    RecurrentRolloutModule,
    inject_ptv3_lightweight_adaptation,
    load_backbone_trainable_state,
)
from scripts.run_stageA_multichunk import _load_wds_test_batches, _to_cuda


class DiffusionRerankerTests(unittest.TestCase):
    def test_action_normalizer_and_gripper_convention(self):
        self.assertTrue(
            torch.equal(
                gripper_pos_to_open(torch.tensor([0.0, 0.05, 0.15, 0.68])),
                torch.tensor([1.0, 1.0, 0.0, 0.0]),
            )
        )
        q = torch.zeros((6, 31, 7)) + torch.linspace(0.0, 0.5, 31).view(1, 31, 1)
        q[:, :, 3] = -1.5 + 0.1 * torch.linspace(0.0, 1.0, 31).view(1, 31)
        q[:, :, 5] = 1.8
        g = torch.linspace(0.0, 0.6, 31).unsqueeze(0).expand(6, 31)
        norm = ActionNormalizer().fit(q, g)
        enc = norm.encode(q, g)
        self.assertEqual(enc.shape, (6, HORIZON_STEPS, ACTION_DIM))
        q_dec, g_dec = norm.decode(enc, q[:, 0], g[:, 0])
        self.assertTrue(torch.allclose(q_dec, q, atol=1e-4))
        self.assertTrue(torch.allclose(g_dec, g, atol=1e-4))

    def test_unet_and_ddim_multimodal_candidate_sampling(self):
        torch.manual_seed(0)
        obs_enc = SceneObservationEncoder(OBS_DIM, 256)
        obs_enc.fit_norm(torch.randn(12, OBS_DIM))
        unet = ConditionalUNet1D(ACTION_DIM, 256)
        sched = CosineNoiseScheduler(100)

        obs = torch.randn(4, OBS_DIM)
        keep = torch.tensor([True, True, False, True])
        cond = obs_enc(obs, keep_mask=keep)
        self.assertTrue(torch.allclose(cond[2], obs_enc.null_cond.squeeze(0), atol=1e-6))

        t = torch.tensor([0, 25, 50, 99])
        x0 = torch.randn(4, HORIZON_STEPS, ACTION_DIM)
        xt = sched.add_noise(x0, torch.randn_like(x0), t)
        eps = unet(xt, t, cond)
        self.assertEqual(eps.shape, (4, HORIZON_STEPS, ACTION_DIM))
        loss = eps.pow(2).mean()
        loss.backward()
        for p in unet.parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())

        q = torch.zeros((4, 31, 7))
        q[:, :, 3] = -1.5
        q[:, :, 5] = 1.5
        norm = ActionNormalizer().fit(q, torch.zeros((4, 31)))
        with torch.no_grad():
            q8, g8 = sched.sample_candidates(
                unet, obs_enc, obs[0], norm, q[0, 0], torch.tensor(0.0), K=8, num_inference_steps=6, seed=42
            )
            q4, _ = sched.sample_candidates(
                unet, obs_enc, obs[0], norm, q[0, 0], torch.tensor(0.0), K=4, num_inference_steps=6, seed=42
            )
        self.assertEqual(q8.shape, (8, 31, 7))
        self.assertEqual(g8.shape, (8, 31))
        self.assertTrue(torch.allclose(q8[0], q4[0], atol=1e-5))
        self.assertGreater(float((q8[1:] - q8[0:1]).abs().max().item()), 1e-3)

    def test_spearman_rank_correlation(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(spearman_rank_correlation(x, x), 1.0, places=7)
        self.assertAlmostEqual(spearman_rank_correlation(x, -x), -1.0, places=7)

    def test_leakfree_goal_scorer_and_spatial_goal_crossattn_policy(self):
        torch.manual_seed(7)
        # Synthetic tabletop scene: static table (160 pts) + object cluster at (0.3, 0.0, 0.1) (40 pts)
        gx, gy = torch.meshgrid(torch.linspace(0.0, 0.6, 16), torch.linspace(-0.3, 0.3, 10), indexing="xy")
        table = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.zeros(160)], dim=-1)
        obj_src = torch.tensor([0.30, 0.00, 0.05]).unsqueeze(0) + 0.02 * torch.randn(40, 3)
        obj_tgt = torch.tensor([0.42, 0.18, 0.05]).unsqueeze(0) + 0.02 * torch.randn(40, 3)
        p0 = torch.cat([table, obj_src], dim=0)
        p_goal = torch.cat([table + 0.002 * torch.randn_like(table), obj_tgt], dim=0)
        ee0 = torch.tensor([0.28, -0.02, 0.12])

        regions = extract_leakfree_goal_regions(p0, p_goal, ee0)
        self.assertGreaterEqual(int(regions["m_src_idx"].numel()), 15)
        self.assertGreaterEqual(int(regions["m_tgt_pts"].shape[0]), 15)

        # Also verify p0_sensor_ref excludes unmodeled background walls > 0.18 m from p0
        far_wall = torch.tensor([[2.0, 2.0, 0.8], [2.1, 2.0, 0.8]])
        reg_ref = extract_leakfree_goal_regions(
            p0, torch.cat([p_goal, far_wall], dim=0), ee0, p0_sensor_ref=torch.cat([p0, far_wall], dim=0)
        )
        self.assertLess(float(reg_ref["m_tgt_pts"][:, 0].max().item()), 1.0)

        # Build 3 synthetic rollout candidates: good transport, static fail, wrong-direction fail
        p_good = torch.cat([table, obj_tgt], dim=0)
        p_stat = p0.clone()
        p_wrong = torch.cat([table, torch.tensor([0.15, -0.25, 0.05]).unsqueeze(0) + 0.02 * torch.randn(40, 3)], dim=0)
        pred_k = torch.stack([p_good, p_stat, p_wrong], dim=0)
        q_k = torch.zeros((3, 31, 7))
        q_k[:, :, 3] = -1.5
        q_k[:, :, 5] = 1.5
        ee_k = torch.zeros((3, 31, 3)) + ee0.view(1, 1, 3)
        ee_k[0, 1:15] = torch.tensor([0.30, 0.00, 0.07])
        ee_k[0, 15:] = torch.tensor([0.42, 0.18, 0.07])
        ee_k[2, 10:] = torch.tensor([0.15, -0.25, 0.07])
        costs = compute_leakfree_goal_trajectory_cost(pred_k, p0, p_goal, ee0, q_k, ee_k, goal_regions=regions)
        self.assertLess(float(costs[0].item()), float(costs[1].item()))
        self.assertLess(float(costs[0].item()), float(costs[2].item()))

        # Test SpatialGoalPolicyEncoder + SpatialGoalCrossAttnUNet1D + CFG + DDIM sampling
        raw_sf = torch.randn(p0.shape[0], 11)
        dino0 = torch.randn(p0.shape[0], 128)
        st, gt = extract_spatial_scene_goal_tokens(p0, raw_sf, dino0, p_goal, ee0, goal_regions=regions)
        self.assertEqual(st.shape, (N_SCENE_TOKENS, SCENE_TOKEN_DIM))
        self.assertEqual(gt.shape, (N_GOAL_TOKENS, GOAL_TOKEN_DIM))

        sp_enc = SpatialGoalPolicyEncoder(OBS_HIST_DIM, 128)
        obs_hist = torch.randn(4, OBS_HIST_DIM)
        sp_enc.fit_norm(obs_hist)
        sp_unet = SpatialGoalCrossAttnUNet1D(ACTION_DIM, 128, down_dims=(64, 128, 192))
        sched = CosineNoiseScheduler(100)
        keep = torch.tensor([True, True, False, True])
        cvec, cmem = sp_enc(obs_hist, keep_mask=keep, scene_tokens=st.unsqueeze(0).expand(4, -1, -1), goal_tokens=gt.unsqueeze(0).expand(4, -1, -1))
        self.assertTrue(torch.allclose(cvec[2], sp_enc.null_cond.squeeze(0), atol=1e-6))
        self.assertTrue(torch.allclose(cmem[2], sp_enc.null_mem.squeeze(0), atol=1e-6))

        x0 = torch.randn(4, HORIZON_STEPS, ACTION_DIM)
        t = torch.tensor([0, 25, 50, 99])
        xt = sched.add_noise(x0, torch.randn_like(x0), t)
        eps = sp_unet(xt, t, (cvec, cmem))
        self.assertEqual(eps.shape, (4, HORIZON_STEPS, ACTION_DIM))
        eps.pow(2).mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in sp_unet.parameters() if p.grad is not None))

        norm = ActionNormalizer().fit(q_k, torch.zeros((3, 31)))
        with torch.no_grad():
            qs8, gs8 = sched.sample_candidates(
                sp_unet, sp_enc, obs_hist[0], norm, q_k[0, 0], torch.tensor(0.0), K=8, num_inference_steps=4, seed=42, scene_tokens=st, goal_tokens=gt
            )
            qs4, _ = sched.sample_candidates(
                sp_unet, sp_enc, obs_hist[0], norm, q_k[0, 0], torch.tensor(0.0), K=4, num_inference_steps=4, seed=42, scene_tokens=st, goal_tokens=gt
            )
        self.assertEqual(qs8.shape, (8, 31, 7))
        self.assertEqual(gs8.shape, (8, 31))
        self.assertTrue(torch.allclose(qs8[0], qs4[0], atol=1e-5))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for PointWorld & RobotSampler FK")
    def test_fk_tcp_parity_and_batched_rollout_equivalence(self):
        ckpt_path = ROOT / "checkpoints/stageC/pointwise_gru_v1.pt"
        if not ckpt_path.is_file():
            self.skipTest("Stage C-v1 checkpoint not present")

        urdf_path = ROOT / "PointWorld/assets/franka_description/franka_panda_robotiq_2f85.urdf"
        splits = json.loads((ROOT / "configs/splits/multichunk_splits.json").read_text())
        man = json.loads((ROOT / "data/phase2/manifests/multichunk_dev_wds_manifest.json").read_text())
        orig_cwd = Path.cwd()
        try:
            os.chdir(ROOT / "PointWorld")
            model, pw_args, _ = load_model(ROOT)
            batches = _load_wds_test_batches(
                ROOT, ROOT / "data/phase2/processed/wds_multichunk_dev", len(man["test_clip_keys"]), model, pw_args
            )
        finally:
            os.chdir(orig_cwd)
        row = splits["multichunk_dev_chains"][0]
        cbs = [_to_cuda(batches[k]) for k in row["wds_keys"][:3]]

        synth = BatchedRobotFlowSynthesizer(str(urdf_path), device="cuda")
        q_gt = torch.cat(
            [cbs[0]["joint_positions"][0], cbs[1]["joint_positions"][0, 1:], cbs[2]["joint_positions"][0, 1:]], dim=0
        )
        g_gt = torch.cat(
            [cbs[0]["gripper_positions"][0], cbs[1]["gripper_positions"][0, 1:], cbs[2]["gripper_positions"][0, 1:]], dim=0
        )
        ee_fk = synth.compute_ee_tcp_world(q_gt, g_gt)
        ee_wds = torch.cat(
            [
                cbs[0]["right_gripper_pose"][0, :, :3] - cbs[0]["__shift_amount__"][0],
                cbs[1]["right_gripper_pose"][0, 1:, :3] - cbs[1]["__shift_amount__"][0],
                cbs[2]["right_gripper_pose"][0, 1:, :3] - cbs[2]["__shift_amount__"][0],
            ],
            dim=0,
        )
        self.assertLess(float((ee_fk - ee_wds).abs().max().item()), 5e-4)

        q_k = q_gt.unsqueeze(0).repeat(8, 1, 1)
        q_k[1:, 1:, 0] += torch.linspace(0.04, 0.20, 7, device="cuda").view(-1, 1)
        g_k = g_gt.unsqueeze(0).repeat(8, 1)
        r_chunks = synth.synthesize_3chunk_robot_batches(q_k[:3], g_k[:3])
        self.assertEqual(len(r_chunks), 3)
        self.assertTrue(torch.isfinite(r_chunks[0]["robot_flows_world"]).all().item())

        inject_ptv3_lightweight_adaptation(model, lora_rank=8, unfreeze_norm_and_film=True)
        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        load_backbone_trainable_state(model, ckpt["backbone_state"])
        adapter = RecurrentRolloutModule(dim=128, contact_dim=26, num_bases=2, pred_steps=10, gate_bias_init=-3.0).cuda()
        adapter.load_state_dict(ckpt["adapter_state"])
        adapter.eval()

        w0 = uncenter_to_world(cbs[0]["scene_flows"][0, 0], cbs[0]["__shift_amount__"][0])
        p_goal = uncenter_to_world(cbs[2]["scene_flows"][0, 10], cbs[2]["__shift_amount__"][0])
        knn = build_knn_graph(w0, k=16)
        out_batched = rollout_batched_candidates_stageD(
            model, "ours_recurrent_contact_3chunk_ar_h30", adapter, cbs[0], knn, r_chunks, use_bf16=False
        )
        out_seq = rollout_batched_candidates_stageD(
            model,
            "ours_recurrent_contact_3chunk_ar_h30",
            adapter,
            cbs[0],
            knn,
            r_chunks,
            use_bf16=False,
            micro_batch_size=1,
        )
        self.assertEqual(out_batched["pred_chunk_ends"].shape[:2], (3, 3))
        self.assertEqual(out_batched["pred_var_final"].shape[:1], (3,))
        mean_diff = float((out_batched["pred_final_world"] - out_seq["pred_final_world"]).norm(dim=-1).mean().item())
        self.assertLess(mean_diff, 3e-3, f"Batched B=3 vs sequential B=1 mean diverged by {mean_diff:.6f} m")

        ee_3 = synth.compute_ee_tcp_world(q_k[:3], g_k[:3])
        costs_b = compute_leakfree_goal_trajectory_cost(
            out_batched["pred_final_world"], w0, p_goal, ee_fk[0], q_k[:3], ee_3,
            g_k=g_k[:3], pred_chunk_ends=out_batched["pred_chunk_ends"], pred_var_final=out_batched["pred_var_final"]
        )
        costs_s = compute_leakfree_goal_trajectory_cost(
            out_seq["pred_final_world"], w0, p_goal, ee_fk[0], q_k[:3], ee_3,
            g_k=g_k[:3], pred_chunk_ends=out_seq["pred_chunk_ends"], pred_var_final=out_seq["pred_var_final"]
        )
        self.assertEqual(costs_b.shape, (3,))
        self.assertTrue(torch.isfinite(costs_b).all().item())
        self.assertLess(float((costs_b - costs_s).abs().max().item()), 1.5e-2)

        cem_out = plan_cem_warmstarted_16(
            model, adapter, cbs[0], knn, synth, q_k, g_k, p_goal, ee_fk[0], use_bf16=True, seed=42
        )
        self.assertEqual(cem_out["rollout_budget"], 16)
        self.assertEqual(cem_out["costs_16"].shape, (16,))
        self.assertTrue(torch.isfinite(cem_out["costs_16"]).all().item())


if __name__ == "__main__":
    unittest.main()
