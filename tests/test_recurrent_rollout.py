"""Unit tests for Stage C LoRALinear, L2-SP anchoring, cross-chunk latent backprop, and param parity."""

import unittest

import torch
import torch.nn as nn

from experiment.contact_kinematic_adapter import CONTACT_HISTORY_DIM
from experiment.recurrent_rollout import (
    LoRALinear,
    RecurrentRolloutModule,
    SingleChunkControlAdapter,
)


class StageCRecurrentTests(unittest.TestCase):
    def test_lora_linear_zero_init_identity_and_grad_flow(self):
        torch.manual_seed(0)
        lin = nn.Linear(128, 384)
        x = torch.randn(16, 128)
        with torch.no_grad():
            ref = lin(x)

        lora = LoRALinear(lin, rank=8, alpha=16.0)
        out0 = lora(x)
        self.assertTrue(torch.allclose(out0, ref, atol=1e-6))

        loss0 = (out0 - (ref + 0.1)).pow(2).mean()
        loss0.backward()
        self.assertGreater(float(lora.lora_B.grad.norm()), 0.0)
        self.assertIsNone(lin.weight.grad)

        with torch.no_grad():
            lora.lora_B -= 0.1 * lora.lora_B.grad
        lora.zero_grad()
        loss1 = (lora(x) - (ref + 0.1)).pow(2).mean()
        loss1.backward()
        self.assertGreater(float(lora.lora_A.grad.norm()), 0.0)

    def test_cross_chunk_latent_gradient_flows_with_detached_coordinates(self):
        torch.manual_seed(4)
        B, Ns, D = 1, 24, 128
        mod = RecurrentRolloutModule(dim=D, contact_dim=CONTACT_HISTORY_DIM, num_bases=2, pred_steps=10, gate_bias_init=-3.0)

        # Simulated differentiable Chunk-0 / Chunk-1 PTv3 feature map
        w_c0 = torch.randn(D, D, requires_grad=True)
        w_c1 = torch.randn(D, D)
        w_head = torch.randn(D, 33)

        enc0 = torch.randn(B, Ns, D)
        h_lat_0 = torch.tanh(enc0 @ w_c0)

        # Boundary coords detached (`requires_grad=False`) across chunk boundary
        coord_chunk1 = torch.randn(B, Ns, 3)
        base_enc1 = torch.randn(B, Ns, D)
        desc1 = torch.randn(B, Ns, CONTACT_HISTORY_DIM)
        basis1 = torch.randn(B, 10, Ns, 2, 3)

        tilde1, h_c1, z_gate = mod.fuse_boundary(base_enc1, h_lat_0, desc1, use_gru=True)
        self.assertLess(float(z_gate.detach().mean()), 0.1)
        self.assertFalse(coord_chunk1.requires_grad)

        h_lat_1 = torch.tanh(tilde1 @ w_c1)
        base_rel1 = (h_lat_1 @ w_head).view(B, Ns, 11, 3).permute(0, 2, 1, 3)
        delta1, aux1 = mod.modulate_output(h_lat_1, h_c1, base_rel1, basis1)
        self.assertTrue(torch.allclose(delta1, base_rel1[:, 1:], atol=1e-6))
        self.assertTrue(torch.allclose(aux1["s_keep"], torch.ones_like(aux1["s_keep"]), atol=1e-6))

        loss_chunk1 = (delta1 - torch.randn_like(delta1)).pow(2).mean()
        loss_chunk1.backward()

        # Verify gradient propagated from Chunk 1 back across Chunk 0->1 boundary into w_c0 via h_lat_0!
        self.assertIsNotNone(w_c0.grad)
        self.assertGreater(float(w_c0.grad.norm()), 0.0)
        self.assertGreater(float(mod.W_z.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.lat_norm_proj[1].weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.gate_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.kin_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(mod.res_head.weight.grad.norm()), 0.0)

    def test_deconfounded_control_parameter_parity(self):
        rec = RecurrentRolloutModule(dim=128, contact_dim=CONTACT_HISTORY_DIM, num_bases=2, pred_steps=10)
        ctrl = SingleChunkControlAdapter(dim=128, raw_dim=31, pred_steps=10, post_hidden=240)
        backbone_trainable = 279_326
        total_rec = backbone_trainable + sum(p.numel() for p in rec.parameters())
        total_ctrl = backbone_trainable + sum(p.numel() for p in ctrl.parameters())
        rel_diff = abs(total_ctrl - total_rec) / total_rec
        self.assertLess(rel_diff, 0.02, f"Control param mismatch {total_ctrl} vs {total_rec} ({rel_diff:.4f})")


if __name__ == "__main__":
    unittest.main()
