"""CPU and optional-CUDA unit tests for Stage D mixed-resolution self-distillation."""

from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from experiment.distillation import (
    DifferentiableSparseCoalesce,
    applied_distilled_adapter,
    compute_self_distillation_loss,
    configure_mixedres_student,
    load_distilled_adapter,
    save_distilled_adapter,
    student_merged_rollout_train,
)
from experiment.sparse_coalesce import DeterministicSparseConvolution
from experiment.token_merger import batched_merged_rollout
from experiment.factorized_inference import ObservationCache


class _DummyPoint(dict):
    def __getattr__(self, name):
        return self[name]


class _DummyPredictorWithStem(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Module()
        self.embedding.stem = nn.Sequential(nn.Linear(c, c), nn.LayerNorm(c))
        self.enc = nn.Module()
        self.dec = nn.Module()
        self.proj = nn.Linear(c, c)

    def forward(self, data_dict):
        f = self.embedding.stem(data_dict["feat"])
        f = self.proj(f) + data_dict["coord"][:, :1] * 0.05 + data_dict["grid_coord"].float()[:, :1] * 0.01
        return _DummyPoint(feat=f)


class _DummyFullDistillModel(nn.Module):
    def __init__(self, channels: int = 8, horizon: int = 5) -> None:
        super().__init__()
        self.channels = channels
        self.T = horizon
        self._domain_to_index = {"droid": 0}
        self._current_domain_indices = None
        self.device = torch.device("cpu")
        self.robot_proj = nn.Linear(16, channels)
        self.time_embed = nn.Embedding(horizon, channels)
        self.robot_type_emb = nn.Parameter(torch.zeros(channels))
        self.register_buffer("time_steps", torch.arange(horizon))

        dp = nn.Module()
        dp.in_c = channels
        dp.T = horizon
        dp.u_dim = 1
        dp.predictor_model = _DummyPredictorWithStem(channels)
        dp.dynamics_head = nn.Sequential(nn.Linear(channels, channels), nn.Linear(channels, 3 * (horizon - 1)))
        dp.log_var_head = nn.Sequential(nn.Linear(channels, channels), nn.Linear(channels, horizon - 1))
        dp.skip_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        dp.skip_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        dp.robot_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        dp.robot_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        dp.register_buffer("_grid_size", torch.tensor([0.015]))
        dp.drop_path_dummy = _DropPath()
        self.dynamics_predictor = dp

    @staticmethod
    def normalize_robot_features(x):
        return x

    @staticmethod
    def unnormalize(x):
        return x * 0.1

    @staticmethod
    def normalize(x):
        return x * 10.0


def _make_dummy_rollout_inputs(ns: int = 32, t: int = 5, nr: int = 6, k: int = 2, c: int = 8):
    torch.manual_seed(7)
    sc0 = torch.rand(ns, 3) * 0.8
    ex0 = torch.ones(ns, dtype=torch.bool)
    sf0 = torch.randn(k, ns, c)
    rf = torch.randn(k, t, nr, 3) * 0.15
    rfeat = torch.randn(k, t, nr, 16)
    rex = torch.ones(k, t, nr, dtype=torch.bool)
    grip = torch.zeros(k, t)
    obs = ObservationCache(
        scene_coord0=sc0.unsqueeze(0),
        scene_exists0=ex0.unsqueeze(0),
        vis_proj=torch.zeros(1, ns, c),
        raw_proj_stat=torch.zeros(1, ns, c),
        mean_act=torch.zeros(1, 1, 22),
        sigma_act=torch.ones(1, 1, 22),
        domain="droid",
        use_bf16=False,
    )
    return sc0, ex0, sf0, rf, rfeat, rex, grip, obs


class _FakePTv3Block(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        import spconv.pytorch as spconv

        self.cpe = nn.ModuleList(
            [
                spconv.SubMConv3d(c, c, kernel_size=3, bias=True),
                nn.Linear(c, c),
                nn.LayerNorm(c),
            ]
        )
        self.norm1 = nn.LayerNorm(c)
        self.drop_path = nn.Dropout(0.25)

    def forward(self, x):
        raise NotImplementedError


class _DropPath(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = 0.3

    def forward(self, x):
        return x


class _FakePredictorModel(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Module()
        self.embedding.stem = nn.Sequential(nn.Linear(c, c), nn.LayerNorm(c))
        self.enc = nn.Module()
        self.enc.enc0 = nn.Module()
        self.enc.enc0.block0 = _FakePTv3Block(c)
        self.enc.enc0.block0.drop_path = _DropPath()
        self.enc.enc4 = nn.Module()
        self.enc.enc4.block0 = _FakePTv3Block(c)
        self.dec = nn.Module()
        self.dec.dec0 = nn.Module()
        self.dec.dec0.block0 = _FakePTv3Block(c)


class _FakePointWorldForStudentConfig(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.scene_feature_encoder = nn.Linear(c, c)
        self.robot_proj = nn.Linear(16, c)
        self.time_embed = nn.Embedding(11, c)
        self.dynamics_predictor = nn.Module()
        self.dynamics_predictor.skip_film_gamma = nn.Parameter(torch.ones(1, 1, c))
        self.dynamics_predictor.skip_film_beta = nn.Parameter(torch.zeros(1, 1, c))
        self.dynamics_predictor.robot_film_gamma = nn.Parameter(torch.ones(1, 1, c))
        self.dynamics_predictor.robot_film_beta = nn.Parameter(torch.zeros(1, 1, c))
        self.dynamics_predictor.predictor_model = _FakePredictorModel(c)
        self.dynamics_predictor.dynamics_head = nn.Sequential(nn.Linear(c, c), nn.Linear(c, 30))


class DistillationTest(unittest.TestCase):
    def test_configure_mixedres_student_scope_and_freeze(self):
        model = _FakePointWorldForStudentConfig(c=8)
        model.train(True)

        trainable, theta0 = configure_mixedres_student(model, adapt_shallow_cpe=True, adapt_head_last=True)
        names = {n for n, _ in trainable}

        self.assertFalse(model.training)
        self.assertEqual(sum(p.numel() for p in model.scene_feature_encoder.parameters() if p.requires_grad), 0)
        self.assertEqual(sum(p.numel() for p in model.robot_proj.parameters() if p.requires_grad), 0)

        # Deep enc4 cpe[0].weight and cpe[1] linear must remain frozen.
        self.assertIn("dynamics_predictor.skip_film_gamma", names)
        self.assertIn("dynamics_predictor.predictor_model.embedding.stem.0.weight", names)
        self.assertIn("dynamics_predictor.predictor_model.enc.enc0.block0.cpe.1.weight", names)
        self.assertIn("dynamics_predictor.predictor_model.enc.enc0.block0.cpe.0.bias", names)
        self.assertNotIn("dynamics_predictor.predictor_model.enc.enc0.block0.cpe.0.weight", names)
        self.assertNotIn("dynamics_predictor.predictor_model.enc.enc4.block0.cpe.1.weight", names)
        self.assertIn("dynamics_predictor.predictor_model.enc.enc4.block0.norm1.weight", names)
        self.assertIn("dynamics_predictor.dynamics_head.1.weight", names)
        self.assertNotIn("dynamics_predictor.dynamics_head.0.weight", names)

        for n, p in trainable:
            self.assertTrue(torch.equal(p.detach(), theta0[n]))

    def test_save_and_applied_distilled_adapter_roundtrip(self):
        model = _FakePointWorldForStudentConfig(c=8)
        trainable, theta0 = configure_mixedres_student(model)
        names = [n for n, _ in trainable]

        with torch.no_grad():
            for n, p in trainable:
                p.add_(0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "adapter.pt"
            save_distilled_adapter(ckpt, model, names, metadata={"epoch": 3})

            # Reset back to theta0 first
            with torch.no_grad():
                for n, p in trainable:
                    p.copy_(theta0[n])

            with applied_distilled_adapter(model, ckpt) as meta:
                self.assertEqual(meta["epoch"], 3)
                for n, p in trainable:
                    self.assertTrue(torch.allclose(p, theta0[n] + 0.25))

            # Cleanly restored upon context exit
            for n, p in trainable:
                self.assertTrue(torch.allclose(p, theta0[n]))

            # Direct load updates permanently
            originals, _ = load_distilled_adapter(ckpt, model)
            self.assertEqual(set(originals.keys()), set(names))
            for n, p in trainable:
                self.assertTrue(torch.allclose(p, theta0[n] + 0.25))

    def test_distillation_loss_zero_at_teacher_identity_and_has_grad(self):
        model = _FakePointWorldForStudentConfig(c=8)
        trainable, theta0 = configure_mixedres_student(model)

        t_rel = torch.zeros(2, 5, 10, 3)
        t_rel[0, 1:, 0] = 0.05  # moving token (> 1.5 cm)
        s_rel = t_rel.clone() + 0.01 * trainable[0][1].sum() - 0.01 * trainable[0][1].sum()
        ex0 = torch.ones(10, dtype=torch.bool)
        fg = torch.zeros(2, 10, dtype=torch.bool)
        fg[:, :4] = True

        loss_zero, metrics_zero = compute_self_distillation_loss(
            t_rel, t_rel, ex0, fg, trainable, theta0, anchor_l2_weight=0.05
        )
        self.assertAlmostEqual(metrics_zero["total_loss"], 0.0, places=6)

        # Perturb prediction -> finite gradient flows to trainable param
        pred_var = trainable[0][1].mean().view(1, 1, 1, 1).expand(2, 5, 10, 3) * 0.02
        loss, metrics = compute_self_distillation_loss(
            pred_var,
            t_rel,
            ex0,
            fg,
            trainable,
            theta0,
            gt_rel_m0=t_rel[0, 1:],
            gt_valid0=ex0,
            anchor_l2_weight=0.05,
        )
        self.assertGreater(metrics["total_loss"], 0.0)
        loss.backward()
        self.assertIsNotNone(trainable[0][1].grad)
        self.assertTrue(torch.isfinite(trainable[0][1].grad).all())

    def test_student_merged_rollout_matches_eval_and_backprops(self):
        model = _DummyFullDistillModel(channels=8, horizon=5)
        trainable, theta0 = configure_mixedres_student(model, adapt_shallow_cpe=False, adapt_head_last=True)

        sc0, ex0, sf0, rf, rfeat, rex, grip, obs = _make_dummy_rollout_inputs(ns=32, t=5, nr=6, k=2, c=8)
        fg = torch.zeros(2, 32, dtype=torch.bool)
        fg[:, :8] = True

        with torch.no_grad():
            out_eval = batched_merged_rollout(
                model=model,
                obs_cache=obs,
                robot_flows_k=rf,
                robot_features_k=rfeat,
                robot_exists_k=rex,
                gripper_open_k=grip,
                fg_mask=fg,
                coarse_voxel_size=0.06,
                scene_feat0=sf0,
                preserve_full_origin=True,
                model_seed=42,
            )

        out_train = student_merged_rollout_train(
            model,
            domain="droid",
            scene_coord0=sc0,
            scene_exists0=ex0,
            scene_feat0=sf0,
            fg_mask_k=fg,
            robot_flows_k=rf,
            robot_features_k=rfeat,
            robot_exists_k=rex,
            coarse_voxel_size=0.06,
            preserve_full_origin=True,
            use_bf16=False,
            model_seed=42,
        )
        self.assertEqual(tuple(out_train["scene_flows"].shape), (2, 5, 32, 3))
        self.assertTrue(torch.allclose(out_train["scene_flows"].detach(), out_eval["scene_flows"], atol=1e-6))

        loss, _ = compute_self_distillation_loss(
            out_train["scene_relative"],
            torch.zeros_like(out_train["scene_relative"]),
            ex0,
            fg,
            trainable,
            theta0,
        )
        loss.backward()
        grad_norms = [p.grad.abs().sum().item() for _, p in trainable if p.grad is not None]
        self.assertGreater(len(grad_norms), 0)
        self.assertGreater(sum(grad_norms), 0.0)

    def test_differentiable_sparse_coalesce_cuda_equivalence(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for spconv.SubMConv3d test")
        import spconv.pytorch as spconv

        torch.manual_seed(0)
        wrapper = nn.Module()
        wrapper.conv = spconv.SubMConv3d(4, 4, kernel_size=3, bias=True).cuda().eval()
        wrapper.drop = _DropPath()
        wrapper.drop.train(True)

        indices = torch.tensor(
            [
                [0, 1, 1, 1],
                [0, 1, 1, 1],
                [0, 2, 1, 1],
                [0, 3, 2, 1],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        feat = torch.randn(4, 4, device="cuda", requires_grad=True)

        with torch.no_grad(), DeterministicSparseConvolution(wrapper):
            st_det = spconv.SparseConvTensor(feat.detach(), indices, [8, 8, 8], 1)
            out_det = wrapper.conv(st_det).features.clone()

        with DifferentiableSparseCoalesce(wrapper):
            self.assertFalse(wrapper.drop.training)
            self.assertTrue(wrapper.conv.training)
            st_diff = spconv.SparseConvTensor(feat, indices, [8, 8, 8], 1)
            out_diff = wrapper.conv(st_diff).features
            self.assertTrue(torch.allclose(out_diff, out_det, atol=1e-6))
            out_diff.sum().backward()
            self.assertIsNotNone(feat.grad)
            self.assertTrue(torch.isfinite(feat.grad).all())
            self.assertTrue(torch.allclose(feat.grad[0], feat.grad[1], atol=1e-6))

        # Cleanly restored on context exit
        self.assertTrue(wrapper.drop.training)
        self.assertFalse(wrapper.conv.training)


if __name__ == "__main__":
    unittest.main()
