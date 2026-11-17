"""CPU hook-contract checks; no sparse-convolution or attention kernels required."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from experiment.instrumentation import GeometryRecorder


class SerializedAttention(nn.Module):
    patch_size = 2

    def get_padding_and_inverse(self, point):
        return torch.arange(4), torch.arange(3), torch.tensor([0, 2, 4])

    def forward(self, point):
        return point


class GeometryRecorderTests(unittest.TestCase):
    def setUp(self):
        self.predictor = nn.Module()
        self.predictor.enc = nn.Sequential(SerializedAttention(), SerializedAttention())
        self.model = SimpleNamespace(dynamics_predictor=SimpleNamespace(predictor_model=self.predictor))
        self.point = SimpleNamespace(
            feat=torch.zeros(3, 8),
            sparse_conv_feat=SimpleNamespace(indices=torch.tensor([
                [0, 1, 2, 3], [0, 1, 2, 3], [1, 1, 2, 3]])),
        )

    def test_duplicate_voxels_attention_and_independent_snapshots(self):
        with GeometryRecorder(self.model) as recorder:
            self.assertIs(self.predictor.enc(self.point), self.point)
            snapshot = recorder.stats
            self.assertEqual(snapshot["input_sparse_rows"], 3)
            self.assertEqual(snapshot["input_unique_voxels"], 2)
            self.assertEqual(len(snapshot["attention"]), 2)
            self.assertEqual(snapshot["attention"][0], {
                "name": "enc.0", "tokens": 3, "padded_tokens": 4, "windows": 2, "patch_size": 2})
            recorder.reset()
            self.assertEqual(len(snapshot["attention"]), 2)
            self.predictor.enc(self.point)
            self.predictor.enc(self.point)
            self.assertEqual(len(recorder.stats["attention"]), 2)
        self.assertFalse(self.predictor.enc._forward_pre_hooks)
        self.assertFalse(self.predictor.enc[0]._forward_hooks)

    def test_hooks_removed_after_failure(self):
        with self.assertRaisesRegex(ValueError, "xyz"):
            with GeometryRecorder(self.model):
                self.point.sparse_conv_feat.indices = torch.zeros(3, 3)
                self.predictor.enc(self.point)
        self.assertFalse(self.predictor.enc._forward_pre_hooks)
        self.assertFalse(self.predictor.enc[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
