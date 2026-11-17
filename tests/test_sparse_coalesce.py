"""CPU tests of aggregation, coordinate mapping and scoped method replacement."""

import unittest

import spconv.pytorch as spconv
import torch
from torch import nn

from experiment.sparse_coalesce import DeterministicSparseConvolution


class FakeSubMConv3d(spconv.SubMConv3d):
    """Use the real sparse tensor container, with no CUDA convolution kernel."""

    def __init__(self, permute=False, broken=False):
        nn.Module.__init__(self)
        self.permute = permute
        self.broken = broken
        self.seen = None
        self.eval()

    def forward(self, input, add_input=None):
        self.seen = input
        features = input.features * 2 + input.indices[:, 1:2].to(input.features.dtype)
        indices = input.indices.clone()
        if self.broken:
            indices[0, 1] = 9
        if self.permute:
            order = torch.arange(indices.shape[0] - 1, -1, -1)
            features, indices = features[order], indices[order]
        return spconv.SparseConvTensor(features, indices, input.spatial_shape, input.batch_size)


class SparseCoalesceTests(unittest.TestCase):
    def setUp(self):
        # The same xyz in a different batch must remain a different voxel.
        self.indices = torch.tensor([[0, 2, 0, 0], [0, 1, 0, 0],
                                     [0, 2, 0, 0], [1, 2, 0, 0]], dtype=torch.int32)
        self.features = torch.tensor([[2., 4.], [5., 7.], [6., 8.], [10., 12.]])

    def tensor(self, order=None):
        indices, features = self.indices, self.features
        if order is not None:
            indices, features = indices[order], features[order]
        return spconv.SparseConvTensor(features, indices, [12, 12, 12], 2,
                                      indice_dict={"original_rows": object()})

    @torch.no_grad()
    def test_mean_expand_and_no_incompatible_indice_reuse(self):
        conv, original = FakeSubMConv3d(), self.tensor()
        original_features = original.features.clone()
        with DeterministicSparseConvolution(conv) as scope:
            output = conv(original)
            self.assertEqual(scope.stats, {"calls": 1, "coalesced_calls": 1,
                                          "max_input_rows": 4, "max_unique_voxels": 3})
        expected = torch.tensor([[10., 14.], [11., 15.], [10., 14.], [22., 26.]])
        torch.testing.assert_close(output.features, expected, rtol=0, atol=0)
        self.assertIs(output.indices, original.indices)
        self.assertEqual(conv.seen.indice_dict, {})
        self.assertIs(output.indice_dict, original.indice_dict)
        torch.testing.assert_close(original.features, original_features, rtol=0, atol=0)

    @torch.no_grad()
    def test_permuted_input_and_output_keep_point_identity(self):
        conv = FakeSubMConv3d(permute=True)
        order = torch.tensor([3, 2, 0, 1])
        with DeterministicSparseConvolution(conv):
            reference = conv(self.tensor()).features
            permuted = conv(self.tensor(order)).features
        torch.testing.assert_close(permuted, reference[order], rtol=0, atol=0)

    @torch.no_grad()
    def test_unique_input_passes_original_object_unchanged(self):
        conv = FakeSubMConv3d()
        original = self.tensor(torch.tensor([0, 1, 3]))
        with DeterministicSparseConvolution(conv) as scope:
            conv(original)
            self.assertIs(conv.seen, original)
            self.assertEqual(scope.stats["coalesced_calls"], 0)

    @torch.no_grad()
    def test_changed_coordinate_support_fails_and_restores(self):
        conv = FakeSubMConv3d(broken=True)
        original = conv.forward
        with self.assertRaisesRegex(RuntimeError, "occupied voxel set"):
            with DeterministicSparseConvolution(conv):
                conv(self.tensor())
        self.assertEqual(conv.forward, original)
        self.assertNotIn("forward", vars(conv))

    def test_training_grad_residual_and_nested_context_guards(self):
        conv = FakeSubMConv3d()
        original = conv.forward
        conv.forward = original
        with DeterministicSparseConvolution(conv):
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                conv(self.tensor())
            with torch.no_grad():
                with self.assertRaisesRegex(ValueError, "add_input"):
                    conv(self.tensor(), add_input=self.tensor())
            with self.assertRaisesRegex(RuntimeError, "overlap"):
                with DeterministicSparseConvolution(conv):
                    pass
        self.assertIs(vars(conv)["forward"], original)
        conv.train()
        with self.assertRaisesRegex(RuntimeError, "eval"):
            with DeterministicSparseConvolution(conv):
                pass


if __name__ == "__main__":
    unittest.main()
