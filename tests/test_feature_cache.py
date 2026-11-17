"""CPU-only contracts for observation-token reuse and invalidation."""

import unittest

import torch
from torch import nn

from experiment.feature_cache import ImageFeatureCache


class DummyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3, 3), requires_grad=False)
        self.register_buffer("offset", torch.zeros(3))
        self.norm = nn.Identity()
        self.scale = 1.0
        self._calls = 0
        self._fail = False
        self.eval()

    def get_intermediate_layers(self, x, *, n=1, reshape=False,
                                return_class_token=False, return_extra_tokens=False, norm=True):
        self._calls += 1
        if self._fail:
            raise RuntimeError("intentional encoder failure")
        tokens = self.norm(x.flatten(2).transpose(1, 2) @ self.weight + self.offset) * self.scale
        layers = list(range(n)) if isinstance(n, int) else n
        outputs = tuple(tokens + index for index in layers)
        if return_class_token:
            outputs = tuple((value, value[:, 0]) for value in outputs)
        return outputs


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.encoder = DummyEncoder()
        self.image = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)

    @torch.no_grad()
    def test_exact_image_hit_and_output_isolation(self):
        with ImageFeatureCache(self.encoder) as cache:
            first = self.encoder.get_intermediate_layers(self.image, n=[0, 2])
            expected = first[0].clone()
            first[0].zero_()
            second = self.encoder.get_intermediate_layers(self.image.clone(), n=[0, 2])
            self.assertTrue(torch.equal(second[0], expected))
            second[0].zero_()
            third = self.encoder.get_intermediate_layers(self.image, n=[0, 2])
            self.assertTrue(torch.equal(third[0], expected))
            self.assertEqual((self.encoder._calls, cache.hits, cache.misses), (1, 2, 1))
            self.assertGreater(cache.stats["cached_bytes"], 0)
        self.assertEqual(cache.stats["cached_bytes"], 0)

    @torch.no_grad()
    def test_changed_rgb_and_preprocessing_miss(self):
        with ImageFeatureCache(self.encoder) as cache:
            self.encoder.get_intermediate_layers(self.image)
            self.image[0, 0, 0, 0] += 1
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.get_intermediate_layers(self.image / 255)
            self.assertEqual((cache.hits, cache.misses), (0, 3))

    @torch.no_grad()
    def test_parameters_buffers_replacement_and_load_state_dict_invalidate(self):
        with ImageFeatureCache(self.encoder) as cache:
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.weight.add_(1)
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.offset.add_(1)
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.weight = nn.Parameter(self.encoder.weight.clone(), requires_grad=False)
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.load_state_dict(self.encoder.state_dict())
            self.encoder.get_intermediate_layers(self.image)
            self.assertEqual(cache.misses, 5)

    @torch.no_grad()
    def test_options_configuration_and_dtype_invalidate(self):
        with ImageFeatureCache(self.encoder) as cache:
            self.encoder.get_intermediate_layers(self.image)
            nested = self.encoder.get_intermediate_layers(self.image, n=[0, 1], return_class_token=True)
            self.assertEqual(len(nested), 2)
            self.encoder.scale = 2.0
            self.encoder.get_intermediate_layers(self.image)
            self.encoder.double()
            self.encoder.get_intermediate_layers(self.image.double())
            self.assertEqual(cache.misses, 4)

    @torch.no_grad()
    def test_autocast_and_inference_mode_are_separate(self):
        with ImageFeatureCache(self.encoder) as cache:
            self.encoder.get_intermediate_layers(self.image)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.encoder.get_intermediate_layers(self.image)
                self.encoder.get_intermediate_layers(self.image)
            with torch.inference_mode():
                self.encoder.get_intermediate_layers(self.image)
            self.encoder.get_intermediate_layers(self.image)
            self.assertEqual((cache.hits, cache.misses), (1, 4))

    def test_grad_and_training_misuse_rejected(self):
        with ImageFeatureCache(self.encoder):
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                self.encoder.get_intermediate_layers(self.image)
            with torch.no_grad():
                with self.assertRaisesRegex(ValueError, "gradients"):
                    self.encoder.get_intermediate_layers(self.image.requires_grad_())
                self.image.requires_grad_(False)
                self.encoder.norm.train()
                with self.assertRaisesRegex(RuntimeError, "eval mode"):
                    self.encoder.get_intermediate_layers(self.image)
        self.encoder.train()
        with self.assertRaisesRegex(RuntimeError, "eval mode"):
            with ImageFeatureCache(self.encoder):
                pass

    @torch.no_grad()
    def test_clear_and_encoder_failure(self):
        with ImageFeatureCache(self.encoder) as cache:
            self.encoder.get_intermediate_layers(self.image)
            cache.clear()
            self.encoder.get_intermediate_layers(self.image)
            self.encoder._fail = True
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                self.encoder.get_intermediate_layers(self.image + 1)
            self.assertEqual(cache.stats["entries"], 0)
            self.encoder._fail = False
            self.encoder.get_intermediate_layers(self.image)
            self.assertEqual(cache.misses, 4)

    def test_method_restored_on_exception_and_nested_context_rejected(self):
        original = self.encoder.get_intermediate_layers
        with self.assertRaisesRegex(RuntimeError, "body failure"):
            with ImageFeatureCache(self.encoder):
                with self.assertRaisesRegex(RuntimeError, "overlap"):
                    with ImageFeatureCache(self.encoder):
                        pass
                raise RuntimeError("body failure")
        self.assertEqual(self.encoder.get_intermediate_layers, original)
        self.assertNotIn("get_intermediate_layers", vars(self.encoder))
        self.encoder.get_intermediate_layers = original
        with ImageFeatureCache(self.encoder):
            pass
        self.assertIs(vars(self.encoder)["get_intermediate_layers"], original)


if __name__ == "__main__":
    unittest.main()
