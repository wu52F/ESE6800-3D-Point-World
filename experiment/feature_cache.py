"""Scoped, single-observation cache for frozen DINO intermediate patch tokens.

Use ``ImageFeatureCache(model.scene_feature_encoder.scene_encoder.dinov3)``
around inference calls. The intercepted input is the actual normalized image;
point projection, depth visibility, feature projection and actions are never
cached. Exact RGB comparison and defensive copies are included in cache cost.

This eager, single-threaded context requires eval/no-grad execution. Normal
in-place updates and load_state_dict invalidate via tensor version counters;
unsupported ``.data`` writes bypass PyTorch's counters and must not be used.
"""

import inspect

import torch


def _freeze(value):
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device)):
        return (type(value).__name__, value)
    if isinstance(value, (list, tuple, range)):
        return (type(value).__name__, tuple(_freeze(item) for item in value))
    raise TypeError(f"Unsupported DINO cache option: {type(value).__name__}")


def _copy_tokens(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_copy_tokens(item) for item in value)
    if isinstance(value, list):
        return [_copy_tokens(item) for item in value]
    raise TypeError("Expected DINO intermediate layers to contain only tensors and sequences")


def _bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    return sum(_bytes(item) for item in value)


class ImageFeatureCache:
    """Temporarily intercept ``encoder.get_intermediate_layers`` without source edits."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.hits = 0
        self.misses = 0
        self._active = False
        self.clear()

    def clear(self):
        """Release the observation and tokens; retain cumulative hit/miss counts."""
        self._key = self._image = self._tokens = None

    @property
    def stats(self):
        return {"hits": self.hits, "misses": self.misses,
                "entries": int(self._tokens is not None),
                "cached_bytes": 0 if self._tokens is None else _bytes(self._tokens) + _bytes(self._image)}

    def __enter__(self):
        original = self.encoder.get_intermediate_layers
        if self._active or isinstance(getattr(original, "__self__", None), ImageFeatureCache):
            raise RuntimeError("ImageFeatureCache contexts must not overlap on one encoder")
        if any(module.training for module in self.encoder.modules()):
            raise RuntimeError("ImageFeatureCache requires an encoder in eval mode")
        self._original = original
        self._signature = inspect.signature(original)
        self._had_instance_method = "get_intermediate_layers" in vars(self.encoder)
        self._instance_method = vars(self.encoder).get("get_intermediate_layers")
        self.clear()
        self.encoder.get_intermediate_layers = self._cached
        self._active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._active:
            if self._had_instance_method:
                self.encoder.get_intermediate_layers = self._instance_method
            else:
                delattr(self.encoder, "get_intermediate_layers")
            self._active = False
            self.clear()
        return False

    def _encoder_state(self):
        tensors = []
        for name, value in list(self.encoder.named_parameters()) + list(self.encoder.named_buffers()):
            try:
                version = value._version
            except RuntimeError as exc:
                raise RuntimeError("Encoder tensors must have version counters; load weights outside inference_mode") from exc
            tensors.append((name, id(value), value.data_ptr(), version, tuple(value.shape),
                            tuple(value.stride()), value.dtype, value.device, value.requires_grad))
        modules = []
        for name, module in self.encoder.named_modules():
            if module.training:
                raise RuntimeError("ImageFeatureCache requires every encoder module in eval mode")
            # DINO's public scalar configuration includes RoPE settings, patch
            # geometry, normalization flags and attention scales. Private
            # counters and hook bookkeeping are not model configuration.
            settings = []
            for attribute, value in vars(module).items():
                if not attribute.startswith("_") and attribute != "training":
                    try:
                        settings.append((attribute, _freeze(value)))
                    except TypeError:
                        pass
            hooks = tuple((kind, tuple((key, id(fn)) for key, fn in getattr(module, kind).items()))
                          for kind in ("_forward_pre_hooks", "_forward_hooks"))
            modules.append((name, id(module), type(module), tuple(settings), hooks))
        return tuple(tensors), tuple(modules)

    @staticmethod
    def _execution_state():
        return (torch.is_inference_mode_enabled(),
                tuple((device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
                      for device in ("cpu", "cuda")),
                torch.is_autocast_cache_enabled(), torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.are_deterministic_algorithms_enabled())

    def _cached(self, *args, **kwargs):
        if not self._active:
            raise RuntimeError("ImageFeatureCache is not active")
        if torch.is_grad_enabled():
            raise RuntimeError("ImageFeatureCache requires torch.no_grad() or torch.inference_mode()")
        arguments = self._signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        values = dict(arguments.arguments)
        image = values.pop("x")
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.requires_grad:
            raise ValueError("DINO cache requires an NCHW image tensor without input gradients")
        if image.layout != torch.strided or image.device.type not in ("cpu", "cuda"):
            raise ValueError("DINO cache supports dense CPU/CUDA images only")
        encoder_state = self._encoder_state()
        key = (tuple(image.shape), tuple(image.stride()), image.dtype, image.device,
               tuple((name, _freeze(value)) for name, value in values.items()),
               encoder_state, self._execution_state())
        if key == self._key and torch.equal(image, self._image):
            self.hits += 1
            return _copy_tokens(self._tokens)
        self.misses += 1
        self.clear()  # A failing encoder call must not leave a stale cache entry.
        image_snapshot = image.detach().clone()
        tokens = self._original(*args, **kwargs)
        if encoder_state != self._encoder_state() or not torch.equal(image, image_snapshot):
            raise RuntimeError("Encoder state or image changed during feature extraction")
        self._tokens = _copy_tokens(tokens)
        self._image = image_snapshot
        self._key = key
        return _copy_tokens(self._tokens)
