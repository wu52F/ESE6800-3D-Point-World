"""PTv3 geometry diagnostics. CPU copies and unique counts are not timing probes."""

from copy import deepcopy
from functools import partial

import torch


class GeometryRecorder:
    """Record the latest predictor pass with removable module hooks.

    ``Point.sparsify`` retains duplicate coordinates. Sparse rows therefore
    count stored entries, while unique voxels count distinct (batch, x, y, z).
    Attention windows include padding and are recorded separately per block.
    Run this diagnostic pass separately from any latency measurement.
    """

    def __init__(self, model):
        self.predictor = model.dynamics_predictor.predictor_model
        self._handles = []
        self.reset()

    def reset(self):
        self._stats = {"input_sparse_rows": None, "input_unique_voxels": None,
                       "attention": [], "suitable_for_latency_measurement": False}

    @property
    def stats(self):
        """Return an independent JSON-compatible snapshot, without live tensors."""
        return deepcopy(self._stats)

    def __enter__(self):
        if self._handles:
            raise RuntimeError("GeometryRecorder context is already active")
        attention = [(name, module) for name, module in self.predictor.named_modules()
                     if type(module).__name__ == "SerializedAttention"]
        if not attention:
            raise ValueError("No SerializedAttention modules found in the predictor")
        self.reset()
        try:
            # PTv3.forward calls embedding, serialization, sparsify, then enc.
            self._handles.append(self.predictor.enc.register_forward_pre_hook(self._record_input))
            for name, module in attention:
                self._handles.append(module.register_forward_hook(partial(self._record_attention, name)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return False

    def _record_input(self, module, args):
        self.reset()  # Keep one complete predictor pass, never mix different inputs.
        point = args[0]
        indices = point.sparse_conv_feat.indices.detach().cpu()
        if indices.ndim != 2 or indices.shape[1] != 4:
            raise ValueError("Expected 3D sparse indices with batch plus xyz columns")
        self._stats["input_sparse_rows"] = int(indices.shape[0])
        self._stats["input_unique_voxels"] = int(torch.unique(indices, dim=0).shape[0])

    def _record_attention(self, name, module, args, output):
        point = args[0]
        pad, _, cu_seqlens = module.get_padding_and_inverse(point)
        self._stats["attention"].append({
            "name": name, "tokens": int(point.feat.shape[0]),
            "padded_tokens": int(pad.numel()),
            "windows": int(cu_seqlens.numel() - 1), "patch_size": int(module.patch_size),
        })
