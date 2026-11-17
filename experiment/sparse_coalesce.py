"""Optional mean-voxel sparse-convolution prototype, not the released baseline.

Duplicate (batch, x, y, z) rows are averaged before each SubMConv3d, then its
outputs are expanded back to the original row order. PTv3 point identities and
attention tokens are retained. This changes convolution semantics and must be
explicitly reported as an experimental model variant, never silently enabled.
"""

import torch
from torch_scatter import segment_csr


def _align_output(output, unique_indices):
    """Align possibly permuted SubM output rows, rejecting changed support."""
    indices = output.indices
    count = unique_indices.shape[0]
    if indices.shape != unique_indices.shape or indices.device != unique_indices.device:
        raise RuntimeError("SubMConv3d changed sparse coordinate shape/device")
    if torch.equal(indices, unique_indices):
        return output.features
    if torch.unique(indices, dim=0).shape[0] != count:
        raise RuntimeError("SubMConv3d returned duplicate coordinates")
    coordinates, mapping = torch.unique(torch.cat((unique_indices, indices)),
                                        sorted=True, dim=0, return_inverse=True)
    if coordinates.shape[0] != count:
        raise RuntimeError("SubMConv3d changed the occupied voxel set")
    positions = torch.empty(count, dtype=torch.long, device=indices.device)
    positions[mapping[count:]] = torch.arange(count, device=indices.device)
    return output.features.index_select(0, positions[mapping[:count]])


class DeterministicSparseConvolution:
    """Scope mean-coalescing to instantiated SubMConv3d modules in ``model``.

    Inference only: model.eval() and no_grad/inference_mode are required.
    Reduction order is stable for a fixed input row order. This removes the
    duplicate-coordinate hash race; other kernels still require empirical
    repeatability validation. Residual add_input and quantization are excluded.
    """

    def __init__(self, model):
        import spconv.pytorch as spconv

        self.model = model
        self._convolution_type = spconv.SubMConv3d
        self._tensor_type = spconv.SparseConvTensor
        self._originals = []
        self.reset()

    def reset(self):
        self._stats = {"calls": 0, "coalesced_calls": 0,
                       "max_input_rows": 0, "max_unique_voxels": 0}

    @property
    def stats(self):
        return dict(self._stats)

    def __enter__(self):
        if self._originals:
            raise RuntimeError("DeterministicSparseConvolution context is already active")
        modules = [module for module in self.model.modules() if isinstance(module, self._convolution_type)]
        if not modules:
            raise ValueError("No spconv.SubMConv3d instances found")
        for module in modules:
            if module.training:
                raise RuntimeError("Mean-coalesced sparse convolution requires eval mode")
            if getattr(module.forward, "_mean_coalesced_sparse_forward", False):
                raise RuntimeError("Sparse-coalescing contexts must not overlap")
        try:
            for module in modules:
                original = module.forward
                self._originals.append((module, "forward" in vars(module), vars(module).get("forward")))
                module.forward = self._make_forward(module, original)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for module, had_instance, original in reversed(self._originals):
            if had_instance:
                module.forward = original
            else:
                delattr(module, "forward")
        self._originals.clear()
        return False

    def _make_forward(self, module, original):
        def forward(input, add_input=None):
            if module.training or torch.is_grad_enabled():
                raise RuntimeError("Mean-coalesced sparse convolution requires eval and no_grad")
            if add_input is not None:
                raise ValueError("Mean-coalesced sparse convolution does not support add_input")
            if not isinstance(input, self._tensor_type) or input.is_quantized:
                raise ValueError("Expected a non-quantized spconv.SparseConvTensor")
            indices, features = input.indices, input.features
            if indices.ndim != 2 or indices.shape[1] != 4 or indices.shape[0] != features.shape[0]:
                raise ValueError("Expected aligned sparse features and batch/xyz index rows")
            unique, inverse, counts = torch.unique(indices, sorted=True, dim=0,
                                                   return_inverse=True, return_counts=True)
            rows, voxels = indices.shape[0], unique.shape[0]
            self._stats["calls"] += 1
            self._stats["max_input_rows"] = max(self._stats["max_input_rows"], rows)
            self._stats["max_unique_voxels"] = max(self._stats["max_unique_voxels"], voxels)
            if rows == voxels:
                return original(input)  # Preserve unique-input execution and indice cache.
            self._stats["coalesced_calls"] += 1
            order = torch.argsort(inverse, stable=True)
            pointers = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            mean_features = segment_csr(features.index_select(0, order), pointers, reduce="mean")
            # Never attach the original row-space indice_dict to a smaller tensor.
            temporary = self._tensor_type(mean_features, unique, input.spatial_shape,
                                          input.batch_size, force_algo=input.force_algo)
            output = original(temporary)
            if output.spatial_shape != input.spatial_shape or output.batch_size != input.batch_size:
                raise RuntimeError("SubMConv3d changed the sparse spatial extent")
            aligned = _align_output(output, unique)
            expanded = aligned.index_select(0, inverse)
            return input.replace_feature(expanded)

        forward._mean_coalesced_sparse_forward = True
        return forward
