"""Custom PyTorch operations for GGUF-quantized model inference.

Provides drop-in replacements for nn.Linear and nn.Conv3d that hold
quantized weights and dequantize on-the-fly during forward().
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gguf_loader import LazyGGUFTensor

logger = logging.getLogger("Trellis2.Ops")


class GGUFLinear(nn.Module):
    """Linear layer backed by GGUF quantized weights.

    Weights stay compressed in memory. Dequantization happens only during
    forward() for the current layer — dramatically reducing VRAM usage
    compared to holding all weights in full precision.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype

        # Placeholders — will be set via set_gguf_weight()
        self._gguf_weight: Optional[LazyGGUFTensor] = None
        self._weight_cache: Optional[torch.Tensor] = None

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def set_gguf_weight(self, lazy_tensor: LazyGGUFTensor) -> None:
        """Set the quantized weight from a GGUF lazy tensor."""
        self._gguf_weight = lazy_tensor
        self._weight_cache = None

    def _get_weight(self) -> torch.Tensor:
        """Dequantize and return weight tensor."""
        if self._weight_cache is not None:
            return self._weight_cache
        if self._gguf_weight is None:
            raise RuntimeError("No GGUF weight set. Call set_gguf_weight() first.")
        w = self._gguf_weight.to_tensor(self.compute_dtype)
        if self.bias is not None:
            w = w.to(self.bias.device)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._get_weight().to(x.device)
        # Ensure dtypes match
        orig_dtype = x.dtype
        x = x.to(weight.dtype)
        if self.bias is not None:
            bias = self.bias.to(device=x.device, dtype=weight.dtype)
            result = F.linear(x, weight, bias)
        else:
            result = F.linear(x, weight)
        return result.to(orig_dtype)

    def extra_repr(self) -> str:
        quant = "none"
        if self._gguf_weight is not None:
            quant = self._gguf_weight.quant_name
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, quant={quant}"
        )


class GGUFConv3d(nn.Module):
    """Conv3d layer backed by GGUF quantized weights."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int, ...] = 3,
        stride: int | Tuple[int, ...] = 1,
        padding: int | Tuple[int, ...] = 0,
        bias: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.compute_dtype = compute_dtype

        self._gguf_weight: Optional[LazyGGUFTensor] = None

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    def set_gguf_weight(self, lazy_tensor: LazyGGUFTensor) -> None:
        self._gguf_weight = lazy_tensor

    def _get_weight(self) -> torch.Tensor:
        if self._gguf_weight is None:
            raise RuntimeError("No GGUF weight set.")
        w = self._gguf_weight.to_tensor(self.compute_dtype)
        if self.bias is not None:
            w = w.to(self.bias.device)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._get_weight().to(x.device)
        orig_dtype = x.dtype
        x = x.to(weight.dtype)
        if self.bias is not None:
            bias = self.bias.to(device=x.device, dtype=weight.dtype)
            result = F.conv3d(x, weight, bias,
                              self.stride, self.padding)
        else:
            result = F.conv3d(x, weight, None, self.stride, self.padding)
        return result.to(orig_dtype)


def patch_model_with_gguf_weights(
    model: nn.Module,
    gguf_state_dict: Dict[str, LazyGGUFTensor | torch.Tensor],
    device: str | torch.device = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Replace standard Linear/Conv3d layers with GGUF-backed versions.

    For tensors that are LazyGGUFTensor (quantized), the corresponding
    nn.Linear is replaced with GGUFLinear. For normal tensors (bias, norm
    weights), they are loaded directly.

    Args:
        model: PyTorch model to patch
        gguf_state_dict: Dict from GGUFModelLoader.load_state_dict(lazy=True)
        device: Target device for non-quantized parameters
        compute_dtype: Dtype for dequantized computation

    Returns:
        Patched model (modified in-place)
    """
    model_sd = model.state_dict()
    loaded_keys = set()

    # Collect all weight keys so we can distinguish them from non-weight params
    weight_keys = set()
    for name, child in _iter_named_modules(model):
        if isinstance(child, nn.Linear):
            weight_keys.add(f"{name}.weight")

    # First pass: load non-Linear parameters (biases, norms, modulation, gamma)
    # These are dequantized eagerly since they are small
    for key, value in gguf_state_dict.items():
        if key in model_sd and key not in weight_keys:
            if isinstance(value, LazyGGUFTensor):
                # Eagerly dequantize small params (modulation, gamma, norm, bias)
                tensor = value.to_tensor(compute_dtype)
                if tensor.shape == model_sd[key].shape:
                    model_sd[key] = tensor.to(device)
                    loaded_keys.add(key)
            elif isinstance(value, torch.Tensor) and value.shape == model_sd[key].shape:
                model_sd[key] = value.to(device)
                loaded_keys.add(key)

    model.load_state_dict(model_sd, strict=False)

    # Second pass: replace Linear layers with GGUFLinear where we have
    # quantized weights
    _replace_linear_with_gguf(model, gguf_state_dict, compute_dtype, loaded_keys)

    logger.info(
        "Patched model: %d keys loaded directly, GGUF linear layers replaced",
        len(loaded_keys),
    )
    return model


def _iter_named_modules(module: nn.Module, prefix: str = ""):
    """Iterate over all named submodules (similar to named_modules but yielding prefix correctly)."""
    for name, child in module.named_modules():
        yield name, child


def _replace_linear_with_gguf(
    module: nn.Module,
    gguf_sd: Dict[str, LazyGGUFTensor | torch.Tensor],
    compute_dtype: torch.dtype,
    loaded_keys: set,
    prefix: str = "",
):
    """Recursively replace nn.Linear with GGUFLinear where GGUF weights exist."""
    for name, child in module.named_children():
        full_name = f"{prefix}{name}" if prefix else name
        weight_key = f"{full_name}.weight"
        bias_key = f"{full_name}.bias"

        if isinstance(child, nn.Linear) and weight_key in gguf_sd:
            lazy = gguf_sd[weight_key]
            if isinstance(lazy, LazyGGUFTensor):
                # Create GGUFLinear replacement
                has_bias = child.bias is not None
                gguf_linear = GGUFLinear(
                    child.in_features, child.out_features,
                    bias=has_bias, compute_dtype=compute_dtype,
                )
                gguf_linear.set_gguf_weight(lazy)
                # Copy bias if present
                if has_bias and bias_key in gguf_sd:
                    bias_val = gguf_sd[bias_key]
                    if isinstance(bias_val, LazyGGUFTensor):
                        bias_val = bias_val.to_tensor(compute_dtype)
                    gguf_linear.bias = nn.Parameter(bias_val)
                elif has_bias and child.bias is not None:
                    gguf_linear.bias = child.bias

                setattr(module, name, gguf_linear)
                loaded_keys.add(weight_key)
                if has_bias:
                    loaded_keys.add(bias_key)
                continue

        # Recurse
        _replace_linear_with_gguf(
            child, gguf_sd, compute_dtype, loaded_keys, f"{full_name}."
        )


def clear_gguf_caches(model: nn.Module) -> None:
    """Clear all LazyGGUFTensor CPU caches from a model.

    After model inference, dequantized weight tensors may remain cached in
    ``LazyGGUFTensor._cached`` (~490 MB for a 1.3B GGUF model).  Calling
    this before ``del model`` and ``torch.cuda.empty_cache()`` releases
    those CPU tensors so the CUDA allocator can reclaim their GPU mirrors.

    Args:
        model: Any nn.Module that may contain GGUFLinear sub-modules.
    """
    cleared = 0
    for m in model.modules():
        if isinstance(m, GGUFLinear):
            if m._gguf_weight is not None:
                m._gguf_weight.clear_cache()
            m._weight_cache = None
            cleared += 1
    logger.debug("clear_gguf_caches: cleared %d GGUFLinear weight caches", cleared)
