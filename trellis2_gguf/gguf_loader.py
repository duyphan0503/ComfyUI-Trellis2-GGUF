"""GGUF model file loader for Trellis2 DiT flow models.

Parses GGUF files, extracts metadata, and provides lazy dequantization
using the ``gguf`` package's built-in dequantize() function.
Supports all GGML quantization types: Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("Trellis2.GGUFLoader")

# ---------------------------------------------------------------------------
# Lazy import of the ``gguf`` package
# ---------------------------------------------------------------------------

_gguf = None


def _ensure_gguf():
    global _gguf
    if _gguf is None:
        try:
            import gguf as _gguf_mod
            _gguf = _gguf_mod
        except ImportError:
            raise ImportError(
                "The 'gguf' package is required to load GGUF models. "
                "Install it with: pip install gguf"
            )
    return _gguf


# ---------------------------------------------------------------------------
# Dequantization (delegates to gguf.dequantize)
# ---------------------------------------------------------------------------

def dequantize_tensor(
    data: np.ndarray,
    shape: Tuple[int, ...],
    quant_type: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize raw GGUF tensor data into a PyTorch tensor.

    Uses the ``gguf`` package's built-in dequantize() which handles
    all quantization types correctly: Q4_K, Q5_K, Q6_K, Q8_0, BF16, etc.

    Args:
        data: Raw data as numpy array (memmap from GGUF reader)
        shape: Target tensor shape
        quant_type: GGML quantization type enum value
        dtype: Output PyTorch dtype

    Returns:
        Dequantized PyTorch tensor
    """
    gguf_mod = _ensure_gguf()
    qt = gguf_mod.GGMLQuantizationType(quant_type)

    # Use gguf's built-in dequantize — handles all quant types
    arr = gguf_mod.dequantize(data, qt)

    # Reshape to target shape
    if arr.shape != shape:
        arr = arr.reshape(shape)

    return torch.from_numpy(arr.copy()).to(dtype)


# ---------------------------------------------------------------------------
# Lazy tensor wrapper
# ---------------------------------------------------------------------------

class LazyGGUFTensor:
    """Holds reference to quantized data; dequantizes only on access."""

    def __init__(
        self,
        data: np.ndarray,
        shape: Tuple[int, ...],
        quant_type: int,
        name: str,
    ):
        self.data = data
        self.shape = shape
        self.quant_type = quant_type
        self.name = name
        self._cached: Optional[torch.Tensor] = None

    def to_tensor(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self._cached is None:
            self._cached = dequantize_tensor(
                self.data, self.shape, self.quant_type, dtype
            )
        return self._cached

    def clear_cache(self):
        self._cached = None

    @property
    def quant_name(self) -> str:
        try:
            gguf_mod = _ensure_gguf()
            return gguf_mod.GGMLQuantizationType(self.quant_type).name
        except Exception:
            return f"type_{self.quant_type}"

    def __repr__(self) -> str:
        return (
            f"LazyGGUFTensor(name={self.name!r}, shape={self.shape}, "
            f"quant={self.quant_name})"
        )


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

class GGUFModelLoader:
    """Load a GGUF model file and provide access to metadata and tensors.

    Usage::

        loader = GGUFModelLoader("model.gguf")
        meta = loader.get_metadata()
        state_dict = loader.load_state_dict()          # lazy tensors
        state_dict = loader.load_state_dict(lazy=False) # dequantized
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")

        gguf_mod = _ensure_gguf()
        self._reader = gguf_mod.GGUFReader(str(self.path))
        self._tensor_infos: Dict[str, Any] = {}
        self._metadata: Dict[str, Any] = {}
        self._parse()

    def _parse(self):
        """Parse metadata and tensor index from the GGUF file."""
        # Extract metadata
        for field_name in self._reader.fields:
            field = self._reader.fields[field_name]
            try:
                parts = field.parts
                if len(parts) > 0:
                    val = parts[-1].tolist()
                    if isinstance(val, list) and len(val) == 1:
                        val = val[0]
                    self._metadata[field_name] = val
            except Exception:
                pass

        # Index tensors
        for tensor in self._reader.tensors:
            name = tensor.name
            shape = tuple(int(s) for s in reversed(tensor.shape))
            quant_type = int(tensor.tensor_type)
            self._tensor_infos[name] = {
                "shape": shape,
                "quant_type": quant_type,
                "data": tensor.data,
                "n_elements": tensor.n_elements,
            }

        logger.info(
            "GGUF loaded: %s — %d tensors, %d metadata fields",
            self.path.name, len(self._tensor_infos), len(self._metadata),
        )

    def get_metadata(self) -> Dict[str, Any]:
        """Return all metadata from the GGUF file."""
        return dict(self._metadata)

    def tensor_names(self) -> List[str]:
        """List all tensor names in the file."""
        return list(self._tensor_infos.keys())

    def tensor_info(self, name: str) -> Dict[str, Any]:
        """Get info (shape, quant_type) for a specific tensor."""
        if name not in self._tensor_infos:
            raise KeyError(
                f"Tensor {name!r} not found. "
                f"Available: {self.tensor_names()[:10]}..."
            )
        info = self._tensor_infos[name]
        return {"shape": info["shape"], "quant_type": info["quant_type"]}

    def load_tensor(
        self,
        name: str,
        dtype: torch.dtype = torch.float32,
        lazy: bool = False,
    ) -> torch.Tensor | LazyGGUFTensor:
        """Load a single tensor, optionally lazy."""
        if name not in self._tensor_infos:
            raise KeyError(f"Tensor {name!r} not found in GGUF file.")
        info = self._tensor_infos[name]
        if lazy:
            return LazyGGUFTensor(
                data=info["data"],
                shape=info["shape"],
                quant_type=info["quant_type"],
                name=name,
            )
        return dequantize_tensor(
            info["data"], info["shape"], info["quant_type"], dtype
        )

    def load_state_dict(
        self,
        dtype: torch.dtype = torch.float32,
        lazy: bool = True,
        key_map: Optional[Dict[str, str]] = None,
    ) -> Dict[str, torch.Tensor | LazyGGUFTensor]:
        """Load all tensors as a state dict.

        Args:
            dtype: Target dtype for dequantized tensors
            lazy: If True, return LazyGGUFTensor wrappers
            key_map: Optional mapping from GGUF names to state dict keys

        Returns:
            Dictionary of tensor_name -> tensor
        """
        state_dict = {}
        for name, info in self._tensor_infos.items():
            mapped_name = key_map.get(name, name) if key_map else name
            if lazy:
                state_dict[mapped_name] = LazyGGUFTensor(
                    data=info["data"],
                    shape=info["shape"],
                    quant_type=info["quant_type"],
                    name=name,
                )
            else:
                state_dict[mapped_name] = dequantize_tensor(
                    info["data"], info["shape"], info["quant_type"], dtype
                )
        return state_dict


def load_gguf_into_model(
    model: torch.nn.Module,
    gguf_path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    strict: bool = False,
    key_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str]]:
    """Load GGUF weights into a PyTorch model.

    Returns:
        (matched_keys, missing_keys) tuple
    """
    loader = GGUFModelLoader(gguf_path)
    gguf_sd = loader.load_state_dict(dtype=dtype, lazy=False, key_map=key_map)

    model_sd = model.state_dict()
    matched = []
    missing = []
    unexpected = []

    for key in model_sd:
        if key in gguf_sd:
            tensor = gguf_sd[key]
            if isinstance(tensor, LazyGGUFTensor):
                tensor = tensor.to_tensor(dtype)
            if tensor.shape != model_sd[key].shape:
                logger.warning(
                    "Shape mismatch for %s: model=%s, gguf=%s — skipping",
                    key, model_sd[key].shape, tensor.shape,
                )
                missing.append(key)
                continue
            model_sd[key] = tensor
            matched.append(key)
        else:
            missing.append(key)

    for key in gguf_sd:
        if key not in model_sd:
            unexpected.append(key)

    if unexpected:
        logger.info("Unexpected GGUF keys (not in model): %s", unexpected[:10])

    model.load_state_dict(model_sd, strict=False)
    model = model.to(device)

    logger.info(
        "GGUF → model: %d matched, %d missing, %d unexpected",
        len(matched), len(missing), len(unexpected),
    )

    if strict and missing:
        raise RuntimeError(f"Missing keys in GGUF load: {missing}")

    return matched, missing
