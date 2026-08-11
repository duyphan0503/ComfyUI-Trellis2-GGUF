"""VRAM management for low-VRAM GPUs (e.g. RTX 3050 4GB).

Provides utilities to track GPU memory, load/unload models sequentially,
and automatically fall back to CPU when VRAM is insufficient.
"""

from __future__ import annotations

import gc
import logging
import threading
from contextlib import contextmanager
from typing import Optional, Union

import torch
import torch.nn as nn

logger = logging.getLogger("Trellis2.Memory")

_lock = threading.Lock()


def _has_cuda() -> bool:
    return torch.cuda.is_available()


def get_free_vram(device: int = 0) -> int:
    """Return free VRAM in bytes. Returns 0 if CUDA is unavailable."""
    if not _has_cuda():
        return 0
    free, _ = torch.cuda.mem_get_info(device)
    return free


def get_total_vram(device: int = 0) -> int:
    """Return total VRAM in bytes."""
    if not _has_cuda():
        return 0
    _, total = torch.cuda.mem_get_info(device)
    return total


def get_used_vram(device: int = 0) -> int:
    """Return used VRAM in bytes."""
    return get_total_vram(device) - get_free_vram(device)


def clear_gpu_cache() -> None:
    """Aggressively free GPU memory."""
    gc.collect()
    if _has_cuda():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def vram_status(device: int = 0) -> str:
    """Human-readable VRAM status string."""
    if not _has_cuda():
        return "CUDA unavailable — CPU only"
    free = get_free_vram(device)
    total = get_total_vram(device)
    used = total - free
    return (
        f"VRAM: {used / 1024**2:.0f}MB / {total / 1024**2:.0f}MB "
        f"(free: {free / 1024**2:.0f}MB)"
    )


def estimate_model_size(model: nn.Module) -> int:
    """Estimate GPU memory for a model in bytes (parameters + buffers)."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total


def can_fit_on_gpu(size_bytes: int, headroom_mb: int = 500, device: int = 0) -> bool:
    """Check if *size_bytes* fits on GPU with *headroom_mb* spare."""
    if not _has_cuda():
        return False
    free = get_free_vram(device)
    return free - size_bytes >= headroom_mb * 1024 * 1024


def auto_device(
    size_bytes: int, prefer_gpu: bool = True, headroom_mb: int = 500
) -> torch.device:
    """Choose device based on available VRAM."""
    if prefer_gpu and can_fit_on_gpu(size_bytes, headroom_mb):
        return torch.device("cuda:0")
    return torch.device("cpu")


def offload_to_cpu(model: nn.Module) -> nn.Module:
    """Move model to CPU and free GPU cache."""
    with _lock:
        model.cpu()
        clear_gpu_cache()
        logger.info("Model offloaded to CPU. %s", vram_status())
    return model


def load_to_gpu(
    model: nn.Module,
    device: Union[str, torch.device] = "cuda:0",
    dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """Move model to GPU, optionally casting dtype."""
    with _lock:
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        logger.info("Model loaded to %s. %s", device, vram_status())
    return model


@contextmanager
def model_scope(
    model: nn.Module,
    device: Union[str, torch.device] = "cuda:0",
    dtype: Optional[torch.dtype] = None,
    offload_after: bool = True,
):
    """Context manager: move model to *device* on enter, back to CPU on exit.

    Usage::

        with model_scope(my_model, "cuda:0") as m:
            out = m(x)
        # model is back on CPU, GPU cache cleared
    """
    load_to_gpu(model, device, dtype)
    try:
        yield model
    finally:
        if offload_after:
            offload_to_cpu(model)


class VRAMManager:
    """Singleton-style helper that wraps all memory utilities."""

    def __init__(self, device: int = 0, headroom_mb: int = 500):
        self.device = device
        self.headroom_mb = headroom_mb

    # ---- queries --------------------------------------------------------
    @property
    def free(self) -> int:
        return get_free_vram(self.device)

    @property
    def total(self) -> int:
        return get_total_vram(self.device)

    @property
    def used(self) -> int:
        return get_used_vram(self.device)

    @property
    def status(self) -> str:
        return vram_status(self.device)

    # ---- actions --------------------------------------------------------
    def can_fit(self, size_bytes: int) -> bool:
        return can_fit_on_gpu(size_bytes, self.headroom_mb, self.device)

    def choose_device(self, size_bytes: int) -> torch.device:
        return auto_device(size_bytes, True, self.headroom_mb)

    def scope(self, model: nn.Module, dtype=None, offload_after=True):
        return model_scope(
            model, f"cuda:{self.device}", dtype, offload_after
        )

    def offload(self, model: nn.Module) -> nn.Module:
        return offload_to_cpu(model)

    def clear(self) -> None:
        clear_gpu_cache()
