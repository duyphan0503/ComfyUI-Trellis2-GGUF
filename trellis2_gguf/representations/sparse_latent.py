"""Coordinate-preserving sparse tensors used at the GGUF pipeline boundary.

This is deliberately a small transport type, not a pretend dense voxel tensor.
The native TRELLIS.2 SC-VAE consumes sparse features together with integer
``[batch, x, y, z]`` coordinates; dropping the latter changes the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import torch


@dataclass(frozen=True)
class SparseLatent:
    feats: torch.Tensor             # [N, C]
    coords: torch.Tensor             # [N, 4], int32: batch, x, y, z
    resolution: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.feats.ndim != 2 or self.coords.ndim != 2 or self.coords.shape[1] != 4:
            raise ValueError("SparseLatent requires feats [N,C] and coords [N,4]")
        if self.feats.shape[0] != self.coords.shape[0]:
            raise ValueError("SparseLatent features and coordinates must have equal length")
        if self.coords.dtype not in (torch.int32, torch.int64):
            raise TypeError("SparseLatent.coords must be integer voxel coordinates")

    @property
    def device(self):
        return self.feats.device

    @property
    def batch_size(self) -> int:
        return int(self.coords[:, 0].max().item()) + 1 if len(self.coords) else 0

    def to(self, *args, **kwargs) -> "SparseLatent":
        feats = self.feats.to(*args, **kwargs)
        return SparseLatent(feats, self.coords.to(device=feats.device), self.resolution, dict(self.metadata))

    def cpu(self) -> "SparseLatent":
        return SparseLatent(self.feats.cpu(), self.coords.cpu(), self.resolution, dict(self.metadata))

    def replace(self, feats: torch.Tensor) -> "SparseLatent":
        return SparseLatent(feats, self.coords, self.resolution, dict(self.metadata))

    def to_occupancy(self) -> torch.Tensor:
        """Materialize only for tools such as marching-cubes, never for SC-VAE."""
        out = torch.zeros((self.batch_size, self.resolution, self.resolution, self.resolution),
                          dtype=self.feats.dtype, device=self.feats.device)
        out[self.coords[:, 0].long(), self.coords[:, 1].long(), self.coords[:, 2].long(), self.coords[:, 3].long()] = self.feats[:, 0]
        return out

    def batch_slices(self) -> List[slice]:
        return [slice(int(i[0]), int(i[1])) for i in torch.stack((
            torch.searchsorted(self.coords[:, 0], torch.arange(self.batch_size, device=self.coords.device)),
            torch.searchsorted(self.coords[:, 0], torch.arange(1, self.batch_size + 1, device=self.coords.device)),
        ), dim=1)]


def occupancy_to_sparse(
    occupancy: torch.Tensor,
    threshold: float = 0.5,
    max_tokens: Optional[int] = None,
) -> SparseLatent:
    """Convert Stage-1 probabilities to a deterministic sparse topology.

    ``max_tokens`` is a Stage-1 topology budget, not Stage-2 token dropping:
    when the decoder activates too many voxels, the highest-confidence active
    voxels become the actual Stage-1 output.  Every resulting coordinate is
    then preserved by downstream stages.  This keeps 4 GB compatibility mode
    bounded and makes the fidelity trade-off explicit in ``metadata``.
    """
    if occupancy.ndim == 5:
        occupancy = occupancy[:, 0]
    if occupancy.ndim != 4:
        raise ValueError(f"Expected occupancy [B,D,H,W], got {tuple(occupancy.shape)}")
    if not torch.isfinite(occupancy).all():
        invalid = int((~torch.isfinite(occupancy)).sum().item())
        raise FloatingPointError(
            f"Stage 1 occupancy contains {invalid} NaN/Inf values; refusing fallback topology"
        )
    mask = occupancy >= threshold
    candidate_count = int(mask.sum().item())
    selection = "threshold"
    effective_threshold = float(threshold)
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if candidate_count > max_tokens:
            flat_mask = mask.reshape(-1)
            candidate_indices = flat_mask.nonzero(as_tuple=False).squeeze(1)
            candidate_scores = occupancy.reshape(-1)[candidate_indices]
            # Stable ordering makes tied/saturated decoder scores reproducible.
            chosen = torch.argsort(candidate_scores, descending=True, stable=True)[:max_tokens]
            selected_indices = candidate_indices[chosen]
            effective_threshold = float(candidate_scores[chosen].min().item())
            # Re-materializing the mask restores lexicographic coordinate order,
            # required by SparseLatent.batch_slices().
            flat_mask = torch.zeros_like(flat_mask)
            flat_mask[selected_indices] = True
            mask = flat_mask.reshape_as(mask)
            selection = "top_confidence_budget"
    coords = mask.nonzero(as_tuple=False).to(torch.int32)
    if coords.numel() == 0:
        raise RuntimeError("Stage 1 produced no active sparse voxels; refusing to fabricate topology")
    feats = occupancy[mask].unsqueeze(1)
    return SparseLatent(
        feats,
        coords,
        int(occupancy.shape[-1]),
        {
            "source_stage": "stage1",
            "selection": selection,
            "configured_threshold": float(threshold),
            "effective_threshold": effective_threshold,
            "candidate_count": candidate_count,
            "selected_count": int(coords.shape[0]),
            "max_tokens": max_tokens,
            "coordinates_preserved_downstream": True,
        },
    )
