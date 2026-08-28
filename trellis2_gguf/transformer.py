"""DiT (Diffusion Transformer) flow models for Trellis2.

Architecture reverse-engineered from the actual GGUF weight tensors
in Aero-Ex/Trellis2-GGUF repository.

Three model variants share the same base DiT architecture:
- SparseStructureFlowModel:  in=8,  out=8,  30 blocks
- ShapeFlowModel:            in=32, out=32, 30 blocks
- TextureFlowModel:          in=64, out=32, 30 blocks

Key architecture details (from GGUF tensor inspection):
- model_channels = 1536
- num_heads = 12, head_dim = 128
- mlp_hidden = 8192 (ratio ~5.33)
- 30 transformer blocks (not 24)
- RMSNorm on Q/K heads in both self-attn and cross-attn
- Fused QKV for self-attention (to_qkv: 4608 = 3 × 1536)
- Separate Q + fused KV for cross-attention
- AdaLN modulation via single vector per block (9216 = 6 × 1536)
- Guidance embedding (guidance_in: 1536 → 9216)
- Timestep embedding: sinusoidal(256) → MLP(256 → 1536 → 1536)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

logger = logging.getLogger("Trellis2.Transformer")


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def timestep_embedding(
    t: torch.Tensor, dim: int = 256, max_period: float = 10000.0
) -> torch.Tensor:
    """Sinusoidal timestep embedding → [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    GGUF key: ``blocks.{i}.{self,cross}_attn.{q,k}_rms_norm.gamma``
    Shape: ``(num_heads, head_dim)`` i.e. ``(12, 128)``
    """

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, num_heads, N, head_dim]
        orig_dtype = x.dtype
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        x = x.float() * rms
        # Apply per-head gamma: gamma shape (num_heads, head_dim) → (1, num_heads, 1, head_dim)
        return (x * self.gamma.unsqueeze(0).unsqueeze(2)).to(orig_dtype)


def _apply_sparse_rope(
    q: torch.Tensor, k: torch.Tensor, coords: torch.Tensor,
    rope_freq: Tuple[float, float] = (1.0, 10000.0),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply TRELLIS 3-D rotary embedding without discarding voxel coords.

    ``q``/``k`` are [B,H,N,D] and ``coords`` is [B,N,3].  This mirrors the
    upstream sparse rotary layout (one frequency band per x/y/z axis).  It is
    intentionally optional so Stage 1's dense structure flow remains
    unchanged.
    """
    if coords.ndim != 3 or coords.shape[:2] != (q.shape[0], q.shape[2]):
        raise ValueError("RoPE coordinates must be [B,N,3] aligned with sparse tokens")
    head_dim = q.shape[-1]
    if head_dim % 2:
        raise ValueError("RoPE requires an even attention head dimension")
    per_axis = head_dim // 2 // 3
    frequencies = rope_freq[0] / (rope_freq[1] ** (
        torch.arange(per_axis, device=q.device, dtype=torch.float32) / max(per_axis, 1)
    ))
    phase = coords.float().unsqueeze(-1) * frequencies
    phase = phase.reshape(q.shape[0], q.shape[2], -1)
    if phase.shape[-1] < head_dim // 2:
        phase = F.pad(phase, (0, head_dim // 2 - phase.shape[-1]))
    rotation = torch.polar(torch.ones_like(phase), phase).unsqueeze(1)

    def rotate(x: torch.Tensor) -> torch.Tensor:
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(xc * rotation).reshape_as(x).to(x.dtype)
    return rotate(q), rotate(k)


class SelfAttention(nn.Module):
    """Self-attention with fused QKV and RMSNorm on Q/K.

    GGUF keys:
        blocks.{i}.self_attn.to_qkv.weight:  (4608, 1536) [Q4_K]
        blocks.{i}.self_attn.to_qkv.bias:    (4608,)      [F32]
        blocks.{i}.self_attn.to_out.weight:   (1536, 1536) [Q4_K]
        blocks.{i}.self_attn.to_out.bias:     (1536,)      [F32]
        blocks.{i}.self_attn.q_rms_norm.gamma: (12, 128)   [BF16]
        blocks.{i}.self_attn.k_rms_norm.gamma: (12, 128)   [BF16]
    """

    def __init__(self, dim: int = 1536, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 128

        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)
        self.q_rms_norm = RMSNorm(num_heads, self.head_dim)
        self.k_rms_norm = RMSNorm(num_heads, self.head_dim)

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        if hasattr(self.to_qkv, "weight") and self.to_qkv.weight is not None:
            x = x.to(self.to_qkv.weight.dtype)

        qkv = self.to_qkv(x)  # [B, N, 3*C]
        qkv = rearrange(qkv, "b n (three h d) -> three b h n d",
                         three=3, h=self.num_heads)
        q, k, v = qkv.unbind(0)  # each [B, H, N, D]

        q = self.q_rms_norm(q)
        k = self.k_rms_norm(k)
        if coords is not None:
            q, k = _apply_sparse_rope(q, k, coords)

        # Force query, key, and value to have matching dtype for SDPA
        target_dtype = q.dtype
        k = k.to(target_dtype)
        v = v.to(target_dtype)

        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b h n d -> b n (h d)")
        return self.to_out(x)


class CrossAttention(nn.Module):
    """Cross-attention with separate Q, fused KV, and RMSNorm.

    GGUF keys:
        blocks.{i}.cross_attn.to_q.weight:    (1536, 1536)  [Q4_K]
        blocks.{i}.cross_attn.to_q.bias:      (1536,)       [F32]
        blocks.{i}.cross_attn.to_kv.weight:   (3072, 1024)  [Q4_K]
        blocks.{i}.cross_attn.to_kv.bias:     (3072,)       [F32]
        blocks.{i}.cross_attn.to_out.weight:   (1536, 1536)  [Q4_K]
        blocks.{i}.cross_attn.to_out.bias:     (1536,)       [F32]
        blocks.{i}.cross_attn.q_rms_norm.gamma: (12, 128)    [BF16]
        blocks.{i}.cross_attn.k_rms_norm.gamma: (12, 128)    [BF16]
    """

    def __init__(
        self, dim: int = 1536, context_dim: int = 1024, num_heads: int = 12
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 128

        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(context_dim, 2 * dim)  # fused K+V
        self.to_out = nn.Linear(dim, dim)
        self.q_rms_norm = RMSNorm(num_heads, self.head_dim)
        self.k_rms_norm = RMSNorm(num_heads, self.head_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        if hasattr(self.to_q, "weight") and self.to_q.weight is not None:
            x = x.to(self.to_q.weight.dtype)
        if hasattr(self.to_kv, "weight") and self.to_kv.weight is not None:
            context = context.to(self.to_kv.weight.dtype)

        q = rearrange(self.to_q(x), "b n (h d) -> b h n d", h=self.num_heads)
        kv = self.to_kv(context)
        kv = rearrange(kv, "b m (two h d) -> two b h m d",
                        two=2, h=self.num_heads)
        k, v = kv.unbind(0)

        q = self.q_rms_norm(q)
        k = self.k_rms_norm(k)

        # Force query, key, and value to have matching dtype for SDPA
        target_dtype = q.dtype
        k = k.to(target_dtype)
        v = v.to(target_dtype)

        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b h n d -> b n (h d)")
        return self.to_out(x)


class DiTBlock(nn.Module):
    """Single DiT transformer block matching TRELLIS ModulatedTransformerCrossBlock.

    Architecture (from Microsoft TRELLIS source):
        1. norm1(x) → scale/shift → self_attn → gate → residual
        2. norm2(x) → cross_attn → residual  (norm2 has learnable params)
        3. norm3(x) → scale/shift → mlp → gate → residual

    GGUF keys per block:
        blocks.{i}.modulation:    (9216,)  [F32]  -- per-block bias
        blocks.{i}.norm2.weight:  (1536,)  [F32]  -- before cross-attn
        blocks.{i}.norm2.bias:    (1536,)  [F32]
        + self_attn.* + cross_attn.* + mlp.*

    Modulation (6 × dim = 9216):
        [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
    """

    def __init__(
        self,
        dim: int = 1536,
        num_heads: int = 12,
        mlp_hidden: int = 8192,
        context_dim: int = 1024,
    ):
        super().__init__()

        # Per-block modulation bias — added to shared guidance output
        self.modulation = nn.Parameter(torch.zeros(6 * dim))

        # Norms matching TRELLIS:
        #   norm1: before self-attn (no learnable params — not in GGUF)
        #   norm2: before cross-attn (HAS learnable params — in GGUF)
        #   norm3: before MLP (no learnable params — not in GGUF)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        # Attention
        self.self_attn = SelfAttention(dim, num_heads)
        self.cross_attn = CrossAttention(dim, context_dim, num_heads)

        # MLP: blocks.{i}.mlp.mlp.0 and blocks.{i}.mlp.mlp.2
        self.mlp = nn.ModuleDict({
            "mlp": nn.Sequential(
                nn.Linear(dim, mlp_hidden),     # mlp.mlp.0
                nn.GELU(approximate="tanh"),
                nn.Linear(mlp_hidden, dim),     # mlp.mlp.2
            )
        })

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        context: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, D] input tokens
            c: [B, 6*D] shared modulation (from SiLU + guidance_in)
            context: [B, M, context_dim] cross-attention context
        """
        # Add per-block bias to shared modulation
        mod = c + self.modulation.unsqueeze(0).to(c.dtype)  # [B, 6*D]

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            mod.chunk(6, dim=-1)  # each [B, D]

        # 1. Self-attention: norm1 → modulate → attn → gate → residual
        h = self.norm1(x)
        h = h * (1 + scale_msa.unsqueeze(1).to(h.dtype)) + shift_msa.unsqueeze(1).to(h.dtype)
        h = self.self_attn(h, coords=coords)
        h = h * gate_msa.unsqueeze(1).to(h.dtype)
        x = x + h

        # 2. Cross-attention: norm2 → cross_attn → residual
        if self.norm2.weight is not None:
            norm2_in = x.to(self.norm2.weight.dtype)
            h = self.norm2(norm2_in).to(x.dtype)
        else:
            h = self.norm2(x)
        h = self.cross_attn(h, context)
        x = x + h

        # 3. MLP: norm3 → modulate → mlp → gate → residual
        h = self.norm3(x)
        h = h * (1 + scale_mlp.unsqueeze(1).to(h.dtype)) + shift_mlp.unsqueeze(1).to(h.dtype)
        h = self.mlp["mlp"](h)
        h = h * gate_mlp.unsqueeze(1).to(h.dtype)
        x = x + h

        return x


# ---------------------------------------------------------------------------
# Base DiT Model
# ---------------------------------------------------------------------------

class Trellis2DiT(nn.Module):
    """Diffusion Transformer matching Trellis2 GGUF weight layout.

    GGUF non-block keys:
        img_in.weight:       (1536, in_ch)
        img_in.bias:         (1536,)
        time_in.mlp.0.weight: (1536, 256)
        time_in.mlp.0.bias:   (1536,)
        time_in.mlp.2.weight: (1536, 1536)
        time_in.mlp.2.bias:   (1536,)
        guidance_in.weight:  (9216, 1536)
        guidance_in.bias:    (9216,)
        final_layer.weight:  (out_ch, 1536)
        final_layer.bias:    (out_ch,)
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: Optional[int] = None,
        model_channels: int = 1536,
        num_heads: int = 12,
        num_layers: int = 30,
        mlp_hidden: int = 8192,
        context_dim: int = 1024,
        time_embed_dim: int = 256,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.model_channels = model_channels
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.compute_dtype = compute_dtype

        # Input projection: img_in
        self.img_in = nn.Linear(in_channels, model_channels)

        # Timestep embedding: time_in.mlp
        self.time_in = nn.ModuleDict({
            "mlp": nn.Sequential(
                nn.Linear(time_embed_dim, model_channels),   # time_in.mlp.0
                nn.SiLU(),
                nn.Linear(model_channels, model_channels),   # time_in.mlp.2
            )
        })

        # Guidance embedding: guidance_in
        # Maps conditioning to per-block modulation vectors
        # 9216 = 6 × model_channels
        self.guidance_in = nn.Linear(model_channels, 6 * model_channels)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(model_channels, num_heads, mlp_hidden, context_dim)
            for _ in range(num_layers)
        ])

        # Final output: final_layer
        self.final_layer = nn.Linear(model_channels, self.out_channels)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field.

        Args:
            x: [B, N, in_channels] noisy latent tokens
            t: [B] timestep values (rescaled)
            context: [B, M, context_dim] image features from DINOv3
            coords: optional [B,N,3] sparse voxel coordinates for Shape/Texture

        Returns:
            [B, N, out_channels] predicted velocity
        """
        B = x.shape[0]
        input_dtype = x.dtype
        compute_dtype = self.compute_dtype

        # Input projection
        img_in_dtype = self.img_in.weight.dtype if hasattr(self.img_in, "weight") and self.img_in.weight is not None else compute_dtype
        h = self.img_in(x.to(img_in_dtype)).to(compute_dtype)  # [B, N, model_channels]

        # Timestep embedding
        t_mlp0 = self.time_in["mlp"][0]
        time_in_dtype = t_mlp0.weight.dtype if hasattr(t_mlp0, "weight") and t_mlp0.weight is not None else compute_dtype
        t_emb = timestep_embedding(t, dim=256).to(device=h.device, dtype=time_in_dtype)  # [B, 256]
        t_cond = self.time_in["mlp"](t_emb).to(compute_dtype)     # [B, model_channels]

        # Shared modulation: SiLU → guidance_in (matching original TRELLIS)
        guidance_dtype = self.guidance_in.weight.dtype if hasattr(self.guidance_in, "weight") and self.guidance_in.weight is not None else compute_dtype
        modulation = self.guidance_in(F.silu(t_cond).to(guidance_dtype)).to(compute_dtype)

        # Default context if None
        if context is None:
            context = torch.zeros(
                B, 1, 1024, device=h.device, dtype=compute_dtype
            )
        else:
            context = context.to(device=h.device, dtype=compute_dtype)

        # Transformer blocks — each adds its own per-block modulation bias
        for block in self.blocks:
            h = block(h, modulation, context, coords=coords)

        # The reference model applies a parameter-free LayerNorm immediately
        # before the output projection. Omitting it changes the learned vector
        # field and lets residual activation scale accumulate across 30 blocks.
        h = F.layer_norm(h, h.shape[-1:])
        final_dtype = self.final_layer.weight.dtype if hasattr(self.final_layer, "weight") and self.final_layer.weight is not None else compute_dtype
        out = self.final_layer(h.to(final_dtype))
        return out.to(input_dtype)

    def __del__(self):
        logger.info("Trellis2DiT model destroyed and VRAM released!")


# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------

class SparseStructureFlowModel(Trellis2DiT):
    """Stage 1: Image → Sparse 3D structure.

    GGUF: ss_flow_img_dit_1_3B_64  (flux.latent_channels = 8)
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("in_channels", 8)
        kwargs.setdefault("out_channels", 8)
        super().__init__(**kwargs)


class ShapeFlowModel(Trellis2DiT):
    """Stage 2: Image + Sparse structure → Shape latents.

    GGUF: slat_flow_img2shape_dit_1_3B_{512,1024}  (flux.latent_channels = 32)
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("in_channels", 32)
        kwargs.setdefault("out_channels", 32)
        super().__init__(**kwargs)


class TextureFlowModel(Trellis2DiT):
    """Stage 3: Image + Shape → Texture latents.

    GGUF: slat_flow_imgshape2tex_dit_1_3B_{512,1024}  (flux.latent_channels = 64)
    Note: in=64 but out=32 (final_layer maps 1536→32)
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("in_channels", 64)
        kwargs.setdefault("out_channels", 32)
        super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# Factory: load from GGUF
# ---------------------------------------------------------------------------

def create_model_from_gguf(
    gguf_path: str | Path,
    model_type: str = "auto",
    device: str | torch.device = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Trellis2DiT:
    """Load a GGUF file and create the matching DiT model.

    The model architecture is inferred from GGUF metadata and tensor shapes.
    Weights are loaded as GGUF lazy tensors for JIT dequantization.

    Args:
        gguf_path: Path to GGUF model file
        model_type: 'sparse_structure', 'shape', 'texture', or 'auto'
        device: Target device
        compute_dtype: Dtype for dequantized computation

    Returns:
        Loaded model ready for inference
    """
    from .gguf_loader import GGUFModelLoader
    from .ops import patch_model_with_gguf_weights

    path = Path(gguf_path)
    loader = GGUFModelLoader(path)
    meta = loader.get_metadata()
    tensor_names = loader.tensor_names()

    # Infer from GGUF metadata
    latent_channels = meta.get("flux.latent_channels", None)

    # Auto-detect model type
    if model_type == "auto":
        name = path.stem.lower()
        if "ss_flow" in name or "sparse" in name:
            model_type = "sparse_structure"
        elif "img2shape" in name:
            model_type = "shape"
        elif "imgshape2tex" in name or "shape2tex" in name:
            model_type = "texture"
        else:
            logger.warning(
                "Cannot auto-detect model type from %s, defaulting to 'shape'",
                path.name,
            )
            model_type = "shape"

    # Infer dimensions from actual tensor shapes
    in_ch = _infer_dim(loader, "img_in.weight", axis=1, fallback=latent_channels or 32)
    out_ch = _infer_dim(loader, "final_layer.weight", axis=0, fallback=in_ch)
    model_ch = _infer_dim(loader, "img_in.weight", axis=0, fallback=1536)
    num_layers = _count_blocks(tensor_names)
    mlp_hidden = _infer_dim(loader, "blocks.0.mlp.mlp.0.weight", axis=0, fallback=8192)

    # Infer num_heads from RMSNorm shape
    num_heads = _infer_dim(loader, "blocks.0.self_attn.q_rms_norm.gamma", axis=0, fallback=12)

    logger.info(
        "Creating %s model: in=%d, out=%d, model_ch=%d, heads=%d, "
        "blocks=%d, mlp=%d",
        model_type, in_ch, out_ch, model_ch, num_heads, num_layers, mlp_hidden,
    )

    # Create model
    model_cls = {
        "sparse_structure": SparseStructureFlowModel,
        "shape": ShapeFlowModel,
        "texture": TextureFlowModel,
    }[model_type]

    model = model_cls(
        in_channels=in_ch,
        out_channels=out_ch,
        model_channels=model_ch,
        num_heads=num_heads,
        num_layers=num_layers,
        mlp_hidden=mlp_hidden,
    )
    model.compute_dtype = compute_dtype

    # Verify key mapping before loading
    model_keys = set(model.state_dict().keys())
    gguf_keys = set(tensor_names)
    matched = model_keys & gguf_keys
    missing_in_gguf = model_keys - gguf_keys
    extra_in_gguf = gguf_keys - model_keys

    logger.info(
        "Key mapping: %d matched, %d missing from GGUF, %d extra in GGUF",
        len(matched), len(missing_in_gguf), len(extra_in_gguf),
    )
    if missing_in_gguf:
        logger.debug("Missing in GGUF: %s", sorted(missing_in_gguf)[:10])
    if extra_in_gguf:
        logger.debug("Extra in GGUF: %s", sorted(extra_in_gguf)[:10])

    # Load weights
    gguf_sd = loader.load_state_dict(lazy=True)
    patch_model_with_gguf_weights(
        model, gguf_sd, device=device, compute_dtype=compute_dtype,
    )
    model.to(device)

    model.eval()
    return model


def _infer_dim(loader, key: str, axis: int, fallback: int) -> int:
    """Read a dimension from a GGUF tensor shape."""
    try:
        info = loader.tensor_info(key)
        return info["shape"][axis]
    except KeyError:
        return fallback


def _count_blocks(tensor_names: list) -> int:
    """Count transformer blocks from tensor names."""
    import re
    indices = set()
    for name in tensor_names:
        m = re.match(r"blocks\.(\d+)\.", name)
        if m:
            indices.add(int(m.group(1)))
    return max(indices) + 1 if indices else 30
