"""Structured Latent (SLAT) decoders and encoders for Trellis2.

Decodes flow model outputs into 3D structures:
- SparseStructureDecoder: latents → binary occupancy grid
- ShapeDecoder: latents → vertex positions / SDF
- TextureDecoder: latents → PBR textures
- ShapeEncoder: mesh/shape → latent encoding (for texture conditioning)
- TextureEncoder: mesh/shape → latent encoding (identical to ShapeEncoder)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("Trellis2.SLAT")


# ---------------------------------------------------------------------------
# Building Blocks: ResNet 3D
# ---------------------------------------------------------------------------

class ResNet3DBlock(nn.Module):
    """ResNet block with 3D convolutions.

    Architecture: norm1 → SiLU → conv1 → norm2 → SiLU → conv2 + skip
    """

    def __init__(self, channels: int, num_groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = F.silu(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = F.silu(x)
        x = self.conv2(x)
        return x + residual


class TransitionBlock3D(nn.Module):
    """Simple transition/upsample block with a single Conv3d.

    Registered as e.g. blocks.2 with sub-key 'conv'.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------------------------------------------------------------------------
# Building Blocks: ConvNeXt 3D
# ---------------------------------------------------------------------------

class ConvNeXt3DBlock(nn.Module):
    """ConvNeXt block with 3D convolution.

    Architecture: conv → norm (LayerNorm) → mlp (Linear→SiLU→Linear) + skip

    NOTE: The conv weight is stored as [out_ch, kD, kH, kW, in_ch] in safetensors
    but PyTorch Conv3d expects [out_ch, in_ch, kD, kH, kW]. Weight permutation
    is handled during loading.
    """

    def __init__(self, channels: int, mlp_ratio: int = 4):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp_ratio),
            nn.SiLU(),
            nn.Linear(channels * mlp_ratio, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, D, H, W]
        residual = x
        x = self.conv(x)
        # Permute to [B, D, H, W, C] for LayerNorm and MLP
        x = x.permute(0, 2, 3, 4, 1)
        x = self.norm(x)
        x = self.mlp(x)
        # Permute back to [B, C, D, H, W]
        x = x.permute(0, 4, 1, 2, 3)
        return x + residual


class DecoderTransitionBlock(nn.Module):
    """Transition block for ConvNeXt decoders (upsampling via pixel-shuffle).

    Architecture (from safetensors keys):
        norm1: LayerNorm(in_channels)
        conv1: Conv3d(in_channels, in_channels*4, 3, padding=1)   [expand]
        conv2: Conv3d(in_channels//2, in_channels//2, 3, padding=1) [after pixel-shuffle]
        to_subdiv: Linear(in_channels, 8)  [optional, predicts octree subdivision]

    Forward:
        x_norm = norm1(x.permute→channel-last).permute→channel-first
        x_expand = conv1(x_norm)           # [B, in*4, D, H, W]
        x_up = pixel_shuffle_3d(x_expand)  # [B, in//2, D*2, H*2, W*2]
        x_out = conv2(x_up)                # [B, in//2, D*2, H*2, W*2]
        (optionally) subdiv = to_subdiv(x_norm.mean over spatial)
    """

    def __init__(
        self,
        in_channels: int,
        conv1_out: int,
        conv2_in: int,
        conv2_out: int,
        has_to_subdiv: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, conv1_out, 3, padding=1)
        self.conv2 = nn.Conv3d(conv2_in, conv2_out, 3, padding=1)
        if has_to_subdiv:
            self.to_subdiv = nn.Linear(in_channels, 8)
        else:
            self.to_subdiv = None
        self._in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, D, H, W] → [B, C//2, D*2, H*2, W*2]"""
        # LayerNorm on channel-last
        xn = x.permute(0, 2, 3, 4, 1)   # [B, D, H, W, C]
        xn = self.norm1(xn)
        xn = xn.permute(0, 4, 1, 2, 3)  # [B, C, D, H, W]

        # Expand channels
        xn = self.conv1(xn)              # [B, C*4, D, H, W]

        # 3D pixel-shuffle: [B, C*4, D, H, W] → [B, C//2, D*2, H*2, W*2]
        xn = _pixel_shuffle_3d(xn, scale_factor=2)

        # Reduce channels
        xn = F.silu(xn)
        xn = self.conv2(xn)              # [B, C//2, D*2, H*2, W*2]
        return xn


class EncoderInitBlock(nn.Module):
    """Initial stem block for ConvNeXt encoder.

    Has: norm1 (LN on in_channels) → conv1 (in→small) → conv2 (out→out).
    """

    def __init__(
        self,
        in_channels: int,
        conv1_out: int,
        conv2_in: int,
        conv2_out: int,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, conv1_out, 3, padding=1)
        self.conv2 = nn.Conv3d(conv2_in, conv2_out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x.movedim(1, -1)).movedim(-1, 1)
        x = F.silu(self.conv1(x))
        # SC-VAE encoder transition is spatial-to-channel downsampling.
        x = _spatial_to_channel_3d(x, scale_factor=2)
        return self.conv2(F.silu(x))


class EncoderTransitionBlock(nn.Module):
    """Transition block for ConvNeXt encoders (downsampling).

    Has: norm1 (LN on in_channels) → conv1 (in→small) → conv2 (out→out).
    """

    def __init__(
        self,
        in_channels: int,
        conv1_out: int,
        conv2_in: int,
        conv2_out: int,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, conv1_out, 3, padding=1)
        self.conv2 = nn.Conv3d(conv2_in, conv2_out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x.movedim(1, -1)).movedim(-1, 1)
        x = F.silu(self.conv1(x))
        x = _spatial_to_channel_3d(x, scale_factor=2)
        return self.conv2(F.silu(x))


def _pixel_shuffle_3d(x: torch.Tensor, scale_factor: int = 2) -> torch.Tensor:
    """3D pixel shuffle (subpixel convolution in 3D).

    Rearranges elements in a tensor of shape [B, C * r^3, D, H, W] to [B, C, D * r, H * r, W * r].
    """
    B, C, D, H, W = x.shape
    r = scale_factor
    out_c = C // (r ** 3)
    x = x.reshape(B, out_c, r, r, r, D, H, W)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(B, out_c, D * r, H * r, W * r)


def _spatial_to_channel_3d(x: torch.Tensor, scale_factor: int = 2) -> torch.Tensor:
    """3-D space-to-depth used by the SC-VAE encoder transitions."""
    B, C, D, H, W = x.shape
    r = scale_factor
    if D % r or H % r or W % r:
        raise ValueError(f"Encoder topology {tuple(x.shape[-3:])} is not divisible by {r}")
    x = x.reshape(B, C, D // r, r, H // r, r, W // r, r)
    return x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(B, C * r ** 3, D // r, H // r, W // r)


# ---------------------------------------------------------------------------
# Sparse Structure Decoder (Stage 1 output)
# ---------------------------------------------------------------------------

class SparseStructureDecoder(nn.Module):
    """Decode sparse structure latents into a 3D occupancy grid.

    Loaded from: decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors
    Architecture: 3D ResNet U-Net decoder (74 keys).

    Structure:
        input_layer: Conv3d(in_channels, 512, 3, padding=1)
        blocks.0, blocks.1: ResNet3DBlock(512)
        blocks.2: TransitionBlock3D(512, 1024) — single conv
        _pixel_shuffle_3d: 1024 -> 128 channels, 2x spatial upsample
        blocks.3, blocks.4: ResNet3DBlock(128)
        blocks.5: TransitionBlock3D(128, 256) — single conv
        _pixel_shuffle_3d: 256 -> 32 channels, 2x spatial upsample
        blocks.6, blocks.7: ResNet3DBlock(32)
        F.interpolate: 32 channels, 2x spatial upsample
        middle_block.0, middle_block.1: ResNet3DBlock(512)
        out_layer: Sequential(GroupNorm(32), SiLU, Conv3d(32, 1, 3, padding=1))
    """

    def __init__(self, in_channels: int = 8, *args, **kwargs):
        super().__init__()

        # Input projection: in_channels → 512
        self.input_layer = nn.Conv3d(in_channels, 512, 3, padding=1)

        # Middle blocks at 512 channels
        self.middle_block = nn.ModuleList([
            ResNet3DBlock(512, num_groups=32),
            ResNet3DBlock(512, num_groups=32),
        ])

        # Decoder blocks
        self.blocks = nn.ModuleList([
            # Stage 1: 512 channels
            ResNet3DBlock(512, num_groups=32),   # blocks.0
            ResNet3DBlock(512, num_groups=32),   # blocks.1
            TransitionBlock3D(512, 1024),        # blocks.2 — single conv
            # Stage 2: 128 channels
            ResNet3DBlock(128, num_groups=32),    # blocks.3
            ResNet3DBlock(128, num_groups=32),    # blocks.4
            TransitionBlock3D(128, 256),          # blocks.5 — single conv
            # Stage 3: 32 channels
            ResNet3DBlock(32, num_groups=32),     # blocks.6
            ResNet3DBlock(32, num_groups=32),     # blocks.7
        ])

        # Output layer: GroupNorm → SiLU → Conv3d
        self.out_layer = nn.Sequential(
            nn.GroupNorm(32, 32),        # out_layer.0
            nn.SiLU(),                   # out_layer.1 (no params)
            nn.Conv3d(32, 1, 3, padding=1),  # out_layer.2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode latent grid to occupancy.

        Args:
            x: [B, in_channels, D, H, W] latent voxel grid from flow model (e.g. 8x8x8)

        Returns:
            [B, 1, D', H', W'] occupancy logits (e.g. 64x64x64)
        """
        # Input projection
        x = self.input_layer(x)  # [B, 512, D, H, W]

        # Middle blocks
        for block in self.middle_block:
            x = block(x)

        # Decoder stage 1: 512 -> 1024 -> pixel shuffle 3d -> [B, 128, D*2, H*2, W*2]
        x = self.blocks[0](x)
        x = self.blocks[1](x)
        x = self.blocks[2](x)  # transition: 512 -> 1024
        x = _pixel_shuffle_3d(x, scale_factor=2)

        # Decoder stage 2: 128 -> 256 -> pixel shuffle 3d -> [B, 32, D*4, H*4, W*4]
        x = self.blocks[3](x)
        x = self.blocks[4](x)
        x = self.blocks[5](x)  # transition: 128 -> 256
        x = _pixel_shuffle_3d(x, scale_factor=2)

        # Decoder stage 3: 32 channels, upsample -> [B, 32, D*8, H*8, W*8]
        x = self.blocks[6](x)
        x = self.blocks[7](x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')

        # Output
        x = self.out_layer(x)  # [B, 1, D*8, H*8, W*8]
        return x

    def decode_to_occupancy(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Decode to continuous occupancy probabilities.

        Returns:
            [B, D, H, W] occupancy probabilities in range [0, 1]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits.squeeze(1))


# ---------------------------------------------------------------------------
# Shape Decoder (Stage 2 output)
# ---------------------------------------------------------------------------

class ShapeDecoder(nn.Module):
    """Decode shape SLAT latents into vertex positions or SDF values.

    Loaded from: decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors
    Architecture: ConvNeXt-3D decoder (292 keys).

    Structure:
        from_latent: Linear(32, 1024)
        blocks.0: 4 ConvNeXt3DBlocks(1024) + TransitionBlock(with to_subdiv)
        blocks.1: 16 ConvNeXt3DBlocks(512) + TransitionBlock(with to_subdiv)
        blocks.2: 8 ConvNeXt3DBlocks(256) + TransitionBlock(with to_subdiv)
        blocks.3: 4 ConvNeXt3DBlocks(128) + TransitionBlock(with to_subdiv)
        output_layer: Linear(64, 7)
    """

    def __init__(self, in_channels: int = 32, *args, **kwargs):
        super().__init__()

        self.from_latent = nn.Linear(in_channels, 1024)

        self.blocks = nn.ModuleList([
            # blocks.0: 4 ConvNeXt @ 1024 + 1 TransitionBlock
            # TransitionBlock: 1024 → (pixel-shuffle 2x) → 512
            nn.ModuleList([
                ConvNeXt3DBlock(1024),                                              # blocks.0.0
                ConvNeXt3DBlock(1024),                                              # blocks.0.1
                ConvNeXt3DBlock(1024),                                              # blocks.0.2
                ConvNeXt3DBlock(1024),                                              # blocks.0.3
                DecoderTransitionBlock(1024, 4096, 512, 512, has_to_subdiv=True),  # blocks.0.4
            ]),
            # blocks.1: 16 ConvNeXt @ 512 + 1 TransitionBlock
            # All 16 are ConvNeXt3DBlock(512), TransitionBlock: 512→256
            nn.ModuleList([
                ConvNeXt3DBlock(512),   # blocks.1.0
                ConvNeXt3DBlock(512),   # blocks.1.1
                ConvNeXt3DBlock(512),   # blocks.1.2
                ConvNeXt3DBlock(512),   # blocks.1.3
                ConvNeXt3DBlock(512),   # blocks.1.4
                ConvNeXt3DBlock(512),   # blocks.1.5
                ConvNeXt3DBlock(512),   # blocks.1.6
                ConvNeXt3DBlock(512),   # blocks.1.7
                ConvNeXt3DBlock(512),   # blocks.1.8
                ConvNeXt3DBlock(512),   # blocks.1.9
                ConvNeXt3DBlock(512),   # blocks.1.10
                ConvNeXt3DBlock(512),   # blocks.1.11
                ConvNeXt3DBlock(512),   # blocks.1.12
                ConvNeXt3DBlock(512),   # blocks.1.13
                ConvNeXt3DBlock(512),   # blocks.1.14
                ConvNeXt3DBlock(512),   # blocks.1.15
                DecoderTransitionBlock(512, 2048, 256, 256, has_to_subdiv=True),   # blocks.1.16
            ]),
            # blocks.2: 8 ConvNeXt @ 256 + 1 TransitionBlock
            # All 8 are ConvNeXt3DBlock(256), TransitionBlock: 256→128
            nn.ModuleList([
                ConvNeXt3DBlock(256),   # blocks.2.0
                ConvNeXt3DBlock(256),   # blocks.2.1
                ConvNeXt3DBlock(256),   # blocks.2.2
                ConvNeXt3DBlock(256),   # blocks.2.3
                ConvNeXt3DBlock(256),   # blocks.2.4
                ConvNeXt3DBlock(256),   # blocks.2.5
                ConvNeXt3DBlock(256),   # blocks.2.6
                ConvNeXt3DBlock(256),   # blocks.2.7
                DecoderTransitionBlock(256, 1024, 128, 128, has_to_subdiv=True),   # blocks.2.8
            ]),
            # blocks.3: 4 ConvNeXt @ 128 + 1 TransitionBlock
            # All 4 are ConvNeXt3DBlock(128), TransitionBlock: 128→64
            nn.ModuleList([
                ConvNeXt3DBlock(128),   # blocks.3.0
                ConvNeXt3DBlock(128),   # blocks.3.1
                ConvNeXt3DBlock(128),   # blocks.3.2
                ConvNeXt3DBlock(128),   # blocks.3.3
                DecoderTransitionBlock(128, 512, 64, 64, has_to_subdiv=True),      # blocks.3.4
            ]),
        ])

        self.output_layer = nn.Linear(64, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode SLAT latents to shape output.

        Input x: [B, N, C] token sequence from flow model (N active voxels, C channels)
        Output:  [B, N_out, 7] shape predictions per voxel
        """
        # Cast to float32 to prevent fp16/bf16 overflow NaN on CPU
        x = x.float()

        if x.ndim != 5:
            raise ValueError(
                "ShapeDecoder requires topology-bearing [B,C,D,H,W] sparse/dense voxel data; "
                "a flat [B,N,C] sequence has no 3-D neighbourhood and is invalid."
            )
        if x.shape[1] != self.from_latent.in_features:
            raise ValueError(f"Expected {self.from_latent.in_features} latent channels, got {x.shape[1]}")
        x = self.from_latent(x.movedim(1, -1)).movedim(-1, 1)

        for stage_blocks in self.blocks:
            for block in stage_blocks:
                x = block(x)

        # x: [B, 64, N_out, H_out, W_out]
        B2, C2, D2, H2, W2 = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B2, D2 * H2 * W2, C2)  # [B, N_out, 64]
        x = self.output_layer(x)  # [B, N_out, 7]
        return x


# ---------------------------------------------------------------------------
# Texture Decoder (Stage 3 output)
# ---------------------------------------------------------------------------

class TextureDecoder(nn.Module):
    """Decode texture SLAT latents into PBR material properties.

    Loaded from: decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors
    Architecture: ConvNeXt-3D decoder (284 keys).

    Same as ShapeDecoder but:
    - blocks.0.4 has NO to_subdiv (hence 284 vs 292 keys)
    - output_layer: Linear(64, 6) instead of Linear(64, 7)
    """

    def __init__(self, in_channels: int = 32, *args, **kwargs):
        super().__init__()

        self.from_latent = nn.Linear(in_channels, 1024)

        self.blocks = nn.ModuleList([
            # blocks.0: 4 ConvNeXt @ 1024 + 1 Transition (NO to_subdiv)
            nn.ModuleList([
                ConvNeXt3DBlock(1024),                                               # blocks.0.0
                ConvNeXt3DBlock(1024),                                               # blocks.0.1
                ConvNeXt3DBlock(1024),                                               # blocks.0.2
                ConvNeXt3DBlock(1024),                                               # blocks.0.3
                DecoderTransitionBlock(1024, 4096, 512, 512, has_to_subdiv=False),   # blocks.0.4
            ]),
            # blocks.1: 16 ConvNeXt @ 512 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(512),   # blocks.1.0
                ConvNeXt3DBlock(512),   # blocks.1.1
                ConvNeXt3DBlock(512),   # blocks.1.2
                ConvNeXt3DBlock(512),   # blocks.1.3
                ConvNeXt3DBlock(512),   # blocks.1.4
                ConvNeXt3DBlock(512),   # blocks.1.5
                ConvNeXt3DBlock(512),   # blocks.1.6
                ConvNeXt3DBlock(512),   # blocks.1.7
                ConvNeXt3DBlock(512),   # blocks.1.8
                ConvNeXt3DBlock(512),   # blocks.1.9
                ConvNeXt3DBlock(512),   # blocks.1.10
                ConvNeXt3DBlock(512),   # blocks.1.11
                ConvNeXt3DBlock(512),   # blocks.1.12
                ConvNeXt3DBlock(512),   # blocks.1.13
                ConvNeXt3DBlock(512),   # blocks.1.14
                ConvNeXt3DBlock(512),   # blocks.1.15
                DecoderTransitionBlock(512, 2048, 256, 256, has_to_subdiv=False),    # blocks.1.16
            ]),
            # blocks.2: 8 ConvNeXt @ 256 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(256),   # blocks.2.0
                ConvNeXt3DBlock(256),   # blocks.2.1
                ConvNeXt3DBlock(256),   # blocks.2.2
                ConvNeXt3DBlock(256),   # blocks.2.3
                ConvNeXt3DBlock(256),   # blocks.2.4
                ConvNeXt3DBlock(256),   # blocks.2.5
                ConvNeXt3DBlock(256),   # blocks.2.6
                ConvNeXt3DBlock(256),   # blocks.2.7
                DecoderTransitionBlock(256, 1024, 128, 128, has_to_subdiv=False),    # blocks.2.8
            ]),
            # blocks.3: 4 ConvNeXt @ 128 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(128),   # blocks.3.0
                ConvNeXt3DBlock(128),   # blocks.3.1
                ConvNeXt3DBlock(128),   # blocks.3.2
                ConvNeXt3DBlock(128),   # blocks.3.3
                DecoderTransitionBlock(128, 512, 64, 64, has_to_subdiv=False),       # blocks.3.4
            ]),
        ])

        self.output_layer = nn.Linear(64, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode SLAT latents to PBR texture values.

        Same forward as ShapeDecoder but outputs 6 channels (PBR material).
        """
        # Cast to float32 to prevent fp16/bf16 overflow NaN on CPU
        x = x.float()

        if x.ndim != 5:
            raise ValueError(
                "TextureDecoder requires topology-bearing [B,C,D,H,W] sparse/dense voxel data; "
                "a flat [B,N,C] sequence has no 3-D neighbourhood and is invalid."
            )
        if x.shape[1] != self.from_latent.in_features:
            raise ValueError(f"Expected {self.from_latent.in_features} latent channels, got {x.shape[1]}")
        x = self.from_latent(x.movedim(1, -1)).movedim(-1, 1)

        for stage_blocks in self.blocks:
            for block in stage_blocks:
                x = block(x)

        B2, C2, D2, H2, W2 = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B2, D2 * H2 * W2, C2)  # [B, N_out, 64]
        x = self.output_layer(x)  # [B, N_out, 6]
        return x


# ---------------------------------------------------------------------------
# Shape Encoder (for texture conditioning)
# ---------------------------------------------------------------------------

class ShapeEncoder(nn.Module):
    """Encode shape into latent representation for texture conditioning.

    Loaded from: encoders/shape_enc_next_dc_f16c32_fp16.safetensors
    Architecture: ConvNeXt-3D encoder (284 keys).

    Structure:
        input_layer: Linear(6, 64)
        blocks.0.0: EncoderInitBlock — conv1(64→16), conv2(128→128), norm1(LN 64)
        blocks.1: 4 ConvNeXt3DBlocks(128) + EncoderTransitionBlock
        blocks.2: 8 ConvNeXt3DBlocks(256) + EncoderTransitionBlock
        blocks.3: 16 ConvNeXt3DBlocks(512) + EncoderTransitionBlock
        blocks.4: 4 ConvNeXt3DBlocks(1024)
        to_latent: Linear(1024, 64)
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

        self.input_layer = nn.Linear(6, 64)

        self.blocks = nn.ModuleList([
            # blocks.0: just the init block
            nn.ModuleList([
                EncoderInitBlock(64, 16, 128, 128),     # blocks.0.0
            ]),
            # blocks.1: 4 ConvNeXt @ 128 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(128),                                      # blocks.1.0
                ConvNeXt3DBlock(128),                                      # blocks.1.1
                ConvNeXt3DBlock(128),                                      # blocks.1.2
                ConvNeXt3DBlock(128),                                      # blocks.1.3
                EncoderTransitionBlock(128, 32, 256, 256),                 # blocks.1.4
            ]),
            # blocks.2: 8 ConvNeXt @ 256 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(256),                                      # blocks.2.0
                ConvNeXt3DBlock(256),                                      # blocks.2.1
                ConvNeXt3DBlock(256),                                      # blocks.2.2
                ConvNeXt3DBlock(256),                                      # blocks.2.3
                ConvNeXt3DBlock(256),                                      # blocks.2.4
                ConvNeXt3DBlock(256),                                      # blocks.2.5
                ConvNeXt3DBlock(256),                                      # blocks.2.6
                ConvNeXt3DBlock(256),                                      # blocks.2.7
                EncoderTransitionBlock(256, 64, 512, 512),                 # blocks.2.8
            ]),
            # blocks.3: 16 ConvNeXt @ 512 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(512),                                      # blocks.3.0
                ConvNeXt3DBlock(512),                                      # blocks.3.1
                ConvNeXt3DBlock(512),                                      # blocks.3.2
                ConvNeXt3DBlock(512),                                      # blocks.3.3
                ConvNeXt3DBlock(512),                                      # blocks.3.4
                ConvNeXt3DBlock(512),                                      # blocks.3.5
                ConvNeXt3DBlock(512),                                      # blocks.3.6
                ConvNeXt3DBlock(512),                                      # blocks.3.7
                ConvNeXt3DBlock(512),                                      # blocks.3.8
                ConvNeXt3DBlock(512),                                      # blocks.3.9
                ConvNeXt3DBlock(512),                                      # blocks.3.10
                ConvNeXt3DBlock(512),                                      # blocks.3.11
                ConvNeXt3DBlock(512),                                      # blocks.3.12
                ConvNeXt3DBlock(512),                                      # blocks.3.13
                ConvNeXt3DBlock(512),                                      # blocks.3.14
                ConvNeXt3DBlock(512),                                      # blocks.3.15
                EncoderTransitionBlock(512, 128, 1024, 1024),              # blocks.3.16
            ]),
            # blocks.4: 4 ConvNeXt @ 1024
            nn.ModuleList([
                ConvNeXt3DBlock(1024),                                     # blocks.4.0
                ConvNeXt3DBlock(1024),                                     # blocks.4.1
                ConvNeXt3DBlock(1024),                                     # blocks.4.2
                ConvNeXt3DBlock(1024),                                     # blocks.4.3
            ]),
        ])

        self.to_latent = nn.Linear(1024, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a dense 3-D six-channel field to latent features.

        Native production decoding is sparse and is enforced by the pipeline.
        This implementation is retained for reconstruction/testing of the
        checkpoint architecture and never reshapes a token list into a fake
        ``[N,1,1]`` volume.
        """
        if x.ndim != 5 or x.shape[1] != 6:
            raise ValueError("ShapeEncoder expects a topology-bearing [B,6,D,H,W] field")
        x = self.input_layer(x.movedim(1, -1)).movedim(-1, 1)
        for stage in self.blocks:
            for block in stage:
                x = block(x)
        x = F.layer_norm(x.movedim(1, -1), (x.shape[1],))
        return self.to_latent(x.movedim(1, -1)).movedim(-1, 1)


# ---------------------------------------------------------------------------
# Texture Encoder
# ---------------------------------------------------------------------------

class TextureEncoder(nn.Module):
    """Encode texture shape into latent representation.

    Loaded from: encoders/tex_enc_next_dc_f16c32_fp16.safetensors
    Architecture: Identical to ShapeEncoder (284 keys, same shapes).
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

        self.input_layer = nn.Linear(6, 64)

        self.blocks = nn.ModuleList([
            # blocks.0: just the init block
            nn.ModuleList([
                EncoderInitBlock(64, 16, 128, 128),     # blocks.0.0
            ]),
            # blocks.1: 4 ConvNeXt @ 128 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(128),
                ConvNeXt3DBlock(128),
                ConvNeXt3DBlock(128),
                ConvNeXt3DBlock(128),
                EncoderTransitionBlock(128, 32, 256, 256),
            ]),
            # blocks.2: 8 ConvNeXt @ 256 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                ConvNeXt3DBlock(256),
                EncoderTransitionBlock(256, 64, 512, 512),
            ]),
            # blocks.3: 16 ConvNeXt @ 512 + 1 Transition
            nn.ModuleList([
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                ConvNeXt3DBlock(512),
                EncoderTransitionBlock(512, 128, 1024, 1024),
            ]),
            # blocks.4: 4 ConvNeXt @ 1024
            nn.ModuleList([
                ConvNeXt3DBlock(1024),
                ConvNeXt3DBlock(1024),
                ConvNeXt3DBlock(1024),
                ConvNeXt3DBlock(1024),
            ]),
        ])

        self.to_latent = nn.Linear(1024, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != 6:
            raise ValueError("TextureEncoder expects a topology-bearing [B,6,D,H,W] field")
        x = self.input_layer(x.movedim(1, -1)).movedim(-1, 1)
        for stage in self.blocks:
            for block in stage:
                x = block(x)
        x = F.layer_norm(x.movedim(1, -1), (x.shape[1],))
        return self.to_latent(x.movedim(1, -1)).movedim(-1, 1)


# ---------------------------------------------------------------------------
# Safetensors weight loading for decoders/encoders
# ---------------------------------------------------------------------------

def _needs_conv3d_permutation(param_name: str, src_shape: torch.Size, dst_shape: torch.Size) -> bool:
    """Check if a 5D weight needs permutation from [O, D, H, W, I] → [O, I, D, H, W].

    Safetensors stores ConvNeXt depthwise conv weights as [O, kD, kH, kW, I]
    but PyTorch Conv3d expects [O, I, kD, kH, kW].
    """
    if len(src_shape) != 5 or len(dst_shape) != 5:
        return False
    if src_shape == dst_shape:
        return False
    # Check if permuting [O, D, H, W, I] → [O, I, D, H, W] would match
    permuted_shape = (src_shape[0], src_shape[4], src_shape[1], src_shape[2], src_shape[3])
    return permuted_shape == tuple(dst_shape)


def load_decoder_weights(
    model: nn.Module,
    weights_path: str | Path,
    device: str | torch.device = "cpu",
    require_full_match: bool = True,
) -> nn.Module:
    """Load safetensors weights into a decoder/encoder model.

    Handles:
    1. Direct key matching
    2. Automatic permutation of 5D conv weights from [O, D, H, W, I] → [O, I, D, H, W]
    3. Detailed match reporting
    """
    from safetensors.torch import load_file

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    src_sd = load_file(str(weights_path))
    model_sd = model.state_dict()

    matched = 0
    permuted = 0
    skipped_keys: List[str] = []

    for key in model_sd:
        if key not in src_sd:
            skipped_keys.append(key)
            continue

        src_tensor = src_sd[key]
        dst_shape = model_sd[key].shape

        if src_tensor.shape == dst_shape:
            # Direct shape match
            model_sd[key] = src_tensor
            matched += 1
        elif _needs_conv3d_permutation(key, src_tensor.shape, dst_shape):
            # Permute [O, D, H, W, I] → [O, I, D, H, W]
            model_sd[key] = src_tensor.permute(0, 4, 1, 2, 3).contiguous()
            matched += 1
            permuted += 1
        else:
            logger.warning(
                "Shape mismatch for %s: src=%s, dst=%s",
                key, tuple(src_tensor.shape), tuple(dst_shape),
            )
            skipped_keys.append(key)

    model.load_state_dict(model_sd, strict=False)
    # Always cast to float32 for CPU inference — fp16 on CPU causes NaN overflow.
    # On CUDA, we also use float32 for stability with the ConvNeXt architecture.
    model = model.float()
    model.to(device)

    total = len(model_sd)
    pct = (matched / total * 100) if total > 0 else 0

    logger.info(
        "Loaded %s: %d/%d weights matched (%.1f%%), %d permuted conv3d weights",
        weights_path.name, matched, total, pct, permuted,
    )

    if skipped_keys:
        logger.warning(
            "Unmatched model keys (%d): %s",
            len(skipped_keys),
            skipped_keys[:10],
        )

    # Also check for extra keys in source not in model
    extra_src = set(src_sd.keys()) - set(model_sd.keys())
    if extra_src:
        logger.warning(
            "Extra source keys not in model (%d): %s",
            len(extra_src),
            sorted(extra_src)[:10],
        )

    if require_full_match and (matched != total or extra_src):
        raise RuntimeError(
            f"Checkpoint/model mismatch for {weights_path.name}: {matched}/{total} model weights matched, "
            f"extra source weights={len(extra_src)}. Production requires 100% match."
        )
    if pct < 90:
        raise RuntimeError(
            f"Weight loading failed for {weights_path.name}: only {matched}/{total} "
            f"({pct:.1f}%) weights matched. Expected ≥90%. "
            f"Unmatched: {skipped_keys[:5]}"
        )

    return model
