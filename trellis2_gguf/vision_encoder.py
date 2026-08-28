"""DINOv3 ViT-L/16 vision encoder for Trellis2 image conditioning.

Extracts dense patch features from input images for use as conditioning
in the flow-matching DiT models.

Architecture matches the safetensors checkpoint naming:
  embeddings.cls_token, embeddings.patch_embeddings.weight/bias,
  layer.{i}.attention.{q,k,v,o}_proj, layer.{i}.layer_scale{1,2}.lambda1,
  layer.{i}.mlp.{up,down}_proj, layer.{i}.norm{1,2}, norm.weight/bias
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("Trellis2.Vision")

# Preprocessing constants from preprocessor_config.json
# TRELLIS.2 trains image conditioning at 512px. DINOv3 RoPE supports this
# dynamic resolution (32x32 patches plus CLS/register tokens).
IMAGE_SIZE = 512
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# ViT components — names match safetensors checkpoint keys
# ---------------------------------------------------------------------------

class Embeddings(nn.Module):
    """Patch + CLS + register token embeddings.

    State dict keys:
        embeddings.cls_token
        embeddings.mask_token           (unused, loaded for completeness)
        embeddings.register_tokens      (unused in forward, loaded for completeness)
        embeddings.patch_embeddings.weight
        embeddings.patch_embeddings.bias
    """

    def __init__(self, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 1024,
                 num_register_tokens: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
        self.patch_embeddings = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] → [B, 1+N, D] (CLS prepended, registers ignored)."""
        B = x.shape[0]
        x = self.patch_embeddings(x)          # [B, D, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)      # [B, N, D]
        cls = self.cls_token.expand(B, -1, -1) # [B, 1, D]
        x = torch.cat([cls, x], dim=1)        # [B, 1+N, D]
        return x


class Attention(nn.Module):
    """Multi-head self-attention with separate q/k/v/o projections.

    Note: DINOv3 has NO bias on k_proj.

    State dict keys per layer:
        layer.{i}.attention.q_proj.weight/bias
        layer.{i}.attention.k_proj.weight       (no bias!)
        layer.{i}.attention.v_proj.weight/bias
        layer.{i}.attention.o_proj.weight/bias
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)   # No bias in checkpoint
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H = self.num_heads
        D = self.head_dim

        q = self.q_proj(x).reshape(B, N, H, D).permute(0, 2, 1, 3)  # [B,H,N,D]
        k = self.k_proj(x).reshape(B, N, H, D).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, N, H, D).permute(0, 2, 1, 3)

        x = F.scaled_dot_product_attention(q, k, v)   # [B,H,N,D]
        x = x.transpose(1, 2).reshape(B, N, C)        # [B,N,C]
        return self.o_proj(x)


class LayerScale(nn.Module):
    """Per-channel learnable scaling (DINOv2/v3 layer scale).

    State dict key: layer.{i}.layer_scale{1,2}.lambda1
    """

    def __init__(self, dim: int, init_value: float = 1e-5):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.full((dim,), init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class MLP(nn.Module):
    """Feed-forward network with GELU activation.

    State dict keys per layer:
        layer.{i}.mlp.up_proj.weight/bias
        layer.{i}.mlp.down_proj.weight/bias
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with layer scaling.

    Structure:  x + ls1(attn(norm1(x)))
                x + ls2(mlp(norm2(x)))

    State dict keys for layer i:
        layer.{i}.norm1.weight/bias
        layer.{i}.attention.*
        layer.{i}.layer_scale1.lambda1
        layer.{i}.norm2.weight/bias
        layer.{i}.mlp.*
        layer.{i}.layer_scale2.lambda1
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = Attention(dim, num_heads)
        self.layer_scale1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio))
        self.layer_scale2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# ViT-L/16 Model
# ---------------------------------------------------------------------------

class DINOv3ViTL16(nn.Module):
    """DINOv3 Vision Transformer Large with patch size 16.

    Architecture:
        - patch_size = 16
        - hidden_dim = 1024
        - num_heads = 16
        - num_layers = 24
        - mlp_ratio = 4.0
        - Image 224×224 → 14×14 = 196 patches + 1 CLS token = 197 tokens

    State dict top-level keys:
        embeddings.cls_token, embeddings.mask_token, embeddings.register_tokens,
        embeddings.patch_embeddings.weight, embeddings.patch_embeddings.bias,
        layer.{0..23}.*,
        norm.weight, norm.bias
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 1024,
        num_heads: int = 16,
        num_layers: int = 24,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = (image_size // patch_size) ** 2  # 196

        # Embeddings (cls_token, patch_embeddings, register_tokens, mask_token)
        self.embeddings = Embeddings(patch_size, in_channels, embed_dim)

        # Positional embedding — NOT in safetensors, initialized to zeros
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )

        # Transformer layers — named "layer" to match checkpoint
        self.layer = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        return_cls: bool = False,
    ) -> torch.Tensor:
        """Extract features from image.

        Args:
            x: [B, 3, 224, 224] normalized image tensor
            return_cls: If True, return [B, 1, D] CLS token only.
                If False, return [B, 196, D] patch tokens (no CLS).

        Returns:
            Feature tensor
        """
        x = self.embeddings(x)   # [B, 1+196, D]
        x = x + self.pos_embed

        for blk in self.layer:
            x = blk(x)

        x = self.norm(x)

        if return_cls:
            return x[:, :1]  # [B, 1, D]
        return x[:, 1:]  # [B, 196, D] — patch tokens only


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def _load_safetensors_weights(path: Path) -> dict:
    """Load safetensors file into a dict of torch tensors."""
    from safetensors.torch import load_file
    return load_file(str(path))


def load_dinov3_weights(
    model: DINOv3ViTL16,
    weights_path: str | Path,
) -> DINOv3ViTL16:
    """Load DINOv3 weights from safetensors into the model.

    The model architecture is designed so that key names match the
    safetensors checkpoint directly (except pos_embed which is absent
    from the checkpoint and stays zero-initialized).
    """
    weights_path = Path(weights_path)
    logger.info("Loading DINOv3 weights from %s", weights_path.name)

    source_sd = _load_safetensors_weights(weights_path)
    model_sd = model.state_dict()

    # pos_embed is not in the checkpoint — keep it zero-initialized
    # All other keys should match directly
    matched = 0
    mismatched = []
    unmatched_src = []

    new_sd = {}
    for key in model_sd:
        if key == "pos_embed":
            # Not in checkpoint, keep zeros
            new_sd[key] = model_sd[key]
            continue

        if key in source_sd:
            src_tensor = source_sd[key]
            if src_tensor.shape == model_sd[key].shape:
                new_sd[key] = src_tensor
                matched += 1
            else:
                mismatched.append((key, src_tensor.shape, model_sd[key].shape))
                new_sd[key] = model_sd[key]  # keep init
        else:
            # Key exists in model but not checkpoint
            new_sd[key] = model_sd[key]
            logger.debug("Key not in checkpoint (keeping init): %s", key)

    # Check for checkpoint keys not used
    model_keys_set = set(model_sd.keys())
    for src_key in source_sd:
        if src_key not in model_keys_set:
            unmatched_src.append(src_key)

    model.load_state_dict(new_sd, strict=True)

    total_model_keys = len(model_sd) - 1  # exclude pos_embed
    logger.info(
        "DINOv3 weights: %d/%d keys matched (excluding pos_embed), %d mismatched shapes",
        matched, total_model_keys, len(mismatched),
    )

    if mismatched:
        logger.warning("Shape mismatches: %s", mismatched[:5])
    if unmatched_src:
        logger.debug(
            "%d checkpoint keys not in model (unused): %s",
            len(unmatched_src), unmatched_src[:10],
        )
    if matched < total_model_keys:
        missing = [k for k in model_sd if k != "pos_embed" and k not in source_sd]
        logger.warning(
            "%d model keys missing from checkpoint: %s",
            len(missing), missing[:10],
        )

    return model


# ---------------------------------------------------------------------------
# High-level encoder wrapper
# ---------------------------------------------------------------------------

class DINOv3Encoder:
    """High-level wrapper for DINOv3 image feature extraction.

    Usage::

        encoder = DINOv3Encoder("models/Trellis2/Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors")
        features = encoder.encode(pil_image)  # [1, 196, 1024]
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        # Use Hugging Face's reference DINOv3 ViT implementation. The former
        # local approximation omitted DINOv3 RoPE and register tokens, so even
        # a 415/415 shape match produced conditioning from a different network.
        from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

        config = DINOv3ViTConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_register_tokens=4,
            patch_size=16,
            image_size=224,
            layer_norm_eps=1e-6,
            layerscale_value=1e-5,
        )
        self.model = DINOv3ViTModel(config)
        source_sd = _load_safetensors_weights(Path(model_path))
        result = self.model.load_state_dict(source_sd, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                f"DINOv3 strict load failed: missing={result.missing_keys}, "
                f"unexpected={result.unexpected_keys}"
            )
        logger.info("DINOv3 reference model: 415/415 keys loaded strictly; RoPE and 4 register tokens enabled")
        self.model.eval()
        self.model.to(self.device)

    def _extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """Mirror TRELLIS.2 DinoV3FeatureExtractor.extract_features."""
        image = image.to(self.model.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.model.embeddings(image, bool_masked_pos=None)
        position_embeddings = self.model.rope_embeddings(image)
        for layer_module in self.model.layer:
            hidden_states = layer_module(
                hidden_states,
                position_embeddings=position_embeddings,
            )
        # Upstream intentionally uses parameter-free LayerNorm here.
        return F.layer_norm(hidden_states, hidden_states.shape[-1:])

    def preprocess(
        self,
        image: Union["PIL.Image.Image", torch.Tensor, np.ndarray],
    ) -> torch.Tensor:
        """Preprocess image for DINOv3 input.

        Accepts PIL Image, numpy array [H,W,3] uint8, or torch tensor.
        Returns: [1, 3, 224, 224] normalized tensor.
        """
        if isinstance(image, torch.Tensor):
            # Support ComfyUI [B, H, W, C] or [H, W, C] or [B, C, H, W] or [C, H, W]
            if image.ndim == 4:
                if image.shape[-1] in (1, 3, 4):
                    image = image[..., :3].permute(0, 3, 1, 2)
            elif image.ndim == 3:
                if image.shape[-1] in (1, 3, 4):
                    image = image[..., :3].permute(2, 0, 1).unsqueeze(0)
                elif image.shape[0] in (1, 3, 4):
                    image = image[:3].unsqueeze(0)
                else:
                    image = image.unsqueeze(0).unsqueeze(0)
            elif image.ndim == 2:
                image = image.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

            if image.shape[1] == 1:
                image = image.repeat(1, 3, 1, 1)
            elif image.shape[1] > 3:
                image = image[:, :3]

            img = F.interpolate(image.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        else:
            # PIL Image or numpy
            try:
                from PIL import Image as PILImage
                if isinstance(image, PILImage.Image):
                    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), PILImage.BILINEAR)
                    image = np.array(image, dtype=np.float32) / 255.0
            except ImportError:
                pass
            if isinstance(image, np.ndarray):
                if image.dtype == np.uint8:
                    image = image.astype(np.float32) / 255.0
                if image.ndim == 2:
                    image = np.stack([image] * 3, axis=-1)
                if image.shape[-1] == 4:
                    image = image[..., :3]  # Drop alpha
                # Resize if needed
                if image.shape[0] != IMAGE_SIZE or image.shape[1] != IMAGE_SIZE:
                    img_t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
                    img_t = F.interpolate(img_t, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
                    image = img_t.squeeze(0).permute(1, 2, 0).numpy()
                # [H, W, 3] → [1, 3, H, W]
                img = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
            else:
                raise TypeError(f"Unsupported image type: {type(image)}")

        # Normalize with ImageNet stats
        mean = torch.tensor(IMAGE_MEAN, device=img.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGE_STD, device=img.device).view(1, 3, 1, 1)
        img = (img - mean) / std

        return img.to(self.device)

    @torch.no_grad()
    def encode(
        self,
        image: Union["PIL.Image.Image", torch.Tensor, np.ndarray],
        return_cls: bool = False,
    ) -> torch.Tensor:
        """Extract features from an image.

        Args:
            image: Input image (PIL, numpy, or tensor)
            return_cls: If True, return CLS token [B, 1, 1024].
                If False, return patch tokens [B, 196, 1024].

        Returns:
            Feature tensor on the encoder's device.
        """
        img = self.preprocess(image)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        if use_bf16:
            img = img.to(torch.bfloat16)
            self.model.to(torch.bfloat16)
        else:
            img = img.float()
            self.model.float()
        features = self._extract_features(img)
        if return_cls:
            features = features[:, :1]
        return features.float()  # [B, 1029, 1024] at 512px; always fp32

    def to(self, device: str | torch.device) -> "DINOv3Encoder":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def cpu(self) -> "DINOv3Encoder":
        return self.to("cpu")

    def cuda(self, device: int = 0) -> "DINOv3Encoder":
        return self.to(f"cuda:{device}")

    def unload(self) -> None:
        """Move to CPU and clear GPU cache."""
        self.cpu()
        from .memory_manager import clear_gpu_cache
        clear_gpu_cache()
