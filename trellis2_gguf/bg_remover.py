"""Intelligent Background Removal for Trellis2-GGUF Pipeline.

Provides state-of-the-art background segmentation using BiRefNet / RMBG-2.0
with automatic model discovery, high-resolution edge refinement, and
immediate VRAM offloading.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("Trellis2.BGRemover")


def _find_birefnet_model_paths() -> Optional[Tuple[str, str, str]]:
    """Locate RMBG-2.0 model weights and code files."""
    primary_dir = Path("/media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0")
    if (primary_dir / "model.safetensors").exists():
        weights = primary_dir / "model.safetensors"
        code_file = primary_dir / "birefnet.py"
        cfg_file = primary_dir / "BiRefNet_config.py"
        if not code_file.exists():
            code_file = Path("/media/dp/DP/ComfyUI/models/BiRefNet/RMBG-2.0/birefnet.py")
        if not cfg_file.exists():
            cfg_file = Path("/media/dp/DP/ComfyUI/models/BiRefNet/RMBG-2.0/BiRefNet_config.py")
        if weights.exists() and code_file.exists() and cfg_file.exists():
            return str(weights), str(code_file), str(cfg_file)

    search_dirs = [
        Path("/media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0"),
        Path("/media/dp/DP/ComfyUI/models/BiRefNet/RMBG-2.0"),
        Path("/media/dp/DP/ComfyUI/models/RMBG/BiRefNet"),
    ]

    try:
        import folder_paths
        models_dir = Path(folder_paths.models_dir)
        search_dirs.insert(0, models_dir / "RMBG" / "RMBG-2.0")
        search_dirs.insert(1, models_dir / "BiRefNet" / "RMBG-2.0")
    except Exception:
        pass

    for d in search_dirs:
        if not d.exists():
            continue
        weights = d / "model.safetensors"
        if not weights.exists():
            safes = list(d.glob("*.safetensors"))
            if safes:
                weights = safes[0]
        code_file = d / "birefnet.py"
        cfg_file = d / "BiRefNet_config.py"
        if weights and weights.exists() and code_file and code_file.exists() and cfg_file and cfg_file.exists():
            return str(weights), str(code_file), str(cfg_file)

    return None


def run_birefnet_segmentation(
    image_np: np.ndarray,
    process_res: int = 1024,
    device: Optional[str] = "cuda",
) -> np.ndarray:
    """Run RMBG-2.0 background segmentation in FP16 on CUDA (or FP32 on CPU).

    Returns:
        mask: float32 numpy array [H, W] with values in [0.0, 1.0] (1.0 = foreground).
    """
    from safetensors.torch import load_file
    import importlib.util

    paths = _find_birefnet_model_paths()
    if paths is None:
        raise FileNotFoundError(
            "RMBG-2.0 model files not found at /media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0/model.safetensors"
        )

    weights_path, code_path, cfg_path = paths
    if device is None or device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and torch.cuda.is_available():
        device = "cuda:0"

    dev = torch.device(device)
    use_half = dev.type == "cuda"
    logger.info("Running RMBG-2.0 (FP16=%s) on %s from %s...", use_half, dev, weights_path)

    # 1. Load config
    spec_cfg = importlib.util.spec_from_file_location("BiRefNet_config_runtime", cfg_path)
    mod_cfg = importlib.util.module_from_spec(spec_cfg)
    sys.modules["BiRefNet_config_runtime"] = mod_cfg
    sys.modules["BiRefNet_config"] = mod_cfg
    spec_cfg.loader.exec_module(mod_cfg)

    # 2. Load model code with in-memory relative import & FP16 dtype patch
    with open(code_path, "r", encoding="utf-8") as f:
        code_str = f.read().replace("from .BiRefNet_config", "from BiRefNet_config")
        # Ensure FP16 matrix multiplication succeeds regardless of intermediate softmax/mask dtypes
        code_str = code_str.replace(
            "x = (attn @ v).transpose(1, 2).reshape(B_, N, C)",
            "x = (attn.to(v.dtype) @ v).transpose(1, 2).reshape(B_, N, C)"
        )

    mod_biref = types.ModuleType("birefnet_runtime")
    sys.modules["birefnet_runtime"] = mod_biref
    sys.modules["birefnet"] = mod_biref
    exec(code_str, mod_biref.__dict__)

    # 3. Instantiate model & load weights
    config_cls = getattr(mod_cfg, "BiRefNetConfig", None) or getattr(mod_cfg, "Config", None)
    model = mod_biref.BiRefNet(config_cls())
    sd = load_file(weights_path)
    model.load_state_dict(sd)

    if use_half:
        model.half()
    else:
        model.float()
    model.eval().to(dev)

    # 4. Prepare image tensor [1, 3, process_res, process_res]
    orig_h, orig_w = image_np.shape[:2]
    img_rgb = image_np[..., :3].astype(np.float32)
    if img_rgb.max() > 1.0:
        img_rgb = img_rgb / 255.0

    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    img_resized = F.interpolate(img_tensor, size=(process_res, process_res), mode="bilinear", align_corners=False)

    # ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    inp = (img_resized - mean) / std

    if use_half:
        inp = inp.half()
    else:
        inp = inp.float()
    inp = inp.to(dev)

    # 5. Predict segmentation mask
    with torch.no_grad():
        preds = model(inp)
        if isinstance(preds, (list, tuple)):
            pred = preds[-1]
        else:
            pred = preds
        pred_sigmoid = pred.sigmoid().float().cpu()

    # 6. Upscale mask back to original resolution
    mask_tensor = F.interpolate(pred_sigmoid, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    mask = mask_tensor.squeeze().numpy().astype(np.float32)
    mask = np.clip(mask, 0.0, 1.0)

    # Clean up model from VRAM immediately!
    del model, inp, img_tensor, img_resized, pred_sigmoid, sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("RMBG-2.0 segmentation complete! Foreground pixels: %d", int((mask > 0.5).sum()))
    return mask


def extract_smart_foreground(
    image: Union[torch.Tensor, np.ndarray],
    external_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    device: str = "cuda",
    target_resolution: Union[int, str] = "original",
    threshold: float = 0.50,
    padding_percent: float = 0.10,
    smooth_edges: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smart background removal using RMBG-2.0 (FP16), centering, and square padding.

    Maintains full 1024x1024+ native photo resolution and sharp pixel fidelity.

    Args:
        image: Input image [B, H, W, C] or [H, W, C] (float32 [0, 1])
        external_mask: Optional external mask tensor/array from any segmenter node
        device: "cuda", "cpu", or "auto"
        target_resolution: "original", 1024, 2048, 512
        threshold: Binarization / cutoff threshold for mask
        padding_percent: Padding margin around centered object
        smooth_edges: Apply subtle edge refinement without blurring interior

    Returns:
        (out_image [1, OutH, OutW, 3], out_mask [1, OutH, OutW])
    """
    # Normalize image to numpy [H, W, C]
    if isinstance(image, torch.Tensor):
        img_np = image[0].detach().cpu().float().numpy()
    else:
        img_np = np.asarray(image, dtype=np.float32)

    if img_np.ndim == 3 and img_np.shape[0] in (1, 3, 4) and img_np.shape[-1] not in (3, 4):
        img_np = np.transpose(img_np, (1, 2, 0))

    if img_np.max() > 1.0:
        img_np = img_np / 255.0

    orig_h, orig_w = img_np.shape[:2]
    rgb = img_np[..., :3].copy()

    # 1. Obtain segmentation mask at full resolution
    if external_mask is not None:
        logger.info("Using connected external mask for background removal.")
        if isinstance(external_mask, torch.Tensor):
            mask_np = external_mask.detach().cpu().float().numpy()
            while mask_np.ndim > 2:
                mask_np = mask_np[0]
        else:
            mask_np = np.asarray(external_mask, dtype=np.float32)
        if mask_np.shape[:2] != (orig_h, orig_w):
            mask_np = cv2.resize(mask_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask = np.clip(mask_np, 0.0, 1.0)
    else:
        mask = run_birefnet_segmentation(rgb, process_res=1024, device=device)

    # 2. Refine mask edges subtly while preserving sharp interior & silhouettes
    if smooth_edges and mask is not None:
        # Guided/Bilateral filter preserves sharp edges and prevents blurring
        mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
        mask_u8 = cv2.bilateralFilter(mask_u8, d=5, sigmaColor=50, sigmaSpace=50)
        mask = mask_u8.astype(np.float32) / 255.0

    # 3. Build RGBA image with pure foreground colors and alpha transparency mask
    # Preserve original foreground pixels without white matte contamination
    rgba_img = np.zeros((orig_h, orig_w, 4), dtype=np.float32)
    rgba_img[..., :3] = rgb
    rgba_img[..., 3] = mask

    # Determine output resolution (Preserve 1024x1024 or input resolution!)
    if str(target_resolution).lower() in ("original", "auto", "0", "none"):
        out_dim = max(orig_h, orig_w)
    else:
        try:
            out_dim = int(target_resolution)
        except Exception:
            out_dim = max(orig_h, orig_w)

    # 4. Center and square-pad foreground if mask is non-empty
    fg_pixels = np.where(mask > max(0.08, threshold * 0.4))
    if len(fg_pixels[0]) > 50:
        ymin, ymax = fg_pixels[0].min(), fg_pixels[0].max()
        xmin, xmax = fg_pixels[1].min(), fg_pixels[1].max()

        crop_rgba = rgba_img[ymin:ymax+1, xmin:xmax+1]
        crop_mask = mask[ymin:ymax+1, xmin:xmax+1]

        box_h, box_w = crop_rgba.shape[:2]
        max_box_dim = max(box_h, box_w)
        canvas_dim = int(max_box_dim / max(1.0 - 2.0 * padding_percent, 0.2))

        canvas_rgba = np.zeros((canvas_dim, canvas_dim, 4), dtype=np.float32)
        canvas_mask = np.zeros((canvas_dim, canvas_dim), dtype=np.float32)

        off_y = (canvas_dim - box_h) // 2
        off_x = (canvas_dim - box_w) // 2

        canvas_rgba[off_y:off_y+box_h, off_x:off_x+box_w] = crop_rgba
        canvas_mask[off_y:off_y+box_h, off_x:off_x+box_w] = crop_mask

        # Resize to target dimension using high-quality Lanczos4 (sharpest interpolation)
        if canvas_dim != out_dim:
            res_rgba = cv2.resize(canvas_rgba, (out_dim, out_dim), interpolation=cv2.INTER_LANCZOS4)
            res_mask = cv2.resize(canvas_mask, (out_dim, out_dim), interpolation=cv2.INTER_LANCZOS4)
        else:
            res_rgba = canvas_rgba
            res_mask = canvas_mask
    else:
        if (orig_h, orig_w) != (out_dim, out_dim):
            res_rgba = cv2.resize(rgba_img, (out_dim, out_dim), interpolation=cv2.INTER_LANCZOS4)
            res_mask = cv2.resize(mask, (out_dim, out_dim), interpolation=cv2.INTER_LANCZOS4)
        else:
            res_rgba = rgba_img
            res_mask = mask

    res_rgba = np.clip(res_rgba, 0.0, 1.0)
    res_mask = np.clip(res_mask, 0.0, 1.0)

    # Return standard ComfyUI RGBA [1, H, W, 4] with transparent background and [1, H, W] mask
    out_img = torch.from_numpy(res_rgba).unsqueeze(0).float()
    out_mask = torch.from_numpy(res_mask).unsqueeze(0).float()
    return out_img, out_mask
