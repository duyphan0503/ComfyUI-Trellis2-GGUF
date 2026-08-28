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
    """Locate local BiRefNet / RMBG-2.0 model weights and code files."""
    search_dirs = [
        Path("/media/dp/DP/ComfyUI/models/BiRefNet/RMBG-2.0"),
        Path("/media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0"),
        Path("/media/dp/DP/ComfyUI/models/RMBG/BiRefNet"),
        Path("models/BiRefNet/RMBG-2.0"),
        Path("models/RMBG/RMBG-2.0"),
    ]

    try:
        import folder_paths
        models_dir = Path(folder_paths.models_dir)
        search_dirs.insert(0, models_dir / "BiRefNet" / "RMBG-2.0")
        search_dirs.insert(1, models_dir / "RMBG" / "RMBG-2.0")
        search_dirs.insert(2, models_dir / "RMBG" / "BiRefNet")
    except Exception:
        pass

    for d in search_dirs:
        if not d.exists():
            continue

        # Look for model.safetensors or BiRefNet-general.safetensors
        weights = None
        for w_name in ["model.safetensors", "BiRefNet-general.safetensors", "BiRefNet_dynamic.safetensors", "BiRefNet-HR.safetensors"]:
            cand = d / w_name
            if cand.exists():
                weights = cand
                break
        if weights is None:
            safes = list(d.glob("*.safetensors"))
            if safes:
                weights = safes[0]

        # Look for birefnet.py
        code_file = d / "birefnet.py"
        if not code_file.exists():
            # Check sibling dirs
            for parent in [d.parent / "RMBG-2.0", d.parent / "BiRefNet"]:
                if (parent / "birefnet.py").exists():
                    code_file = parent / "birefnet.py"
                    break

        # Look for BiRefNet_config.py
        cfg_file = d / "BiRefNet_config.py"
        if not cfg_file.exists():
            for parent in [d.parent / "RMBG-2.0", d.parent / "BiRefNet"]:
                if (parent / "BiRefNet_config.py").exists():
                    cfg_file = parent / "BiRefNet_config.py"
                    break

        if weights and weights.exists() and code_file and code_file.exists() and cfg_file and cfg_file.exists():
            return str(weights), str(code_file), str(cfg_file)

    return None


def run_birefnet_segmentation(
    image_np: np.ndarray,
    process_res: int = 1024,
    device: Optional[str] = None,
) -> np.ndarray:
    """Run BiRefNet (RMBG-2.0) background segmentation on an RGB image [H, W, 3].

    Returns:
        mask: float32 numpy array [H, W] with values in [0.0, 1.0] (1.0 = foreground).
    """
    from safetensors.torch import load_file
    import importlib.util

    paths = _find_birefnet_model_paths()
    if paths is None:
        raise FileNotFoundError(
            "BiRefNet / RMBG-2.0 model files not found in models/RMBG or models/BiRefNet."
        )

    weights_path, code_path, cfg_path = paths
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    logger.info("Running SOTA RMBG-2.0 / BiRefNet background segmentation on %s...", device)

    # 1. Load config
    spec_cfg = importlib.util.spec_from_file_location("BiRefNet_config_runtime", cfg_path)
    mod_cfg = importlib.util.module_from_spec(spec_cfg)
    sys.modules["BiRefNet_config_runtime"] = mod_cfg
    sys.modules["BiRefNet_config"] = mod_cfg
    spec_cfg.loader.exec_module(mod_cfg)

    # 2. Load model code with in-memory relative import patch
    with open(code_path, "r", encoding="utf-8") as f:
        code_str = f.read().replace("from .BiRefNet_config", "from BiRefNet_config")

    mod_biref = types.ModuleType("birefnet_runtime")
    sys.modules["birefnet_runtime"] = mod_biref
    sys.modules["birefnet"] = mod_biref
    exec(code_str, mod_biref.__dict__)

    # 3. Instantiate model & load weights
    config_cls = getattr(mod_cfg, "BiRefNetConfig", None) or getattr(mod_cfg, "Config", None)
    model = mod_biref.BiRefNet(config_cls())
    sd = load_file(weights_path)
    model.load_state_dict(sd)

    dev = torch.device(device)
    use_half = dev.type == "cuda"
    if use_half:
        model.half()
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
    mode: str = "rmbg-2.0",
    threshold: float = 0.50,
    padding_percent: float = 0.10,
    smooth_edges: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smart background removal, centering, and square padding for 3D reconstruction.

    Args:
        image: Input image [B, H, W, C] or [H, W, C] (float32 [0, 1])
        external_mask: Optional external mask tensor/array from any segmenter node
        mode: "rmbg-2.0", "birefnet", "alpha", "auto_threshold", "passthrough"
        threshold: Binarization / cutoff threshold for mask
        padding_percent: Padding margin around centered object
        smooth_edges: Apply bilateral/gaussian edge refinement

    Returns:
        (out_image [1, 512, 512, 3], out_mask [1, 512, 512])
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

    h, w = img_np.shape[:2]
    rgb = img_np[..., :3].copy()

    # 1. Obtain segmentation mask
    if external_mask is not None:
        logger.info("Using connected external mask for background removal.")
        if isinstance(external_mask, torch.Tensor):
            mask_np = external_mask.detach().cpu().float().numpy()
            while mask_np.ndim > 2:
                mask_np = mask_np[0]
        else:
            mask_np = np.asarray(external_mask, dtype=np.float32)
        if mask_np.shape[:2] != (h, w):
            mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.clip(mask_np, 0.0, 1.0)
    elif mode in ("rmbg-2.0", "birefnet", "ai_smart"):
        try:
            mask = run_birefnet_segmentation(rgb)
        except Exception as e:
            logger.warning("RMBG-2.0 failed (%s), falling back to auto-threshold", e)
            mask = None

        if mask is None:
            # Fallback to alpha or threshold
            if img_np.shape[-1] == 4 and (img_np[..., 3] < 0.99).any():
                mask = img_np[..., 3].copy()
            else:
                corners = [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]
                bg_color = np.mean(corners, axis=0)
                diff = np.linalg.norm(rgb - bg_color, axis=-1)
                is_bg = diff < 0.15
                mask = (1.0 - is_bg.astype(np.float32))
    elif mode == "alpha" and img_np.shape[-1] == 4:
        mask = img_np[..., 3].copy()
    elif mode == "auto_threshold":
        corners = [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]
        bg_color = np.mean(corners, axis=0)
        diff = np.linalg.norm(rgb - bg_color, axis=-1)
        is_bg = diff < (1.0 - threshold + 0.05)
        mask = (1.0 - is_bg.astype(np.float32))
    else:  # passthrough
        mask = np.ones((h, w), dtype=np.float32)

    # 2. Refine mask edges
    if smooth_edges and mask is not None:
        mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
        mask_u8 = cv2.medianBlur(mask_u8, 3)
        mask = mask_u8.astype(np.float32) / 255.0

    # 3. Clean transparent background color bleeding (replace background with neutral white/gray)
    clean_rgb = rgb * mask[..., None] + (1.0 - mask[..., None]) * np.array([1.0, 1.0, 1.0], dtype=np.float32)

    # 4. Center and square-pad foreground if mask is non-empty
    fg_pixels = np.where(mask > max(0.1, threshold * 0.5))
    if len(fg_pixels[0]) > 50:
        ymin, ymax = fg_pixels[0].min(), fg_pixels[0].max()
        xmin, xmax = fg_pixels[1].min(), fg_pixels[1].max()
        
        crop_rgb = clean_rgb[ymin:ymax+1, xmin:xmax+1]
        crop_mask = mask[ymin:ymax+1, xmin:xmax+1]
        
        box_h, box_w = crop_rgb.shape[:2]
        max_dim = max(box_h, box_w)
        target_size = int(max_dim / max(1.0 - 2.0 * padding_percent, 0.2))

        canvas_rgb = np.ones((target_size, target_size, 3), dtype=np.float32)
        canvas_mask = np.zeros((target_size, target_size), dtype=np.float32)

        off_y = (target_size - box_h) // 2
        off_x = (target_size - box_w) // 2

        canvas_rgb[off_y:off_y+box_h, off_x:off_x+box_w] = crop_rgb
        canvas_mask[off_y:off_y+box_h, off_x:off_x+box_w] = crop_mask

        # Resize to standard 512x512
        res_rgb = cv2.resize(canvas_rgb, (512, 512), interpolation=cv2.INTER_AREA)
        res_mask = cv2.resize(canvas_mask, (512, 512), interpolation=cv2.INTER_AREA)
    else:
        res_rgb = cv2.resize(clean_rgb, (512, 512), interpolation=cv2.INTER_AREA)
        res_mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_AREA)

    out_img = torch.from_numpy(res_rgb).unsqueeze(0).float()
    out_mask = torch.from_numpy(res_mask).unsqueeze(0).float()
    return out_img, out_mask
