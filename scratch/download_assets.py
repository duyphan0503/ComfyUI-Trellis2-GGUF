import sys
import os
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DownloadAssets")

# Add current folder to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_model_manager import Trellis2ModelManager

def main():
    # We want to place models under ComfyUI's standard models path
    comfy_models_dir = "/media/dp/DP/ComfyUI/models"
    logger.info(f"Using ComfyUI models directory: {comfy_models_dir}")
    
    manager = Trellis2ModelManager(base_path=comfy_models_dir)
    logger.info(f"Cache dir is: {manager.cache_dir}")
    
    # List of all shared assets we need to download
    shared_assets = [
        "pipeline.json",
        "texturing_pipeline.json",
        "Vision/preprocessor_config.json",
        "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors",
        "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors",
        "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors",
        "encoders/shape_enc_next_dc_f16c32_fp16.safetensors",
        "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors",
        "encoders/tex_enc_next_dc_f16c32_fp16.safetensors",
    ]
    
    logger.info("Starting download of Trellis2 shared assets...")
    for asset in shared_assets:
        local_path = manager.resolve_local_path(asset)
        logger.info(f"Checking {asset} -> {local_path}")
        try:
            path = manager.ensure_asset(asset, download_missing=True)
            logger.info(f"Asset ready: {path}")
        except Exception as e:
            logger.error(f"Failed to download/verify {asset}: {e}")
            sys.exit(1)

    logger.info("All shared assets are successfully downloaded and verified!")

if __name__ == "__main__":
    main()
