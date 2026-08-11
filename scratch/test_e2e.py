import sys
import os
import logging
import time
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TestE2E")

# Add current folder to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_model_manager import Trellis2ModelManager
from trellis2_gguf.vision_encoder import DINOv3Encoder
from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline
from trellis2_gguf.memory_manager import auto_device, clear_gpu_cache

def create_dummy_image() -> Image.Image:
    # Create a 512x512 dummy image with a bright colored shape on a black/white background
    img = Image.new("RGB", (512, 512), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    # Draw a colorful toy/object in the center
    draw.ellipse([128, 128, 384, 384], fill=(255, 100, 100), outline=(50, 50, 50), width=4)
    draw.rectangle([192, 192, 320, 320], fill=(100, 255, 100), outline=(50, 50, 50), width=4)
    # Save the dummy image to a jpg file per rule
    img.save("scratch/test_input.jpg", "JPEG")
    logger.info("Saved test dummy image to scratch/test_input.jpg")
    return img

def main():
    logger.info("=== Starting Trellis2-GGUF End-to-End Test ===")
    
    # 1. Create dummy image
    img = create_dummy_image()
    
    # 2. Setup Model Manager & get bundle (using "fast" quality / Q4_K_M GGUF models)
    comfy_models_dir = "/media/dp/DP/ComfyUI/models"
    manager = Trellis2ModelManager(base_path=comfy_models_dir)
    
    logger.info("Building model bundle (fast quality preset)...")
    bundle = manager.build_bundle(
        stage="full",
        quality="fast",      # Uses Q4_K_M GGUF flow models + fast 512px resolution
        backend="gguf",
        quantization="Q4_K_M",
        precision="fp8",
        resolution="512",
        download_missing=False  # Do not download, we expect them to be already present
    )
    
    logger.info("Bundle configured successfully!")
    logger.info(bundle.summary())
    
    # 3. Determine device
    # Let's try CPU first or CUDA if available. Let's force CPU or CUDA based on availability.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Target execution device: {device}")
    
    # 4. Encode Image
    logger.info("Loading DINOv3 vision encoder...")
    vision_path = bundle.shared_assets.get("vision_encoder")
    if not vision_path or not Path(vision_path).exists():
        logger.error(f"DINOv3 vision encoder not found at: {vision_path}")
        sys.exit(1)
        
    encoder = DINOv3Encoder(vision_path, device=device)
    
    # Convert PIL Image to tensor [C, H, W] in float32 [0, 1]
    img_arr = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).to(device)
    
    logger.info("Encoding image...")
    t0 = time.time()
    image_features = encoder.encode(img_tensor) # [1, 196, 1024]
    elapsed = time.time() - t0
    logger.info(f"Image encoded successfully in {elapsed:.2f}s! Features shape: {image_features.shape}")
    
    # Unload vision encoder to save VRAM
    encoder.unload()
    del encoder
    clear_gpu_cache()
    
    # 5. Build and run pipeline
    pipeline = Trellis2Pipeline.from_bundle(bundle.to_dict())
    
    # Run Stage 1: Sparse Structure Generation
    logger.info("Running Stage 1: Sparse Structure Generation...")
    t0 = time.time()
    sparse_structure = pipeline.run_sparse_structure(
        image_features=image_features.cpu(),
        seed=42,
        steps=12,
        guidance_strength=7.5
    )
    logger.info(f"Stage 1 finished in {time.time() - t0:.2f}s! Sparse grid shape: {sparse_structure.shape}")
    
    # Run Stage 2: Shape Generation
    logger.info("Running Stage 2: Shape Generation...")
    t0 = time.time()
    shape_latents, mesh = pipeline.run_shape_generation(
        image_features=image_features.cpu(),
        sparse_structure=sparse_structure,
        seed=42,
        steps=12,
        guidance_strength=7.5
    )
    logger.info(f"Stage 2 finished in {time.time() - t0:.2f}s! Mesh vertices: {mesh.num_vertices}, faces: {mesh.num_faces}")
    
    # Run Stage 3: Texture Generation
    logger.info("Running Stage 3: Texture Generation...")
    t0 = time.time()
    textured_mesh = pipeline.run_texture_generation(
        image_features=image_features.cpu(),
        shape_latents=shape_latents,
        mesh=mesh,
        seed=42,
        steps=12,
        guidance_strength=1.0
    )
    logger.info(f"Stage 3 finished in {time.time() - t0:.2f}s! Textured: {textured_mesh.has_texture}")
    
    # 6. Export GLB
    output_dir = Path("scratch/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "test_output.glb"
    
    logger.info(f"Exporting final 3D model to {glb_path}...")
    pipeline.export_glb(textured_mesh, glb_path)
    
    logger.info("=== E2E Inference Test Completed Successfully! ===")
    logger.info(f"GLB file created at: {glb_path.resolve()}")
    logger.info(f"File size: {glb_path.stat().st_size / (1024 * 1024):.2f} MB")

if __name__ == "__main__":
    main()
