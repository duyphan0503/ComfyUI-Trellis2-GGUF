import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, '/home/dp/AntigravityProjects/ComfyUI-Trellis2-GGUF')

from nodes import (
    Trellis2ModelOptimizer,
    Trellis2ImagePreprocessor,
    Trellis2ImageEncoder,
    Trellis2ShapeGeneration,
    Trellis2TextureGeneration,
    Trellis2TextureProjector,
    Trellis2SkinTextureRefiner,
    Trellis2GLBExport,
)

def test_full_pipeline():
    print("=== Testing Full Modular Pipeline with Transparent RGBA & Texture Auto-Resolution ===")
    
    # 1. Model Optimizer (intentionally test with stage='shape' to verify auto-resolution of stage3 texture model)
    opt = Trellis2ModelOptimizer()
    bundle_dict, summary = opt.optimize_model(
        stage="shape", # test robustness when stage is shape
        quality="fast",
        backend="auto",
        quantization="Q4_K_M",
        precision="bf16",
        resolution="1024",
    )
    print("Bundle created. Summary:", summary[:100], "...")
    
    # 2. Image Preprocessor
    pre = Trellis2ImagePreprocessor()
    test_img = np.zeros((1024, 1024, 3), dtype=np.float32)
    # Circle foreground
    y, x = np.ogrid[:1024, :1024]
    mask_circle = ((x - 512)**2 + (y - 512)**2 <= 400**2).astype(np.float32)
    test_img[mask_circle > 0.5] = [0.85, 0.65, 0.55] # skin color
    
    test_img_t = torch.from_numpy(test_img).unsqueeze(0).float()
    proc_img, proc_mask = pre.preprocess(test_img_t, device="cuda", resolution="original (Source/1024)")
    print(f"Preprocessed image shape: {proc_img.shape} (Channels: {proc_img.shape[-1]}), Mask: {proc_mask.shape}")
    assert proc_img.shape[-1] == 4, "Preprocessed image must be RGBA (4 channels) with transparent background!"
    
    # 3. Image Encoder
    enc = Trellis2ImageEncoder()
    img_feats = enc.encode_image(proc_img, bundle_dict, device="cuda")[0]
    print(f"Image features shape: {img_feats.shape}")
    
    # 4. Shape Generation
    shape_node = Trellis2ShapeGeneration()
    shape_latents, shape_mesh = shape_node.generate(
        bundle=bundle_dict,
        image_features=img_feats,
        steps=2,
        guidance_strength=7.5,
        seed=42,
    )
    print(f"Shape mesh: {shape_mesh.summary()}")
    
    # 5. Texture Generation (should auto-resolve texture flow model even though stage was 'shape'!)
    tex_node = Trellis2TextureGeneration()
    tex_mesh = tex_node.generate(
        bundle=bundle_dict,
        image_features=img_feats,
        shape_latents=shape_latents,
        mesh=shape_mesh,
        steps=2,
        guidance_strength=1.0,
        seed=42,
    )[0]
    print(f"Textured mesh: {tex_mesh.summary()}")
    
    # 6. Texture Projector
    proj_node = Trellis2TextureProjector()
    enh_mesh, albedo, normal, mr = proj_node.enhance_texture(
        mesh=tex_mesh,
        image=proc_img,
        mask=proc_mask,
        atlas_size=1024,
    )
    print(f"Enhanced mesh: {enh_mesh.summary()}")
    
    # 7. Skin Texture Refiner
    skin_node = Trellis2SkinTextureRefiner()
    refined_mesh, ref_albedo, ref_normal, ref_mr = skin_node.refine_skin(
        mesh=enh_mesh,
        image=proc_img,
        mask=proc_mask,
        pore_detail_strength=0.85,
        subsurface_softness=0.40,
        skin_roughness=0.52,
    )
    print(f"Refined skin mesh: {refined_mesh.summary()}")
    
    # 8. GLB Export
    exporter = Trellis2GLBExport()
    glb_path, preview_img = exporter.export(
        mesh=refined_mesh,
        filename_prefix="test_pipeline_output",
        output_dir="scratch",
    )
    print(f"Exported GLB to: {glb_path}")
    assert Path(glb_path).exists() and Path(glb_path).stat().st_size > 1000
    print("=== All Pipeline Verification Tests Successfully Passed! ===")

if __name__ == '__main__':
    test_full_pipeline()
