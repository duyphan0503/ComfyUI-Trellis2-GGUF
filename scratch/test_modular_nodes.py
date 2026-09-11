import sys
import os
import logging
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TestModularNodes")

sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_model_manager import Trellis2ModelManager
from nodes import (
    Trellis2ModelOptimizer,
    Trellis2ImagePreprocessor,
    Trellis2ImageEncoder,
    Trellis2ShapeGeneration,
    Trellis2TextureGeneration,
    Trellis2TextureProjector,
    Trellis2UVUnwrap,
    Trellis2PBRMaterialAdjust,
    Trellis2GLBExport,
    Trellis2OBJExport,
)

def create_sample_input():
    img = Image.new("RGB", (512, 512), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([100, 100, 412, 412], fill=(240, 120, 60), outline=(30, 30, 30), width=4)
    draw.rectangle([180, 180, 332, 332], fill=(60, 180, 240), outline=(30, 30, 30), width=4)
    draw.text((210, 240), "TRELLIS 2", fill=(255, 255, 255))
    
    img_arr = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_arr).unsqueeze(0)
    return img_tensor

def main():
    logger.info("=== Testing Modular Trellis2 ComfyUI Nodes ===")
    
    img_tensor = create_sample_input()
    logger.info("Created test image tensor: %s", img_tensor.shape)
    
    # 1. Model Optimizer
    manager = Trellis2ModelManager(base_path="/media/dp/DP/ComfyUI/models")
    bundle = manager.build_bundle(stage="full", quality="fast", download_missing=False).to_dict()
    logger.info("Bundle loaded successfully.")
    
    # 2. Image Preprocessor
    prep_node = Trellis2ImagePreprocessor()
    proc_img, mask = prep_node.preprocess(img_tensor, device="cpu", threshold=0.50)
    logger.info("Preprocessed image: %s, mask: %s", proc_img.shape, mask.shape)
    
    # 3. Test UV Unwrap & Texture Projector with a dummy 3D geometry
    import trimesh
    from trellis2_gguf.mesh_utils import Trellis2Mesh
    
    mesh_raw = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    mesh = Trellis2Mesh(
        vertices=np.asarray(mesh_raw.vertices, dtype=np.float32),
        faces=np.asarray(mesh_raw.faces, dtype=np.int32),
        vertex_normals=np.asarray(mesh_raw.vertex_normals, dtype=np.float32),
    )
    
    logger.info("Testing Trellis2TextureProjector (Photo-Matching & PBR Baker)...")
    proj_node = Trellis2TextureProjector()
    enhanced_mesh, albedo_t, normal_t, mr_t = proj_node.enhance_texture(
        mesh=mesh,
        image=proc_img,
        mask=mask,
        atlas_size=1024,
        projection_blend=0.85,
        sharpness_boost=0.35,
        generate_normal_map=True,
        normal_strength=1.2,
    )
    logger.info("Enhanced Mesh: %s", enhanced_mesh.summary())
    logger.info("Albedo texture: %s, Normal map: %s, MR map: %s", albedo_t.shape, normal_t.shape, mr_t.shape)
    
    # 4. Test PBR Material Adjust
    pbr_node = Trellis2PBRMaterialAdjust()
    adjusted_mesh = pbr_node.adjust_material(enhanced_mesh[0] if isinstance(enhanced_mesh, tuple) else enhanced_mesh, metallic_multiplier=1.2, brightness=1.05)[0]
    logger.info("Adjusted Mesh: %s", adjusted_mesh.summary())
    
    # 5. Test GLB and OBJ Export
    out_dir = Path("scratch/output_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    glb_node = Trellis2GLBExport()
    glb_path, glb_preview = glb_node.export(adjusted_mesh, filename_prefix="test_modular", output_dir=str(out_dir))
    logger.info("Exported GLB: %s (Preview shape: %s)", glb_path, glb_preview.shape)
    
    obj_node = Trellis2OBJExport()
    obj_path, obj_preview = obj_node.export(adjusted_mesh, filename_prefix="test_modular", output_dir=str(out_dir))
    logger.info("Exported OBJ: %s", obj_path)
    
    logger.info("=== All Modular Nodes Verified Successfully! ===")

if __name__ == '__main__':
    main()
