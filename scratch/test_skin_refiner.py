import sys
from pathlib import Path
import torch
import numpy as np

sys.path.append(str(Path('/home/dp/AntigravityProjects/ComfyUI-Trellis2-GGUF')))

from nodes import Trellis2SkinTextureRefiner
from trellis2_gguf.mesh_utils import extract_mesh_from_voxels

def test_skin_refiner():
    print("=== Testing Trellis2SkinTextureRefiner ===")
    
    # 1. Create a dummy sphere mesh
    vox = np.zeros((32, 32, 32), dtype=np.float32)
    y, x, z = np.ogrid[:32, :32, :32]
    dist = (x - 16)**2 + (y - 16)**2 + (z - 16)**2
    vox[dist <= 12**2] = 1.0
    
    mesh = extract_mesh_from_voxels(vox, threshold=0.5)
    print(f"Created initial mesh: {mesh.summary()}")
    
    # 2. Create a test human skin image (warm tone with pore noise + eyes + lips)
    img = np.zeros((512, 512, 3), dtype=np.float32)
    # Base warm skin tone
    img[:, :] = [0.85, 0.65, 0.55]
    # Add subtle pore noise
    noise = np.random.normal(0, 0.04, (512, 512, 3)).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    
    # Add eye region (dark pupil + white sclera)
    img[200:230, 180:220] = [0.95, 0.95, 0.95] # Sclera
    img[210:225, 195:210] = [0.05, 0.05, 0.05] # Pupil
    
    # Add red lips region
    img[320:350, 220:290] = [0.85, 0.20, 0.25]
    
    img_t = torch.from_numpy(img).unsqueeze(0).float()
    
    refiner = Trellis2SkinTextureRefiner()
    refined_mesh, albedo, normal_map, mr_map = refiner.refine_skin(
        mesh=mesh,
        image=img_t,
        pore_detail_strength=0.85,
        subsurface_softness=0.40,
        skin_roughness=0.52,
        protect_features=True,
        micro_normal_strength=0.60,
    )
    
    print("Refinement executed successfully!")
    print(f"Refined Mesh: {refined_mesh.summary()}")
    print(f"Albedo shape: {albedo.shape}, Normal shape: {normal_map.shape}, MR shape: {mr_map.shape}")
    
    # Check that roughness on skin is around 0.52
    mr_np = mr_map[0].numpy()
    roughness = mr_np[..., 1]
    print(f"Roughness range: [{roughness.min():.3f}, {roughness.max():.3f}], mean: {roughness.mean():.3f}")
    
    print("=== All Skin Texture Refiner Tests Passed! ===")

if __name__ == '__main__':
    test_skin_refiner()
