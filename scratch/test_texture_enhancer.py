import time
import numpy as np
import cv2
import trimesh
import torch
from PIL import Image

def test_texture_pipeline():
    print("=== Testing Texture Projector & Baker Engine ===")
    
    # 1. Create a 3D mesh (cylinder / sphere)
    mesh_raw = trimesh.creation.cylinder(radius=0.5, height=1.0, sections=32)
    # Center & normalize
    verts = np.asarray(mesh_raw.vertices, dtype=np.float32)
    verts = verts - (verts.max(0) + verts.min(0)) * 0.5
    scale = float(np.max(np.abs(verts)))
    if scale > 0:
        verts = verts / scale
    faces = np.asarray(mesh_raw.faces, dtype=np.int32)
    normals = np.asarray(mesh_raw.vertex_normals, dtype=np.float32)
    
    print(f"Created mesh: {len(verts)} vertices, {len(faces)} faces")
    
    # 2. Create a test 512x512 input image with rich high-frequency details (text + patterns)
    img_h, img_w = 512, 512
    img = np.full((img_h, img_w, 3), 240, dtype=np.uint8)
    cv2.circle(img, (256, 256), 180, (50, 180, 240), -1)
    cv2.rectangle(img, (160, 160), (352, 352), (240, 80, 50), -1)
    cv2.putText(img, "TRELLIS 2", (180, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(img, "ULTRA HD", (190, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # 3. Test UV unwrapping (Smart Chart Projection)
    # Chart classification by dominant normal axis
    abs_n = np.abs(normals)
    dominant_axis = np.argmax(abs_n, axis=1) # 0: X, 1: Y, 2: Z
    sign = np.sign(normals[np.arange(len(normals)), dominant_axis])
    chart_id = dominant_axis * 2 + (sign < 0).astype(int) # 0..5
    
    # Pack 6 charts into 3x2 grid in UV space
    cols, rows = 3, 2
    cell_w, cell_h = 1.0 / cols, 1.0 / rows
    pad = 0.02
    
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    for c in range(6):
        mask = (chart_id == c)
        if not np.any(mask):
            continue
        c_verts = verts[mask]
        axis = c // 2
        if axis == 0: # X plane -> project (Z, Y)
            pu, pv = c_verts[:, 2], c_verts[:, 1]
        elif axis == 1: # Y plane -> project (X, Z)
            pu, pv = c_verts[:, 0], c_verts[:, 2]
        else: # Z plane -> project (X, Y)
            pu, pv = c_verts[:, 0], c_verts[:, 1]
            
        range_u = float(pu.max() - pu.min())
        range_v = float(pv.max() - pv.min())
        pu = (pu - pu.min()) / max(range_u, 1e-5)
        pv = (pv - pv.min()) / max(range_v, 1e-5)
        
        col_idx = c % cols
        row_idx = c // cols
        
        uvs[mask, 0] = col_idx * cell_w + pad * cell_w + pu * (cell_w * (1.0 - 2 * pad))
        uvs[mask, 1] = row_idx * cell_h + pad * cell_h + pv * (cell_h * (1.0 - 2 * pad))
        
    print(f"Generated UVs: shape={uvs.shape}, min={uvs.min(0)}, max={uvs.max(0)}")
    
    # 4. Test High-Res Camera Projection from Input Image
    atlas_size = 1024
    base_color = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    
    # Triangle-based fast rasterization in UV space
    t0 = time.time()
    for face in faces:
        v_indices = face
        f_uv = (uvs[v_indices] * (atlas_size - 1)).astype(np.int32)
        f_verts = verts[v_indices]
        f_norms = normals[v_indices]
        
        avg_nz = f_norms[:, 2].mean()
        
        # Sample color for the 3 vertices from input image
        # Screen coords: map verts[:, 0] (X) to image X, verts[:, 1] (Y) to image Y
        sx = np.clip(((f_verts[:, 0] + 1.0) * 0.5 * (img_w - 1)).astype(int), 0, img_w - 1)
        sy = np.clip(((1.0 - (f_verts[:, 1] + 1.0) * 0.5) * (img_h - 1)).astype(int), 0, img_h - 1)
        
        c0 = img[sy[0], sx[0]]
        c1 = img[sy[1], sx[1]]
        c2 = img[sy[2], sx[2]]
        avg_c = ((c0.astype(float) + c1.astype(float) + c2.astype(float)) / 3.0).astype(np.uint8)
        
        if avg_nz < 0:
            avg_c = (avg_c.astype(float) * 0.5 + 40).astype(np.uint8)
            
        pts = f_uv.reshape((-1, 1, 2))
        cv2.fillPoly(base_color, [pts], avg_c.tolist())
        
    elapsed = time.time() - t0
    print(f"Rasterized {len(faces)} faces into {atlas_size}x{atlas_size} UV map in {elapsed*1000:.1f}ms")
    
    # Dilation for edge bleed
    kernel = np.ones((5, 5), np.uint8)
    mask = (base_color.sum(axis=-1) > 0).astype(np.uint8)
    dilated = cv2.dilate(base_color, kernel, iterations=2)
    base_color[mask == 0] = dilated[mask == 0]
    
    # Normal map from input image gradients (Sobel)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    
    scale_norm = 0.05
    norm_x = -grad_x * scale_norm
    norm_y = -grad_y * scale_norm
    norm_z = np.ones_like(norm_x)
    norm_len = np.sqrt(norm_x**2 + norm_y**2 + norm_z**2) + 1e-6
    normal_map = np.stack([
        ((norm_x / norm_len + 1.0) * 0.5 * 255).astype(np.uint8),
        ((norm_y / norm_len + 1.0) * 0.5 * 255).astype(np.uint8),
        ((norm_z / norm_len + 1.0) * 0.5 * 255).astype(np.uint8),
    ], axis=-1)
    
    normal_map_resized = cv2.resize(normal_map, (atlas_size, atlas_size), interpolation=cv2.INTER_LINEAR)
    print(f"Generated Normal Map: {normal_map_resized.shape}")
    print("=== Test Completed Successfully! ===")

if __name__ == '__main__':
    test_texture_pipeline()
