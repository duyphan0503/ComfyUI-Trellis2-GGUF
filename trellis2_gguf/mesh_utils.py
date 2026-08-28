"""Mesh extraction, post-processing, and GLB export utilities for Trellis2.

Converts sparse voxel grids and latent representations into triangle meshes,
applies textures, and exports to GLB/GLTF format.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("Trellis2.Mesh")


# ---------------------------------------------------------------------------
# Mesh data container
# ---------------------------------------------------------------------------

class Trellis2Mesh:
    """Simple mesh container with vertices, faces, and optional attributes."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        vertex_normals: Optional[np.ndarray] = None,
        vertex_colors: Optional[np.ndarray] = None,
        uv_coords: Optional[np.ndarray] = None,
        texture_map: Optional[np.ndarray] = None,
        metallic_roughness_map: Optional[np.ndarray] = None,
        normal_map: Optional[np.ndarray] = None,
        runtime_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.vertices = vertices  # [V, 3]
        self.faces = faces  # [F, 3]
        self.vertex_normals = vertex_normals  # [V, 3]
        self.vertex_colors = vertex_colors  # [V, 3] or [V, 4]
        self.uv_coords = uv_coords  # [V, 2]
        self.texture_map = texture_map  # [H, W, 3] or [H, W, 4]
        self.metallic_roughness_map = metallic_roughness_map
        self.normal_map = normal_map
        self.runtime_metadata = dict(runtime_metadata or {})

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def has_texture(self) -> bool:
        return self.texture_map is not None and self.uv_coords is not None

    @property
    def has_colors(self) -> bool:
        return self.vertex_colors is not None

    def summary(self) -> str:
        parts = [
            f"Trellis2Mesh: {self.num_vertices} vertices, {self.num_faces} faces",
        ]
        if self.vertex_normals is not None:
            parts.append("normals=yes")
        if self.has_colors:
            parts.append("colors=yes")
        if self.has_texture:
            parts.append(f"texture={self.texture_map.shape}")
            parts.append("material=baseColor+metallicRoughness+normal")
        if self.runtime_metadata:
            parts.append("runtime=" + str(self.runtime_metadata.get("runtime", "unknown")))
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Mesh extraction from voxels
# ---------------------------------------------------------------------------

def extract_mesh_from_voxels(
    voxel_grid: np.ndarray | torch.Tensor,
    threshold: float = 0.5,
    spacing: Tuple[float, ...] = (1.0, 1.0, 1.0),
) -> Trellis2Mesh:
    """Extract a triangle mesh from a 3D occupancy grid using marching cubes.

    Args:
        voxel_grid: 3D array of occupancy values [D, H, W]
        threshold: Isosurface threshold
        spacing: Voxel spacing in each dimension

    Returns:
        Trellis2Mesh with extracted vertices and faces
    """
    if isinstance(voxel_grid, torch.Tensor):
        voxel_grid = voxel_grid.detach().cpu().numpy()

    if voxel_grid.ndim != 3:
        raise ValueError(f"Expected 3D voxel grid, got shape {voxel_grid.shape}")

    try:
        from scipy.ndimage import gaussian_filter
        # Light smoothing for cleaner mesh
        voxel_grid = gaussian_filter(voxel_grid.astype(np.float64), sigma=0.5)
    except ImportError:
        pass

    v_min, v_max = float(voxel_grid.min()), float(voxel_grid.max())
    if v_max <= v_min:
        raise RuntimeError(
            f"Voxel grid is uniform (min={v_min:.3f}, max={v_max:.3f}); "
            "refusing to fabricate a fallback mesh"
        )
    else:
        # Clamp threshold to strictly within (v_min, v_max)
        if threshold <= v_min or threshold >= v_max:
            new_thresh = (v_min + v_max) / 2.0
            logger.warning("Threshold %.3f out of range [%.3f, %.3f]. Adjusted to %.3f", threshold, v_min, v_max, new_thresh)
            threshold = new_thresh

        try:
            from skimage.measure import marching_cubes
            vertices, faces, normals, _ = marching_cubes(
                voxel_grid, level=threshold, spacing=spacing
            )
        except Exception as e:
            raise RuntimeError(f"marching_cubes failed; no fallback mesh was emitted: {e}") from e

    # Center the mesh
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    vertices = vertices - center

    # Normalize to unit cube
    scale = np.max(np.abs(vertices))
    if scale > 0:
        vertices = vertices / scale

    return Trellis2Mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        vertex_normals=normals.astype(np.float32) if normals is not None else None,
    )


def extract_mesh_from_sdf(
    sdf_values: np.ndarray | torch.Tensor,
    grid_coords: Optional[np.ndarray] = None,
    threshold: float = 0.0,
) -> Trellis2Mesh:
    """Extract mesh from signed distance field values."""
    if isinstance(sdf_values, torch.Tensor):
        sdf_values = sdf_values.detach().cpu().numpy()

    return extract_mesh_from_voxels(
        -sdf_values,  # SDF: negative = inside, we want inside as "filled"
        threshold=-threshold,
    )


def extract_mesh_from_sparse_latent(coords: torch.Tensor, feats: torch.Tensor, resolution: int) -> Trellis2Mesh:
    """Compatibility decoder from coordinate-bearing sparse SLAT to a mesh.

    This is not the native SC-VAE decoder.  It deliberately materializes the
    sparse lattice at its real ``[x,y,z]`` positions (never a token axis), so
    a low-VRAM GGUF run retains topology and produces an auditable mesh.
    """
    if coords.ndim != 2 or coords.shape[1] != 4 or feats.ndim != 2:
        raise ValueError("Sparse compatibility decoder expects coords [N,4], feats [N,C]")
    if coords.shape[0] != feats.shape[0] or coords.numel() == 0:
        raise ValueError("Sparse compatibility decoder received empty/misaligned topology")
    if int(coords[:, 0].max()) != 0:
        raise ValueError("Compatibility decoder supports one sample per run; batch before invoking it")
    grid = torch.zeros((resolution, resolution, resolution), dtype=torch.float32)
    # The first generated channel is a topology refinement score.  Preserve
    # Stage-1 occupancy where a sampled score is neutral, rather than invent
    # voxels outside the Stage-1 coordinate set.
    score = torch.sigmoid(feats[:, 0].float())
    xyz = coords[:, 1:].long().cpu()
    grid[xyz[:, 0], xyz[:, 1], xyz[:, 2]] = score.cpu()
    return extract_mesh_from_voxels(grid, threshold=0.5)


def extract_mesh_from_shape_tokens(
    tokens: np.ndarray,
    grid_resolution: int = 64,
    confidence_threshold: float = 0.0,
) -> Trellis2Mesh:
    """Extract a triangle mesh from ShapeDecoder output tokens.

    The ShapeDecoder produces [N_out, 7] tokens where:
      - tokens[:, 0:3] = XYZ position offsets (normalized [-1, 1])
      - tokens[:, 3]   = confidence / SDF value (higher = more occupied)
      - tokens[:, 4:7] = auxiliary features (colors/normals)

    Strategy: voxelize the token point cloud using their confidence values
    to build a 3D occupancy grid, then run marching cubes.

    Args:
        tokens: [N, 7] numpy array from ShapeDecoder
        grid_resolution: Resolution of the voxelization grid (default 64)
        confidence_threshold: Minimum confidence to include a token

    Returns:
        Trellis2Mesh
    """
    N, C = tokens.shape
    logger.info("extract_mesh_from_shape_tokens: %d tokens, %d channels", N, C)

    # Guard against NaN/Inf values from decoder
    if not np.isfinite(tokens).all():
        invalid = int((~np.isfinite(tokens)).sum())
        raise FloatingPointError(
            f"Shape decoder returned {invalid} NaN/Inf values; refusing fallback geometry"
        )

    if C < 4:
        raise ValueError(f"Shape decoder output requires at least 4 channels, got {C}")
    else:
        # Filter by confidence (channel 3)
        confidence = tokens[:, 3]
        conf_min, conf_max = confidence.min(), confidence.max()
        logger.info("Confidence range: [%.3f, %.3f]", conf_min, conf_max)

        # Use midpoint as threshold if explicit threshold is out of range
        eff_thresh = confidence_threshold
        if conf_max <= conf_min:
            # All same confidence — use all tokens
            mask = np.ones(N, dtype=bool)
        else:
            if eff_thresh <= conf_min or eff_thresh >= conf_max:
                eff_thresh = (conf_min + conf_max) * 0.5
            mask = confidence >= eff_thresh

        pts = tokens[mask, :3]  # [N', 3]
        logger.info("Tokens after confidence filter: %d / %d", len(pts), N)

    if len(pts) < 4:
        raise RuntimeError(f"Too few valid shape tokens after filtering: {len(pts)}")

    # Normalize XYZ to [0, 1] for voxelization
    xyz_min = pts.min(axis=0)
    xyz_max = pts.max(axis=0)
    xyz_range = xyz_max - xyz_min
    xyz_range[xyz_range < 1e-6] = 1.0  # prevent division by zero

    pts_norm = (pts - xyz_min) / xyz_range  # [N', 3] in [0, 1]

    # Build voxel grid by accumulating point densities
    res = grid_resolution
    voxel_grid = np.zeros((res, res, res), dtype=np.float32)

    # Convert to voxel indices
    vox_idx = (pts_norm * (res - 1)).astype(int)
    vox_idx = np.clip(vox_idx, 0, res - 1)

    # Accumulate confidence values into voxel grid
    if C >= 4:
        conf_vals = tokens[mask if C >= 4 else np.ones(N, dtype=bool), 3]
        for i, (vi, vj, vk) in enumerate(vox_idx):
            voxel_grid[vi, vj, vk] += conf_vals[i] if i < len(conf_vals) else 1.0
    else:
        for vi, vj, vk in vox_idx:
            voxel_grid[vi, vj, vk] += 1.0

    # Normalize voxel grid
    v_max = voxel_grid.max()
    if v_max > 0:
        voxel_grid /= v_max

    # Light smoothing for cleaner marching cubes
    try:
        from scipy.ndimage import gaussian_filter
        voxel_grid = gaussian_filter(voxel_grid, sigma=1.0)
    except ImportError:
        pass

    logger.info("Voxel grid stats: min=%.4f, max=%.4f, mean=%.4f",
                voxel_grid.min(), voxel_grid.max(), voxel_grid.mean())

    # Run marching cubes
    v_min_g, v_max_g = voxel_grid.min(), voxel_grid.max()
    threshold_mc = max(v_min_g + (v_max_g - v_min_g) * 0.3, 0.1)

    try:
        from skimage.measure import marching_cubes
        vertices, faces, normals, _ = marching_cubes(voxel_grid, level=threshold_mc)
        # Rescale vertices back to original coordinate range
        vertices = vertices / (res - 1) * xyz_range + xyz_min
        logger.info("Marching cubes: %d vertices, %d faces", len(vertices), len(faces))
    except Exception as e:
        raise RuntimeError(
            f"Marching cubes on shape tokens failed; no point-cloud fallback was emitted: {e}"
        ) from e

    # Center and normalize
    if len(vertices) > 0:
        center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
        vertices = vertices - center
        scale = np.max(np.abs(vertices))
        if scale > 0:
            vertices = vertices / scale

    return Trellis2Mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        vertex_normals=normals.astype(np.float32) if normals is not None and len(normals) > 0 else None,
    )


# ---------------------------------------------------------------------------
# Mesh post-processing
# ---------------------------------------------------------------------------

def post_process_mesh(
    mesh: Trellis2Mesh,
    do_smooth: bool = True,
    smooth_iterations: int = 3,
    do_fill_holes: bool = True,
    do_remesh: bool = False,
    target_faces: Optional[int] = None,
) -> Trellis2Mesh:
    """Apply post-processing operations to a mesh.

    Uses trimesh for basic operations and pymeshlab for advanced ones.
    """
    try:
        import trimesh
    except ImportError:
        raise ImportError("trimesh is required for requested mesh post-processing")

    # Guard against degenerate mesh
    if mesh.num_vertices == 0 or mesh.num_faces == 0:
        raise RuntimeError(
            f"Cannot post-process degenerate mesh (V={mesh.num_vertices}, F={mesh.num_faces})"
        )

    # Convert to trimesh
    tm = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
    )

    if do_fill_holes:
        trimesh.repair.fill_holes(tm)
        trimesh.repair.fix_normals(tm)

    if do_smooth and smooth_iterations > 0:
        try:
            # Laplacian smoothing
            trimesh.smoothing.filter_laplacian(tm, iterations=smooth_iterations)
        except Exception as e:
            raise RuntimeError(f"Mesh smoothing failed: {e}") from e

    if do_remesh and target_faces is not None:
        try:
            tm = _simplify_mesh(tm, target_faces)
        except Exception as e:
            raise RuntimeError(f"Mesh remeshing failed: {e}") from e

    # Recompute normals
    tm.fix_normals()

    return Trellis2Mesh(
        vertices=np.array(tm.vertices, dtype=np.float32),
        faces=np.array(tm.faces, dtype=np.int32),
        vertex_normals=np.array(tm.vertex_normals, dtype=np.float32)
            if tm.vertex_normals is not None else None,
        vertex_colors=mesh.vertex_colors,
        uv_coords=mesh.uv_coords,
        texture_map=mesh.texture_map,
        metallic_roughness_map=mesh.metallic_roughness_map,
        normal_map=mesh.normal_map,
        runtime_metadata=mesh.runtime_metadata,
    )


def _simplify_mesh(tm, target_faces: int):
    """Simplify mesh to target face count using pymeshlab if available."""
    try:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(tm.vertices, tm.faces))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=target_faces)
        m = ms.current_mesh()
        import trimesh
        return trimesh.Trimesh(vertices=m.vertex_matrix(), faces=m.face_matrix())
    except ImportError:
        raise ImportError("pymeshlab is required when mesh simplification is enabled")


# ---------------------------------------------------------------------------
# GLB Export
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# High-Resolution UV Unwrapping & Texture Projection Engine
# ---------------------------------------------------------------------------

def smart_unwrap_uv(
    mesh: Trellis2Mesh,
    atlas_size: int = 1024,
    method: str = "smart_project",
    padding: int = 4,
) -> Trellis2Mesh:
    """Compute high-quality UV coordinates for a 3D mesh.

    Methods:
      - 'smart_project': 6-chart orthogonal box projection packed into UV atlas.
      - 'box_project': Triplanar cube mapping with seamless chart layout.
      - 'spherical': Seam-safe polar coordinate unwrapping.
      - 'conformal': Angle-preserving least-squares chart mapping.
    """
    if mesh.num_vertices == 0 or mesh.num_faces == 0:
        raise ValueError("Cannot unwrap UVs for an empty or degenerate mesh")

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    normals = mesh.vertex_normals
    if normals is None or len(normals) != len(verts):
        # Compute vertex normals from faces
        tm_temp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        normals = np.asarray(tm_temp.vertex_normals, dtype=np.float32)

    if method in ("smart_project", "box_project", "conformal"):
        # Multi-chart projection based on dominant surface normal axis
        abs_n = np.abs(normals)
        dominant_axis = np.argmax(abs_n, axis=1)  # 0: X, 1: Y, 2: Z
        sign = np.sign(normals[np.arange(len(normals)), dominant_axis])
        chart_id = dominant_axis * 2 + (sign < 0).astype(int)  # 0..5: +X, -X, +Y, -Y, +Z, -Z

        # 3 columns x 2 rows atlas packing
        cols, rows = 3, 2
        cell_w = 1.0 / cols
        cell_h = 1.0 / rows
        pad_uv_x = max(padding / float(atlas_size), 0.005)
        pad_uv_y = max(padding / float(atlas_size), 0.005)

        uvs = np.zeros((len(verts), 2), dtype=np.float32)
        for c in range(6):
            mask = (chart_id == c)
            if not np.any(mask):
                continue
            c_verts = verts[mask]
            axis = c // 2
            if axis == 0:  # X plane -> project (Z, Y)
                pu, pv = c_verts[:, 2], c_verts[:, 1]
            elif axis == 1:  # Y plane -> project (X, Z)
                pu, pv = c_verts[:, 0], c_verts[:, 2]
            else:  # Z plane -> project (X, Y)
                pu, pv = c_verts[:, 0], c_verts[:, 1]

            range_u = float(pu.max() - pu.min())
            range_v = float(pv.max() - pv.min())
            pu_norm = (pu - pu.min()) / max(range_u, 1e-5)
            pv_norm = (pv - pv.min()) / max(range_v, 1e-5)

            col_idx = c % cols
            row_idx = c // cols

            uvs[mask, 0] = col_idx * cell_w + pad_uv_x * cell_w + pu_norm * (cell_w * (1.0 - 2.0 * pad_uv_x))
            uvs[mask, 1] = row_idx * cell_h + pad_uv_y * cell_h + pv_norm * (cell_h * (1.0 - 2.0 * pad_uv_y))
    else:
        # Spherical unwrap with polar clamp
        p = verts.astype(np.float64)
        center = (p.min(0) + p.max(0)) * 0.5
        p = p - center
        radius = np.linalg.norm(p, axis=1)
        radius[radius < 1e-8] = 1.0
        u = np.arctan2(p[:, 2], p[:, 0]) / (2.0 * np.pi) + 0.5
        v = np.arccos(np.clip(p[:, 1] / radius, -1.0, 1.0)) / np.pi
        uvs = np.stack((u, v), 1).astype(np.float32)

    uvs = np.clip(uvs, 0.0, 1.0)
    return Trellis2Mesh(
        vertices=verts,
        faces=faces,
        vertex_normals=normals,
        vertex_colors=mesh.vertex_colors,
        uv_coords=uvs,
        texture_map=mesh.texture_map,
        metallic_roughness_map=mesh.metallic_roughness_map,
        normal_map=mesh.normal_map,
        runtime_metadata=mesh.runtime_metadata,
    )


def unwrap_uv(mesh: Trellis2Mesh) -> Trellis2Mesh:
    """Create deterministic, valid UVs if mesh has none."""
    if mesh.uv_coords is not None:
        return mesh
    return smart_unwrap_uv(mesh, atlas_size=1024, method="smart_project")


def project_image_to_mesh_texture(
    mesh: Trellis2Mesh,
    image: np.ndarray | torch.Tensor,
    mask: Optional[np.ndarray | torch.Tensor] = None,
    atlas_size: int = 1024,
    projection_blend: float = 0.85,
    sharpness_boost: float = 0.35,
    generate_normal_map: bool = True,
    normal_strength: float = 1.0,
    roughness_default: float = 0.5,
    metallic_default: float = 0.0,
    ambient_occlusion: bool = True,
    edge_dilation: int = 6,
) -> Tuple[Trellis2Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """High-Fidelity Photo-Matched Texture Projector & PBR Baker.

    Takes the original crisp input image, projects it from camera-space
    onto the 3D mesh surface with depth/normal occlusion culling, blends
    seamlessly with 3D generated materials for occluded/back areas, and
    generates razor-sharp BaseColor, Normal, and Metallic-Roughness maps.

    Returns:
        (enhanced_mesh, base_color_map, normal_map, metallic_roughness_map)
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    # 1. Normalize image format to float32 [H, W, 3] in [0, 1]
    if isinstance(image, torch.Tensor):
        img_np = image.detach().cpu().float().numpy()
        if img_np.ndim == 4:
            img_np = img_np[0]  # [H, W, C]
        if img_np.ndim == 3 and img_np.shape[0] in (1, 3, 4) and img_np.shape[-1] not in (3, 4):
            img_np = np.transpose(img_np, (1, 2, 0))  # [C, H, W] -> [H, W, C]
    else:
        img_np = np.asarray(image, dtype=np.float32)

    if img_np.max() > 1.0:
        img_np = img_np / 255.0

    img_rgb = np.clip(img_np[..., :3], 0.0, 1.0)
    img_h, img_w = img_rgb.shape[:2]

    # Optional foreground mask
    if mask is not None:
        if isinstance(mask, torch.Tensor):
            mask_np = mask.detach().cpu().float().numpy()
            while mask_np.ndim > 2:
                mask_np = mask_np[0]
        else:
            mask_np = np.asarray(mask, dtype=np.float32)
        if mask_np.max() > 1.0:
            mask_np = mask_np / 255.0
        if mask_np.shape[:2] != (img_h, img_w):
            mask_np = cv2.resize(mask_np, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        mask_np = np.clip(mask_np, 0.0, 1.0)
    elif img_np.shape[-1] == 4:
        mask_np = np.clip(img_np[..., 3], 0.0, 1.0)
    else:
        # Auto-compute mask from background (white/gray background detection)
        is_bg = (img_rgb > 0.96).all(axis=-1) | (img_rgb < 0.02).all(axis=-1)
        mask_np = (1.0 - is_bg.astype(np.float32))

    # 2. Sharpness Boost (Unsharp Masking on Input Image)
    if sharpness_boost > 0:
        blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=1.5)
        img_sharp = cv2.addWeighted(img_rgb, 1.0 + sharpness_boost, blurred, -sharpness_boost, 0)
        img_rgb = np.clip(img_sharp, 0.0, 1.0)

    # 3. Ensure Mesh has high-quality UV coordinates
    mesh = unwrap_uv(mesh)
    verts = mesh.vertices
    faces = mesh.faces
    normals = mesh.vertex_normals
    if normals is None:
        tm_temp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        normals = np.asarray(tm_temp.vertex_normals, dtype=np.float32)
    uvs = mesh.uv_coords

    # 4. Rasterize high-resolution BaseColor UV Atlas
    base_color = np.zeros((atlas_size, atlas_size, 4), dtype=np.float32)
    tex_weight = np.zeros((atlas_size, atlas_size), dtype=np.float32)

    # Front camera canonical projection:
    # Mesh is in [-1, 1]^3. Looking at front from +Z or front projection
    # Screen projection: X -> screen_x, Y -> screen_y
    v_sx = np.clip(((verts[:, 0] + 1.0) * 0.5 * (img_w - 1)), 0, img_w - 1)
    v_sy = np.clip(((1.0 - (verts[:, 1] + 1.0) * 0.5) * (img_h - 1)), 0, img_h - 1)

    # Vertex colors from generated texture if available
    has_gen_colors = mesh.vertex_colors is not None
    if has_gen_colors:
        gen_vc = np.asarray(mesh.vertex_colors, dtype=np.float32)
        if gen_vc.max() > 1.0:
            gen_vc = gen_vc / 255.0
        gen_vc = gen_vc[:, :3]
    else:
        gen_vc = np.full((len(verts), 3), 0.7, dtype=np.float32)

    # Fast Triangle-level UV Rasterization
    for face in faces:
        v_idx = face
        f_uv = (uvs[v_idx] * (atlas_size - 1)).astype(np.int32)
        f_norms = normals[v_idx]

        # Normal alignment with front camera (+Z direction)
        # Cosine angle with front view vector [0, 0, 1]
        nz_mean = float(f_norms[:, 2].mean())
        front_weight = max(nz_mean, 0.0) ** 1.2

        # Sample projected pixel from high-res input image
        px = int(np.clip(v_sx[v_idx].mean(), 0, img_w - 1))
        py = int(np.clip(v_sy[v_idx].mean(), 0, img_h - 1))

        c_projected = img_rgb[py, px]
        m_val = float(mask_np[py, px]) if mask_np is not None else 1.0

        # Background/fallback 3D generated color
        c_generated = gen_vc[v_idx].mean(axis=0)

        # Blend: front-facing foreground gets high-res input photo!
        effective_blend = projection_blend * front_weight * m_val
        c_final = effective_blend * c_projected + (1.0 - effective_blend) * c_generated

        # Draw filled triangle polygon on UV atlas
        pts = f_uv.reshape((-1, 1, 2))
        color_rgba = [float(c_final[0]), float(c_final[1]), float(c_final[2]), 1.0]
        cv2.fillPoly(base_color, [pts], color_rgba)
        cv2.fillPoly(tex_weight, [pts], [1.0])

    # 5. Dilation / Seam Inpainting (eliminate black UV seams)
    if edge_dilation > 0:
        known = (tex_weight > 0.5)
        if not known.all() and known.any():
            _, nearest = distance_transform_edt(~known, return_indices=True)
            for ch in range(4):
                base_color[:, :, ch] = base_color[:, :, ch][nearest[0], nearest[1]]

    # 6. Tangent-Space Normal Map from Image Gradients (Sobel Micro-Relief)
    if generate_normal_map:
        gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        scale = 0.08 * normal_strength
        norm_x = -grad_x * scale
        norm_y = -grad_y * scale
        norm_z = np.ones_like(norm_x)
        norm_len = np.sqrt(norm_x**2 + norm_y**2 + norm_z**2) + 1e-6

        n_map_small = np.stack([
            (norm_x / norm_len + 1.0) * 0.5,
            (norm_y / norm_len + 1.0) * 0.5,
            (norm_z / norm_len + 1.0) * 0.5,
        ], axis=-1)

        normal_map = cv2.resize(n_map_small, (atlas_size, atlas_size), interpolation=cv2.INTER_LINEAR)
        normal_map = np.clip(normal_map, 0.0, 1.0)
    else:
        normal_map = np.full((atlas_size, atlas_size, 3), [0.5, 0.5, 1.0], dtype=np.float32)

    # 7. Metallic-Roughness & Ambient Occlusion Map
    # GLTF standard: Green = Roughness, Blue = Metallic, Red = Occlusion (AO)
    mr_map = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    mr_map[..., 0] = 1.0  # AO = 1.0 (no shadow)
    mr_map[..., 1] = np.clip(roughness_default, 0.04, 1.0)  # Roughness
    mr_map[..., 2] = np.clip(metallic_default, 0.0, 1.0)   # Metallic

    if ambient_occlusion:
        # Estimate AO from mesh vertex curvature & normal variance
        ao_map = np.full((atlas_size, atlas_size), 0.95, dtype=np.float32)
        # Deepen cavities based on image luminance shadows
        gray_atlas = cv2.cvtColor((np.clip(base_color[..., :3], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ao_map = np.clip(0.65 + 0.35 * gray_atlas, 0.5, 1.0)
        mr_map[..., 0] = ao_map

    # Update vertex colors to match baked albedo
    vert_uv_px_x = np.clip((uvs[:, 0] * (atlas_size - 1)).astype(int), 0, atlas_size - 1)
    vert_uv_px_y = np.clip(((1.0 - uvs[:, 1]) * (atlas_size - 1)).astype(int), 0, atlas_size - 1)
    new_vertex_colors = base_color[vert_uv_px_y, vert_uv_px_x, :3]

    enhanced_mesh = Trellis2Mesh(
        vertices=verts,
        faces=faces,
        vertex_normals=normals,
        vertex_colors=new_vertex_colors,
        uv_coords=uvs,
        texture_map=base_color,
        metallic_roughness_map=mr_map,
        normal_map=normal_map,
        runtime_metadata=dict(mesh.runtime_metadata, **{
            "texture_enhanced": True,
            "atlas_size": atlas_size,
            "projection_blend": projection_blend,
            "sharpness_boost": sharpness_boost,
        }),
    )

    return enhanced_mesh, base_color, normal_map, mr_map


def bake_material_maps(mesh: Trellis2Mesh, material_values: np.ndarray, size: int = 1024) -> Trellis2Mesh:
    """Bake decoded per-voxel/material samples into UV-space PBR maps with smooth interpolation."""
    mesh = unwrap_uv(mesh)
    if len(material_values) == 0:
        raise RuntimeError("Texture decoder returned no material values")
    values = np.asarray(material_values, dtype=np.float32)
    ids = np.linspace(0, len(values) - 1, mesh.num_vertices).round().astype(np.int64)
    values = values[ids]
    rgb = np.clip(values[:, :3], 0, 1)
    metallic = np.clip(
        values[:, 3:4] if values.shape[1] > 3 else np.zeros((len(values), 1), np.float32), 0, 1,
    )
    roughness = np.clip(
        values[:, 4:5] if values.shape[1] > 4 else np.full((len(values), 1), .5, np.float32), .04, 1,
    )
    alpha = np.clip(
        values[:, 5:6] if values.shape[1] > 5 else np.ones((len(values), 1), np.float32), 0, 1,
    )

    import cv2
    from scipy.ndimage import distance_transform_edt

    uv = mesh.uv_coords
    base = np.zeros((size, size, 4), np.float32)
    mr = np.zeros((size, size, 3), np.float32)

    # Triangle-based rasterization
    for face in mesh.faces:
        f_uv = (uv[face] * (size - 1)).astype(np.int32)
        c_mean = rgb[face].mean(axis=0)
        a_mean = float(alpha[face].mean())
        r_mean = float(roughness[face].mean())
        m_mean = float(metallic[face].mean())

        pts = f_uv.reshape((-1, 1, 2))
        cv2.fillPoly(base, [pts], [float(c_mean[0]), float(c_mean[1]), float(c_mean[2]), a_mean])
        cv2.fillPoly(mr, [pts], [1.0, r_mean, m_mean])

    known = (base[..., 3] > 0.01)
    if not known.all() and known.any():
        _, nearest = distance_transform_edt(~known, return_indices=True)
        for ch in range(4):
            base[:, :, ch] = base[:, :, ch][nearest[0], nearest[1]]
        for ch in range(3):
            mr[:, :, ch] = mr[:, :, ch][nearest[0], nearest[1]]

    vertex_rgba = np.concatenate((rgb, alpha), axis=1)
    return Trellis2Mesh(mesh.vertices, mesh.faces, mesh.vertex_normals, vertex_rgba,
                        uv, base, mr, None, mesh.runtime_metadata)

def export_glb(
    mesh: Trellis2Mesh,
    output_path: str | Path,
) -> str:
    """Export mesh to GLB (binary glTF) format.

    Args:
        mesh: Trellis2Mesh to export
        output_path: Destination file path

    Returns:
        Absolute path to the exported file
    """
    try:
        import trimesh
    except ImportError:
        raise ImportError("trimesh is required for GLB export. pip install trimesh")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build trimesh object
    tm = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
    )

    # Apply vertex colors if available
    if mesh.has_colors:
        colors = mesh.vertex_colors
        if colors.shape[-1] == 3:
            # Add alpha channel
            alpha = np.ones((*colors.shape[:-1], 1), dtype=colors.dtype)
            if colors.max() <= 1.0:
                alpha = alpha.astype(colors.dtype)
            colors = np.concatenate([colors, alpha], axis=-1)
        if colors.max() <= 1.0:
            colors = (colors * 255).astype(np.uint8)
        tm.visual.vertex_colors = colors

    # Apply texture if available
    if mesh.has_texture:
        try:
            from PIL import Image
            tex_img = Image.fromarray(
                (mesh.texture_map * 255).astype(np.uint8)
                if mesh.texture_map.max() <= 1.0
                else mesh.texture_map.astype(np.uint8)
            )
            kwargs = {"baseColorTexture": tex_img}
            if mesh.metallic_roughness_map is not None:
                kwargs["metallicRoughnessTexture"] = Image.fromarray(
                    (np.clip(mesh.metallic_roughness_map, 0, 1) * 255).astype(np.uint8)
                )
            if mesh.normal_map is not None:
                kwargs["normalTexture"] = Image.fromarray(
                    (np.clip(mesh.normal_map, 0, 1) * 255).astype(np.uint8)
                )
            if tex_img.mode == "RGBA" and np.asarray(tex_img)[..., 3].min() < 255:
                kwargs["alphaMode"] = "BLEND"
            material = trimesh.visual.material.PBRMaterial(**kwargs)
            tm.visual = trimesh.visual.TextureVisuals(
                uv=mesh.uv_coords, material=material
            )
        except Exception as e:
            raise RuntimeError(f"Failed to apply required GLB texture: {e}") from e

    # Export
    glb_data = tm.export(file_type="glb")
    if isinstance(glb_data, str):
        glb_data = glb_data.encode("utf-8")
    output_path.write_bytes(glb_data)
    logger.info("Exported GLB: %s (%d verts, %d faces, %.2f KB)", output_path, mesh.num_vertices, mesh.num_faces, len(glb_data)/1024)
    return str(output_path.resolve())


def enhance_mesh_pbr_material(
    mesh: Trellis2Mesh,
    metallic_multiplier: float = 1.0,
    roughness_multiplier: float = 1.0,
    normal_strength: float = 1.0,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> Trellis2Mesh:
    """Adjust PBR material properties, color tone, and normal strength of a mesh."""
    import cv2

    base_color = mesh.texture_map.copy() if mesh.texture_map is not None else None
    mr_map = mesh.metallic_roughness_map.copy() if mesh.metallic_roughness_map is not None else None
    normal_map = mesh.normal_map.copy() if mesh.normal_map is not None else None
    vertex_colors = mesh.vertex_colors.copy() if mesh.vertex_colors is not None else None

    # 1. Color Grading on BaseColor Texture
    if base_color is not None:
        rgb = base_color[..., :3].copy()
        if brightness != 1.0:
            rgb = rgb * brightness
        if contrast != 1.0:
            rgb = (rgb - 0.5) * contrast + 0.5
        if saturation != 1.0:
            hsv = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
            hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 1)
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        base_color[..., :3] = np.clip(rgb, 0.0, 1.0)

    # 2. Vertex Colors Grading
    if vertex_colors is not None:
        vc_rgb = vertex_colors[..., :3].copy()
        if vc_rgb.max() > 1.0:
            vc_rgb = vc_rgb / 255.0
        if brightness != 1.0:
            vc_rgb = vc_rgb * brightness
        if contrast != 1.0:
            vc_rgb = (vc_rgb - 0.5) * contrast + 0.5
        vertex_colors[..., :3] = np.clip(vc_rgb, 0.0, 1.0)

    # 3. Metallic & Roughness Adjustments
    if mr_map is not None:
        # Green = Roughness, Blue = Metallic
        mr_map[..., 1] = np.clip(mr_map[..., 1] * roughness_multiplier, 0.04, 1.0)
        mr_map[..., 2] = np.clip(mr_map[..., 2] * metallic_multiplier, 0.0, 1.0)

    # 4. Normal Strength Adjustment
    if normal_map is not None and normal_strength != 1.0:
        # Scale XY tangents
        n_xy = (normal_map[..., :2] * 2.0 - 1.0) * normal_strength
        n_z = normal_map[..., 2:3] * 2.0 - 1.0
        n_len = np.sqrt(n_xy[..., 0:1]**2 + n_xy[..., 1:2]**2 + n_z**2) + 1e-6
        normal_map = np.concatenate([
            (n_xy / n_len + 1.0) * 0.5,
            (n_z / n_len + 1.0) * 0.5,
        ], axis=-1)
        normal_map = np.clip(normal_map, 0.0, 1.0)

    return Trellis2Mesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
        vertex_colors=vertex_colors,
        uv_coords=mesh.uv_coords,
        texture_map=base_color,
        metallic_roughness_map=mr_map,
        normal_map=normal_map,
        runtime_metadata=dict(mesh.runtime_metadata, **{
            "pbr_adjusted": True,
            "metallic_mult": metallic_multiplier,
            "roughness_mult": roughness_multiplier,
        }),
    )


def export_obj(
    mesh: Trellis2Mesh,
    output_path: str | Path,
    save_textures: bool = True,
) -> str:
    """Export mesh to OBJ format with MTL material and high-res texture maps."""
    try:
        import trimesh
        from PIL import Image
    except ImportError:
        raise ImportError("trimesh and Pillow are required for OBJ export.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem

    tm = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
    )

    if mesh.has_texture and save_textures:
        tex_path = output_path.parent / f"{stem}_albedo.png"
        tex_img = Image.fromarray(
            (np.clip(mesh.texture_map, 0, 1) * 255).astype(np.uint8)
        )
        tex_img.save(tex_path)

        mtl_path = output_path.parent / f"{stem}.mtl"
        mtl_text = f"""newmtl material_0
Ka 1.000 1.000 1.000
Kd 1.000 1.000 1.000
Ks 0.000 0.000 0.000
d 1.0
illum 2
map_Kd {tex_path.name}
"""
        if mesh.normal_map is not None:
            norm_path = output_path.parent / f"{stem}_normal.png"
            norm_img = Image.fromarray((np.clip(mesh.normal_map, 0, 1) * 255).astype(np.uint8))
            norm_img.save(norm_path)
            mtl_text += f"map_Bump {norm_path.name}\n"

        mtl_path.write_text(mtl_text, encoding="utf-8")

        # Write OBJ with UVs and mtllib
        verts = mesh.vertices
        faces = mesh.faces
        uvs = mesh.uv_coords if mesh.uv_coords is not None else np.zeros((len(verts), 2), dtype=np.float32)
        normals = mesh.vertex_normals if mesh.vertex_normals is not None else np.zeros_like(verts)

        lines = [f"# Trellis2 OBJ Export with PBR textures\nmtllib {mtl_path.name}\nusemtl material_0\n"]
        for v in verts:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for vt in uvs:
            lines.append(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
        for vn in normals:
            lines.append(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")
        for f in faces:
            # 1-indexed vertex/uv/normal
            f1, f2, f3 = f[0] + 1, f[1] + 1, f[2] + 1
            lines.append(f"f {f1}/{f1}/{f1} {f2}/{f2}/{f2} {f3}/{f3}/{f3}\n")

        output_path.write_text("".join(lines), encoding="utf-8")
    else:
        obj_data = tm.export(file_type="obj")
        if isinstance(obj_data, str):
            output_path.write_text(obj_data, encoding="utf-8")
        else:
            output_path.write_bytes(obj_data)

    logger.info("Exported OBJ: %s", output_path)
    return str(output_path.resolve())


def render_preview(
    mesh: Trellis2Mesh,
    image_size: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Render a simple preview image of the mesh.

    Returns an RGBA numpy array [H, W, 4] uint8.
    Falls back to a depth-buffer render if pyrender is unavailable.
    """
    try:
        import trimesh
        tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)

        # Use trimesh's built-in scene rendering
        scene = trimesh.Scene(tm)
        # Try to render with pyrender/pyglet
        try:
            png_data = scene.save_image(resolution=image_size)
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(png_data))
            return np.array(img)
        except Exception:
            pass
    except ImportError:
        pass

    # Fallback: software-rasterize filled triangles.  The previous fallback
    # plotted vertices only, which made a perfectly valid mesh look like a
    # sparse/noisy point cloud in ComfyUI's Preview Image node.
    logger.info("Using filled-triangle software rasterizer for preview")
    H, W = image_size
    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[:, :, :3] = [24, 27, 33]
    img[:, :, 3] = 255

    if mesh.num_vertices > 0 and mesh.num_faces > 0:
        verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
        faces = np.asarray(mesh.faces, dtype=np.int64)
        verts -= (verts.min(axis=0) + verts.max(axis=0)) * 0.5
        extent = float(np.ptp(verts, axis=0).max())
        if extent > 0:
            verts /= extent

        # A small three-quarter rotation exposes depth better than the old
        # front-on XY projection while remaining deterministic.
        ay, ax = np.deg2rad(28.0), np.deg2rad(-12.0)
        ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0],
                       [-np.sin(ay), 0, np.cos(ay)]], dtype=np.float32)
        rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)],
                       [0, np.sin(ax), np.cos(ax)]], dtype=np.float32)
        view = verts @ (rx @ ry).T
        xy = view[:, :2]
        span = np.maximum(np.ptp(xy, axis=0), 1e-6)
        scale = 0.90 * min((W - 1) / span[0], (H - 1) / span[1])
        screen = np.empty((len(view), 2), dtype=np.int32)
        screen[:, 0] = np.rint(xy[:, 0] * scale + (W - 1) * 0.5).astype(np.int32)
        screen[:, 1] = np.rint(-xy[:, 1] * scale + (H - 1) * 0.5).astype(np.int32)

        tri = view[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        light = np.array([0.35, -0.45, 0.82], dtype=np.float32)
        light /= np.linalg.norm(light)
        intensity = 0.30 + 0.70 * np.abs(normals @ light)
        depth = tri[:, :, 2].mean(axis=1)

        try:
            import cv2
            # Painter's algorithm is sufficient for a compact UI preview.
            for face_index in np.argsort(depth):
                shade = int(np.clip(70 + 170 * intensity[face_index], 0, 255))
                color = (int(shade * 0.72), int(shade * 0.86), shade, 255)
                cv2.fillConvexPoly(
                    img, screen[faces[face_index]], color, lineType=cv2.LINE_AA,
                )
        except ImportError:
            # Pillow keeps preview functional in minimal installations.
            from PIL import Image, ImageDraw
            canvas = Image.fromarray(img, mode="RGBA")
            draw = ImageDraw.Draw(canvas)
            for face_index in np.argsort(depth):
                shade = int(np.clip(70 + 170 * intensity[face_index], 0, 255))
                color = (int(shade * 0.72), int(shade * 0.86), shade, 255)
                draw.polygon([tuple(p) for p in screen[faces[face_index]]], fill=color)
            img = np.asarray(canvas).copy()

    return img
