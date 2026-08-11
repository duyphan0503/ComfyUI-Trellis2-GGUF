"""Mesh extraction, post-processing, and GLB export utilities for Trellis2.

Converts sparse voxel grids and latent representations into triangle meshes,
applies textures, and exports to GLB/GLTF format.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    ):
        self.vertices = vertices  # [V, 3]
        self.faces = faces  # [F, 3]
        self.vertex_normals = vertex_normals  # [V, 3]
        self.vertex_colors = vertex_colors  # [V, 3] or [V, 4]
        self.uv_coords = uv_coords  # [V, 2]
        self.texture_map = texture_map  # [H, W, 3] or [H, W, 4]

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
        logger.warning("Voxel grid is uniform (min=%.3f, max=%.3f). Returning empty fallback mesh.", v_min, v_max)
        vertices = np.array([[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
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
            logger.warning("marching_cubes failed (%s), constructing point cloud fallback", e)
            coords = np.argwhere(voxel_grid >= threshold).astype(np.float32)
            if len(coords) < 3:
                vertices = np.array([[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
                faces = np.array([[0, 1, 2]], dtype=np.int32)
            else:
                vertices = coords * np.array(spacing)
                faces = np.zeros((0, 3), dtype=np.int32)
            normals = np.zeros_like(vertices)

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
    if not np.isfinite(tokens).any():
        logger.warning("All token values are NaN/Inf! Returning fallback mesh.")
        return Trellis2Mesh(
            vertices=np.array([[-0.5,-0.5,0],[0.5,-0.5,0],[0,0.5,0]], dtype=np.float32),
            faces=np.array([[0,1,2]], dtype=np.int32),
        )

    # Replace NaN/Inf with 0
    nan_count = (~np.isfinite(tokens)).sum()
    if nan_count > 0:
        logger.warning("%d NaN/Inf values in tokens, replacing with 0", nan_count)
        tokens = np.where(np.isfinite(tokens), tokens, 0.0)

    if C < 4:
        logger.warning("Expected ≥4 channels, got %d. Falling back to voxel grid.", C)
        # Treat all tokens as occupied points
        pts = tokens[:, :3] if C >= 3 else np.zeros((N, 3), dtype=np.float32)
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
        logger.warning("Too few tokens after filtering (%d). Using all tokens.", len(pts))
        pts = tokens[:, :3] if C >= 3 else np.zeros((N, 3), dtype=np.float32)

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
        logger.warning("Marching cubes on token voxel grid failed (%s). Using point cloud.", e)
        vertices = pts[:min(len(pts), 10000)]
        faces = np.zeros((0, 3), dtype=np.int32)
        normals = np.zeros_like(vertices)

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
        logger.warning("trimesh not available, skipping post-processing")
        return mesh

    # Guard against degenerate mesh
    if mesh.num_vertices == 0 or mesh.num_faces == 0:
        logger.warning("Degenerate mesh (V=%d, F=%d), skipping post-processing",
                       mesh.num_vertices, mesh.num_faces)
        return mesh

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
            logger.warning("Smoothing failed: %s", e)

    if do_remesh and target_faces is not None:
        try:
            tm = _simplify_mesh(tm, target_faces)
        except Exception as e:
            logger.warning("Remeshing failed: %s", e)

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
        logger.warning("pymeshlab not available, skipping simplification")
        return tm


# ---------------------------------------------------------------------------
# GLB Export
# ---------------------------------------------------------------------------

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
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=tex_img
            )
            tm.visual = trimesh.visual.TextureVisuals(
                uv=mesh.uv_coords, material=material
            )
        except Exception as e:
            logger.warning("Failed to apply texture: %s", e)

    # Export
    glb_data = tm.export(file_type="glb")
    if isinstance(glb_data, str):
        glb_data = glb_data.encode("utf-8")
    output_path.write_bytes(glb_data)
    logger.info("Exported GLB: %s (%d verts, %d faces, %.2f KB)", output_path, mesh.num_vertices, mesh.num_faces, len(glb_data)/1024)
    return str(output_path.resolve())


def export_obj(mesh: Trellis2Mesh, output_path: str | Path) -> str:
    """Export mesh to OBJ format."""
    try:
        import trimesh
    except ImportError:
        raise ImportError("trimesh is required for OBJ export.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tm = trimesh.Trimesh(
        vertices=mesh.vertices, faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
    )
    obj_data = tm.export(file_type="obj")
    if isinstance(obj_data, str):
        output_path.write_text(obj_data, encoding="utf-8")
    else:
        output_path.write_bytes(obj_data)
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

    # Fallback: create a simple depth projection image
    logger.info("Using simple depth projection for preview")
    H, W = image_size
    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[:, :, 3] = 255  # Opaque background

    if mesh.num_vertices > 0:
        verts = mesh.vertices.copy()
        # Simple orthographic projection
        verts_2d = verts[:, :2]  # x, y
        depth = verts[:, 2]

        # Normalize to image coordinates
        v_min = verts_2d.min(axis=0)
        v_max = verts_2d.max(axis=0)
        v_range = v_max - v_min
        v_range[v_range == 0] = 1

        coords = ((verts_2d - v_min) / v_range * np.array([W - 1, H - 1])).astype(int)
        coords = np.clip(coords, 0, [W - 1, H - 1])

        # Normalize depth for color
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            d_norm = ((depth - d_min) / (d_max - d_min) * 200 + 55).astype(np.uint8)
        else:
            d_norm = np.full_like(depth, 128, dtype=np.uint8)

        for i in range(len(coords)):
            x, y = coords[i]
            c = int(d_norm[i])
            img[y, x, :3] = [c, c, c]

    return img
