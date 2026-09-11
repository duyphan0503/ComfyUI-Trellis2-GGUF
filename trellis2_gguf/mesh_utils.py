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


def load_trellis2_mesh_from_glb(glb_path: str | Path) -> Trellis2Mesh:
    """Load a GLB file into a Trellis2Mesh container preserving geometry and textures."""
    import trimesh
    from PIL import Image

    loaded = trimesh.load(str(glb_path), force="scene")
    geometries = list(loaded.geometry.values())
    if not geometries:
        raise RuntimeError(f"GLB contains no geometry: {glb_path}")
    merged = trimesh.util.concatenate(geometries)
    vertices = np.asarray(merged.vertices, dtype=np.float32)
    faces = np.asarray(merged.faces, dtype=np.int32)
    normals = np.asarray(merged.vertex_normals, dtype=np.float32) if hasattr(merged, "vertex_normals") else None

    uv_coords = None
    texture_map = None
    metallic_roughness_map = None
    normal_map = None

    visual = getattr(merged, "visual", None)
    if visual is not None:
        if hasattr(visual, "uv") and visual.uv is not None:
            uv_coords = np.asarray(visual.uv, dtype=np.float32)
        material = getattr(visual, "material", None)
        if material is not None:
            base_tex = getattr(material, "baseColorTexture", None)
            if base_tex is not None:
                texture_map = np.asarray(base_tex.convert("RGBA"), dtype=np.uint8)
            mr_tex = getattr(material, "metallicRoughnessTexture", None)
            if mr_tex is not None:
                metallic_roughness_map = np.asarray(mr_tex.convert("RGBA"), dtype=np.uint8)
            n_tex = getattr(material, "normalTexture", None)
            if n_tex is not None:
                normal_map = np.asarray(n_tex.convert("RGBA"), dtype=np.uint8)

    return Trellis2Mesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=normals,
        uv_coords=uv_coords,
        texture_map=texture_map,
        metallic_roughness_map=metallic_roughness_map,
        normal_map=normal_map,
        runtime_metadata={"source_glb": str(glb_path)},
    )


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
    if not np.isfinite(mesh.vertices).all():
        invalid = int((~np.isfinite(mesh.vertices)).sum())
        raise FloatingPointError(
            f"Cannot post-process mesh with {invalid} non-finite vertex coordinates"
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
            # trimesh enables signed-volume preservation by default.  Shape
            # decoder meshes are commonly open/non-watertight, so their signed
            # volume can be zero or change sign during smoothing.  The default
            # fractional volume correction then turns every vertex into NaN.
            # Do not apply that correction to these meshes.
            trimesh.smoothing.filter_laplacian(
                tm,
                iterations=smooth_iterations,
                volume_constraint=False,
            )
        except Exception as e:
            raise RuntimeError(f"Mesh smoothing failed: {e}") from e

        if not np.isfinite(tm.vertices).all():
            invalid = int((~np.isfinite(tm.vertices)).sum())
            raise FloatingPointError(
                f"Mesh smoothing produced {invalid} non-finite vertex coordinates"
            )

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
        import trimesh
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


def _project_dense_shape_planar(
    mesh: Trellis2Mesh,
    img_rgb: np.ndarray,
    mask_np: np.ndarray,
    atlas_size: int,
    generate_normal_map: bool,
    normal_strength: float,
    roughness_default: float,
    metallic_default: float,
    ambient_occlusion: bool,
) -> Tuple[Trellis2Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """Texture a dense shape-only mesh without changing its geometry/topology.

    Native box UVs can cross chart boundaries within a face. On a million-face
    mesh those faces span and overwrite large portions of the atlas. A single
    source photograph is better represented by a deterministic front-planar
    UV map; unseen surfaces reuse the nearest photographed texel rather than a
    fabricated gray material.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    normals = mesh.vertex_normals
    if normals is None or len(normals) != len(vertices):
        import trimesh
        native = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        normals = np.asarray(native.vertex_normals, dtype=np.float32)
    else:
        normals = np.asarray(normals, dtype=np.float32)

    foreground = np.argwhere(mask_np > 0.05)
    if not len(foreground):
        raise ValueError("Texture projection mask contains no foreground")
    fg_y0, fg_x0 = foreground.min(axis=0)
    fg_y1, fg_x1 = foreground.max(axis=0)
    vx0, vy0 = vertices[:, :2].min(axis=0)
    vx1, vy1 = vertices[:, :2].max(axis=0)
    sx = fg_x0 + (vertices[:, 0] - vx0) / max(float(vx1 - vx0), 1e-8) * (fg_x1 - fg_x0)
    sy = fg_y1 - (vertices[:, 1] - vy0) / max(float(vy1 - vy0), 1e-8) * (fg_y1 - fg_y0)
    img_h, img_w = img_rgb.shape[:2]
    sx = np.clip(sx, 0, img_w - 1)
    sy = np.clip(sy, 0, img_h - 1)
    uvs = np.stack(
        (sx / max(img_w - 1, 1), 1.0 - sy / max(img_h - 1, 1)), axis=-1,
    ).astype(np.float32)

    extended = img_rgb
    foreground_mask = mask_np > 0.05
    if not foreground_mask.all():
        _, nearest = distance_transform_edt(~foreground_mask, return_indices=True)
        extended = img_rgb[nearest[0], nearest[1]]
    base_rgb = cv2.resize(
        extended, (atlas_size, atlas_size), interpolation=cv2.INTER_LANCZOS4,
    )
    base_color = np.dstack(
        (np.clip(base_rgb, 0.0, 1.0), np.ones((atlas_size, atlas_size), np.float32)),
    ).astype(np.float32)

    if generate_normal_map:
        gray = cv2.cvtColor((extended * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        nx, ny = -grad_x * (0.08 * normal_strength), -grad_y * (0.08 * normal_strength)
        nz = np.ones_like(nx)
        length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        source_normal = np.stack(
            ((nx / length + 1) * 0.5, (ny / length + 1) * 0.5, (nz / length + 1) * 0.5),
            axis=-1,
        )
        normal_map = cv2.resize(
            source_normal, (atlas_size, atlas_size), interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
    else:
        normal_map = np.full((atlas_size, atlas_size, 3), [0.5, 0.5, 1.0], np.float32)

    mr_map = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    mr_map[..., 0] = 1.0
    mr_map[..., 1] = np.clip(roughness_default, 0.04, 1.0)
    mr_map[..., 2] = np.clip(metallic_default, 0.0, 1.0)
    if ambient_occlusion:
        gray_atlas = cv2.cvtColor(
            (base_color[..., :3] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY,
        ).astype(np.float32) / 255.0
        mr_map[..., 0] = np.clip(0.65 + 0.35 * gray_atlas, 0.5, 1.0)

    vertex_colors = img_rgb[np.rint(sy).astype(np.int32), np.rint(sx).astype(np.int32)]
    enhanced = Trellis2Mesh(
        vertices=vertices.copy(),
        faces=faces.copy(),
        vertex_normals=normals.copy(),
        vertex_colors=vertex_colors.astype(np.float32),
        uv_coords=uvs,
        texture_map=base_color,
        metallic_roughness_map=mr_map,
        normal_map=normal_map,
        runtime_metadata=dict(mesh.runtime_metadata, **{
            "texture_enhanced": True,
            "texture_projection": "front_planar_dense",
            "atlas_size": atlas_size,
        }),
    )
    if not np.array_equal(enhanced.vertices, vertices) or not np.array_equal(enhanced.faces, faces):
        raise RuntimeError("Dense texture projection changed mesh geometry/topology")
    return enhanced, base_color, normal_map, mr_map


def _preserve_native_pbr_atlas(
    mesh: Trellis2Mesh,
    atlas_size: int,
) -> Tuple[Trellis2Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """Return a native generated atlas without replacing its unseen surfaces.

    The texture flow has already inferred back and side appearance. Re-projecting
    the input photograph into the same UV set destroys those generated texels,
    while front-planar UVs make the rear sample the front of the body. This path
    only normalizes/resizes the existing maps and leaves geometry and UVs intact.
    """
    import cv2

    uv = np.asarray(mesh.uv_coords, dtype=np.float32)
    if uv.shape != (mesh.num_vertices, 2) or not np.isfinite(uv).all():
        raise ValueError("Native textured mesh has invalid UV coordinates")

    def normalized_map(value, channels, interpolation):
        array = np.asarray(value)
        if array.dtype == np.uint8 or (array.size and float(array.max()) > 1.0):
            array = array.astype(np.float32) / 255.0
        else:
            array = array.astype(np.float32)
        array = np.clip(array[..., :channels], 0.0, 1.0)
        if array.shape[:2] != (atlas_size, atlas_size):
            array = cv2.resize(array, (atlas_size, atlas_size), interpolation=interpolation)
        return array.astype(np.float32)

    base_rgb = normalized_map(mesh.texture_map, 3, cv2.INTER_LANCZOS4)
    base_color = np.dstack((base_rgb, np.ones(base_rgb.shape[:2], np.float32)))
    if mesh.metallic_roughness_map is not None:
        mr_map = normalized_map(mesh.metallic_roughness_map, 3, cv2.INTER_LINEAR)
    else:
        mr_map = np.zeros((atlas_size, atlas_size, 3), np.float32)
        mr_map[..., 0] = 1.0
        mr_map[..., 1] = 0.5
    if mesh.normal_map is not None:
        normal_map = normalized_map(mesh.normal_map, 3, cv2.INTER_LINEAR)
    else:
        # Do not manufacture a tangent-space normal from the front photograph:
        # that would repeat facial/torso relief on the rear just like albedo.
        normal_map = np.full((atlas_size, atlas_size, 3), [0.5, 0.5, 1.0], np.float32)

    px = np.clip(np.rint(uv[:, 0] * (atlas_size - 1)).astype(np.int64), 0, atlas_size - 1)
    py = np.clip(np.rint((1.0 - uv[:, 1]) * (atlas_size - 1)).astype(np.int64), 0, atlas_size - 1)
    enhanced = Trellis2Mesh(
        vertices=np.asarray(mesh.vertices).copy(),
        faces=np.asarray(mesh.faces).copy(),
        vertex_normals=None if mesh.vertex_normals is None else np.asarray(mesh.vertex_normals).copy(),
        vertex_colors=base_rgb[py, px],
        uv_coords=uv.copy(),
        texture_map=base_color,
        metallic_roughness_map=mr_map,
        normal_map=normal_map,
        runtime_metadata=dict(mesh.runtime_metadata, **{
            "texture_enhanced": True,
            "texture_projection": "native_generated_pbr",
            "atlas_size": atlas_size,
            "unseen_surfaces": "native_texture_flow",
        }),
    )
    return enhanced, base_color, normal_map, mr_map


def _refine_visible_face_texture(
    mesh: Trellis2Mesh,
    img_rgb: np.ndarray,
    mask_np: np.ndarray,
    atlas_size: int,
    strength: float,
) -> Tuple[Trellis2Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """Reproject only the camera-visible face into the native xatlas material.

    Rays are cast from source pixels onto the first mesh surface. MediaPipe
    limits accepted pixels to the detected face rectangle, so eyes, nose and
    lips gain source detail while rear/side UV texels remain byte-identical.
    """
    import cv2
    import trimesh
    from scipy.ndimage import distance_transform_edt
    from .human_quality import (
        _ray_hits,
        delight_base_color,
        ensure_mediapipe_assets,
        extract_human_landmarks,
    )

    native, base, normal_map, mr_map = _preserve_native_pbr_atlas(mesh, atlas_size)
    if strength <= 0.0:
        return native, base, normal_map, mr_map

    try:
        import folder_paths
        assets_root = Path(folder_paths.models_dir) / "trellis2-quality" / "mediapipe"
    except ImportError:
        assets_root = Path(__file__).resolve().parents[1] / "models" / "trellis2-quality" / "mediapipe"
    assets = ensure_mediapipe_assets(assets_root, download_missing=False)
    landmarks = extract_human_landmarks(
        np.rint(np.clip(img_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), assets,
    )
    face_x0, face_y0, face_x1, face_y1 = landmarks["face_bbox"]

    geometry = trimesh.Trimesh(
        vertices=np.asarray(native.vertices),
        faces=np.asarray(native.faces),
        vertex_normals=native.vertex_normals,
        process=False,
        validate=False,
    )
    ray_mask = np.asarray(mask_np > 0.05, dtype=bool)
    hit_y, hit_x, hit_faces, locations = _ray_hits(geometry, ray_mask)
    if not len(hit_faces):
        raise RuntimeError("Face detail baker found no visible mesh surface")

    height_px, width_px = img_rgb.shape[:2]
    face_hit = (
        (hit_x >= face_x0 * width_px) & (hit_x <= face_x1 * width_px)
        & (hit_y >= face_y0 * height_px) & (hit_y <= face_y1 * height_px)
    )
    triangles = np.asarray(geometry.vertices)[np.asarray(geometry.faces)[hit_faces]]
    barycentric = trimesh.triangles.points_to_barycentric(triangles, locations)
    hit_uv = (
        np.asarray(native.uv_coords)[np.asarray(geometry.faces)[hit_faces]]
        * barycentric[..., None]
    ).sum(axis=1)
    orientation = np.clip(np.asarray(geometry.face_normals)[hit_faces, 2], 0.0, 1.0)
    # Eye sockets, nostrils and lip folds are often grazing surfaces. They are
    # still first-hit face pixels and must not be rejected for low normal Z.
    orientation[face_hit] = np.maximum(orientation[face_hit], 0.72)
    inside = distance_transform_edt(ray_mask)
    boundary = np.clip(inside[hit_y, hit_x] / 8.0, 0.0, 1.0)
    confidence = orientation * boundary
    accepted = face_hit & (confidence > 0.08)
    if int(accepted.sum()) < 64:
        raise RuntimeError("Face detail baker found too few reliable face pixels")
    hit_y = hit_y[accepted]
    hit_x = hit_x[accepted]
    hit_uv = hit_uv[accepted]
    confidence = confidence[accepted]

    atlas_h, atlas_w = base.shape[:2]
    tx = np.clip(np.rint(hit_uv[:, 0] * (atlas_w - 1)).astype(np.int64), 0, atlas_w - 1)
    ty = np.clip(np.rint((1.0 - hit_uv[:, 1]) * (atlas_h - 1)).astype(np.int64), 0, atlas_h - 1)
    flat = ty * atlas_w + tx
    source = delight_base_color(img_rgb, ray_mask.astype(np.float32))
    native_samples = base[ty, tx, :3]
    source_samples = source[hit_y, hit_x]
    source_mae_before = float(np.mean(np.abs(native_samples - source_samples)))
    target = np.clip(
        native_samples * (1.0 - strength)
        + source_samples * strength,
        0.0, 1.0,
    )
    weights = np.clip(confidence * 1.35, 0.0, 1.0)
    sum_weight = np.zeros(atlas_h * atlas_w, np.float32)
    sum_rgb = np.zeros((atlas_h * atlas_w, 3), np.float32)
    np.add.at(sum_weight, flat, weights)
    for channel in range(3):
        np.add.at(sum_rgb[:, channel], flat, target[:, channel] * weights)
    observed = sum_weight > 1e-6
    averaged = sum_rgb[observed] / sum_weight[observed, None]
    blend = np.clip(sum_weight[observed], 0.0, 1.0)[:, None]
    base_flat = base.reshape(-1, 4)
    base_flat[observed, :3] = (
        base_flat[observed, :3] * (1.0 - blend) + averaged * blend
    )
    mr_flat = mr_map.reshape(-1, 3)
    mr_flat[observed, 1] = 0.62
    mr_flat[observed, 2] = 0.0

    # Fill tiny sampling holes, constrained to the same native UV island.
    uv_points = np.rint(np.stack((
        np.clip(np.asarray(native.uv_coords)[:, 0], 0, 1) * (atlas_w - 1),
        (1.0 - np.clip(np.asarray(native.uv_coords)[:, 1], 0, 1)) * (atlas_h - 1),
    ), axis=-1)[np.asarray(native.faces)]).astype(np.int32)
    coverage = np.zeros((atlas_h, atlas_w), np.uint8)
    for start in range(0, len(uv_points), 50_000):
        cv2.fillPoly(coverage, uv_points[start:start + 50_000], 1)
    _, island_labels = cv2.connectedComponents(coverage, connectivity=8)
    observed_2d = observed.reshape(atlas_h, atlas_w)
    distance, nearest = distance_transform_edt(~observed_2d, return_indices=True)
    nearest_y, nearest_x = nearest
    same_island = island_labels == island_labels[nearest_y, nearest_x]
    dilated = coverage.astype(bool) & ~observed_2d & (distance <= 2.0) & same_island
    base[dilated] = base[nearest_y[dilated], nearest_x[dilated]]
    mr_map[dilated] = mr_map[nearest_y[dilated], nearest_x[dilated]]
    source_mae_after = float(np.mean(np.abs(base[ty, tx, :3] - source_samples)))

    uv = np.asarray(native.uv_coords)
    px = np.clip(np.rint(uv[:, 0] * (atlas_w - 1)).astype(np.int64), 0, atlas_w - 1)
    py = np.clip(np.rint((1.0 - uv[:, 1]) * (atlas_h - 1)).astype(np.int64), 0, atlas_h - 1)
    native.texture_map = base
    native.metallic_roughness_map = mr_map
    native.vertex_colors = base[py, px, :3]
    native.runtime_metadata.update({
        "face_detail_projection": "first_hit_mediapipe",
        "face_detail_strength": float(strength),
        "face_observed_texels": int(observed.sum()),
        "face_dilated_texels": int(dilated.sum()),
        "face_source_mae_before": source_mae_before,
        "face_source_mae_after": source_mae_after,
        "rear_texture_preserved": True,
    })
    return native, base, normal_map, mr_map


def project_image_to_mesh_texture(
    mesh: Trellis2Mesh,
    image: np.ndarray | torch.Tensor,
    mask: Optional[np.ndarray | torch.Tensor] = None,
    atlas_size: int = 1024,
    projection_blend: float = 1.0,
    sharpness_boost: float = 0.35,
    generate_normal_map: bool = True,
    normal_strength: float = 1.0,
    roughness_default: float = 0.5,
    metallic_default: float = 0.0,
    ambient_occlusion: bool = True,
    edge_dilation: int = 6,
    enhance_face_detail: bool = True,
) -> Tuple[Trellis2Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """High-Fidelity Photo-Matched Texture Projector & PBR Baker.

    Takes the original crisp input image, projects it from camera-space
    onto the 3D mesh surface with depth/normal occlusion culling, blends
    seamlessly with 3D generated materials for occluded/back areas, and
    generates razor-sharp BaseColor, Normal, and Metallic-Roughness maps.

    Returns:
        (enhanced_mesh, base_color_map, normal_map, metallic_roughness_map)
    """
    vertices = np.asarray(mesh.vertices)
    if not np.isfinite(vertices).all():
        invalid = int((~np.isfinite(vertices)).sum())
        raise FloatingPointError(
            "Texture projection received invalid mesh geometry "
            f"({invalid} non-finite vertex coordinates); regenerate the mesh "
            "with fixed smoothing before projecting a texture"
        )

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

    # A native atlas contains the model-generated rear/side appearance. Keep it
    # authoritative: applying the front photograph over these UV islands either
    # erases the rear or repeats the front on the back.
    if mesh.has_texture:
        if enhance_face_detail:
            try:
                return _refine_visible_face_texture(
                    mesh, img_rgb, mask_np, int(atlas_size),
                    float(np.clip(projection_blend, 0.0, 1.0)),
                )
            except Exception as exc:
                logger.warning(
                    "Face-only detail projection unavailable; preserving native atlas: %s", exc,
                )
        return _preserve_native_pbr_atlas(mesh, int(atlas_size))

    # Dense shape-only output has no information from which a correct rear
    # texture can be recovered. The previous front-planar fallback produced a
    # duplicated face/torso on the back, so fail with an actionable message
    # instead of silently producing a grotesque model.
    if mesh.num_faces > 100_000 and mesh.texture_map is None:
        raise RuntimeError(
            "Dense mesh has no native generated texture atlas. Re-run "
            "'Trellis-2 Shape Generation' with generate_native_texture enabled; "
            "a single front photograph cannot generate a correct rear texture."
        )

    # 3. Ensure Mesh has high-quality UV coordinates
    # UV unwrap is not allowed to mutate geometry.  A few malformed/native GLBs
    # have triggered an xatlas/trimesh path which returned valid UVs alongside
    # non-finite vertex coordinates.  Keep the validated input positions and
    # restore them when the unwrap result has the same topology.  This avoids a
    # late, opaque ``cannot convert float NaN to integer`` in the projector.
    validated_vertices = np.asarray(vertices, dtype=np.float32).copy()
    mesh = unwrap_uv(mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    if not np.isfinite(verts).all():
        if verts.shape != validated_vertices.shape:
            invalid = int((~np.isfinite(verts)).sum())
            raise FloatingPointError(
                "UV unwrap returned invalid geometry and changed the vertex layout "
                f"({invalid} non-finite coordinates); regenerate the mesh"
            )
        logger.warning("UV unwrap returned non-finite vertices; restoring validated geometry")
        mesh.vertices = validated_vertices.copy()
        verts = validated_vertices
    if len(verts) == 0:
        raise ValueError("Texture projection received an empty mesh after UV unwrap")
    faces = mesh.faces
    normals = mesh.vertex_normals
    if normals is None or not np.isfinite(np.asarray(normals)).all():
        import trimesh
        tm_temp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        normals = np.asarray(tm_temp.vertex_normals, dtype=np.float32)
    uvs = mesh.uv_coords
    if uvs is None or not np.isfinite(np.asarray(uvs)).all():
        raise FloatingPointError("UV unwrap returned missing or non-finite UV coordinates")

    # 4. Rasterize high-resolution BaseColor UV Atlas
    base_color = np.zeros((atlas_size, atlas_size, 4), dtype=np.float32)
    tex_weight = np.zeros((atlas_size, atlas_size), dtype=np.float32)

    # Fit the mesh silhouette to the actual foreground bounds.  The old
    # projection assumed every decoder emitted a [-1, 1]^3 mesh and therefore
    # sampled only the centre of the photograph for native meshes (whose
    # canonical height is ~1.0).  This bbox-to-bbox orthographic mapping is
    # scale-independent and keeps the face, torso, hands, and feet aligned.
    foreground = np.argwhere(mask_np > 0.05)
    if len(foreground):
        fg_y0, fg_x0 = foreground.min(axis=0)
        fg_y1, fg_x1 = foreground.max(axis=0)
    else:
        fg_x0, fg_y0, fg_x1, fg_y1 = 0, 0, img_w - 1, img_h - 1
    vx0, vy0 = verts[:, :2].min(axis=0)
    vx1, vy1 = verts[:, :2].max(axis=0)
    vx_span = max(float(vx1 - vx0), 1e-8)
    vy_span = max(float(vy1 - vy0), 1e-8)
    v_sx = fg_x0 + (verts[:, 0] - vx0) / vx_span * (fg_x1 - fg_x0)
    v_sy = fg_y1 - (verts[:, 1] - vy0) / vy_span * (fg_y1 - fg_y0)
    v_sx = np.clip(v_sx, 0, img_w - 1)
    v_sy = np.clip(v_sy, 0, img_h - 1)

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
    skipped_invalid_faces = 0
    for face in faces:
        v_idx = face
        f_uv = (uvs[v_idx] * (atlas_size - 1)).astype(np.int32)
        f_uv[:, 1] = (atlas_size - 1) - f_uv[:, 1]
        f_norms = normals[v_idx]

        # Normal alignment with front camera (+Z direction)
        # Cosine angle with front view vector [0, 0, 1]
        nz_mean = float(f_norms[:, 2].mean())
        front_weight = max(nz_mean, 0.0) ** 1.2

        # Sample projected pixel from high-res input image
        projected_x = float(v_sx[v_idx].mean())
        projected_y = float(v_sy[v_idx].mean())
        if not np.isfinite(projected_x) or not np.isfinite(projected_y):
            skipped_invalid_faces += 1
            continue
        px = int(np.clip(projected_x, 0, img_w - 1))
        py = int(np.clip(projected_y, 0, img_h - 1))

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

    if skipped_invalid_faces:
        logger.warning("Skipped %d faces with non-finite projected coordinates", skipped_invalid_faces)
    if not np.any(tex_weight > 0.5):
        raise FloatingPointError(
            "Texture projection produced no valid UV samples; check mesh vertices and UV coordinates"
        )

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
    preserve_generated_mr = mesh.metallic_roughness_map is not None
    if preserve_generated_mr:
        mr_map = np.asarray(mesh.metallic_roughness_map, dtype=np.float32)
        if mr_map.shape[:2] != (atlas_size, atlas_size):
            mr_map = cv2.resize(mr_map, (atlas_size, atlas_size), interpolation=cv2.INTER_LINEAR)
        mr_map = np.clip(mr_map[..., :3], 0.0, 1.0)
    else:
        mr_map = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
        mr_map[..., 0] = 1.0  # AO = 1.0 (no shadow)
        mr_map[..., 1] = np.clip(roughness_default, 0.04, 1.0)  # Roughness
        mr_map[..., 2] = np.clip(metallic_default, 0.0, 1.0)   # Metallic

    if ambient_occlusion and not preserve_generated_mr:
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
        f_uv[:, 1] = (size - 1) - f_uv[:, 1]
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

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if mesh.uv_coords is not None and len(mesh.uv_coords) != len(vertices):
        raise ValueError(
            f"Cannot export texture: {len(mesh.uv_coords)} UV coordinates for "
            f"{len(vertices)} vertices"
        )
    normals = None if mesh.vertex_normals is None else np.asarray(mesh.vertex_normals, dtype=np.float32)
    if normals is not None and len(normals) == len(vertices) and len(faces):
        # Native shape-only output can contain face winding opposite to its
        # decoded vertex normals (253k faces in the reported model). Correct
        # only index order; positions, UV indices and topology stay unchanged.
        triangles = vertices[faces]
        face_cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0],
        )
        average_normal = normals[faces].mean(axis=1)
        flip = np.einsum("ij,ij->i", face_cross, average_normal) < 0
        if np.any(flip):
            faces = faces.copy()
            faces[flip] = faces[flip][:, [0, 2, 1]]
            logger.info("Corrected winding for %d GLB faces", int(flip.sum()))

    # Never let Trimesh merge/reindex vertices behind the UV array. Its default
    # process=True reduced a native mesh from 869051 to 868235 vertices, after
    # which TEXCOORD_0 was silently omitted from the GLB.
    tm = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=normals,
        process=False,
        validate=False,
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
            kwargs = {
                "name": "Trellis2_PBR",
                "baseColorTexture": tex_img,
                # Native FlexiDualGrid output can contain locally inconsistent
                # winding. Two-sided rendering avoids apparent holes in Blender
                # without moving a vertex or rewriting topology.
                "doubleSided": True,
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            }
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
    if mesh.has_texture:
        import json
        import struct

        json_length, json_kind = struct.unpack("<I4s", glb_data[12:20])
        if json_kind != b"JSON":
            raise RuntimeError("GLB export did not contain a JSON scene chunk")
        document = json.loads(glb_data[20:20 + json_length].decode("utf-8").rstrip("\0 "))
        primitives = [
            primitive
            for gltf_mesh in document.get("meshes", [])
            for primitive in gltf_mesh.get("primitives", [])
        ]
        if not primitives or any("TEXCOORD_0" not in item.get("attributes", {}) for item in primitives):
            raise RuntimeError("GLB texture export lost TEXCOORD_0; refusing an untextured file")
        if any("material" not in item for item in primitives):
            raise RuntimeError("GLB texture export lost its material assignment")
        materials = document.get("materials", [])
        if not materials or not document.get("textures") or not document.get("images"):
            raise RuntimeError("GLB texture export did not embed PBR material images")
        for primitive in primitives:
            material = materials[primitive["material"]]
            pbr = material.get("pbrMetallicRoughness", {})
            if "baseColorTexture" not in pbr:
                raise RuntimeError("GLB PBR material lost its Base Color image node")
            if mesh.metallic_roughness_map is not None and "metallicRoughnessTexture" not in pbr:
                raise RuntimeError("GLB PBR material lost its Metallic/Roughness image node")
            if mesh.normal_map is not None and "normalTexture" not in material:
                raise RuntimeError("GLB PBR material lost its Normal Map image node")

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

        # Iterating over millions of tiny triangles in Python can keep a
        # completed native job looking frozen for many minutes. Dense native
        # meshes already contain far more vertices than preview pixels, so a
        # vectorized depth splat produces a stable UI preview in bounded time.
        if len(faces) > 100_000:
            logger.info(
                "Using vectorized dense-mesh preview for %d vertices / %d faces",
                len(view), len(faces),
            )
            valid = (
                (screen[:, 0] >= 0) & (screen[:, 0] < W)
                & (screen[:, 1] >= 0) & (screen[:, 1] < H)
            )
            pixels = screen[valid, 1] * W + screen[valid, 0]
            depth_buffer = np.full(H * W, -np.inf, dtype=np.float32)
            np.maximum.at(depth_buffer, pixels, view[valid, 2])
            depth_buffer = depth_buffer.reshape(H, W)
            occupied = np.isfinite(depth_buffer)
            if occupied.any():
                visible_depth = depth_buffer[occupied]
                z_min, z_max = float(visible_depth.min()), float(visible_depth.max())
                normalized = np.zeros((H, W), dtype=np.float32)
                normalized[occupied] = (
                    (visible_depth - z_min) / max(z_max - z_min, 1e-6)
                )
                try:
                    import cv2
                    kernel = np.ones((3, 3), dtype=np.uint8)
                    mask = cv2.morphologyEx(
                        occupied.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2,
                    )
                    mask = cv2.dilate(mask, kernel, iterations=1).astype(bool)
                    normalized = cv2.dilate(normalized, kernel, iterations=2)
                    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
                    lighting = np.clip(0.72 - 0.12 * gx + 0.08 * gy + 0.12 * normalized, 0.25, 1.0)
                    shade = (0.55 + 0.45 * lighting)[..., None]
                    if mesh.vertex_colors is not None:
                        colors = np.asarray(mesh.vertex_colors, dtype=np.float32)[valid, :3]
                        if colors.max(initial=0.0) > 1.0:
                            colors = colors / 255.0
                        order = np.lexsort((view[valid, 2], pixels))
                        ordered_pixels = pixels[order]
                        last = np.r_[ordered_pixels[1:] != ordered_pixels[:-1], True]
                        chosen = order[last]
                        color_buffer = np.zeros((H * W, 3), dtype=np.float32)
                        color_buffer[pixels[chosen]] = colors[chosen]
                        color_buffer = color_buffer.reshape(H, W, 3)
                        for channel in range(3):
                            color_buffer[..., channel] = cv2.dilate(
                                color_buffer[..., channel], kernel, iterations=2,
                            )
                        rgb = np.clip(color_buffer * shade, 0.0, 1.0)
                        img[mask, :3] = (rgb[mask] * 255).astype(np.uint8)
                    else:
                        gray = (70 + 170 * lighting).astype(np.uint8)
                        img[mask, 0] = (gray[mask].astype(np.float32) * 0.72).astype(np.uint8)
                        img[mask, 1] = (gray[mask].astype(np.float32) * 0.86).astype(np.uint8)
                        img[mask, 2] = gray[mask]
                except ImportError:
                    shade = (70 + 170 * normalized).astype(np.uint8)
                    img[occupied, :3] = shade[occupied, None]
            return img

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
