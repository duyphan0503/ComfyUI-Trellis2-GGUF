"""ComfyUI custom nodes for Trellis2-GGUF image-to-3D pipeline.

Eight modular nodes that can be connected in ComfyUI to create
flexible image-to-3D workflows using GGUF-quantized models.
"""

from __future__ import annotations

import json
import logging
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

try:
    from .trellis2_model_manager import Trellis2ModelManager, Trellis2ModelBundle
except ImportError:
    from trellis2_model_manager import Trellis2ModelManager, Trellis2ModelBundle

logger = logging.getLogger("Trellis2.Nodes")

# ---------------------------------------------------------------------------
# Custom types for ComfyUI connections
# ---------------------------------------------------------------------------
TRELLIS2_BUNDLE_TYPE = "TRELLIS2_BUNDLE"
TRELLIS2_IMAGE_FEATURES_TYPE = "TRELLIS2_IMG_FEAT"
TRELLIS2_SPARSE_STRUCTURE_TYPE = "TRELLIS2_SPARSE"
TRELLIS2_SHAPE_LATENTS_TYPE = "TRELLIS2_SHAPE_LAT"
TRELLIS2_MESH_TYPE = "TRELLIS2_MESH"


# =====================================================================
# Node 1: Trellis2 Model Optimizer (existing — enhanced)
# =====================================================================

class Trellis2ModelOptimizer:
    """Select and download the right GGUF models for your pipeline.

    Resolves quality presets to specific model files and downloads
    them from the Aero-Ex/Trellis2-GGUF repository.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stage": (
                    Trellis2ModelManager.stage_choices(),
                    {"default": "full"},
                ),
                "quality": (
                    Trellis2ModelManager.quality_choices(),
                    {"default": "fast"},  # Default to fast for 4GB VRAM
                ),
                "backend": (
                    Trellis2ModelManager.backend_choices(),
                    {"default": "auto"},
                ),
                "quantization": (
                    Trellis2ModelManager.quantization_choices(),
                    {"default": "auto"},
                ),
                "precision": (
                    Trellis2ModelManager.precision_choices(),
                    {"default": "auto"},
                ),
                "resolution": (
                    Trellis2ModelManager.resolution_choices(),
                    {"default": "auto"},
                ),
            },
            "optional": {
                "download_missing": ("BOOLEAN", {"default": True}),
                "include_shared_assets": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = (TRELLIS2_BUNDLE_TYPE, "STRING")
    RETURN_NAMES = ("bundle", "summary")
    FUNCTION = "optimize_model"
    CATEGORY = "Trellis2-GGUF"

    def optimize_model(
        self,
        stage,
        quality,
        backend="auto",
        quantization="auto",
        precision="auto",
        resolution="auto",
        download_missing=True,
        include_shared_assets=True,
    ):
        manager = Trellis2ModelManager()
        bundle = manager.build_bundle(
            stage=stage,
            quality=quality,
            backend=backend,
            quantization=quantization,
            precision=precision,
            resolution=resolution,
            download_missing=download_missing,
            include_shared_assets=include_shared_assets,
        )
        return bundle.to_dict(), bundle.summary()


# =====================================================================
# Node 2: Trellis2 Image Encoder
# =====================================================================

class Trellis2ImageEncoder:
    """Encode an input image using DINOv3 vision encoder.

    Extracts dense patch features used to condition all generation stages.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "bundle": (TRELLIS2_BUNDLE_TYPE,),
            },
            "optional": {
                "device": (("auto", "cpu", "cuda"), {"default": "auto"}),
            },
        }

    RETURN_TYPES = (TRELLIS2_IMAGE_FEATURES_TYPE,)
    RETURN_NAMES = ("image_features",)
    FUNCTION = "encode_image"
    CATEGORY = "Trellis2-GGUF"

    def encode_image(self, image, bundle, device="auto"):
        from trellis2_gguf.vision_encoder import DINOv3Encoder
        from trellis2_gguf.memory_manager import auto_device, clear_gpu_cache

        # Get vision encoder path
        vision_path = bundle.get("shared_assets", {}).get("vision_encoder")
        if not vision_path or not Path(vision_path).exists():
            raise FileNotFoundError(
                "DINOv3 vision encoder not found. "
                "Make sure 'include_shared_assets' is enabled in Model Optimizer."
            )

        # Choose device
        if device == "auto":
            # Vision encoder is ~1.1GB, try GPU if possible
            dev = auto_device(1200 * 1024 * 1024, prefer_gpu=True)
        else:
            dev = torch.device(device)

        logger.info("Loading DINOv3 encoder on %s", dev)
        t0 = time.time()

        encoder = DINOv3Encoder(vision_path, device=dev)

        # ComfyUI images are [B, H, W, C] float32 [0, 1]
        img_tensor = image[0]  # Take first image
        if img_tensor.ndim == 3 and img_tensor.shape[-1] in (3, 4):
            # [H, W, C] → [C, H, W]
            img_tensor = img_tensor[:, :, :3].permute(2, 0, 1)

        features = encoder.encode(img_tensor)  # [1, 196, 1024]

        # Cleanup
        encoder.unload()
        del encoder
        clear_gpu_cache()

        elapsed = time.time() - t0
        logger.info(
            "Image encoded in %.1fs. Features shape: %s",
            elapsed, features.shape,
        )

        return (features.cpu(),)


# =====================================================================
# Node 3: Trellis2 Sparse Structure Generation
# =====================================================================

class Trellis2SparseStructure:
    """Generate sparse 3D structure from image features (Stage 1).

    Creates a 3D occupancy grid indicating which voxels are active.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (TRELLIS2_BUNDLE_TYPE,),
                "image_features": (TRELLIS2_IMAGE_FEATURES_TYPE,),
            },
            "optional": {
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "guidance_strength": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.5}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = (TRELLIS2_SPARSE_STRUCTURE_TYPE,)
    RETURN_NAMES = ("sparse_structure",)
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(self, bundle, image_features, steps=12, guidance_strength=7.5, seed=0):
        from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline

        pipeline = Trellis2Pipeline.from_bundle(bundle)
        sparse = pipeline.run_sparse_structure(
            image_features,
            seed=seed,
            steps=steps,
            guidance_strength=guidance_strength,
        )
        return (sparse.cpu(),)


# =====================================================================
# Node 4: Trellis2 Shape Generation
# =====================================================================

class Trellis2ShapeGeneration:
    """Generate 3D shape from image features and sparse structure (Stage 2).

    Produces shape latents and a raw triangle mesh.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (TRELLIS2_BUNDLE_TYPE,),
                "image_features": (TRELLIS2_IMAGE_FEATURES_TYPE,),
                "sparse_structure": (TRELLIS2_SPARSE_STRUCTURE_TYPE,),
            },
            "optional": {
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "guidance_strength": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.5}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = (TRELLIS2_SHAPE_LATENTS_TYPE, TRELLIS2_MESH_TYPE)
    RETURN_NAMES = ("shape_latents", "mesh")
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(
        self, bundle, image_features, sparse_structure,
        steps=12, guidance_strength=7.5, seed=0,
    ):
        from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline

        pipeline = Trellis2Pipeline.from_bundle(bundle)
        shape_latents, mesh = pipeline.run_shape_generation(
            image_features, sparse_structure,
            seed=seed, steps=steps, guidance_strength=guidance_strength,
        )
        return (shape_latents, mesh)


# =====================================================================
# Node 5: Trellis2 Texture Generation
# =====================================================================

class Trellis2TextureGeneration:
    """Generate texture for an existing mesh (Stage 3).

    Applies PBR materials to the mesh based on image and shape conditioning.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (TRELLIS2_BUNDLE_TYPE,),
                "image_features": (TRELLIS2_IMAGE_FEATURES_TYPE,),
                "shape_latents": (TRELLIS2_SHAPE_LATENTS_TYPE,),
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "guidance_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("textured_mesh",)
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(
        self, bundle, image_features, shape_latents, mesh,
        steps=12, guidance_strength=1.0, seed=0,
    ):
        from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline

        pipeline = Trellis2Pipeline.from_bundle(bundle)
        textured_mesh = pipeline.run_texture_generation(
            image_features, shape_latents, mesh,
            seed=seed, steps=steps, guidance_strength=guidance_strength,
        )
        return (textured_mesh,)


# =====================================================================
# Node 6: Trellis2 Mesh Extract
# =====================================================================

class Trellis2MeshExtract:
    """Extract a triangle mesh from sparse structure or shape latents.

    Uses marching cubes for mesh extraction from 3D grids.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sparse_structure": (TRELLIS2_SPARSE_STRUCTURE_TYPE,),
            },
            "optional": {
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "extract"
    CATEGORY = "Trellis2-GGUF"

    def extract(self, sparse_structure, threshold=0.5):
        from trellis2_gguf.mesh_utils import extract_mesh_from_voxels

        if isinstance(sparse_structure, torch.Tensor):
            grid = sparse_structure[0].detach().cpu().numpy()
        else:
            grid = sparse_structure

        mesh = extract_mesh_from_voxels(grid, threshold=threshold)
        return (mesh,)


# =====================================================================
# Node 7: Trellis2 Mesh Post-Process
# =====================================================================

class Trellis2MeshPostProcess:
    """Apply post-processing to a mesh: smooth, fill holes, simplify."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "smooth": ("BOOLEAN", {"default": True}),
                "smooth_iterations": ("INT", {"default": 3, "min": 0, "max": 20}),
                "fill_holes": ("BOOLEAN", {"default": True}),
                "simplify": ("BOOLEAN", {"default": False}),
                "target_faces": ("INT", {"default": 10000, "min": 100, "max": 500000}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "process"
    CATEGORY = "Trellis2-GGUF"

    def process(
        self, mesh,
        smooth=True, smooth_iterations=3,
        fill_holes=True, simplify=False, target_faces=10000,
    ):
        from trellis2_gguf.mesh_utils import post_process_mesh

        processed = post_process_mesh(
            mesh,
            do_smooth=smooth,
            smooth_iterations=smooth_iterations,
            do_fill_holes=fill_holes,
            do_remesh=simplify,
            target_faces=target_faces if simplify else None,
        )
        return (processed,)


# =====================================================================
# Node 8: Trellis2 GLB Export
# =====================================================================

class Trellis2GLBExport:
    """Export a mesh to GLB file format.

    Saves the mesh as a GLB (binary glTF) file and generates a preview image.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "trellis2_output"}),
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("file_path", "preview")
    FUNCTION = "export"
    CATEGORY = "Trellis2-GGUF"
    OUTPUT_NODE = True

    def export(self, mesh, filename_prefix="trellis2_output", output_dir=""):
        from trellis2_gguf.mesh_utils import export_glb, render_preview

        # Determine output directory
        if not output_dir:
            try:
                import folder_paths
                output_dir = folder_paths.get_output_directory()
            except ImportError:
                output_dir = str(Path.cwd() / "output")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique filename
        timestamp = int(time.time())
        filename = f"{filename_prefix}_{timestamp}.glb"
        output_path = output_dir / filename

        file_path = export_glb(mesh, output_path)

        # Generate preview
        preview_np = render_preview(mesh, image_size=(512, 512))
        # Convert to ComfyUI format: [B, H, W, C] float32 [0, 1]
        if preview_np.dtype == np.uint8:
            preview_np = preview_np.astype(np.float32) / 255.0
        preview_tensor = torch.from_numpy(preview_np).unsqueeze(0)
        if preview_tensor.shape[-1] == 4:
            preview_tensor = preview_tensor[:, :, :, :3]  # Drop alpha

        logger.info("GLB exported: %s", file_path)
        return (file_path, preview_tensor)


# =====================================================================
# Node Registration
# =====================================================================

NODE_CLASS_MAPPINGS: Dict[str, object] = {
    "Trellis2ModelOptimizer": Trellis2ModelOptimizer,
    "Trellis2ImageEncoder": Trellis2ImageEncoder,
    "Trellis2SparseStructure": Trellis2SparseStructure,
    "Trellis2ShapeGeneration": Trellis2ShapeGeneration,
    "Trellis2TextureGeneration": Trellis2TextureGeneration,
    "Trellis2MeshExtract": Trellis2MeshExtract,
    "Trellis2MeshPostProcess": Trellis2MeshPostProcess,
    "Trellis2GLBExport": Trellis2GLBExport,
    # Legacy alias
    "Trellis2GGUFLoader": Trellis2ModelOptimizer,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "Trellis2ModelOptimizer": "Trellis-2 GGUF Model Optimizer",
    "Trellis2ImageEncoder": "Trellis-2 Image Encoder (DINOv3)",
    "Trellis2SparseStructure": "Trellis-2 Sparse Structure (Stage 1)",
    "Trellis2ShapeGeneration": "Trellis-2 Shape Generation (Stage 2)",
    "Trellis2TextureGeneration": "Trellis-2 Texture Generation (Stage 3)",
    "Trellis2MeshExtract": "Trellis-2 Mesh Extract",
    "Trellis2MeshPostProcess": "Trellis-2 Mesh Post-Process",
    "Trellis2GLBExport": "Trellis-2 GLB Export",
    "Trellis2GGUFLoader": "Trellis-2 GGUF Model Optimizer (legacy)",
}
