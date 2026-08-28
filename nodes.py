"""ComfyUI custom nodes for Trellis2-GGUF image-to-3D pipeline.

Modular, production-ready nodes that can be connected flexibly in ComfyUI:
- Model Loading & Preflight
- Image Preprocessing & DINOv3 Encoding
- Shape Generation (Stage 1 & 2)
- Texture Generation (Stage 3 SLAT)
- High-Fidelity Photo-Matched Texture Projection & PBR Baking
- UV Unwrapping & PBR Material Adjustment
- Post-processing & GLB / OBJ Export
"""

from __future__ import annotations

import json
import importlib
import logging
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import cv2

try:
    from .trellis2_model_manager import Trellis2ModelManager, Trellis2ModelBundle
except ImportError:
    from trellis2_model_manager import Trellis2ModelManager, Trellis2ModelBundle

logger = logging.getLogger("Trellis2.Nodes")


def _runtime_module(name: str):
    """Import bundled runtime under both Comfy package and standalone execution."""
    if __package__:
        return importlib.import_module(f".trellis2_gguf.{name}", package=__package__)
    return importlib.import_module(f"trellis2_gguf.{name}")

# ---------------------------------------------------------------------------
# Custom types for ComfyUI connections
# ---------------------------------------------------------------------------
TRELLIS2_BUNDLE_TYPE = "TRELLIS2_BUNDLE"
TRELLIS2_IMAGE_FEATURES_TYPE = "TRELLIS2_IMG_FEAT"
TRELLIS2_SPARSE_STRUCTURE_TYPE = "TRELLIS2_SPARSE"
TRELLIS2_SHAPE_LATENTS_TYPE = "TRELLIS2_SHAPE_LAT"
TRELLIS2_MESH_TYPE = "TRELLIS2_MESH"


# =====================================================================
# Node 1: Trellis2 Model Optimizer / Loader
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


class Trellis2Preflight:
    """Validate assets and checkpoint compatibility before generation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bundle": (TRELLIS2_BUNDLE_TYPE,)},
                "optional": {"verify_decoder_weights": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = (TRELLIS2_BUNDLE_TYPE, "BOOLEAN", "STRING")
    RETURN_NAMES = ("validated_bundle", "ready", "report")
    FUNCTION = "check"
    CATEGORY = "Trellis2-GGUF"

    def check(self, bundle, verify_decoder_weights=True):
        validate_bundle = _runtime_module("preflight").validate_bundle
        report = validate_bundle(bundle, verify_decoder_weights=verify_decoder_weights)
        lines = [f"runtime: {report['runtime']}"]
        for item in report["checks"]:
            lines.append(f"[{'OK' if item['ok'] else 'FAIL'}] {item['name']}: {item['detail']}")
        text = "\n".join(lines)
        if not report["ok"]:
            failed = [item["name"] for item in report["checks"] if not item["ok"]]
            raise RuntimeError("Trellis2 production preflight failed: " + ", ".join(failed) + "\n" + text)
        return (bundle, True, text)


# =====================================================================
# Node 2: Trellis2 Image Preprocessor (Background Removal & Centering)
# =====================================================================

class Trellis2ImagePreprocessor:
    """Preprocess input images for optimal 3D reconstruction and sharp texturing.

    Features:
    - SOTA AI background removal using RMBG-2.0 in FP16 from /media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0/model.safetensors
    - Flexible device selection: CUDA (FP16 fast & low VRAM) or CPU
    - Optional external mask input from ANY ComfyUI segmenter node (SAM2, Florence2, LayerMask, etc.)
    - Automatic bounding box detection, centering, square padding, and 512x512 standardization.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "device": (("cuda", "cpu", "auto"), {"default": "cuda"}),
            },
            "optional": {
                "mask": ("MASK",),
                "resolution": (("original (Source/1024)", 1024, 2048, 512), {"default": "original (Source/1024)"}),
                "threshold": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.01}),
                "padding_percent": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 0.40, "step": 0.02}),
                "smooth_edges": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("processed_image", "mask")
    FUNCTION = "preprocess"
    CATEGORY = "Trellis2-GGUF"

    def preprocess(
        self,
        image,
        device="cuda",
        mask=None,
        resolution="original (Source/1024)",
        threshold=0.50,
        padding_percent=0.10,
        smooth_edges=True,
    ):
        extract_smart_foreground = _runtime_module("bg_remover").extract_smart_foreground

        res_str = "original"
        if isinstance(resolution, (int, float)):
            res_str = str(int(resolution))
        elif "1024" in str(resolution) and "original" not in str(resolution).lower():
            res_str = "1024"
        elif "2048" in str(resolution):
            res_str = "2048"
        elif "512" in str(resolution):
            res_str = "512"

        out_img, out_mask = extract_smart_foreground(
            image=image,
            external_mask=mask,
            device=device,
            target_resolution=res_str,
            threshold=threshold,
            padding_percent=padding_percent,
            smooth_edges=smooth_edges,
        )

        return (out_img, out_mask)


# =====================================================================
# Node 3: Trellis2 Image Encoder (DINOv3)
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
        DINOv3Encoder = _runtime_module("vision_encoder").DINOv3Encoder
        memory_manager = _runtime_module("memory_manager")
        auto_device, clear_gpu_cache = memory_manager.auto_device, memory_manager.clear_gpu_cache

        vision_path = bundle.get("shared_assets", {}).get("vision_encoder")
        if not vision_path or not Path(vision_path).exists():
            raise FileNotFoundError(
                "DINOv3 vision encoder not found. "
                "Make sure 'include_shared_assets' is enabled in Model Optimizer."
            )

        if device == "auto":
            dev = auto_device(1200 * 1024 * 1024, prefer_gpu=True)
        else:
            dev = torch.device(device)

        logger.info("Loading DINOv3 encoder on %s", dev)
        t0 = time.time()

        encoder = DINOv3Encoder(vision_path, device=dev)

        img_tensor = image[0]
        if img_tensor.ndim == 3 and img_tensor.shape[-1] in (3, 4):
            img_tensor = img_tensor[:, :, :3].permute(2, 0, 1)

        features = encoder.encode(img_tensor)

        encoder.unload()
        del encoder
        clear_gpu_cache()

        elapsed = time.time() - t0
        logger.info("Image encoded in %.1fs. Features shape: %s", elapsed, features.shape)
        return (features.cpu(),)


# =====================================================================
# Node 4: Trellis2 Sparse Structure Generation (Stage 1)
# =====================================================================

class Trellis2SparseStructure:
    """Generate sparse 3D structure from image features (Stage 1).

    Creates a 3D sparse lattice indicating occupied voxel regions.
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
                "debug_fallback": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = (TRELLIS2_SPARSE_STRUCTURE_TYPE,)
    RETURN_NAMES = ("sparse_structure",)
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(self, bundle, image_features, steps=12, guidance_strength=7.5, seed=0, debug_fallback=False):
        Trellis2Pipeline = _runtime_module("pipelines.trellis2_pipeline").Trellis2Pipeline
        pipeline = Trellis2Pipeline.from_bundle(bundle, debug_fallback=debug_fallback)
        sparse = pipeline.run_sparse_structure(
            image_features,
            seed=seed,
            steps=steps,
            guidance_strength=guidance_strength,
        )
        logger.info(pipeline.summary())
        return (sparse.cpu(),)


# =====================================================================
# Node 5: Trellis2 Shape Generation (1 Node to Generate Shape)
# =====================================================================

class Trellis2ShapeGeneration:
    """Generate 3D Shape from image features (Stage 2).

    Produces geometric shape latents and a clean triangle mesh.
    If 'sparse_structure' is not connected, it automatically executes
    Stage 1 Sparse Structure internally!
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (TRELLIS2_BUNDLE_TYPE,),
                "image_features": (TRELLIS2_IMAGE_FEATURES_TYPE,),
            },
            "optional": {
                "sparse_structure": (TRELLIS2_SPARSE_STRUCTURE_TYPE,),
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "guidance_strength": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.5}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
                "smooth_mesh": ("BOOLEAN", {"default": True}),
                "debug_fallback": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = (TRELLIS2_SHAPE_LATENTS_TYPE, TRELLIS2_MESH_TYPE)
    RETURN_NAMES = ("shape_latents", "mesh")
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(
        self, bundle, image_features,
        sparse_structure=None,
        steps=12, guidance_strength=7.5, seed=0,
        smooth_mesh=True, debug_fallback=False,
    ):
        Trellis2Pipeline = _runtime_module("pipelines.trellis2_pipeline").Trellis2Pipeline
        pipeline = Trellis2Pipeline.from_bundle(bundle, debug_fallback=debug_fallback)

        # Automatically execute Stage 1 if sparse_structure is omitted
        if sparse_structure is None:
            logger.info("sparse_structure not connected: running Stage 1 automatically...")
            sparse_structure = pipeline.run_sparse_structure(
                image_features, seed=seed, steps=steps, guidance_strength=guidance_strength
            )

        shape_latents, mesh = pipeline.run_shape_generation(
            image_features, sparse_structure,
            seed=seed, steps=steps, guidance_strength=guidance_strength,
        )

        if smooth_mesh:
            post_process_mesh = _runtime_module("mesh_utils").post_process_mesh
            mesh = post_process_mesh(mesh, do_smooth=True, smooth_iterations=2, do_fill_holes=True)

        logger.info("Shape Generation Complete: %d vertices, %d faces", mesh.num_vertices, mesh.num_faces)
        return (shape_latents, mesh)


# =====================================================================
# Node 6: Trellis2 Texture Generation (1 Node to Generate 3D Texture)
# =====================================================================

class Trellis2TextureGeneration:
    """Generate 3D PBR materials from shape latents and image features (Stage 3).

    Produces textured 3D mesh with decoded PBR material channels.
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
                "debug_fallback": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("textured_mesh",)
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF"

    def generate(
        self, bundle, image_features, shape_latents, mesh,
        steps=12, guidance_strength=1.0, seed=0, debug_fallback=False,
    ):
        Trellis2Pipeline = _runtime_module("pipelines.trellis2_pipeline").Trellis2Pipeline
        pipeline = Trellis2Pipeline.from_bundle(bundle, debug_fallback=debug_fallback)
        textured_mesh = pipeline.run_texture_generation(
            image_features, shape_latents, mesh,
            seed=seed, steps=steps, guidance_strength=guidance_strength,
        )
        logger.info("Texture Generation Complete: %s", textured_mesh.summary())
        return (textured_mesh,)


# =====================================================================
# Node 7: Trellis2 Texture Projector / Enhancer (Photo-Matching & Crisp Textures)
# =====================================================================

class Trellis2TextureProjector:
    """Enhance and project high-resolution input image directly onto 3D Mesh.

    Solves blurry textures by projecting the sharp original photo with
    angle attenuation, generating normal maps from image gradients for
    micro-relief, and baking full PBR texture maps (BaseColor, Normal, MR).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
                "image": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK",),
                "atlas_size": ((1024, 2048, 4096, 512), {"default": 1024}),
                "projection_blend": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sharpness_boost": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 2.0, "step": 0.05}),
                "generate_normal_map": ("BOOLEAN", {"default": True}),
                "normal_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1}),
                "roughness_default": ("FLOAT", {"default": 0.50, "min": 0.04, "max": 1.0, "step": 0.05}),
                "metallic_default": ("FLOAT", {"default": 0.00, "min": 0.0, "max": 1.0, "step": 0.05}),
                "ambient_occlusion": ("BOOLEAN", {"default": True}),
                "edge_dilation": ("INT", {"default": 6, "min": 0, "max": 20}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE, "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("enhanced_mesh", "albedo_texture", "normal_texture", "metallic_roughness_texture")
    FUNCTION = "enhance_texture"
    CATEGORY = "Trellis2-GGUF"

    def enhance_texture(
        self, mesh, image, mask=None,
        atlas_size=1024, projection_blend=0.85, sharpness_boost=0.35,
        generate_normal_map=True, normal_strength=1.0,
        roughness_default=0.50, metallic_default=0.00,
        ambient_occlusion=True, edge_dilation=6,
    ):
        project_image_to_mesh_texture = _runtime_module("mesh_utils").project_image_to_mesh_texture

        enhanced_mesh, base_color, normal_map, mr_map = project_image_to_mesh_texture(
            mesh=mesh,
            image=image,
            mask=mask,
            atlas_size=atlas_size,
            projection_blend=projection_blend,
            sharpness_boost=sharpness_boost,
            generate_normal_map=generate_normal_map,
            normal_strength=normal_strength,
            roughness_default=roughness_default,
            metallic_default=metallic_default,
            ambient_occlusion=ambient_occlusion,
            edge_dilation=edge_dilation,
        )

        # Convert outputs to ComfyUI standard IMAGE tensor format: [1, H, W, 3] in [0, 1]
        albedo_t = torch.from_numpy(base_color[..., :3]).unsqueeze(0).float()
        normal_t = torch.from_numpy(normal_map).unsqueeze(0).float()
        mr_t = torch.from_numpy(mr_map).unsqueeze(0).float()

        logger.info("Texture Enhancement Complete: atlas=%dx%d", atlas_size, atlas_size)
        return (enhanced_mesh, albedo_t, normal_t, mr_t)


# =====================================================================
# Node 8: Trellis2 Skin Texture Refiner (Photorealistic Skin & Pores)
# =====================================================================

class Trellis2SkinTextureRefiner:
    """Refine and beautify skin textures for ultra-realistic human 3D models.

    Preserves 3D mesh geometry and original PBR materials on clothing,
    hair, eyes, and lips while applying:
    - High-frequency skin pore & micro-detail extraction from the source photo
    - Subsurface Scattering (SSS) light diffusion to eliminate artificial plastic sheen
    - Anatomically realistic skin roughness mapping (0.45 - 0.58)
    - Feature protection: eyes, hair, lips, clothes, and back-facing polygons
    - Physically-based micro-pore normal map strictly on skin (no fake global Sobel)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
                "image": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK",),
                "pore_detail_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05}),
                "subsurface_softness": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05}),
                "skin_roughness": ("FLOAT", {"default": 0.52, "min": 0.20, "max": 0.85, "step": 0.02}),
                "protect_features": ("BOOLEAN", {"default": True}),
                "micro_normal_strength": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE, "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("refined_mesh", "albedo_texture", "normal_texture", "metallic_roughness_texture")
    FUNCTION = "refine_skin"
    CATEGORY = "Trellis2-GGUF"

    def refine_skin(
        self,
        mesh,
        image,
        mask=None,
        pore_detail_strength=0.85,
        subsurface_softness=0.40,
        skin_roughness=0.52,
        protect_features=True,
        micro_normal_strength=0.60,
    ):
        refine_skin_texture = _runtime_module("skin_refiner").refine_skin_texture

        refined_mesh, albedo, normal_map, mr_map = refine_skin_texture(
            mesh=mesh,
            image=image,
            mask=mask,
            pore_detail_strength=pore_detail_strength,
            subsurface_softness=subsurface_softness,
            skin_roughness=skin_roughness,
            protect_features=protect_features,
            micro_normal_strength=micro_normal_strength,
        )

        albedo_t = torch.from_numpy(albedo[..., :3]).unsqueeze(0).float()
        normal_t = torch.from_numpy(normal_map).unsqueeze(0).float()
        mr_t = torch.from_numpy(mr_map).unsqueeze(0).float()

        return (refined_mesh, albedo_t, normal_t, mr_t)


# =====================================================================
# Node 9: Trellis2 UV Unwrap
# =====================================================================

class Trellis2UVUnwrap:
    """Generate or optimize UV coordinates for a 3D mesh."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "method": (("smart_project", "box_project", "spherical", "conformal"), {"default": "smart_project"}),
                "atlas_size": ((1024, 2048, 4096), {"default": 1024}),
                "padding": ("INT", {"default": 4, "min": 0, "max": 32}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "unwrap"
    CATEGORY = "Trellis2-GGUF"

    def unwrap(self, mesh, method="smart_project", atlas_size=1024, padding=4):
        smart_unwrap_uv = _runtime_module("mesh_utils").smart_unwrap_uv
        unwrapped = smart_unwrap_uv(mesh, atlas_size=atlas_size, method=method, padding=padding)
        return (unwrapped,)


# =====================================================================
# Node 9: Trellis2 PBR Material Adjust
# =====================================================================

class Trellis2PBRMaterialAdjust:
    """Fine-tune PBR metallic, roughness, normal depth, and color tones."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "metallic_multiplier": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "roughness_multiplier": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "normal_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1}),
                "brightness": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}),
                "contrast": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = (TRELLIS2_MESH_TYPE,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "adjust_material"
    CATEGORY = "Trellis2-GGUF"

    def adjust_material(
        self, mesh,
        metallic_multiplier=1.0, roughness_multiplier=1.0, normal_strength=1.0,
        brightness=1.0, contrast=1.0, saturation=1.0,
    ):
        enhance_mesh_pbr_material = _runtime_module("mesh_utils").enhance_mesh_pbr_material
        adjusted = enhance_mesh_pbr_material(
            mesh,
            metallic_multiplier=metallic_multiplier,
            roughness_multiplier=roughness_multiplier,
            normal_strength=normal_strength,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
        )
        return (adjusted,)


# =====================================================================
# Node 10: Trellis2 Mesh Extract (Marching Cubes)
# =====================================================================

class Trellis2MeshExtract:
    """Extract a triangle mesh from sparse structure using marching cubes."""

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
        extract_mesh_from_voxels = _runtime_module("mesh_utils").extract_mesh_from_voxels
        SparseLatent = _runtime_module("representations").SparseLatent

        if isinstance(sparse_structure, SparseLatent):
            grid = sparse_structure.to_occupancy()[0].detach().cpu().numpy()
        elif isinstance(sparse_structure, torch.Tensor):
            grid = sparse_structure[0].detach().cpu().numpy()
        else:
            grid = sparse_structure

        mesh = extract_mesh_from_voxels(grid, threshold=threshold)
        return (mesh,)


# =====================================================================
# Node 11: Trellis2 Mesh Post-Process (Smooth, Hole-fill, Simplify)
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
        post_process_mesh = _runtime_module("mesh_utils").post_process_mesh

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
# Node 12: Trellis2 GLB Export
# =====================================================================

class Trellis2GLBExport:
    """Export a 3D mesh with PBR textures to binary GLB format."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "trellis2_model"}),
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("file_path", "preview")
    FUNCTION = "export"
    CATEGORY = "Trellis2-GGUF"
    OUTPUT_NODE = True

    def export(self, mesh, filename_prefix="trellis2_model", output_dir=""):
        mesh_utils = _runtime_module("mesh_utils")
        export_glb, render_preview = mesh_utils.export_glb, mesh_utils.render_preview

        if not output_dir:
            try:
                import folder_paths
                output_dir = folder_paths.get_output_directory()
            except ImportError:
                output_dir = str(Path.cwd() / "output")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())
        filename = f"{filename_prefix}_{timestamp}.glb"
        output_path = output_dir / filename

        file_path = export_glb(mesh, output_path)

        preview_np = render_preview(mesh, image_size=(512, 512))
        if preview_np.dtype == np.uint8:
            preview_np = preview_np.astype(np.float32) / 255.0
        preview_tensor = torch.from_numpy(preview_np).unsqueeze(0)
        if preview_tensor.shape[-1] == 4:
            preview_tensor = preview_tensor[:, :, :, :3]

        logger.info("GLB exported: %s", file_path)
        return (file_path, preview_tensor)


# =====================================================================
# Node 13: Trellis2 Preview 3D (Interactive 3D View Node)
# =====================================================================

class Trellis2Preview3D:
    """Interactive 3D viewport preview node for ComfyUI.

    Accepts a 3D mesh or a GLB/OBJ model file path, generates an interactive
    3D viewport in ComfyUI, and outputs the file path and render preview.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "mesh": (TRELLIS2_MESH_TYPE,),
                "model_file": ("STRING", {"default": "", "forceInput": True}),
                "filename_prefix": ("STRING", {"default": "trellis2_preview"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("file_path", "preview")
    FUNCTION = "preview_3d"
    CATEGORY = "Trellis2-GGUF"
    OUTPUT_NODE = True

    def preview_3d(self, mesh=None, model_file="", filename_prefix="trellis2_preview"):
        mesh_utils = _runtime_module("mesh_utils")
        export_glb, render_preview = mesh_utils.export_glb, mesh_utils.render_preview

        try:
            import folder_paths
            output_dir = Path(folder_paths.get_output_directory())
        except ImportError:
            output_dir = Path.cwd() / "output"

        output_dir.mkdir(parents=True, exist_ok=True)

        if mesh is not None:
            timestamp = int(time.time())
            filename = f"{filename_prefix}_{timestamp}.glb"
            output_path = output_dir / filename
            file_path = export_glb(mesh, output_path)

            preview_np = render_preview(mesh, image_size=(512, 512))
            if preview_np.dtype == np.uint8:
                preview_np = preview_np.astype(np.float32) / 255.0
            preview_tensor = torch.from_numpy(preview_np).unsqueeze(0)
            if preview_tensor.shape[-1] == 4:
                preview_tensor = preview_tensor[:, :, :, :3]
        elif model_file and Path(model_file).exists():
            file_path = str(Path(model_file).resolve())
            filename = Path(model_file).name
            preview_tensor = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
        else:
            raise ValueError("Trellis2Preview3D requires either a 'mesh' input or a valid 'model_file' path.")

        logger.info("3D Preview active for: %s", file_path)
        return {"ui": {"model_file": [filename], "files": [{"filename": filename, "subfolder": "", "type": "output"}]}, "result": (file_path, preview_tensor)}


# =====================================================================
# Node 14: Trellis2 OBJ Export
# =====================================================================

class Trellis2OBJExport:
    """Export a 3D mesh with MTL and high-res PNG textures to Wavefront OBJ format."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TRELLIS2_MESH_TYPE,),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "trellis2_model"}),
                "output_dir": ("STRING", {"default": ""}),
                "save_textures": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("file_path", "preview")
    FUNCTION = "export"
    CATEGORY = "Trellis2-GGUF"
    OUTPUT_NODE = True

    def export(self, mesh, filename_prefix="trellis2_model", output_dir="", save_textures=True):
        mesh_utils = _runtime_module("mesh_utils")
        export_obj, render_preview = mesh_utils.export_obj, mesh_utils.render_preview

        if not output_dir:
            try:
                import folder_paths
                output_dir = folder_paths.get_output_directory()
            except ImportError:
                output_dir = str(Path.cwd() / "output")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())
        filename = f"{filename_prefix}_{timestamp}.obj"
        output_path = output_dir / filename

        file_path = export_obj(mesh, output_path, save_textures=save_textures)

        preview_np = render_preview(mesh, image_size=(512, 512))
        if preview_np.dtype == np.uint8:
            preview_np = preview_np.astype(np.float32) / 255.0
        preview_tensor = torch.from_numpy(preview_np).unsqueeze(0)
        if preview_tensor.shape[-1] == 4:
            preview_tensor = preview_tensor[:, :, :, :3]

        logger.info("OBJ exported: %s", file_path)
        return (file_path, preview_tensor)


# =====================================================================
# Native production pipeline (legacy / high-speed monolithic runners)
# =====================================================================

class Trellis2NativeProduction:
    """End-to-end production path backed by trellis.cpp and O-Voxel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
                "quantization": (("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"), {"default": "Q4_K_M"}),
                "download_missing": ("BOOLEAN", {"default": True}),
                "atlas_size": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 512}),
                "max_tokens": ("INT", {"default": 8192, "min": 1024, "max": 16384, "step": 1024}),
                "background_removal": (("birefnet", "threshold"), {"default": "birefnet"}),
                "uv_mode": (("xatlas", "box"), {"default": "xatlas"}),
                "filename_prefix": ("STRING", {"default": "trellis2_native"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "preview", "production_summary")
    FUNCTION = "generate"
    CATEGORY = "Trellis2-GGUF/Production"
    OUTPUT_NODE = True

    def generate(
        self, image, seed=42, quantization="Q4_K_M", download_missing=True,
        atlas_size=1024, max_tokens=8192,
        background_removal="birefnet", uv_mode="xatlas",
        filename_prefix="trellis2_native",
    ):
        run_native = _runtime_module("native_backend").run_native_image_to_3d
        try:
            import folder_paths
            output_dir = folder_paths.get_output_directory()
        except ImportError:
            output_dir = str(Path.cwd() / "output")
        return run_native(
            image=image,
            output_dir=output_dir,
            filename_prefix=filename_prefix,
            seed=seed,
            quantization=quantization,
            download_missing=download_missing,
            resolution=512,
            atlas_size=atlas_size,
            max_tokens=max_tokens,
            background_removal=background_removal,
            uv_mode=uv_mode,
        )


class Trellis2IlintarQ4Native(Trellis2NativeProduction):
    """Direct native runner for ilintar/trellis2-gguf/q4 filenames."""

    def generate(self, image, seed=42, quantization="Q4_K_M", download_missing=False,
                 atlas_size=1024, max_tokens=8192,
                 background_removal="birefnet", uv_mode="xatlas",
                 filename_prefix="ilintar_q4"):
        run_native = _runtime_module("native_backend").run_native_image_to_3d
        try:
            import folder_paths
            output_dir = folder_paths.get_output_directory()
        except ImportError:
            output_dir = str(Path.cwd() / "output")
        try:
            import folder_paths
            ilintar_models = Path(folder_paths.models_dir) / "trellis2-ilintar-q4" / "q4"
            runtime_root = Path(folder_paths.models_dir) / "trellis2-native"
        except ImportError:
            ilintar_models = Path("models") / "trellis2-ilintar-q4" / "q4"
            runtime_root = Path("models") / "trellis2-native"
        return run_native(
            image=image, output_dir=output_dir, filename_prefix=filename_prefix, root=runtime_root,
            seed=seed, quantization=quantization, download_missing=download_missing,
            native_models_only=True, resolution=512, atlas_size=atlas_size,
            require_ilintar_q4=True,
            native_models_dir=ilintar_models,
            max_tokens=max_tokens, background_removal=background_removal, uv_mode=uv_mode,
        )


# =====================================================================
# Node Registration
# =====================================================================

NODE_CLASS_MAPPINGS: Dict[str, object] = {
    "Trellis2ModelOptimizer": Trellis2ModelOptimizer,
    "Trellis2Preflight": Trellis2Preflight,
    "Trellis2ImagePreprocessor": Trellis2ImagePreprocessor,
    "Trellis2ImageEncoder": Trellis2ImageEncoder,
    "Trellis2SparseStructure": Trellis2SparseStructure,
    "Trellis2ShapeGeneration": Trellis2ShapeGeneration,
    "Trellis2TextureGeneration": Trellis2TextureGeneration,
    "Trellis2TextureProjector": Trellis2TextureProjector,
    "Trellis2SkinTextureRefiner": Trellis2SkinTextureRefiner,
    "Trellis2UVUnwrap": Trellis2UVUnwrap,
    "Trellis2PBRMaterialAdjust": Trellis2PBRMaterialAdjust,
    "Trellis2MeshExtract": Trellis2MeshExtract,
    "Trellis2MeshPostProcess": Trellis2MeshPostProcess,
    "Trellis2GLBExport": Trellis2GLBExport,
    "Trellis2OBJExport": Trellis2OBJExport,
    "Trellis2Preview3D": Trellis2Preview3D,
    "Trellis2NativeProduction": Trellis2NativeProduction,
    "Trellis2NativeProductionV2": Trellis2NativeProduction,
    "Trellis2IlintarQ4Native": Trellis2IlintarQ4Native,
    # Aliases
    "Trellis2GGUFLoader": Trellis2ModelOptimizer,
    "Trellis2TextureEnhancer": Trellis2TextureProjector,
    "Trellis2SkinRefiner": Trellis2SkinTextureRefiner,
    "Trellis2View3D": Trellis2Preview3D,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "Trellis2ModelOptimizer": "Trellis-2 GGUF Model Optimizer",
    "Trellis2Preflight": "Trellis-2 Production Preflight",
    "Trellis2ImagePreprocessor": "Trellis-2 Image Preprocessor (Background & Crop)",
    "Trellis2ImageEncoder": "Trellis-2 Image Encoder (DINOv3)",
    "Trellis2SparseStructure": "Trellis-2 Sparse Structure (Stage 1)",
    "Trellis2ShapeGeneration": "Trellis-2 Shape Generation (Stage 2)",
    "Trellis2TextureGeneration": "Trellis-2 Texture Generation (Stage 3)",
    "Trellis2TextureProjector": "Trellis-2 Texture Projector & PBR Baker (Ultra Crisp)",
    "Trellis2TextureEnhancer": "Trellis-2 Texture Enhancer",
    "Trellis2SkinTextureRefiner": "Trellis-2 Skin Texture Refiner (Realistic Skin & Pores)",
    "Trellis2SkinRefiner": "Trellis-2 Skin Refiner",
    "Trellis2UVUnwrap": "Trellis-2 UV Unwrap",
    "Trellis2PBRMaterialAdjust": "Trellis-2 PBR Material Adjust",
    "Trellis2MeshExtract": "Trellis-2 Mesh Extract",
    "Trellis2MeshPostProcess": "Trellis-2 Mesh Post-Process",
    "Trellis2GLBExport": "Trellis-2 GLB Export",
    "Trellis2OBJExport": "Trellis-2 OBJ Export",
    "Trellis2Preview3D": "Trellis-2 View 3D / Preview 3D",
    "Trellis2View3D": "Trellis-2 View 3D (Interactive Viewport)",
    "Trellis2NativeProduction": "Trellis-2 Native Production (O-Voxel + PBR)",
    "Trellis2NativeProductionV2": "Trellis-2 Native Production V2 (Aero-Ex)",
    "Trellis2IlintarQ4Native": "Trellis-2 Native Q4 (ilintar GGUF)",
    "Trellis2GGUFLoader": "Trellis-2 GGUF Model Optimizer (legacy)",
}
