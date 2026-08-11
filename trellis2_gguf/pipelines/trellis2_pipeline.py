"""Trellis2 image-to-3D pipeline orchestration.

Chains the three stages:
1. Sparse Structure Generation (image → 3D occupancy grid)
2. Shape Generation (image + grid → shape latents → mesh)
3. Texture Generation (image + shape → texture latents → textured mesh)

Manages VRAM by loading/unloading models between stages.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..memory_manager import (
    VRAMManager, clear_gpu_cache, model_scope, auto_device, vram_status,
)
from ..sampler import (
    FlowEulerGuidanceIntervalSampler, get_default_sampler_params,
)
from ..transformer import (
    Trellis2DiT, create_model_from_gguf,
    SparseStructureFlowModel, ShapeFlowModel, TextureFlowModel,
)
from ..ops import clear_gguf_caches
from ..slat import (
    SparseStructureDecoder, ShapeDecoder, TextureDecoder, ShapeEncoder,
    load_decoder_weights,
)
from ..mesh_utils import (
    Trellis2Mesh, extract_mesh_from_voxels, extract_mesh_from_shape_tokens,
    post_process_mesh, export_glb, export_obj,
)

logger = logging.getLogger("Trellis2.Pipeline")


class Trellis2Pipeline:
    """Full Trellis2 image-to-3D pipeline.

    Designed for low-VRAM GPUs: models are loaded one at a time and
    offloaded after each stage completes.

    Usage::

        pipeline = Trellis2Pipeline(bundle_dict, pipeline_config)
        
        # Stage 1
        sparse = pipeline.run_sparse_structure(image_features)
        
        # Stage 2
        shape_latents, mesh = pipeline.run_shape_generation(image_features, sparse)
        
        # Stage 3
        textured_mesh = pipeline.run_texture_generation(
            image_features, shape_latents, mesh
        )
        
        # Export
        pipeline.export_glb(textured_mesh, "output.glb")
    """

    def __init__(
        self,
        bundle: Dict[str, Any],
        pipeline_config: Optional[Dict[str, Any]] = None,
    ):
        self.bundle = bundle
        self.config = pipeline_config or {}
        self.vram = VRAMManager(headroom_mb=400)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)

        # Load normalization stats from config
        self._shape_norm = self.config.get("args", {}).get("shape_slat_normalization", {})
        self._tex_norm = self.config.get("args", {}).get("tex_slat_normalization", {})

    @classmethod
    def from_bundle(
        cls,
        bundle: Dict[str, Any],
        config_path: Optional[str | Path] = None,
    ) -> "Trellis2Pipeline":
        """Create pipeline from a Trellis2ModelBundle dict.

        Args:
            bundle: Output from Trellis2ModelOptimizer node
            config_path: Path to pipeline.json (auto-detected from bundle if None)
        """
        config = {}
        if config_path:
            with open(config_path) as f:
                config = json.load(f)
        elif "pipeline_config" in bundle.get("shared_assets", {}):
            cfg_path = bundle["shared_assets"]["pipeline_config"]
            if Path(cfg_path).exists():
                with open(cfg_path) as f:
                    config = json.load(f)

        return cls(bundle, config)

    def _get_sampler_params(self, stage: str) -> Dict[str, Any]:
        """Get sampler parameters from config, falling back to defaults."""
        stage_key = {
            "sparse_structure": "sparse_structure_sampler",
            "shape": "shape_slat_sampler",
            "texture": "tex_slat_sampler",
        }.get(stage, f"{stage}_sampler")

        config_params = (
            self.config.get("args", {}).get(stage_key, {}).get("params", {})
        )
        defaults = get_default_sampler_params(stage)
        defaults.update(config_params)

        # Convert list to tuple for guidance_interval
        if isinstance(defaults.get("guidance_interval"), list):
            defaults["guidance_interval"] = tuple(defaults["guidance_interval"])

        return defaults

    # ----- Stage 1: Sparse Structure Generation ---------------------------

    def run_sparse_structure(
        self,
        image_features: torch.Tensor,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_strength: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
    ) -> torch.Tensor:
        """Stage 1: Generate sparse 3D structure from image features.

        Args:
            image_features: [B, N, D] from DINOv3 encoder
            seed: Random seed
            steps: Override default step count
            guidance_strength: Override default guidance

        Returns:
            [B, D, H, W] binary occupancy grid (64³)
        """
        logger.info("=== Stage 1: Sparse Structure Generation ===")
        logger.info(vram_status())

        params = self._get_sampler_params("sparse_structure")
        if steps is not None:
            params["steps"] = steps
        if guidance_strength is not None:
            params["guidance_strength"] = guidance_strength

        # Get model path from bundle
        model_path = self.bundle.get("assets", {}).get("sparse_structure_flow_model")
        if not model_path:
            raise FileNotFoundError("sparse_structure_flow_model not found in bundle")

        device = self.vram.choose_device(800 * 1024 * 1024)  # ~800MB estimate
        logger.info("Using device: %s for sparse structure model", device)

        # Load model
        model = create_model_from_gguf(
            model_path, model_type="sparse_structure", device=device,
        )
        model.eval()

        # Create noise for 64³ grid: flatten to tokens
        B = image_features.shape[0]
        n_tokens = 64 * 64 * 64 // (8 * 8 * 8)  # compressed tokens
        in_ch = model.in_channels

        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(B, n_tokens, in_ch, device=device)
        features = image_features.to(device)

        # Unconditional features for CFG
        uncond = torch.zeros_like(features)

        # Model wrapper for sampler
        def model_fn(x, t, cond):
            return model(x, t, cond)

        # Sample
        latents = self.sampler.sample(
            model_fn=model_fn,
            noise=noise,
            condition=features,
            uncondition=uncond,
            seed=seed,
            progress_callback=progress_callback,
            **params,
        )

        # Free flow model to release VRAM before loading decoder
        if 'model_fn' in locals():
            del model_fn
        if 'model' in locals():
            # Clear GGUF weight caches BEFORE del to release ~490MB CPU tensors
            clear_gguf_caches(model)
            del model
        if 'noise' in locals():
            del noise
        if 'features' in locals():
            del features
        if 'uncond' in locals():
            del uncond
        clear_gpu_cache()

        # Check allocated CUDA VRAM
        dec_device = device
        if torch.cuda.is_available() and (isinstance(device, torch.device) and device.type == "cuda" or isinstance(device, str) and "cuda" in device):
            allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            logger.info("Allocated CUDA memory after Stage 1 flow model cleanup: %.2f MB", allocated_mb)
            if allocated_mb > 100:
                logger.warning(
                    "CUDA memory allocated (%.2f MB) > 100 MB after flow model cleanup. "
                    "Falling back to CPU for decoder inference to prevent OOM.",
                    allocated_mb
                )
                dec_device = torch.device("cpu")

        # Decode sparse structure
        decoder_path = self.bundle.get("shared_assets", {}).get("structure_decoder")
        if decoder_path and Path(decoder_path).exists():
            decoder = SparseStructureDecoder(in_channels=in_ch)
            load_decoder_weights(decoder, decoder_path, device=dec_device)
            decoder.eval()
            # Reshape latents to 3D grid
            grid_size = int(round(n_tokens ** (1/3)))
            latent_grid = latents.reshape(B, grid_size, grid_size, grid_size, in_ch)
            latent_grid = latent_grid.permute(0, 4, 1, 2, 3).to(dec_device)  # [B, C, D, H, W]
            occupancy = decoder.decode_to_occupancy(latent_grid)
            del decoder
            clear_gpu_cache()
        else:
            # Fallback: use raw latents as occupancy proxy
            logger.warning("No structure decoder found, using raw latent magnitudes")
            occupancy = latents.abs().mean(dim=-1)
            grid_size = int(round(n_tokens ** (1/3)))
            occupancy = occupancy.reshape(B, grid_size, grid_size, grid_size)

        # Cleanup
        if 'latents' in locals():
            del latents
        clear_gpu_cache()
        logger.info("Stage 1 complete. Occupancy shape: %s", occupancy.shape)

        return occupancy

    # ----- Stage 2: Shape Generation --------------------------------------

    def run_shape_generation(
        self,
        image_features: torch.Tensor,
        sparse_structure: torch.Tensor,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_strength: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, Trellis2Mesh]:
        """Stage 2: Generate shape from image + sparse structure.

        Args:
            image_features: [B, N, D] from DINOv3
            sparse_structure: [B, D, H, W] occupancy grid

        Returns:
            (shape_latents, mesh) tuple
        """
        logger.info("=== Stage 2: Shape Generation ===")
        logger.info(vram_status())

        params = self._get_sampler_params("shape")
        if steps is not None:
            params["steps"] = steps
        if guidance_strength is not None:
            params["guidance_strength"] = guidance_strength

        model_path = self.bundle.get("assets", {}).get("shape_slat_flow_model")
        if not model_path:
            raise FileNotFoundError("shape_slat_flow_model not found in bundle")

        device = self.vram.choose_device(800 * 1024 * 1024)

        # Load model
        model = create_model_from_gguf(
            model_path, model_type="shape", device=device,
        )
        model.eval()

        # Number of active tokens = number of occupied voxels in sparse structure
        # SparseStructureDecoder outputs occupancy logits [B, 1, D, H, W]
        # Apply sigmoid to convert logits → probabilities before thresholding
        B = image_features.shape[0]
        MAX_TOKENS = 4096  # Cap for 4GB VRAM: N*8192*bf16 must fit in ~500MB
        if sparse_structure.ndim == 5:
            # [B, 1, D, H, W] logits → probabilities
            occ_probs = torch.sigmoid(sparse_structure[:, 0])  # [B, D, H, W]
            active_mask = occ_probs > 0.5
            n_active = int(active_mask.sum(dim=(1, 2, 3)).max().item())
        elif sparse_structure.ndim == 4:
            # [B, D, H, W] — may already be probabilities or logits
            occ = sparse_structure
            # If values are outside [0,1], assume logits → sigmoid
            if occ.min() < 0 or occ.max() > 1:
                occ = torch.sigmoid(occ)
            active_mask = occ > 0.5
            n_active = int(active_mask.sum(dim=(1, 2, 3)).max().item())
        else:
            n_active = sparse_structure.shape[1]

        n_active = max(n_active, 64)   # minimum tokens
        if n_active > MAX_TOKENS:
            logger.warning(
                "n_active=%d exceeds MAX_TOKENS=%d (VRAM limit). Capping.",
                n_active, MAX_TOKENS,
            )
            n_active = MAX_TOKENS
        logger.info("Stage 2: n_active=%d tokens", n_active)

        in_ch = model.in_channels

        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(B, n_active, in_ch, device=device)
        features = image_features.to(device)
        uncond = torch.zeros_like(features)

        def model_fn(x, t, cond):
            return model(x, t, cond)

        shape_latents = self.sampler.sample(
            model_fn=model_fn,
            noise=noise,
            condition=features,
            uncondition=uncond,
            seed=seed,
            progress_callback=progress_callback,
            **params,
        )

        # Denormalize shape latents
        if self._shape_norm:
            mean = torch.tensor(self._shape_norm["mean"], device=device, dtype=shape_latents.dtype)
            std = torch.tensor(self._shape_norm["std"], device=device, dtype=shape_latents.dtype)
            shape_latents = shape_latents * std.unsqueeze(0).unsqueeze(0) + mean.unsqueeze(0).unsqueeze(0)

        # Free flow model to release VRAM before loading decoder
        if 'model_fn' in locals():
            del model_fn
        if 'model' in locals():
            # Clear GGUF weight caches BEFORE del to release ~490MB CPU tensors
            clear_gguf_caches(model)
            del model
        if 'noise' in locals():
            del noise
        if 'features' in locals():
            del features
        if 'uncond' in locals():
            del uncond
        clear_gpu_cache()

        # Check allocated CUDA VRAM
        dec_device = device
        if torch.cuda.is_available() and (isinstance(device, torch.device) and device.type == "cuda" or isinstance(device, str) and "cuda" in device):
            allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            logger.info("Allocated CUDA memory after Stage 2 flow model cleanup: %.2f MB", allocated_mb)
            if allocated_mb > 100:
                logger.warning(
                    "CUDA memory allocated (%.2f MB) > 100 MB after flow model cleanup. "
                    "Falling back to CPU for decoder inference to prevent OOM.",
                    allocated_mb
                )
                dec_device = torch.device("cpu")

        # Decode to shape tokens
        decoder_path = self.bundle.get("shared_assets", {}).get("shape_decoder")
        if decoder_path and Path(decoder_path).exists():
            decoder = ShapeDecoder(in_channels=in_ch)
            load_decoder_weights(decoder, decoder_path, device=dec_device)
            decoder.eval()

            # Diagnostic: check shape_latents for NaN before decoding
            sl_cpu = shape_latents.float().cpu()
            nan_count = (~torch.isfinite(sl_cpu)).sum().item()
            finite_vals = sl_cpu[torch.isfinite(sl_cpu)]
            if finite_vals.numel() > 0:
                logger.info(
                    "shape_latents: shape=%s, range=[%.3f, %.3f], NaN/Inf=%d",
                    tuple(sl_cpu.shape), finite_vals.min().item(), finite_vals.max().item(), nan_count,
                )
            else:
                logger.warning("shape_latents: ALL values are NaN/Inf! shape=%s", tuple(sl_cpu.shape))

            if nan_count > 0:
                logger.warning(
                    "shape_latents contains %d NaN/Inf values (%.1f%%). Replacing with 0.",
                    nan_count, 100.0 * nan_count / sl_cpu.numel(),
                )
                sl_cpu = torch.nan_to_num(sl_cpu, nan=0.0, posinf=3.0, neginf=-3.0)

            # Clamp to prevent extreme GGUF quantization artifacts from causing overflow
            sl_cpu = sl_cpu.clamp(-50.0, 50.0)

            with torch.no_grad():
                shape_output = decoder(sl_cpu.to(dec_device))  # [B, N_out, 7]
            del decoder
            clear_gpu_cache()

            shape_np = shape_output[0].detach().cpu().float().numpy()  # [N_out, 7]
            if np.isfinite(shape_np).any():
                mesh = extract_mesh_from_shape_tokens(shape_np)
            else:
                logger.warning(
                    "ShapeDecoder still produced all NaN output after latent cleaning. "
                    "Falling back to occupancy grid mesh."
                )
                occ_np = sparse_structure[0].detach().cpu().float().numpy()
                mesh = extract_mesh_from_voxels(occ_np, threshold=0.5)
        else:
            # Fallback: use occupancy grid from Stage 1
            occ_np = sparse_structure[0].detach().cpu().numpy()
            mesh = extract_mesh_from_voxels(occ_np, threshold=0.5)

        mesh = post_process_mesh(mesh, do_smooth=True, do_fill_holes=True)

        # Cleanup
        clear_gpu_cache()
        logger.info("Stage 2 complete. Mesh: %s", mesh.summary())

        return shape_latents.cpu(), mesh

    # ----- Stage 3: Texture Generation ------------------------------------

    def run_texture_generation(
        self,
        image_features: torch.Tensor,
        shape_latents: torch.Tensor,
        mesh: Trellis2Mesh,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_strength: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Trellis2Mesh:
        """Stage 3: Generate texture for existing mesh.

        Returns:
            Textured Trellis2Mesh
        """
        logger.info("=== Stage 3: Texture Generation ===")
        logger.info(vram_status())

        params = self._get_sampler_params("texture")
        if steps is not None:
            params["steps"] = steps
        if guidance_strength is not None:
            params["guidance_strength"] = guidance_strength

        model_path = self.bundle.get("assets", {}).get("tex_slat_flow_model")
        if not model_path:
            raise FileNotFoundError("tex_slat_flow_model not found in bundle")

        device = self.vram.choose_device(800 * 1024 * 1024)

        # Load texture flow model
        model = create_model_from_gguf(
            model_path, model_type="texture", device=device,
        )
        model.eval()

        B = image_features.shape[0]
        n_tokens = shape_latents.shape[1]
        out_ch = model.out_channels

        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(B, n_tokens, out_ch, device=device)
        features = image_features.to(device)
        uncond = torch.zeros_like(features)
        shape_lat_device = shape_latents.to(device)

        def model_fn(x, t, cond):
            x_cat = torch.cat([x, shape_lat_device], dim=-1)
            return model(x_cat, t, cond)

        tex_latents = self.sampler.sample(
            model_fn=model_fn,
            noise=noise,
            condition=features,
            uncondition=uncond,
            seed=seed,
            progress_callback=progress_callback,
            **params,
        )

        # Denormalize texture latents
        if self._tex_norm:
            mean = torch.tensor(self._tex_norm["mean"], device=device, dtype=tex_latents.dtype)
            std = torch.tensor(self._tex_norm["std"], device=device, dtype=tex_latents.dtype)
            tex_latents = tex_latents * std.unsqueeze(0).unsqueeze(0) + mean.unsqueeze(0).unsqueeze(0)

        # Free flow model to release VRAM before loading decoder
        if 'model_fn' in locals():
            del model_fn
        if 'model' in locals():
            # Clear GGUF weight caches BEFORE del to release ~490MB CPU tensors
            clear_gguf_caches(model)
            del model
        if 'noise' in locals():
            del noise
        if 'features' in locals():
            del features
        if 'uncond' in locals():
            del uncond
        clear_gpu_cache()

        # Check allocated CUDA VRAM
        dec_device = device
        if torch.cuda.is_available() and (isinstance(device, torch.device) and device.type == "cuda" or isinstance(device, str) and "cuda" in device):
            allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            logger.info("Allocated CUDA memory after Stage 3 flow model cleanup: %.2f MB", allocated_mb)
            if allocated_mb > 100:
                logger.warning(
                    "CUDA memory allocated (%.2f MB) > 100 MB after flow model cleanup. "
                    "Falling back to CPU for decoder inference to prevent OOM.",
                    allocated_mb
                )
                dec_device = torch.device("cpu")

        # Decode texture
        decoder_path = self.bundle.get("shared_assets", {}).get("texture_decoder")
        if decoder_path and Path(decoder_path).exists():
            decoder = TextureDecoder(in_channels=out_ch)
            load_decoder_weights(decoder, decoder_path, device=dec_device)
            decoder.eval()
            tex_output = decoder(tex_latents.to(dec_device))
            del decoder
            clear_gpu_cache()
        else:
            # Fallback: generate simple vertex colors from latents
            tex_output = torch.sigmoid(tex_latents[..., :3])

        # Apply vertex colors to mesh
        colors = tex_output[0, :mesh.num_vertices, :3].detach().cpu().numpy()
        if len(colors) < mesh.num_vertices:
            # Pad with gray
            padding = np.full((mesh.num_vertices - len(colors), 3), 0.5, dtype=np.float32)
            colors = np.concatenate([colors, padding], axis=0)

        textured_mesh = Trellis2Mesh(
            vertices=mesh.vertices,
            faces=mesh.faces,
            vertex_normals=mesh.vertex_normals,
            vertex_colors=colors.astype(np.float32),
        )

        # Cleanup
        if 'tex_latents' in locals():
            del tex_latents
        clear_gpu_cache()
        logger.info("Stage 3 complete. Textured mesh: %s", textured_mesh.summary())

        return textured_mesh

    def export_glb(self, mesh: Trellis2Mesh, output_path: str | Path) -> str:
        """Export mesh to GLB format.

        Args:
            mesh: Trellis2Mesh object to export
            output_path: Target GLB file path

        Returns:
            Absolute path to exported GLB file
        """
        return export_glb(mesh, output_path)

    def export_obj(self, mesh: Trellis2Mesh, output_path: str | Path) -> str:
        """Export mesh to OBJ format.

        Args:
            mesh: Trellis2Mesh object to export
            output_path: Target OBJ file path

        Returns:
            Absolute path to exported OBJ file
        """
        return export_obj(mesh, output_path)
