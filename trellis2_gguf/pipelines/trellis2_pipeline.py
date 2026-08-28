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
from ..representations import SparseLatent, occupancy_to_sparse
from ..mesh_utils import (
    Trellis2Mesh, extract_mesh_from_voxels, extract_mesh_from_shape_tokens, extract_mesh_from_sparse_latent,
    post_process_mesh, export_glb, export_obj, bake_material_maps,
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
        debug_fallback: bool = False,
        runtime_mode: str = "gguf_compat",
    ):
        self.bundle = bundle
        self.config = pipeline_config or {}
        self.vram = VRAMManager(headroom_mb=400)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
        self.debug_fallback = debug_fallback
        if runtime_mode not in {"gguf_compat", "native"}:
            raise ValueError("runtime_mode must be 'gguf_compat' or 'native'")
        self.runtime_mode = runtime_mode
        self.stage_fallbacks: List[str] = []

        # Load normalization stats from config
        self._shape_norm = self.config.get("args", {}).get("shape_slat_normalization", {})
        self._tex_norm = self.config.get("args", {}).get("tex_slat_normalization", {})

    def summary(self) -> str:
        """Auditable execution summary; never hides debug fallback usage."""
        fallback = ", ".join(self.stage_fallbacks) if self.stage_fallbacks else "none"
        mode = (
            "debug-fallback" if self.debug_fallback
            else "compat-diagnostic" if self.runtime_mode == "gguf_compat"
            else "production"
        )
        return (f"Trellis2 pipeline mode={mode}; "
                f"runtime={self.runtime_mode}; fallbacks={fallback}")

    def _fallback_or_raise(self, stage: str, reason: str) -> None:
        if not self.debug_fallback:
            raise RuntimeError(f"{stage}: {reason}. Production mode refuses synthetic/fallback output; set debug_fallback=True only for diagnosis.")
        self.stage_fallbacks.append(stage)
        logger.warning("%s debug fallback enabled: %s", stage, reason)

    def _require_native_slat_runtime(self) -> None:
        """Fail closed until the SparseConv/O-Voxel decoder adapter is present.

        The shipped dense Conv3D compatibility classes cannot execute a
        TRELLIS.2 SC-VAE checkpoint faithfully.  Running them would silently
        corrupt arbitrary topology, so production must never attempt it.
        """
        try:
            import torchsparse  # noqa: F401
            import o_voxel  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Native TRELLIS.2 sparse runtime is required (torchsparse and o_voxel). "
                "The previous dense decoder path has been disabled because it discarded sparse topology."
            ) from exc
        raise RuntimeError(
            "Native TRELLIS.2 SparseConv decoder adapter is not bundled with this GGUF package. "
            "Production is intentionally fail-closed rather than decoding SparseLatent as a dense tensor."
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: Dict[str, Any],
        config_path: Optional[str | Path] = None,
        debug_fallback: bool = False,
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

        return cls(bundle, config, debug_fallback=debug_fallback)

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

    def _get_or_resolve_asset(self, asset_key: str, default_filename: str) -> str:
        """Resolve model path from bundle, cache, or auto-download if missing."""
        model_path = self.bundle.get("assets", {}).get(asset_key)
        if model_path and Path(model_path).exists():
            return model_path

        from trellis2_model_manager import Trellis2ModelManager
        manager = Trellis2ModelManager()
        try:
            resolved = manager.ensure_asset(default_filename, download_missing=True)
            self.bundle.setdefault("assets", {})[asset_key] = resolved
            return resolved
        except Exception as exc:
            if model_path and Path(model_path).exists():
                return model_path
            raise FileNotFoundError(f"Required model asset '{asset_key}' ({default_filename}) is missing: {exc}")

    def _sample_sparse_compat(
        self, stage: str, model_path: str, image_features: torch.Tensor,
        topology: SparseLatent, seed: Optional[int], params: Dict[str, Any],
        progress_callback: Optional[Callable], concat_cond: Optional[SparseLatent] = None,
    ) -> SparseLatent:
        """Run a coordinate-aware GGUF DiT over the actual sparse lattice."""
        if topology.batch_size != 1 or image_features.shape[0] != 1:
            raise RuntimeError("gguf_compat currently supports batch size 1 to avoid padding fake sparse tokens")
        device = self.vram.choose_device(800 * 1024 * 1024)
        model = create_model_from_gguf(
            model_path, model_type="texture" if stage == "stage3" else "shape", device=device,
        )
        model.eval()

        B = image_features.shape[0]
        n_tokens = len(topology.coords)
        out_ch = model.out_channels

        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(B, n_tokens, out_ch, device=device)
        cond = image_features.to(device)
        uncond = torch.zeros_like(cond)
        coords = topology.coords[:, 1:].to(device=device, dtype=torch.long).unsqueeze(0)
        concat = concat_cond.feats.to(device).unsqueeze(0) if concat_cond is not None else None

        def model_fn(x, t, context):
            if concat is not None:
                x = torch.cat((x, concat), dim=-1)
            return model(x, t, context, coords=coords)

        result = self.sampler.sample(model_fn, noise, cond, uncond, seed=seed,
                                     progress_callback=progress_callback,
                                     allow_numerical_recovery=self.debug_fallback, **params)
        if self.sampler.last_numerical_recovery:
            self.stage_fallbacks.append(f"{stage}:numerical_recovery")
        del model_fn, model, noise, cond, uncond
        clear_gpu_cache()
        return SparseLatent(
            result[0].detach(), topology.coords.to(result.device),
            topology.resolution, dict(topology.metadata),
        )

    # ----- Stage 1: Sparse Structure Generation ---------------------------

    def run_sparse_structure(
        self,
        image_features: torch.Tensor,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_strength: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
    ) -> SparseLatent:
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

        # Get model path from bundle or auto-resolve
        quant = self.bundle.get("metadata", {}).get("quantization", "Q4_K_M")
        if quant == "auto": quant = "Q4_K_M"
        prec = self.bundle.get("metadata", {}).get("precision", "bf16")
        if prec == "auto": prec = "bf16"
        default_fn = f"refiner/ss_flow_img_dit_1_3B_64_{prec}_{quant}.gguf"
        model_path = self._get_or_resolve_asset("sparse_structure_flow_model", default_fn)

        device = self.vram.choose_device(800 * 1024 * 1024)  # ~800MB estimate
        logger.info("Using device: %s for sparse structure model", device)

        # Load model
        model = create_model_from_gguf(
            model_path, model_type="sparse_structure", device=device,
        )
        model.eval()

        # Official Stage-1 flow operates on a 16³ latent lattice; the
        # structure decoder upsamples it to the 64³ occupancy grid.
        B = image_features.shape[0]
        latent_resolution = 16
        n_tokens = latent_resolution ** 3
        in_ch = model.in_channels

        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(B, n_tokens, in_ch, device=device)
        features = image_features.to(device)

        # Unconditional features for CFG
        uncond = torch.zeros_like(features)

        # Model wrapper for sampler
        axis = torch.arange(latent_resolution, device=device, dtype=torch.long)
        stage1_coords = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(1, n_tokens, 3).expand(B, -1, -1)

        def model_fn(x, t, cond):
            return model(x, t, cond, coords=stage1_coords)

        # Sample
        latents = self.sampler.sample(
            model_fn=model_fn,
            noise=noise,
            condition=features,
            uncondition=uncond,
            seed=seed,
            progress_callback=progress_callback,
            allow_numerical_recovery=self.debug_fallback,
            **params,
        )
        if self.sampler.last_numerical_recovery:
            self.stage_fallbacks.append("stage1:numerical_recovery")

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
            grid_size = latent_resolution
            latent_grid = latents.reshape(B, grid_size, grid_size, grid_size, in_ch)
            latent_grid = latent_grid.permute(0, 4, 1, 2, 3).to(dec_device)  # [B, C, D, H, W]
            occupancy = decoder.decode_to_occupancy(latent_grid)
            del decoder
            clear_gpu_cache()
        else:
            # Fallback: use raw latents as occupancy proxy
            self._fallback_or_raise("stage1", "structure decoder is missing")
            occupancy = latents.abs().mean(dim=-1)
            grid_size = latent_resolution
            occupancy = occupancy.reshape(B, grid_size, grid_size, grid_size)

        # Cleanup
        if 'latents' in locals():
            del latents
        clear_gpu_cache()
        logger.info("Stage 1 complete. Occupancy shape: %s", occupancy.shape)

        # The 512 pipeline uses a 32³ sparse structure. The SS decoder emits
        # 128³ from a 16³ latent, then upstream thresholds logits at zero and
        # max-pools the boolean occupancy to the requested sparse resolution.
        target_sparse_resolution = int(
            self.bundle.get("metadata", {}).get("sparse_resolution", 32)
        )
        decoded_resolution = int(occupancy.shape[-1])
        if decoded_resolution != target_sparse_resolution:
            if decoded_resolution % target_sparse_resolution:
                raise RuntimeError(
                    f"Stage 1 decoder resolution {decoded_resolution} is not divisible by "
                    f"requested sparse resolution {target_sparse_resolution}"
                )
            ratio = decoded_resolution // target_sparse_resolution
            occupancy = torch.nn.functional.max_pool3d(
                (occupancy >= 0.5).float().unsqueeze(1),
                kernel_size=ratio,
                stride=ratio,
            ).squeeze(1)
            logger.info(
                "Stage 1 topology downsample: %d³ -> %d³ (boolean max-pool, ratio=%d)",
                decoded_resolution, target_sparse_resolution, ratio,
            )

        if not torch.isfinite(occupancy).all():
            invalid = int((~torch.isfinite(occupancy)).sum().item())
            self._fallback_or_raise("stage1", f"structure decoder returned {invalid} NaN/Inf values")
            occupancy = torch.nan_to_num(occupancy, nan=0.0, posinf=1.0, neginf=0.0)
        max_sparse_tokens = int(
            self.bundle.get("metadata", {}).get("max_sparse_tokens", 8192)
        )
        sparse = occupancy_to_sparse(
            occupancy, threshold=0.5, max_tokens=max_sparse_tokens,
        )
        logger.info(
            "Stage 1 sparse topology: %d/%d active voxels at %d³; selection=%s; "
            "effective_threshold=%.6f; all output coordinates will be preserved downstream",
            len(sparse.coords), sparse.metadata["candidate_count"], sparse.resolution,
            sparse.metadata["selection"], sparse.metadata["effective_threshold"],
        )
        return sparse.cpu()

    # ----- Stage 2: Shape Generation --------------------------------------

    def run_shape_generation(
        self,
        image_features: torch.Tensor,
        sparse_structure: SparseLatent,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_strength: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, Trellis2Mesh]:
        """Stage 2: Generate shape from image + sparse structure.

        Args:
            image_features: [B, N, D] from DINOv3
            sparse_structure: Stage-1 sparse features plus [batch,x,y,z] coordinates

        Returns:
            (shape_latents, mesh) tuple
        """
        logger.info("=== Stage 2: Shape Generation ===")
        logger.info(vram_status())

        if self.debug_fallback:
            self._fallback_or_raise("stage2", "native SparseConv/O-Voxel decoder adapter is unavailable")
            mesh = post_process_mesh(extract_mesh_from_voxels(
                sparse_structure.to_occupancy()[0].detach().cpu().numpy(), threshold=0.5
            ), do_smooth=True, do_fill_holes=True)
            # A diagnostic-only latent preserves the exact Stage-1 coordinate count.
            return sparse_structure.feats.new_zeros((sparse_structure.batch_size, len(sparse_structure.coords), 32)).cpu(), mesh

        if not isinstance(sparse_structure, SparseLatent):
            raise TypeError("Stage 2 requires SparseLatent from Stage 1; dense occupancy loses O-Voxel coordinates")
        if self.runtime_mode == "gguf_compat":
            params = self._get_sampler_params("shape")
            if steps is not None:
                params["steps"] = steps
            if guidance_strength is not None:
                params["guidance_strength"] = guidance_strength
            res = self.bundle.get("metadata", {}).get("resolution", "1024")
            if res == "auto": res = "1024"
            quant = self.bundle.get("metadata", {}).get("quantization", "Q4_K_M")
            if quant == "auto": quant = "Q4_K_M"
            prec = self.bundle.get("metadata", {}).get("precision", "bf16")
            if prec == "auto": prec = "bf16"
            default_fn = f"shape/slat_flow_img2shape_dit_1_3B_{res}_{prec}_{quant}.gguf"
            model_path = self._get_or_resolve_asset("shape_slat_flow_model", default_fn)
            shape_slat = self._sample_sparse_compat(
                "stage2", model_path, image_features, sparse_structure, seed, params, progress_callback,
            )
            if self._shape_norm:
                mean = torch.tensor(self._shape_norm["mean"], device=shape_slat.device, dtype=shape_slat.feats.dtype)
                std = torch.tensor(self._shape_norm["std"], device=shape_slat.device, dtype=shape_slat.feats.dtype)
                shape_slat = shape_slat.replace(shape_slat.feats * std + mean)
            mesh = post_process_mesh(
                extract_mesh_from_sparse_latent(shape_slat.coords, shape_slat.feats, shape_slat.resolution),
                do_smooth=True, do_fill_holes=True,
            )
            mesh.runtime_metadata = {
                "runtime": "gguf_compat",
                "fidelity": "diagnostic_compatibility_decoder",
                "topology": "sparse_coords_preserved",
                "decoder": "sparse_lattice_compat",
                "fallback_stages": list(self.stage_fallbacks),
            }
            logger.info("Stage 2 gguf_compat complete. %s", mesh.summary())
            return shape_slat.cpu(), mesh

        self._require_native_slat_runtime()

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

        if not isinstance(sparse_structure, SparseLatent):
            raise TypeError("Stage 2 requires SparseLatent from Stage 1; dense occupancy loses O-Voxel coordinates")
        # Number of active tokens = number of occupied voxels in sparse structure.
        # SparseStructureDecoder outputs occupancy logits [B, 1, D, H, W]
        # Apply sigmoid to convert logits → probabilities before thresholding
        B = image_features.shape[0]
        MAX_TOKENS = 4096  # Cap for 4GB VRAM: N*8192*bf16 must fit in ~500MB
        per_batch = torch.bincount(sparse_structure.coords[:, 0], minlength=B)
        n_active = int(per_batch.max().item())

        n_active = max(n_active, 64)   # minimum tokens
        if n_active > MAX_TOKENS:
            logger.warning(
                "n_active=%d exceeds MAX_TOKENS=%d (VRAM limit). Capping.",
                n_active, MAX_TOKENS,
            )
            self._fallback_or_raise("stage2", f"sparse topology has {n_active} tokens but GGUF compatibility path only supports {MAX_TOKENS}")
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
                self._fallback_or_raise(
                    "stage2", f"shape latents contain {nan_count} NaN/Inf values"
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
                self._fallback_or_raise("stage2", "ShapeDecoder returned non-finite output")
                occ_np = sparse_structure.to_occupancy()[0].detach().cpu().float().numpy()
                mesh = extract_mesh_from_voxels(occ_np, threshold=0.5)
        else:
            # Fallback: use occupancy grid from Stage 1
            self._fallback_or_raise("stage2", "shape decoder is missing")
            raise AssertionError("unreachable")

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

        if self.debug_fallback:
            self._fallback_or_raise("stage3", "native SparseConv texture decoder adapter is unavailable")
            values = (torch.sigmoid(shape_latents.feats[:, :6]).detach().cpu().numpy()
                      if isinstance(shape_latents, SparseLatent)
                      else torch.sigmoid(shape_latents[0, :, :6]).detach().cpu().numpy())
            return bake_material_maps(mesh, values)

        if not isinstance(shape_latents, SparseLatent):
            raise TypeError("Stage 3 requires coordinate-bearing SparseLatent from Stage 2")
        if self.runtime_mode == "gguf_compat":
            params = self._get_sampler_params("texture")
            if steps is not None:
                params["steps"] = steps
            if guidance_strength is not None:
                params["guidance_strength"] = guidance_strength
            res = self.bundle.get("metadata", {}).get("resolution", "1024")
            if res == "auto": res = "1024"
            quant = self.bundle.get("metadata", {}).get("quantization", "Q4_K_M")
            if quant == "auto": quant = "Q4_K_M"
            prec = self.bundle.get("metadata", {}).get("precision", "bf16")
            if prec == "auto": prec = "bf16"
            default_fn = f"texture/slat_flow_imgshape2tex_dit_1_3B_{res}_{prec}_{quant}.gguf"
            model_path = self._get_or_resolve_asset("tex_slat_flow_model", default_fn)
            shape_cond = shape_latents
            if self._shape_norm:
                shape_mean = torch.tensor(
                    self._shape_norm["mean"], device=shape_latents.device,
                    dtype=shape_latents.feats.dtype,
                )
                shape_std = torch.tensor(
                    self._shape_norm["std"], device=shape_latents.device,
                    dtype=shape_latents.feats.dtype,
                )
                shape_cond = shape_latents.replace(
                    (shape_latents.feats - shape_mean) / shape_std
                )
            tex_slat = self._sample_sparse_compat(
                "stage3", model_path, image_features, shape_latents, seed, params, progress_callback,
                concat_cond=shape_cond,
            )
            if self._tex_norm:
                mean = torch.tensor(self._tex_norm["mean"], device=tex_slat.device, dtype=tex_slat.feats.dtype)
                std = torch.tensor(self._tex_norm["std"], device=tex_slat.device, dtype=tex_slat.feats.dtype)
                tex_slat = tex_slat.replace(tex_slat.feats * std + mean)
            textured = bake_material_maps(mesh, torch.sigmoid(tex_slat.feats[:, :6]).cpu().numpy())
            textured.runtime_metadata.update({
                "runtime": "gguf_compat",
                "texture_decoder": "sparse_lattice_material_compat",
                "fallback_stages": list(self.stage_fallbacks),
            })
            return textured

        self._require_native_slat_runtime()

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
            self._fallback_or_raise("stage3", "texture decoder is missing")
            tex_output = torch.sigmoid(tex_latents[..., :3])

        # Apply vertex colors to mesh
        colors = tex_output[0, :mesh.num_vertices, :3].detach().cpu().numpy()
        if len(colors) < mesh.num_vertices:
            # Pad with gray
            padding = np.full((mesh.num_vertices - len(colors), 3), 0.5, dtype=np.float32)
            colors = np.concatenate([colors, padding], axis=0)

        material_values = tex_output[0].detach().cpu().float().numpy()
        textured_mesh = bake_material_maps(
            Trellis2Mesh(mesh.vertices, mesh.faces, mesh.vertex_normals, colors.astype(np.float32)),
            material_values,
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
