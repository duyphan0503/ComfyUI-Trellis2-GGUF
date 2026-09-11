from __future__ import annotations

from dataclasses import dataclass, field
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

try:
    import folder_paths
except ImportError:
    class _FolderPathsCompat:
        def __init__(self):
            self.models_dir = str(Path(__file__).resolve().parent / "models")
            Path(self.models_dir).mkdir(parents=True, exist_ok=True)

        @staticmethod
        def add_model_folder_path(*args, **kwargs):
            return None


    folder_paths = _FolderPathsCompat()

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None


def _download_from_hf_http(repo_id: str, remote_path: str, local_path: Path) -> str:
    encoded_path = quote(remote_path.strip().replace("\\", "/"), safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}"
    request = Request(
        url,
        headers={
            "User-Agent": "ComfyUI-Trellis2-GGUF/1.0",
        },
    )
    temp_path = local_path.with_suffix(local_path.suffix + ".part")

    try:
        with urlopen(request) as response, open(temp_path, "wb") as file_handle:
            shutil.copyfileobj(response, file_handle)
        temp_path.replace(local_path)
    except (HTTPError, URLError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Failed to download {remote_path} from {repo_id}: {exc}") from exc

    return str(local_path)


GGUF_REPO = "Aero-Ex/Trellis2-GGUF"
DEFAULT_CACHE_SUBDIR = "Trellis2"
MODEL_FOLDER_KEY = "trellis2_gguf"

QUALITY_PRESETS: Dict[str, Dict[str, str]] = {
    "fast": {
        "backend": "gguf",
        "resolution": "512",
        "quantization": "Q4_K_M",
        "precision": "fp8",
        "note": "Smallest footprint, best for quick previews.",
    },
    "balanced": {
        "backend": "gguf",
        "resolution": "1024",
        "quantization": "Q5_K_M",
        "precision": "fp8",
        "note": "Recommended default for most GPUs.",
    },
    "quality": {
        "backend": "gguf",
        "resolution": "1024",
        "quantization": "Q6_K",
        "precision": "bf16",
        "note": "Higher quality, larger model footprint.",
    },
    "ultra": {
        "backend": "gguf",
        "resolution": "1024",
        "quantization": "Q8_0",
        "precision": "bf16",
        "note": "Highest fidelity while staying in GGUF for ComfyUI workflows.",
    },
}

_MODEL_FOLDER_REGISTERED = False


def _register_model_folder(cache_dir: Path) -> None:
    global _MODEL_FOLDER_REGISTERED
    if _MODEL_FOLDER_REGISTERED:
        return

    folder_paths.add_model_folder_path(MODEL_FOLDER_KEY, str(cache_dir))
    _MODEL_FOLDER_REGISTERED = True


def _split_remote_path(remote_path: str) -> Tuple[Optional[str], str]:
    normalised = remote_path.strip().replace("\\", "/")
    if "/" not in normalised:
        return None, normalised

    subfolder, filename = normalised.rsplit("/", 1)
    return subfolder or None, filename


def _is_valid_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _build_flow_filename(base_name: str, backend: str, quantization: str, precision: str) -> str:
    if backend == "gguf":
        return f"{base_name}_bf16_{quantization}.gguf"

    if precision == "fp8":
        return f"{base_name}_bf16_fp8.safetensors"

    return f"{base_name}_bf16.safetensors"


@dataclass
class Trellis2ModelBundle:
    repo_id: str
    stage: str
    quality: str
    backend: str
    resolution: str
    quantization: str
    precision: str
    cache_dir: str
    assets: Dict[str, str] = field(default_factory=dict)
    shared_assets: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "stage": self.stage,
            "quality": self.quality,
            "backend": self.backend,
            "resolution": self.resolution,
            "quantization": self.quantization,
            "precision": self.precision,
            "cache_dir": self.cache_dir,
            "assets": dict(self.assets),
            "shared_assets": dict(self.shared_assets),
            "notes": list(self.notes),
            "metadata": dict(self.metadata),
        }

    def summary(self) -> str:
        lines = [
            "Trellis2 GGUF bundle ready",
            f"stage: {self.stage}",
            f"quality: {self.quality}",
            f"backend: {self.backend}",
            f"resolution: {self.resolution}",
            f"quantization: {self.quantization}",
            f"precision: {self.precision}",
            f"cache: {self.cache_dir}",
            "assets:",
        ]

        for key, value in sorted(self.assets.items()):
            lines.append(f"  - {key}: {value}")

        if self.shared_assets:
            lines.append("shared_assets:")
            for key, value in sorted(self.shared_assets.items()):
                lines.append(f"  - {key}: {value}")

        if self.notes:
            lines.append("notes:")
            for note in self.notes:
                lines.append(f"  - {note}")

        return "\n".join(lines)


class Trellis2ModelManager:
    """Resolves, downloads, and packages Trellis2 assets from the Hugging Face repo."""

    GGUF_REPO = GGUF_REPO
    DEFAULT_CACHE_SUBDIR = DEFAULT_CACHE_SUBDIR

    def __init__(self, base_path: Optional[str] = None):
        if base_path is None:
            root_path = Path(folder_paths.models_dir)
        else:
            root_path = Path(base_path)

        self.base_path = root_path
        self.cache_dir = self.base_path / self.DEFAULT_CACHE_SUBDIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _register_model_folder(self.cache_dir)

    @classmethod
    def quality_choices(cls) -> Tuple[str, ...]:
        return tuple(QUALITY_PRESETS.keys())

    @classmethod
    def backend_choices(cls) -> Tuple[str, ...]:
        return ("auto", "gguf", "safetensors")

    @classmethod
    def resolution_choices(cls) -> Tuple[str, ...]:
        return ("auto", "512", "1024")

    @classmethod
    def quantization_choices(cls) -> Tuple[str, ...]:
        return ("auto", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")

    @classmethod
    def precision_choices(cls) -> Tuple[str, ...]:
        return ("auto", "bf16", "fp8")

    @classmethod
    def stage_choices(cls) -> Tuple[str, ...]:
        return ("full", "shape", "texture")

    def resolve_local_path(self, remote_path: str) -> Path:
        return self.cache_dir / Path(remote_path)

    def ensure_asset(self, remote_path: str, download_missing: bool = True) -> str:
        local_path = self.resolve_local_path(remote_path)
        subfolder, filename = _split_remote_path(remote_path)

        # Collect candidate search directories
        search_roots = [
            Path(self.cache_dir),
            Path(self.base_path),
            Path(__file__).resolve().parent / "models",
        ]
        try:
            import folder_paths
            comfy_models = Path(folder_paths.models_dir)
            if comfy_models not in search_roots:
                search_roots.append(comfy_models)
            for key in ("diffusion_models", "checkpoints", "unet", "trellis2_gguf"):
                try:
                    for p in folder_paths.get_folder_paths(key):
                        path_obj = Path(p)
                        if path_obj not in search_roots:
                            search_roots.append(path_obj)
                except Exception:
                    pass
        except Exception:
            pass

        possible_paths = [local_path]
        for root in search_roots:
            possible_paths.extend([
                root / remote_path,
                root / filename,
                root / "Trellis2" / remote_path,
                root / "Trellis2" / filename,
                root / "diffusion_models" / "trellis2-gguf" / filename,
                root / "diffusion_models" / remote_path,
                root / "diffusion_models" / filename,
                root / "trellis2-native" / "models" / filename,
                root / "trellis2-ilintar-q4" / "q4" / filename,
            ])
            if subfolder:
                possible_paths.extend([
                    root / "Trellis2" / subfolder / filename,
                    root / subfolder / filename,
                ])

        # De-duplicate while preserving order
        seen_paths = set()
        unique_paths = []
        for p in possible_paths:
            resolved_str = str(p.resolve()) if p.exists() else str(p)
            if resolved_str not in seen_paths:
                seen_paths.add(resolved_str)
                unique_paths.append(p)

        for p in unique_paths:
            if _is_valid_file(p):
                logging.getLogger("Trellis2.ModelManager").info(f"Using existing local asset found at: {p}")
                return str(p)

        # Try searching Hugging Face local cache offline without any HTTP requests
        if hf_hub_download is not None:
            try:
                cached = hf_hub_download(
                    repo_id=self.GGUF_REPO,
                    filename=filename,
                    subfolder=subfolder,
                    local_dir=str(self.cache_dir),
                    local_files_only=True,
                )
                if _is_valid_file(Path(cached)):
                    logging.getLogger("Trellis2.ModelManager").info(f"Using local Hugging Face cache asset: {cached}")
                    return str(cached)
            except Exception:
                pass

        if not download_missing:
            raise FileNotFoundError(
                f"Missing Trellis2 asset: {remote_path}. "
                f"Searched paths:\n" + "\n".join(f"  - {p}" for p in unique_paths[:10])
            )

        if hf_hub_download is None:
            return _download_from_hf_http(self.GGUF_REPO, remote_path, local_path)

        try:
            downloaded = hf_hub_download(
                repo_id=self.GGUF_REPO,
                filename=filename,
                subfolder=subfolder,
                local_dir=str(self.cache_dir),
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download {remote_path} from {self.GGUF_REPO}: {exc}"
            ) from exc

        return downloaded

    def _resolve_profile(
        self,
        quality: str,
        backend: str,
        quantization: str,
        precision: str,
        resolution: str,
    ) -> Dict[str, str]:
        resolved_quality = quality if quality in QUALITY_PRESETS else "balanced"
        preset = QUALITY_PRESETS[resolved_quality]

        resolved_backend = backend if backend != "auto" else preset["backend"]
        resolved_resolution = resolution if resolution != "auto" else preset["resolution"]
        resolved_quantization = quantization if quantization != "auto" else preset["quantization"]
        resolved_precision = precision if precision != "auto" else preset["precision"]

        return {
            "quality": resolved_quality,
            "backend": resolved_backend,
            "resolution": resolved_resolution,
            "quantization": resolved_quantization,
            "precision": resolved_precision,
            "note": preset["note"],
        }

    def _shared_assets_for_stage(self, stage: str) -> Dict[str, str]:
        assets: Dict[str, str] = {
            "pipeline_config": "pipeline.json",
            "texturing_pipeline_config": "texturing_pipeline.json",
            "vision_preprocessor": "Vision/preprocessor_config.json",
            "vision_encoder": "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors",
        }

        if stage in {"shape", "full"}:
            assets.update(
                {
                    "structure_decoder": "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors",
                    "shape_decoder": "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors",
                }
            )

        if stage in {"texture", "full"}:
            assets.update(
                {
                    "shape_encoder": "encoders/shape_enc_next_dc_f16c32_fp16.safetensors",
                    "texture_decoder": "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors",
                    "texture_encoder": "encoders/tex_enc_next_dc_f16c32_fp16.safetensors",
                }
            )

        return assets

    def _stage_flow_assets(
        self,
        stage: str,
        resolution: str,
        backend: str,
        quantization: str,
        precision: str,
    ) -> Dict[str, str]:
        assets: Dict[str, str] = {}

        if stage in {"shape", "full"}:
            assets["sparse_structure_flow_model"] = _build_flow_filename(
                "refiner/ss_flow_img_dit_1_3B_64", backend, quantization, precision
            )
            assets["shape_slat_flow_model"] = _build_flow_filename(
                f"shape/slat_flow_img2shape_dit_1_3B_{resolution}", backend, quantization, precision
            )

        if stage in {"texture", "full"}:
            assets["tex_slat_flow_model"] = _build_flow_filename(
                f"texture/slat_flow_imgshape2tex_dit_1_3B_{resolution}", backend, quantization, precision
            )

        return assets

    def build_bundle(
        self,
        stage: str,
        quality: str,
        backend: str = "auto",
        quantization: str = "auto",
        precision: str = "auto",
        resolution: str = "auto",
        download_missing: bool = True,
        include_shared_assets: bool = True,
    ) -> Trellis2ModelBundle:
        profile = self._resolve_profile(quality, backend, quantization, precision, resolution)
        stage_key = stage if stage in self.stage_choices() else "full"

        assets = self._stage_flow_assets(
            stage_key,
            profile["resolution"],
            profile["backend"],
            profile["quantization"],
            profile["precision"],
        )

        shared_assets: Dict[str, str] = {}
        if include_shared_assets:
            shared_assets = self._shared_assets_for_stage(stage_key)

        resolved_assets: Dict[str, str] = {}
        resolved_shared_assets: Dict[str, str] = {}

        for label, remote_path in assets.items():
            resolved_assets[label] = self.ensure_asset(remote_path, download_missing=download_missing)

        for label, remote_path in shared_assets.items():
            resolved_shared_assets[label] = self.ensure_asset(remote_path, download_missing=download_missing)

        notes = [profile["note"], "Runtime: gguf_compat (coordinate-preserving sparse lattice; not native TRELLIS.2 SC-VAE fidelity)."]
        if profile["backend"] == "gguf":
            notes.append(f"GGUF quantization selected: {profile['quantization']}")
        else:
            notes.append(f"Safetensors precision selected: {profile['precision']}")

        return Trellis2ModelBundle(
            repo_id=self.GGUF_REPO,
            stage=stage_key,
            quality=profile["quality"],
            backend=profile["backend"],
            resolution=profile["resolution"],
            quantization=profile["quantization"],
            precision=profile["precision"],
            cache_dir=str(self.cache_dir),
            assets=resolved_assets,
            shared_assets=resolved_shared_assets,
            notes=notes,
            metadata={
                "stage": stage_key,
                "quality_profile": profile,
                "selected_assets": list(resolved_assets.keys()) + list(resolved_shared_assets.keys()),
                "runtime": "gguf_compat",
                # Official 512 training profile uses max_tokens=8192. Apply
                # the budget while Stage 1 finalizes topology; downstream
                # stages preserve every selected coordinate.
                "max_sparse_tokens": 8192,
                "sparse_resolution": 32,
            },
        )

    def bundle_summary(self, bundle: Trellis2ModelBundle) -> str:
        return bundle.summary()
