"""Production bridge to the validated trellis.cpp GGML/O-Voxel runtime."""
from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger("Trellis2.Native")

def _default_root() -> Path:
    configured = os.environ.get("TRELLIS2_NATIVE_ROOT")
    if configured:
        return Path(configured).expanduser()
    try:
        import folder_paths
        return Path(folder_paths.models_dir) / "trellis2-native"
    except ImportError:
        return Path("models") / "trellis2-native"


DEFAULT_ROOT = _default_root()
REQUIRED_MODELS = (
    "dinov3.gguf",
    "ss_flow.gguf",
    "ss_dec.gguf",
    "shape_flow_512.gguf",
    "shape_dec.gguf",
    "tex_flow_512.gguf",
    "tex_dec.gguf",
)


def validate_native_backend(
    root: str | Path = DEFAULT_ROOT,
    models_override: str | Path | None = None,
    require_birefnet: bool = True,
) -> Tuple[Path, Path]:
    root = Path(root)
    executable = root / "runtime" / "trellis-cli"
    models = Path(models_override) if models_override is not None else root / "models"
    problems = []
    if not executable.is_file() or not os.access(executable, os.X_OK):
        problems.append(f"missing executable {executable}")
    for name in REQUIRED_MODELS:
        path = models / name
        if not path.is_file() or path.stat().st_size < 1024:
            problems.append(f"missing/incomplete model {path}")
    if require_birefnet:
        path = models / "birefnet.gguf"
        if not path.is_file() or path.stat().st_size < 1024:
            problems.append(f"missing/incomplete background-removal model {path}")
    if problems:
        raise RuntimeError(
            "Native TRELLIS.2 production backend is incomplete:\n- "
            + "\n- ".join(problems)
        )
    return executable, models


def _save_comfy_image(image: torch.Tensor, path: Path) -> None:
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Expected ComfyUI IMAGE [B,H,W,C], got {tuple(image.shape)}")
    array = (image.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array, mode="RGBA" if array.shape[-1] == 4 else "RGB").save(path)


def _native_preview(glb_path: Path, size: int = 512) -> torch.Tensor:
    """Return a dependency-light geometry preview; the GLB retains full PBR."""
    try:
        import trimesh
        from .mesh_utils import Trellis2Mesh, render_preview

        loaded = trimesh.load(str(glb_path), force="scene")
        geometries = list(loaded.geometry.values())
        if not geometries:
            raise RuntimeError("GLB contains no geometry")
        merged = trimesh.util.concatenate(geometries)
        mesh = Trellis2Mesh(
            vertices=np.asarray(merged.vertices, dtype=np.float32),
            faces=np.asarray(merged.faces, dtype=np.int32),
            vertex_normals=np.asarray(merged.vertex_normals, dtype=np.float32),
        )
        preview = render_preview(mesh, image_size=(size, size))
        preview = preview[..., :3].astype(np.float32) / 255.0
        return torch.from_numpy(preview).unsqueeze(0)
    except Exception as exc:
        raise RuntimeError(f"Native GLB was written but preview validation failed: {exc}") from exc


def run_native_image_to_3d(
    image: torch.Tensor,
    output_dir: str | Path,
    filename_prefix: str = "trellis2_native",
    seed: int = 42,
    resolution: int = 512,
    atlas_size: int = 1024,
    max_tokens: int = 8192,
    background_removal: str = "birefnet",
    uv_mode: str = "xatlas",
    quantization: str = "Q4_K_M",
    download_missing: bool = True,
    native_models_only: bool = False,
    require_ilintar_q4: bool = False,
    native_models_dir: str | Path | None = None,
    root: str | Path = DEFAULT_ROOT,
) -> Tuple[str, torch.Tensor, str]:
    """Run the complete native sparse pipeline and return its PBR GLB."""
    if resolution != 512:
        raise ValueError("RTX 3050 production profile currently supports resolution=512 only")
    if background_removal not in {"birefnet", "threshold"}:
        raise ValueError("background_removal must be 'birefnet' or 'threshold'")
    if uv_mode not in {"xatlas", "box"}:
        raise ValueError("uv_mode must be 'xatlas' or 'box'")

    try:
        import folder_paths
        comfy_models_root = Path(folder_paths.models_dir)
    except ImportError:
        comfy_models_root = Path(root).parent
    runtime_models = Path(root) / "models"
    if native_models_only:
        # ilintar/trellis2-gguf exports the exact trellis.cpp filenames. Do
        # not pass these through the Aero adapter, which intentionally rewrites
        # official tensor names for a different checkpoint layout.
        models = Path(native_models_dir) if native_models_dir is not None else runtime_models
        logger.info("Using direct native GGUF profile: %s", models)
    else:
        from .aero_native_adapter import prepare_aero_native_models
        logger.info(
            "Preparing Aero-Ex native profile: quantization=%s, resolution=%d",
            quantization, resolution,
        )
        models = prepare_aero_native_models(
            comfy_models_root, runtime_models, quantization=quantization, resolution=resolution,
            download_missing=download_missing,
        )
    executable, models = validate_native_backend(
        root, models_override=models, require_birefnet=background_removal == "birefnet",
    )
    if require_ilintar_q4:
        # The files have already been isolated in the dedicated ilintar/q4
        # directory. Validate presence there instead of guessing quant size:
        # Q4 files can legitimately vary in container overhead.
        for flow_name in ("ss_flow.gguf", "shape_flow_512.gguf", "tex_flow_512.gguf"):
            flow = models / flow_name
            if not flow.is_file() or flow.stat().st_size < 1024:
                raise RuntimeError(
                    f"{flow_name} is missing from the ilintar Q4 profile. "
                    "Install the matching files from ilintar/trellis2-gguf/q4 into "
                    f"{models} before running this workflow."
                )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename_prefix).strip("._") or "trellis2_native"
    output_path = output_dir / f"{safe_prefix}_{int(time.time())}.glb"

    with tempfile.TemporaryDirectory(prefix="trellis2-native-") as temp_dir:
        input_path = Path(temp_dir) / "input.png"
        _save_comfy_image(image, input_path)
        command = [
            str(executable), str(input_path), str(output_path),
            "--models", str(models),
            "--gpu", "0",
            "--require-gpu",
            "--res", str(resolution),
            "--max-tokens", str(max_tokens),
            "--seed", str(seed),
            "--bg-removal", background_removal,
            "--atlas", str(atlas_size),
            "--tex-res", "512",
            "--webp", "off",
            "--xatlas" if uv_mode == "xatlas" else "--box-uv",
        ]
        env = os.environ.copy()
        runtime_lib = str(Path(root) / "runtime")
        env["LD_LIBRARY_PATH"] = runtime_lib + (
            os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
        logger.info("Starting native TRELLIS.2 pipeline: resolution=%d, seed=%d", resolution, seed)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        log_tail = []
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip()
            if line:
                logger.info("[native] %s", line)
                log_tail.append(line)
                log_tail = log_tail[-30:]
        return_code = process.wait()
        if return_code:
            raise RuntimeError(
                f"Native TRELLIS.2 exited with code {return_code}.\n"
                + "\n".join(log_tail)
            )

    if not output_path.is_file() or output_path.stat().st_size < 1024:
        raise RuntimeError("Native TRELLIS.2 reported success but did not create a valid GLB")
    preview = _native_preview(output_path)
    repaired_texture_tensors = 0
    if not native_models_only:
        from .aero_native_adapter import texture_repair_count
        repaired_texture_tensors = texture_repair_count(models)
    checkpoint = "ilintar/trellis2-gguf/q4" if native_models_only else "Aero-Ex/Trellis2-GGUF"
    summary = (
        f"production=native; runtime=trellis.cpp; resolution={resolution}; "
        f"checkpoint={checkpoint}; quantization={quantization}; "
        f"texture_zero_tensors_repaired={repaired_texture_tensors}; "
        f"topology=O-Voxel/FlexiDualGrid; texture=baseColor+metallicRoughness+alpha; "
        f"normal_map=none; uv={uv_mode}; fallback_stages=none; "
        f"glb_bytes={output_path.stat().st_size}"
    )
    return str(output_path.resolve()), preview, summary
