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


def apply_front_photo_texture(
    glb_path: str | Path,
    cutout_path: str | Path,
    front_normal_threshold: float = 0.05,
) -> dict:
    """Add a lossless front-photo UV region while retaining native PBR elsewhere.

    Native texture SLAT is useful for unseen surfaces, but a 512/Q4 decode can
    erase identity-critical details such as eyes, nostrils, and lips.  A single
    UV set cannot use both the generated atlas and a planar photo projection,
    so vertices are split at the front/side boundary and a two-region atlas is
    emitted: native PBR on the left, source-photo projection on the right.
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial

    glb_path = Path(glb_path)
    cutout_path = Path(cutout_path)
    scene = trimesh.load(str(glb_path), force="scene")
    geometries = list(scene.geometry.values())
    if len(geometries) != 1:
        raise RuntimeError(
            f"Front photo matching expects one native mesh, found {len(geometries)}"
        )
    geometry = geometries[0]
    visual = geometry.visual
    uv = getattr(visual, "uv", None)
    material = getattr(visual, "material", None)
    native_base = getattr(material, "baseColorTexture", None)
    if uv is None or native_base is None:
        raise RuntimeError("Native GLB has no UV/baseColor texture to photo-match")

    vertices = np.asarray(geometry.vertices, dtype=np.float32)
    faces = np.asarray(geometry.faces, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float32)
    photo = np.asarray(Image.open(cutout_path).convert("RGB"), dtype=np.uint8)
    foreground_mask = photo.max(axis=-1) > 4
    foreground = np.argwhere(foreground_mask)
    if not len(foreground):
        raise RuntimeError("Background-removal cutout contains no visible foreground")

    normals = np.asarray(geometry.vertex_normals, dtype=np.float32)

    photo_h, photo_w = photo.shape[:2]
    fg_y0, fg_x0 = foreground.min(axis=0)
    fg_y1, fg_x1 = foreground.max(axis=0)
    # Geometry and source silhouettes never agree pixel-perfectly. Extending
    # the nearest foreground texel into the transparent/black background
    # prevents black outlines where a generated shoulder, breast, or finger is
    # a few pixels wider than the photograph.
    if not foreground_mask.all():
        from scipy.ndimage import distance_transform_edt
        _, nearest = distance_transform_edt(~foreground_mask, return_indices=True)
        photo = photo[nearest[0], nearest[1]]
    vx0, vy0 = vertices[:, :2].min(axis=0)
    vx1, vy1 = vertices[:, :2].max(axis=0)
    sx = fg_x0 + (vertices[:, 0] - vx0) / max(float(vx1 - vx0), 1e-8) * (fg_x1 - fg_x0)
    sy = fg_y1 - (vertices[:, 1] - vy0) / max(float(vy1 - vy0), 1e-8) * (fg_y1 - fg_y0)
    photo_uv = np.stack(
        (0.5 + 0.5 * sx / max(photo_w - 1, 1), 1.0 - sy / max(photo_h - 1, 1)),
        axis=-1,
    ).astype(np.float32)
    native_uv = uv.copy()
    native_uv[:, 0] *= 0.5

    face_normals = normals[faces].mean(axis=1)
    photo_faces = face_normals[:, 2] > float(front_normal_threshold)
    # Give each source vertex one photo variant and one native variant. This
    # creates a clean UV seam without expanding to three unique vertices per
    # triangle (which made otherwise compact GLBs unnecessarily large).
    vertex_count = len(vertices)
    split_vertices = np.concatenate((vertices, vertices), axis=0)
    split_normals = np.concatenate((normals, normals), axis=0)
    split_uv = np.concatenate((photo_uv, native_uv), axis=0)
    split_faces = np.where(photo_faces[:, None], faces, faces + vertex_count)

    native_rgba = np.asarray(native_base.convert("RGBA"), dtype=np.uint8)
    atlas_h, atlas_w = native_rgba.shape[:2]
    photo_rgba = np.asarray(
        Image.fromarray(photo).resize((atlas_w, atlas_h), Image.Resampling.LANCZOS).convert("RGBA"),
        dtype=np.uint8,
    )
    base_atlas = np.concatenate((native_rgba, photo_rgba), axis=1)

    native_mr_image = getattr(material, "metallicRoughnessTexture", None)
    if native_mr_image is not None:
        native_mr = np.asarray(native_mr_image.convert("RGBA"), dtype=np.uint8)
        if native_mr.shape[:2] != (atlas_h, atlas_w):
            native_mr = np.asarray(
                Image.fromarray(native_mr).resize((atlas_w, atlas_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    else:
        native_mr = np.full((atlas_h, atlas_w, 4), [0, 190, 0, 255], dtype=np.uint8)
    photo_mr = np.full((atlas_h, atlas_w, 4), [0, 205, 0, 255], dtype=np.uint8)
    mr_atlas = np.concatenate((native_mr, photo_mr), axis=1)

    output_mesh = trimesh.Trimesh(
        vertices=split_vertices,
        faces=split_faces,
        vertex_normals=split_normals,
        process=False,
    )
    output_mesh.visual = trimesh.visual.TextureVisuals(
        uv=split_uv,
        material=PBRMaterial(
            baseColorTexture=Image.fromarray(base_atlas),
            metallicRoughnessTexture=Image.fromarray(mr_atlas),
            metallicFactor=1.0,
            roughnessFactor=1.0,
        ),
    )
    temporary = glb_path.with_suffix(".photo-match.glb")
    temporary.write_bytes(output_mesh.export(file_type="glb"))
    os.replace(temporary, glb_path)
    return {
        "photo_matched_faces": int(photo_faces.sum()),
        "generated_faces": int((~photo_faces).sum()),
        "atlas_width": int(base_atlas.shape[1]),
        "atlas_height": int(base_atlas.shape[0]),
    }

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
    resolution: int = 512,
) -> Tuple[Path, Path]:
    root = Path(root)
    executable = root / "runtime" / "trellis-cli"
    models = Path(models_override) if models_override is not None else root / "models"
    problems = []
    if not executable.is_file() or not os.access(executable, os.X_OK):
        problems.append(f"missing executable {executable}")
    if resolution not in {512, 1024}:
        problems.append(f"unsupported native model resolution {resolution}")
    required_models = list(REQUIRED_MODELS)
    if resolution == 1024:
        required_models.extend(("shape_flow_1024.gguf", "tex_flow_1024.gguf"))
    for name in required_models:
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


def _save_comfy_image(image: torch.Tensor, path: Path, mask: torch.Tensor | None = None) -> None:
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Expected ComfyUI IMAGE [B,H,W,C], got {tuple(image.shape)}")
    array = (image.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    if mask is not None:
        if mask.ndim == 3:
            mask = mask[0]
        mask_np = (mask.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
        if mask_np.shape[:2] != array.shape[:2]:
            mask_np = np.asarray(Image.fromarray(mask_np).resize((array.shape[1], array.shape[0]), Image.Resampling.BILINEAR))
        rgb = array[..., :3]
        array = np.dstack([rgb, mask_np])
        Image.fromarray(array).save(path)
    else:
        Image.fromarray(array).save(path)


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
    photo_match_front: bool = True,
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
        resolution=resolution,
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
        if photo_match_front:
            command.append("--dump-bg")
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
    photo_match_report = None
    if photo_match_front:
        cutout_path = output_path.with_name(output_path.stem + "_cutout.png")
        if not cutout_path.is_file():
            raise RuntimeError("Native background removal did not emit the required photo-match cutout")
        photo_match_report = apply_front_photo_texture(output_path, cutout_path)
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
        f"photo_match_front={photo_match_report is not None}; "
        f"photo_matched_faces={photo_match_report['photo_matched_faces'] if photo_match_report else 0}; "
        f"topology=O-Voxel/FlexiDualGrid; texture=frontPhoto+nativeRearPBR; "
        f"normal_map=none; uv={uv_mode}; fallback_stages=none; "
        f"glb_bytes={output_path.stat().st_size}"
    )
    return str(output_path.resolve()), preview, summary


def run_native_shape_geometry(
    image: torch.Tensor,
    mask: torch.Tensor | None = None,
    seed: int = 42,
    resolution: int = 512,
    max_tokens: int = 8192,
    background_removal: str = "none (Pre-processed)",
    quantization: str = "Q4_K_M",
    download_missing: bool = True,
    generate_texture: bool = True,
    root: str | Path = DEFAULT_ROOT,
    progress_callback = None,
) -> Tuple[torch.Tensor, Any, torch.Tensor]:
    """Generate accurate O-Voxel geometry mesh using native backend with progress streaming."""
    try:
        import folder_paths
        comfy_models_root = Path(folder_paths.models_dir)
    except ImportError:
        comfy_models_root = Path(root).parent
    runtime_models = Path(root) / "models"

    is_preprocessed = background_removal in {"none", "none (Pre-processed)", "threshold", "already removed"}
    bg_mode = "threshold" if is_preprocessed else background_removal

    from .aero_native_adapter import prepare_aero_native_models
    models = prepare_aero_native_models(
        comfy_models_root, runtime_models, quantization=quantization, resolution=resolution,
        download_missing=download_missing,
    )
    executable, models = validate_native_backend(
        root, models_override=models, require_birefnet=not is_preprocessed,
        resolution=resolution,
    )

    with tempfile.TemporaryDirectory(prefix="trellis2-shape-") as temp_dir:
        input_path = Path(temp_dir) / "input.png"
        output_path = Path(temp_dir) / "shape.glb"
        _save_comfy_image(image, input_path, mask=mask)
        command = [
            str(executable), str(input_path), str(output_path),
            "--models", str(models),
            "--gpu", "0",
            "--require-gpu",
            "--res", str(resolution),
            "--max-tokens", str(max_tokens),
            "--seed", str(seed),
            "--bg-removal", bg_mode,
        ]
        if generate_texture:
            # The modular workflow still needs Stage 3 here: a single front
            # photograph cannot provide rear/side appearance.  trellis.cpp's
            # texture flow generates those unseen surfaces and xatlas creates
            # the non-overlapping UV islands expected by Blender/glTF.
            command.extend(("--xatlas", "--webp", "off"))
        else:
            command.extend(("--no-texture", "--box-uv"))
        env = os.environ.copy()
        runtime_lib = str(Path(root) / "runtime")
        env["LD_LIBRARY_PATH"] = runtime_lib + (
            os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
        logger.info(
            "Starting native TRELLIS.2 Shape Generation: resolution=%d, seed=%d, texture=%s",
            resolution, seed, generate_texture,
        )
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
                logger.info("[shape-native] %s", line)
                log_tail.append(line)
                log_tail = log_tail[-30:]
                if progress_callback is not None:
                    step_match = re.search(r"(\d+)/(\d+)", line)
                    if step_match:
                        cur_step, total_step = int(step_match.group(1)), int(step_match.group(2))
                        progress_callback(cur_step, total_step, line)

        return_code = process.wait()
        if return_code:
            raise RuntimeError(
                f"Native Shape Generation exited with code {return_code}.\n"
                + "\n".join(log_tail)
            )

        if not output_path.is_file() or output_path.stat().st_size < 1024:
            raise RuntimeError("Native Shape Generation did not produce a valid mesh")

        from .mesh_utils import load_trellis2_mesh_from_glb
        mesh = load_trellis2_mesh_from_glb(output_path)
        preview = _native_preview(output_path, size=resolution)
        shape_latents = torch.zeros((1, mesh.num_vertices, 32), dtype=torch.float32)
        return shape_latents, mesh, preview
