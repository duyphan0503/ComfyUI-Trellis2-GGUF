"""Prepare Aero-Ex checkpoints for the native sparse TRELLIS.2 runtime.

Flow GGUF files are used byte-for-byte.  Safetensors decoders and DINOv3 are
losslessly repackaged as F16/F32 GGUF because trellis.cpp streams GGUF tensors
directly to its backend.  Repacking does not quantize or alter learned values.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np


LOCAL_MODELS_ROOT = Path(__file__).resolve().parent.parent / "models" / "Trellis2"


FLOW_NAMES = {
    "ss_flow.gguf": "ss_flow_img_dit_1_3B_64_bf16_{quant}.gguf",
    "shape_flow_512.gguf": "slat_flow_img2shape_dit_1_3B_512_bf16_{quant}.gguf",
    "shape_flow_1024.gguf": "slat_flow_img2shape_dit_1_3B_1024_bf16_{quant}.gguf",
    "tex_flow_512.gguf": "slat_flow_imgshape2tex_dit_1_3B_512_bf16_{quant}.gguf",
    "tex_flow_1024.gguf": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16_{quant}.gguf",
}

DECODER_SOURCES = {
    "ss_dec.gguf": ("decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors", "trellis2-ss-dec", False),
    "shape_dec.gguf": ("decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors", "trellis2-shape-dec", True),
    "tex_dec.gguf": ("decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors", "trellis2-tex-dec", True),
}

EXPECTED_TENSOR_COUNTS = {
    "dinov3.gguf": 316,
    "ss_flow.gguf": 640,
    "ss_dec.gguf": 74,
    "shape_flow_512.gguf": 640,
    "shape_dec.gguf": 292,
    "tex_flow_512.gguf": 640,
    "tex_dec.gguf": 284,
}

FLOW_RUNTIME_KEYS = {
    "input_layer.weight",
    "input_layer.bias",
    "out_layer.weight",
    "out_layer.bias",
    "t_embedder.mlp.0.weight",
    "adaLN_modulation.1.weight",
}


def _required_flow_outputs(resolution: int) -> set[str]:
    """Return every flow used by the native runtime at a target resolution.

    The 1024 pipeline is a cascade: it runs the 512 low-resolution flow first,
    then upsamples through the 1024 flow.  Both model families therefore have
    to be present in a 1024 profile.
    """
    outputs = {"ss_flow.gguf", "shape_flow_512.gguf", "tex_flow_512.gguf"}
    if resolution == 1024:
        outputs.update({"shape_flow_1024.gguf", "tex_flow_1024.gguf"})
    return outputs


def _require(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(f"Aero-Ex {label} is missing or incomplete: {path}")
    return path


def _resolve_aero_asset(aero: Path, relative: str, label: str) -> Path:
    """Resolve immutable support assets from ComfyUI or the local node bundle."""
    candidates = (aero / relative, LOCAL_MODELS_ROOT / relative)
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size >= 1024:
            return candidate
    raise FileNotFoundError(
        f"Aero-Ex {label} is missing or incomplete. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def _add_tensor(writer, name: str, array: np.ndarray) -> None:
    if array.ndim >= 2:
        array = array.astype(np.float16, copy=False)
    else:
        array = array.astype(np.float32, copy=False)
    writer.add_tensor(name, np.ascontiguousarray(array))


def _write_gguf_atomic(destination: Path, architecture: str, tensors, source: Path) -> None:
    import gguf

    destination.parent.mkdir(parents=True, exist_ok=True)
    stamp = destination.with_suffix(destination.suffix + ".source.json")
    fingerprint = {"path": str(source.resolve()), "bytes": source.stat().st_size,
                   "mtime_ns": source.stat().st_mtime_ns, "adapter": 1}
    if destination.is_file() and destination.stat().st_size > 1024 and stamp.is_file():
        try:
            if json.loads(stamp.read_text(encoding="utf-8")) == fingerprint:
                return
        except (OSError, json.JSONDecodeError):
            pass

    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    writer = gguf.GGUFWriter(str(temporary), architecture)
    writer.add_string("general.name", destination.stem)
    writer.add_string("trellis.source_repo", "Aero-Ex/Trellis2-GGUF")
    for name, array in tensors:
        _add_tensor(writer, name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    os.replace(temporary, destination)
    stamp.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")


def _rewrite_flow_gguf(
    source: Path, destination: Path, repair_fp8: Path | None = None,
) -> None:
    """Rename official DiT keys while preserving every quantized data block."""
    import gguf
    from gguf import GGUFValueType as VT

    fingerprint = {"path": str(source.resolve()), "bytes": source.stat().st_size,
                   "mtime_ns": source.stat().st_mtime_ns, "adapter": 3}
    if repair_fp8 is not None:
        fingerprint["repair_path"] = str(repair_fp8.resolve())
        fingerprint["repair_bytes"] = repair_fp8.stat().st_size
        fingerprint["repair_mtime_ns"] = repair_fp8.stat().st_mtime_ns
    stamp = destination.with_suffix(destination.suffix + ".source.json")
    if destination.is_file() and destination.stat().st_size > 1024 and stamp.is_file():
        try:
            if json.loads(stamp.read_text(encoding="utf-8")) == fingerprint:
                return
        except (OSError, json.JSONDecodeError):
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    reader = gguf.GGUFReader(str(source))
    architecture = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(str(temporary), architecture)
    reserved = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for key, field in reader.fields.items():
        if key in reserved:
            continue
        value_type = field.types[0]
        value = field.contents()
        if value_type == VT.ARRAY:
            writer.add_key_value(key, value, VT.ARRAY, sub_type=field.types[1])
        else:
            writer.add_key_value(key, value, value_type)
    writer.add_string("trellis.source_repo", "Aero-Ex/Trellis2-GGUF")

    aliases = {
        "img_in": "input_layer",
        "final_layer": "out_layer",
        "time_in": "t_embedder",
        "guidance_in": "adaLN_modulation.1",
    }
    repair_checkpoint = None
    repair_keys = set()
    if repair_fp8 is not None:
        from safetensors import safe_open
        repair_checkpoint = safe_open(str(repair_fp8), framework="pt", device="cpu")
        repair_keys = set(repair_checkpoint.keys())
    repaired = 0
    try:
        for tensor in reader.tensors:
            name = tensor.name
            for official, native in aliases.items():
                if name == official or name.startswith(official + "."):
                    name = native + name[len(official):]
                    break
            replacement = None
            if repair_checkpoint is not None and tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                raw = np.asarray(tensor.data)
                scale_name = name + "_scale"
                if not np.any(raw) and name in repair_keys and scale_name in repair_keys:
                    value = repair_checkpoint.get_tensor(name).float()
                    scale = repair_checkpoint.get_tensor(scale_name).float()
                    replacement = (value * scale).numpy().astype(np.float32)
                    if np.any(replacement):
                        repaired += 1
                    else:
                        replacement = None
            if replacement is not None:
                writer.add_tensor(name, np.ascontiguousarray(replacement))
            else:
                writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
    finally:
        if repair_checkpoint is not None:
            repair_checkpoint.__exit__(None, None, None)
    writer.add_uint32("trellis.repaired_zero_tensors", repaired)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    os.replace(temporary, destination)
    stamp.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")


def _find_flow(
    models_root: Path, aero: Path, filename: str, family: str,
    download_missing: bool,
) -> Path:
    candidates = [
        aero / family / filename,
        aero / filename,
        models_root / "diffusion_models" / "trellis2-gguf" / filename,
        models_root / "diffusion_models" / filename,
        models_root / "Trellis2" / family / filename,
        models_root / "Trellis2" / filename,
        models_root / "trellis2-native" / "models" / filename,
        models_root / "trellis2-ilintar-q4" / "q4" / filename,
        Path(__file__).resolve().parent.parent / "models" / "Trellis2" / family / filename,
        Path(__file__).resolve().parent.parent / "models" / "Trellis2" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate

    # Try local cache without any network request
    try:
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(
            repo_id="Aero-Ex/Trellis2-GGUF",
            filename=f"{family}/{filename}",
            local_dir=str(aero),
            local_files_only=True,
        )
        if Path(cached).is_file() and Path(cached).stat().st_size > 1024:
            return Path(cached)
    except Exception:
        pass

    if download_missing:
        try:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(
                repo_id="Aero-Ex/Trellis2-GGUF",
                filename=f"{family}/{filename}",
                local_dir=str(aero),
            ))
        except Exception as exc:
            raise RuntimeError(f"Failed to download Aero-Ex {family}/{filename}: {exc}") from exc
    raise FileNotFoundError(
        f"Aero-Ex flow is missing: {filename}. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def _ensure_texture_repair_source(
    aero: Path, resolution: int, download_missing: bool,
) -> Path:
    relative = f"texture/slat_flow_imgshape2tex_dit_1_3B_{resolution}_bf16_fp8.safetensors"
    filename = f"slat_flow_imgshape2tex_dit_1_3B_{resolution}_bf16_fp8.safetensors"
    candidates = [
        aero / relative,
        aero / filename,
        aero.parent / "diffusion_models" / "trellis2-gguf" / filename,
        aero.parent / "Trellis2" / relative,
        aero.parent / "Trellis2" / filename,
        Path(__file__).resolve().parent.parent / "models" / "Trellis2" / relative,
        Path(__file__).resolve().parent.parent / "models" / "Trellis2" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate

    # Try local cache without network request
    try:
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(
            repo_id="Aero-Ex/Trellis2-GGUF",
            filename=relative,
            local_dir=str(aero),
            local_files_only=True,
        )
        if Path(cached).is_file() and Path(cached).stat().st_size > 1024:
            return Path(cached)
    except Exception:
        pass

    if not download_missing:
        raise FileNotFoundError(
            f"Texture integrity repair source is missing: {aero / relative}"
        )
    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id="Aero-Ex/Trellis2-GGUF",
            filename=relative,
            local_dir=str(aero),
        )
    except Exception as exc:
        raise RuntimeError(
            "Aero-Ex quantized texture GGUF contains zeroed learned tensors. "
            f"The repair source {relative} is required and could not be downloaded: {exc}"
        ) from exc
    return Path(downloaded)


def _decoder_tensors(source: Path, sparse_conv: bool):
    from safetensors import safe_open

    with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
        for name in checkpoint.keys():
            array = checkpoint.get_tensor(name).float().numpy()
            if array.ndim == 5:
                if sparse_conv:
                    co, _, _, _, ci = array.shape
                    array = array.reshape(co, 27, ci)
                else:
                    oc, ic, kd, kh, kw = array.shape
                    array = array.reshape(oc * ic, kd, kh, kw)
            yield name, array


def _dinov3_tensors(source: Path):
    from safetensors import safe_open

    with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
        def get(name: str) -> np.ndarray:
            return checkpoint.get_tensor(name).float().numpy()

        yield "cls_token", get("embeddings.cls_token")
        yield "reg_token", get("embeddings.register_tokens")
        yield "patch_embed.proj.weight", get("embeddings.patch_embeddings.weight")
        yield "patch_embed.proj.bias", get("embeddings.patch_embeddings.bias")
        for index in range(24):
            src = f"layer.{index}"
            dst = f"blocks.{index}"
            qkv = np.concatenate([
                get(f"{src}.attention.q_proj.weight"),
                get(f"{src}.attention.k_proj.weight"),
                get(f"{src}.attention.v_proj.weight"),
            ], axis=0)
            yield f"{dst}.attn.qkv.weight", qkv
            yield f"{dst}.attn.proj.weight", get(f"{src}.attention.o_proj.weight")
            yield f"{dst}.attn.proj.bias", get(f"{src}.attention.o_proj.bias")
            yield f"{dst}.gamma_1", get(f"{src}.layer_scale1.lambda1")
            yield f"{dst}.gamma_2", get(f"{src}.layer_scale2.lambda1")
            yield f"{dst}.mlp.fc1.weight", get(f"{src}.mlp.up_proj.weight")
            yield f"{dst}.mlp.fc1.bias", get(f"{src}.mlp.up_proj.bias")
            yield f"{dst}.mlp.fc2.weight", get(f"{src}.mlp.down_proj.weight")
            yield f"{dst}.mlp.fc2.bias", get(f"{src}.mlp.down_proj.bias")
            yield f"{dst}.norm1.weight", get(f"{src}.norm1.weight")
            yield f"{dst}.norm1.bias", get(f"{src}.norm1.bias")
            yield f"{dst}.norm2.weight", get(f"{src}.norm2.weight")
            yield f"{dst}.norm2.bias", get(f"{src}.norm2.bias")


def _atomic_symlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    if destination.exists() and not destination.is_symlink():
        raise RuntimeError(f"Refusing to overwrite non-symlink model cache entry: {destination}")
    temporary = destination.with_name(destination.name + ".link-part")
    if temporary.is_symlink():
        temporary.unlink()
    os.symlink(source.resolve(), temporary)
    os.replace(temporary, destination)


def prepare_aero_native_models(
    models_root: str | Path,
    runtime_models: str | Path,
    quantization: str = "Q4_K_M",
    resolution: int = 512,
    download_missing: bool = True,
) -> Path:
    """Return a trellis.cpp model directory backed by Aero-Ex assets."""
    if quantization not in {"Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}:
        raise ValueError(f"Unsupported Aero-Ex quantization: {quantization}")
    if resolution not in {512, 1024}:
        raise ValueError("Aero-Ex native resolution must be 512 or 1024")

    models_root = Path(models_root)
    aero = models_root / "Trellis2"
    runtime_models = Path(runtime_models)
    cache = aero / "native_cache"
    profile = cache / f"{quantization}_{resolution}"

    for output, (relative, architecture, sparse) in DECODER_SOURCES.items():
        source = _resolve_aero_asset(aero, relative, output)
        _write_gguf_atomic(cache / output, architecture, _decoder_tensors(source, sparse), source)

    dino_source = _resolve_aero_asset(
        aero, "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors", "DINOv3",
    )
    _write_gguf_atomic(cache / "dinov3.gguf", "dinov3-vitl16", _dinov3_tensors(dino_source), dino_source)

    required_flow_outputs = _required_flow_outputs(resolution)
    for output, template in FLOW_NAMES.items():
        if output not in required_flow_outputs:
            continue
        family = "shape" if output.startswith("shape_") else "texture" if output.startswith("tex_") else "refiner"
        source = _find_flow(
            models_root, aero, template.format(quant=quantization), family,
            download_missing=download_missing,
        )
        converted = cache / f"{Path(output).stem}_{quantization}.gguf"
        repair = (
            _ensure_texture_repair_source(aero, resolution, download_missing)
            if output.startswith("tex_") else None
        )
        _rewrite_flow_gguf(source, converted, repair_fp8=repair)
        _atomic_symlink(converted, profile / output)
    for output in (*DECODER_SOURCES.keys(), "dinov3.gguf"):
        _atomic_symlink(cache / output, profile / output)

    # Background removal is a helper model outside the TRELLIS.2 checkpoint.
    # It remains optional when the node is configured with threshold removal.
    birefnet = runtime_models / "birefnet.gguf"
    if birefnet.is_file():
        _atomic_symlink(birefnet, profile / "birefnet.gguf")
    validate_aero_profile(profile, resolution=resolution)
    return profile


def describe_aero_profile(profile: Path) -> Dict[str, int]:
    return {path.name: path.stat().st_size for path in sorted(profile.glob("*.gguf"))}


def validate_aero_profile(profile: str | Path, resolution: int = 512) -> Dict[str, int]:
    """Fail closed if an adapted Aero profile cannot satisfy trellis.cpp."""
    import gguf

    profile = Path(profile)
    expected = dict(EXPECTED_TENSOR_COUNTS)
    if resolution == 1024:
        expected["shape_flow_1024.gguf"] = expected["shape_flow_512.gguf"]
        expected["tex_flow_1024.gguf"] = expected["tex_flow_512.gguf"]
    audited: Dict[str, int] = {}
    for filename, expected_count in expected.items():
        path = _require(profile / filename, filename)
        reader = gguf.GGUFReader(str(path))
        names = [tensor.name for tensor in reader.tensors]
        if len(names) != expected_count or len(names) != len(set(names)):
            raise RuntimeError(
                f"Aero-Ex profile integrity failed for {filename}: "
                f"expected {expected_count} unique tensors, found {len(names)}"
            )
        if "flow" in filename:
            missing = sorted(FLOW_RUNTIME_KEYS.difference(names))
            stale = sorted(
                name for name in names
                if name.split(".", 1)[0] in {"img_in", "final_layer", "time_in", "guidance_in"}
            )
            if missing or stale:
                raise RuntimeError(
                    f"Aero-Ex flow mapping failed for {filename}: "
                    f"missing runtime keys={missing}, stale official keys={stale[:10]}"
                )
        audited[filename] = len(names)
    return audited


def texture_repair_count(profile: str | Path, resolution: int = 512) -> int:
    import gguf

    reader = gguf.GGUFReader(str(Path(profile) / f"tex_flow_{resolution}.gguf"))
    field = reader.fields.get("trellis.repaired_zero_tensors")
    return int(field.contents()) if field is not None else 0
