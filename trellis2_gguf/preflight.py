"""Production preflight for a Trellis2-GGUF bundle."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict


def validate_bundle(bundle: Dict[str, Any], verify_decoder_weights: bool = True) -> Dict[str, Any]:
    """Return an auditable pass/fail report without downloading anything."""
    report: Dict[str, Any] = {"ok": True, "runtime": bundle.get("metadata", {}).get("runtime", "unknown"), "checks": []}

    def check(name: str, ok: bool, detail: str) -> None:
        report["checks"].append({"name": name, "ok": ok, "detail": detail})
        report["ok"] &= ok

    check(
        "runtime_mode",
        report["runtime"] == "native",
        "Production fidelity requires the Trellis2NativeProductionV2 node; "
        "gguf_compat modular stages are diagnostic-only approximations",
    )
    for name, value in {**bundle.get("assets", {}), **bundle.get("shared_assets", {})}.items():
        check(f"asset:{name}", bool(value) and Path(value).is_file() and Path(value).stat().st_size > 0,
              str(value))

    has_torch = importlib.util.find_spec("torch") is not None
    check("python:torch", has_torch, "PyTorch is required for inference and checkpoint validation")
    check("python:safetensors", importlib.util.find_spec("safetensors") is not None,
          "safetensors is required to validate decoder checkpoints")
    if not (verify_decoder_weights and has_torch and importlib.util.find_spec("safetensors")):
        return report

    from .slat import (SparseStructureDecoder, ShapeDecoder, TextureDecoder,
                       ShapeEncoder, TextureEncoder, load_decoder_weights)
    factories = {
        "structure_decoder": lambda: SparseStructureDecoder(8), "shape_decoder": lambda: ShapeDecoder(32),
        "texture_decoder": lambda: TextureDecoder(32), "shape_encoder": ShapeEncoder,
        "texture_encoder": TextureEncoder,
    }
    for name, factory in factories.items():
        path = bundle.get("shared_assets", {}).get(name)
        if not path or not Path(path).is_file():
            check(f"weights:{name}", False, "checkpoint missing")
            continue
        try:
            model = factory()
            load_decoder_weights(model, path, require_full_match=True)
            check(f"weights:{name}", True, "100% model/source key and shape match")
        except Exception as exc:
            check(f"weights:{name}", False, str(exc))
        finally:
            if "model" in locals():
                del model
    return report
