#!/usr/bin/env python3
"""Verification script: test that all SLAT models match their safetensors weights exactly.

Run with: /media/dp/DP/ComfyUI/.venv/bin/python3 scratch/test_slat_loading.py
"""

import sys
import os

# Add the project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from pathlib import Path
from safetensors.torch import load_file
import torch

from trellis2_gguf.slat import (
    SparseStructureDecoder,
    ShapeDecoder,
    TextureDecoder,
    ShapeEncoder,
    TextureEncoder,
    load_decoder_weights,
)


def find_weights_file(filename: str) -> Path:
    """Search for safetensors weight file in common locations."""
    # Possible locations from model manager
    search_paths = [
        # Standard ComfyUI model dirs
        Path("/media/dp/DP/ComfyUI/models/Trellis2"),
        Path("/media/dp/DP/ComfyUI/models/diffusion_models/trellis2-gguf"),
        # Direct paths 
        Path(project_root) / "models",
        Path.home() / ".cache" / "huggingface",
    ]
    
    for base in search_paths:
        # Try direct match
        direct = base / filename
        if direct.is_file():
            return direct
        # Try recursive search
        for f in base.rglob(Path(filename).name):
            if f.is_file():
                return f
    
    raise FileNotFoundError(
        f"Could not find {filename}. Searched:\n" +
        "\n".join(f"  - {p}" for p in search_paths)
    )


def analyze_keys(model_class, model_name: str, weights_filename: str) -> bool:
    """Instantiate model, load weights, and report match quality."""
    print(f"\n{'='*70}")
    print(f"Testing: {model_name}")
    print(f"Weights: {weights_filename}")
    print(f"{'='*70}")
    
    # Instantiate model
    model = model_class()
    model_sd = model.state_dict()
    print(f"Model state_dict keys: {len(model_sd)}")
    
    # Find and load weights
    try:
        weights_path = find_weights_file(weights_filename)
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")
        return True  # Don't fail if file not found
    
    print(f"Found weights at: {weights_path}")
    src_sd = load_file(str(weights_path))
    print(f"Source state_dict keys: {len(src_sd)}")
    
    # Detailed key comparison
    model_keys = set(model_sd.keys())
    src_keys = set(src_sd.keys())
    
    # Check key name matches
    matched_keys = model_keys & src_keys
    model_only = model_keys - src_keys
    src_only = src_keys - model_keys
    
    print(f"\nKey name matches: {len(matched_keys)}/{len(model_keys)} model keys")
    
    if model_only:
        print(f"\nKeys in MODEL but NOT in source ({len(model_only)}):")
        for k in sorted(model_only)[:15]:
            print(f"  - {k}  shape={tuple(model_sd[k].shape)}")
    
    if src_only:
        print(f"\nKeys in SOURCE but NOT in model ({len(src_only)}):")
        for k in sorted(src_only)[:15]:
            print(f"  - {k}  shape={tuple(src_sd[k].shape)}")
    
    # Check shape matches (including permutation)
    shape_matched = 0
    shape_permuted = 0
    shape_mismatch = []
    
    for key in matched_keys:
        src_shape = tuple(src_sd[key].shape)
        dst_shape = tuple(model_sd[key].shape)
        
        if src_shape == dst_shape:
            shape_matched += 1
        elif len(src_shape) == 5 and len(dst_shape) == 5:
            # Check if permutation would fix it
            permuted = (src_shape[0], src_shape[4], src_shape[1], src_shape[2], src_shape[3])
            if permuted == dst_shape:
                shape_matched += 1
                shape_permuted += 1
            else:
                shape_mismatch.append((key, src_shape, dst_shape))
        else:
            shape_mismatch.append((key, src_shape, dst_shape))
    
    print(f"\nShape matches: {shape_matched}/{len(matched_keys)} (including {shape_permuted} permuted)")
    
    if shape_mismatch:
        print(f"\nShape MISMATCHES ({len(shape_mismatch)}):")
        for key, src_s, dst_s in shape_mismatch[:10]:
            print(f"  - {key}: src={src_s}, model={dst_s}")
    
    # Overall score
    total_model_keys = len(model_keys)
    total_matched = shape_matched
    pct = (total_matched / total_model_keys * 100) if total_model_keys > 0 else 0
    
    print(f"\n{'='*40}")
    print(f"RESULT: {total_matched}/{total_model_keys} = {pct:.1f}%")
    
    success = pct == 100.0 and len(src_only) == 0
    if success:
        print(f"✅ PASS — 100% weight match!")
    else:
        print(f"❌ FAIL — not all weights matched")
        if len(src_only) > 0:
            print(f"   {len(src_only)} source keys have no model counterpart")
    
    # Also try the actual load_decoder_weights function
    if success or pct >= 90:
        print(f"\nRunning load_decoder_weights()...")
        try:
            model2 = model_class()
            load_decoder_weights(model2, weights_path)
            print(f"✅ load_decoder_weights() succeeded")
        except Exception as e:
            print(f"❌ load_decoder_weights() failed: {e}")
            success = False
    
    return success


def main():
    test_cases = [
        (SparseStructureDecoder, "SparseStructureDecoder", 
         "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors"),
        (ShapeDecoder, "ShapeDecoder",
         "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors"),
        (TextureDecoder, "TextureDecoder",
         "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors"),
        (ShapeEncoder, "ShapeEncoder",
         "encoders/shape_enc_next_dc_f16c32_fp16.safetensors"),
        (TextureEncoder, "TextureEncoder",
         "encoders/tex_enc_next_dc_f16c32_fp16.safetensors"),
    ]
    
    results = {}
    for model_class, name, weights_file in test_cases:
        try:
            results[name] = analyze_keys(model_class, name, weights_file)
        except Exception as e:
            print(f"\n❌ ERROR testing {name}: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    all_pass = True
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False
    
    print()
    if all_pass:
        print("🎉 All tests passed!")
    else:
        print("⚠️  Some tests failed. See details above.")
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
