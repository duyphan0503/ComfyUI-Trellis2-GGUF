#!/usr/bin/env python3
"""Test DINOv3 vision encoder weight loading.

Validates that the restructured model loads all keys from the safetensors
checkpoint and can run a forward pass.
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
from safetensors.torch import load_file
from trellis2_gguf.vision_encoder import DINOv3ViTL16, load_dinov3_weights

WEIGHTS_PATH = "/media/dp/DP/ComfyUI/models/Trellis2/Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors"


def test_key_matching():
    """Test that model keys match checkpoint keys."""
    print("=" * 60)
    print("TEST 1: Key matching")
    print("=" * 60)

    # Load checkpoint
    source_sd = load_file(WEIGHTS_PATH)
    src_keys = set(source_sd.keys())
    print(f"Checkpoint keys: {len(src_keys)}")

    # Create model
    model = DINOv3ViTL16()
    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    print(f"Model keys:      {len(model_keys)}")

    # Keys in both
    common = src_keys & model_keys
    print(f"Matched keys:    {len(common)}")

    # Keys only in checkpoint
    only_src = src_keys - model_keys
    if only_src:
        print(f"\nCheckpoint-only keys ({len(only_src)}):")
        for k in sorted(only_src):
            print(f"  {k}: {list(source_sd[k].shape)}")

    # Keys only in model (expect just pos_embed)
    only_model = model_keys - src_keys
    if only_model:
        print(f"\nModel-only keys ({len(only_model)}):")
        for k in sorted(only_model):
            print(f"  {k}: {list(model_sd[k].shape)}")

    # Shape validation
    shape_ok = 0
    shape_bad = []
    for k in common:
        if source_sd[k].shape == model_sd[k].shape:
            shape_ok += 1
        else:
            shape_bad.append((k, list(source_sd[k].shape), list(model_sd[k].shape)))

    print(f"\nShape matches:   {shape_ok}/{len(common)}")
    if shape_bad:
        print("Shape MISMATCHES:")
        for k, s1, s2 in shape_bad:
            print(f"  {k}: checkpoint={s1} model={s2}")

    return len(common), len(shape_bad)


def test_weight_loading():
    """Test actual weight loading into model."""
    print("\n" + "=" * 60)
    print("TEST 2: Weight loading")
    print("=" * 60)

    import logging
    logging.basicConfig(level=logging.DEBUG, format="%(name)s - %(levelname)s - %(message)s")

    model = DINOv3ViTL16()
    load_dinov3_weights(model, WEIGHTS_PATH)

    # Verify weights were actually loaded (matching the source checkpoint)
    loaded_sd = model.state_dict()
    source_sd = load_file(WEIGHTS_PATH)
    matched_tensors = 0
    mismatched_tensors = []
    
    for k, v in loaded_sd.items():
        if k == "pos_embed":
            # pos_embed is not in the checkpoint, keep zeros
            continue
        if k in source_sd:
            if torch.equal(v, source_sd[k]):
                matched_tensors += 1
            else:
                mismatched_tensors.append(k)
                
    total = len(loaded_sd) - 1  # exclude pos_embed
    print(f"\nExactly matching parameters with checkpoint: {matched_tensors}/{total}")
    if mismatched_tensors:
        print(f"Mismatched tensors: {mismatched_tensors}")
        
    return matched_tensors, total


def test_forward_pass():
    """Test forward pass with random input."""
    print("\n" + "=" * 60)
    print("TEST 3: Forward pass (CPU)")
    print("=" * 60)

    model = DINOv3ViTL16()
    load_dinov3_weights(model, WEIGHTS_PATH)
    model.eval()

    x = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        # Patch tokens
        patches = model(x, return_cls=False)
        print(f"Patch output shape: {patches.shape}  (expected [1, 196, 1024])")
        assert patches.shape == (1, 196, 1024), f"WRONG shape: {patches.shape}"

        # CLS token
        cls = model(x, return_cls=True)
        print(f"CLS output shape:   {cls.shape}  (expected [1, 1, 1024])")
        assert cls.shape == (1, 1, 1024), f"WRONG shape: {cls.shape}"

        # Sanity: outputs should not be all zeros or identical
        print(f"Patch mean: {patches.mean():.6f}, std: {patches.std():.6f}")
        print(f"CLS mean:   {cls.mean():.6f}, std: {cls.std():.6f}")
        assert patches.std() > 0.01, "Output seems dead (near-zero std)"

    print("Forward pass: OK ✓")
    return True


if __name__ == "__main__":
    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Exists:  {os.path.exists(WEIGHTS_PATH)}")
    print()

    matched, shape_errors = test_key_matching()
    non_zero, total = test_weight_loading()
    fwd_ok = test_forward_pass()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Key matches:       {matched}")
    print(f"Shape errors:      {shape_errors}")
    print(f"Loaded (non-zero): {non_zero}/{total}")
    print(f"Forward pass:      {'PASS ✓' if fwd_ok else 'FAIL ✗'}")

    if shape_errors > 0 or non_zero < total - 5:
        print("\n*** RESULT: FAIL ***")
        sys.exit(1)
    else:
        print("\n*** RESULT: PASS ***")
        sys.exit(0)
