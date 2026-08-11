"""Dump ALL keys from ALL safetensors files for architecture reverse-engineering."""
import sys
from pathlib import Path
from safetensors.torch import load_file

def inspect_file(filepath: Path):
    print(f"\n{'='*80}")
    print(f"FILE: {filepath.name}")
    print(f"{'='*80}")
    if not filepath.exists():
        print(f"ERROR: File does not exist!")
        return
    
    sd = load_file(str(filepath))
    keys = sorted(list(sd.keys()))
    print(f"Total keys: {len(keys)}")
    for k in keys:
        print(f"  {k}: {list(sd[k].shape)} dtype={sd[k].dtype}")

def main():
    base_dir = Path("/media/dp/DP/ComfyUI/models/Trellis2")
    
    files = [
        base_dir / "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors",
        base_dir / "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors",
        base_dir / "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors",
        base_dir / "encoders/shape_enc_next_dc_f16c32_fp16.safetensors",
        base_dir / "encoders/tex_enc_next_dc_f16c32_fp16.safetensors",
        base_dir / "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors",
    ]
    
    for f in files:
        if f.exists():
            inspect_file(f)
        else:
            print(f"\nSKIPPED (not found): {f}")

if __name__ == "__main__":
    main()
