import sys
from pathlib import Path
from safetensors.torch import load_file

def inspect_file(filepath: Path):
    print(f"\n==================================================")
    print(f"Inspecting: {filepath.name}")
    print(f"==================================================")
    if not filepath.exists():
        print(f"ERROR: File does not exist!")
        return
    
    sd = load_file(str(filepath))
    keys = sorted(list(sd.keys()))
    print(f"Total keys: {len(keys)}")
    print("First 20 keys:")
    for k in keys[:20]:
        print(f"  {k}: {list(sd[k].shape)}")
    if len(keys) > 20:
        print("...")
        print("Last 20 keys:")
        for k in keys[-20:]:
            print(f"  {k}: {list(sd[k].shape)}")

def main():
    base_dir = Path("/media/dp/DP/ComfyUI/models/Trellis2")
    
    # 1. SS Dec
    inspect_file(base_dir / "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors")
    
    # 2. Shape Dec
    inspect_file(base_dir / "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors")
    
    # 3. Shape Enc
    inspect_file(base_dir / "encoders/shape_enc_next_dc_f16c32_fp16.safetensors")
    
    # 4. Tex Dec
    inspect_file(base_dir / "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors")

if __name__ == "__main__":
    main()
