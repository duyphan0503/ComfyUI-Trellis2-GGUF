import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_gguf.vision_encoder import DINOv3Encoder

def test_dtype(dtype, name):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vision_ckpt = "/media/dp/DP/ComfyUI/models/Trellis2/Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors"
    encoder = DINOv3Encoder(vision_ckpt, device=device)
    
    img = torch.randn(1, 3, 512, 512, device=device)
    # Test with specified dtype
    encoder.model.to(dtype)
    img_prep = encoder.preprocess(img).to(dtype)
    
    with torch.no_grad():
        feats = encoder._extract_features(img_prep)
        
    print(f"[{name}] dtype={dtype} -> feats shape={feats.shape}, is_finite={torch.isfinite(feats).all().item()}, min={feats.min().item()}, max={feats.max().item()}")

if __name__ == '__main__':
    print("Testing FP16 vs BF16 vs FP32:")
    test_dtype(torch.float16, "FP16")
    test_dtype(torch.bfloat16, "BF16")
    test_dtype(torch.float32, "FP32")
