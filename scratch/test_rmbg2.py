import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image

def test_rmbg():
    model_dir = "/media/dp/DP/ComfyUI/models/RMBG/RMBG-2.0"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading RMBG-2.0 from {model_dir} on {device}...")
    
    from transformers import AutoModelForImageSegmentation
    model = AutoModelForImageSegmentation.from_pretrained(model_dir, trust_remote_code=True)
    model.to(device)
    model.eval()
    
    # Dummy test image (e.g. 512x512 with a center square)
    img_np = np.zeros((512, 512, 3), dtype=np.float32)
    img_np[100:400, 100:400] = [0.8, 0.2, 0.2] # Red square foreground
    img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device) # [1, 3, 512, 512]
    
    # Normalize with standard ImageNet stats
    from torchvision.transforms.functional import normalize, resize
    inp = resize(img_t, [1024, 1024])
    inp = normalize(inp, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    
    with torch.no_grad():
        preds = model(inp)[-1].sigmoid().cpu()
        
    mask = resize(preds, [512, 512]).squeeze().numpy()
    print("RMBG-2.0 executed successfully!")
    print(f"Mask shape: {mask.shape}, min: {mask.min():.3f}, max: {mask.max():.3f}, fg_center: {mask[250, 250]:.3f}, bg_corner: {mask[10, 10]:.3f}")

if __name__ == '__main__':
    test_rmbg()
