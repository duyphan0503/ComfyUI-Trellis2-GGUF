import sys
import logging
from pathlib import Path
import torch
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DiagnoseNaN")

sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_model_manager import Trellis2ModelManager
from trellis2_gguf.vision_encoder import DINOv3Encoder
from trellis2_gguf.transformer import create_model_from_gguf

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    manager = Trellis2ModelManager(base_path="/media/dp/DP/ComfyUI/models")
    bundle = manager.build_bundle(stage="full", quality="fast", download_missing=False).to_dict()
    
    # 1. Test DINOv3 vision encoder with a dummy image
    vision_ckpt = bundle.get("shared_assets", {}).get("vision_encoder")
    logger.info("Loading DINOv3 encoder from %s", vision_ckpt)
    encoder = DINOv3Encoder(model_path=vision_ckpt, device=device)
    
    dummy_img = torch.randn(1, 512, 512, 3, device=device, dtype=torch.float32)
    with torch.no_grad():
        feats = encoder.encode(dummy_img)
    
    logger.info("Image features shape: %s, dtype: %s, is_finite: %s, min: %f, max: %f, mean: %f",
                feats.shape, feats.dtype, torch.isfinite(feats).all().item(),
                feats.min().item(), feats.max().item(), feats.mean().item())
    
    # 2. Test SparseStructureFlowModel forward pass
    ss_model_path = bundle["assets"]["sparse_structure_flow_model"]
    logger.info("Loading SparseStructureFlowModel from %s", ss_model_path)
    model = create_model_from_gguf(ss_model_path, model_type="sparse_structure", device=device)
    model.eval()
    
    B, N, in_ch = 1, 4096, 8
    noise = torch.randn(B, N, in_ch, device=device, dtype=torch.float32)
    t = torch.tensor([1000.0], device=device, dtype=torch.float32)
    
    axis = torch.arange(16, device=device, dtype=torch.long)
    stage1_coords = torch.stack(
        torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
    ).reshape(1, N, 3).expand(B, -1, -1)
    
    logger.info("Running model forward pass with features...")
    with torch.no_grad():
        # Hook submodules to find exact layer producing NaNs
        def make_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    finite = torch.isfinite(output).all().item()
                    if not finite:
                        nan_cnt = (~torch.isfinite(output)).sum().item()
                        logger.error("Layer %s produced %d NaNs! Output shape: %s", name, nan_cnt, output.shape)
                    else:
                        logger.debug("Layer %s output OK. min: %f, max: %f", name, output.min().item(), output.max().item())
            return hook
        
        for name, mod in model.named_modules():
            mod.register_forward_hook(make_hook(name))
            
        v = model(noise, t, feats, coords=stage1_coords)
        
    logger.info("Output v is_finite: %s, shape: %s", torch.isfinite(v).all().item(), v.shape)

if __name__ == '__main__':
    main()
