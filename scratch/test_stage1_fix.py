import sys
import logging
from pathlib import Path
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TestStage1Fix")

sys.path.append(str(Path(__file__).resolve().parent.parent))

from trellis2_model_manager import Trellis2ModelManager
from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline
from trellis2_gguf.transformer import SparseStructureFlowModel

def main():
    logger.info("=== Testing Transformer & Stage 1 Flow Model Fix ===")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    # 1. Test model init and dummy forward pass with mixed float32 / bfloat16
    model = SparseStructureFlowModel(
        in_channels=8,
        out_channels=8,
        model_channels=1536,
        num_layers=2, # small test
        num_heads=12,
        mlp_hidden=8192,
        context_dim=1024,
        compute_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    
    B, N = 1, 4096
    # x in float32, context in float32
    x_f32 = torch.randn(B, N, 8, device=device, dtype=torch.float32)
    t_f32 = torch.tensor([0.5], device=device, dtype=torch.float32)
    cond_f32 = torch.randn(B, 1029, 1024, device=device, dtype=torch.float32)
    
    logger.info("Running dummy forward pass with float32 inputs...")
    with torch.no_grad():
        out = model(x_f32, t_f32, cond_f32)
    logger.info("Forward pass 1 succeeded! out shape: %s, dtype: %s", out.shape, out.dtype)
    
    # Test with bfloat16 cond and float32 x
    cond_bf16 = cond_f32.to(torch.bfloat16)
    logger.info("Running dummy forward pass with mixed float32 x and bfloat16 cond...")
    with torch.no_grad():
        out = model(x_f32, t_f32, cond_bf16)
    logger.info("Forward pass 2 succeeded! out shape: %s, dtype: %s", out.shape, out.dtype)
    
    # 2. Test with real GGUF model if available
    manager = Trellis2ModelManager(base_path="/media/dp/DP/ComfyUI/models")
    bundle = manager.build_bundle(stage="full", quality="fast", download_missing=False).to_dict()
    
    pipeline = Trellis2Pipeline.from_bundle(bundle)
    
    logger.info("Running real Stage 1 with real GGUF model...")
    # Dummy image features
    img_feat = torch.randn(1, 1029, 1024, dtype=torch.float32)
    
    sparse_structure = pipeline.run_sparse_structure(img_feat, steps=2, guidance_strength=7.5, seed=42)
    logger.info("Stage 1 succeeded! sparse_structure: %s", sparse_structure)
    
    logger.info("=== All Tests Succeeded! ===")

if __name__ == '__main__':
    main()
