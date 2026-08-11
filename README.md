# ComfyUI-Trellis2-GGUF

Image-to-3D generation using GGUF-quantized [Trellis2](https://huggingface.co/Aero-Ex/Trellis2-GGUF) models in ComfyUI.

Generate high-quality 3D meshes from single images using quantized 1.3B-parameter DiT flow models — optimized for **low-VRAM GPUs** (4GB+).

## Features

- 🎯 **8 modular nodes** for flexible workflow construction
- 🗜️ **GGUF quantization** — Q4_K_M models fit in ~750MB VRAM per stage
- 🔀 **Sequential loading** — only one model in VRAM at a time
- 📦 **GLB export** — standard format compatible with Blender, web viewers
- 🖼️ **DINOv3 vision encoder** — built-in image feature extraction
- ⚡ **JIT dequantization** — weights stay compressed, expand per-layer

## Requirements

- ComfyUI (latest)
- NVIDIA GPU with 4GB+ VRAM (tested on RTX 3050 Laptop 4GB)
- Python 3.10+, PyTorch 2.7+
- CUDA 12.x+

## Installation

1. Clone into ComfyUI custom nodes:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_USERNAME/ComfyUI-Trellis2-GGUF.git
```

2. Install dependencies:
```bash
cd ComfyUI-Trellis2-GGUF
pip install -r requirements.txt
```

3. Download GGUF models from [Aero-Ex/Trellis2-GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF/tree/main):
```
models/diffusion_models/trellis2-gguf/
├── ss_flow_img_dit_1_3B_64_bf16_Q4_K_M.gguf        (752 MB)
├── slat_flow_img2shape_dit_1_3B_512_bf16_Q4_K_M.gguf (753 MB)
└── slat_flow_imgshape2tex_dit_1_3B_512_bf16_Q4_K_M.gguf (753 MB)
```

4. Restart ComfyUI.

## Nodes

### 🔧 Trellis-2 GGUF Model Optimizer
Select quality preset, quantization level, and resolution. Downloads missing models automatically.

| Input | Type | Description |
|-------|------|-------------|
| stage | enum | `full` / `sparse` / `shape` / `texture` |
| quality | enum | `fast` / `standard` / `high` |
| quantization | enum | `auto` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` |

### 👁️ Trellis-2 Image Encoder (DINOv3)
Extracts dense patch features from input image using DINOv3 ViT-L/16.

| Input | Type | Output |
|-------|------|--------|
| IMAGE | image | `[1, 196, 1024]` features |

### ⚡ Trellis-2 Sparse Structure (Stage 1)
Generates a 3D occupancy grid from image features.

### 🗿 Trellis-2 Shape Generation (Stage 2)
Generates shape latents and extracts a triangle mesh.

### 🎨 Trellis-2 Texture Generation (Stage 3)
Applies PBR texture to the mesh using image and shape conditioning.

### ✂️ Trellis-2 Mesh Extract
Extracts triangle mesh from sparse occupancy grid via marching cubes.

### 🔄 Trellis-2 Mesh Post-Process
Smoothing, hole filling, and mesh simplification.

### 📦 Trellis-2 GLB Export
Exports textured mesh to GLB format with preview image.

## Workflow

Load the sample workflow from `workflows/trellis2_full_pipeline.json`:

```
Image → [DINOv3 Encoder] → [Stage 1: Sparse] → [Stage 2: Shape] → [Stage 3: Texture] → [Post-Process] → [GLB Export]
```

## Architecture

Each generation stage uses a 1.3B-parameter Diffusion Transformer (DiT) with:
- 30 transformer blocks
- 12 attention heads × 128 head dimension = 1536 model channels
- RMSNorm on Q/K heads
- AdaLN-Zero modulation with guidance embedding
- Flow matching (rectified flow) with Euler ODE solver
- Classifier-free guidance with interval-based application

## VRAM Usage (Q4_K_M)

| Stage | Model | VRAM | Duration |
|-------|-------|------|----------|
| Encoder | DINOv3 ViT-L/16 | ~1.1 GB | ~2s |
| Stage 1 | Sparse Structure | ~0.8 GB | ~10s |
| Stage 2 | Shape Generation | ~0.8 GB | ~10s |
| Stage 3 | Texture Generation | ~0.8 GB | ~10s |
| **Peak** | | **~1.1 GB** | **~32s** |

Models are loaded sequentially — only one in VRAM at a time.

## License

Apache-2.0

## Credits

- [Trellis2](https://github.com/microsoft/TRELLIS) by Microsoft Research
- [Aero-Ex/Trellis2-GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF) for GGUF conversions
- [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) for GGUF integration patterns
