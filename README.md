# ComfyUI-Trellis2-GGUF

Image-to-3D generation using GGUF-quantized [Trellis2](https://huggingface.co/Aero-Ex/Trellis2-GGUF) models in ComfyUI.

Generate textured 3D meshes from single images using quantized 1.3B-parameter DiT flow models — optimized for **low-VRAM GPUs** (4GB+).

> Production fidelity uses the **Trellis-2 Native Production** node with the
> checkpoints from `Aero-Ex/Trellis2-GGUF`, executed by `trellis.cpp`: native
> sparse ConvNeXt, FlexiDualGrid/O-Voxel mesh extraction, UV unwrap and decoded
> PBR attributes. The older modular `gguf_compat` nodes are
> retained for stage diagnostics only; their mesh/material approximation is not
> a production-fidelity TRELLIS.2 decoder.

## Features

- 🧩 **Modular Node Pipeline** — dedicated nodes for Model Loading, Image Preprocessing, Shape Generation, Texture Generation, Ultra-Crisp Texture Projection & PBR Baking, UV Unwrapping, Material Adjustment, and Exporters.
- 🎨 **Ultra-Crisp Photo-Matched Textures** — `Trellis2TextureProjector` projects high-res input image details directly onto 3D surfaces with angle-weighting, depth occlusion culling, unsharp masking, and tangent-space normal relief map generation (zero Voronoi / blur artifacts).
- 🗜️ **GGUF quantization** — Q4_K_M models fit in ~750MB VRAM per stage (runs on 4GB VRAM GPUs).
- 🔀 **Sequential stage offloading** — only one neural model in VRAM at a time.
- 📦 **PBR GLB & OBJ Export** — exports standard `.glb` and `.obj` + `.mtl` with 1024/2048/4096 BaseColor, Normal, and Metallic-Roughness maps.
- 🖼️ **DINOv3 vision encoder** — 100% weight matched feature extraction.

## Requirements

- ComfyUI (latest)
- NVIDIA GPU with 4GB+ VRAM (tested on RTX 3050 Laptop 4GB)
- Python 3.10+, PyTorch 2.7+
- CUDA 12.x+

## Installation

1. Clone into ComfyUI custom nodes:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/duyphan0503/ComfyUI-Trellis2-GGUF.git
```

2. Install dependencies:
```bash
cd ComfyUI-Trellis2-GGUF
pip install -r requirements.txt
```

3. Download models from [Aero-Ex/Trellis2-GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF/tree/main).
```
models/
├── diffusion_models/trellis2-gguf/
│   ├── ss_flow_img_dit_1_3B_64_bf16_Q4_K_M.gguf
│   ├── slat_flow_img2shape_dit_1_3B_512_bf16_Q4_K_M.gguf
│   └── slat_flow_imgshape2tex_dit_1_3B_512_bf16_Q4_K_M.gguf
└── Trellis2/
    ├── Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors
    ├── decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors
    ├── decoders/Stage2/{shape_dec,tex_dec}_next_dc_f16c32_fp16.safetensors
    └── texture/slat_flow_imgshape2tex_dit_1_3B_512_bf16_fp8.safetensors
```

## Modular Nodes Guide

| Node Name | Description |
|---|---|
| **Trellis-2 Model Optimizer** | Selects, downloads, and configures GGUF models and quality presets. |
| **Trellis-2 Image Preprocessor** | Removes background (white/black/solid), centers and pads subject. |
| **Trellis-2 Image Encoder (DINOv3)** | Extracts dense patch conditioning features from input image. |
| **Trellis-2 Sparse Structure (Stage 1)** | Generates 3D sparse structure / occupancy grid from image features. |
| **Trellis-2 Shape Generation (Stage 2)** | **(Node tạo Shape)** Generates geometry plus a native multi-view PBR atlas by default, including inferred rear/side appearance. |
| **Trellis-2 Texture Generation (Stage 3)** | **(Node tạo Texture)** Generates 3D PBR materials from shape latents. |
| **Trellis-2 Texture Projector & PBR Baker** | **(Ultra Crisp Texture)** Preserves the native rear/side PBR atlas and ray-bakes source detail only onto the first visible face surface for sharper eyes, nose, and lips. |
| **Trellis-2 UV Unwrap** | Smart multi-chart UV unwrapping and atlas packing. |
| **Trellis-2 PBR Material Adjust** | Fine-tunes metallic, roughness, normal depth, brightness, contrast, and saturation. |
| **Trellis-2 Mesh Post-Process** | Laplacian smoothing, hole filling, watertight cleanup, face simplification. |
| **Trellis-2 GLB Export** | Exports textured GLB model and outputs live 3D preview image in ComfyUI. |
| **Trellis-2 OBJ Export** | Exports Wavefront OBJ + MTL + high-res PNG textures. |

Diagnostic modular workflow: `workflows/trellis2_full_pipeline.json`. The former
`trellis2_modular_pipeline.json` entry now routes to native production so an old
bookmark cannot silently generate the low-fidelity compatibility mesh.

5. Restart ComfyUI.

## Nodes

### ✅ Trellis-2 Native Production (O-Voxel + PBR)

The recommended production node. It runs the complete 512 pipeline through the
validated `trellis.cpp` CUDA backend using Aero-Ex weights and exports a
UV-unwrapped GLB with decoded
base color, metallic, roughness and alpha. This profile does not generate or
claim a normal map. Missing runtime/models, GPU fallback, or a failed native
stage causes the node to fail instead of fabricating output.

`photo_match_front` is enabled by default. Front-facing polygons use a separate
planar UV region sourced from the BiRefNet cutout, preserving eyes, nostrils,
lips, hairline, nipples, navel, and other identity details without flattening
the generated geometry. Side and rear polygons retain the native decoded PBR
atlas. Disable it when a fully generative, view-independent material is more
important than matching the input view.

The first run builds `models/Trellis2/native_cache/<quant>_512`. Flow GGUF
quantized blocks are copied byte-for-byte while ten official tensor names are
adapted for the native runtime. Decoder and DINOv3 safetensors are repackaged as
F16/F32 GGUF without requantization. Current Aero-Ex quantized texture-flow
artifacts contain zeroed learned tensors; the adapter detects and restores them
from the matching Aero-Ex FP8 checkpoint and records the repair count in
`production_summary`.

Load `workflows/trellis2_native_production_rtx3050.json`. Inspect the result in
its connected `Preview3D` node; the production node's IMAGE output is a
geometry-only validation preview and intentionally does not display the PBR
texture.

### Direct ilintar Q4 workflow

`workflows/trellis2_ilintar_q4_native_preview3d.json` uses the native
`Trellis-2 Native Q4 (ilintar GGUF)` node and ComfyUI's built-in `Preview3D`.
It expects the files from
`ilintar/trellis2-gguf/q4` to be placed directly in
`ComfyUI/models/trellis2-native/models` with the native names
`ss_flow.gguf`, `shape_flow_512.gguf`, `tex_flow_512.gguf`, the three decoder
files, `dinov3.gguf`, and `birefnet.gguf`. This path does not use the Aero
adapter or generic `ComfyUI-GGUF`, because those loaders do not implement the
Trellis sparse decoder topology.

### ⚠️ Human Max (experimental, single front image)

`Trellis2HumanMaxQuality` is an experimental TRELLIS profile, not a
human-parametric reconstruction system. It runs
four deterministic geometry-only 1024 candidates, scores their aligned front
silhouette, boundary, and anatomical width profile, and decodes texture only
for the winning seed. Expect a substantially longer run than Native Production.
It can improve selection among TRELLIS candidates, but a high silhouette score
does not guarantee correct facial anatomy, body depth, or perceptual identity.
Do not treat its numeric report as a production-quality claim. The mandatory
native 300K-face QEM/remesh may reduce aligned silhouette IoU by
at most 0.02 versus the dense winning candidate; a larger loss fails the job.

The winning native UV/PBR material is refined through an Embree visibility
pass. Source pixels can modify only the first triangle hit by the front camera;
occluded, side, rear, and low-confidence boundary texels remain native. The
refiner preserves geometry and UV indices, does not fabricate a normal map,
sets observed skin metallic to zero, and caps the final GLB at 50 MiB.

The first run downloads the pinned MediaPipe Pose Landmarker Heavy and Face
Landmarker tasks into `models/trellis2-quality/mediapipe` and verifies their
SHA-256 checksums. Disable `download_aux_models` for offline use after those
files and the Aero-Ex 1024 profile have been cached.

### ✅ Trellis-2 Production Preflight

Run this after Model Optimizer and before generation. It validates every selected asset and, when checkpoints are present, requires a 100% key/shape match for all decoder and encoder safetensors. It also reports the active runtime (`gguf_compat`) explicitly.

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
| IMAGE | image | `[1, 1029, 1024]` features at 512px (CLS + 4 registers + 32² patches) |

### ⚡ Trellis-2 Sparse Structure (Stage 1)
Generates a 3D occupancy grid from image features.

### 🗿 Trellis-2 Shape Generation (Stage 2)
Generates and extracts the triangle mesh. Keep `generate_native_texture=true`
(the default) in the modular Shape → Texture Projector workflow: the native
texture flow infers unseen rear/side surfaces and xatlas creates non-overlapping
UV islands. Disabling it produces a geometry-only mesh; the projector will not
repeat the front photograph onto the rear as a fallback.

### 🎨 Trellis-2 Texture Generation (Stage 3, diagnostic)
Produces coordinate-preserving compatibility material output. Use the native
production node for learned texture decoding and production PBR.

### ✂️ Trellis-2 Mesh Extract
Extracts triangle mesh from sparse occupancy grid via marching cubes.

### 🔄 Trellis-2 Mesh Post-Process
Smoothing, hole filling, and mesh simplification.

### 📦 Trellis-2 GLB Export
Exports textured mesh to GLB format with preview image.

## Workflow

For production load `workflows/trellis2_native_production_rtx3050.json`:

```
Image → [Native DINOv3 → SS → Shape O-Voxel → Texture PBR → GLB] → Preview
```

The modular diagnostic workflow remains available at
`workflows/trellis2_rtx3050_complete.json`:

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
| Encoder | DINOv3 ViT-L/16 | sequential | hardware-dependent |
| Stage 1 | Sparse Structure | sequential | hardware-dependent |
| Stage 2 | Shape Generation + O-Voxel | sequential | hardware-dependent |
| Stage 3 | Texture Generation + UV bake | sequential | hardware-dependent |
| **Peak** | | **fits tested 4GB RTX 3050 profile** | **typically minutes** |

Models are loaded sequentially — only one in VRAM at a time.

## License

Apache-2.0

## Credits

- [Trellis2](https://github.com/microsoft/TRELLIS) by Microsoft Research
- [Aero-Ex/Trellis2-GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF) for GGUF conversions
- [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) for GGUF integration patterns
