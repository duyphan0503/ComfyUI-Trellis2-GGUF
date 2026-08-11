# Original User Request

## Initial Request — 2026-08-10T08:03:19Z

An implementation of custom nodes for ComfyUI running the Trellis2 (Image-to-3D) pipeline using GGUF-quantized models (Q4_K_M) for low-VRAM execution with sequential stage-by-stage memory offloading.

Working directory: /home/dp/AntigravityProjects/ComfyUI-Trellis2-GGUF

Integrity mode: development

## Background

This project provides ComfyUI custom nodes for the Trellis2 Image-to-3D pipeline using GGUF-quantized DiT flow models (1.3B parameters each) from the HuggingFace repo `Aero-Ex/Trellis2-GGUF`. The goal is production-ready execution on consumer-grade GPUs with only 4GB VRAM.

The core pipeline has 3 stages:
1. **Stage 1 — Sparse Structure**: Load `ss_flow_img_dit_1_3B_64_bf16_Q4_K_M.gguf`, run 12-step rectified flow sampling, decode latents via `SparseStructureDecoder` (ResNet-3D) to a 64³ occupancy grid.
2. **Stage 2 — Shape**: Load `slat_flow_img2shape_dit_1_3B_512_bf16_Q4_K_M.gguf`, run 12-step sampling conditioned on image features + sparse structure, decode via `ShapeDecoder` (ConvNeXt-3D) to a mesh.
3. **Stage 3 — Texture**: Load `slat_flow_imgshape2tex_dit_1_3B_512_bf16_Q4_K_M.gguf`, run sampling conditioned on image features + shape latents, decode via `TextureDecoder` (ConvNeXt-3D) to colored mesh.

Model files are already downloaded at:
- `/media/dp/DP/ComfyUI/models/diffusion_models/trellis2-gguf/*.gguf`
- `/media/dp/DP/ComfyUI/models/Trellis2/` (decoders, encoders, vision encoder, pipeline configs)

The virtual environment to use is: `/media/dp/DP/ComfyUI/.venv/bin/python3`

## Known Issue: VRAM OOM at SparseStructureDecoder

The current codebase fails at `SparseStructureDecoder.decode_to_occupancy()` with:
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB.
GPU 0 has a total capacity of 3.68 GiB of which 74.56 MiB is free.
Of the allocated memory 3.39 GiB is allocated by PyTorch.
```

Diagnostic findings:
- After `del model` + `clear_gpu_cache()`, the Python GC confirms only 5.33 MB of CUDA tensors remain in Python objects.
- Yet PyTorch's C++ allocator still reports 3.39 GiB allocated.
- The `Trellis2DiT` model destructor IS called (confirmed via `__del__` log), so the Python object IS destroyed.
- PyTorch's `torch.cuda.memory_allocated()` must be checked AFTER `clear_gpu_cache()` to understand the real allocator state.

The 3.39 GiB likely comes from `GGUFLinear._get_weight()` which does:
```python
w = self._gguf_weight.to_tensor(self.compute_dtype)  # CPU tensor, cached
if self.bias is not None:
    w = w.to(self.bias.device)  # COPY to GPU!
return w  # Returns GPU tensor
```
And `LazyGGUFTensor.to_tensor()` CACHES the dequantized CPU tensor in `self._cached`. Each `GGUFLinear` layer produces a temporary GPU tensor per forward step, BUT these GPU tensors are not freed back to the CUDA driver properly (PyTorch's caching allocator holds blocks marked "allocated").

The root cause is that PyTorch's caching allocator records ALL CUDA memory ever touched during the forward pass (including temporary tensors created during dequantization) as "allocated" until `empty_cache()` is called. But since the model forward runs 12 steps, and each step dequantizes ALL 640 weight tensors to GPU temporarily, the peak memory during sampling can reach 2.5+ GB of transient allocations that PyTorch's allocator blocks as "in use".

## Requirements

### R1. Fix OOM: Ensure Flow Model VRAM is Fully Released Before Decoding

After each stage's sampling loop completes, ALL GPU memory used by the flow model (including any transient dequantization buffers) must be released before loading the decoder. Specifically:
- Add `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` environment setting at startup in `trellis2_gguf/__init__.py` or `nodes.py` to enable segmented allocator.
- After the sampling loop, before loading the decoder: call `torch.cuda.synchronize()` → `del model_fn` (closure) → `del model` → `gc.collect()` → `torch.cuda.empty_cache()` → verify `torch.cuda.memory_allocated() < 100MB` before proceeding.
- If VRAM is still > 100MB after cleanup, move the decoder to CPU and run decoder inference on CPU as a fallback.

### R2. Correct `SparseStructureDecoder.forward()` — 3D Upsampling Path

The `SparseStructureDecoder` in `trellis2_gguf/slat.py` has an incomplete/incorrect `forward()` method. Specifically:
- The upsampling path from 8³ → 64³ must be implemented correctly matching the ResNet-3D architecture (74-key checkpoint `ss_dec_conv3d_16l8_fp16.safetensors`).
- The decoder takes input `[B, 8, 8, 8, 8]` (latent token grid) and produces `[B, 1, 64, 64, 64]` occupancy logits.
- Verify the forward path produces sensible occupancy output (values between -5 and +5 for a random noise input).

### R3. Complete End-to-End Test

The test script `scratch/test_e2e.py` must run without errors and produce an output file:
- Run with: `/media/dp/DP/ComfyUI/.venv/bin/python3 scratch/test_e2e.py`
- Must produce `scratch/output/test_output.glb` (GLB mesh file).
- All 3 stages must complete successfully.

### R4. ComfyUI Node Registration

The existing node implementations in `nodes.py` and `__init__.py` must be verified to register correctly with ComfyUI's node discovery system. The `__init__.py` must expose `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` properly.

## Acceptance Criteria

### Memory Management
- [ ] After Stage 1 flow model cleanup, `torch.cuda.memory_allocated()` < 200 MB before decoder loads.
- [ ] No `torch.OutOfMemoryError` during any stage of the E2E test.

### End-to-End Output
- [ ] `scratch/output/test_output.glb` is created and is a valid binary file > 1 KB.
- [ ] `/media/dp/DP/ComfyUI/.venv/bin/python3 scratch/test_e2e.py` exits with code 0.

### Architecture Compatibility
- [ ] `SparseStructureDecoder` loads 74/74 weights (100% match).
- [ ] `DINOv3ViTL16` loads 415/415 weights (100% match).
- [ ] All Shape/Texture Decoder & Encoder models load with 100% weight matches.

### ComfyUI Integration
- [ ] `python3 -c "import sys; sys.path.insert(0, '/home/dp/AntigravityProjects/ComfyUI-Trellis2-GGUF'); from nodes import NODE_CLASS_MAPPINGS; print(list(NODE_CLASS_MAPPINGS.keys()))"` prints all expected node names without error.
