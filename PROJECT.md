# Project: ComfyUI-Trellis2-GGUF

## Architecture
- Module/package boundaries:
  - `nodes.py` and `__init__.py`: ComfyUI integration.
  - `trellis2_gguf/slat.py`: Decoder implementations (SparseStructureDecoder).
- Data flow: Stage 1 (Sparse Structure) -> Stage 2 (Shape) -> Stage 3 (Texture).
- Shared interfaces: ComfyUI Custom Node API.

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| 1 | Pipeline Fixes | Fix OOM, correct SparseStructureDecoder, verify E2E and ComfyUI integration | none | PLANNED |

## Code Layout
- Root directory: `/home/dp/AntigravityProjects/ComfyUI-Trellis2-GGUF`
- ComfyUI Nodes: `nodes.py`, `__init__.py`
- Trellis2 GGUF Implementation: `trellis2_gguf/`
- Test Script: `scratch/test_e2e.py`
