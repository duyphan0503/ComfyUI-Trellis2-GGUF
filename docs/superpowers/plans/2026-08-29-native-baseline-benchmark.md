# Native Baseline Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a repeatable native TRELLIS.2 benchmark that measures RTX 3050 generation time, VRAM, GLB validity, source-silhouette agreement, and front-view texture agreement before any performance preset is tuned.

**Architecture:** Keep benchmark concerns outside ComfyUI node classes. Add pure metric and GLB-audit functions under `trellis2_gguf/native_metrics.py`, add opt-in telemetry to the existing native runner without changing its legacy tuple return, and drive it from a dependency-injectable benchmark CLI. Persist versioned JSON reports so later Fast/Balanced/Photo and server experiments compare against authoritative baseline data.

**Tech Stack:** Python 3.13, unittest, NumPy, SciPy, Pillow, OpenCV, trimesh, PyTorch, subprocess, optional `nvidia-smi`.

**Spec:** `docs/superpowers/specs/2026-08-29-native-first-performance-fidelity-design.md`

## Global Constraints

- Target hardware is NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM.
- Native `trellis.cpp` geometry and learned PBR are authoritative; diagnostic compatibility output is never substituted.
- Existing `Trellis2NativeProduction` inputs, saved workflows, and three-value return contract remain unchanged.
- A successful run must produce a parseable GLB larger than 1 KB with geometry and native PBR images.
- No benchmark or executor failure may fabricate output or silently repeat a generation that already started.
- User images remain local; committed manifests contain schema and category rules, not private images.
- Use `/media/dp/DP/ComfyUI/.venv/bin/python3` for every test and benchmark command.
- Preserve the existing uncommitted Stage-2 changes; every commit stages only files named by its task.

## File Map

- Create `trellis2_gguf/native_metrics.py`: metric dataclasses, mask/color metrics, GLB audit, canonical front rasterizer, timing parser, and optional GPU-memory sampler.
- Modify `trellis2_gguf/native_backend.py`: command construction and opt-in telemetry around the current CLI executor.
- Create `benchmarks/native_benchmark.py`: manifest validation, repeat runner, aggregation, and JSON report writer.
- Create `benchmarks/compare_native_benchmarks.py`: baseline/candidate comparison and acceptance-gate evaluation.
- Create `benchmarks/native_corpus.schema.json`: exact local-manifest schema and required category vocabulary.
- Create `tests/test_native_metrics.py`: pure metric, rasterizer, GLB audit, timing parser, and GPU parser tests.
- Create `tests/test_native_backend_telemetry.py`: native command and telemetry contract tests.
- Create `tests/test_native_benchmark.py`: manifest, warm-up exclusion, report, and comparison tests.
- Modify `trellis2_gguf/mesh_utils.py`: restore the currently broken local `trimesh` import in UV unwrap so the starting suite is green.
- Modify `README.md`: benchmark invocation, report interpretation, and corpus requirements.
- Modify `.gitignore`: ignore local corpus manifests, generated GLBs, previews, and benchmark result JSON.

---

### Task 1: Restore a Green Test Baseline

**Files:**
- Modify: `trellis2_gguf/mesh_utils.py:405-430`
- Test: `tests/test_production_gates.py:122-131`

**Interfaces:**
- Consumes: existing `smart_unwrap_uv(mesh, atlas_size, method, padding)` API.
- Produces: the same API with its `trimesh` dependency resolved locally.

- [ ] **Step 1: Run the existing failing regression test**

Run:

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_production_gates.py' -k material_bake
```

Expected: ERROR with `NameError: name 'trimesh' is not defined` from `smart_unwrap_uv`.

- [ ] **Step 2: Add the minimal local import**

At the start of `smart_unwrap_uv`, add:

```python
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError("trimesh is required for UV unwrapping") from exc
```

Do not introduce a module-level import; optional node discovery must still work when mesh extras are absent.

- [ ] **Step 3: Verify the focused and existing suites**

Run:

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_production_gates.py' -k material_bake
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_*.py'
```

Expected: both commands exit 0.

- [ ] **Step 4: Commit only the baseline repair**

```bash
git add trellis2_gguf/mesh_utils.py
git commit -m "fix: restore trimesh UV unwrap dependency"
```

---

### Task 2: Add Deterministic Quality Metric Primitives

**Files:**
- Create: `trellis2_gguf/native_metrics.py`
- Create: `tests/test_native_metrics.py`

**Interfaces:**
- Produces: `MaskMetrics`, `TextureMetrics`, `silhouette_iou(reference, candidate)`, `boundary_fscore(reference, candidate, tolerance_px)`, `masked_rgb_mae(reference, candidate, mask)`, and `edge_similarity(reference, candidate, mask)`.
- Consumes: NumPy arrays only; no ComfyUI or CUDA state.

- [ ] **Step 1: Write failing literal-value tests**

Create `tests/test_native_metrics.py` with:

```python
import unittest
import numpy as np

from trellis2_gguf.native_metrics import (
    boundary_fscore,
    edge_similarity,
    masked_rgb_mae,
    silhouette_iou,
)


class NativeMetricTests(unittest.TestCase):
    def test_silhouette_iou_uses_union_not_image_area(self):
        reference = np.array([[1, 1], [0, 0]], dtype=bool)
        candidate = np.array([[1, 0], [1, 0]], dtype=bool)
        self.assertAlmostEqual(silhouette_iou(reference, candidate), 1.0 / 3.0)

    def test_boundary_fscore_is_one_for_identical_masks(self):
        mask = np.zeros((7, 7), dtype=bool)
        mask[2:5, 2:5] = True
        self.assertEqual(boundary_fscore(mask, mask, tolerance_px=1), 1.0)

    def test_masked_rgb_mae_ignores_background(self):
        reference = np.zeros((2, 2, 3), dtype=np.float32)
        candidate = np.ones((2, 2, 3), dtype=np.float32)
        mask = np.array([[1, 0], [0, 0]], dtype=bool)
        candidate[0, 0] = 0.25
        self.assertAlmostEqual(masked_rgb_mae(reference, candidate, mask), 0.25)

    def test_edge_similarity_is_one_for_identical_images(self):
        image = np.zeros((8, 8, 3), dtype=np.float32)
        image[:, 4:] = 1.0
        mask = np.ones((8, 8), dtype=bool)
        self.assertEqual(edge_similarity(image, image, mask), 1.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests and verify the missing-module failure**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_metrics.py'
```

Expected: ERROR because `trellis2_gguf.native_metrics` does not exist.

- [ ] **Step 3: Implement the pure metrics**

Create `trellis2_gguf/native_metrics.py` with immutable dataclasses and these implementations:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, sobel


@dataclass(frozen=True)
class MaskMetrics:
    silhouette_iou: float
    boundary_fscore: float


@dataclass(frozen=True)
class TextureMetrics:
    masked_rgb_mae: float
    edge_similarity: float


def _same_hw(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"Image sizes differ: {a.shape[:2]} != {b.shape[:2]}")


def silhouette_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    _same_hw(reference, candidate)
    reference = np.asarray(reference, dtype=bool)
    candidate = np.asarray(candidate, dtype=bool)
    union = np.logical_or(reference, candidate).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(reference, candidate).sum() / union)


def boundary_fscore(reference: np.ndarray, candidate: np.ndarray, tolerance_px: int = 2) -> float:
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be non-negative")
    _same_hw(reference, candidate)
    reference = np.asarray(reference, dtype=bool)
    candidate = np.asarray(candidate, dtype=bool)
    ref_edge = reference ^ binary_erosion(reference)
    cand_edge = candidate ^ binary_erosion(candidate)
    if not ref_edge.any() and not cand_edge.any():
        return 1.0
    if not ref_edge.any() or not cand_edge.any():
        return 0.0
    ref_distance = distance_transform_edt(~ref_edge)
    cand_distance = distance_transform_edt(~cand_edge)
    precision = float((ref_distance[cand_edge] <= tolerance_px).mean())
    recall = float((cand_distance[ref_edge] <= tolerance_px).mean())
    return 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)


def masked_rgb_mae(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> float:
    _same_hw(reference, candidate)
    _same_hw(reference, mask)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("mask must contain foreground pixels")
    error = np.abs(np.asarray(reference, np.float32) - np.asarray(candidate, np.float32))
    return float(error[mask].mean())


def edge_similarity(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> float:
    _same_hw(reference, candidate)
    _same_hw(reference, mask)
    ref_gray = np.asarray(reference, np.float32)[..., :3].mean(axis=-1)
    cand_gray = np.asarray(candidate, np.float32)[..., :3].mean(axis=-1)
    ref_edge = np.hypot(sobel(ref_gray, 0), sobel(ref_gray, 1))
    cand_edge = np.hypot(sobel(cand_gray, 0), sobel(cand_gray, 1))
    active = np.asarray(mask, dtype=bool)
    scale = max(float(ref_edge[active].max()), float(cand_edge[active].max()), 1e-6)
    return float(1.0 - np.clip(np.abs(ref_edge[active] - cand_edge[active]).mean() / scale, 0.0, 1.0))
```

- [ ] **Step 4: Run focused tests**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_metrics.py'
```

Expected: 4 tests pass.

- [ ] **Step 5: Commit metric primitives**

```bash
git add trellis2_gguf/native_metrics.py tests/test_native_metrics.py
git commit -m "feat: add native quality metric primitives"
```

---

### Task 3: Audit GLBs and Render a Canonical Front View

**Files:**
- Modify: `trellis2_gguf/native_metrics.py`
- Modify: `tests/test_native_metrics.py`

**Interfaces:**
- Produces: `RasterPrimitive(vertices, faces, uv, base_color)`, `GlbAudit`, `CanonicalRender`, `load_glb_primitives(path)`, `audit_glb(path)`, and `rasterize_canonical_front(primitives, size)`.
- Consumes: valid GLB paths and world-space triangle primitives.

- [ ] **Step 1: Add failing depth/texture and GLB-integrity tests**

Append tests that construct two overlapping triangles. The front red triangle must hide the back blue triangle:

```python
    def test_front_rasterizer_keeps_nearest_triangle(self):
        from trellis2_gguf.native_metrics import RasterPrimitive, rasterize_canonical_front
        xy = np.array([[-1, -1], [1, -1], [0, 1]], np.float32)
        back = RasterPrimitive(
            vertices=np.c_[xy, np.zeros(3, np.float32)],
            faces=np.array([[0, 1, 2]], np.int32),
            uv=np.array([[0, 0], [1, 0], [0.5, 1]], np.float32),
            base_color=np.full((2, 2, 3), [0, 0, 1], np.float32),
        )
        front = RasterPrimitive(
            vertices=np.c_[xy, np.ones(3, np.float32)],
            faces=np.array([[0, 1, 2]], np.int32),
            uv=np.array([[0, 0], [1, 0], [0.5, 1]], np.float32),
            base_color=np.full((2, 2, 3), [1, 0, 0], np.float32),
        )
        rendered = rasterize_canonical_front([back, front], size=32)
        self.assertTrue(rendered.mask[16, 16])
        np.testing.assert_allclose(rendered.rgb[16, 16], [1, 0, 0])

    def test_glb_audit_rejects_empty_files(self):
        import tempfile
        from pathlib import Path
        from trellis2_gguf.native_metrics import audit_glb
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.glb"
            path.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                audit_glb(path)

    def test_glb_audit_counts_real_geometry(self):
        import tempfile
        import trimesh
        from pathlib import Path
        from trellis2_gguf.native_metrics import audit_glb
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.glb"
            trimesh.creation.icosphere(subdivisions=2).export(path)
            audit = audit_glb(path)
            self.assertGreater(audit.byte_size, 1024)
            self.assertGreater(audit.vertices, 0)
            self.assertGreater(audit.faces, 0)
            self.assertEqual(audit.degenerate_faces, 0)

    def test_alignment_matches_translation_and_uniform_scale(self):
        from trellis2_gguf.native_metrics import CanonicalRender, align_render_to_mask
        reference = np.zeros((32, 32), dtype=bool)
        reference[8:24, 8:24] = True
        candidate = np.zeros((32, 32), dtype=bool)
        candidate[4:12, 5:13] = True
        render = CanonicalRender(
            rgb=np.repeat(candidate[..., None], 3, axis=-1).astype(np.float32),
            mask=candidate,
            depth=np.where(candidate, 1.0, -np.inf).astype(np.float32),
        )
        aligned = align_render_to_mask(reference, render)
        self.assertEqual(silhouette_iou(reference, aligned.mask), 1.0)
```

- [ ] **Step 2: Run and verify missing-symbol failures**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_metrics.py'
```

Expected: ERROR importing `RasterPrimitive` and `audit_glb`.

- [ ] **Step 3: Add immutable render/audit types**

```python
@dataclass(frozen=True)
class RasterPrimitive:
    vertices: np.ndarray
    faces: np.ndarray
    uv: Optional[np.ndarray]
    base_color: Optional[np.ndarray]
    has_metallic_roughness: bool = False


@dataclass(frozen=True)
class CanonicalRender:
    rgb: np.ndarray
    mask: np.ndarray
    depth: np.ndarray


@dataclass(frozen=True)
class GlbAudit:
    byte_size: int
    vertices: int
    faces: int
    components: int
    degenerate_faces: int
    non_manifold_edges: int
    watertight: bool
    has_uv: bool
    has_base_color: bool
    has_metallic_roughness: bool
    texture_shapes: Tuple[Tuple[int, int], ...]
    uv_coverage: float
    seam_discontinuity: float
```

- [ ] **Step 4: Implement GLB loading and audit**

Use this implementation, keeping imports local so ComfyUI discovery can still
report a clear optional-dependency error:

```python
def _material_image(material, name: str) -> Optional[np.ndarray]:
    image = getattr(material, name, None) if material is not None else None
    if image is None and name == "baseColorTexture":
        image = getattr(material, "image", None) if material is not None else None
    if image is None:
        return None
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise RuntimeError(f"Unsupported material image shape: {array.shape}")
    return array[..., :3].astype(np.float32) / 255.0


def load_glb_primitives(path: str | Path) -> Tuple[RasterPrimitive, ...]:
    import trimesh

    path = Path(path)
    if not path.is_file() or path.stat().st_size < 1024:
        raise RuntimeError(f"GLB is missing or smaller than 1 KB: {path}")
    loaded = trimesh.load(str(path), force="scene", process=False)
    primitives = []
    for node_name in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node_name]
        geometry = loaded.geometry[geometry_name]
        vertices = trimesh.transform_points(np.asarray(geometry.vertices), transform).astype(np.float32)
        faces = np.asarray(geometry.faces, dtype=np.int32)
        if vertices.size == 0 or faces.size == 0:
            continue
        if not np.isfinite(vertices).all():
            raise RuntimeError(f"GLB geometry {geometry_name} contains NaN/Inf vertices")
        visual = getattr(geometry, "visual", None)
        uv = getattr(visual, "uv", None)
        uv = None if uv is None else np.asarray(uv, dtype=np.float32)
        material = getattr(visual, "material", None)
        primitives.append(RasterPrimitive(
            vertices=vertices,
            faces=faces,
            uv=uv,
            base_color=_material_image(material, "baseColorTexture"),
            has_metallic_roughness=(
                getattr(material, "metallicRoughnessTexture", None) is not None
                if material is not None else False
            ),
        ))
    if not primitives:
        raise RuntimeError(f"GLB contains no triangle geometry: {path}")
    return tuple(primitives)


def audit_glb(path: str | Path) -> GlbAudit:
    import cv2
    import trimesh

    path = Path(path)
    primitives = load_glb_primitives(path)
    degenerate = 0
    non_manifold = 0
    components = 0
    watertight = True
    texture_shapes = []
    uv_coverages = []
    seam_scores = []
    for primitive in primitives:
        triangle = primitive.vertices[primitive.faces]
        area2 = np.linalg.norm(
            np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]),
            axis=1,
        )
        degenerate += int((area2 <= 1e-10).sum())
        edges = np.sort(np.concatenate((
            primitive.faces[:, [0, 1]], primitive.faces[:, [1, 2]], primitive.faces[:, [2, 0]],
        )), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        non_manifold += int((counts != 2).sum())
        mesh = trimesh.Trimesh(primitive.vertices, primitive.faces, process=False)
        components += len(mesh.split(only_watertight=False))
        watertight = watertight and bool(mesh.is_watertight)
        if primitive.base_color is not None:
            texture_shapes.append(tuple(map(int, primitive.base_color.shape[:2])))
        if primitive.uv is not None:
            coverage = np.zeros((256, 256), dtype=np.uint8)
            for face in primitive.faces:
                points = np.rint(primitive.uv[face] * 255).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(coverage, [points], 1)
            uv_coverages.append(float(coverage.mean()))
        if primitive.uv is not None and primitive.base_color is not None:
            groups = {}
            for index, vertex in enumerate(np.round(primitive.vertices, 6)):
                groups.setdefault(tuple(vertex.tolist()), []).append(index)
            texture = primitive.base_color
            for indices in groups.values():
                if len(indices) < 2:
                    continue
                uv = np.clip(primitive.uv[indices], 0.0, 1.0)
                tx = np.rint(uv[:, 0] * (texture.shape[1] - 1)).astype(np.int32)
                ty = np.rint((1.0 - uv[:, 1]) * (texture.shape[0] - 1)).astype(np.int32)
                colors = texture[ty, tx, :3]
                seam_scores.append(float(np.linalg.norm(colors[:, None] - colors[None, :], axis=-1).max()))
    return GlbAudit(
        byte_size=path.stat().st_size,
        vertices=sum(len(item.vertices) for item in primitives),
        faces=sum(len(item.faces) for item in primitives),
        components=components,
        degenerate_faces=degenerate,
        non_manifold_edges=non_manifold,
        watertight=watertight,
        has_uv=all(item.uv is not None for item in primitives),
        has_base_color=all(item.base_color is not None for item in primitives),
        has_metallic_roughness=all(item.has_metallic_roughness for item in primitives),
        texture_shapes=tuple(texture_shapes),
        uv_coverage=float(np.mean(uv_coverages)) if uv_coverages else 0.0,
        seam_discontinuity=float(np.mean(seam_scores)) if seam_scores else 0.0,
    )
```

- [ ] **Step 5: Implement the z-buffered orthographic rasterizer**

```python
def rasterize_canonical_front(
    primitives: Sequence[RasterPrimitive], size: int = 512,
) -> CanonicalRender:
    if size < 8:
        raise ValueError("size must be at least 8")
    if not primitives:
        raise ValueError("at least one primitive is required")
    all_vertices = np.concatenate([item.vertices for item in primitives], axis=0)
    xy_min = all_vertices[:, :2].min(axis=0)
    xy_max = all_vertices[:, :2].max(axis=0)
    center = (xy_min + xy_max) * 0.5
    scale = max(float((xy_max - xy_min).max()) * 0.5, 1e-6)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    depth_buffer = np.full((size, size), -np.inf, dtype=np.float32)

    for primitive in primitives:
        screen = np.empty((len(primitive.vertices), 2), dtype=np.float32)
        screen[:, 0] = ((primitive.vertices[:, 0] - center[0]) / (2 * scale) + 0.5) * (size - 1)
        screen[:, 1] = (0.5 - (primitive.vertices[:, 1] - center[1]) / (2 * scale)) * (size - 1)
        texture = primitive.base_color
        for face in primitive.faces:
            points = screen[face]
            x0, y0 = points[0]
            x1, y1 = points[1]
            x2, y2 = points[2]
            denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(float(denominator)) <= 1e-8:
                continue
            xmin = max(0, int(np.floor(points[:, 0].min())))
            xmax = min(size - 1, int(np.ceil(points[:, 0].max())))
            ymin = max(0, int(np.floor(points[:, 1].min())))
            ymax = min(size - 1, int(np.ceil(points[:, 1].max())))
            if xmin > xmax or ymin > ymax:
                continue
            yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
            w0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / denominator
            w1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / denominator
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            z = primitive.vertices[face, 2]
            depth = w0 * z[0] + w1 * z[1] + w2 * z[2]
            region_depth = depth_buffer[ymin:ymax + 1, xmin:xmax + 1]
            visible = inside & (depth > region_depth)
            if not visible.any():
                continue
            color = np.full((*visible.shape, 3), 0.5, dtype=np.float32)
            if texture is not None and primitive.uv is not None:
                uv = primitive.uv[face]
                u = np.clip(w0 * uv[0, 0] + w1 * uv[1, 0] + w2 * uv[2, 0], 0.0, 1.0)
                v = np.clip(w0 * uv[0, 1] + w1 * uv[1, 1] + w2 * uv[2, 1], 0.0, 1.0)
                tx = np.rint(u * (texture.shape[1] - 1)).astype(np.int32)
                ty = np.rint((1.0 - v) * (texture.shape[0] - 1)).astype(np.int32)
                color = texture[ty, tx, :3]
            region_rgb = rgb[ymin:ymax + 1, xmin:xmax + 1]
            region_mask = mask[ymin:ymax + 1, xmin:xmax + 1]
            region_rgb[visible] = color[visible]
            region_depth[visible] = depth[visible]
            region_mask[visible] = True
    return CanonicalRender(rgb=rgb, mask=mask, depth=depth_buffer)


def align_render_to_mask(reference_mask: np.ndarray, render: CanonicalRender) -> CanonicalRender:
    import cv2

    reference_mask = np.asarray(reference_mask, dtype=bool)
    if not reference_mask.any() or not render.mask.any():
        raise ValueError("source/render foreground do not overlap")
    ref_y, ref_x = np.nonzero(reference_mask)
    src_y, src_x = np.nonzero(render.mask)
    ref_width, ref_height = np.ptp(ref_x) + 1, np.ptp(ref_y) + 1
    src_width, src_height = np.ptp(src_x) + 1, np.ptp(src_y) + 1
    scale = min(ref_width / src_width, ref_height / src_height)
    ref_center = np.array([(ref_x.min() + ref_x.max()) * 0.5, (ref_y.min() + ref_y.max()) * 0.5])
    src_center = np.array([(src_x.min() + src_x.max()) * 0.5, (src_y.min() + src_y.max()) * 0.5])
    translation = ref_center - scale * src_center
    matrix = np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], np.float32)
    height, width = reference_mask.shape
    rgb = cv2.warpAffine(render.rgb, matrix, (width, height), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(render.mask.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
    depth = cv2.warpAffine(render.depth, matrix, (width, height), flags=cv2.INTER_NEAREST,
                           borderValue=float("-inf"))
    return CanonicalRender(rgb=rgb, mask=mask, depth=depth)
```

Use a neutral `[0.5, 0.5, 0.5]` RGB fallback only for a real primitive that
has no texture; never fabricate a mask when no face covers a pixel.

- [ ] **Step 6: Run focused tests and a mutation check**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_metrics.py'
```

Expected: all tests pass. Temporarily reverse the depth comparison and confirm
`test_front_rasterizer_keeps_nearest_triangle` fails, then restore it and rerun.

- [ ] **Step 7: Commit GLB audit and renderer**

```bash
git add trellis2_gguf/native_metrics.py tests/test_native_metrics.py
git commit -m "feat: audit and render native GLB outputs"
```

---

### Task 4: Add Opt-In Native Runner Telemetry

**Files:**
- Modify: `trellis2_gguf/native_metrics.py`
- Modify: `trellis2_gguf/native_backend.py:83-223`
- Create: `tests/test_native_backend_telemetry.py`

**Interfaces:**
- Produces: mutable `NativeRunTelemetry`, `build_native_command(...)`, and `parse_native_stage_timings(lines)`.
- Preserves: `run_native_image_to_3d(...) -> Tuple[str, torch.Tensor, str]`.
- Adds: optional final keyword `telemetry: NativeRunTelemetry | None = None`.

- [ ] **Step 1: Write failing command and timing-parser tests**

```python
import unittest
from pathlib import Path

from trellis2_gguf.native_backend import build_native_command
from trellis2_gguf.native_metrics import parse_native_stage_timings


class NativeBackendTelemetryTests(unittest.TestCase):
    def test_command_records_every_quality_control(self):
        command = build_native_command(
            executable=Path("/runtime/trellis-cli"),
            image_path=Path("/tmp/input.png"),
            output_path=Path("/tmp/output.glb"),
            models=Path("/models"), gpu=0, resolution=512,
            max_tokens=8192, seed=7, background_removal="birefnet",
            atlas_size=1024, texture_resolution=512,
            uv_mode="xatlas", webp=False,
        )
        self.assertEqual(command[0], "/runtime/trellis-cli")
        self.assertIn("--require-gpu", command)
        self.assertEqual(command[command.index("--max-tokens") + 1], "8192")
        self.assertEqual(command[command.index("--tex-res") + 1], "512")
        self.assertIn("--xatlas", command)

    def test_stage_timing_parser_never_invents_missing_stages(self):
        lines = ["stage1 completed in 123.5 ms", "ordinary diagnostic line"]
        self.assertEqual(parse_native_stage_timings(lines), {"stage1": 0.1235})
```

- [ ] **Step 2: Verify tests fail on missing APIs**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_backend_telemetry.py'
```

Expected: import errors for `build_native_command` and `parse_native_stage_timings`.

- [ ] **Step 3: Add telemetry storage and timing parser**

```python
@dataclass
class NativeRunTelemetry:
    resolved_arguments: Dict[str, object] = field(default_factory=dict)
    stage_seconds: Dict[str, float] = field(default_factory=dict)
    image_staging_seconds: float = 0.0
    native_seconds: float = 0.0
    preview_seconds: float = 0.0
    total_seconds: float = 0.0
    log_tail: Tuple[str, ...] = ()


def parse_native_stage_timings(lines: Iterable[str]) -> Dict[str, float]:
    import re
    result: Dict[str, float] = {}
    pattern = re.compile(r"\b(stage[123]|preprocess|decode|texture|export)\b.*?([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.I)
    for line in lines:
        match = pattern.search(line)
        if match:
            seconds = float(match.group(2)) / (1000.0 if match.group(3).lower() == "ms" else 1.0)
            result[match.group(1).lower()] = seconds
    return result
```

- [ ] **Step 4: Extract command construction without changing defaults**

Move the current list construction into this function. Have
`run_native_image_to_3d` call it with `texture_resolution=512` and
`webp=False`; compare the resulting list against the old list before deleting
the inline code.

```python
def build_native_command(
    executable: Path,
    image_path: Path,
    output_path: Path,
    models: Path,
    gpu: int,
    resolution: int,
    max_tokens: int,
    seed: int,
    background_removal: str,
    atlas_size: int,
    texture_resolution: int,
    uv_mode: str,
    webp: bool,
) -> list[str]:
    if uv_mode not in {"xatlas", "box"}:
        raise ValueError("uv_mode must be 'xatlas' or 'box'")
    if texture_resolution not in {512, 1024}:
        raise ValueError("texture_resolution must be 512 or 1024")
    return [
        str(executable), str(image_path), str(output_path),
        "--models", str(models),
        "--gpu", str(gpu),
        "--require-gpu",
        "--res", str(resolution),
        "--max-tokens", str(max_tokens),
        "--seed", str(seed),
        "--bg-removal", background_removal,
        "--atlas", str(atlas_size),
        "--tex-res", str(texture_resolution),
        "--webp", "on" if webp else "off",
        "--xatlas" if uv_mode == "xatlas" else "--box-uv",
    ]
```

- [ ] **Step 5: Instrument the existing run opt-in**

Use `time.perf_counter()` around image save, `Popen` through `wait`, preview,
and the whole function. Collect all native stdout lines for parsing, retain
only the last 100 in telemetry, and keep the existing last-30 failure message.
Populate telemetry only when a caller supplies it. Append stable timing fields
to `production_summary`, but do not change return types or retry behavior.

Use one outer `started = time.perf_counter()` and these assignments at the
existing boundaries:

```python
stage_started = time.perf_counter()
_save_comfy_image(image, input_path)
image_staging_seconds = time.perf_counter() - stage_started

stage_started = time.perf_counter()
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, bufsize=1, env=env)
log_lines = []
for line in process.stdout:
    line = line.rstrip()
    if line:
        logger.info("[native] %s", line)
        log_lines.append(line)
native_seconds = time.perf_counter() - stage_started

stage_started = time.perf_counter()
preview = _native_preview(output_path)
preview_seconds = time.perf_counter() - stage_started

if telemetry is not None:
    telemetry.resolved_arguments.update({
        "resolution": resolution, "max_tokens": max_tokens,
        "atlas_size": atlas_size, "texture_resolution": 512,
        "background_removal": background_removal, "uv_mode": uv_mode,
        "quantization": quantization,
    })
    telemetry.image_staging_seconds = image_staging_seconds
    telemetry.native_seconds = native_seconds
    telemetry.preview_seconds = preview_seconds
    telemetry.total_seconds = time.perf_counter() - started
    telemetry.stage_seconds.update(parse_native_stage_timings(log_lines))
    telemetry.log_tail = tuple(log_lines[-100:])
    telemetry.resolved_arguments["checkpoint"] = checkpoint
```

- [ ] **Step 6: Run focused and compatibility tests**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_backend_telemetry.py'
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_production_gates.py'
```

Expected: both commands exit 0.

- [ ] **Step 7: Commit telemetry**

```bash
git add trellis2_gguf/native_metrics.py trellis2_gguf/native_backend.py tests/test_native_backend_telemetry.py
git commit -m "feat: instrument native generation telemetry"
```

---

### Task 5: Build the Corpus Manifest and Benchmark Runner

**Files:**
- Create: `benchmarks/native_corpus.schema.json`
- Create: `benchmarks/native_benchmark.py`
- Create: `tests/test_native_benchmark.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces: `BenchmarkCase`, `BenchmarkConfig`, `load_manifest(path, input_root, allow_partial=False)`, `run_benchmark(config, generate_fn)`, and CLI `python benchmarks/native_benchmark.py ...`.
- Consumes: local RGBA images or an explicit mask per case; `run_native_image_to_3d` compatible generator.

- [ ] **Step 1: Write failing manifest and repeat-accounting tests**

Tests must use temporary directories and a fake generator that writes a valid
textured GLB. Assert:

```python
import json
import tempfile
from pathlib import Path

import torch
import trimesh
from PIL import Image

from benchmarks.native_benchmark import BenchmarkConfig, load_manifest, run_benchmark


class NativeBenchmarkTests(unittest.TestCase):
    def test_manifest_requires_all_quality_categories_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(root / "object.png")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "cases": [{
                    "id": "object", "image": "object.png",
                    "categories": ["hard_surface"], "seed": 42,
                }],
            }))
            with self.assertRaisesRegex(ValueError, "missing corpus categories"):
                load_manifest(manifest, root)

    def test_warmups_are_not_included_in_measured_repetitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (32, 32), (255, 0, 0, 200)).save(root / "object.png")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "cases": [{
                    "id": "object", "image": "object.png",
                    "categories": ["hard_surface"], "seed": 42,
                }],
            }))
            calls = []

            def fake_generate(image, output_dir, filename_prefix, telemetry=None, **kwargs):
                calls.append(filename_prefix)
                output = Path(output_dir) / f"{filename_prefix}.glb"
                trimesh.creation.icosphere(subdivisions=2).export(output)
                if telemetry is not None:
                    telemetry.total_seconds = 1.0
                    telemetry.native_seconds = 0.8
                return str(output), torch.zeros(1, 8, 8, 3), "runtime=fake"

            config = BenchmarkConfig(
                manifest_path=manifest,
                input_root=root,
                output_dir=root / "results",
                warmups=1,
                repeats=2,
                allow_partial_corpus=True,
                native_kwargs={"max_tokens": 8192},
            )
            report = run_benchmark(config, generate_fn=fake_generate)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(report["runs"]), 2)
            self.assertEqual([run["repetition"] for run in report["runs"]], [0, 1])
```

The required categories are exactly:

```python
REQUIRED_CATEGORIES = frozenset({
    "hard_surface", "organic", "thin_structure", "reflective",
    "asymmetric", "printed_detail",
})
```

Define the configuration and loaded case contracts before implementing the
loader:

```python
@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    image_path: Path
    mask_path: Optional[Path]
    categories: Tuple[str, ...]
    seed: int


@dataclass(frozen=True)
class BenchmarkConfig:
    manifest_path: Path
    input_root: Path
    output_dir: Path
    warmups: int = 1
    repeats: int = 3
    allow_partial_corpus: bool = False
    native_kwargs: Dict[str, object] = field(default_factory=dict)
```

- [ ] **Step 2: Run and verify missing-module failure**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_benchmark.py'
```

Expected: import error for `benchmarks.native_benchmark`.

- [ ] **Step 3: Add the exact JSON schema**

The schema requires `schema_version: 1` and non-empty `cases`; every case
requires unique `id`, relative `image`, non-empty `categories`, and integer
`seed`. `mask` is optional only when the source image has a non-opaque alpha
channel. Reject absolute paths and `..` traversal.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://comfyui-trellis2-gguf.local/native-corpus.schema.json",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "cases"],
  "properties": {
    "schema_version": {"const": 1},
    "cases": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "image", "categories", "seed"],
        "properties": {
          "id": {"type": "string", "minLength": 1},
          "image": {"type": "string", "minLength": 1},
          "mask": {"type": "string", "minLength": 1},
          "categories": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": true,
            "items": {
              "enum": [
                "hard_surface", "organic", "thin_structure",
                "reflective", "asymmetric", "printed_detail"
              ]
            }
          },
          "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295}
        }
      }
    }
  }
}
```

- [ ] **Step 4: Implement manifest loading and source matte extraction**

Use Pillow RGBA. If `mask` exists, load its luminance and threshold at 0.5. If
no mask exists, require alpha extrema below 255 and use alpha. Resize source
RGB and matte to the canonical render size with Lanczos and nearest-neighbor,
respectively. `allow_partial=True` permits smoke runs but records
`corpus_complete=false` and can never satisfy a quality acceptance gate.

```python
def _resolve_local(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Corpus path must be relative and cannot traverse: {relative}")
    resolved = (root / candidate).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def load_manifest(
    path: Path, input_root: Path, allow_partial: bool = False,
) -> Tuple[Tuple[BenchmarkCase, ...], bool]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("manifest cases must be a non-empty list")
    seen_ids = set()
    cases = []
    covered = set()
    for raw in raw_cases:
        case_id = str(raw.get("id", "")).strip()
        if not case_id or case_id in seen_ids:
            raise ValueError(f"case id must be non-empty and unique: {case_id!r}")
        categories = tuple(raw.get("categories", ()))
        unknown = set(categories) - REQUIRED_CATEGORIES
        if not categories or unknown:
            raise ValueError(f"invalid categories for {case_id}: {sorted(unknown)}")
        image_path = _resolve_local(input_root, raw["image"])
        mask_path = _resolve_local(input_root, raw["mask"]) if raw.get("mask") else None
        cases.append(BenchmarkCase(
            case_id=case_id,
            image_path=image_path,
            mask_path=mask_path,
            categories=categories,
            seed=int(raw["seed"]),
        ))
        seen_ids.add(case_id)
        covered.update(categories)
    missing = REQUIRED_CATEGORIES - covered
    if missing and not allow_partial:
        raise ValueError(f"missing corpus categories: {sorted(missing)}")
    return tuple(cases), not missing


def load_source_case(case: BenchmarkCase, size: int = 512):
    rgba = Image.open(case.image_path).convert("RGBA")
    source_rgb = np.asarray(rgba.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), np.float32) / 255.0
    if case.mask_path is not None:
        matte_image = Image.open(case.mask_path).convert("L")
    else:
        alpha = rgba.getchannel("A")
        if alpha.getextrema()[0] == 255:
            raise ValueError(f"{case.case_id} requires a mask or non-opaque alpha")
        matte_image = alpha
    matte = np.asarray(matte_image.resize((size, size), Image.Resampling.NEAREST), np.uint8) >= 128
    image_tensor = torch.from_numpy(np.asarray(rgba, np.float32) / 255.0).unsqueeze(0)
    return image_tensor, source_rgb, matte
```

- [ ] **Step 5: Implement the dependency-injectable runner**

For each case, execute warm-ups first, then measured repetitions. Supply a new
`NativeRunTelemetry` each time, call `audit_glb`, render the canonical front,
and calculate geometry/texture metrics. Store one JSON object per measured run
with case ID, seed, resolved arguments, telemetry, audit, metrics, hardware,
and failure. A failed run is recorded and not retried.

The generator injection signature is:

```python
GenerateFn = Callable[..., Tuple[str, torch.Tensor, str]]

def run_benchmark(
    config: BenchmarkConfig,
    generate_fn: GenerateFn = run_native_image_to_3d,
) -> Dict[str, object]:
    cases, corpus_complete = load_manifest(
        config.manifest_path, config.input_root, config.allow_partial_corpus,
    )
    runs = []
    config.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        image, source_rgb, source_mask = load_source_case(case)
        for attempt in range(config.warmups + config.repeats):
            measured = attempt >= config.warmups
            repetition = attempt - config.warmups
            telemetry = NativeRunTelemetry()
            try:
                glb_path, _preview, summary = generate_fn(
                    image=image,
                    output_dir=config.output_dir / "output",
                    filename_prefix=f"{case.case_id}_{attempt}",
                    seed=case.seed,
                    telemetry=telemetry,
                    **config.native_kwargs,
                )
                if not measured:
                    continue
                audit = audit_glb(glb_path)
                render = rasterize_canonical_front(load_glb_primitives(glb_path), 512)
                runs.append(build_run_record(
                    case, repetition, telemetry, audit, render,
                    source_rgb, source_mask, summary, failure=None,
                ))
            except Exception as exc:
                if measured:
                    runs.append(build_run_record(
                        case, repetition, telemetry, None, None,
                        source_rgb, source_mask, "", failure=str(exc),
                    ))
    report = {
        "schema_version": 1,
        "corpus_complete": corpus_complete,
        "hardware": detect_hardware(),
        "runs": runs,
    }
    (config.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)
    )
    return report
```

Use this hardware helper; unavailable fields stay explicit rather than being
guessed:

```python
def detect_hardware() -> Dict[str, object]:
    import platform
    hardware = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": None,
    }
    try:
        hardware["gpu"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader", "--id=0",
        ], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return hardware
```

Implement `load_source_case` and `build_run_record` as focused helpers in the
same file. `build_run_record` converts dataclasses with `dataclasses.asdict`,
stores `failure` verbatim, and calculates metrics only when both audit and
render are present.

```python
def build_run_record(
    case, repetition, telemetry, audit, render,
    source_rgb, source_mask, summary, failure,
) -> Dict[str, object]:
    metrics = None
    if audit is not None and render is not None:
        render = align_render_to_mask(source_mask, render)
        overlap = source_mask & render.mask
        if not overlap.any():
            raise RuntimeError("source/render foreground do not overlap")
        metrics = {
            "silhouette_iou": silhouette_iou(source_mask, render.mask),
            "boundary_fscore": boundary_fscore(source_mask, render.mask, 2),
            "masked_rgb_mae": masked_rgb_mae(source_rgb, render.rgb, overlap),
            "edge_similarity": edge_similarity(source_rgb, render.rgb, overlap),
        }
    return {
        "case_id": case.case_id,
        "seed": case.seed,
        "checkpoint": telemetry.resolved_arguments.get("checkpoint", "unknown"),
        "repetition": repetition,
        "failure": failure,
        "summary": summary,
        "telemetry": dataclasses.asdict(telemetry),
        "audit": dataclasses.asdict(audit) if audit is not None else None,
        "metrics": metrics,
    }
```

The outer measured-run exception handler records alignment or empty-overlap
errors as failures without retrying generation.

- [ ] **Step 6: Add optional peak-VRAM sampling**

In `native_metrics.py`, implement `GpuMemorySampler` as a benchmark-only
context manager. Poll:

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --id=0
```

at 200 ms intervals in a daemon thread. If the command is missing or returns
non-numeric output, record `peak_vram_mb=None`; never fail generation.

```python
class GpuMemorySampler:
    def __init__(self, gpu_index: int = 0, interval_seconds: float = 0.2):
        self.gpu_index = gpu_index
        self.interval_seconds = interval_seconds
        self.peak_vram_mb: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def parse_memory_mb(output: str) -> int:
        value = output.strip().splitlines()[0].strip()
        if not value.isdigit():
            raise ValueError(f"non-numeric nvidia-smi output: {value!r}")
        return int(value)

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                output = subprocess.check_output([
                    "nvidia-smi", "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits", f"--id={self.gpu_index}",
                ], text=True, timeout=2)
                value = self.parse_memory_mb(output)
                self.peak_vram_mb = value if self.peak_vram_mb is None else max(self.peak_vram_mb, value)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(self.interval_seconds)

    def __enter__(self):
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
```

Add a unit test asserting `parse_memory_mb("3770\n") == 3770` and that
`parse_memory_mb("N/A\n")` raises `ValueError`.

Wrap only the measured native call:

```python
with GpuMemorySampler(gpu_index=0, interval_seconds=0.2) as gpu_sampler:
    glb_path, _preview, summary = generate_fn(
        image=image,
        output_dir=config.output_dir / "output",
        filename_prefix=f"{case.case_id}_{attempt}",
        seed=case.seed,
        telemetry=telemetry,
        **config.native_kwargs,
    )
peak_vram_mb = gpu_sampler.peak_vram_mb
```

Add `peak_vram_mb` to the run record rather than to PyTorch telemetry, because
the GPU work occurs in an external process.

- [ ] **Step 7: Save visual comparison evidence**

For every successful measured run, save source RGB, canonical RGB, silhouette,
and a horizontal source/render composite under
`<output-dir>/previews/<case-id>/<repetition>/`. Use Pillow and deterministic
filenames `source.png`, `render.png`, `silhouette.png`, and `comparison.png`.
Store their report-relative paths in the run record. Do not save warm-up
previews.

```python
def save_preview_evidence(root: Path, case_id: str, repetition: int,
                          source_rgb: np.ndarray, render: CanonicalRender):
    directory = root / "previews" / case_id / str(repetition)
    directory.mkdir(parents=True, exist_ok=True)
    source = (np.clip(source_rgb, 0, 1) * 255).round().astype(np.uint8)
    candidate = (np.clip(render.rgb, 0, 1) * 255).round().astype(np.uint8)
    silhouette = (render.mask.astype(np.uint8) * 255)
    Image.fromarray(source, "RGB").save(directory / "source.png")
    Image.fromarray(candidate, "RGB").save(directory / "render.png")
    Image.fromarray(silhouette, "L").save(directory / "silhouette.png")
    Image.fromarray(np.concatenate((source, candidate), axis=1), "RGB").save(directory / "comparison.png")
    return {
        name: str((directory / name).relative_to(root))
        for name in ("source.png", "render.png", "silhouette.png", "comparison.png")
    }
```

- [ ] **Step 8: Add local-artifact ignore rules**

Append:

```gitignore
benchmarks/*.local.json
benchmarks/results/
benchmarks/output/
```

- [ ] **Step 9: Run focused tests**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_benchmark.py'
```

Expected: manifest, warm-up, repeat, failure-recording, and GPU-parser tests pass.

- [ ] **Step 10: Commit the runner**

```bash
git add .gitignore benchmarks/native_corpus.schema.json benchmarks/native_benchmark.py tests/test_native_benchmark.py trellis2_gguf/native_metrics.py
git commit -m "feat: add native benchmark runner"
```

---

### Task 6: Add Baseline Comparison Gates and Usage Documentation

**Files:**
- Create: `benchmarks/compare_native_benchmarks.py`
- Modify: `tests/test_native_benchmark.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `aggregate_report(report)`, `compare_reports(baseline, candidate, profile)`, and a CLI that exits 0 on passed gates and 1 on failed gates.
- Consumes: schema-version-1 JSON emitted by Task 5.

- [ ] **Step 1: Write failing aggregation and gate tests**

Use literal run durations and quality values:

```python
def _report(times=(100.0, 100.0, 100.0), iou=(0.8, 0.8, 0.8), complete=True):
    runs = []
    for index, (seconds, score) in enumerate(zip(times, iou)):
        runs.append({
            "case_id": "object",
            "seed": 42,
            "checkpoint": "q4",
            "repetition": index,
            "failure": None,
            "telemetry": {"total_seconds": seconds},
            "metrics": {
                "silhouette_iou": score,
                "boundary_fscore": score,
                "masked_rgb_mae": 0.2,
                "edge_similarity": 0.8,
            },
            "audit": {"degenerate_faces": 0, "non_manifold_edges": 0},
        })
    return {"schema_version": 1, "corpus_complete": complete, "runs": runs}


class NativeComparisonTests(unittest.TestCase):
    def test_fast_gate_requires_25_percent_speedup(self):
        baseline = _report()
        candidate = _report(
            times=(74.0, 75.0, 76.0),
            iou=(0.73, 0.73, 0.73),
        )
        comparison = compare_reports(baseline, candidate, profile="fast")
        self.assertTrue(comparison["passed"])

    def test_partial_corpus_cannot_pass(self):
        baseline = _report(complete=False)
        candidate = _report(complete=False)
        self.assertFalse(compare_reports(baseline, candidate, profile="balanced")["passed"])
```

- [ ] **Step 2: Verify missing comparison API failure**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_benchmark.py'
```

Expected: import error for `compare_reports`.

- [ ] **Step 3: Implement aggregation and gates**

Aggregate successful measured runs by median and p95 using NumPy. Preserve
failure count separately. Implement spec gates exactly:

- Fast: median total time at most 75% of baseline and relative silhouette IoU
  loss at most 10%.
- Balanced: median total time at most 105% of baseline, zero extra failures,
  and no decrease in median geometry or texture metrics.
- Photo: silhouette IoU and geometry validity no worse than Balanced; front RGB
  MAE lower or edge similarity higher, with no extra failures.

Reject mismatched case IDs, seeds, checkpoints, or corpus completeness before
calculating gates.

Implement with these explicit helpers:

```python
def _successful_runs(report):
    return [run for run in report["runs"] if run.get("failure") is None]


def aggregate_report(report: Dict[str, object]) -> Dict[str, object]:
    runs = _successful_runs(report)
    if not runs:
        raise ValueError("report has no successful measured runs")
    total = np.array([run["telemetry"]["total_seconds"] for run in runs], np.float64)
    metric_names = ("silhouette_iou", "boundary_fscore", "masked_rgb_mae", "edge_similarity")
    metrics = {
        name: float(np.median([run["metrics"][name] for run in runs]))
        for name in metric_names
    }
    invalid_geometry = sum(
        run["audit"]["degenerate_faces"] + run["audit"]["non_manifold_edges"]
        for run in runs
    )
    return {
        "median_total_seconds": float(np.median(total)),
        "p95_total_seconds": float(np.percentile(total, 95)),
        "failure_count": len(report["runs"]) - len(runs),
        "invalid_geometry_count": int(invalid_geometry),
        "metrics": metrics,
    }


def _identity(report):
    return sorted({
        (run["case_id"], int(run["seed"]), run["checkpoint"])
        for run in report["runs"]
    })


def compare_reports(baseline, candidate, profile: str) -> Dict[str, object]:
    if profile not in {"fast", "balanced", "photo"}:
        raise ValueError("profile must be fast, balanced, or photo")
    reasons = []
    if not baseline.get("corpus_complete") or not candidate.get("corpus_complete"):
        reasons.append("complete six-category corpus is required")
    if _identity(baseline) != _identity(candidate):
        reasons.append("case IDs, seeds, or checkpoints differ")
    base = aggregate_report(baseline)
    cand = aggregate_report(candidate)
    base_metrics = base["metrics"]
    cand_metrics = cand["metrics"]

    if cand["failure_count"] > base["failure_count"]:
        reasons.append("candidate has additional failures")
    if profile == "fast":
        if cand["median_total_seconds"] > base["median_total_seconds"] * 0.75:
            reasons.append("Fast median speedup is below 25%")
        if cand_metrics["silhouette_iou"] < base_metrics["silhouette_iou"] * 0.90:
            reasons.append("Fast relative silhouette IoU loss exceeds 10%")
    elif profile == "balanced":
        if cand["median_total_seconds"] > base["median_total_seconds"] * 1.05:
            reasons.append("Balanced median regression exceeds 5%")
        for name in ("silhouette_iou", "boundary_fscore", "edge_similarity"):
            if cand_metrics[name] < base_metrics[name]:
                reasons.append(f"Balanced {name} regressed")
        if cand_metrics["masked_rgb_mae"] > base_metrics["masked_rgb_mae"]:
            reasons.append("Balanced masked_rgb_mae regressed")
        if cand["invalid_geometry_count"] > base["invalid_geometry_count"]:
            reasons.append("Balanced geometry validity regressed")
    else:
        if cand_metrics["silhouette_iou"] < base_metrics["silhouette_iou"]:
            reasons.append("Photo silhouette IoU regressed")
        if cand["invalid_geometry_count"] > base["invalid_geometry_count"]:
            reasons.append("Photo geometry validity regressed")
        texture_improved = (
            cand_metrics["masked_rgb_mae"] < base_metrics["masked_rgb_mae"]
            or cand_metrics["edge_similarity"] > base_metrics["edge_similarity"]
        )
        if not texture_improved:
            reasons.append("Photo front texture metrics did not improve")
    return {"passed": not reasons, "reasons": reasons, "baseline": base, "candidate": cand}
```

The CLI loads both JSON files, prints this object as formatted JSON, and returns
`0 if comparison["passed"] else 1`.

- [ ] **Step 4: Document exact commands and interpretation**

Add a `Native benchmark` README section containing:

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 benchmarks/native_benchmark.py \
  --manifest benchmarks/native_corpus.local.json \
  --input-root /media/dp/DP/ComfyUI/input \
  --output-dir benchmarks/results/baseline \
  --warmups 1 --repeats 3 --executor cli

/media/dp/DP/ComfyUI/.venv/bin/python3 benchmarks/compare_native_benchmarks.py \
  benchmarks/results/baseline/report.json \
  benchmarks/results/candidate/report.json \
  --profile fast
```

Explain the six required categories, alpha/mask requirement, `corpus_complete`,
and that partial smoke reports cannot prove a quality improvement.

- [ ] **Step 5: Run focused and full automated verification**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_native_benchmark.py'
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_*.py'
/media/dp/DP/ComfyUI/.venv/bin/python3 -m py_compile \
  trellis2_gguf/native_metrics.py \
  trellis2_gguf/native_backend.py \
  benchmarks/native_benchmark.py \
  benchmarks/compare_native_benchmarks.py
git diff --check
```

Expected: all tests pass, compilation exits 0, and `git diff --check` is empty.

- [ ] **Step 6: Commit comparison gates and docs**

```bash
git add benchmarks/compare_native_benchmarks.py tests/test_native_benchmark.py README.md
git commit -m "feat: gate native benchmark comparisons"
```

---

### Task 7: Capture the First RTX 3050 Smoke Baseline

**Files:**
- Local only: `benchmarks/native_corpus.local.json`
- Generated only: `benchmarks/results/smoke/report.json`
- Generated only: `benchmarks/output/smoke/*.glb`

**Interfaces:**
- Consumes: existing RGBA source `/media/dp/DP/ComfyUI/input/3d/ComfyUI_00464_.png`.
- Produces: a partial smoke report that validates the real runtime path but does not pass corpus-wide quality gates.

- [ ] **Step 1: Create the local smoke manifest with `apply_patch`**

```json
{
  "schema_version": 1,
  "cases": [
    {
      "id": "current_rgba_object",
      "image": "3d/ComfyUI_00464_.png",
      "categories": ["hard_surface"],
      "seed": 42
    }
  ]
}
```

- [ ] **Step 2: Run one real native smoke generation**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 benchmarks/native_benchmark.py \
  --manifest benchmarks/native_corpus.local.json \
  --input-root /media/dp/DP/ComfyUI/input \
  --output-dir benchmarks/results/smoke \
  --warmups 0 --repeats 1 --executor cli --allow-partial-corpus
```

Expected: exit 0, one GLB larger than 1 KB, `corpus_complete=false`, no CPU
fallback, no OOM, and populated total/native/preview timing and GLB audit.

- [ ] **Step 3: Inspect the authoritative report**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m json.tool benchmarks/results/smoke/report.json
```

Confirm the report identifies RTX 3050, seed 42, Q4 checkpoint, 8192 token
budget, one measured run, zero failures, and non-null silhouette/texture data.

- [ ] **Step 4: Run final verification after the GPU smoke**

```bash
/media/dp/DP/ComfyUI/.venv/bin/python3 -m unittest discover -s tests -p 'test_*.py'
git status --short
```

Expected: tests pass. Only pre-existing Stage-2 work and ignored benchmark
artifacts remain uncommitted.

- [ ] **Step 5: Do not commit local images or smoke artifacts**

Record the smoke result in the implementation handoff with measured values and
the report path. The next plan begins only after a six-category local corpus is
available and this harness has produced a complete baseline report.

## Subsequent Independent Plans

After this plan provides evidence, create separate writing-plans documents in
this order:

1. Native Fast/Balanced/Photo profile resolver and optimized CLI node.
2. Persistent `trellis-server` experiment and lifecycle manager.
3. Visibility-aware source-detail refinement node.
4. RTX 3050 preset tuning, production workflows, and user documentation.
5. Modular GGUF diagnostic profiling and measured optimization.

Do not merge these into this baseline plan: their exact decisions depend on
the JSON evidence produced here.
