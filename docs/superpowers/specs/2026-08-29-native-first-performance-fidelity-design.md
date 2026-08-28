# Native-First Performance and Fidelity Design

Date: 2026-08-29
Status: Approved direction; pending written-spec review
Target hardware: NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM

## 1. Purpose

Improve the ComfyUI TRELLIS.2 nodes in three measurable dimensions:

1. reduce image-to-GLB generation time;
2. improve geometric agreement with the source image; and
3. produce sharper, more realistic PBR texture that remains faithful to the source.

The native `trellis.cpp` runtime is the production path because it implements
the real sparse ConvNeXt, O-Voxel/FlexiDualGrid geometry, and learned PBR
decoder. The Python `gguf_compat` stages remain diagnostic and are optimized
only after the native path has objective baselines and regression guards.

## 2. Current-State Evidence

- `Trellis2NativeProduction` starts a new `trellis-cli` process for every job.
- The installed runtime also provides `trellis-server` with `/health` and
  `/generate` endpoints, so a warm persistent execution path is feasible.
- The current node fixes geometry resolution at 512 and hard-codes
  `--tex-res 512` and `--webp off`.
- Runtime controls for FlashAttention, shape/structure guidance, remesh band,
  and decimation are not available through the node.
- `Trellis2TextureProjector` can sharpen the visible side, but its current
  orthographic vertex sampling and image-space Sobel normal map do not provide
  visibility-correct or tangent-correct photorealistic projection.
- There is no repeatable GPU benchmark corpus or quality score, so current
  claims such as "fast" and "ultra crisp" are not regression-testable.

## 3. Scope

### In scope

- A native benchmark and quality-evaluation harness.
- Backward-compatible Native Fast, Balanced, and Photo presets.
- Measured comparison of per-job CLI and persistent server execution.
- Native runtime timing and configuration metadata in the production summary.
- A separate, optional visibility-aware detail-refinement node that preserves
  native learned PBR and reinforces only source-supported texels.
- Automated command, lifecycle, GLB-integrity, geometry, texture, and
  performance-regression tests.
- A later modular-Python optimization phase using the same metrics.

### Out of scope

- Training or fine-tuning TRELLIS.2 weights.
- Inventing unseen back-side details from a single image.
- Replacing the native sparse decoder with the diagnostic compatibility mesh.
- Claiming a normal map from raw 2-D gradients without UV projection and a
  valid tangent basis.
- Silently lowering geometry fidelity to make a benchmark faster.

## 4. Architecture

### 4.1 Profile resolver

Introduce a small native profile layer independent of ComfyUI UI code. It
resolves a named profile plus explicit overrides into a validated immutable
configuration. The initial search space is:

| Profile | Goal | Candidate controls |
|---|---|---|
| Fast | lowest safe latency | 512 geometry, lower measured-safe token budget, box UV, 512 PBR |
| Balanced | default production | 512 geometry, current-safe token budget, xatlas, 512 PBR |
| Photo | source fidelity | highest 4-GB-safe token budget, xatlas, 1024 PBR, 2048+ atlas |

Exact token, guidance, band, decimation, atlas, and encoding values are chosen
from benchmark evidence rather than being asserted in advance. Explicit
advanced overrides are allowed, validated, and recorded in the summary.

Existing `Trellis2NativeProduction` and saved workflows keep their input
contract. A new optimized native node owns the profile UI so widget-order
changes cannot corrupt existing workflows.

### 4.2 Execution adapters

Use one request model and two adapters:

- `CliNativeExecutor`: the current reliable per-job subprocess path.
- `ServerNativeExecutor`: a localhost-only persistent `trellis-server` path.

The server manager starts lazily, binds only to `127.0.0.1`, selects an
available port, waits for `/health`, serializes GPU jobs, and shuts down at
ComfyUI exit. Its identity includes runtime path, model directory, GPU, and
process-level defaults; a mismatch requires a controlled restart.

Server mode is not made the default until warm repeated-job benchmarks show a
real improvement and 4-GB VRAM tests show no retained-memory failure. If the
server is unavailable before a request begins, the adapter may fall back to
CLI. A failure after generation begins is surfaced directly; it must not
silently run an expensive duplicate job.

### 4.3 Instrumentation

Every run records:

- selected profile and fully resolved runtime arguments;
- cold/warm mode, executor, checkpoint, and quantization;
- image staging, native generation, preview validation, and total wall time;
- per-stage times parsed from native logs when the runtime emits them;
- output size, vertex/face/material counts, and texture dimensions;
- peak GPU memory in the benchmark harness when NVML is available.

The production summary remains human-readable and gains stable `key=value`
fields. Benchmark results are also written as JSON for comparisons.

### 4.4 Visibility-aware detail refinement

Add an optional node after native generation:

```text
source IMAGE + native GLB -> visibility projection -> refined GLB + preview + audit summary
```

The native GLB is authoritative for geometry, back-side texture, metallic,
roughness, and alpha. The refiner:

1. imports the GLB without changing topology or UVs;
2. aligns the canonical front camera to the source matte;
3. rasterizes triangles with a depth buffer and barycentric coordinates;
4. computes confidence from visibility, projected area, face orientation, and
   distance from the source-mask boundary;
5. projects source RGB into the existing base-color atlas only where confidence
   is sufficient;
6. blends with native base color and dilates only across the same UV island;
7. preserves unobserved and back-facing texels exactly;
8. preserves native metallic-roughness and alpha maps.

The first production version does not synthesize a normal map. A later normal
refiner is allowed only after image gradients are projected into UV space and
converted through a valid per-triangle tangent basis.

### 4.5 Modular diagnostic phase

After the native acceptance gates pass, apply the same benchmark harness to
the modular path. Candidate work includes eliminating repeated GGUF
dequantization, measuring model-cache lifetime, reducing redundant dtype
copies, and exposing auditable stage timing. No modular output is relabeled as
native-fidelity output.

## 5. Data Flow

```text
ComfyUI IMAGE
  -> native profile resolver
  -> CLI or warm-server executor
  -> validated native GLB
  -> geometry/PBR preview and run metrics
  -> optional visibility-aware detail refiner
  -> refined GLB and fidelity audit
```

Model preparation remains separate from generation and is cached by exact
source fingerprint, quantization, and target runtime layout.

## 6. Benchmark and Quality Evaluation

### 6.1 Corpus

Use a versioned manifest that points to local images rather than committing
user images. The minimum corpus covers:

- hard-surface object;
- organic object;
- thin structures;
- reflective or glossy object;
- asymmetric object; and
- detailed printed or textured surface.

Each comparison uses the same image, seed, checkpoint, and cold/warm state.
Run at least three measured repetitions after one warm-up where applicable.

### 6.2 Performance metrics

- median and p95 total generation time;
- native-stage and non-inference overhead;
- peak VRAM and failure count;
- GLB encoding and preview time;
- output bytes and texture bytes.

### 6.3 Geometry metrics

- source-matte versus canonical front-render silhouette IoU;
- boundary F-score after scale/translation alignment;
- degenerate-face, non-manifold-edge, connected-component, and watertightness
  statistics;
- vertex and triangle counts.

### 6.4 Texture metrics

- masked front-render RGB error and edge similarity to the source;
- UV coverage, empty-texel ratio, and seam discontinuity score;
- atlas and decoded PBR resolution;
- preservation checks for back-facing and low-confidence texels.

These metrics are imperfect for single-view 3-D, so benchmark reports include
side-by-side previews and never collapse quality into one opaque score.

## 7. Acceptance Gates

### Safety and compatibility

- Existing native workflows load with unchanged behavior.
- No OOM or CPU fallback on the tested 4-GB profile.
- Every successful job produces a parseable GLB larger than 1 KB with geometry
  and native PBR textures.
- Executor failure never fabricates output or silently repeats a started job.

### Performance

- Fast preset reduces median total time by at least 25% versus the current
  native default while losing no more than 10% relative silhouette IoU.
- Balanced has no more than 5% median regression and has equal or better
  geometry and texture metrics.
- Persistent server becomes default only if warm median time improves by at
  least 10% and repeated runs show stable VRAM.

### Fidelity

- Photo profile does not reduce silhouette IoU or geometry validity versus
  Balanced.
- Detail refinement improves masked front RGB/edge metrics on the corpus and
  never changes topology, metallic-roughness, alpha, or low-confidence
  back-facing texels.
- Claims of improvement require both metric evidence and rendered comparison;
  a sharper but less faithful projection fails the gate.

## 8. Error Handling and Rollback

- Validate profile controls before spawning a runtime.
- Preserve the last 100 native log lines and resolved arguments on failure.
- Health-check a server before staging a job and after any transport failure.
- Kill only a server process started by this plugin and identified by its
  process handle; never target processes by broad name matching.
- Keep CLI execution available as an explicit rollback path.
- Keep detail refinement optional and non-destructive: it writes a new GLB and
  never overwrites the native source GLB.

## 9. Testing Strategy

1. Unit tests for profile resolution, override validation, command generation,
   summary fields, and metric calculations.
2. Contract tests using fake CLI/server executables for process lifecycle,
   health checks, request serialization, failure behavior, and no-duplicate
   execution.
3. GLB integration tests that validate geometry, UVs, PBR images, and topology
   preservation before and after refinement.
4. Visibility fixtures with overlapping front/back triangles to prove that
   occluded texels and back faces remain unchanged.
5. GPU benchmark runs on the RTX 3050 using the manifest corpus and fresh JSON
   reports for every preset candidate.
6. Full ComfyUI node registration and saved-workflow compatibility tests.

## 10. Delivery Phases

1. Baseline harness, metrics, and corpus manifest.
2. Profile resolver and optimized native node using the CLI executor.
3. Server adapter experiment and measured default/rollback decision.
4. Visibility-aware detail-refinement node.
5. Preset tuning on RTX 3050 and workflow/documentation updates.
6. Modular diagnostic performance phase.

Each phase ships only after its targeted tests pass and the relevant benchmark
report demonstrates the intended improvement.

