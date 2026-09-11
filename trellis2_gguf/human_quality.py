"""Human-specialized, single-view native TRELLIS.2 quality pipeline.

The module deliberately keeps geometry selection and source-supported texture
refinement separate.  Candidate meshes are scored without deforming them; the
winning native GLB is then refined by ray casting source pixels onto visible
UV texels while preserving unobserved PBR data and mesh topology.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger("Trellis2.HumanMax")

MAX_GLB_BYTES = 50 * 1024 * 1024
MAX_SIMPLIFICATION_IOU_LOSS = 0.02
MIN_FACE_SSIM_GAP_REDUCTION = 0.15
SEED_OFFSETS = (0, 1009, 2027, 4093, 8191, 16381, 32749, 65521)
MEDIAPIPE_ASSETS = {
    "pose_landmarker_heavy.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
        "sha256": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    },
    "face_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    },
}


@dataclass(frozen=True)
class CandidateScore:
    seed: int
    silhouette_iou: float
    boundary_fscore: float
    width_score: float
    topology_score: float
    total: float
    vertices: int
    faces: int
    seconds: float = 0.0
    path: str = ""


def human_quality_seeds(seed: int, candidate_count: int = 4) -> tuple[int, ...]:
    if not 1 <= int(candidate_count) <= len(SEED_OFFSETS):
        raise ValueError(f"candidate_count must be between 1 and {len(SEED_OFFSETS)}")
    modulus = 2**32
    return tuple((int(seed) + offset) % modulus for offset in SEED_OFFSETS[:candidate_count])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_mediapipe_assets(root: str | Path, download_missing: bool = True) -> dict[str, Path]:
    """Resolve pinned landmark tasks, downloading atomically when authorized."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for filename, manifest in MEDIAPIPE_ASSETS.items():
        path = root / filename
        expected = manifest["sha256"]
        if path.is_file() and _sha256(path) == expected:
            resolved[filename] = path
            continue
        if path.exists() and not download_missing:
            raise RuntimeError(f"MediaPipe asset checksum mismatch: {path}")
        if not download_missing:
            raise FileNotFoundError(
                f"Human Max Quality requires {path}; enable download_aux_models to install it"
            )
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            urllib.request.urlretrieve(manifest["url"], temporary)
            actual = _sha256(temporary)
            if actual != expected:
                raise RuntimeError(
                    f"Checksum mismatch for {filename}: expected {expected}, found {actual}"
                )
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        resolved[filename] = path
    return resolved


def extract_human_landmarks(rgb: np.ndarray, assets: dict[str, Path]) -> dict:
    """Extract normalized pose landmarks and a conservative face rectangle."""
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    base = mp.tasks.BaseOptions
    vision = mp.tasks.vision
    pose_options = vision.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(assets["pose_landmarker_heavy.task"])),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=base(model_asset_path=str(assets["face_landmarker.task"])),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )
    with vision.PoseLandmarker.create_from_options(pose_options) as detector:
        pose_result = detector.detect(image)
    if not pose_result.pose_landmarks:
        raise RuntimeError("Human Max Quality could not detect a complete human pose")
    pose = np.asarray(
        [[point.x, point.y, point.visibility or 0.0] for point in pose_result.pose_landmarks[0]],
        dtype=np.float32,
    )
    with vision.FaceLandmarker.create_from_options(face_options) as detector:
        face_result = detector.detect(image)
        crop_transform = None
        if not face_result.face_landmarks:
            # Full-body inputs can leave fewer than 100 effective face pixels.
            # Pose landmarks 0..10 cover the head and provide a reliable crop
            # for a second face pass without introducing another detector.
            head = pose[:11]
            head = head[head[:, 2] > 0.25, :2]
            if len(head) >= 3:
                height, width = rgb.shape[:2]
                x0, y0 = head.min(axis=0)
                x1, y1 = head.max(axis=0)
                span = max(float(x1 - x0), float(y1 - y0), 0.035)
                cx, cy = float((x0 + x1) * 0.5), float((y0 + y1) * 0.5)
                crop_x0 = max(int((cx - 1.25 * span) * width), 0)
                crop_x1 = min(int((cx + 1.25 * span) * width), width)
                crop_y0 = max(int((cy - 1.45 * span) * height), 0)
                crop_y1 = min(int((cy + 1.35 * span) * height), height)
                if crop_x1 - crop_x0 >= 32 and crop_y1 - crop_y0 >= 32:
                    crop_rgb = np.ascontiguousarray(rgb[crop_y0:crop_y1, crop_x0:crop_x1])
                    crop_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                    face_result = detector.detect(crop_image)
                    crop_transform = (crop_x0, crop_y0, crop_x1, crop_y1)
    if not face_result.face_landmarks:
        raise RuntimeError("Human Max Quality could not detect a face after pose-guided crop")
    face = np.asarray([[point.x, point.y] for point in face_result.face_landmarks[0]], dtype=np.float32)
    if crop_transform is not None:
        crop_x0, crop_y0, crop_x1, crop_y1 = crop_transform
        face[:, 0] = (crop_x0 + face[:, 0] * (crop_x1 - crop_x0)) / rgb.shape[1]
        face[:, 1] = (crop_y0 + face[:, 1] * (crop_y1 - crop_y0)) / rgb.shape[0]
    pad_x = max(float(np.ptp(face[:, 0])) * 0.12, 0.01)
    pad_y = max(float(np.ptp(face[:, 1])) * 0.15, 0.01)
    face_bbox = (
        max(float(face[:, 0].min()) - pad_x, 0.0),
        max(float(face[:, 1].min()) - pad_y, 0.0),
        min(float(face[:, 0].max()) + pad_x, 1.0),
        min(float(face[:, 1].max()) + pad_y, 1.0),
    )
    return {"pose": pose, "face_bbox": face_bbox}


def foreground_mask(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Expected RGB/RGBA cutout")
    # PIL's RGB->RGBA conversion creates an opaque alpha plane. Treat alpha as
    # a matte only when it actually contains transparency; native BiRefNet can
    # also emit an RGB cutout with a black background.
    alpha = image[..., 3] if image.shape[2] == 4 else None
    if alpha is not None and int(alpha.min()) < 250:
        mask = alpha > 8
    else:
        mask = image[..., :3].max(axis=-1) > 4
    if int(mask.sum()) < 64:
        raise RuntimeError("Background-removal cutout contains too little foreground")
    return mask


def _load_single_mesh(path: str | Path):
    import trimesh

    scene = trimesh.load(str(path), force="scene")
    geometries = list(scene.geometry.values())
    if len(geometries) != 1:
        raise RuntimeError(f"Expected one mesh in {path}, found {len(geometries)}")
    mesh = geometries[0]
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if not len(vertices) or not len(faces):
        raise RuntimeError(f"Mesh is empty: {path}")
    if not np.isfinite(vertices).all():
        raise FloatingPointError(f"Mesh contains NaN/Inf vertices: {path}")
    triangles = vertices[faces]
    area2 = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    if float((area2 <= 1e-12).mean()) > 0.01:
        raise RuntimeError(f"Mesh has more than 1% degenerate faces: {path}")
    return mesh


def render_aligned_silhouette(mesh, target_mask: np.ndarray) -> np.ndarray:
    """Rasterize canonical XY projection with height-preserving alignment."""
    import cv2

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    ys, xs = np.where(target_mask)
    ty0, ty1 = int(ys.min()), int(ys.max())
    tx_center = (float(xs.min()) + float(xs.max())) * 0.5
    vx0, vy0 = vertices[:, :2].min(axis=0)
    vx1, vy1 = vertices[:, :2].max(axis=0)
    scale = max(float(ty1 - ty0), 1.0) / max(float(vy1 - vy0), 1e-8)
    px = tx_center + (vertices[:, 0] - (vx0 + vx1) * 0.5) * scale
    py = ty1 - (vertices[:, 1] - vy0) * scale
    points = np.rint(np.stack((px, py), axis=-1)[faces]).astype(np.int32)
    output = np.zeros(target_mask.shape, dtype=np.uint8)
    # OpenCV processes a batch of polygons in native code. Chunking bounds the
    # temporary pointer array for 1024 meshes with more than one million faces.
    for start in range(0, len(points), 50000):
        cv2.fillPoly(output, points[start:start + 50000], 1)
    return output.astype(bool)


def boundary_fscore(reference: np.ndarray, candidate: np.ndarray, tolerance: int = 3) -> float:
    import cv2

    kernel = np.ones((3, 3), np.uint8)
    ref_edge = reference.astype(np.uint8) - cv2.erode(reference.astype(np.uint8), kernel)
    can_edge = candidate.astype(np.uint8) - cv2.erode(candidate.astype(np.uint8), kernel)
    ref_count, can_count = int(ref_edge.sum()), int(can_edge.sum())
    if not ref_count or not can_count:
        return 0.0
    ref_near = cv2.dilate(ref_edge, np.ones((2 * tolerance + 1,) * 2, np.uint8)) > 0
    can_near = cv2.dilate(can_edge, np.ones((2 * tolerance + 1,) * 2, np.uint8)) > 0
    precision = float((can_edge.astype(bool) & ref_near).sum()) / can_count
    recall = float((ref_edge.astype(bool) & can_near).sum()) / ref_count
    return 2.0 * precision * recall / max(precision + recall, 1e-8)


def width_profile_score(
    reference: np.ndarray,
    candidate: np.ndarray,
    pose: np.ndarray | None = None,
) -> float:
    """Compare body widths at landmark-supported and anatomical scanlines."""
    ys, xs = np.where(reference)
    y0, y1 = int(ys.min()), int(ys.max())
    normalized = [0.07, 0.17, 0.28, 0.40, 0.52, 0.64, 0.78, 0.92]
    if pose is not None and len(pose) >= 33:
        visible = pose[:, 2] > 0.35
        normalized.extend(
            float(np.clip((pose[index, 1] * reference.shape[0] - y0) / max(y1 - y0, 1), 0, 1))
            for index in (0, 11, 12, 23, 24, 25, 26, 27, 28)
            if visible[index]
        )
    errors = []
    for fraction in normalized:
        row = int(round(y0 + fraction * (y1 - y0)))
        lo, hi = max(row - 2, 0), min(row + 3, reference.shape[0])
        ref_x = np.where(reference[lo:hi].any(axis=0))[0]
        can_x = np.where(candidate[lo:hi].any(axis=0))[0]
        if len(ref_x) > 1 and len(can_x) > 1:
            ref_width = float(ref_x[-1] - ref_x[0])
            can_width = float(can_x[-1] - can_x[0])
            errors.append(min(abs(can_width - ref_width) / max(ref_width, 1.0), 1.0))
    return 1.0 - float(np.mean(errors)) if errors else 0.0


def score_candidate(
    path: str | Path,
    reference_mask: np.ndarray,
    pose: np.ndarray | None = None,
    seed: int = 0,
    seconds: float = 0.0,
) -> CandidateScore:
    mesh = _load_single_mesh(path)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise FloatingPointError(f"Candidate geometry is empty or contains NaN/Inf: {path}")
    candidate = render_aligned_silhouette(mesh, reference_mask)
    union = int((candidate | reference_mask).sum())
    iou = float((candidate & reference_mask).sum()) / max(union, 1)
    boundary = boundary_fscore(reference_mask, candidate)
    width = width_profile_score(reference_mask, candidate, pose)
    topology = 1.0
    total = 0.55 * iou + 0.25 * boundary + 0.15 * width + 0.05 * topology
    return CandidateScore(
        seed=int(seed), silhouette_iou=iou, boundary_fscore=boundary,
        width_score=width, topology_score=topology, total=total,
        vertices=len(mesh.vertices), faces=len(mesh.faces), seconds=float(seconds),
        path=str(Path(path)),
    )


def select_best_candidate(scores: Sequence[CandidateScore]) -> CandidateScore:
    if not scores:
        raise ValueError("No valid Human Max candidates were produced")
    return max(scores, key=lambda item: (item.total, item.silhouette_iou, -item.seed))


def geometry_fingerprint(mesh) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float32)).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.int64)).tobytes())
    return digest.hexdigest()


def _face_quality_metrics(
    source_rgb: np.ndarray,
    source_y: np.ndarray,
    source_x: np.ndarray,
    face_samples: np.ndarray,
    native_samples: np.ndarray,
    refined_samples: np.ndarray,
    face_bbox: tuple[float, float, float, float] | None,
) -> dict:
    if face_bbox is None or int(face_samples.sum()) < 64:
        return {
            "face_metric_available": False,
            "face_native_ssim": None,
            "face_refined_ssim": None,
            "face_ssim_gap_reduction": None,
            "face_edge_similarity": None,
        }
    from skimage.metrics import structural_similarity
    import cv2

    height, width = source_rgb.shape[:2]
    x0, y0, x1, y1 = face_bbox
    left, right = max(int(x0 * width), 0), min(int(np.ceil(x1 * width)), width)
    top, bottom = max(int(y0 * height), 0), min(int(np.ceil(y1 * height)), height)
    shape = (bottom - top, right - left, 3)
    source_canvas = np.zeros(shape, dtype=np.float32)
    native_canvas = np.zeros(shape, dtype=np.float32)
    refined_canvas = np.zeros(shape, dtype=np.float32)
    fy = source_y[face_samples] - top
    fx = source_x[face_samples] - left
    inside = (fy >= 0) & (fy < shape[0]) & (fx >= 0) & (fx < shape[1])
    fy, fx = fy[inside], fx[inside]
    source_canvas[fy, fx] = source_rgb[source_y[face_samples][inside], source_x[face_samples][inside]]
    native_canvas[fy, fx] = native_samples[face_samples][inside]
    refined_canvas[fy, fx] = refined_samples[face_samples][inside]
    native_ssim = float(structural_similarity(
        source_canvas, native_canvas, data_range=1.0, channel_axis=2,
    ))
    refined_ssim = float(structural_similarity(
        source_canvas, refined_canvas, data_range=1.0, channel_axis=2,
    ))
    gap_reduction = (refined_ssim - native_ssim) / max(1.0 - native_ssim, 1e-6)
    source_gray = cv2.cvtColor(source_canvas, cv2.COLOR_RGB2GRAY)
    refined_gray = cv2.cvtColor(refined_canvas, cv2.COLOR_RGB2GRAY)
    source_edge = cv2.magnitude(
        cv2.Sobel(source_gray, cv2.CV_32F, 1, 0), cv2.Sobel(source_gray, cv2.CV_32F, 0, 1),
    )
    refined_edge = cv2.magnitude(
        cv2.Sobel(refined_gray, cv2.CV_32F, 1, 0), cv2.Sobel(refined_gray, cv2.CV_32F, 0, 1),
    )
    edge_similarity = 1.0 - float(np.mean(np.abs(source_edge - refined_edge))) / max(
        float(source_edge.max()), 1e-6,
    )
    return {
        "face_metric_available": True,
        "face_native_ssim": native_ssim,
        "face_refined_ssim": refined_ssim,
        "face_ssim_gap_reduction": float(gap_reduction),
        "face_edge_similarity": float(np.clip(edge_similarity, 0.0, 1.0)),
    }


def _ray_hits(mesh, mask: np.ndarray):
    """Return visible source pixels, hit faces, locations and camera scale."""
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        intersector = RayMeshIntersector(mesh)
    except Exception:
        intersector = mesh.ray
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    ys, xs = np.where(mask)
    fy0, fy1 = float(ys.min()), float(ys.max())
    fx_center = (float(xs.min()) + float(xs.max())) * 0.5
    vx0, vy0, _ = vertices.min(axis=0)
    vx1, vy1, vz1 = vertices.max(axis=0)
    scale = max(fy1 - fy0, 1.0) / max(float(vy1 - vy0), 1e-8)
    origins = np.empty((len(xs), 3), dtype=np.float32)
    origins[:, 0] = (xs - fx_center) / scale + (vx0 + vx1) * 0.5
    origins[:, 1] = (fy1 - ys) / scale + vy0
    origins[:, 2] = vz1 + max(float(np.ptp(vertices[:, 2])), 1.0)
    directions = np.zeros_like(origins)
    directions[:, 2] = -1.0
    locations, ray_indices, face_indices = intersector.intersects_location(
        origins, directions, multiple_hits=False,
    )
    return ys[ray_indices], xs[ray_indices], face_indices, locations


def delight_base_color(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove broad illumination from an sRGB photo before PBR BaseColor bake.

    The source is a lit photograph while BaseColor is expected to be mostly
    illumination-free.  A mask-normalized low-frequency luminance estimate
    avoids the black cutout background contaminating pixels near the body
    boundary.  Correction is deliberately bounded so local identity cues
    (eyes, lips, hair and skin marks) survive without creating halos.
    """
    import cv2

    source = np.asarray(rgb, dtype=np.float32)
    foreground = np.asarray(mask, dtype=np.float32)
    if source.max() > 1.0:
        source = source / 255.0
    sigma = max(float(min(source.shape[:2])) / 40.0, 8.0)
    weight = cv2.GaussianBlur(foreground, (0, 0), sigmaX=sigma, sigmaY=sigma)
    local_rgb = np.empty_like(source)
    for channel in range(3):
        numerator = cv2.GaussianBlur(
            source[..., channel] * foreground, (0, 0), sigmaX=sigma, sigmaY=sigma,
        )
        local_rgb[..., channel] = numerator / np.maximum(weight, 1e-4)
    local_luma = (
        0.2126 * local_rgb[..., 0]
        + 0.7152 * local_rgb[..., 1]
        + 0.0722 * local_rgb[..., 2]
    )
    pixel_luma = (
        0.2126 * source[..., 0]
        + 0.7152 * source[..., 1]
        + 0.0722 * source[..., 2]
    )
    valid_luma = local_luma[foreground > 0.5]
    if not len(valid_luma):
        return np.clip(source, 0.0, 1.0)
    reference_luma = float(np.median(valid_luma))
    correction = np.clip(reference_luma / np.maximum(local_luma, 0.15), 0.75, 1.30)
    # Prevent overexposure on fair skin near dark hair
    luma_ratio = pixel_luma / np.maximum(local_luma, 0.05)
    correction = np.where(luma_ratio > 1.35, np.minimum(correction, 1.05), correction)
    corrected = np.clip(source * correction[..., None], 0.0, 1.0)
    corrected[foreground <= 0.0] = source[foreground <= 0.0]
    return corrected


def visibility_bake_glb(
    source_glb: str | Path,
    destination_glb: str | Path,
    cutout_path: str | Path,
    face_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[dict, np.ndarray]:
    """Bake source-supported detail into existing native UV/PBR textures."""
    import cv2
    import trimesh
    from scipy.ndimage import distance_transform_edt
    from trimesh.visual.material import PBRMaterial

    source_glb, destination_glb = Path(source_glb), Path(destination_glb)
    mesh = _load_single_mesh(source_glb)
    visual, material = mesh.visual, getattr(mesh.visual, "material", None)
    uv = getattr(visual, "uv", None)
    native_base_image = getattr(material, "baseColorTexture", None)
    native_mr_image = getattr(material, "metallicRoughnessTexture", None)
    if uv is None or native_base_image is None or native_mr_image is None:
        raise RuntimeError("Human Max baker requires native UV, BaseColor, and metallic-roughness")
    before_fingerprint = geometry_fingerprint(mesh)
    cutout = np.asarray(Image.open(cutout_path).convert("RGBA"), dtype=np.uint8)
    rgb = cutout[..., :3]
    mask = foreground_mask(cutout)
    hit_y, hit_x, hit_faces, locations = _ray_hits(mesh, mask)
    if not len(hit_faces):
        raise RuntimeError("Visibility baker found no source pixels intersecting the mesh")

    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[hit_faces]]
    barycentric = trimesh.triangles.points_to_barycentric(triangles, locations)
    hit_uv = (np.asarray(uv)[np.asarray(mesh.faces)[hit_faces]] * barycentric[..., None]).sum(axis=1)
    face_normals = np.asarray(mesh.face_normals)[hit_faces]
    orientation = np.clip(face_normals[:, 2], 0.0, 1.0)
    face_hit = np.zeros(len(hit_y), dtype=bool)
    if face_bbox is not None:
        face_x0, face_y0, face_x1, face_y1 = face_bbox
        face_hit = (
            (hit_x >= face_x0 * rgb.shape[1]) & (hit_x <= face_x1 * rgb.shape[1])
            & (hit_y >= face_y0 * rgb.shape[0]) & (hit_y <= face_y1 * rgb.shape[0])
        )
        # Eye sockets, nostrils, and lip folds are visible first-hit surfaces
        # but often have grazing or locally reversed normals. Keep a face-only
        # confidence floor so identity details are not rejected as side faces.
        orientation[face_hit] = np.maximum(orientation[face_hit], 0.72)
    inside = distance_transform_edt(mask)
    boundary = np.clip(inside[hit_y, hit_x] / 10.0, 0.0, 1.0)
    confidence = orientation * boundary
    accepted = confidence > 0.08
    accepted_face = face_hit[accepted]
    hit_y, hit_x, hit_uv, confidence = (
        value[accepted] for value in (hit_y, hit_x, hit_uv, confidence)
    )
    if not len(hit_y):
        raise RuntimeError("Visibility baker rejected every hit as low confidence")

    base = np.asarray(native_base_image.convert("RGBA"), dtype=np.uint8).copy()
    mr = np.asarray(native_mr_image.convert("RGBA"), dtype=np.uint8).copy()
    if mr.shape[:2] != base.shape[:2]:
        mr = np.asarray(Image.fromarray(mr).resize((base.shape[1], base.shape[0]), Image.Resampling.BILINEAR))
    height, width = base.shape[:2]
    tx = np.clip(np.rint(hit_uv[:, 0] * (width - 1)).astype(np.int64), 0, width - 1)
    ty = np.clip(np.rint((1.0 - hit_uv[:, 1]) * (height - 1)).astype(np.int64), 0, height - 1)
    flat = ty * width + tx

    source = rgb.astype(np.float32) / 255.0
    delit_source = delight_base_color(source, mask)
    native_rgb = base[ty, tx, :3].astype(np.float32) / 255.0
    semantic = np.full(len(hit_y), 0.88, dtype=np.float32)
    source_weight = np.full(len(hit_y), 0.82, dtype=np.float32)
    if face_bbox is not None:
        semantic[accepted_face] = 1.0
        source_weight[accepted_face] = 1.0
    target = np.clip(
        native_rgb * (1.0 - source_weight[:, None])
        + delit_source[hit_y, hit_x] * source_weight[:, None],
        0.0, 1.0,
    )
    weights = confidence * semantic
    sum_weight = np.zeros(height * width, dtype=np.float32)
    sum_rgb = np.zeros((height * width, 3), dtype=np.float32)
    np.add.at(sum_weight, flat, weights)
    for channel in range(3):
        np.add.at(sum_rgb[:, channel], flat, target[:, channel] * weights)
    observed = sum_weight > 1e-6
    averaged = sum_rgb[observed] / sum_weight[observed, None]
    blend = np.clip(sum_weight[observed], 0.0, 1.0)[:, None]
    base_flat = base.reshape(-1, 4)
    original_observed = base_flat[observed, :3].astype(np.float32) / 255.0
    base_flat[observed, :3] = np.rint(
        np.clip(original_observed * (1.0 - blend) + averaged * blend, 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    mr_flat = mr.reshape(-1, 4)
    mr_flat[observed, 1] = np.uint8(round(0.65 * 255.0))
    mr_flat[observed, 2] = 0

    # A source image has fewer samples than a 2K atlas. Fill only a three-pixel
    # neighbourhood and only when source and destination belong to the same UV
    # island. This removes pinholes without bleeding across xatlas seams.
    uv_points = np.rint(np.stack((
        np.clip(np.asarray(uv)[:, 0], 0, 1) * (width - 1),
        (1.0 - np.clip(np.asarray(uv)[:, 1], 0, 1)) * (height - 1),
    ), axis=-1)[np.asarray(mesh.faces)]).astype(np.int32)
    coverage = np.zeros((height, width), dtype=np.uint8)
    for start in range(0, len(uv_points), 50000):
        cv2.fillPoly(coverage, uv_points[start:start + 50000], 1)
    _, island_labels = cv2.connectedComponents(coverage, connectivity=8)
    observed_2d = observed.reshape(height, width)
    distance, nearest = distance_transform_edt(~observed_2d, return_indices=True)
    nearest_y, nearest_x = nearest
    same_island = island_labels == island_labels[nearest_y, nearest_x]
    dilated = coverage.astype(bool) & (~observed_2d) & (distance <= 3.0) & same_island
    base[dilated] = base[nearest_y[dilated], nearest_x[dilated]]
    mr[..., 1][dilated] = np.uint8(round(0.65 * 255.0))
    mr[..., 2][dilated] = 0
    refined_rgb = base[ty, tx, :3].astype(np.float32) / 255.0
    face_metrics = _face_quality_metrics(
        source, hit_y, hit_x, accepted_face, native_rgb, refined_rgb, face_bbox,
    )

    output_material = PBRMaterial(
        baseColorTexture=Image.fromarray(base),
        metallicRoughnessTexture=Image.fromarray(mr),
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv).copy(), material=output_material)
    destination_glb.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_glb.with_suffix(".part.glb")
    temporary.write_bytes(mesh.export(file_type="glb"))
    os.replace(temporary, destination_glb)
    output_mesh = _load_single_mesh(destination_glb)
    after_fingerprint = geometry_fingerprint(output_mesh)
    if before_fingerprint != after_fingerprint:
        raise RuntimeError("Visibility bake changed mesh topology or vertex positions")
    if destination_glb.stat().st_size > MAX_GLB_BYTES:
        raise RuntimeError(
            f"Human Max GLB exceeds 50 MiB: {destination_glb.stat().st_size} bytes"
        )

    preview = np.full((*mask.shape, 3), 24, dtype=np.uint8)
    preview[hit_y, hit_x] = base[ty, tx, :3]
    report = {
        "visible_rays": int(len(hit_faces)),
        "accepted_rays": int(len(hit_y)),
        "observed_texels": int(observed.sum()),
        "dilated_texels": int(dilated.sum()),
        "unobserved_texels": int((~(observed_2d | dilated)).sum()),
        "uv_island_constrained_dilation": True,
        "topology_preserved": True,
        "metallic_roughness_unobserved_preserved": True,
        "normal_map_generated": False,
        "source_illumination_removed_from_base_color": True,
        "glb_bytes": int(destination_glb.stat().st_size),
        **face_metrics,
    }
    return report, preview


def _run_command(command: list[str], env: dict[str, str]) -> tuple[float, list[str]]:
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )
    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        if line:
            logger.info("[human-max] %s", line)
            tail.append(line)
            tail = tail[-100:]
    code = process.wait()
    elapsed = time.monotonic() - started
    if code:
        raise RuntimeError(f"Native Human Max stage exited with code {code}:\n" + "\n".join(tail))
    return elapsed, tail


def _native_command(
    executable: Path,
    input_path: Path,
    output_path: Path,
    models: Path,
    seed: int,
    resolution: int,
    max_tokens: int,
    atlas_size: int,
    geometry_only: bool,
) -> list[str]:
    command = [
        str(executable), str(input_path), str(output_path), "--models", str(models),
        "--gpu", "0", "--require-gpu", "--res", str(resolution),
        "--max-tokens", str(max_tokens), "--seed", str(seed),
        "--bg-removal", "threshold", "--xatlas", "--atlas", str(atlas_size),
        "--webp", "off",
    ]
    if geometry_only:
        command.append("--no-texture")
    else:
        command.extend(("--tex-res", "1024"))
    return command


def run_human_max_quality(
    image: torch.Tensor,
    output_dir: str | Path,
    filename_prefix: str = "trellis2_human_max",
    seed: int = 42,
    candidate_count: int = 4,
    geometry_resolution: int = 1024,
    max_tokens: int = 8192,
    atlas_size: int = 2048,
    download_aux_models: bool = True,
    quantization: str = "Q4_K_M",
    root: str | Path | None = None,
) -> tuple[str, torch.Tensor, str]:
    """Run multi-candidate human geometry selection and visibility-aware bake."""
    from .native_backend import DEFAULT_ROOT, _save_comfy_image, validate_native_backend

    if geometry_resolution != 1024:
        raise ValueError("Human Max Quality currently requires geometry_resolution=1024")
    if max_tokens < 1024 or max_tokens > 16384:
        raise ValueError("max_tokens must be between 1024 and 16384")
    if atlas_size not in {1024, 2048}:
        raise ValueError("atlas_size must be 1024 or 2048; 2048 is the Human Max default")
    seeds = human_quality_seeds(seed, candidate_count)
    root = Path(root or DEFAULT_ROOT)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import folder_paths
        models_root = Path(folder_paths.models_dir)
    except ImportError:
        models_root = root.parent
    checkpoint = "native-installed"
    try:
        executable, models = validate_native_backend(
            root, models_override=root / "models", require_birefnet=True,
            resolution=geometry_resolution,
        )
    except RuntimeError:
        from .aero_native_adapter import prepare_aero_native_models
        checkpoint = f"Aero-Ex/{quantization}"
        models = prepare_aero_native_models(
            models_root, root / "models", quantization=quantization,
            resolution=geometry_resolution, download_missing=download_aux_models,
        )
        executable, models = validate_native_backend(
            root, models_override=models, require_birefnet=True,
            resolution=geometry_resolution,
        )
    landmark_assets = ensure_mediapipe_assets(
        models_root / "trellis2-quality" / "mediapipe", download_aux_models,
    )
    env = os.environ.copy()
    runtime_lib = str(root / "runtime")
    env["LD_LIBRARY_PATH"] = runtime_lib + (
        os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    safe_prefix = "".join(char if char.isalnum() or char in "_.-" else "_" for char in filename_prefix)
    safe_prefix = safe_prefix.strip("._") or "trellis2_human_max"
    timestamp = int(time.time())
    native_output = output_dir / f"{safe_prefix}_{timestamp}_native.glb"
    final_output = output_dir / f"{safe_prefix}_{timestamp}.glb"
    started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="trellis2-human-max-") as temporary_directory:
        temporary_directory = Path(temporary_directory)
        input_path = temporary_directory / "input.png"
        matte_stub = temporary_directory / "matte.glb"
        _save_comfy_image(image, input_path)
        bg_command = [
            str(executable), str(input_path), str(matte_stub), "--models", str(models),
            "--gpu", "0", "--require-gpu", "--bg-removal", "birefnet", "--bg-only",
        ]
        bg_seconds, _ = _run_command(bg_command, env)
        cutout_path = matte_stub.with_name(matte_stub.stem + "_cutout.png")
        if not cutout_path.is_file():
            raise RuntimeError("Native BiRefNet did not emit the Human Max cutout")
        cutout_rgba = np.asarray(Image.open(cutout_path).convert("RGBA"), dtype=np.uint8)
        mask = foreground_mask(cutout_rgba)
        landmarks = extract_human_landmarks(cutout_rgba[..., :3], landmark_assets)

        scores: list[CandidateScore] = []
        failures: list[dict] = []
        for candidate_seed in seeds:
            candidate_path = temporary_directory / f"candidate_{candidate_seed}.glb"
            command = _native_command(
                executable, cutout_path, candidate_path, models, candidate_seed,
                geometry_resolution, max_tokens, atlas_size, geometry_only=True,
            )
            try:
                candidate_seconds, _ = _run_command(command, env)
                scores.append(score_candidate(
                    candidate_path, mask, landmarks["pose"], candidate_seed, candidate_seconds,
                ))
            except Exception as exc:
                failures.append({"seed": int(candidate_seed), "error": str(exc)})
                logger.exception("Human Max candidate seed %d failed", candidate_seed)
        winner = select_best_candidate(scores)
        winning_geometry = _load_single_mesh(winner.path)
        screening_fingerprint = geometry_fingerprint(winning_geometry)
        final_seconds, _ = _run_command(
            _native_command(
                executable, cutout_path, native_output, models, winner.seed,
                geometry_resolution, max_tokens, atlas_size, geometry_only=False,
            ),
            env,
        )
        final_native_mesh = _load_single_mesh(native_output)
        # The native textured path may apply deterministic quadric simplification;
        # record both fingerprints and verify source agreement through the same
        # silhouette score used for selection instead of pretending indices match.
        final_native_score = score_candidate(
            native_output, mask, landmarks["pose"], winner.seed, final_seconds,
        )
        simplification_iou_loss = max(
            0.0, winner.silhouette_iou - final_native_score.silhouette_iou,
        )
        if simplification_iou_loss > MAX_SIMPLIFICATION_IOU_LOSS:
            raise RuntimeError(
                "Final textured geometry lost too much silhouette fidelity during native "
                f"300K QEM/remesh: loss={simplification_iou_loss:.4f}, "
                f"allowed={MAX_SIMPLIFICATION_IOU_LOSS:.4f}"
            )
        bake_report, preview = visibility_bake_glb(
            native_output, final_output, cutout_path, landmarks["face_bbox"],
        )
        if not bake_report["face_metric_available"]:
            raise RuntimeError("Human Max face quality metric had too few visible samples")
        native_face_ssim = float(bake_report["face_native_ssim"])
        face_improvement = float(bake_report["face_ssim_gap_reduction"])
        if native_face_ssim < 0.95 and face_improvement < MIN_FACE_SSIM_GAP_REDUCTION:
            raise RuntimeError(
                "Visibility bake did not meet the face SSIM acceptance gate: "
                f"gap_reduction={face_improvement:.4f}, "
                f"required={MIN_FACE_SSIM_GAP_REDUCTION:.4f}"
            )
        # This validates UV reprojection at ray-hit samples only; it is not a
        # perceptual render or identity score for the generated geometry.
        bake_report["face_reprojection_gate_passed"] = True
        bake_report["face_quality_gate_passed"] = False
        bake_report["face_ssim_gap_reduction_required"] = MIN_FACE_SSIM_GAP_REDUCTION

    report = {
        "profile": "human_max_experimental_trellis_shape",
        "production_approved": False,
        "human_parametric_geometry": False,
        "perceptual_render_gate_available": False,
        "quality_warning": (
            "Silhouette and UV reprojection metrics do not validate facial anatomy, "
            "body depth, or identity; use a human-parametric backend for production"
        ),
        "checkpoint": checkpoint,
        "resolution": geometry_resolution,
        "candidate_count": candidate_count,
        "candidates": [asdict(item) for item in scores],
        "candidate_failures": failures,
        "winner_seed": winner.seed,
        "winner_score": winner.total,
        "winner_silhouette_iou": winner.silhouette_iou,
        "final_silhouette_iou": final_native_score.silhouette_iou,
        "simplification_iou_loss": simplification_iou_loss,
        "simplification_iou_loss_limit": MAX_SIMPLIFICATION_IOU_LOSS,
        "silhouette_gate_passed": True,
        "screening_geometry_fingerprint": screening_fingerprint,
        "final_native_geometry_fingerprint": geometry_fingerprint(final_native_mesh),
        "native_simplification_recorded": screening_fingerprint != geometry_fingerprint(final_native_mesh),
        "background_seconds": bg_seconds,
        "final_native_seconds": final_seconds,
        "total_seconds": time.monotonic() - started,
        "vertices": len(final_native_mesh.vertices),
        "faces": len(final_native_mesh.faces),
        "atlas_size": atlas_size,
        **bake_report,
    }
    preview_tensor = torch.from_numpy(preview.astype(np.float32) / 255.0).unsqueeze(0)
    return str(final_output.resolve()), preview_tensor, json.dumps(report, ensure_ascii=False, sort_keys=True)
