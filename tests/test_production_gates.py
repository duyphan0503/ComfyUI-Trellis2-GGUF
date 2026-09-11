import unittest
import tempfile
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from nodes import Trellis2ShapeGeneration, _shape_preview_tuple, _shape_progress_card

from trellis2_gguf.mesh_utils import (
    Trellis2Mesh,
    bake_material_maps,
    export_glb,
    post_process_mesh,
    project_image_to_mesh_texture,
    render_preview,
)
from trellis2_gguf.aero_native_adapter import (
    _required_flow_outputs,
    _resolve_aero_asset,
    _rewrite_flow_gguf,
)
from trellis2_gguf.native_backend import (
    apply_front_photo_texture,
    run_native_shape_geometry,
    validate_native_backend,
)
from trellis2_gguf.preflight import validate_bundle
from trellis2_gguf.representations import SparseLatent, occupancy_to_sparse
from trellis2_gguf.sampler import FlowEulerGuidanceIntervalSampler
from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline


class ProductionGateTests(unittest.TestCase):
    def test_glb_export_preserves_uv_indexing_and_blender_pbr_material(self):
        # Duplicate positions reproduce the old process=True vertex merge that
        # caused Trimesh to silently omit TEXCOORD_0.
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, -1, 0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [3, 1, 4]], dtype=np.int32)
        mesh = Trellis2Mesh(
            vertices, faces,
            vertex_normals=np.tile([0.0, 0.0, 1.0], (len(vertices), 1)).astype(np.float32),
            uv_coords=np.array([
                [0, 0], [1, 0], [0, 1], [0.1, 0.1], [0.1, 0.9],
            ], dtype=np.float32),
            texture_map=np.full((8, 8, 4), [0.8, 0.2, 0.1, 1.0], np.float32),
            metallic_roughness_map=np.full((8, 8, 3), [1.0, 0.5, 0.0], np.float32),
            normal_map=np.full((8, 8, 3), [0.5, 0.5, 1.0], np.float32),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(export_glb(mesh, Path(directory) / "material.glb"))
            import trimesh
            loaded = next(iter(trimesh.load(path, force="scene", process=False).geometry.values()))
            material = loaded.visual.material

        self.assertEqual(len(loaded.vertices), len(vertices))
        self.assertEqual(loaded.visual.uv.shape, (len(vertices), 2))
        self.assertEqual(material.name, "Trellis2_PBR")
        self.assertTrue(material.doubleSided)
        self.assertIsNotNone(material.baseColorTexture)
        self.assertIsNotNone(material.normalTexture)
        self.assertIsNotNone(material.metallicRoughnessTexture)
        triangles = np.asarray(loaded.vertices)[np.asarray(loaded.faces)]
        exported_cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0],
        )
        self.assertTrue(np.all(exported_cross[:, 2] >= 0))

    def test_shape_progress_and_final_preview_use_comfy_websocket_format(self):
        card = _shape_progress_card(
            torch.zeros((1, 16, 16, 3)), "[flow] 7/12", 7, 12,
        )
        self.assertEqual(card.size, (512, 512))
        preview_format, final_image, size_limit = _shape_preview_tuple(
            torch.zeros((1, 32, 32, 3)),
        )
        self.assertEqual(preview_format, "PNG")
        self.assertEqual(final_image.size, (32, 32))
        self.assertIsNone(size_limit)

    def test_dense_shape_node_streams_previews_and_skips_slow_smoothing(self):
        updates = []

        class FakeProgressBar:
            def __init__(self, _total):
                pass

            def update_absolute(self, value, total=None, preview=None):
                updates.append((value, total, preview))

        mesh = types.SimpleNamespace(num_vertices=50_001, num_faces=100_001)

        native_kwargs = {}

        def run_native_shape(**kwargs):
            native_kwargs.update(kwargs)
            kwargs["progress_callback"](3, 12, "[flow] 3/12")
            return torch.zeros((1, 1, 32)), mesh, torch.zeros((1, 16, 16, 3))

        native_module = types.SimpleNamespace(run_native_shape_geometry=run_native_shape)
        comfy_utils = types.ModuleType("comfy.utils")
        comfy_utils.ProgressBar = FakeProgressBar
        comfy_module = types.ModuleType("comfy")
        comfy_module.utils = comfy_utils
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("nodes._runtime_module", return_value=native_module) as runtime_module,
            patch.dict(sys.modules, {
                "comfy": comfy_module,
                "comfy.utils": comfy_utils,
                "folder_paths": types.SimpleNamespace(get_temp_directory=lambda: directory),
            }),
        ):
            output = Trellis2ShapeGeneration().generate(
                torch.zeros((1, 16, 16, 3)), smooth_mesh=True, streaming_preview=True,
            )

        runtime_module.assert_called_once_with("native_backend")
        self.assertEqual(len(updates), 2)
        self.assertTrue(all(update[2][0] == "PNG" for update in updates))
        self.assertIs(native_kwargs["generate_texture"], True)
        self.assertEqual(output["result"], (mesh,))

    def test_aero_support_asset_falls_back_to_local_node_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_global_root = Path(directory) / "global"
            local_asset = Path(directory) / "local" / "Vision" / "dino.safetensors"
            local_asset.parent.mkdir(parents=True)
            local_asset.write_bytes(b"x" * 1024)
            with patch("trellis2_gguf.aero_native_adapter.LOCAL_MODELS_ROOT", local_asset.parents[1]):
                resolved = _resolve_aero_asset(
                    missing_global_root, "Vision/dino.safetensors", "DINOv3",
                )
        self.assertEqual(resolved, local_asset)

    def test_1024_native_profile_includes_low_and_high_resolution_flows(self):
        self.assertEqual(
            _required_flow_outputs(1024),
            {
                "ss_flow.gguf",
                "shape_flow_512.gguf",
                "shape_flow_1024.gguf",
                "tex_flow_512.gguf",
                "tex_flow_1024.gguf",
            },
        )

    def test_native_front_photo_atlas_preserves_source_detail(self):
        import trimesh
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            glb_path = directory / "mesh.glb"
            cutout_path = directory / "cutout.png"
            vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
            faces = np.array([[0, 1, 2]], np.int64)
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            native_base = Image.fromarray(np.full((8, 8, 4), [20, 40, 200, 255], np.uint8))
            native_mr = Image.fromarray(np.full((8, 8, 4), [0, 180, 0, 255], np.uint8))
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=np.array([[0, 0], [1, 0], [.5, 1]], np.float32),
                material=trimesh.visual.material.PBRMaterial(
                    baseColorTexture=native_base,
                    metallicRoughnessTexture=native_mr,
                ),
            )
            glb_path.write_bytes(mesh.export(file_type="glb"))
            cutout = np.zeros((8, 8, 3), np.uint8)
            cutout[1:7, 2:6] = [220, 80, 50]
            cutout[3, 3] = [10, 240, 20]
            Image.fromarray(cutout).save(cutout_path)

            report = apply_front_photo_texture(glb_path, cutout_path)
            output = next(iter(trimesh.load(glb_path, force="scene").geometry.values()))
            atlas = np.asarray(output.visual.material.baseColorTexture)

        self.assertEqual(report["photo_matched_faces"], 1)
        self.assertEqual(report["generated_faces"], 0)
        self.assertEqual(atlas.shape[:2], (8, 16))
        self.assertGreater(int(atlas[:, 8:, 1].max()), 200)
        np.testing.assert_array_equal(atlas[4, 2, :3], [20, 40, 200])

    def test_shipped_modular_workflow_routes_to_native_production(self):
        modular_path = Path(__file__).parents[1] / "workflows" / "trellis2_modular_pipeline.json"
        modular = json.loads(modular_path.read_text(encoding="utf-8"))
        modular_nodes = {node["type"] for node in modular["nodes"]}
        self.assertIn("Trellis2ShapeGeneration", modular_nodes)
        self.assertIn("Trellis2TextureProjector", modular_nodes)
        self.assertIn("Trellis2GLBExport", modular_nodes)
        self.assertIn("Preview3D", modular_nodes)

        native_path = Path(__file__).parents[1] / "workflows" / "trellis2_native_production_rtx3050.json"
        native = json.loads(native_path.read_text(encoding="utf-8"))
        native_nodes = {node["type"] for node in native["nodes"]}
        self.assertIn("Trellis2NativeProductionV2", native_nodes)
        self.assertIn("Preview3D", native_nodes)

    def test_production_preflight_rejects_diagnostic_compat_runtime(self):
        report = validate_bundle(
            {"metadata": {"runtime": "gguf_compat"}},
            verify_decoder_weights=False,
        )
        self.assertFalse(report["ok"])
        runtime_check = next(item for item in report["checks"] if item["name"] == "runtime_mode")
        self.assertFalse(runtime_check["ok"])

    def test_texture_projection_fits_mesh_to_foreground_bounds(self):
        vertices = np.array([
            [-0.2, -0.5, 0.0], [0.2, -0.5, 0.0], [0.0, 0.5, 0.0],
        ], dtype=np.float32)
        mesh = Trellis2Mesh(
            vertices,
            np.array([[0, 1, 2]], dtype=np.int32),
            vertex_normals=np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
            vertex_colors=np.zeros((3, 3), dtype=np.float32),
            uv_coords=np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32),
        )
        image = np.zeros((100, 100, 3), dtype=np.float32)
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[10:90, 20:80] = 1.0
        # Bbox-fitted centroid: x=49, y=62. The old fixed [-1,1]
        # projection sampled y=57 and missed this source detail.
        image[62, 49] = [1.0, 0.0, 0.0]

        _, base, _, _ = project_image_to_mesh_texture(
            mesh,
            image,
            mask=mask,
            atlas_size=32,
            projection_blend=1.0,
            sharpness_boost=0.0,
            generate_normal_map=False,
            ambient_occlusion=False,
            edge_dilation=0,
        )

        self.assertGreater(float(base[..., 0].max()), 0.9)
        self.assertLess(float(base[..., 1].max()), 0.1)

    def test_dense_shape_projection_refuses_to_duplicate_front_on_rear(self):
        vertices = np.array([
            [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1],
        ], dtype=np.float32)
        base_faces = np.array([
            [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
        ], dtype=np.int32)
        faces = np.tile(base_faces, (25_001, 1))
        mesh = Trellis2Mesh(vertices.copy(), faces.copy())
        image = np.zeros((32, 32, 3), dtype=np.float32)
        image[4:28, 8:24] = [0.8, 0.2, 0.1]
        mask = np.zeros((32, 32), dtype=np.float32)
        mask[4:28, 8:24] = 1.0

        with self.assertRaisesRegex(RuntimeError, "generate_native_texture"):
            project_image_to_mesh_texture(
                mesh, image, mask=mask, atlas_size=64, sharpness_boost=0.0,
            )

    def test_native_pbr_atlas_preserves_distinct_front_and_rear_regions(self):
        vertices = np.array([
            [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
            [-1, -1, 1], [1, -1, 1], [-1, 1, 1],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        uv = np.array([
            [0.1, 0.1], [0.4, 0.1], [0.1, 0.9],
            [0.6, 0.1], [0.9, 0.1], [0.6, 0.9],
        ], dtype=np.float32)
        native = np.zeros((16, 16, 4), dtype=np.uint8)
        native[:, :8] = [255, 0, 0, 255]
        native[:, 8:] = [0, 0, 255, 255]
        mesh = Trellis2Mesh(vertices, faces, uv_coords=uv, texture_map=native)

        textured, base, normal, mr = project_image_to_mesh_texture(
            mesh,
            np.full((16, 16, 3), [0.0, 1.0, 0.0], dtype=np.float32),
            atlas_size=16,
            sharpness_boost=0.0,
            enhance_face_detail=False,
        )

        np.testing.assert_array_equal(textured.vertices, vertices)
        np.testing.assert_array_equal(textured.faces, faces)
        np.testing.assert_array_equal(textured.uv_coords, uv)
        np.testing.assert_allclose(base[:, :8, :3], np.broadcast_to([1.0, 0.0, 0.0], (16, 8, 3)))
        np.testing.assert_allclose(base[:, 8:, :3], np.broadcast_to([0.0, 0.0, 1.0], (16, 8, 3)))
        self.assertEqual(textured.runtime_metadata["texture_projection"], "native_generated_pbr")
        self.assertEqual(normal.shape, (16, 16, 3))
        self.assertEqual(mr.shape, (16, 16, 3))

    def test_face_detail_bake_changes_only_visible_face_uv_island(self):
        vertices = np.array([
            [-1, -1, 0], [0, -1, 0], [-1, 1, 0],
            [0, -1, -1], [1, -1, -1], [1, 1, -1],
        ], np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
        uv = np.array([
            [.05, .05], [.45, .05], [.05, .95],
            [.55, .05], [.95, .05], [.95, .95],
        ], np.float32)
        native = np.zeros((32, 32, 4), np.uint8)
        native[:, :16] = [255, 0, 0, 255]
        native[:, 16:] = [0, 0, 255, 255]
        mesh = Trellis2Mesh(vertices.copy(), faces.copy(), uv_coords=uv, texture_map=native)
        hit_y, hit_x = np.mgrid[20:30, 20:30]
        hit_y, hit_x = hit_y.ravel(), hit_x.ravel()
        locations = np.repeat(vertices[:3].mean(axis=0, keepdims=True), len(hit_y), axis=0)
        image = np.zeros((64, 64, 3), np.float32)
        image[..., 1] = 1.0

        with (
            patch("trellis2_gguf.human_quality.ensure_mediapipe_assets", return_value={}),
            patch(
                "trellis2_gguf.human_quality.extract_human_landmarks",
                return_value={"face_bbox": (.2, .2, .8, .8)},
            ),
            patch(
                "trellis2_gguf.human_quality._ray_hits",
                return_value=(hit_y, hit_x, np.zeros(len(hit_y), np.int64), locations),
            ),
        ):
            refined, base, _, _ = project_image_to_mesh_texture(
                mesh, image, mask=np.ones((64, 64), np.float32), atlas_size=32,
                projection_blend=1.0, sharpness_boost=0.0,
            )

        np.testing.assert_array_equal(refined.vertices, vertices)
        np.testing.assert_array_equal(refined.faces, faces)
        np.testing.assert_array_equal(refined.uv_coords, uv)
        np.testing.assert_allclose(
            base[:, 16:, :3], np.broadcast_to([0.0, 0.0, 1.0], (32, 16, 3)), atol=0.0,
        )
        self.assertGreater(float(base[:, :16, 1].max()), 0.5)
        self.assertEqual(refined.runtime_metadata["face_detail_projection"], "first_hit_mediapipe")
        self.assertTrue(refined.runtime_metadata["rear_texture_preserved"])

    def test_texture_projection_restores_geometry_corrupted_by_uv_unwrap(self):
        vertices = np.array([
            [-0.2, -0.5, 0.0], [0.2, -0.5, 0.0], [0.0, 0.5, 0.0],
        ], dtype=np.float32)
        mesh = Trellis2Mesh(
            vertices.copy(),
            np.array([[0, 1, 2]], dtype=np.int32),
            vertex_normals=np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
            vertex_colors=np.ones((3, 3), dtype=np.float32),
            uv_coords=np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32),
        )

        def corrupt_during_unwrap(value):
            value.vertices[1, 0] = np.nan
            return value

        with patch("trellis2_gguf.mesh_utils.unwrap_uv", side_effect=corrupt_during_unwrap):
            repaired, base, _, _ = project_image_to_mesh_texture(
                mesh,
                np.full((16, 16, 3), 0.5, dtype=np.float32),
                mask=np.ones((16, 16), dtype=np.float32),
                atlas_size=16,
                sharpness_boost=0.0,
                generate_normal_map=False,
                ambient_occlusion=False,
                edge_dilation=0,
            )

        np.testing.assert_allclose(repaired.vertices, vertices)
        self.assertTrue(np.isfinite(base).all())

    def test_texture_rasterizer_uses_export_uv_vertical_orientation(self):
        mesh = Trellis2Mesh(
            np.array([[-1, -1, 0], [1, -1, 0], [-1, 1, 0]], np.float32),
            np.array([[0, 1, 2]], np.int32),
            vertex_normals=np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
            vertex_colors=np.ones((3, 3), np.float32),
            uv_coords=np.array([[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]], np.float32),
        )
        _, base, _, _ = project_image_to_mesh_texture(
            mesh,
            np.ones((8, 8, 3), np.float32),
            mask=np.ones((8, 8), np.float32),
            atlas_size=32,
            sharpness_boost=0.0,
            generate_normal_map=False,
            ambient_occlusion=False,
            edge_dilation=0,
        )
        self.assertGreater(float(base[26, 4, 3]), 0.9)
        self.assertEqual(float(base[4, 4, 3]), 0.0)

    def test_mesh_smoothing_disables_signed_volume_constraint(self):
        calls = []

        class FakeTrimesh:
            def __init__(self, vertices, faces, vertex_normals=None):
                self.vertices = np.asarray(vertices, dtype=np.float32)
                self.faces = np.asarray(faces, dtype=np.int32)
                self.vertex_normals = vertex_normals

            def fix_normals(self):
                if self.vertex_normals is None:
                    self.vertex_normals = np.zeros_like(self.vertices)

        def filter_laplacian(mesh, **kwargs):
            calls.append(kwargs)
            # Reproduce trimesh's failure mode if the unsafe default is used.
            if kwargs.get("volume_constraint", True):
                mesh.vertices[:] = np.nan

        fake_trimesh = types.SimpleNamespace(
            Trimesh=FakeTrimesh,
            repair=types.SimpleNamespace(
                fill_holes=lambda _mesh: None,
                fix_normals=lambda mesh: mesh.fix_normals(),
            ),
            smoothing=types.SimpleNamespace(filter_laplacian=filter_laplacian),
        )
        mesh = Trellis2Mesh(
            np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32),
            np.array([[0, 1, 2]], np.int32),
        )

        with patch.dict(sys.modules, {"trimesh": fake_trimesh}):
            smoothed = post_process_mesh(mesh, smooth_iterations=2)

        self.assertEqual(calls, [{"iterations": 2, "volume_constraint": False}])
        self.assertTrue(np.isfinite(smoothed.vertices).all())

    def test_texture_projection_rejects_nonfinite_mesh_with_clear_error(self):
        mesh = Trellis2Mesh(
            np.array([[np.nan, 0, 0], [1, -1, 0], [0, 1, 0]], np.float32),
            np.array([[0, 1, 2]], np.int32),
        )
        with self.assertRaisesRegex(FloatingPointError, "invalid mesh geometry"):
            project_image_to_mesh_texture(mesh, np.zeros((4, 4, 3), np.float32))

    def test_stage1_applies_sparse_token_budget_before_topology_is_finalized(self):
        """A missing Stage-1 budget must not surface later as a Stage-2 refusal."""
        budget = 8
        occupancy = torch.linspace(0.6, 1.0, 32 ** 3).reshape(1, 32, 32, 32)

        class FakeFlow(torch.nn.Module):
            in_channels = 1

        class FakeSampler:
            last_numerical_recovery = False

            def sample(self, **_kwargs):
                return torch.zeros(1, 16 ** 3, 1)

        class FakeDecoder(torch.nn.Module):
            def __init__(self, in_channels):
                super().__init__()
                self.in_channels = in_channels

            def decode_to_occupancy(self, _latents):
                return occupancy

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            flow_path = directory / "stage1.gguf"
            decoder_path = directory / "stage1-decoder.safetensors"
            flow_path.touch()
            decoder_path.touch()
            pipeline = Trellis2Pipeline({
                "assets": {"sparse_structure_flow_model": str(flow_path)},
                "shared_assets": {"structure_decoder": str(decoder_path)},
                "metadata": {
                    "max_sparse_tokens": budget,
                    "sparse_resolution": 32,
                },
            })
            pipeline.sampler = FakeSampler()
            pipeline.vram.choose_device = lambda _size: torch.device("cpu")

            with (
                patch(
                    "trellis2_gguf.pipelines.trellis2_pipeline.create_model_from_gguf",
                    return_value=FakeFlow(),
                ),
                patch(
                    "trellis2_gguf.pipelines.trellis2_pipeline.SparseStructureDecoder",
                    FakeDecoder,
                ),
                patch(
                    "trellis2_gguf.pipelines.trellis2_pipeline.load_decoder_weights",
                    return_value=None,
                ),
            ):
                sparse = pipeline.run_sparse_structure(torch.zeros(1, 1, 1))

        self.assertEqual(len(sparse.coords), budget)
        self.assertEqual(sparse.metadata["candidate_count"], 32 ** 3)
        self.assertEqual(sparse.metadata["selected_count"], budget)
        self.assertEqual(sparse.metadata["selection"], "top_confidence_budget")
        self.assertTrue(sparse.metadata["coordinates_preserved_downstream"])

    def test_sparse_coordinates_survive_transport(self):
        occupancy = torch.zeros(1, 4, 4, 4)
        occupancy[0, 1, 2, 3] = 0.9
        occupancy[0, 3, 1, 0] = 0.8
        sparse = occupancy_to_sparse(occupancy)
        replaced = sparse.replace(torch.randn(len(sparse.coords), 32))
        self.assertTrue(torch.equal(replaced.coords, sparse.coords))
        self.assertEqual(replaced.feats.shape, (2, 32))

    def test_sparse_transport_rejects_fake_or_missing_topology(self):
        with self.assertRaises(ValueError):
            SparseLatent(torch.zeros(2, 32), torch.zeros(2, 3, dtype=torch.int32), 32)

    def test_nonfinite_occupancy_cannot_create_topology(self):
        with self.assertRaises(FloatingPointError):
            occupancy_to_sparse(torch.full((1, 4, 4, 4), float("nan")))

    def test_production_sampler_fails_on_nan(self):
        sampler = FlowEulerGuidanceIntervalSampler()
        with self.assertRaises(FloatingPointError):
            sampler.sample(
                lambda x, t, c: torch.full_like(x, float("nan")),
                torch.zeros(1, 4, 2), None, steps=1,
            )

    def test_numerical_recovery_is_debug_only_and_auditable(self):
        sampler = FlowEulerGuidanceIntervalSampler()
        out = sampler.sample(
            lambda x, t, c: torch.full_like(x, float("nan")),
            torch.zeros(1, 4, 2), None, steps=1,
            allow_numerical_recovery=True,
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(sampler.last_numerical_recovery)

    def test_preview_rasterizes_faces_not_only_vertices(self):
        vertices = np.array([
            [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        preview = render_preview(Trellis2Mesh(vertices, faces), (64, 64))
        background = np.array([24, 27, 33], dtype=np.uint8)
        filled = np.any(preview[..., :3] != background, axis=-1).sum()
        self.assertGreater(filled, 1000)

    def test_dense_native_preview_does_not_loop_over_every_face(self):
        vertices = np.array([
            [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1],
        ], dtype=np.float32)
        base_faces = np.array([
            [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
        ], dtype=np.int32)
        faces = np.tile(base_faces, (25_001, 1))
        with patch("cv2.fillConvexPoly", side_effect=AssertionError("slow face loop")):
            preview = render_preview(Trellis2Mesh(vertices, faces), (64, 64))
        self.assertEqual(preview.shape, (64, 64, 4))
        self.assertGreater(int(preview[..., :3].max()), 33)

    def test_material_bake_defines_uv_basecolor_mr_and_no_fake_normal(self):
        vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
        mesh = Trellis2Mesh(vertices, np.array([[0, 1, 2]], np.int32))
        values = np.array([[1, 0, 0, .2, .8, 1]], np.float32)
        baked = bake_material_maps(mesh, values, size=32)
        self.assertEqual(baked.uv_coords.shape, (3, 2))
        self.assertEqual(baked.texture_map.shape, (32, 32, 4))
        self.assertEqual(baked.metallic_roughness_map.shape, (32, 32, 3))
        self.assertIsNone(baked.normal_map)

    def test_native_production_fails_when_runtime_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                validate_native_backend(Path(directory))

    def test_shape_geometry_validates_selected_model_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "Q4_K_M_1024"
            with (
                patch(
                    "trellis2_gguf.aero_native_adapter.prepare_aero_native_models",
                    return_value=models,
                ),
                patch(
                    "trellis2_gguf.native_backend.validate_native_backend",
                    side_effect=RuntimeError("validation boundary"),
                ) as validate,
                self.assertRaisesRegex(RuntimeError, "validation boundary"),
            ):
                run_native_shape_geometry(
                    torch.zeros((1, 8, 8, 3)),
                    resolution=1024,
                    download_missing=False,
                    root=root,
                )

            validate.assert_called_once_with(
                root,
                models_override=models,
                require_birefnet=False,
                resolution=1024,
            )

    def test_shape_geometry_runs_native_texture_flow_and_xatlas_by_default(self):
        commands = []
        fake_mesh = Trellis2Mesh(
            np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.int32),
        )

        class FakeProcess:
            stdout = ()

            def wait(self):
                return 0

        def fake_popen(command, **_kwargs):
            commands.append(command)
            Path(command[2]).write_bytes(b"g" * 2048)
            return FakeProcess()

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "trellis2_gguf.aero_native_adapter.prepare_aero_native_models",
                    return_value=Path(directory) / "models",
                ),
                patch(
                    "trellis2_gguf.native_backend.validate_native_backend",
                    return_value=(Path(directory) / "trellis-cli", Path(directory) / "models"),
                ),
                patch("trellis2_gguf.native_backend.subprocess.Popen", side_effect=fake_popen),
                patch("trellis2_gguf.mesh_utils.load_trellis2_mesh_from_glb", return_value=fake_mesh),
                patch("trellis2_gguf.native_backend._native_preview", return_value=torch.zeros((1, 8, 8, 3))),
            ):
                _, loaded, _ = run_native_shape_geometry(
                    torch.zeros((1, 8, 8, 3)), download_missing=False, root=directory,
                )

        self.assertIs(loaded, fake_mesh)
        self.assertEqual(len(commands), 1)
        self.assertIn("--xatlas", commands[0])
        self.assertIn("--webp", commands[0])
        self.assertNotIn("--no-texture", commands[0])
        self.assertNotIn("--box-uv", commands[0])

    def test_aero_flow_adapter_maps_names_and_audits_zero_repair(self):
        import gguf
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source.gguf"
            repaired = directory / "repaired.gguf"
            repair_source = directory / "repair.safetensors"

            writer = gguf.GGUFWriter(str(source), "trellis2-test")
            writer.add_tensor("img_in.bias", np.zeros(4, dtype=np.float32))
            writer.add_tensor("blocks.0.weight", np.ones((2, 2), dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            save_file({
                "input_layer.bias": torch.tensor([1.0, 2.0, 3.0, 4.0]),
                "input_layer.bias_scale": torch.tensor(0.5),
            }, str(repair_source))

            _rewrite_flow_gguf(source, repaired, repair_fp8=repair_source)
            reader = gguf.GGUFReader(str(repaired))
            tensors = {tensor.name: np.asarray(tensor.data) for tensor in reader.tensors}
            self.assertNotIn("img_in.bias", tensors)
            np.testing.assert_allclose(
                tensors["input_layer.bias"].reshape(-1), [0.5, 1.0, 1.5, 2.0]
            )
            self.assertEqual(
                int(reader.fields["trellis.repaired_zero_tensors"].contents()), 1
            )


if __name__ == "__main__":
    unittest.main()
