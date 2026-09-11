import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from trellis2_gguf.human_quality import (
    CandidateScore,
    boundary_fscore,
    ensure_mediapipe_assets,
    foreground_mask,
    human_quality_seeds,
    render_aligned_silhouette,
    delight_base_color,
    run_human_max_quality,
    score_candidate,
    select_best_candidate,
    visibility_bake_glb,
    width_profile_score,
)


def textured_test_mesh(path: Path, front_and_back: bool = False) -> None:
    import trimesh

    vertices = np.array([[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]], np.float32)
    faces = np.array([[0, 1, 2]], np.int64)
    uv = np.array([[0.05, 0.05], [0.45, 0.05], [0.25, 0.45]], np.float32)
    if front_and_back:
        vertices = np.concatenate((vertices, vertices - [0, 0, 1]), axis=0)
        faces = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
        uv = np.concatenate((uv, np.array([[0.55, 0.55], [0.95, 0.55], [0.75, 0.95]], np.float32)))
    base = np.full((32, 32, 4), [30, 60, 180, 255], np.uint8)
    mr = np.full((32, 32, 4), [0, 210, 120, 255], np.uint8)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(base),
            metallicRoughnessTexture=Image.fromarray(mr),
        ),
    )
    path.write_bytes(mesh.export(file_type="glb"))


class HumanQualityTests(unittest.TestCase):
    def test_delighting_flattens_broad_shading_but_keeps_local_detail(self):
        height, width = 96, 64
        illumination = np.linspace(0.45, 1.0, height, dtype=np.float32)[:, None, None]
        image = np.ones((height, width, 3), np.float32) * np.array([0.72, 0.50, 0.40])
        image *= illumination
        image[46:50, 30:34] *= 0.2
        mask = np.ones((height, width), bool)

        corrected = delight_base_color(image, mask)
        before_gradient = float(image[-10:].mean() - image[:10].mean())
        after_gradient = float(corrected[-10:].mean() - corrected[:10].mean())

        self.assertLess(abs(after_gradient), abs(before_gradient) * 0.45)
        self.assertLess(float(corrected[47:49, 31:33].mean()), float(corrected[40:44, 31:33].mean()) * 0.5)

    def test_opaque_rgba_cutout_uses_rgb_background(self):
        image = np.zeros((32, 32, 4), np.uint8)
        image[..., 3] = 255
        image[8:24, 12:20, :3] = 120
        mask = foreground_mask(image)
        self.assertEqual(int(mask.sum()), 128)

    def test_node_and_workflow_contract(self):
        import nodes

        self.assertIn("Trellis2HumanMaxQuality", nodes.NODE_CLASS_MAPPINGS)
        inputs = nodes.Trellis2HumanMaxQuality.INPUT_TYPES()["optional"]
        self.assertEqual(inputs["candidate_count"][1]["default"], 4)
        self.assertEqual(inputs["geometry_resolution"][1]["default"], 1024)
        workflow_path = Path(__file__).parents[1] / "workflows" / "trellis2_human_max_quality_rtx3050.json"
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        types = {item["type"] for item in workflow["nodes"]}
        self.assertIn("Trellis2HumanMaxQuality", types)
        self.assertIn("Preview3D", types)

    def test_seed_schedule_is_deterministic_and_validated(self):
        self.assertEqual(human_quality_seeds(42, 4), (42, 1051, 2069, 4135))
        self.assertEqual(human_quality_seeds(2**32 - 10, 2)[1], 999)
        with self.assertRaises(ValueError):
            human_quality_seeds(42, 0)

    def test_asset_manager_validates_pinned_checksum(self):
        payload = b"pinned-mediapipe-fixture"
        digest = hashlib.sha256(payload).hexdigest()
        manifest = {"fixture.task": {"url": "https://invalid.test/model", "sha256": digest}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.task"
            path.write_bytes(payload)
            with patch("trellis2_gguf.human_quality.MEDIAPIPE_ASSETS", manifest):
                resolved = ensure_mediapipe_assets(directory, download_missing=False)
            self.assertEqual(resolved["fixture.task"], path)
            path.write_bytes(b"corrupt")
            with (
                patch("trellis2_gguf.human_quality.MEDIAPIPE_ASSETS", manifest),
                self.assertRaisesRegex(RuntimeError, "checksum mismatch"),
            ):
                ensure_mediapipe_assets(directory, download_missing=False)

    def test_alignment_preserves_width_and_scores_best_candidate(self):
        import trimesh

        reference = np.zeros((128, 128), bool)
        reference[10:118, 44:84] = True
        matching = trimesh.Trimesh(
            vertices=np.array([[-0.4, -1, 0], [0.4, -1, 0], [0.4, 1, 0], [-0.4, 1, 0]]),
            faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False,
        )
        wide = matching.copy()
        wide.vertices[:, 0] *= 2.0
        matching_mask = render_aligned_silhouette(matching, reference)
        wide_mask = render_aligned_silhouette(wide, reference)
        self.assertGreater(width_profile_score(reference, matching_mask), width_profile_score(reference, wide_mask))
        self.assertGreater(boundary_fscore(reference, matching_mask), boundary_fscore(reference, wide_mask))
        scores = [
            CandidateScore(1, .8, .8, .8, 1, .82, 4, 2),
            CandidateScore(2, .9, .9, .9, 1, .91, 4, 2),
        ]
        self.assertEqual(select_best_candidate(scores).seed, 2)

    def test_candidate_score_rejects_nonfinite_geometry(self):
        import trimesh

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.ply"
            # PLY cannot faithfully store NaN through trimesh export, so patch
            # the loader-facing helper with an invalid in-memory mesh.
            bad = trimesh.Trimesh(
                vertices=np.array([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]]),
                faces=np.array([[0, 1, 2]]), process=False,
            )
            with patch("trellis2_gguf.human_quality._load_single_mesh", return_value=bad):
                with self.assertRaises(Exception):
                    score_candidate(path, np.ones((16, 16), bool))

    def test_visibility_bake_updates_front_only_and_preserves_topology(self):
        import trimesh

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source.glb"
            output = directory / "output.glb"
            cutout = directory / "cutout.png"
            textured_test_mesh(source, front_and_back=True)
            rgba = np.full((64, 64, 4), [210, 80, 45, 255], np.uint8)
            Image.fromarray(rgba).save(cutout)
            before = next(iter(trimesh.load(source, force="scene").geometry.values()))
            before_vertices = np.asarray(before.vertices).copy()
            before_faces = np.asarray(before.faces).copy()
            before_base = np.asarray(before.visual.material.baseColorTexture).copy()
            before_mr = np.asarray(before.visual.material.metallicRoughnessTexture).copy()

            report, preview = visibility_bake_glb(source, output, cutout)
            after = next(iter(trimesh.load(output, force="scene").geometry.values()))
            after_base = np.asarray(after.visual.material.baseColorTexture)
            after_mr = np.asarray(after.visual.material.metallicRoughnessTexture)

            np.testing.assert_allclose(after.vertices, before_vertices)
            np.testing.assert_array_equal(after.faces, before_faces)
            # Front UV region is modified by red source detail.
            self.assertGreater(int(after_base[16:, :16, 0].max()), int(before_base[16:, :16, 0].max()))
            # Back UV region remains byte-identical.
            np.testing.assert_array_equal(after_base[:14, 18:, :], before_base[:14, 18:, :])
            np.testing.assert_array_equal(after_mr[:14, 18:, :], before_mr[:14, 18:, :])
            self.assertTrue(report["topology_preserved"])
            self.assertTrue(report["metallic_roughness_unobserved_preserved"])
            self.assertGreater(preview[..., 0].max(), 24)

    def test_orchestration_textures_only_winning_seed(self):
        import shutil

        commands = []
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            executable = directory / "trellis-cli"
            executable.touch()
            models = directory / "models"
            models.mkdir()
            pose = np.zeros((33, 3), np.float32)
            pose[:, 2] = 1.0

            def fake_run(command, _env):
                commands.append(command)
                output = Path(command[2])
                if "--bg-only" in command:
                    cutout = output.with_name(output.stem + "_cutout.png")
                    Image.fromarray(np.full((64, 64, 4), [180, 100, 70, 255], np.uint8)).save(cutout)
                else:
                    textured_test_mesh(output)
                return 1.0, []

            def fake_score(path, _mask, _pose=None, seed=0, seconds=0):
                value = {42: .4, 1051: .5, 2069: .9, 4135: .6}[int(seed)]
                return CandidateScore(seed, value, value, value, 1.0, value, 3, 1, seconds, str(path))

            def fake_bake(source, destination, _cutout, _face):
                shutil.copyfile(source, destination)
                return {
                    "topology_preserved": True,
                    "glb_bytes": destination.stat().st_size,
                    "face_metric_available": True,
                    "face_native_ssim": 0.4,
                    "face_refined_ssim": 0.8,
                    "face_ssim_gap_reduction": 2.0 / 3.0,
                    "face_edge_similarity": 0.9,
                }, np.zeros((16, 16, 3), np.uint8)

            with (
                patch("trellis2_gguf.aero_native_adapter.prepare_aero_native_models", return_value=models),
                patch("trellis2_gguf.native_backend.validate_native_backend", return_value=(executable, models)),
                patch("trellis2_gguf.human_quality.ensure_mediapipe_assets", return_value={}),
                patch("trellis2_gguf.human_quality.extract_human_landmarks", return_value={"pose": pose, "face_bbox": (0, 0, 1, 1)}),
                patch("trellis2_gguf.human_quality._run_command", side_effect=fake_run),
                patch("trellis2_gguf.human_quality.score_candidate", side_effect=fake_score),
                patch("trellis2_gguf.human_quality.visibility_bake_glb", side_effect=fake_bake),
            ):
                path, preview, report_text = run_human_max_quality(
                    torch.zeros((1, 64, 64, 3)), directory, candidate_count=4,
                    root=directory, download_aux_models=False,
                )

            geometry_commands = [command for command in commands if "--no-texture" in command]
            texture_commands = [
                command for command in commands
                if "--bg-only" not in command and "--no-texture" not in command
            ]
            self.assertEqual(len(geometry_commands), 4)
            self.assertEqual(len(texture_commands), 1)
            self.assertEqual(texture_commands[0][texture_commands[0].index("--seed") + 1], "2069")
            self.assertTrue(Path(path).is_file())
            self.assertEqual(tuple(preview.shape), (1, 16, 16, 3))
            report = json.loads(report_text)
            self.assertEqual(report["winner_seed"], 2069)
            self.assertFalse(report["production_approved"])
            self.assertFalse(report["human_parametric_geometry"])
            self.assertFalse(report["perceptual_render_gate_available"])


if __name__ == "__main__":
    unittest.main()
