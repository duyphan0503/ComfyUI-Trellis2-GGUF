import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from trellis2_gguf.mesh_utils import Trellis2Mesh, bake_material_maps, render_preview
from trellis2_gguf.aero_native_adapter import _rewrite_flow_gguf
from trellis2_gguf.native_backend import validate_native_backend
from trellis2_gguf.representations import SparseLatent, occupancy_to_sparse
from trellis2_gguf.sampler import FlowEulerGuidanceIntervalSampler
from trellis2_gguf.pipelines.trellis2_pipeline import Trellis2Pipeline


class ProductionGateTests(unittest.TestCase):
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
