"""Tests for the cross-dataset model-input resolution policy.

The suite verifies resolved configs, integer-center camera/query scaling,
VGGT-Omega's pixel budget, and Harmony4D's square runtime conversion.
"""

import gzip
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.reconstruction_conditioned import MODEL_NAMES
from tapvidmv.predictors.reconstruction_conditioned import _load_model_config
from tapvidmv.predictors.reconstruction_sources.vggt_omega import _preprocess_images
from tapvidmv.tapvidmv_baselines.any4d.wrapper import Any4DPredictor
from tapvidmv.tapvidmv_baselines.mvtap.runner import MVTAP_CONFIG_PATH
from tapvidmv.tapvidmv_baselines.mvtap.wrapper import _set_model_resolution
from tapvidmv.tapvidmv_baselines.mvtracker.models.evaluation_predictor_3dpt import EvaluationPredictor
from tapvidmv.tapvidmv_baselines.spatialtrackerv2.wrapper import SpatialTrackerV2Predictor
from tapvidmv.tapvidmv_baselines.vdpm.runner import load_config as load_vdpm_config
from tapvidmv.utils import fixed_input_hw, resolution_hw


class _RecordingModel(torch.nn.Module):
    """Capture adapter inputs while returning shape-compatible dummy tracks."""

    def __init__(self):
        """Create one parameter so the adapter can infer a model device."""
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.inputs = None

    def forward(self, rgbs, *, query_points, intrs, query_points_xy, **kwargs):
        """Record resized tensors and return deterministic dummy outputs."""
        self.inputs = (rgbs.shape, intrs.detach().clone(), query_points_xy.detach().clone())
        batch, _views, frames = rgbs.shape[:3]
        tracks = query_points.shape[1]
        return {
            "traj_e": torch.zeros(batch, frames, tracks, 3),
            "vis_e": torch.ones(batch, frames, tracks),
        }


class InputResolutionTests(unittest.TestCase):
    """Validate fixed, square, and method-native input policies."""
    def test_reconstruction_conditioned_configs(self):
        expected_exceptions = {
            "copycat": None,
            "delta": None,
            "st4rtrack": None,
        }
        for model_name in MODEL_NAMES:
            config = _load_model_config(model_name)
            expected = expected_exceptions.get(model_name, None)
            actual = config.evaluation.interp_shape
            self.assertEqual(None if actual is None else list(actual), expected, model_name)
            self.assertNotIn("interp_shape_by_data_source", config.evaluation)

    def test_standalone_policies_are_dataset_independent(self):
        spatialtrackerv2 = SpatialTrackerV2Predictor()
        self.assertEqual(spatialtrackerv2.input_hw, (392, 518))
        self.assertEqual(int(load_vdpm_config().preprocess.target_size), 518)
        self.assertEqual(Any4DPredictor().resolution_set, 518)

    def test_mvtap_uses_benchmark_resolution(self):
        # Load the raw config so the resolution policy is testable without the
        # MV-TAP checkout/checkpoint that load_config() validates.
        cfg = OmegaConf.load(MVTAP_CONFIG_PATH)
        with self.assertRaises(TypeError):
            _set_model_resolution(cfg)
        loader_hw = resolution_hw((640, 470), 512)
        _set_model_resolution(cfg, [loader_hw, loader_hw])
        self.assertEqual(
            (cfg.model.model_resolution_H, cfg.model.model_resolution_W),
            loader_hw,
        )
        _set_model_resolution(cfg, [(512, 512)])
        self.assertEqual(
            (cfg.model.model_resolution_H, cfg.model.model_resolution_W),
            (512, 512),
        )

    def test_vggt_omega_uses_balanced_pixel_budget(self):
        expected_sizes = {
            (720, 1280): (384, 688),
            (1280, 1920): (416, 624),
            (640, 470): (592, 432),
            (512, 512): (512, 512),
        }
        for source_hw, expected_hw in expected_sizes.items():
            images = torch.zeros((1, *source_hw, 3), dtype=torch.float32)
            self.assertEqual(tuple(_preprocess_images(images).shape[1:3]), expected_hw)

    def test_fixed_resize_transposes_target_shape_for_portrait_inputs(self):
        model = _RecordingModel()
        predictor = EvaluationPredictor(model, interp_shape=(512, 512), grid_size=0)
        height, width = 640, 470
        intrinsics = torch.tensor(
            [[[[[400.0, 0.0, 200.0], [0.0, 410.0, 300.0], [0.0, 0.0, 1.0]]]]]
        )
        predictor(
            rgbs=torch.zeros(1, 1, 1, 3, height, width),
            depths=torch.ones(1, 1, 1, 1, height, width),
            query_points_3d=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]),
            intrs=intrinsics,
            extrs=torch.eye(4)[None, None, None, :3],
            query_points_view=torch.zeros(1, 1, dtype=torch.long),
            query_points_xy=torch.tensor([[[100.0, 200.0]]]),
        )
        shape, resized_intrinsics, resized_query = model.inputs
        target_hw = (512, 512)
        self.assertEqual(shape[-2:], target_hw)
        scale_x = (target_hw[1] - 1) / (width - 1)
        scale_y = (target_hw[0] - 1) / (height - 1)
        torch.testing.assert_close(resized_query, torch.tensor([[[100.0 * scale_x, 200.0 * scale_y]]]))
        torch.testing.assert_close(resized_intrinsics[..., 0, :], intrinsics[..., 0, :] * scale_x)
        torch.testing.assert_close(resized_intrinsics[..., 1, :], intrinsics[..., 1, :] * scale_y)

    def test_fixed_resize_preserves_square_inputs(self):
        with self.assertRaises(TypeError):
            fixed_input_hw((512, 512))
        self.assertEqual(
            resolution_hw((512, 512), 512),
            (512, 512),
        )
        self.assertEqual(fixed_input_hw((512, 512), (512, 512)), (512, 512))
        self.assertEqual(fixed_input_hw((512, 512), (392, 518)), (518, 518))

    def test_harmony_center_crop_preserves_ego_and_crops_exo_sides(self):
        import numpy as np
        from tapvidmv.dataloading import _center_square_crop_view
        images = np.zeros((2, 2160, 3840, 3), dtype=np.uint8)
        intrinsics = np.array([1000.0, 1000.0, 1920.0, 1080.0], dtype=np.float32)
        queries = np.array([[900.0, 10.0, 0.0, 0.0]], dtype=np.float32)
        cropped, _, _, shifted, left = _center_square_crop_view(
            images, None, None, intrinsics, queries, np.array([0]), 0)
        self.assertEqual(left, 840)
        self.assertEqual(cropped.shape[1:3], (2160, 2160))
        self.assertAlmostEqual(float(shifted[2]), 1920.0 - 840.0)
        self.assertAlmostEqual(float(queries[0, 0]), 60.0)

    def test_harmony_loader_resizes_square_raster_and_preserves_query_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence_dir = Path(tmp) / "harmony4d" / "sequence"
            view_dir = sequence_dir / "0"
            view_dir.mkdir(parents=True)
            np.save(sequence_dir / "tracks_xyz.npy", np.array([[[0.0, 0.0, 2.0]]], dtype=np.float32))
            np.save(sequence_dir / "queries_xytv.npy", np.array([[2.0, 2.0, 0.0, 0.0]], dtype=np.float32))
            image = np.zeros((5, 5, 3), dtype=np.uint8)
            encoded = io.BytesIO()
            Image.fromarray(image).save(encoded, format="JPEG")
            frames = np.empty(1, dtype=object)
            frames[0] = np.frombuffer(encoded.getvalue(), dtype=np.uint8)
            np.save(view_dir / "images_jpeg_bytes.npy", frames, allow_pickle=True)
            np.save(view_dir / "intrinsics.npy", np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32))
            np.save(view_dir / "extrinsics_w2c.npy", np.eye(4, dtype=np.float32)[None])
            np.save(view_dir / "visibility.npy", np.ones((1, 1), dtype=bool))
            depth = np.zeros((1, 5, 5), dtype=np.float32)
            depth[0, 2, 2] = 2.0
            with gzip.open(view_dir / "depth.npy.gz", "wb") as stream:
                np.save(stream, depth)

            sequence = dataloading.load_sequence(sequence_dir, require_depth=True)
            view = sequence.views[0]
            self.assertEqual(view.image_hw, (512, 512))
            self.assertEqual(tuple(view.depth.shape), (1, 512, 512))
            np.testing.assert_allclose(view.intrinsics, [255.5, 255.5, 255.5, 255.5])
            np.testing.assert_allclose(sequence.queries_xytv[0, :2], [255.5, 255.5])
            self.assertEqual(float(view.depth[0, 256, 256]), 2.0)


if __name__ == "__main__":
    unittest.main()
