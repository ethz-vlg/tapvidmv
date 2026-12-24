"""Contract tests for the shared feed-forward reconstruction-source engine.

The real models (VGGT, Pi3, Pi3X) are replaced by a fake runner that emits
exactly known geometry at a smaller model raster, so batching order, the
resize back to the sequence raster, intrinsics rescaling, caching, windowed
stitching, and the cached-source dispatch can be checked analytically without
any checkout or checkpoint.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tapvidmv.dataloading import SequenceData, ViewData
from tapvidmv.predictors.reconstruction_sources import load_cached_reconstruction_source
from tapvidmv.predictors.reconstruction_sources import feedforward

HEIGHT, WIDTH = 12, 16
MODEL_HEIGHT, MODEL_WIDTH = 6, 8
INTRINSICS = np.array([20.0, 21.0, 7.5, 5.5], dtype=np.float32)
CENTERS = (
    np.array([0.0, 0.0, 0.0], dtype=np.float32),
    np.array([0.1, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 0.1, 0.0], dtype=np.float32),
)
QUERIES = np.array(
    [
        [7.0, 5.0, 0.0, 0.0],
        [9.0, 6.0, 1.0, 1.0],
        [6.0, 4.0, 2.0, 2.0],
    ],
    dtype=np.float32,
)


def _w2c(center: np.ndarray) -> np.ndarray:
    """World-to-camera transform of an identity-rotation camera at center."""
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, 3] = -center
    return w2c


def _gt_intrinsics3() -> np.ndarray:
    fx, fy, cx, cy = INTRINSICS
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _model_raster_intrinsics() -> np.ndarray:
    """The sequence-raster intrinsics expressed at the fake model raster."""
    scale_x = MODEL_WIDTH / WIDTH
    scale_y = MODEL_HEIGHT / HEIGHT
    fx, fy, cx, cy = INTRINSICS
    return np.array(
        [
            [fx * scale_x, 0.0, (cx + 0.5) * scale_x - 0.5],
            [0.0, fy * scale_y, (cy + 0.5) * scale_y - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _sequence(root: Path, num_frames: int) -> SequenceData:
    """Static plane-at-z=1 scene; each view's images encode its view id."""
    tracks_xyz = np.zeros((num_frames, len(QUERIES), 3), dtype=np.float32)
    tracks_xyz[..., 2] = 1.0
    views = []
    for view_id, center in enumerate(CENTERS):
        view_dir = root / str(view_id)
        view_dir.mkdir(parents=True, exist_ok=True)
        # The engine fingerprints this file's size and mtime for the cache.
        np.save(view_dir / "images_jpeg_bytes.npy", np.zeros(num_frames, dtype=np.uint8))
        images = np.zeros((num_frames, HEIGHT, WIDTH, 3), dtype=np.uint8)
        images[..., 0] = view_id * 10
        views.append(ViewData(
            view_id=view_id,
            images=images,
            intrinsics=INTRINSICS.copy(),
            extrinsics_w2c=np.repeat(_w2c(center)[None], num_frames, axis=0),
            visibility=np.ones((num_frames, len(QUERIES)), dtype=bool),
            depth=None,
            foreground_mask=None,
        ))
    return SequenceData(
        root=root,
        tracks_xyz=tracks_xyz,
        queries_xytv=QUERIES.copy(),
        views=views,
    )


class _FakeRuns:
    """A fake spec whose runner reproduces the ground-truth scene."""

    def __init__(self, **spec_overrides):
        self.forward_calls = 0
        self.model_loads = 0
        self.spec = feedforward.FeedForwardSpec(
            name="fake_source",
            all_frames_impl="fake_all_timesteps_v1",
            windowed_impl="fake_windowed_overlap_v1",
            load_model=self._load_model,
            **spec_overrides,
        )

    def _load_model(self) -> feedforward.FeedForwardModelHandle:
        self.model_loads += 1
        return feedforward.FeedForwardModelHandle(
            run_images=self._run_images,
            metadata={"checkpoint_path": "checkpoints/fake.pt"},
            release=lambda: None,
        )

    def _run_images(self, images: np.ndarray) -> dict[str, torch.Tensor]:
        """Emit the scene's true depth and cameras at the small model raster."""
        self.forward_calls += 1
        assert images.shape[1:] == (HEIGHT, WIDTH, 3)
        num_images = images.shape[0]
        view_ids = np.round(images[:, 0, 0, 0] * 255.0 / 10.0).astype(np.int64)
        assert set(view_ids.tolist()) <= set(range(len(CENTERS)))
        depth = torch.ones((num_images, MODEL_HEIGHT, MODEL_WIDTH), dtype=torch.float32)
        intrinsics = torch.from_numpy(
            np.repeat(_model_raster_intrinsics()[None], num_images, axis=0))
        extrinsics = torch.from_numpy(
            np.stack([_w2c(CENTERS[v]) for v in view_ids], axis=0))
        return {"depth": depth, "intrinsics": intrinsics, "extrinsics_w2c": extrinsics}


class FeedForwardEngineTest(unittest.TestCase):

    def _roundtrip(self, num_frames: int, variant: str = "all_timesteps", **spec_overrides):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "synthetic" / "seq"
        sequence = _sequence(root, num_frames)
        cache_root = Path(tmp.name) / "cache"
        runs = _FakeRuns(**spec_overrides)
        source = feedforward.load_feedforward_source(runs.spec, sequence, cache_root, variant)
        return runs, source, cache_root, sequence

    def _check_source(self, source, num_frames: int):
        num_views = len(CENTERS)
        self.assertEqual(source.depths.shape, (num_views, num_frames, HEIGHT, WIDTH))
        self.assertEqual(source.intrinsics.shape, (num_views, num_frames, 3, 3))
        self.assertEqual(source.extrinsics_w2c.shape, (num_views, num_frames, 4, 4))
        np.testing.assert_allclose(source.depths, 1.0, atol=1e-6)
        expected_k = _gt_intrinsics3()
        for view_id, center in enumerate(CENTERS):
            np.testing.assert_allclose(
                source.intrinsics[view_id],
                np.broadcast_to(expected_k, (num_frames, 3, 3)),
                atol=1e-4)
            np.testing.assert_allclose(
                source.extrinsics_w2c[view_id],
                np.broadcast_to(_w2c(center), (num_frames, 4, 4)),
                atol=1e-4)

    def test_all_frames_roundtrip_and_cache(self):
        num_frames = 3
        runs, source, cache_root, sequence = self._roundtrip(num_frames)
        self.assertEqual(runs.forward_calls, 1)
        self.assertEqual(runs.model_loads, 1)
        self._check_source(source, num_frames)

        cache_file = cache_root / "fake_source" / "synthetic" / "seq.npz"
        self.assertTrue(cache_file.exists())

        cached = feedforward.load_cached_feedforward_source(runs.spec, sequence, cache_root)
        self.assertIsNotNone(cached)
        self._check_source(cached, num_frames)

        again = feedforward.load_feedforward_source(runs.spec, sequence, cache_root)
        self.assertEqual(runs.forward_calls, 1)
        self.assertEqual(runs.model_loads, 1)
        self._check_source(again, num_frames)

    def test_stale_cache_is_not_served(self):
        num_frames = 3
        runs, _, cache_root, sequence = self._roundtrip(num_frames)
        # A re-exported image file (different size) must invalidate the cache.
        np.save(
            sequence.root / "0" / "images_jpeg_bytes.npy",
            np.zeros(num_frames + 7, dtype=np.uint8))
        self.assertIsNone(
            feedforward.load_cached_feedforward_source(runs.spec, sequence, cache_root))

    def test_windowed_stitching_matches_all_frames(self):
        num_frames = 6
        with patch.object(feedforward, "MAX_IMAGES_PER_FORWARD", 9), \
                patch.object(feedforward, "WINDOW_OVERLAP_FRAMES", 1):
            runs, source, _, _ = self._roundtrip(num_frames)
            self.assertGreater(runs.forward_calls, 1)
            self._check_source(source, num_frames)

    def test_spec_window_overrides_trigger_windowing(self):
        num_frames = 6
        runs, source, _, _ = self._roundtrip(
            num_frames, max_images_per_forward=9, window_overlap_frames=1)
        self.assertGreater(runs.forward_calls, 1)
        self._check_source(source, num_frames)

    def test_cached_dispatch_knows_the_new_sources(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "synthetic" / "seq"
        sequence = _sequence(root, 3)
        cache_root = Path(tmp.name) / "cache"
        for source_name in ("vggt", "pi3", "pi3x", "dust3r"):
            self.assertIsNone(
                load_cached_reconstruction_source(source_name, sequence, cache_root))
        with self.assertRaises(AssertionError):
            load_cached_reconstruction_source("gt", sequence, cache_root)


if __name__ == "__main__":
    unittest.main()


class FeedForwardVariantTest(FeedForwardEngineTest):
    """The per-timestep serving variants reproduce the same static GT scene."""

    def test_per_frame_anchored_roundtrip_and_cache(self):
        num_frames = 3
        runs, source, cache_root, sequence = self._roundtrip(
            num_frames, variant="per_frame_anchored_to_t0")
        # One solo t0 forward plus one pair forward per later frame.
        self.assertEqual(runs.forward_calls, num_frames)
        self._check_source(source, num_frames)
        cache_file = cache_root / "fake_source_per_frame_anchored_to_t0" / "synthetic" / "seq.npz"
        self.assertTrue(cache_file.exists())
        cached = feedforward.load_cached_feedforward_source(
            runs.spec, sequence, cache_root, "per_frame_anchored_to_t0")
        self.assertIsNotNone(cached)
        self._check_source(cached, num_frames)
        # The all-timesteps cache of the same spec stays separate.
        self.assertIsNone(feedforward.load_cached_feedforward_source(
            runs.spec, sequence, cache_root))

    def test_per_timestep_chained_roundtrip_and_cache(self):
        num_frames = 4
        runs, source, cache_root, sequence = self._roundtrip(
            num_frames, variant="per_timestep_chained")
        # Exactly one forward per timestep.
        self.assertEqual(runs.forward_calls, num_frames)
        self._check_source(source, num_frames)
        cached = feedforward.load_cached_feedforward_source(
            runs.spec, sequence, cache_root, "per_timestep_chained")
        self.assertIsNotNone(cached)
        self._check_source(cached, num_frames)

    def test_variant_name_dispatch(self):
        from tapvidmv.predictors import reconstruction_sources as registry
        self.assertEqual(
            registry._feedforward_base_and_variant("pi3_per_timestep_chained"),
            ("pi3", "per_timestep_chained"))
        self.assertEqual(
            registry._feedforward_base_and_variant("vggt_per_frame_anchored_to_t0"),
            ("vggt", "per_frame_anchored_to_t0"))
        self.assertEqual(
            registry._feedforward_base_and_variant("dust3r"), ("dust3r", "all_timesteps"))
        self.assertEqual(registry._feedforward_base_and_variant("vggt_omega")[0], None)
        for name in registry.RECONSTRUCTION_SOURCES:
            self.assertIsInstance(name, str)
        self.assertIn("pi3x_per_frame_anchored_to_t0", registry.RECONSTRUCTION_SOURCES)
