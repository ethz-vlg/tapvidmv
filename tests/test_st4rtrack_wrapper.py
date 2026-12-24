"""Contract tests for the St4RTrack predictors with a faked model forward.

The upstream checkpoint is replaced by synthetic anchor point maps holding
exactly known geometry at an arbitrary global model scale, so sampling, scale
recovery, lifting, reprojection, saving, and end-to-end evaluation
can be checked analytically without the St4RTrack checkout.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tapvidmv.dataloading import SequenceData, ViewData
from tapvidmv.evaluation.evaluate_model import evaluate_sequence
from tapvidmv.predictors.base import save_prediction
from tapvidmv.predictors.reconstruction_sources import ReconstructionSource
from tapvidmv.tapvidmv_baselines.st4rtrack.wrapper import (
    St4RTrackPredictor,
    St4RTrackReconstructionPredictor,
)

MODEL_SCALE = 0.41  # arbitrary global scale of the faked reconstruction
HEIGHT, WIDTH = 12, 16
INTRINSICS = np.array([20.0, 21.0, 7.5, 5.5], dtype=np.float32)
# Small baselines so every track stays inside every view's frustum.
CENTERS = (
    np.array([0.0, 0.0, 0.0], dtype=np.float32),
    np.array([0.1, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 0.1, 0.0], dtype=np.float32),
)
# (query pixel x, query pixel y, query frame, query view) — one query per view
# so every view carries every metric bucket; integer pixels so the wrapper's
# truncating point-map sampling hits the exact grid cell.
QUERIES = np.array(
    [
        [7.0, 5.0, 0.0, 0.0],
        [9.0, 6.0, 1.0, 1.0],
        [6.0, 4.0, 2.0, 2.0],
    ],
    dtype=np.float32,
)


def _save_evaluable_prediction(pred_dir, prediction):
    """Save a fixture prediction with the provenance evaluation demands."""
    save_prediction(Path(pred_dir), prediction)
    (Path(pred_dir) / "config.yaml").write_text("run:\n  resolution: '512'\n")



def _unproject_plane(pixel_xy: np.ndarray) -> np.ndarray:
    """Lift pixels onto the world plane z=1 through an identity camera at 0."""
    fx, fy, cx, cy = INTRINSICS
    return np.stack(
        [
            (pixel_xy[..., 0] - cx) / fx,
            (pixel_xy[..., 1] - cy) / fy,
            np.ones_like(pixel_xy[..., 0]),
        ],
        axis=-1,
    ).astype(np.float32)


def _w2c(center: np.ndarray) -> np.ndarray:
    """World-to-camera transform of an identity-rotation camera at center."""
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, 3] = -center
    return w2c


def _sequence(num_frames: int = 3) -> SequenceData:
    """Static two-track scene on the z=1 plane, seen by three cameras."""
    query_v = QUERIES[:, 3].astype(np.int64)
    tracks = np.stack([
        _unproject_plane(QUERIES[i, :2]) + CENTERS[query_v[i]]
        for i in range(len(QUERIES))
    ])
    tracks_xyz = np.repeat(tracks[None], num_frames, axis=0).astype(np.float32)

    views = []
    fx, fy, cx, cy = INTRINSICS
    for view_id, center in enumerate(CENTERS):
        camera = tracks_xyz - center
        x = fx * camera[..., 0] / camera[..., 2] + cx
        y = fy * camera[..., 1] / camera[..., 2] + cy
        visibility = (
                (camera[..., 2] > 0.0)
                & (x >= -0.5) & (x < WIDTH - 0.5)
                & (y >= -0.5) & (y < HEIGHT - 0.5)
        )
        assert visibility.all(), "test scene must be visible in every view"
        views.append(ViewData(
            view_id=view_id,
            images=np.zeros((num_frames, HEIGHT, WIDTH, 3), dtype=np.uint8),
            intrinsics=INTRINSICS,
            extrinsics_w2c=np.repeat(_w2c(center)[None], num_frames, axis=0),
            visibility=visibility,
            depth=np.ones((num_frames, HEIGHT, WIDTH), dtype=np.float32),
            foreground_mask=None,
        ))
    return SequenceData(
        root=Path("synthetic/test"),
        tracks_xyz=tracks_xyz,
        queries_xytv=QUERIES.copy(),
        views=views,
    )


def _fake_point_map(num_frames: int) -> np.ndarray:
    """Anchor-camera point map of the z=1 plane at the fake model scale.

    The plane sits at camera depth 1 for every test camera, so the same map is
    the correct (scaled) anchor-camera geometry for every view and frame.
    """
    grid_x, grid_y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    pixels = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)
    plane = _unproject_plane(pixels) * MODEL_SCALE
    return np.repeat(plane[None], num_frames, axis=0).astype(np.float32)


class _FakeForwardMixin:
    """Replace checkout/checkpoint access with the synthetic point map."""

    def _load_model(self):
        """Skip the upstream checkout and checkpoint entirely."""
        return None

    def _load_view_images(self, view, num_frames):
        """Stand in for preprocessing; only the frame count is needed."""
        return num_frames

    def _run_anchor(self, st4r_images, anchor_frame):
        """Return the synthetic anchor point map instead of running the model."""
        return _fake_point_map(int(st4r_images))


def _fake_view_geometry(predictor, st4r_images):
    """Cameras of the synthetic scene: the true intrinsics, static poses, the plane's depth."""
    num_frames = int(st4r_images)
    fx, fy, cx, cy = INTRINSICS
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    extrinsics = np.repeat(np.eye(4, dtype=np.float64)[None], num_frames, axis=0)
    depth = _fake_point_map(num_frames)[..., 2]
    return intrinsics, extrinsics, depth


class _FakeStandalone(_FakeForwardMixin, St4RTrackPredictor):
    pass


class _FakeReconstruction(_FakeForwardMixin, St4RTrackReconstructionPredictor):
    pass


def _gt_source(sequence: SequenceData) -> ReconstructionSource:
    """Build a dense source identical to the GT cameras and depth."""
    fx, fy, cx, cy = INTRINSICS
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    num_frames = sequence.num_frames
    return ReconstructionSource(
        depths=np.stack([view.depth for view in sequence.views]),
        intrinsics=np.broadcast_to(
            intrinsics, (sequence.num_views, num_frames, 3, 3)
        ).copy(),
        extrinsics_w2c=np.stack([view.extrinsics_w2c for view in sequence.views]),
    )


class St4RTrackWrapperTests(unittest.TestCase):
    """Verify both protocols against analytically known geometry."""

    def test_standalone_tracks_query_view_at_model_scale(self):
        sequence = _sequence()
        with patch(
            "tapvidmv.tapvidmv_baselines.st4rtrack.wrapper.fit_view_geometry",
            side_effect=_fake_view_geometry,
        ):
            prediction = _FakeStandalone().predict_sequence(sequence)

        self.assertFalse(prediction.supports_cross_view_tracking)
        self.assertIsNone(prediction.tracks_xyz_worldspace)
        query_v = QUERIES[:, 3].astype(np.int64)
        for track_id, view_id in enumerate(query_v):
            expected_cam = (sequence.tracks_xyz[:, track_id] - CENTERS[view_id]) * MODEL_SCALE
            np.testing.assert_allclose(
                prediction.tracks_xyz_cameraspace[:, track_id, view_id],
                expected_cam,
                atol=1e-5,
            )
            # Projection is scale-invariant: pixels must land on the query pixel.
            np.testing.assert_allclose(
                prediction.tracks_xy_pixelspace[:, track_id, view_id],
                np.broadcast_to(QUERIES[track_id, :2], (sequence.num_frames, 2)),
                atol=1e-4,
            )
            # St4RTrack predicts no visibility, so none is reported and the
            # evaluation keeps only the localization metrics.
            self.assertIsNone(prediction.visibility_perview)
            other_views = [v for v in range(sequence.num_views) if v != view_id]
            for other in other_views:
                self.assertTrue(
                    np.isnan(prediction.tracks_xyz_cameraspace[:, track_id, other]).all()
                )

        with tempfile.TemporaryDirectory() as tmp:
            _save_evaluable_prediction(Path(tmp), prediction)
            self.assertFalse(bool(np.load(Path(tmp) / "supports_cross_view_tracking.npy")))
            payload = evaluate_sequence(sequence, tmp, depth_scalings=["median"])
        for view_metrics in payload["metrics"]:
            self.assertEqual(set(view_metrics), {"query_view"})
            self.assertAlmostEqual(
                float(np.asarray(view_metrics["query_view"]["median"]["average_pts_within_thresh"]).reshape(-1)[0]),
                1.0,
            )
        self.assertEqual(payload["world"], {})

    def test_reconstruction_gt_source_recovers_metric_world(self):
        sequence = _sequence()
        with tempfile.TemporaryDirectory() as tmp:
            predictor = _FakeReconstruction("gt", Path(tmp) / "cache")
            prediction = predictor.predict_sequence(sequence)

            self.assertTrue(prediction.supports_cross_view_tracking)
            self.assertIsNone(prediction.estimated_extrinsics_w2c)
            np.testing.assert_allclose(
                prediction.tracks_xyz_worldspace,
                sequence.tracks_xyz,
                atol=1e-5,
            )
            self.assertIsNone(prediction.visibility_perview)
            self.assertIsNone(prediction.visibility_global)

            pred_dir = Path(tmp) / "pred"
            _save_evaluable_prediction(pred_dir, prediction)
            payload = evaluate_sequence(
                sequence,
                str(pred_dir),
                depth_scalings=["none"],
                world_scalings=["none"],
            )
        self.assertAlmostEqual(payload["world"]["none"]["epe"], 0.0, places=5)
        self.assertAlmostEqual(payload["world"]["none"]["average_pts_within_thresh"], 1.0)
        for view_metrics in payload["metrics"]:
            for bucket in ("all", "query_view", "non_query_view"):
                self.assertAlmostEqual(
                    float(np.asarray(view_metrics[bucket]["none"]["average_pts_within_thresh"]).reshape(-1)[0]),
                    1.0,
                )

    def test_reconstruction_vggt_source_lives_in_source_frame(self):
        sequence = _sequence()
        # A source whose world frame is the GT world shifted by an offset: the
        # lifted tracks must land in this source frame, and the saved source
        # extrinsics must let the evaluator cancel the offset.
        offset = np.array([5.0, 0.0, 0.0], dtype=np.float32)
        source = _gt_source(sequence)
        shifted_extrinsics = np.stack([
            np.repeat(_w2c(center + offset)[None], sequence.num_frames, axis=0)
            for center in CENTERS
        ])
        source = ReconstructionSource(
            depths=source.depths,
            intrinsics=source.intrinsics,
            extrinsics_w2c=shifted_extrinsics,
        )

        with tempfile.TemporaryDirectory() as tmp:
            predictor = _FakeReconstruction("vggt_omega", Path(tmp) / "cache")
            with patch(
                    "tapvidmv.tapvidmv_baselines.st4rtrack.wrapper.load_reconstruction_source",
                    return_value=source,
            ):
                prediction = predictor.predict_sequence(sequence)

            self.assertIs(prediction.estimated_extrinsics_w2c, source.extrinsics_w2c)
            np.testing.assert_allclose(
                prediction.tracks_xyz_worldspace,
                sequence.tracks_xyz + offset,
                atol=1e-4,
            )

            pred_dir = Path(tmp) / "pred"
            _save_evaluable_prediction(pred_dir, prediction)
            payload = evaluate_sequence(
                sequence,
                str(pred_dir),
                depth_scalings=["none"],
                world_scalings=["none"],
            )
        # The saved source extrinsics define the prediction's world frame, so
        # the camera-0/frame-0 reference cancels the offset exactly.
        self.assertAlmostEqual(payload["world"]["none"]["epe"], 0.0, places=4)
        self.assertAlmostEqual(payload["world"]["none"]["average_pts_within_thresh"], 1.0)
        for view_metrics in payload["metrics"]:
            for bucket in ("all", "query_view", "non_query_view"):
                self.assertAlmostEqual(
                    float(np.asarray(view_metrics[bucket]["none"]["average_pts_within_thresh"]).reshape(-1)[0]),
                    1.0,
                )


if __name__ == "__main__":
    unittest.main()
