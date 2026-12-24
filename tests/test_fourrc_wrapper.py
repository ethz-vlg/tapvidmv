"""Contract tests for the 4RC predictor with a faked model forward.

The upstream DINOv2 backbone and motion decoder are replaced by synthetic
analytic geometry at a known model scale, checking coordinate unprojections,
integer grid indexing, w2c transforms, and evaluation compatibility without
the 4RC checkout.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tapvidmv.dataloading import SequenceData, ViewData
from tapvidmv.evaluation.evaluate_model import evaluate_sequence
from tapvidmv.predictors.base import save_prediction
from tapvidmv.tapvidmv_baselines.fourrc.wrapper import FourRCPredictor, FrameTransform

MODEL_SCALE = 0.6
HEIGHT, WIDTH = 14, 28
INTRINSICS = np.array([20.0, 21.0, 13.5, 6.5], dtype=np.float32)
CENTERS = (
    np.array([0.0, 0.0, 0.0], dtype=np.float32),
    np.array([0.1, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 0.1, 0.0], dtype=np.float32),
)
QUERIES = np.array(
    [
        [14.0, 7.0, 0.0, 0.0],
        [16.0, 8.0, 1.0, 1.0],
        [12.0, 6.0, 2.0, 2.0],
    ],
    dtype=np.float32,
)


def _save_evaluable_prediction(pred_dir: Path, prediction) -> None:
    save_prediction(pred_dir, prediction)
    (pred_dir / "config.yaml").write_text("run:\n  resolution: '512'\n")


def _unproject_plane(pixel_xy: np.ndarray) -> np.ndarray:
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
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, 3] = -center
    return w2c


def _sequence(num_frames: int = 3) -> SequenceData:
    query_v = QUERIES[:, 3].astype(np.int64)
    tracks = np.stack(
        [_unproject_plane(QUERIES[i, :2]) + CENTERS[query_v[i]] for i in range(len(QUERIES))]
    )
    tracks_xyz = np.repeat(tracks[None], num_frames, axis=0).astype(np.float32)

    views = []
    fx, fy, cx, cy = INTRINSICS
    for view_id, center in enumerate(CENTERS):
        camera = tracks_xyz - center
        x = fx * camera[..., 0] / camera[..., 2] + cx
        y = fy * camera[..., 1] / camera[..., 2] + cy
        visibility = (
            (camera[..., 2] > 0.0)
            & (x >= -0.5)
            & (x < WIDTH - 0.5)
            & (y >= -0.5)
            & (y < HEIGHT - 0.5)
        )
        assert visibility.all()
        views.append(
            ViewData(
                view_id=view_id,
                images=np.zeros((num_frames, HEIGHT, WIDTH, 3), dtype=np.uint8),
                intrinsics=INTRINSICS,
                extrinsics_w2c=np.repeat(_w2c(center)[None], num_frames, axis=0),
                visibility=visibility,
                depth=np.ones((num_frames, HEIGHT, WIDTH), dtype=np.float32),
                foreground_mask=None,
            )
        )
    return SequenceData(
        root=Path("synthetic/test"),
        tracks_xyz=tracks_xyz,
        queries_xytv=QUERIES.copy(),
        views=views,
    )


class _FakeFourRCPredictor(FourRCPredictor):
    """Mock the 4RC forward passes with synthetic geometry."""

    def _load_model(self):
        def _unproject(depth_1hw1, w2c_134, intrinsics_133):
            # Analytic unprojection to world coordinates
            h, w = depth_1hw1.shape[1:3]
            grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
            fx = intrinsics_133[0, 0, 0]
            fy = intrinsics_133[0, 1, 1]
            cx = intrinsics_133[0, 0, 2]
            cy = intrinsics_133[0, 1, 2]
            z = depth_1hw1[0, ..., 0]
            cam_x = (grid_x - cx) / fx * z
            cam_y = (grid_y - cy) / fy * z
            cam_pts = np.stack([cam_x, cam_y, z], axis=-1)  # (H, W, 3)
            # Apply c2w
            r_w2c = w2c_134[0, :3, :3]
            t_w2c = w2c_134[0, :3, 3]
            c2w_r = r_w2c.T
            c2w_t = -c2w_r @ t_w2c
            world_pts = np.einsum("ij,hwj->hwi", c2w_r, cam_pts) + c2w_t
            return world_pts[None], cam_pts[None]

        self._unproject_depth_map_to_point_map = _unproject
        return self

    def _encode_view(self, images_t: torch.Tensor):
        num_frames = images_t.shape[0]
        h_m, w_m = images_t.shape[-2:]
        depth = np.full((num_frames, h_m, w_m), float(MODEL_SCALE), dtype=np.float32)
        # Scaled intrinsics on model raster
        intri = np.zeros((num_frames, 3, 3), dtype=np.float64)
        intri[:, 0, 0] = INTRINSICS[0] * w_m / WIDTH
        intri[:, 1, 1] = INTRINSICS[1] * h_m / HEIGHT
        intri[:, 0, 2] = (INTRINSICS[2] + 0.5) * w_m / WIDTH - 0.5
        intri[:, 1, 2] = (INTRINSICS[3] + 0.5) * h_m / HEIGHT - 0.5
        intri[:, 2, 2] = 1.0
        w2c = np.eye(4, dtype=np.float64)[None].repeat(num_frames, axis=0)
        x = images_t[None]
        return None, x, depth, intri, w2c

    def _decode_query(self, feats, x: torch.Tensor, query_t: int) -> np.ndarray:
        num_frames = x.shape[1]
        h_m, w_m = x.shape[-2:]
        # Static scene: 0 offset between target frames and query frame
        return np.zeros((num_frames, h_m, w_m, 3), dtype=np.float32)


class FourRCWrapperTests(unittest.TestCase):
    """Verify 4RC wrapper outputs and evaluator compatibility."""

    def test_fourrc_standalone_prediction_and_evaluation(self):
        sequence = _sequence()
        predictor = _FakeFourRCPredictor(image_size=28, patch_size=14)
        prediction = predictor.predict_sequence(sequence)

        self.assertFalse(prediction.supports_cross_view_tracking)
        self.assertIsNone(prediction.tracks_xyz_worldspace)
        self.assertIsNotNone(prediction.tracks_xyz_cameraspace)
        self.assertIsNotNone(prediction.tracks_xy_pixelspace)

        query_v = QUERIES[:, 3].astype(np.int64)
        for track_id, view_id in enumerate(query_v):
            np.testing.assert_allclose(
                prediction.tracks_xy_pixelspace[:, track_id, view_id],
                np.broadcast_to(QUERIES[track_id, :2], (sequence.num_frames, 2)),
                atol=1e-3,
            )

        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "pred"
            _save_evaluable_prediction(pred_dir, prediction)
            payload = evaluate_sequence(sequence, str(pred_dir), depth_scalings=["median", "median_on_queries"])

        for view_metrics in payload["metrics"]:
            self.assertIn("query_view", view_metrics)
            for scaling in ("median", "median_on_queries"):
                pts = float(np.asarray(view_metrics["query_view"][scaling]["average_pts_within_thresh"]).reshape(-1)[0])
                self.assertAlmostEqual(pts, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
