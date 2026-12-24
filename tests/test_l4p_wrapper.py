"""Contract tests for the L4P predictor with a faked model forward.

The upstream checkpoint and VideoMAE backbone are replaced by synthetic
analytic geometry at a known model scale, so coordinate mapping, half-pixel
shifts, bidirectional stitching, and evaluation can be checked without the
L4P checkout.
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
from tapvidmv.tapvidmv_baselines.l4p.wrapper import L4PPredictor, _MODEL_HW

MODEL_SCALE = 0.5
HEIGHT, WIDTH = 12, 16
INTRINSICS = np.array([20.0, 21.0, 7.5, 5.5], dtype=np.float32)
CENTERS = (
    np.array([0.0, 0.0, 0.0], dtype=np.float32),
    np.array([0.1, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 0.1, 0.0], dtype=np.float32),
)
# (x, y, t, v) queries - one per view, one with t>0 to exercise backward stitching
QUERIES = np.array(
    [
        [7.0, 5.0, 0.0, 0.0],
        [9.0, 6.0, 1.0, 1.0],
        [6.0, 4.0, 2.0, 2.0],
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


class _FakeL4PPredictor(L4PPredictor):
    """Mock the L4P forward pass with synthetic geometry."""

    def _load_model(self):
        return self

    def _forward(
        self,
        rgb_pad_3thw: torch.Tensor,
        intrinsics_b44t: torch.Tensor,
        queries_txy: np.ndarray | None,
        tasks: list[str],
    ) -> dict:
        padded_t = rgb_pad_3thw.shape[1]
        model_h, model_w = _MODEL_HW
        out: dict[str, torch.Tensor] = {}

        if "depth" in tasks:
            # Constant depth plane at MODEL_SCALE
            out["depth_est_b1thw"] = torch.full(
                (1, 1, padded_t, model_h, model_w), float(MODEL_SCALE)
            )

        if "camray" in tasks:
            # Identity pose at frame 0, repeat for all frames
            pose_c2w = torch.eye(4)[..., None].repeat(1, 1, padded_t)
            out["traj3d_est_b16t"] = pose_c2w.reshape(1, 16, padded_t)
            # Scaled intrinsics
            intri = torch.zeros(4, 4)
            intri[0, 0] = float(INTRINSICS[0] * model_w / WIDTH)
            intri[1, 1] = float(INTRINSICS[1] * model_h / HEIGHT)
            intri[0, 2] = float((INTRINSICS[2] + 0.5) * model_w / WIDTH - 0.5)
            intri[1, 2] = float((INTRINSICS[3] + 0.5) * model_h / HEIGHT - 0.5)
            intri[2, 2] = 1.0
            intri[3, 3] = 1.0
            out["traj3d_intrinsics_est_b16t"] = intri[None, ..., None].repeat(1, 1, 1, padded_t).reshape(1, 16, padded_t)

        if "track_2d" in tasks and queries_txy is not None:
            num_q = queries_txy.shape[0]
            # Static point trajectory at query position
            traj = torch.from_numpy(queries_txy[:, 1:3].T).float()[None, :, :, None].repeat(1, 1, 1, padded_t)
            traj = traj.permute(0, 2, 1, 3)  # (1, N, 2, T)
            out["track_2d_traj_est_bn2t"] = traj
            out["track_2d_vis_est_bn1t"] = torch.full((1, num_q, 1, padded_t), 5.0)  # logit > 0 (visible)
            out["track_2d_depth_est_bn1t"] = torch.full((1, num_q, 1, padded_t), float(MODEL_SCALE))

        return out


class L4PWrapperTests(unittest.TestCase):
    """Verify L4P wrapper outputs and evaluator compatibility."""

    def test_l4p_standalone_prediction_and_evaluation(self):
        sequence = _sequence()
        predictor = _FakeL4PPredictor()
        prediction = predictor.predict_sequence(sequence)

        self.assertFalse(prediction.supports_cross_view_tracking)
        self.assertIsNone(prediction.tracks_xyz_worldspace)
        self.assertIsNotNone(prediction.tracks_xyz_cameraspace)
        self.assertIsNotNone(prediction.tracks_xy_pixelspace)
        self.assertIsNotNone(prediction.visibility_perview)

        query_v = QUERIES[:, 3].astype(np.int64)
        for track_id, view_id in enumerate(query_v):
            # Query pixel reproduction
            np.testing.assert_allclose(
                prediction.tracks_xy_pixelspace[:, track_id, view_id],
                np.broadcast_to(QUERIES[track_id, :2], (sequence.num_frames, 2)),
                atol=1e-3,
            )
            # Visibility must be True for visible synthetic track
            self.assertTrue(prediction.visibility_perview[:, track_id, view_id].all())

        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "pred"
            _save_evaluable_prediction(pred_dir, prediction)
            payload = evaluate_sequence(sequence, str(pred_dir), depth_scalings=["median", "median_on_queries"])

        for view_metrics in payload["metrics"]:
            self.assertIn("query_view", view_metrics)
            # Ground truth and predicted scale are identical under median scaling
            for scaling in ("median", "median_on_queries"):
                pts = float(np.asarray(view_metrics["query_view"][scaling]["average_pts_within_thresh"]).reshape(-1)[0])
                self.assertAlmostEqual(pts, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
