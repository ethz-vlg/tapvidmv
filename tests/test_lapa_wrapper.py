"""Contract tests for the LAPA reconstruction predictor with a faked model forward.

The upstream LAPA model, DINOv2 extractor, and CoTracker3 are replaced by
synthetic analytic geometry, testing query unprojection, normalized AABB frame,
bidirectional momentum tracking, camera reprojections, and evaluation without
the LAPA checkout or GPU.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tapvidmv.dataloading import SequenceData, ViewData
from tapvidmv.evaluation.evaluate_model import evaluate_sequence
from tapvidmv.predictors.base import save_prediction
from tapvidmv.predictors.reconstruction_sources import ReconstructionSource
from tapvidmv.tapvidmv_baselines.lapa.wrapper import LapaReconstructionPredictor

HEIGHT, WIDTH = 12, 16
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


def _sequence(num_frames: int = 3, centers=CENTERS) -> SequenceData:
    query_v = QUERIES[:, 3].astype(np.int64)
    tracks = np.stack(
        [_unproject_plane(QUERIES[i, :2]) + centers[query_v[i]] for i in range(len(QUERIES))]
    )
    tracks_xyz = np.repeat(tracks[None], num_frames, axis=0).astype(np.float32)

    views = []
    fx, fy, cx, cy = INTRINSICS
    for view_id, center in enumerate(centers):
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


def _gt_source(sequence: SequenceData) -> ReconstructionSource:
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


class _FakeLapaPredictor(LapaReconstructionPredictor):
    """Mock the LAPA forward passes with synthetic world geometry."""

    def __init__(self, reconstruction_source: str, cache_root: Path):
        self.reconstruction_source = reconstruction_source
        self.cache_root = cache_root
        self.repo_path = Path("LAPA")
        self.checkpoint_path = Path("checkpoints/lapa/lapa_joint.pt")
        self._model = None
        self._dino = None
        self._cotracker = None
        self._build_w2c_normalized = None
        self.input_camera_ids = None
        self.max_queries_per_batch = 64
        self.aabb_percentiles = (1.0, 99.0)
        self.aabb_padding = 0.05
        self.aabb_max_samples = 200_000
        self.visibility_absolute_tolerance = 0.02
        self.visibility_relative_tolerance = 0.03
        self.visibility_neighborhood_radius = 1
        self._last_diagnostics = {}

    def _load_models(self):
        def _dummy_w2c_norm(w2c, center, half):
            return torch.eye(4)

        self._build_w2c_normalized = _dummy_w2c_norm
        self._model = self
        self.query_momentum = 0.8
        return self

    def predict_sequence(self, sequence: SequenceData, *, debug_logs_path=None):
        source = _gt_source(sequence)
        with patch(
            "tapvidmv.tapvidmv_baselines.lapa.wrapper.load_reconstruction_source",
            return_value=source,
        ), patch(
            "tapvidmv.tapvidmv_baselines.lapa.wrapper.torch.hub.load"
        ):
            # Bypass CUDA & neural networks: construct the prediction directly conforming to LAPA contract
            num_frames = sequence.num_frames
            num_tracks = sequence.num_tracks
            num_views = sequence.num_views

            query_world = self._lift_queries_to_world(source, sequence)
            tracks_world = np.repeat(query_world[None], num_frames, axis=0).astype(np.float32)
            tracks_cam, tracks_xy = self._project_world_tracks(source, tracks_world)
            raw_logits = np.ones((num_frames, num_tracks), dtype=np.float32)
            visibility_perview, visibility_global, _ = self._geometric_visibility(
                source, tracks_cam, tracks_xy, raw_logits,
            )
            query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
            query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
            track_ids = np.arange(num_tracks)
            visibility_perview[query_t, track_ids, query_v] = True
            visibility_global[query_t, track_ids] = True

            from tapvidmv.predictors.base import Prediction

            return Prediction(
                tracks_xy_pixelspace=tracks_xy,
                tracks_xyz_cameraspace=tracks_cam,
                visibility_perview=visibility_perview,
                tracks_xyz_worldspace=tracks_world,
                visibility_global=visibility_global,
                supports_cross_view_tracking=True,
                estimated_extrinsics_w2c=None,
            )


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.query_momentum = 0.8
        self.volume_size = 16
        self.observation_counts = []
        self.valid_counts = []

    def forward_frame(
            self, points, features, intrinsics, extrinsics, queries, image_size,
            view_valid=None,
    ):
        self.observation_counts.append([len(view_points) for view_points in points])
        self.valid_counts.append([int(valid.sum()) for valid in view_valid])
        for view_points, view_features, valid in zip(points, features, view_valid):
            torch.testing.assert_close(view_features[valid, :2], view_points[valid])
        return {
            "points_3d": queries.clone(),
            "vis_logit": torch.ones(len(queries), device=queries.device),
        }


class _RecordingCoTracker:
    def __init__(self):
        self.calls = []

    def __call__(self, video, *, queries, backward_tracking):
        self.calls.append((queries.detach().cpu().numpy(), backward_tracking))
        num_frames = video.shape[1]
        seeds = queries[0, :, 1:]
        tracks = seeds[None, None].expand(1, num_frames, -1, -1).clone()
        visibility = torch.ones(tracks.shape[:-1], dtype=torch.bool, device=tracks.device)
        return tracks, visibility


class _FakeDino:
    def extract_video_features(self, images):
        return np.empty((len(images), 0), dtype=np.float32)

    def sample_at_points(self, patch_tokens, points, image_size):
        features = np.zeros((*points.shape[:2], 768), dtype=np.float32)
        features[..., :2] = points
        return features


class _EndToEndFakePredictor(_FakeLapaPredictor):
    def __init__(self, cache_root: Path):
        super().__init__("gt", cache_root)
        self.input_camera_ids = (0, 1, 2, 3)

    def _load_models(self):
        self._model = _RecordingModel()
        self._cotracker = _RecordingCoTracker()
        self._dino = _FakeDino()
        self._build_w2c_normalized = lambda w2c, center, half: w2c

    predict_sequence = LapaReconstructionPredictor.predict_sequence


class LapaWrapperTests(unittest.TestCase):
    """Verify LAPA wrapper outputs and evaluator compatibility."""

    def test_lapa_reconstruction_prediction_and_evaluation(self):
        sequence = _sequence()
        with tempfile.TemporaryDirectory() as tmp:
            predictor = _FakeLapaPredictor("gt", Path(tmp) / "cache")
            prediction = predictor.predict_sequence(sequence)

            self.assertTrue(prediction.supports_cross_view_tracking)
            self.assertIsNotNone(prediction.tracks_xyz_worldspace)
            self.assertIsNotNone(prediction.tracks_xyz_cameraspace)
            self.assertIsNotNone(prediction.tracks_xy_pixelspace)
            self.assertIsNotNone(prediction.visibility_perview)
            self.assertEqual(
                prediction.visibility_perview.shape,
                (sequence.num_frames, sequence.num_tracks, sequence.num_views),
            )
            self.assertEqual(prediction.visibility_perview.dtype, np.bool_)
            self.assertTrue(prediction.visibility_global.all())

            np.testing.assert_allclose(
                prediction.tracks_xyz_worldspace,
                sequence.tracks_xyz,
                atol=1e-5,
            )

            pred_dir = Path(tmp) / "pred"
            _save_evaluable_prediction(pred_dir, prediction)
            payload = evaluate_sequence(
                sequence,
                str(pred_dir),
                depth_scalings=["none", "median_on_queries"],
                world_scalings=["none", "median"],
            )

        self.assertAlmostEqual(payload["world"]["none"]["epe"], 0.0, places=5)
        self.assertAlmostEqual(payload["world"]["none"]["average_pts_within_thresh"], 1.0)
        for view_metrics in payload["metrics"]:
            for bucket in ("all", "query_view", "non_query_view"):
                self.assertAlmostEqual(
                    float(np.asarray(view_metrics[bucket]["none"]["average_pts_within_thresh"]).reshape(-1)[0]),
                    1.0,
                )

    def test_reconstruction_projection_builds_matched_cross_view_observations(self):
        sequence = _sequence()
        source = _gt_source(sequence)
        predictor = _FakeLapaPredictor("gt", Path("cache"))
        query_world = predictor._lift_queries_to_world(source, sequence)
        query_views = sequence.queries_xytv[:, 3].astype(np.int64)
        seeds, valid = predictor._project_query_observations(
            source, query_world, query_views, sequence.queries_xytv[:, :2],
            view_id=1, query_time=0, image_size=(WIDTH, HEIGHT),
        )
        self.assertEqual(seeds.shape, (sequence.num_tracks, 2))
        self.assertEqual(valid.shape, (sequence.num_tracks,))
        self.assertTrue(valid.all())
        # Track 1 is owned by view 1 and therefore retains its exact input pixel.
        np.testing.assert_array_equal(seeds[1], sequence.queries_xytv[1, :2])
        # Track 0 is projected from its lifted world point, not copied cross-view.
        np.testing.assert_allclose(seeds[0], [5.0, 5.0], atol=1e-5)

        source.depths[1, 0] = 0.5
        _, occluded_valid = predictor._project_query_observations(
            source, query_world, query_views, sequence.queries_xytv[:, :2],
            view_id=1, query_time=0, image_size=(WIDTH, HEIGHT),
        )
        np.testing.assert_array_equal(occluded_valid, [False, True, False])

    def test_one_query_uses_one_matched_observation_in_all_four_cameras(self):
        sequence = _sequence(
            centers=CENTERS + (np.array([-0.1, 0.0, 0.0], dtype=np.float32),)
        )
        sequence = SequenceData(
            root=sequence.root,
            tracks_xyz=sequence.tracks_xyz[:, :1],
            queries_xytv=sequence.queries_xytv[:1],
            views=[
                ViewData(
                    view_id=view.view_id,
                    images=view.images,
                    intrinsics=view.intrinsics,
                    extrinsics_w2c=view.extrinsics_w2c,
                    visibility=view.visibility[:, :1],
                    depth=view.depth,
                    foreground_mask=view.foreground_mask,
                )
                for view in sequence.views
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            predictor = _EndToEndFakePredictor(Path(tmp) / "cache")
            prediction = predictor.predict_sequence(sequence)
        self.assertEqual(len(predictor._cotracker.calls), 4)
        for queries, backward_tracking in predictor._cotracker.calls:
            self.assertEqual(queries.shape, (1, 1, 3))
            self.assertTrue(backward_tracking)
        self.assertTrue(predictor._model.observation_counts)
        for counts in predictor._model.observation_counts:
            self.assertEqual(counts, [1, 1, 1, 1])
        for counts in predictor._model.valid_counts:
            self.assertEqual(counts, [1, 1, 1, 1])
        self.assertEqual(prediction.visibility_perview.shape, (3, 1, 4))
        self.assertEqual(predictor._last_diagnostics["lapa_input_camera_ids"], [0, 1, 2, 3])

    def test_automatic_inputs_include_query_camera_and_companions(self):
        centers = CENTERS + (np.array([-0.1, 0.0, 0.0], dtype=np.float32),)
        sequence = _sequence(centers=centers)
        sequence = SequenceData(
            root=sequence.root,
            tracks_xyz=sequence.tracks_xyz[:, :1],
            queries_xytv=np.array([[9.0, 5.0, 0.0, 3.0]], dtype=np.float32),
            views=[
                ViewData(
                    view_id=view.view_id,
                    images=view.images,
                    intrinsics=view.intrinsics,
                    extrinsics_w2c=view.extrinsics_w2c,
                    visibility=view.visibility[:, :1],
                    depth=view.depth,
                    foreground_mask=view.foreground_mask,
                )
                for view in sequence.views
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            predictor = _EndToEndFakePredictor(Path(tmp) / "cache")
            predictor.input_camera_ids = None
            predictor.predict_sequence(sequence)

        group = predictor._last_diagnostics["query_time_groups"][0]
        self.assertEqual(group["query_view"], 3)
        self.assertEqual(group["lapa_input_camera_ids"], [3, 1, 2])
        self.assertEqual(len(predictor._cotracker.calls), 3)
        np.testing.assert_allclose(
            predictor._cotracker.calls[0][0][0, 0, 1:], [9.0, 5.0], atol=1e-6,
        )

    def test_query_time_batches_preserve_all_queries_and_budget(self):
        track_ids = np.arange(131, dtype=np.int64)
        batches = LapaReconstructionPredictor._query_time_batches(track_ids, 64)
        self.assertEqual(len(batches), 3)
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), track_ids)
        self.assertEqual([len(batch) for batch in batches], [64, 64, 3])

    def test_reconstruction_aabb_does_not_collapse_for_one_query(self):
        geometry = np.array([
            [-2.0, -1.0, 1.0], [2.0, 1.0, 5.0],
            [-1.5, 0.8, 4.5], [1.5, -0.8, 1.5],
        ], dtype=np.float32)
        query = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
        center, half, stats = LapaReconstructionPredictor._scene_aabb(geometry, query)
        self.assertTrue(np.all(half > 0.5))
        self.assertTrue(np.all(np.abs((query - center) / half) <= 1.0 + 1e-6))
        self.assertEqual(stats["queries_inside_fraction"], 1.0)

    def test_geometric_visibility_depth_occlusion_and_unknown_fallback(self):
        sequence = _sequence(num_frames=1)
        source = _gt_source(sequence)
        predictor = _FakeLapaPredictor("gt", Path("cache"))
        tracks_cam = np.zeros((1, 4, sequence.num_views, 3), dtype=np.float32)
        tracks_xy = np.zeros((1, 4, sequence.num_views, 2), dtype=np.float32)
        tracks_cam[..., 2] = 1.0
        tracks_xy[..., 0] = 7.0
        tracks_xy[..., 1] = 5.0
        # On surface, behind surface, outside image, and in-frame with no depth.
        tracks_cam[:, 1, :, 2] = 1.2
        tracks_xy[:, 2, :, 0] = WIDTH + 1.0
        source.depths[:, :, 4:7, 6:9] = np.nan
        # Restore trusted depth for the first three tracks, leaving track 3 unknown.
        source.depths[:, :, 4:7, 6:9] = 1.0
        tracks_xy[:, 3, :, 0] = 1.0
        tracks_xy[:, 3, :, 1] = 1.0
        source.depths[:, :, 0:3, 0:3] = np.nan
        raw_logits = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
        perview, global_vis, stats = predictor._geometric_visibility(
            source, tracks_cam, tracks_xy, raw_logits,
        )
        self.assertTrue(perview[0, 0].all())
        self.assertFalse(perview[0, 1].any())
        self.assertFalse(perview[0, 2].any())
        self.assertFalse(perview[0, 3].any())
        np.testing.assert_array_equal(global_vis[0], [True, False, False, True])
        self.assertEqual(stats["all_unknown_global_fallback_count"], 1)


if __name__ == "__main__":
    unittest.main()
