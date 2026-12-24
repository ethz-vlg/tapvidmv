"""Numerical contract tests for tracking and reconstruction evaluation.

Small synthetic sequences provide analytically known identity and perturbed
cases for TAP-Vid 2D, intrinsics, pose, point-map, persistence, and the combined
sequence evaluator.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tapvidmv.dataloading import SequenceData, ViewData
from tapvidmv.evaluation.evaluate_model import (
    _compute_tapvid2d_metrics,
    _load_reconstruction_arrays,
    evaluate_sequence,
)
from tapvidmv.evaluation.reconstruction_metrics import (
    _pair_indices,
    compute_depth_quality,
    compute_extrinsics_quality,
    compute_intrinsics_quality,
    compute_pointmap_quality,
)
from tapvidmv.predictors.base import Prediction, save_prediction


def _save_evaluable_prediction(pred_dir, prediction):
    """Save a fixture prediction with the provenance evaluation demands."""
    save_prediction(Path(pred_dir), prediction)
    (Path(pred_dir) / "config.yaml").write_text("run:\n  resolution: '512'\n")



def _camera_w2c(center: np.ndarray, camera_to_world_rotation=None) -> np.ndarray:
    """Construct a world-to-camera transform from center and orientation."""
    if camera_to_world_rotation is None:
        camera_to_world_rotation = np.eye(3)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = camera_to_world_rotation.T
    w2c[:3, 3] = -camera_to_world_rotation.T @ center
    return w2c


def _sequence(num_frames: int = 1) -> SequenceData:
    """Create a minimal three-view sequence with exact depth and cameras."""
    height, width = 12, 16
    intrinsics = np.array([20.0, 21.0, 7.5, 5.5], dtype=np.float32)
    centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ]
    tracks = np.zeros((num_frames, 1, 3), dtype=np.float32)
    tracks[..., 2] = 1.0
    views = []
    for view_id, center in enumerate(centers):
        extrinsics = np.repeat(_camera_w2c(center)[None], num_frames, axis=0)
        views.append(ViewData(
            view_id=view_id,
            images=np.zeros((num_frames, height, width, 3), dtype=np.uint8),
            intrinsics=intrinsics,
            extrinsics_w2c=extrinsics,
            visibility=np.ones((num_frames, 1), dtype=bool),
            depth=np.ones((num_frames, height, width), dtype=np.float32),
            foreground_mask=None,
        ))
    return SequenceData(
        root=Path("synthetic/test"),
        tracks_xyz=tracks,
        queries_xytv=np.array([[7.5, 5.5, 0.0, 0.0]], dtype=np.float32),
        views=views,
    )


def _estimated_intrinsics(sequence: SequenceData) -> np.ndarray:
    """Broadcast sequence intrinsics over frames as predicted sidecars."""
    matrices = []
    for view in sequence.views:
        fx, fy, cx, cy = view.intrinsics
        matrix = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        matrices.append(np.repeat(matrix[None], sequence.num_frames, axis=0))
    return np.stack(matrices)


class EvaluationMetricTests(unittest.TestCase):
    """Exercise metric identities, perturbations, invariances, and I/O."""
    def test_tapvid2d_identity_and_missing_visibility(self):
        gt_tracks = np.array(
            [[[10.0, 10.0]], [[11.0, 10.0]], [[12.0, 10.0]]],
            dtype=np.float32,
        )
        pred_tracks = gt_tracks.copy()
        pred_tracks[1, 0] = 1e4  # The query frame is excluded by strided evaluation.
        visibility = np.ones((3, 1), dtype=bool)
        metrics = _compute_tapvid2d_metrics(
            gt_tracks_xy=gt_tracks,
            gt_visibility=visibility,
            pred_tracks_xy=pred_tracks,
            pred_visibility=visibility,
            query_t=np.array([1]),
            image_hw=(100, 200),
        )
        for value in metrics.values():
            self.assertAlmostEqual(value, 1.0)

        location_only = _compute_tapvid2d_metrics(
            gt_tracks_xy=gt_tracks,
            gt_visibility=visibility,
            pred_tracks_xy=pred_tracks,
            pred_visibility=None,
            query_t=np.array([1]),
            image_hw=(100, 200),
        )
        self.assertIn("average_pts_within_thresh", location_only)
        self.assertNotIn("average_jaccard", location_only)
        self.assertNotIn("occlusion_accuracy", location_only)

        # A missing (NaN) position with a "visible" claim keeps that claim: the
        # occlusion channel stays correct (the GT point is visible), the
        # position fails every threshold, and jaccard counts a false positive:
        # TP / (gt_positives + FP) = 1 / (2 + 1) over the two evaluated frames.
        missing_prediction = gt_tracks.copy()
        missing_prediction[0, 0] = np.nan
        missing = _compute_tapvid2d_metrics(
            gt_tracks_xy=gt_tracks,
            gt_visibility=visibility,
            pred_tracks_xy=missing_prediction,
            pred_visibility=visibility,
            query_t=np.array([1]),
            image_hw=(100, 200),
        )
        self.assertAlmostEqual(missing["average_pts_within_thresh"], 0.5)
        self.assertAlmostEqual(missing["average_jaccard"], 1.0 / 3.0)
        self.assertAlmostEqual(missing["occlusion_accuracy"], 1.0)

        # A missing position with an "occluded" claim on GT-occluded frames is
        # fully correct: no false positive and a perfect occlusion channel.
        occluded_gt = visibility.copy()
        occluded_gt[0, 0] = False
        abstaining = _compute_tapvid2d_metrics(
            gt_tracks_xy=gt_tracks,
            gt_visibility=occluded_gt,
            pred_tracks_xy=missing_prediction,
            pred_visibility=occluded_gt,
            query_t=np.array([1]),
            image_hw=(100, 200),
        )
        self.assertAlmostEqual(abstaining["average_pts_within_thresh"], 1.0)
        self.assertAlmostEqual(abstaining["average_jaccard"], 1.0)
        self.assertAlmostEqual(abstaining["occlusion_accuracy"], 1.0)

    def test_known_nonzero_reconstruction_metrics(self):
        sequence = _sequence()
        depth = np.ones((sequence.num_views, 1, 12, 16), dtype=np.float32)
        depth.reshape(sequence.num_views, 1, -1)[..., :96] = 0.5
        depth.reshape(sequence.num_views, 1, -1)[..., 96:] = 1.5

        intrinsics = _estimated_intrinsics(sequence)
        perturbed_intrinsics = intrinsics.copy()
        perturbed_intrinsics[..., 0, 0] *= 2.0
        perturbed_intrinsics[..., 0, 2] += 3.0
        perturbed_intrinsics[..., 1, 2] += 4.0
        intrinsics_metrics = compute_intrinsics_quality(
            sequence,
            perturbed_intrinsics,
        )
        self.assertAlmostEqual(intrinsics_metrics["focal_rel_error"], 0.5)
        self.assertAlmostEqual(intrinsics_metrics["principal_point_error_px"], 5.0)
        self.assertAlmostEqual(intrinsics_metrics["ray_error_deg"], 12.5790771, places=5)

        predicted_centers = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
        ]
        predicted_extrinsics = np.stack([
            _camera_w2c(center)[None] for center in predicted_centers
        ])
        pose_metrics = compute_extrinsics_quality(
            sequence,
            predicted_extrinsics,
            pair_mode="all",
        )
        self.assertAlmostEqual(pose_metrics["rotation_error_deg"], 0.0, places=4)
        self.assertAlmostEqual(pose_metrics["translation_error_deg"], 90.0)
        self.assertAlmostEqual(pose_metrics["auc_30"], 0.0)

        pointmap_metrics = compute_pointmap_quality(
            sequence,
            depth,
            intrinsics,
            np.stack([view.extrinsics_w2c for view in sequence.views]),
            is_multiview=True,
        )
        self.assertAlmostEqual(pointmap_metrics["sim3_scale"], 0.67974884, places=6)
        self.assertAlmostEqual(pointmap_metrics["epe_m"], 0.38464166, places=6)
        self.assertAlmostEqual(pointmap_metrics["auc10cm"], 0.0)

    def test_intrinsics_identity_and_perturbation(self):
        sequence = _sequence()
        estimated = _estimated_intrinsics(sequence)
        perfect = compute_intrinsics_quality(sequence, estimated)
        self.assertAlmostEqual(perfect["ray_error_deg"], 0.0, places=7)
        self.assertAlmostEqual(perfect["focal_rel_error"], 0.0)
        self.assertAlmostEqual(perfect["principal_point_error_px"], 0.0)

        estimated[..., 0, 0] *= 1.2
        perturbed = compute_intrinsics_quality(sequence, estimated)
        self.assertGreater(perturbed["ray_error_deg"], 0.0)
        self.assertGreater(perturbed["focal_rel_error"], 0.0)

    def test_pair_indices_match_combinations_and_cap(self):
        pair_i, pair_j = _pair_indices(5, 100)
        expected = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        self.assertEqual(list(zip(pair_i.tolist(), pair_j.tolist())), expected)
        sampled_i, sampled_j = _pair_indices(10_000, 100_000)
        self.assertEqual(sampled_i.shape, (100_000,))
        self.assertTrue(np.all(sampled_i < sampled_j))
        self.assertEqual(np.unique(sampled_i * 10_000 + sampled_j).size, 100_000)

    def test_pose_metrics_ignore_global_similarity(self):
        sequence = _sequence()
        gt_w2c = np.stack([view.extrinsics_w2c for view in sequence.views])
        angle = np.deg2rad(27.0)
        world_rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0],
             [np.sin(angle), np.cos(angle), 0.0],
             [0.0, 0.0, 1.0]],
        )
        world_translation = np.array([4.0, -2.0, 1.0])
        estimated = []
        for view in sequence.views:
            gt_c2w = np.linalg.inv(view.extrinsics_w2c[0])
            center = 2.5 * (world_rotation @ gt_c2w[:3, 3]) + world_translation
            c2w_rotation = world_rotation @ gt_c2w[:3, :3]
            estimated.append(_camera_w2c(center, c2w_rotation)[None])
        estimated = np.stack(estimated)
        perfect = compute_extrinsics_quality(sequence, estimated, pair_mode="all")
        self.assertLess(perfect["rotation_error_deg"], 0.01)
        self.assertLess(perfect["translation_error_deg"], 0.01)
        self.assertAlmostEqual(perfect["auc_30"], 1.0)

        bad = gt_w2c.copy()
        bad_rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0],
             [np.sin(angle), np.cos(angle), 0.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        bad[2, 0, :3, :3] = bad_rotation @ bad[2, 0, :3, :3]
        perturbed = compute_extrinsics_quality(sequence, bad, pair_mode="all")
        self.assertGreater(perturbed["rotation_error_deg"], 1.0)
        self.assertLess(perturbed["auc_30"], 1.0)

    def test_pointmap_identity(self):
        sequence = _sequence()
        depth = np.stack([view.depth for view in sequence.views])
        intrinsics = _estimated_intrinsics(sequence)
        extrinsics = np.stack([view.extrinsics_w2c for view in sequence.views])
        result = compute_pointmap_quality(
            sequence,
            depth,
            intrinsics,
            extrinsics,
            is_multiview=True,
        )
        self.assertAlmostEqual(result["coverage"], 1.0)
        self.assertAlmostEqual(result["epe_m"], 0.0, places=6)
        self.assertAlmostEqual(result["auc10cm"], 1.0)

        independent_extrinsics = np.repeat(
            np.eye(4, dtype=np.float32)[None, None],
            sequence.num_views,
            axis=0,
        )
        independent = compute_pointmap_quality(
            sequence,
            depth,
            intrinsics,
            independent_extrinsics,
            is_multiview=False,
        )
        self.assertEqual(independent["num_alignments"], sequence.num_views)
        self.assertEqual(independent["num_points"], result["num_points"])
        self.assertAlmostEqual(independent["epe_m"], 0.0, places=6)

    def test_depth_quality_is_scale_invariant_and_penalizes_missing_pixels(self):
        sequence = _sequence()
        estimated = np.stack([view.depth for view in sequence.views]) * 7.0
        estimated[:, :, :3] = 0.0
        result = compute_depth_quality(sequence, estimated)
        # A quarter of the pixels carry no prediction. They fail the delta1
        # threshold, so coverage cannot be traded for accuracy, while abs_rel
        # stays the standard mean over the pixels that were predicted.
        self.assertAlmostEqual(result["abs_rel"], 0.0, places=6)
        self.assertAlmostEqual(result["delta1"], 0.75)
        self.assertAlmostEqual(result["coverage"], 0.75)
        self.assertEqual(result["num_frames"], sequence.num_views * sequence.num_frames)

        perturbed = np.full_like(estimated, 0.5)
        perturbed.reshape(sequence.num_views, sequence.num_frames, -1)[..., 96:] = 1.5
        result = compute_depth_quality(sequence, perturbed)
        self.assertAlmostEqual(result["abs_rel"], 0.5)
        self.assertAlmostEqual(result["delta1"], 0.0)
        self.assertAlmostEqual(result["coverage"], 1.0)

    def test_prediction_saves_estimated_geometry_frame_contract(self):
        sequence = _sequence()
        depth = np.stack([view.depth for view in sequence.views])
        intrinsics = _estimated_intrinsics(sequence)
        extrinsics = np.stack([view.extrinsics_w2c for view in sequence.views])
        tracks_cam = np.zeros((1, 1, sequence.num_views, 3), dtype=np.float32)
        tracks_xy = np.zeros((1, 1, sequence.num_views, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            _save_evaluable_prediction(output, Prediction(
                tracks_xy_pixelspace=tracks_xy,
                tracks_xyz_cameraspace=tracks_cam,
                visibility_perview=None,
                tracks_xyz_worldspace=None,
                visibility_global=None,
                supports_cross_view_tracking=True,
                estimated_depth=depth,
                estimated_intrinsics=intrinsics,
                estimated_extrinsics_w2c=extrinsics,
            ))
            self.assertTrue((output / "estimated_depth.npy").exists())

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            _save_evaluable_prediction(output, Prediction(
                tracks_xy_pixelspace=None,
                tracks_xyz_cameraspace=None,
                visibility_perview=None,
                tracks_xyz_worldspace=sequence.tracks_xyz,
                visibility_global=np.ones((1, 1), dtype=bool),
                supports_cross_view_tracking=None,
                estimated_depth=depth,
                estimated_intrinsics=intrinsics,
                estimated_extrinsics_w2c=extrinsics,
            ))
            self.assertTrue((output / "estimated_depth.npy").exists())

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            _save_evaluable_prediction(output, Prediction(
                tracks_xy_pixelspace=None,
                tracks_xyz_cameraspace=None,
                visibility_perview=None,
                tracks_xyz_worldspace=sequence.tracks_xyz,
                visibility_global=np.ones((1, 1), dtype=bool),
                supports_cross_view_tracking=None,
                estimated_extrinsics_w2c=extrinsics,
            ))
            np.testing.assert_array_equal(
                np.load(output / "estimated_extrinsics_w2c.npy"),
                extrinsics,
            )
            self.assertFalse((output / "estimated_depth.npy").exists())
            self.assertFalse((output / "estimated_intrinsics.npy").exists())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AssertionError, "world-space prediction frame"):
                _save_evaluable_prediction(Path(tmp), Prediction(
                    tracks_xy_pixelspace=tracks_xy,
                    tracks_xyz_cameraspace=tracks_cam,
                    visibility_perview=None,
                    tracks_xyz_worldspace=None,
                    visibility_global=None,
                    supports_cross_view_tracking=True,
                    estimated_extrinsics_w2c=extrinsics,
                ))

    def test_partial_estimated_geometry_is_rejected(self):
        sequence = _sequence()
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "method" / "dataset" / "sequence"
            pred_dir.mkdir(parents=True)
            np.save(
                pred_dir / "estimated_depth.npy",
                np.stack([view.depth for view in sequence.views]),
            )
            with self.assertRaisesRegex(AssertionError, "Incomplete estimated-geometry sidecars"):
                _load_reconstruction_arrays(sequence, str(pred_dir))

    def test_world_metrics_use_saved_estimated_camera_frame(self):
        sequence = _sequence(num_frames=3)
        offset = np.array([10.0, 0.0, 0.0], dtype=np.float32)
        predicted_world = sequence.tracks_xyz + offset
        estimated_extrinsics = np.stack([
            np.repeat(_camera_w2c(center + offset)[None], sequence.num_frames, axis=0)
            for center in (
                np.array([0.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            )
        ])

        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp)
            _save_evaluable_prediction(pred_dir, Prediction(
                tracks_xy_pixelspace=None,
                tracks_xyz_cameraspace=None,
                visibility_perview=None,
                tracks_xyz_worldspace=predicted_world,
                visibility_global=np.ones((sequence.num_frames, sequence.num_tracks), dtype=bool),
                supports_cross_view_tracking=None,
                estimated_extrinsics_w2c=estimated_extrinsics,
            ))
            self.assertTrue((pred_dir / "estimated_extrinsics_w2c.npy").exists())
            self.assertFalse((pred_dir / "estimated_depth.npy").exists())
            payload = evaluate_sequence(
                sequence,
                str(pred_dir),
                depth_scalings=["none"],
                world_scalings=["none"],
            )

        self.assertAlmostEqual(payload["world"]["none"]["average_pts_within_thresh"], 1.0)
        self.assertAlmostEqual(payload["world"]["none"]["epe"], 0.0, places=6)

    def test_non_shared_vggt_geometry_mode_is_skipped(self):
        sequence = _sequence()
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "reconstruction__custom__vggt_omega" / "dataset" / "sequence"
            pred_dir.mkdir(parents=True)
            (pred_dir / "config.yaml").write_text(
                "predictor:\n"
                "  reconstruction_source: vggt_omega\n"
                "  vggt_mode: per-anchor local reconstruction\n"
            )
            with patch(
                    "tapvidmv.evaluation.evaluate_model.load_cached_reconstruction_source"
            ) as load_cache:
                self.assertIsNone(_load_reconstruction_arrays(sequence, str(pred_dir)))
            load_cache.assert_not_called()

    def test_ambiguous_vggt_geometry_mode_is_rejected(self):
        sequence = _sequence()
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "custom" / "dataset" / "sequence"
            pred_dir.mkdir(parents=True)
            (pred_dir / "config.yaml").write_text(
                "predictor:\n"
                "  predictor_type: custom\n"
                "  reconstruction_source: vggt_omega\n"
            )
            with self.assertRaisesRegex(AssertionError, "must declare"):
                _load_reconstruction_arrays(sequence, str(pred_dir))

    def test_shared_vggt_geometry_is_loaded_from_exact_cache(self):
        sequence = _sequence()
        depth = np.stack([view.depth for view in sequence.views])
        intrinsics = _estimated_intrinsics(sequence)
        extrinsics = np.stack([view.extrinsics_w2c for view in sequence.views])
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp) / "reconstruction__tapip3d__vggt_omega" / "dataset" / "sequence"
            pred_dir.mkdir(parents=True)
            (pred_dir / "config.yaml").write_text(
                "predictor:\n"
                "  predictor_type: reconstruction_conditioned\n"
                "  reconstruction_source: vggt_omega\n"
            )
            source = SimpleNamespace(
                depths=depth,
                intrinsics=intrinsics,
                extrinsics_w2c=extrinsics,
            )
            np.save(pred_dir / "estimated_extrinsics_w2c.npy", extrinsics)
            with patch(
                    "tapvidmv.evaluation.evaluate_model.load_cached_reconstruction_source",
                    return_value=source,
            ) as load_cache:
                loaded = _load_reconstruction_arrays(sequence, str(pred_dir))
            load_cache.assert_called_once()
            self.assertIs(loaded[0], depth)
            self.assertIs(loaded[1], intrinsics)
            self.assertIs(loaded[2], extrinsics)
            self.assertTrue(loaded[3])

    def test_st4rtrack_shared_source_geometry_uses_exact_cache(self):
        sequence = _sequence()
        depth = np.stack([view.depth for view in sequence.views])
        intrinsics = _estimated_intrinsics(sequence)
        extrinsics = np.stack([view.extrinsics_w2c for view in sequence.views])
        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = (
                Path(tmp)
                / "reconstruction__st4rtrack__vggt_omega"
                / "dataset"
                / "sequence"
            )
            pred_dir.mkdir(parents=True)
            (pred_dir / "config.yaml").write_text(
                "predictor:\n"
                "  predictor_type: st4rtrack_reconstruction_scaled\n"
                "  reconstruction_source: vggt_omega\n"
                "  vggt_mode: repo reconstruction source over all timesteps\n"
            )
            source = SimpleNamespace(
                depths=depth,
                intrinsics=intrinsics,
                extrinsics_w2c=extrinsics,
            )
            with patch(
                    "tapvidmv.evaluation.evaluate_model.load_cached_reconstruction_source",
                    return_value=source,
            ) as load_cache:
                loaded = _load_reconstruction_arrays(sequence, str(pred_dir))
            load_cache.assert_called_once()
            self.assertIs(loaded[0], depth)
            self.assertIs(loaded[1], intrinsics)
            self.assertIs(loaded[2], extrinsics)
            self.assertTrue(loaded[3])

    def test_evaluate_sequence_emits_tapvid2d_protocol(self):
        sequence = _sequence(num_frames=3)
        num_views = sequence.num_views
        gt_cam = np.stack([
            np.einsum(
                "tij,tnj->tni",
                view.extrinsics_w2c[:, :3, :3],
                sequence.tracks_xyz,
            ) + view.extrinsics_w2c[:, None, :3, 3]
            for view in sequence.views
        ], axis=2)
        xy = np.zeros((3, 1, num_views, 2), dtype=np.float32)
        for view_idx, view in enumerate(sequence.views):
            fx, fy, cx, cy = view.intrinsics
            xy[..., view_idx, 0] = fx * gt_cam[..., view_idx, 0] / gt_cam[..., view_idx, 2] + cx
            xy[..., view_idx, 1] = fy * gt_cam[..., view_idx, 1] / gt_cam[..., view_idx, 2] + cy

        with tempfile.TemporaryDirectory() as tmp:
            pred_dir = Path(tmp)
            _save_evaluable_prediction(pred_dir, Prediction(
                tracks_xy_pixelspace=xy,
                tracks_xyz_cameraspace=gt_cam,
                visibility_perview=np.ones((3, 1, num_views), dtype=bool),
                tracks_xyz_worldspace=None,
                visibility_global=None,
                supports_cross_view_tracking=True,
                estimated_depth=np.stack([view.depth for view in sequence.views]),
                estimated_intrinsics=_estimated_intrinsics(sequence),
                estimated_extrinsics_w2c=np.stack([
                    view.extrinsics_w2c for view in sequence.views
                ]),
            ))
            payload = evaluate_sequence(
                sequence,
                str(pred_dir),
                depth_scalings=["none"],
            )
        self.assertIn("tapvid2d", payload["metrics"][0]["all"])
        self.assertAlmostEqual(
            payload["metrics"][0]["all"]["tapvid2d"]["average_pts_within_thresh"],
            1.0,
        )
        self.assertAlmostEqual(payload["reconstruction"]["depth"]["abs_rel"], 0.0)
        self.assertAlmostEqual(payload["reconstruction"]["depth"]["delta1"], 1.0)
        self.assertAlmostEqual(payload["reconstruction"]["intrinsics"]["ray_error_deg"], 0.0)
        self.assertAlmostEqual(payload["reconstruction"]["extrinsics"]["auc_30"], 1.0)
        self.assertAlmostEqual(payload["reconstruction"]["pointmap"]["epe_m"], 0.0)


class WorldAlignmentTests(unittest.TestCase):
    """The world-space alignment family recovers its intended distortions."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.num_frames, self.num_tracks = 12, 40
        self.gt = rng.normal(size=(self.num_frames, self.num_tracks, 3)) + np.array([0.0, 0.0, 4.0])
        self.visible = np.ones((self.num_frames, self.num_tracks), dtype=bool)
        self.query_t = np.zeros(self.num_tracks, dtype=np.int64)
        theta = 0.7
        self.rotation = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ])
        self.translation = np.array([1.0, -2.0, 0.5])
        self.scale = 2.5
        self.rng = rng

    def _metrics(self, pred_tracks, scaling, **kwargs):
        from tapvidmv.evaluation import world_metrics
        return world_metrics.compute_tapvidmv_world_metrics(
            gt_visible=self.visible,
            gt_tracks=self.gt,
            pred_visible=self.visible,
            pred_tracks=pred_tracks,
            threshold_multiplier=0.01,
            scaling=scaling,
            query_t=self.query_t,
            **kwargs,
        )

    def test_umeyama_recovers_arbitrary_sim3(self):
        pred = (1.0 / self.scale) * ((self.gt - self.translation) @ self.rotation)
        self.assertAlmostEqual(self._metrics(pred, "umeyama")["epe"], 0.0)
        # A global scale factor alone cannot undo the rotation/translation.
        self.assertGreater(self._metrics(pred, "median")["epe"], 1.0)

    def test_per_track_median_recovers_per_track_scales(self):
        track_scales = self.rng.uniform(0.5, 2.0, size=self.num_tracks)
        pred = self.gt / track_scales[None, :, None]
        self.assertAlmostEqual(self._metrics(pred, "per_track_median")["epe"], 0.0)
        self.assertGreater(self._metrics(pred, "median")["epe"], 0.5)

    def test_predicted_visibility_cannot_influence_world_metrics(self):
        pred = self.gt * 0.5
        confident = self._metrics(pred, "median")
        from tapvidmv.evaluation import world_metrics
        hidden = world_metrics.compute_tapvidmv_world_metrics(
            gt_visible=self.visible,
            gt_tracks=self.gt,
            pred_visible=np.zeros_like(self.visible),
            pred_tracks=pred,
            threshold_multiplier=0.01,
            scaling="median",
            query_t=self.query_t,
        )
        for key, value in confident.items():
            if key == "occlusion_accuracy":
                # The global OA diagnostic is the one metric that must depend
                # on predicted visibility; geometry scores must not.
                self.assertNotEqual(
                    float(np.asarray(value).squeeze()),
                    float(np.asarray(hidden[key]).squeeze()),
                )
                continue
            self.assertEqual(float(np.asarray(value).squeeze()),
                             float(np.asarray(hidden[key]).squeeze()), key)

    def test_umeyama_geometry_applies_provided_transform(self):
        pred = (1.0 / self.scale) * ((self.gt - self.translation) @ self.rotation)
        metrics = self._metrics(
            pred,
            "umeyama_geometry",
            geometry_sim3=(self.scale, self.rotation, self.translation),
        )
        self.assertAlmostEqual(metrics["epe"], 0.0)


if __name__ == "__main__":
    unittest.main()
