"""Static 3D query baselines for TAPVid-MV."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction


def _unproject_pixel(x: float, y: float, depth: float, intrinsics: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    return np.array(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        dtype=np.float32,
    )


def _camera_to_world(point_cam: np.ndarray, extrinsics_w2c: np.ndarray) -> np.ndarray:
    world_from_camera = np.linalg.inv(extrinsics_w2c)
    point_h = np.concatenate([point_cam.astype(np.float64), np.array([1.0])])
    return (world_from_camera @ point_h)[:3].astype(np.float32)


def _world_to_camera(points_world: np.ndarray, extrinsics_w2c: np.ndarray) -> np.ndarray:
    R = extrinsics_w2c[:, :3, :3]
    t = extrinsics_w2c[:, :3, 3]
    return (R @ points_world[None, :, None]).squeeze(-1) + t


def _project_camera(points_cam: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    z = points_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = fx * points_cam[:, 0] / z + cx
        y = fy * points_cam[:, 1] / z + cy
    return np.stack([x, y], axis=-1), z


class _StaticQueryBase:
    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        num_views = sequence.num_views
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        tracks_xy = np.zeros((num_frames, num_tracks, num_views, 2), dtype=np.float32)
        tracks_xyz_cam = np.zeros((num_frames, num_tracks, num_views, 3), dtype=np.float32)
        tracks_xyz_world = np.zeros((num_frames, num_tracks, 3), dtype=np.float32)
        visibility_perview = np.zeros((num_frames, num_tracks, num_views), dtype=bool)

        for track_id, query in enumerate(sequence.queries_xytv):
            query_t = int(round(float(query[2])))
            query_view = int(round(float(query[3])))
            assert 0 <= query_t < num_frames and 0 <= query_view < num_views
            point_world = self.query_world_point(sequence, track_id, query_t, query_view)
            tracks_xyz_world[:, track_id] = point_world

            for view_id, target in enumerate(sequence.views):
                points_cam = _world_to_camera(point_world, target.extrinsics_w2c).astype(np.float32)
                xy, z = _project_camera(points_cam, target.intrinsics)
                target_h, target_w = target.image_hw
                visible = (
                        np.isfinite(points_cam).all(axis=-1)
                        & np.isfinite(xy).all(axis=-1)
                        & (z > 0.0)
                        & (xy[:, 0] >= -0.5)
                        & (xy[:, 0] < target_w - 0.5)
                        & (xy[:, 1] >= -0.5)
                        & (xy[:, 1] < target_h - 0.5)
                )
                tracks_xy[:, track_id, view_id] = xy
                tracks_xyz_cam[:, track_id, view_id] = points_cam
                visibility_perview[:, track_id, view_id] = visible

        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_xyz_cam,
            tracks_xyz_worldspace=tracks_xyz_world,
            supports_cross_view_tracking=True,
            visibility_perview=visibility_perview,
            visibility_global=visibility_perview.any(axis=2),
        )

    def query_world_point(
            self,
            sequence: dataloading.SequenceData,
            track_id: int,
            query_t: int,
            query_view: int,
    ) -> np.ndarray:
        raise NotImplementedError


class StaticQueryDepthPredictor(_StaticQueryBase):
    """Freeze a depth-unprojected query point in world space."""

    name = "static_query"
    requires_depth = True

    def query_world_point(
            self,
            sequence: dataloading.SequenceData,
            track_id: int,
            query_t: int,
            query_view: int,
    ) -> np.ndarray:
        query = sequence.queries_xytv[track_id]
        source = sequence.views[query_view]
        assert source.depth is not None
        x = float(query[0])
        y = float(query[1])
        height, width = source.depth.shape[1:]
        px, py = dataloading.pixel_center_index(x, y, height=height, width=width)
        depth = float(source.depth[query_t, py, px])
        assert np.isfinite(depth) and depth > 0.0
        return _camera_to_world(
            _unproject_pixel(x, y, depth, source.intrinsics),
            source.extrinsics_w2c[query_t],
        )


class StaticQueryOraclePredictor(_StaticQueryBase):
    """Smoke-test oracle that freezes each GT query-time point in world space."""

    name = "static_query_oracle"
    requires_depth = False

    def query_world_point(
            self,
            sequence: dataloading.SequenceData,
            track_id: int,
            query_t: int,
            query_view: int,
    ) -> np.ndarray:
        return sequence.tracks_xyz[query_t, track_id]
