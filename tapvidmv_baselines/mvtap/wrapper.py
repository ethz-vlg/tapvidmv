"""MV-TAP predictor adapters for TAPVid-MV evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.predictors.reconstruction_sources import (
    RECONSTRUCTION_SOURCES,
    ReconstructionSource,
    load_reconstruction_source,
)
from tapvidmv.tapvidmv_baselines.mvtap.debug import MVTAP_DEBUG_2D_ENV
from tapvidmv.tapvidmv_baselines.mvtap.debug import debug_2d_enabled
from tapvidmv.tapvidmv_baselines.mvtap.lifting import lift_mvtap_tracks
from tapvidmv.tapvidmv_baselines.mvtap.runner import MVTAP_CONFIG_PATH
from tapvidmv.tapvidmv_baselines.mvtap.runner import load_config
from tapvidmv.tapvidmv_baselines.mvtap.runner import load_model
from tapvidmv.tapvidmv_baselines.mvtap.runner import mvtap_forward
from tapvidmv.tapvidmv_baselines.mvtap.runner import resolved_checkpoint_path
from tapvidmv.tapvidmv_baselines.mvtap.runner import resolved_repo_path


def _stats(values: list[int] | np.ndarray) -> dict[str, float]:
    """Summarize integer protocol counts for saved run diagnostics."""
    values = np.asarray(values, dtype=np.float64)
    assert values.size > 0
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _project_gt(sequence: dataloading.SequenceData, points_world: np.ndarray, times: np.ndarray, view_id: int):
    """Project labeled world points through one GT camera view."""
    view = sequence.views[view_id]
    point_cam = (
                        view.extrinsics_w2c[times, :3, :3] @ points_world[:, :, None]
                ).squeeze(-1) + view.extrinsics_w2c[times, :3, 3]
    z = point_cam[:, 2]
    fx, fy, cx, cy = [float(x) for x in view.intrinsics]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = np.stack([fx * point_cam[:, 0] / z + cx, fy * point_cam[:, 1] / z + cy], axis=-1)
    return xy.astype(np.float32), z.astype(np.float32)


def _unproject(source: ReconstructionSource, view_id: int, frame_idx: int, x: float, y: float,
               depth: float) -> np.ndarray:
    """Lift one source pixel and depth into the source world frame."""
    point_cam = np.linalg.inv(source.intrinsics[view_id, frame_idx]) @ np.array([x, y, 1.0], dtype=np.float32) * depth
    point_world = np.linalg.inv(source.extrinsics_w2c[view_id, frame_idx]) @ np.array([*point_cam, 1.0],
                                                                                      dtype=np.float32)
    return point_world[:3].astype(np.float32)


def _project_source_point(
        source: ReconstructionSource,
        point_world: np.ndarray,
        frame_idx: int,
        view_id: int,
        depth_rel_tol: float,
):
    """Project a source-world point when depth agrees with the source map."""
    point_cam = (
                        source.extrinsics_w2c[view_id, frame_idx, :3, :3] @ point_world[:, None]
                ).squeeze(-1) + source.extrinsics_w2c[view_id, frame_idx, :3, 3]
    z = float(point_cam[2])
    if not np.isfinite(z) or z <= 0.0:
        return None
    k = source.intrinsics[view_id, frame_idx]
    x = float(k[0, 0] * point_cam[0] / z + k[0, 2])
    y = float(k[1, 1] * point_cam[1] / z + k[1, 2])
    height, width = source.depths.shape[2:]
    if not np.isfinite([x, y]).all() or x < -0.5 or y < -0.5 or x >= width - 0.5 or y >= height - 0.5:
        return None
    px, py = dataloading.pixel_center_index(x, y, height=height, width=width)
    depth = float(source.depths[view_id, frame_idx, py, px])
    if not np.isfinite(depth) or depth <= 0.0:
        return None
    if abs(depth - z) / max(depth, z, 1e-6) > depth_rel_tol:
        return None
    return x, y


def _support_queries(
        cfg,
        sequence: dataloading.SequenceData,
        source: ReconstructionSource,
        view_ids: np.ndarray,
) -> tuple[np.ndarray, dict[str, float] | None]:
    """Build depth-consistent cross-view support queries for each timestep."""
    points_per_timestep = int(cfg.support.points_per_timestep)
    depth_rel_tol = float(cfg.support.depth_rel_tol)
    if points_per_timestep <= 0:
        return np.zeros((len(view_ids), 0, 3), dtype=np.float32), None

    height, width = source.depths.shape[2:]
    grid_size = max(3, int(np.ceil(np.sqrt(points_per_timestep * 4))))
    xs = np.linspace(width / 16.0, width - width / 16.0, grid_size, dtype=np.float32)
    ys = np.linspace(height / 16.0, height - height / 16.0, grid_size, dtype=np.float32)
    candidate_pixels = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)

    all_queries = []
    support_view_counts = []
    for frame_idx in range(sequence.num_frames):
        frame_candidates = []
        for view_id in view_ids:
            depth_map = source.depths[int(view_id), frame_idx]
            for x, y in candidate_pixels:
                px, py = dataloading.pixel_center_index(float(x), float(y), height=height, width=width)
                depth = float(depth_map[py, px])
                if not np.isfinite(depth) or depth <= 0.0:
                    continue
                point_world = _unproject(source, int(view_id), frame_idx, float(x), float(y), depth)
                queries = np.full((len(view_ids), 3), float(sequence.num_frames), dtype=np.float32)
                for local_view_idx, target_view_id in enumerate(view_ids):
                    projected = _project_source_point(source, point_world, frame_idx, int(target_view_id),
                                                      depth_rel_tol)
                    if projected is not None:
                        queries[local_view_idx] = np.array([frame_idx, projected[0], projected[1]], dtype=np.float32)
                visible_views = int(np.sum(queries[:, 0] < sequence.num_frames))
                if visible_views > 0:
                    frame_candidates.append((visible_views, queries))
        if not frame_candidates:
            continue
        frame_candidates.sort(key=lambda item: item[0], reverse=True)
        for visible_views, queries in frame_candidates[:points_per_timestep]:
            all_queries.append(queries)
            support_view_counts.append(visible_views)

    if not all_queries:
        return np.zeros((len(view_ids), 0, 3), dtype=np.float32), None
    queries = np.stack(all_queries, axis=1).astype(np.float32)
    stats = {
        "support_track_count": int(queries.shape[1]),
        "support_points_per_timestep": int(points_per_timestep),
        "support_visible_views": _stats(support_view_counts),
    }
    return queries, stats


def _oracle_queries(sequence: dataloading.SequenceData, source: ReconstructionSource):
    """Give every view its nearest GT-visible query observation per track."""
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    queries = np.full((sequence.num_views, sequence.num_tracks, 3), float(sequence.num_frames), dtype=np.float32)
    deltas = []
    height, width = source.depths.shape[2:]
    for view_id, view in enumerate(sequence.views):
        for track_id in range(sequence.num_tracks):
            visible_times = np.flatnonzero(view.visibility[:, track_id])
            if visible_times.size == 0:
                continue
            xy, z = _project_gt(sequence, sequence.tracks_xyz[visible_times, track_id], visible_times, view_id)
            valid = (z > 0.0) & np.isfinite(xy).all(axis=-1)
            valid &= (xy[:, 0] >= -0.5) & (xy[:, 0] < width - 0.5)
            valid &= (xy[:, 1] >= -0.5) & (xy[:, 1] < height - 0.5)
            visible_times = visible_times[valid]
            xy = xy[valid]
            if visible_times.size == 0:
                continue
            local_idx = int(np.argmin(np.abs(visible_times - query_t[track_id])))
            t = int(visible_times[local_idx])
            queries[view_id, track_id] = np.array([t, xy[local_idx, 0], xy[local_idx, 1]], dtype=np.float32)
            deltas.append(abs(t - int(query_t[track_id])))
    return queries, {
        "query_timestep_abs_delta": _stats(deltas),
        "invalid_view_query_count": int(np.sum(queries[..., 0] >= sequence.num_frames)),
        "total_view_query_count": int(sequence.num_views * sequence.num_tracks),
    }


def _query_visible_groups(sequence: dataloading.SequenceData):
    """Group tracks by the views where their original query frame is visible."""
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    track_ids = np.arange(sequence.num_tracks)
    visible = np.zeros((sequence.num_views, sequence.num_tracks), dtype=bool)
    for view_id, view in enumerate(sequence.views):
        visible[view_id] = view.visibility[query_t, track_ids]

        # Visibility is the dataset contract; this assert catches broken camera/visibility metadata.
        xy, z = _project_gt(sequence, sequence.tracks_xyz[query_t, track_ids], query_t, view_id)
        height, width = view.image_hw
        valid_projection = (z > 0.0) & np.isfinite(xy).all(axis=-1)
        valid_projection &= (xy[:, 0] >= -0.5) & (xy[:, 0] < width - 0.5)
        valid_projection &= (xy[:, 1] >= -0.5) & (xy[:, 1] < height - 0.5)
        assert np.all(valid_projection[visible[view_id]])

    groups_by_key: dict[tuple[int, ...], list[int]] = {}
    for track_id in range(sequence.num_tracks):
        groups_by_key.setdefault(tuple(int(x) for x in np.flatnonzero(visible[:, track_id])), []).append(track_id)

    counts = visible.sum(axis=0).astype(np.float32)
    distribution = {
        str(count): {
            "count": int(np.sum(counts == count)),
            "percent": float(np.sum(counts == count) / sequence.num_tracks * 100.0),
        }
        for count in range(sequence.num_views + 1)
    }
    groups = [
        (np.asarray(key, dtype=np.int64), np.asarray(ids, dtype=np.int64))
        for key, ids in sorted(groups_by_key.items(), key=lambda item: (len(item[0]), item[0]))
        if len(key) > 0
    ]
    return groups, {
        "query_visible_view_count": _stats(counts),
        "query_visible_view_count_distribution": distribution,
    }


def _query_visible_queries(sequence: dataloading.SequenceData, source: ReconstructionSource, track_ids: np.ndarray,
                           view_ids: np.ndarray):
    """Project one track group into all views known visible at query time."""
    query_t = np.rint(sequence.queries_xytv[track_ids, 2]).astype(np.int64)
    queries = np.full((len(view_ids), len(track_ids), 3), float(sequence.num_frames), dtype=np.float32)
    height, width = source.depths.shape[2:]
    for local_view_idx, view_id in enumerate(view_ids):
        xy, z = _project_gt(sequence, sequence.tracks_xyz[query_t, track_ids], query_t, int(view_id))
        valid = (z > 0.0) & np.isfinite(xy).all(axis=-1)
        valid &= (xy[:, 0] >= -0.5) & (xy[:, 0] < width - 0.5)
        valid &= (xy[:, 1] >= -0.5) & (xy[:, 1] < height - 0.5)
        assert np.all(valid)
        queries[local_view_idx, :, 0] = query_t.astype(np.float32)
        queries[local_view_idx, :, 1:] = xy
    return queries


def _estimated_query_visible_groups(sequence: dataloading.SequenceData, source: ReconstructionSource,
                                    depth_rel_tol: float):
    """Group tracks by views where the backprojected query passes the source depth test.

    No GT labels are used: each query pixel is lifted with the source depth at its
    own view and timestep, projected into the other views with the source cameras,
    and accepted there only when the source depth map agrees within ``depth_rel_tol``
    (the same visibility predicate the support queries use). The query view itself
    is always tracked, so a query whose source depth is invalid degrades to a
    single-view run instead of being dropped.
    """
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    height, width = source.depths.shape[2:]
    queries = np.full((sequence.num_views, sequence.num_tracks, 3), float(sequence.num_frames), dtype=np.float32)
    invalid_query_depth_count = 0
    for track_id in range(sequence.num_tracks):
        x, y = (float(c) for c in sequence.queries_xytv[track_id, :2])
        t, v = int(query_t[track_id]), int(query_v[track_id])
        queries[v, track_id] = np.array([t, x, y], dtype=np.float32)
        px, py = dataloading.pixel_center_index(x, y, height=height, width=width)
        # Queries lift through the uncapped query depths where available, like
        # the shared reconstruction path; a valid query beyond the tracking
        # depth cap must not degrade the track to a single-view run.
        query_depths = source.query_depths if source.query_depths is not None else source.depths
        depth = float(query_depths[v, t, py, px])
        if not np.isfinite(depth) or depth <= 0.0:
            invalid_query_depth_count += 1
            continue
        point_world = _unproject(source, v, t, x, y, depth)
        for view_id in range(sequence.num_views):
            if view_id == v:
                continue
            projected = _project_source_point(source, point_world, t, view_id, depth_rel_tol)
            if projected is not None:
                queries[view_id, track_id] = np.array([t, projected[0], projected[1]], dtype=np.float32)

    visible = queries[..., 0] < float(sequence.num_frames)
    counts = visible.sum(axis=0).astype(np.float32)
    assert np.all(counts >= 1)
    groups_by_key: dict[tuple[int, ...], list[int]] = {}
    for track_id in range(sequence.num_tracks):
        groups_by_key.setdefault(tuple(int(x) for x in np.flatnonzero(visible[:, track_id])), []).append(track_id)
    groups = [
        (np.asarray(key, dtype=np.int64), np.asarray(ids, dtype=np.int64))
        for key, ids in sorted(groups_by_key.items(), key=lambda item: (len(item[0]), item[0]))
    ]
    distribution = {
        str(count): {
            "count": int(np.sum(counts == count)),
            "percent": float(np.sum(counts == count) / sequence.num_tracks * 100.0),
        }
        for count in range(sequence.num_views + 1)
    }
    stats = {
        "estimated_visible_view_count": _stats(counts),
        "estimated_visible_view_count_distribution": distribution,
        "invalid_query_depth_count": int(invalid_query_depth_count),
    }
    return queries, groups, stats


def _project_to_source_cameras(source: ReconstructionSource, tracks_world: np.ndarray):
    """Convert lifted source-world tracks to every source camera and raster."""
    num_frames, num_tracks, _ = tracks_world.shape
    num_views = source.depths.shape[0]
    assert source.extrinsics_w2c.shape[:2] == (num_views, num_frames)
    assert source.intrinsics.shape[:2] == (num_views, num_frames)
    tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
    tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
    for view_id in range(num_views):
        point_cam = (
                            source.extrinsics_w2c[view_id, :, None, :3, :3] @ tracks_world[:, :, :, None]
                    ).squeeze(-1) + source.extrinsics_w2c[view_id, :, None, :3, 3]
        intrinsics = source.intrinsics[view_id]
        z = point_cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.stack([
                intrinsics[:, None, 0, 0] * point_cam[..., 0] / z + intrinsics[:, None, 0, 2],
                intrinsics[:, None, 1, 1] * point_cam[..., 1] / z + intrinsics[:, None, 1, 2],
            ], axis=-1)
        tracks_cam[:, :, view_id] = point_cam
        tracks_xy[:, :, view_id] = xy
    return tracks_cam, tracks_xy


def _config_dict(cfg) -> dict:
    """Serialize resolved MV-TAP paths and settings for prediction metadata."""
    return {
        "config_path": str(MVTAP_CONFIG_PATH),
        "resolved_repo": str(resolved_repo_path(cfg)),
        "resolved_checkpoint": str(resolved_checkpoint_path(cfg)),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }


def _set_model_resolution(cfg, view_image_hw: list[tuple[int, int]]) -> None:
    """Orient the shared benchmark raster and enforce MV-TAP stride divisibility."""
    image_hw = set(view_image_hw)
    assert len(image_hw) == 1, "MV-TAP requires every view to have the same resolution"
    stride = int(cfg.model.stride)
    height, width = next(iter(image_hw))  # the loader already applied the evaluation resolution
    assert height % stride == 0 and width % stride == 0
    cfg.model.model_resolution_H = height
    cfg.model.model_resolution_W = width


class MvTapOracleMultitimestepQueryPredictor:
    """Run MV-TAP with oracle per-view queries at each view's nearest visible timestep."""

    predictor_type = "mvtap_oracle_multitimestep_query"
    use_source_depth = True

    def __init__(self, reconstruction_source: str = "gt", cache_root: Path | None = None):
        """Configure oracle multi-timestep MV-TAP with one geometry source."""
        assert reconstruction_source in RECONSTRUCTION_SOURCES
        assert cache_root is not None
        self.cfg = load_config()
        self.reconstruction_source = reconstruction_source
        self.cache_root = Path(cache_root)
        self.requires_depth = reconstruction_source == "gt"
        self.name = (
            f"reconstruction__{self.predictor_type}"
            if reconstruction_source == "gt"
            else f"reconstruction__{self.predictor_type}__{reconstruction_source}"
        )
        self._last_sequence_stats: dict = {}

    def config_dict(self) -> dict:
        """Return the protocol, model, lifting, and diagnostic configuration."""
        return {
            "predictor_type": self.predictor_type,
            "predictor_name": self.name,
            "reconstruction_source": self.reconstruction_source,
            "cache_root": str(self.cache_root),
            "input_resolution": "loader-served evaluation resolution",
            "mvtap": _config_dict(self.cfg),
            "lift_2d_support": "mvtap_visible_finite_in_bounds",
            "use_source_depth": self.use_source_depth,
            "lift_3d": (
                "robust_triangulation_with_depth_hypotheses"
                if self.use_source_depth
                else "robust_triangulation_without_depth_hypotheses"
            ),
            "debug_2d_env": MVTAP_DEBUG_2D_ENV,
            "debug_2d_enabled": debug_2d_enabled(),
            "last_sequence_stats": self._last_sequence_stats,
        }

    def predict_sequence(self, sequence: dataloading.SequenceData, *,
                         debug_logs_path: Path | None = None) -> Prediction:
        """Track oracle per-view queries, lift them, and emit both 3D families."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        height, width = sequence.views[0].image_hw
        _set_model_resolution(self.cfg, [view.image_hw for view in sequence.views])
        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        queries, self._last_sequence_stats = _oracle_queries(sequence, source)
        view_ids = np.arange(sequence.num_views, dtype=np.int64)
        if self.use_source_depth:
            support_queries, support_stats = _support_queries(self.cfg, sequence, source, view_ids)
        else:
            support_queries = np.zeros((sequence.num_views, 0, 3), dtype=np.float32)
            support_stats = None
        self._last_sequence_stats["support_queries"] = support_stats
        tracks_xy, mvtap_visibility = mvtap_forward(
            self.cfg,
            load_model(self.cfg, device),
            sequence,
            source,
            queries,
            view_ids,
            device,
            support_queries_native=support_queries,
            debug_root=debug_logs_path,
            debug_tag="oracle_multitimestep_query",
            debug_track_ids=np.arange(sequence.num_tracks, dtype=np.int64),
        )
        tracks_world, visibility_global = lift_mvtap_tracks(
            source,
            tracks_xy,
            view_ids,
            mvtap_visibility,
            float(self.cfg.lift.reprojection_threshold_px),
            use_source_depth_candidates=self.use_source_depth,
        )
        tracks_cam, tracks_xy = _project_to_source_cameras(source, tracks_world)
        visibility_perview = mvtap_visibility & visibility_global[:, :, None]
        visibility_perview &= tracks_cam[..., 2] > 0.0
        visibility_perview &= np.isfinite(tracks_xy).all(axis=-1)
        visibility_perview &= (tracks_xy[..., 0] >= -0.5) & (tracks_xy[..., 0] < width - 0.5)
        visibility_perview &= (tracks_xy[..., 1] >= -0.5) & (tracks_xy[..., 1] < height - 0.5)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=tracks_world,
            supports_cross_view_tracking=True,
            visibility_perview=visibility_perview,
            visibility_global=visibility_global,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )


class MvTapOracleMultiviewQueryPredictor:
    """Run MV-TAP only on views where the original query point is GT-visible."""

    predictor_type = "mvtap_oracle_multiview_query"
    use_source_depth = True

    def __init__(self, reconstruction_source: str = "gt", cache_root: Path | None = None):
        """Configure oracle multi-view MV-TAP with one geometry source."""
        assert reconstruction_source in RECONSTRUCTION_SOURCES
        assert cache_root is not None
        self.cfg = load_config()
        self.reconstruction_source = reconstruction_source
        self.cache_root = Path(cache_root)
        self.requires_depth = reconstruction_source == "gt"
        self.name = (
            f"reconstruction__{self.predictor_type}"
            if reconstruction_source == "gt"
            else f"reconstruction__{self.predictor_type}__{reconstruction_source}"
        )
        self._last_sequence_stats: dict = {}

    def config_dict(self) -> dict:
        """Return the protocol, model, lifting, and diagnostic configuration."""
        return {
            "predictor_type": self.predictor_type,
            "predictor_name": self.name,
            "reconstruction_source": self.reconstruction_source,
            "cache_root": str(self.cache_root),
            "input_resolution": "loader-served evaluation resolution",
            "mvtap": _config_dict(self.cfg),
            "lift_2d_support": "mvtap_visible_finite_in_bounds",
            "use_source_depth": self.use_source_depth,
            "lift_3d": (
                "robust_triangulation_with_depth_hypotheses"
                if self.use_source_depth
                else "robust_triangulation_without_depth_hypotheses"
            ),
            "debug_2d_env": MVTAP_DEBUG_2D_ENV,
            "debug_2d_enabled": debug_2d_enabled(),
            "last_sequence_stats": self._last_sequence_stats,
        }

    def predict_sequence(self, sequence: dataloading.SequenceData, *,
                         debug_logs_path: Path | None = None) -> Prediction:
        """Run each query-visible view group and merge lifted world tracks."""
        assert sequence.num_views <= 8, "More than 8 views is computationally very expensive."
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _set_model_resolution(self.cfg, [view.image_hw for view in sequence.views])
        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        model = load_model(self.cfg, device)
        groups, self._last_sequence_stats = _query_visible_groups(sequence)
        support_counts = []
        tracks_world = np.full((sequence.num_frames, sequence.num_tracks, 3), np.nan, dtype=np.float32)
        visibility_global = np.zeros((sequence.num_frames, sequence.num_tracks), dtype=bool)
        for view_ids, track_ids in groups:
            view_tag = "-".join(str(int(view_id)) for view_id in view_ids)
            if self.use_source_depth:
                support_queries, support_stats = _support_queries(self.cfg, sequence, source, view_ids)
            else:
                support_queries = np.zeros((len(view_ids), 0, 3), dtype=np.float32)
                support_stats = None
            if support_stats is not None:
                support_counts.append(int(support_stats["support_track_count"]))
            tracks_xy, mvtap_visibility = mvtap_forward(
                self.cfg,
                model,
                sequence,
                source,
                _query_visible_queries(sequence, source, track_ids, view_ids),
                view_ids,
                device,
                support_queries_native=support_queries,
                debug_root=debug_logs_path,
                debug_tag=f"query_visible_views-{view_tag}",
                debug_track_ids=track_ids,
            )
            world_subset, valid_subset = lift_mvtap_tracks(
                source,
                tracks_xy,
                view_ids,
                mvtap_visibility,
                float(self.cfg.lift.reprojection_threshold_px),
                use_source_depth_candidates=self.use_source_depth,
            )
            tracks_world[:, track_ids] = world_subset
            visibility_global[:, track_ids] = valid_subset
        self._last_sequence_stats["support_queries"] = (
            {"support_track_count_per_group": _stats(support_counts)}
            if support_counts
            else None
        )

        tracks_cam, tracks_xy = _project_to_source_cameras(source, tracks_world)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=tracks_world,
            supports_cross_view_tracking=True,
            visibility_perview=None,
            visibility_global=visibility_global,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )


class MvTapMultiviewQueryPredictor(MvTapOracleMultiviewQueryPredictor):
    """Run MV-TAP on views chosen by backprojecting each query through the source depth (no GT)."""

    predictor_type = "mvtap_multiview_query"

    def config_dict(self) -> dict:
        """Extend the oracle config with the estimated view-selection protocol."""
        config = super().config_dict()
        config["query_view_selection"] = "backproject_query_with_source_depth"
        config["query_depth_rel_tol"] = float(self.cfg.query_view.depth_rel_tol)
        return config

    def predict_sequence(self, sequence: dataloading.SequenceData, *,
                         debug_logs_path: Path | None = None) -> Prediction:
        """Pick per-track query views from the source geometry, run each group, and merge."""
        assert sequence.num_views <= 8, "More than 8 views is computationally very expensive."
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _set_model_resolution(self.cfg, [view.image_hw for view in sequence.views])
        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        model = load_model(self.cfg, device)
        all_queries, groups, self._last_sequence_stats = _estimated_query_visible_groups(
            sequence, source, float(self.cfg.query_view.depth_rel_tol)
        )
        support_counts = []
        tracks_world = np.full((sequence.num_frames, sequence.num_tracks, 3), np.nan, dtype=np.float32)
        visibility_global = np.zeros((sequence.num_frames, sequence.num_tracks), dtype=bool)
        for view_ids, track_ids in groups:
            view_tag = "-".join(str(int(view_id)) for view_id in view_ids)
            if self.use_source_depth:
                support_queries, support_stats = _support_queries(self.cfg, sequence, source, view_ids)
            else:
                support_queries = np.zeros((len(view_ids), 0, 3), dtype=np.float32)
                support_stats = None
            if support_stats is not None:
                support_counts.append(int(support_stats["support_track_count"]))
            tracks_xy, mvtap_visibility = mvtap_forward(
                self.cfg,
                model,
                sequence,
                source,
                all_queries[np.ix_(view_ids, track_ids)],
                view_ids,
                device,
                support_queries_native=support_queries,
                debug_root=debug_logs_path,
                debug_tag=f"estimated_visible_views-{view_tag}",
                debug_track_ids=track_ids,
            )
            world_subset, valid_subset = lift_mvtap_tracks(
                source,
                tracks_xy,
                view_ids,
                mvtap_visibility,
                float(self.cfg.lift.reprojection_threshold_px),
                use_source_depth_candidates=self.use_source_depth,
            )
            tracks_world[:, track_ids] = world_subset
            visibility_global[:, track_ids] = valid_subset
        self._last_sequence_stats["support_queries"] = (
            {"support_track_count_per_group": _stats(support_counts)}
            if support_counts
            else None
        )

        tracks_cam, tracks_xy = _project_to_source_cameras(source, tracks_world)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=tracks_world,
            supports_cross_view_tracking=True,
            visibility_perview=None,
            visibility_global=visibility_global,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )


class MvTapOracleMultitimestepQueryNoDepthPredictor(MvTapOracleMultitimestepQueryPredictor):
    """Diagnostic oracle multi-timestep variant without depth hypotheses."""
    predictor_type = "mvtap_oracle_multitimestep_query_no_depth"
    use_source_depth = False


class MvTapOracleMultiviewQueryNoDepthPredictor(MvTapOracleMultiviewQueryPredictor):
    """Diagnostic oracle multi-view variant without depth hypotheses."""
    predictor_type = "mvtap_oracle_multiview_query_no_depth"
    use_source_depth = False
