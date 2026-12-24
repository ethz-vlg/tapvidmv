"""Lift MV-TAP per-view 2D tracks into evaluator-ready 3D tracks."""

from __future__ import annotations

import numpy as np

from tapvidmv import dataloading
from tapvidmv.predictors.reconstruction_sources import ReconstructionSource


def backproject_source_depth(source: ReconstructionSource, view_id: int, frame_idx: int, xy: np.ndarray):
    height, width = source.depths.shape[2:]
    if not np.isfinite(xy).all():
        return None
    if float(xy[0]) < -0.5 or float(xy[0]) >= width - 0.5:
        return None
    if float(xy[1]) < -0.5 or float(xy[1]) >= height - 0.5:
        return None
    px, py = dataloading.pixel_center_index(float(xy[0]), float(xy[1]), height=height, width=width)
    depth = float(source.depths[view_id, frame_idx, py, px])
    if not np.isfinite(depth) or depth <= 0.0:
        return None
    point_cam = np.linalg.inv(source.intrinsics[view_id, frame_idx]) @ np.array([xy[0], xy[1], 1.0],
                                                                                dtype=np.float32) * depth
    point_world = np.linalg.inv(source.extrinsics_w2c[view_id, frame_idx]) @ np.array([*point_cam, 1.0],
                                                                                      dtype=np.float32)
    if not np.isfinite(point_world[:3]).all():
        return None
    return point_world[:3].astype(np.float32)


def _triangulate_one(observations_xy: np.ndarray, projection_matrices: np.ndarray):
    """Triangulate one world-space point from 2D observations and P = K [R|t]."""
    if observations_xy.shape[0] < 2:
        return None
    rows = []
    for (x, y), projection in zip(observations_xy, projection_matrices):
        rows.extend([x * projection[2] - projection[0], y * projection[2] - projection[1]])
    _, _, vh = np.linalg.svd(np.stack(rows, axis=0), full_matrices=False)
    point_h = vh[-1]
    if abs(float(point_h[3])) < 1e-8:
        return None
    point = point_h[:3] / point_h[3]
    return point.astype(np.float32) if np.isfinite(point).all() else None


def _positive_depths(point_world: np.ndarray, extrinsics_w2c: np.ndarray) -> np.ndarray:
    point_cam = (
                        extrinsics_w2c[:, :3, :3] @ point_world[:, None]
                ).squeeze(-1) + extrinsics_w2c[:, :3, 3]
    return np.isfinite(point_cam).all(axis=-1) & (point_cam[:, 2] > 0.0)


def _reprojection_errors(point_world: np.ndarray, observations_xy: np.ndarray,
                         projection_matrices: np.ndarray) -> np.ndarray:
    point_h = np.array([point_world[0], point_world[1], point_world[2], 1.0], dtype=np.float64)
    projected_h = projection_matrices.astype(np.float64) @ point_h
    with np.errstate(divide="ignore", invalid="ignore"):
        projected_xy = projected_h[:, :2] / projected_h[:, 2:3]
    errors = np.linalg.norm(projected_xy - observations_xy, axis=-1)
    errors[~np.isfinite(errors)] = np.inf
    errors[projected_h[:, 2] <= 1e-8] = np.inf
    return errors.astype(np.float32)


def _pairwise_triangulation_candidates(
        observations_xy: np.ndarray,
        projection_matrices: np.ndarray,
        extrinsics_w2c: np.ndarray,
) -> list[tuple[np.ndarray, str]]:
    """Generate geometry-only candidates from every pair of observed views."""
    candidates = []
    for first_observation_idx in range(observations_xy.shape[0]):
        for second_observation_idx in range(first_observation_idx + 1, observations_xy.shape[0]):
            observation_pair = np.array([first_observation_idx, second_observation_idx], dtype=np.int64)
            point_world = _triangulate_one(
                observations_xy[observation_pair],
                projection_matrices[observation_pair],
            )
            if point_world is not None and np.all(_positive_depths(point_world, extrinsics_w2c[observation_pair])):
                candidates.append((point_world, "triangulated"))
    return candidates


def _source_depth_candidates(
        source: ReconstructionSource,
        tracks_xy: np.ndarray,
        view_ids: np.ndarray,
        observed_local_view_indices: np.ndarray,
        frame_idx: int,
        track_id: int,
) -> list[tuple[np.ndarray, str]]:
    """Generate one-view fallback candidates by backprojecting source depth."""
    candidates = []
    for local_view_idx in observed_local_view_indices:
        point = backproject_source_depth(
            source,
            int(view_ids[int(local_view_idx)]),
            frame_idx,
            tracks_xy[frame_idx, track_id, int(local_view_idx)],
        )
        if point is not None:
            candidates.append((point, "depth_map"))
    return candidates


def _score_lift_candidate(
        candidate: tuple[np.ndarray, str],
        observations_xy: np.ndarray,
        projection_matrices: np.ndarray,
        extrinsics_w2c: np.ndarray,
        reprojection_threshold_px: float,
) -> tuple[np.ndarray, tuple[int, float, float]] | None:
    """Rank a 3D candidate by how many observed views agree with it."""
    point_world, _candidate_source = candidate
    in_front_of_camera = _positive_depths(point_world, extrinsics_w2c)
    reprojection_error_px = _reprojection_errors(point_world, observations_xy, projection_matrices)
    inlier_mask = (reprojection_error_px <= reprojection_threshold_px) & in_front_of_camera
    if not np.any(inlier_mask):
        return None
    inlier_errors = reprojection_error_px[inlier_mask]
    ranking_key = (
        int(np.sum(inlier_mask)),
        -float(np.median(inlier_errors)),
        -float(np.mean(inlier_errors)),
    )
    return inlier_mask, ranking_key


def _best_lift_candidate(
        candidates: list[tuple[np.ndarray, str]],
        observations_xy: np.ndarray,
        projection_matrices: np.ndarray,
        extrinsics_w2c: np.ndarray,
        reprojection_threshold_px: float,
) -> tuple[tuple[np.ndarray, str], np.ndarray] | None:
    best_candidate_and_inliers = None
    best_ranking_key = None
    for candidate in candidates:
        score = _score_lift_candidate(
            candidate,
            observations_xy,
            projection_matrices,
            extrinsics_w2c,
            reprojection_threshold_px,
        )
        if score is None:
            continue
        inlier_mask, ranking_key = score
        if best_ranking_key is None or ranking_key > best_ranking_key:
            best_candidate_and_inliers = (candidate, inlier_mask)
            best_ranking_key = ranking_key
    return best_candidate_and_inliers


def _lift_one_mvtap_track_point(
        source: ReconstructionSource,
        tracks_xy: np.ndarray,
        view_ids: np.ndarray,
        projection_matrices_by_local_view: np.ndarray,
        observed_local_view_indices: np.ndarray,
        frame_idx: int,
        track_id: int,
        reprojection_threshold_px: float,
        use_source_depth_candidates: bool,
) -> np.ndarray | None:
    observed_xy = tracks_xy[frame_idx, track_id, observed_local_view_indices]
    observed_projection_matrices = projection_matrices_by_local_view[observed_local_view_indices, frame_idx]
    observed_extrinsics_w2c = source.extrinsics_w2c[view_ids[observed_local_view_indices], frame_idx]

    candidates = _pairwise_triangulation_candidates(
        observed_xy,
        observed_projection_matrices,
        observed_extrinsics_w2c,
    )
    if use_source_depth_candidates:
        candidates.extend(_source_depth_candidates(
            source,
            tracks_xy,
            view_ids,
            observed_local_view_indices,
            frame_idx,
            track_id,
        ))
    if not candidates:
        return None

    best_candidate = _best_lift_candidate(
        candidates,
        observed_xy,
        observed_projection_matrices,
        observed_extrinsics_w2c,
        reprojection_threshold_px,
    )
    if best_candidate is None:
        return None
    (candidate_point_world, candidate_source), inlier_mask = best_candidate
    if int(np.sum(inlier_mask)) >= 2:
        return candidate_point_world.astype(np.float32)
    if candidate_source == "depth_map":
        # A one-view candidate is only valid when source depth supplied the ray depth.
        return candidate_point_world.astype(np.float32)
    return None


def lift_mvtap_tracks(
        source: ReconstructionSource,
        tracks_xy: np.ndarray,
        view_ids: np.ndarray,
        mvtap_visibility_mask: np.ndarray,
        reprojection_threshold_px: float,
        use_source_depth_candidates: bool = True,
):
    """Lift MV-TAP per-view 2D tracks into one world-space 3D track.

    MV-TAP predicts one 2D trajectory per local camera view. TAPVid-MV needs one
    3D trajectory, so each (frame, track) is solved independently:

    1. Build valid 2D observations. A view is "observed" for this frame/track
       when MV-TAP predicts visible, finite, in-bounds pixels in that view.
    2. Build each camera projection matrix P_v = K_v [R_v | t_v], mapping
       X_world to homogeneous image coordinates.
    3. Generate 3D candidates from every observed view pair using linear DLT:
       x * P_v[2] - P_v[0] and y * P_v[2] - P_v[1], solved by SVD. When
       enabled, also add one fallback candidate per observed view by
       backprojecting the source depth map at the predicted 2D point.
    4. Reproject each candidate into all observed views. A view is an inlier
       when reprojection error is below reprojection_threshold_px and the point
       is in front of that camera. Candidates are ranked by more inliers first,
       then lower median and mean inlier reprojection error.
    5. Return the best scored candidate. Triangulated candidates need at least
       two inlier views. Depth-backprojected candidates, when enabled, can be
       accepted with one inlier because the depth map already supplies the
       missing depth.

    Missing frames are intentionally left invalid. They remain non-finite in the
    saved camera-space arrays and therefore count as incorrect in PTS.
    """
    assert tracks_xy.shape[:3] == mvtap_visibility_mask.shape
    assert tracks_xy.shape[2] == len(view_ids)

    num_frames, num_tracks, _num_local_views, _ = tracks_xy.shape
    height, width = source.depths.shape[2:]
    # view_ids maps local MV-TAP view slots back to dataset camera ids.
    projection_matrices_by_local_view = source.intrinsics[view_ids] @ source.extrinsics_w2c[view_ids, :, :3, :]
    tracks_world = np.full((num_frames, num_tracks, 3), np.nan, dtype=np.float32)
    valid_world = np.zeros((num_frames, num_tracks), dtype=bool)

    valid_mvtap_observation = mvtap_visibility_mask.copy()
    valid_mvtap_observation &= np.isfinite(tracks_xy).all(axis=-1)
    valid_mvtap_observation &= (tracks_xy[..., 0] >= -0.5) & (tracks_xy[..., 0] < width - 0.5)
    valid_mvtap_observation &= (tracks_xy[..., 1] >= -0.5) & (tracks_xy[..., 1] < height - 0.5)

    for frame_idx in range(num_frames):
        for track_id in range(num_tracks):
            observed_local_view_indices = np.flatnonzero(valid_mvtap_observation[frame_idx, track_id])
            if observed_local_view_indices.size == 0:
                continue
            point_world = _lift_one_mvtap_track_point(
                source,
                tracks_xy,
                view_ids,
                projection_matrices_by_local_view,
                observed_local_view_indices,
                frame_idx,
                track_id,
                reprojection_threshold_px,
                use_source_depth_candidates,
            )
            if point_world is None:
                continue
            tracks_world[frame_idx, track_id] = point_world
            valid_world[frame_idx, track_id] = True
    return tracks_world, valid_world
