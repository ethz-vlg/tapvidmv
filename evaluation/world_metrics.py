"""TAPVid-MV world-space metrics."""

from typing import Mapping, Optional

import numpy as np

from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama


def compute_tapvidmv_world_metrics(
        gt_visible: np.ndarray,
        gt_tracks: np.ndarray,
        pred_visible: np.ndarray | None,
        pred_tracks: np.ndarray,
        threshold_multiplier: float,
        scaling: str = 'median',
        query_t: Optional[np.ndarray] = None,
        geometry_sim3: Optional[tuple] = None,
) -> Mapping[str, float]:
    """Computes TAPVid-MV world-space metrics (Pts. Within Thresh, EPE).

    Tracks are compared in a single consistent world frame across all frames,
    weighted by the ground-truth union visibility (a point counts whenever it
    is visible in at least one view). Unlike the camera-space metrics, the
    distance threshold is fixed per sequence rather than depth-adaptive: the
    tolerance for pixel threshold delta is delta * threshold_multiplier
    meters, applied uniformly across all tracks and frames.

    Args:
      gt_visible: A boolean array of shape [t, n], where t is the number of
        frames and n is the number of tracks. True indicates that the point is
        visible in at least one view at that frame.
      gt_tracks: Ground truth world-space tracks, of shape [t, n, 3].
      pred_visible: A boolean array of predicted global (view-independent)
        visibility, in the same format as gt_visible, or None when the
        method predicts no visibility. Used only for occlusion_accuracy
        (NaN when None); position scores and alignment statistics never
        depend on it.
      pred_tracks: Predicted world-space tracks, in the same format and frame
        as gt_tracks.
      threshold_multiplier: Per-sequence threshold scale, in meters per pixel:
        the median over queries of ground-truth query-point depth divided by
        the focal length of the query view. Multiplied by each pixel threshold
        in {1, 2, 4, 8, 16} to obtain the world-space distance tolerance.
      scaling: How to align the predicted tracks to the ground truth before
        computing errors. Every statistic below is estimated over GT-visible
        points with finite predictions.
        Possible options are "median" (one global scale factor from the ratio
        of median ground-truth to median predicted point norms; default),
        "mean" (same, but using the Euclidean mean), "median_on_queries" and
        "mean_on_queries" (same statistics restricted to each track's query
        frame), "per_track_median" (an independent scale factor per track from
        that track's median norm ratio, falling back to the global median
        factor for unsupported tracks), "umeyama" (one global Sim(3) fitted on
        all supported track points), "umeyama_geometry" (a caller-provided
        Sim(3) fitted on the method's reconstruction geometry rather than its
        tracks), and "none" (don't rescale points at all).
      query_t: Query frame index per track, of shape [n]. Only needed if
        scaling is "median_on_queries" or "mean_on_queries".
      geometry_sim3: A ``(scale, rotation, translation)`` triple mapping
        predicted world points onto the ground-truth world frame. Required
        exactly when scaling is "umeyama_geometry".

    Returns:
        A dict with the following keys:

        average_pts_within_thresh: average across pts_within_{x}.
        epe: Euclidean end-point error, the mean distance between prediction
          and ground truth over ground-truth-visible points.
        pts_within_{x} for x in [1, 2, 4, 8, 16]: Fraction of points within
          x * threshold_multiplier meters of the ground truth, among points
          visible in at least one view.
    """
    num_frames, num_tracks = gt_visible.shape
    assert gt_visible.dtype == np.bool_
    if pred_visible is not None:
        assert pred_visible.dtype == np.bool_
        assert pred_visible.shape == (num_frames, num_tracks)
    assert gt_tracks.shape == (num_frames, num_tracks, 3)
    assert pred_tracks.shape == (num_frames, num_tracks, 3)
    assert threshold_multiplier > 0.0
    assert np.any(gt_visible)

    finite_prediction = np.isfinite(pred_tracks).all(axis=-1)
    # Alignment statistics use GT visibility and finite predictions only,
    # matching the camera-space shared scale factors: predicted visibility
    # must not influence geometry scores (and an all-invisible prediction
    # must not crash the scale estimate).
    support = gt_visible & finite_prediction

    if scaling == 'none':
        aligned_tracks = pred_tracks
    elif scaling in ('umeyama', 'umeyama_geometry'):
        if scaling == 'umeyama':
            assert geometry_sim3 is None
            assert np.count_nonzero(support) >= 3
            scale, rotation, translation = align_umeyama(
                model=gt_tracks[support].astype(np.float64),
                data=pred_tracks[support].astype(np.float64),
            )
        else:
            assert geometry_sim3 is not None
            scale, rotation, translation = geometry_sim3
        rotation = np.asarray(rotation, dtype=np.float64)
        translation = np.asarray(translation, dtype=np.float64)
        assert np.isfinite(scale) and scale > 0.0
        assert np.isfinite(rotation).all() and np.isfinite(translation).all()
        aligned_tracks = float(scale) * (pred_tracks @ rotation.T) + translation
    else:
        pred_norms = np.sqrt(np.maximum(1e-12, np.sum(np.square(pred_tracks), axis=-1)))
        gt_norms = np.sqrt(np.maximum(1e-12, np.sum(np.square(gt_tracks), axis=-1)))
        nan_mat = np.full(pred_norms.shape, np.nan)
        pred_norms = np.where(~support, nan_mat, pred_norms)
        gt_norms = np.where(~support, nan_mat, gt_norms)
        if scaling in ('median_on_queries', 'mean_on_queries'):
            track_ids = np.arange(num_tracks)
            pred_norms = pred_norms[query_t, track_ids]
            gt_norms = gt_norms[query_t, track_ids]
        assert np.any(np.isfinite(gt_norms))
        if scaling == 'per_track_median':
            global_factor = np.nanmedian(gt_norms) / np.nanmedian(pred_norms)
            assert np.isfinite(global_factor) and global_factor > 0.0
            track_factors = np.full(num_tracks, global_factor)
            has_support = np.isfinite(pred_norms).any(axis=0)
            if np.any(has_support):
                ratios = (
                    np.nanmedian(gt_norms[:, has_support], axis=0)
                    / np.nanmedian(pred_norms[:, has_support], axis=0)
                )
                usable = np.isfinite(ratios) & (ratios > 0.0)
                track_factors[has_support] = np.where(
                    usable, ratios, global_factor
                )
            aligned_tracks = track_factors[None, :, None] * pred_tracks
        else:
            if scaling in ('median', 'median_on_queries'):
                scale_factor = np.nanmedian(gt_norms) / np.nanmedian(pred_norms)
            elif scaling in ('mean', 'mean_on_queries'):
                scale_factor = np.nanmean(gt_norms) / np.nanmean(pred_norms)
            else:
                raise ValueError('Unknown scaling:' + scaling)
            assert np.isfinite(scale_factor) and scale_factor > 0.0
            aligned_tracks = scale_factor * pred_tracks

    distances = np.linalg.norm(aligned_tracks - gt_tracks, axis=-1)
    distances = np.where(finite_prediction, distances, np.inf)
    visible_weights = gt_visible.astype(np.float64)
    count_visible_points = np.sum(visible_weights)

    metrics = {}
    # Global occlusion accuracy: predicted view-independent visibility against
    # the GT any-view union, scored TAP-Vid-style over non-query frames. It is
    # independent of the scaling and of any geometry, and is reported here so
    # every world-family method has one visibility diagnostic.
    if query_t is not None:
        if pred_visible is None:
            # No predicted visibility exists; NaN rather than scoring a
            # fabricated constant.
            metrics['occlusion_accuracy'] = float('nan')
        else:
            evaluation_points = (
                np.arange(num_frames)[:, None] != query_t[None, :]
            )
            metrics['occlusion_accuracy'] = float(
                np.mean((pred_visible == gt_visible)[evaluation_points])
            )
    all_frac_within = []
    for thresh in [1, 2, 4, 8, 16]:
        within_dist = distances < thresh * threshold_multiplier
        frac_correct = (
                np.sum(within_dist * visible_weights) / count_visible_points
        )
        metrics['pts_within_' + str(thresh)] = frac_correct
        all_frac_within.append(frac_correct)

    ordered_metrics = {
        'average_pts_within_thresh': np.mean(all_frac_within),
        'epe': np.mean(distances[gt_visible]),
    }
    if 'occlusion_accuracy' in metrics:
        ordered_metrics['occlusion_accuracy'] = metrics['occlusion_accuracy']
    for thresh in [1, 2, 4, 8, 16]:
        ordered_metrics['pts_within_' + str(thresh)] = metrics['pts_within_' + str(thresh)]
    return ordered_metrics
