"""TAPVid-MV adapters for depth, calibration, pose, and point-map metrics.

The low-level metric formulas are vendored, with provenance, in
``intrinsics_metrics.py`` and ``pose_metrics.py``. This module defines the
TAPVid-MV evaluation protocol around those formulas:

* intrinsics use MapAnything's mean angular error between camera rays on a
  fixed grid, plus direct focal/principal-point diagnostics;
* extrinsics use VGGT's all-pairs relative-pose AUC protocol, deterministically
  capped for long videos and excluding pairs with zero GT baseline;
* depth uses the AbsRel and delta-1 formulas from ZoeDepth, after independently
  median-scaling every predicted frame to remove monocular scale ambiguity;
* point maps unproject predicted and GT depth with their respective cameras,
  then apply one sequence-level Sim(3) for multi-view geometry or one Sim(3)
  per independently reconstructed view before reporting metric 3D error.

All metrics operate on the exact in-memory ground truth used by tracking
evaluation. Invalid predicted depth is reported through coverage and is not
silently replaced with GT geometry.
"""

from __future__ import annotations

import numpy as np
import torch

from tapvidmv.dataloading import SequenceData
from tapvidmv.evaluation.intrinsics_metrics import (
    l2_distance_of_unit_ray_directions_to_angular_error,
)
from tapvidmv.evaluation.pose_metrics import (
    calculate_auc_np,
    closed_form_inverse_se3,
    rotation_angle,
    translation_angle,
)
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama

INTRINSICS_RAY_GRID_SIZE = 32
POSE_THRESHOLDS_DEG = (5, 15, 30)
POSE_MAX_PAIRS = 100_000
POSE_MIN_GT_BASELINE = 1e-6
POINTMAP_THRESHOLDS_M = tuple(0.01 * idx for idx in range(1, 11))


def _intrinsics_matrix(intrinsics: np.ndarray) -> np.ndarray:
    """Convert compact ``(fx, fy, cx, cy)`` or preserve a full 3x3 matrix."""
    if intrinsics.shape == (3, 3):
        return intrinsics.astype(np.float64, copy=False)
    assert intrinsics.shape == (4,)
    fx, fy, cx, cy = [float(value) for value in intrinsics]
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _unit_rays(intrinsics: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Backproject pixels to normalized unit camera rays."""
    intrinsics = _intrinsics_matrix(intrinsics)
    rays = np.stack(
        [
            (xy[:, 0] - intrinsics[0, 2]) / intrinsics[0, 0],
            (xy[:, 1] - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones(xy.shape[0], dtype=np.float64),
        ],
        axis=-1,
    )
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def compute_intrinsics_quality(
        sequence: SequenceData,
        estimated_intrinsics: np.ndarray,
) -> dict[str, float]:
    """Evaluate predicted intrinsics in their native image pixel frame."""
    ray_errors = []
    focal_errors = []
    principal_point_errors_px = []
    principal_point_errors_normalized = []
    num_total_frames = sequence.num_views * sequence.num_frames

    for view_idx, view in enumerate(sequence.views):
        height, width = view.image_hw
        xs = np.linspace(0.0, width - 1.0, INTRINSICS_RAY_GRID_SIZE)
        ys = np.linspace(0.0, height - 1.0, INTRINSICS_RAY_GRID_SIZE)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        xy = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)
        gt_intrinsics = _intrinsics_matrix(view.intrinsics)
        gt_rays = _unit_rays(gt_intrinsics, xy)

        for frame_idx in range(sequence.num_frames):
            pred_intrinsics = estimated_intrinsics[view_idx, frame_idx].astype(
                np.float64,
                copy=False,
            )
            if (
                    not np.isfinite(pred_intrinsics).all()
                    or pred_intrinsics[0, 0] <= 0.0
                    or pred_intrinsics[1, 1] <= 0.0
            ):
                continue
            pred_rays = _unit_rays(pred_intrinsics, xy)
            ray_l2 = np.linalg.norm(gt_rays - pred_rays, axis=-1)
            angular_error = l2_distance_of_unit_ray_directions_to_angular_error(
                torch.from_numpy(ray_l2)
            ).numpy()
            ray_errors.append(float(np.mean(angular_error)))
            focal_errors.append(float(np.mean([
                abs(pred_intrinsics[0, 0] - gt_intrinsics[0, 0]) / gt_intrinsics[0, 0],
                abs(pred_intrinsics[1, 1] - gt_intrinsics[1, 1]) / gt_intrinsics[1, 1],
            ])))
            principal_delta = pred_intrinsics[:2, 2] - gt_intrinsics[:2, 2]
            principal_point_errors_px.append(float(np.linalg.norm(principal_delta)))
            principal_point_errors_normalized.append(float(np.linalg.norm(
                principal_delta / np.array([width - 1.0, height - 1.0])
            )))

    if not ray_errors:
        return {"coverage": 0.0, "num_frames": 0}
    return {
        "ray_error_deg": float(np.mean(ray_errors)),
        "focal_rel_error": float(np.mean(focal_errors)),
        "principal_point_error_px": float(np.mean(principal_point_errors_px)),
        "principal_point_error_normalized": float(np.mean(principal_point_errors_normalized)),
        "coverage": float(len(ray_errors) / num_total_frames),
        "num_frames": int(len(ray_errors)),
    }


def _pair_indices(num_cameras: int, max_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all or a deterministic uniform sample of unordered camera pairs."""
    assert num_cameras >= 2
    num_pairs = num_cameras * (num_cameras - 1) // 2
    if num_pairs <= max_pairs:
        pair_ranks = np.arange(num_pairs, dtype=np.int64)
    else:
        pair_ranks = np.random.default_rng(72).choice(
            num_pairs,
            size=max_pairs,
            replace=False,
        )

    coefficient = 2 * num_cameras - 1
    pair_i = np.floor(
        (coefficient - np.sqrt(coefficient ** 2 - 8.0 * pair_ranks)) / 2.0
    ).astype(np.int64)
    row_start = pair_i * (2 * num_cameras - pair_i - 1) // 2
    too_high = row_start > pair_ranks
    pair_i[too_high] -= 1
    row_start = pair_i * (2 * num_cameras - pair_i - 1) // 2
    next_row_start = (pair_i + 1) * (2 * num_cameras - pair_i - 2) // 2
    too_low = next_row_start <= pair_ranks
    pair_i[too_low] += 1
    row_start = pair_i * (2 * num_cameras - pair_i - 1) // 2
    pair_j = pair_i + 1 + pair_ranks - row_start
    assert np.all(pair_i >= 0) and np.all(pair_i < pair_j)
    assert np.all(pair_j < num_cameras)
    return pair_i, pair_j


def compute_extrinsics_quality(
        sequence: SequenceData,
        estimated_extrinsics_w2c: np.ndarray,
        *,
        pair_mode: str,
) -> dict[str, float]:
    """Compute VGGT relative-pose metrics over camera/view-time pairs.

    ``pair_mode`` selects the pair population: "within" uses same-view pairs
    only (well-defined for monocular reconstructions, whose views are
    reconstructed independently), "cross" uses different-view pairs only (multi-view
    registration quality), and "all" uses every pair jointly (the blended
    metric; only meaningful for multi-view reconstructions).
    """
    assert pair_mode in ("within", "cross", "all")
    gt_w2c_per_view = np.stack(
        [view.extrinsics_w2c for view in sequence.views],
        axis=0,
    )
    assert gt_w2c_per_view.shape == estimated_extrinsics_w2c.shape
    if pair_mode == "within":
        groups = list(zip(gt_w2c_per_view, estimated_extrinsics_w2c))
        cross_only = False
    else:
        groups = [(
            gt_w2c_per_view.reshape(-1, 4, 4),
            estimated_extrinsics_w2c.reshape(-1, 4, 4),
        )]
        cross_only = pair_mode == "cross"

    rotation_error_groups = []
    translation_error_groups = []
    pair_cap = max(1, POSE_MAX_PAIRS // len(groups))
    for gt_w2c, pred_w2c in groups:
        if gt_w2c.shape[0] < 2:
            continue
        pair_i, pair_j = _pair_indices(gt_w2c.shape[0], pair_cap)
        if cross_only:
            num_frames = sequence.num_frames
            keep = (pair_i // num_frames) != (pair_j // num_frames)
            pair_i, pair_j = pair_i[keep], pair_j[keep]
            if pair_i.size == 0:
                continue
        gt = torch.from_numpy(gt_w2c.astype(np.float64, copy=False))
        pred = torch.from_numpy(pred_w2c.astype(np.float64, copy=False))
        relative_gt = gt[pair_i] @ closed_form_inverse_se3(gt[pair_j])
        relative_pred = pred[pair_i] @ closed_form_inverse_se3(pred[pair_j])
        valid = torch.linalg.norm(relative_gt[:, :3, 3], dim=-1) > POSE_MIN_GT_BASELINE
        relative_gt = relative_gt[valid]
        relative_pred = relative_pred[valid]
        if relative_gt.shape[0] == 0:
            continue
        rotation_error_groups.append(rotation_angle(
            relative_gt[:, :3, :3],
            relative_pred[:, :3, :3],
        ).numpy())
        translation_error_groups.append(translation_angle(
            relative_gt[:, :3, 3],
            relative_pred[:, :3, 3],
        ).numpy())
    if not rotation_error_groups:
        return {}

    rotation_errors = np.concatenate(rotation_error_groups)
    translation_errors = np.concatenate(translation_error_groups)
    joint_errors = np.maximum(rotation_errors, translation_errors)
    result = {
        "rotation_error_deg": float(np.mean(rotation_errors)),
        "translation_error_deg": float(np.mean(translation_errors)),
        "num_pairs": int(rotation_errors.size),
    }
    for threshold in POSE_THRESHOLDS_DEG:
        auc, _ = calculate_auc_np(
            rotation_errors,
            translation_errors,
            max_threshold=threshold,
        )
        result[f"auc_{threshold}"] = float(auc)
        result[f"rra_{threshold}"] = float(np.mean(rotation_errors < threshold))
        result[f"rta_{threshold}"] = float(np.mean(translation_errors < threshold))
        result[f"joint_{threshold}"] = float(np.mean(joint_errors < threshold))
    return result


def _sample_valid_flat(
        valid: np.ndarray,
        per_frame_cap: int,
        rng: np.random.Generator,
) -> np.ndarray:
    """Randomly cap valid flat pixel indices with the caller's fixed RNG."""
    flat = np.flatnonzero(valid.reshape(-1))
    if flat.size > per_frame_cap:
        flat = rng.choice(flat, size=per_frame_cap, replace=False)
    return flat


def compute_depth_quality(
        sequence: SequenceData,
        estimated_depths: np.ndarray,
) -> dict[str, float]:
    """Evaluate each depth frame independently after median scale alignment.

    The error formulas follow ZoeDepth's ``compute_errors`` implementation at
    https://github.com/isl-org/ZoeDepth/blob/d87f17b2f5fdcb174cf4fb115491f4a6c60de152/zoedepth/utils/misc.py#L159-L199.
    TAPVid-MV adds deterministic sampling and per-frame median scaling so the
    diagnostic remains meaningful for monocular methods without a shared
    metric scale or cross-view coordinate frame.
    """
    abs_rel_per_frame = []
    delta1_per_frame = []
    num_gt_pixels = 0
    num_overlap_pixels = 0
    num_samples = 0

    for view_idx, view in enumerate(sequence.views):
        assert view.depth is not None
        for frame_idx in range(sequence.num_frames):
            gt_depth = view.depth[frame_idx]
            pred_depth = estimated_depths[view_idx, frame_idx]
            gt_valid = np.isfinite(gt_depth) & (gt_depth > 0.0)
            valid = gt_valid & np.isfinite(pred_depth) & (pred_depth > 0.0)
            num_gt_pixels += int(np.count_nonzero(gt_valid))
            num_overlap_pixels += int(np.count_nonzero(valid))
            # delta1 is scored over every ground-truth pixel: a pixel with no
            # prediction fails the threshold, so partial coverage cannot buy
            # accuracy. abs_rel stays the standard mean over predicted pixels,
            # because a missing pixel has no defined relative error. Read the
            # two together with coverage.
            flat = np.flatnonzero(gt_valid.reshape(-1))
            if flat.size == 0:
                continue
            if not valid.any():
                delta1_per_frame.append(0.0)
                num_samples += int(flat.size)
                continue

            scale = np.median(gt_depth[valid]) / np.median(pred_depth[valid])
            gt = gt_depth.reshape(-1)[flat].astype(np.float64, copy=False)
            pred = pred_depth.reshape(-1)[flat].astype(np.float64, copy=False)
            predicted = valid.reshape(-1)[flat]
            assert np.isfinite(scale) and scale > 0.0
            pred = pred * scale
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.maximum(gt / pred, pred / gt)
                rel = np.abs(gt - pred) / gt
            abs_rel_per_frame.append(float(np.mean(rel[predicted])))
            delta1_per_frame.append(float(np.mean(np.where(predicted, ratio, np.inf) < 1.25)))
            num_samples += int(flat.size)

    if not delta1_per_frame:
        return {}
    return {
        "abs_rel": float(np.mean(abs_rel_per_frame)) if abs_rel_per_frame else float("nan"),
        "delta1": float(np.mean(delta1_per_frame)),
        "coverage": float(num_overlap_pixels / num_gt_pixels) if num_gt_pixels else 0.0,
        "num_frames": int(len(delta1_per_frame)),
        "num_points": num_samples,
    }


def _depth_points_world_from_flat(
        depth: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
        flat: np.ndarray,
        pointmap: np.ndarray | None = None,
) -> np.ndarray:
    """Return selected pixels as world points.

    With a point map the points are read straight out of it. Without one they
    are unprojected from depth, which assumes the depth and the intrinsics
    describe the same pinhole camera. Point-map methods do not always satisfy
    that, which is why they may supply the map itself.
    """
    if pointmap is not None:
        return pointmap.reshape(-1, 3)[flat].astype(np.float64, copy=False)
    width = depth.shape[1]
    ys, xs = np.divmod(flat, width)
    z = depth.reshape(-1)[flat].astype(np.float64, copy=False)
    intrinsics = _intrinsics_matrix(intrinsics)
    x = (xs.astype(np.float64) - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (ys.astype(np.float64) - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points_cam = np.stack([x, y, z], axis=-1)
    world_from_camera = np.linalg.inv(extrinsics_w2c.astype(np.float64, copy=False))
    return points_cam @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def _apply_sim3(
        points: np.ndarray,
        alignment: tuple[float, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Apply a row-vector Sim(3) alignment to 3D points."""
    scale, rotation, translation = alignment
    return float(scale) * (points @ rotation.T) + translation


def fit_pointmap_sim3_alignments(
        sequence: SequenceData,
        estimated_depths: np.ndarray,
        estimated_intrinsics: np.ndarray,
        estimated_extrinsics_w2c: np.ndarray,
        estimated_pointmaps: np.ndarray | None = None,
        *,
        is_multiview: bool,
) -> list[tuple[float, np.ndarray, np.ndarray] | None] | None:
    """Fit the pointmap-quality Sim(3) alignments, one per view group.

    Follows the pointmap-quality fit protocol exactly (same rng seed, caps,
    and iteration order), so the transforms match the alignments used by
    ``compute_pointmap_quality``. A shared multi-view reconstruction yields
    a single-element list; independently reconstructed views yield one entry
    per view. An entry is None when its group's depth overlap leaves fewer than
    three points. Returns None when GT depth is missing on any view.
    """
    if any(view.depth is None for view in sequence.views):
        return None
    num_view_frames = sequence.num_views * sequence.num_frames
    fit_cap = max(64, 200_000 // num_view_frames)
    fit_rng = np.random.default_rng(72)
    fit_samples = {}
    for view_idx, view in enumerate(sequence.views):
        for frame_idx in range(sequence.num_frames):
            pred_depth = estimated_depths[view_idx, frame_idx]
            gt_depth = view.depth[frame_idx]
            valid = (
                np.isfinite(gt_depth) & (gt_depth > 0.0)
                & np.isfinite(pred_depth) & (pred_depth > 0.0)
            )
            fit_samples[view_idx, frame_idx] = _sample_valid_flat(valid, fit_cap, fit_rng)
    view_groups = [range(sequence.num_views)] if is_multiview else [
        [view_idx] for view_idx in range(sequence.num_views)
    ]
    alignments: list[tuple[float, np.ndarray, np.ndarray] | None] = []
    for view_group in view_groups:
        fit_points_pred = []
        fit_points_gt = []
        for view_idx in view_group:
            view = sequence.views[view_idx]
            for frame_idx in range(sequence.num_frames):
                flat = fit_samples[view_idx, frame_idx]
                if flat.size == 0:
                    continue
                fit_points_pred.append(_depth_points_world_from_flat(
                    estimated_depths[view_idx, frame_idx],
                    estimated_intrinsics[view_idx, frame_idx],
                    estimated_extrinsics_w2c[view_idx, frame_idx],
                    flat,
                    None if estimated_pointmaps is None else estimated_pointmaps[view_idx, frame_idx],
                ))
                fit_points_gt.append(_depth_points_world_from_flat(
                    view.depth[frame_idx],
                    view.intrinsics,
                    view.extrinsics_w2c[frame_idx],
                    flat,
                ))
        if not fit_points_pred:
            alignments.append(None)
            continue
        source = np.concatenate(fit_points_pred, axis=0)
        target = np.concatenate(fit_points_gt, axis=0)
        if source.shape[0] < 3:
            alignments.append(None)
            continue
        scale, rotation, translation = align_umeyama(model=target, data=source)
        assert np.isfinite(scale) and scale > 0.0
        assert np.isfinite(rotation).all()
        assert np.isfinite(translation).all()
        alignments.append((
            float(scale), rotation.astype(np.float64), translation.astype(np.float64)))
    return alignments


def fit_global_pointmap_sim3(
        sequence: SequenceData,
        estimated_depths: np.ndarray,
        estimated_intrinsics: np.ndarray,
        estimated_extrinsics_w2c: np.ndarray,
        estimated_pointmaps: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Fit one sequence-level Sim(3) from predicted onto GT geometry.

    The one alignment ``fit_pointmap_sim3_alignments`` fits over all views
    jointly.
    Returns None when GT depth is missing or the depth overlap leaves fewer
    than three points.
    """
    alignments = fit_pointmap_sim3_alignments(
        sequence,
        estimated_depths,
        estimated_intrinsics,
        estimated_extrinsics_w2c,
        estimated_pointmaps,
        is_multiview=True,
    )
    return None if alignments is None else alignments[0]


def compute_pointmap_quality(
        sequence: SequenceData,
        estimated_depths: np.ndarray,
        estimated_intrinsics: np.ndarray,
        estimated_extrinsics_w2c: np.ndarray,
        estimated_pointmaps: np.ndarray | None = None,
        *,
        is_multiview: bool,
) -> dict[str, float]:
    """Evaluate Sim(3)-aligned world point maps at matched pixels."""
    alignments = fit_pointmap_sim3_alignments(
        sequence,
        estimated_depths,
        estimated_intrinsics,
        estimated_extrinsics_w2c,
        estimated_pointmaps,
        is_multiview=is_multiview,
    )
    assert alignments is not None
    eval_samples = {}
    num_gt_pixels = 0
    num_overlap_pixels = 0
    for view_idx, view in enumerate(sequence.views):
        assert view.depth is not None
        for frame_idx in range(sequence.num_frames):
            pred_depth = estimated_depths[view_idx, frame_idx]
            gt_depth = view.depth[frame_idx]
            gt_valid = np.isfinite(gt_depth) & (gt_depth > 0.0)
            valid = gt_valid & np.isfinite(pred_depth) & (pred_depth > 0.0)
            num_gt_pixels += int(np.count_nonzero(gt_valid))
            num_overlap_pixels += int(np.count_nonzero(valid))
            # Every ground-truth pixel is scored. Pixels the method left
            # unpredicted become infinite error below, so partial coverage
            # cannot buy accuracy.
            eval_samples[view_idx, frame_idx] = np.flatnonzero(gt_valid.reshape(-1))

    distances = []
    scales = []
    view_groups = [range(sequence.num_views)] if is_multiview else [
        [view_idx] for view_idx in range(sequence.num_views)
    ]
    for view_group, alignment in zip(view_groups, alignments):
        if alignment is None:
            continue
        scales.append(float(alignment[0]))

        for view_idx in view_group:
            view = sequence.views[view_idx]
            assert view.depth is not None
            for frame_idx in range(sequence.num_frames):
                pred_depth = estimated_depths[view_idx, frame_idx]
                gt_depth = view.depth[frame_idx]
                flat = eval_samples[view_idx, frame_idx]
                if flat.size == 0:
                    continue
                pred_points = _apply_sim3(
                    _depth_points_world_from_flat(
                        pred_depth,
                        estimated_intrinsics[view_idx, frame_idx],
                        estimated_extrinsics_w2c[view_idx, frame_idx],
                        flat,
                        None if estimated_pointmaps is None else estimated_pointmaps[view_idx, frame_idx],
                    ),
                    alignment,
                )
                gt_points = _depth_points_world_from_flat(
                    gt_depth,
                    view.intrinsics,
                    view.extrinsics_w2c[frame_idx],
                    flat,
                )
                pred_valid = (
                    np.isfinite(pred_depth) & (pred_depth > 0.0)
                ).reshape(-1)[flat]
                frame_distances = np.linalg.norm(pred_points - gt_points, axis=-1)
                distances.append(np.where(pred_valid, frame_distances, np.inf))
    if not distances:
        return {}

    distances = np.concatenate(distances)
    distances = np.where(np.isnan(distances), np.inf, distances)
    if distances.size == 0:
        return {}
    # Thresholds are scored over every ground-truth pixel, so an unpredicted
    # pixel (infinite distance) fails them. The mean error stays over
    # predicted pixels, since a missing pixel has no defined distance.
    within = {
        f"within_{int(round(threshold * 100.0))}cm": float(np.mean(distances < threshold))
        for threshold in POINTMAP_THRESHOLDS_M
    }
    predicted = np.isfinite(distances)
    return {
        "auc10cm": float(np.mean(list(within.values()))),
        "epe_m": float(np.mean(distances[predicted])) if predicted.any() else float("nan"),
        "coverage": float(num_overlap_pixels / num_gt_pixels) if num_gt_pixels else 0.0,
        "num_points": int(distances.size),
        "sim3_scale": float(np.median(scales)),
        "num_alignments": int(len(scales)),
        **within,
    }


def compute_reconstruction_metrics(
        sequence: SequenceData,
        estimated_depths: np.ndarray,
        estimated_intrinsics: np.ndarray,
        estimated_extrinsics_w2c: np.ndarray,
        estimated_pointmaps: np.ndarray | None = None,
        *,
        is_multiview: bool,
) -> dict[str, dict[str, float]]:
    """Compute every available reconstruction diagnostic for one sequence."""
    height, width = sequence.views[0].image_hw
    if estimated_pointmaps is not None:
        # A prediction directory can come from anywhere, so the sidecar is
        # checked here as well as at save time. A transposed raster with the
        # same pixel count would otherwise pair points with the wrong pixels.
        assert estimated_pointmaps.shape == estimated_depths.shape + (3,), (
            f"estimated_pointmap shape {estimated_pointmaps.shape} does not match "
            f"the depth sidecar {estimated_depths.shape}"
        )
        assert np.isfinite(estimated_pointmaps[estimated_depths > 0.0]).all(), (
            "estimated_pointmap has non-finite points where depth is valid"
        )
    assert estimated_intrinsics.shape == (
        sequence.num_views,
        sequence.num_frames,
        3,
        3,
    )
    assert estimated_extrinsics_w2c.shape == (
        sequence.num_views,
        sequence.num_frames,
        4,
        4,
    )
    assert np.isfinite(estimated_intrinsics).all()
    assert np.isfinite(estimated_extrinsics_w2c).all()

    result = {
        "intrinsics": compute_intrinsics_quality(sequence, estimated_intrinsics),
        # Gauge-consistent split: "within" is computable for every method
        # (same-view pairs / per-view alignment), "cross"/"all" only for
        # multi-view reconstructions that define one shared world frame.
        "extrinsics_within": compute_extrinsics_quality(
            sequence,
            estimated_extrinsics_w2c,
            pair_mode="within",
        ),
    }
    if is_multiview:
        result["extrinsics"] = compute_extrinsics_quality(
            sequence,
            estimated_extrinsics_w2c,
            pair_mode="all",
        )
        result["extrinsics_cross"] = compute_extrinsics_quality(
            sequence,
            estimated_extrinsics_w2c,
            pair_mode="cross",
        )
    else:
        # The blended name equals the within population when the views
        # are reconstructed independently.
        result["extrinsics"] = result["extrinsics_within"]
    assert estimated_depths.shape == (
        sequence.num_views,
        sequence.num_frames,
        height,
        width,
    )
    assert np.isfinite(estimated_depths).all()
    if all(view.depth is not None for view in sequence.views):
        result["depth"] = compute_depth_quality(sequence, estimated_depths)
        result["pointmap_within"] = compute_pointmap_quality(
            sequence,
            estimated_depths,
            estimated_intrinsics,
            estimated_extrinsics_w2c,
            estimated_pointmaps,
            is_multiview=False,
        )
        if is_multiview:
            result["pointmap_joint"] = compute_pointmap_quality(
                sequence,
                estimated_depths,
                estimated_intrinsics,
                estimated_extrinsics_w2c,
                estimated_pointmaps,
                is_multiview=True,
            )
        # The blended name equals the joint population for multi-view
        # geometry and the within-view population otherwise.
        result["pointmap"] = result["pointmap_joint"] if is_multiview else result["pointmap_within"]
    return {name: metrics for name, metrics in result.items() if metrics}
