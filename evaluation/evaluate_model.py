"""Compute multi-view metrics on the saved outputs of a TAPVid-MV model."""

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import tqdm
from absl import app
from absl import flags
from absl import logging
from omegaconf import OmegaConf
from rich.console import Console

from tapvidmv import dataloading
from tapvidmv.evaluation import metrics
from tapvidmv.evaluation import world_metrics
from tapvidmv.evaluation.reconstruction_metrics import compute_reconstruction_metrics
from tapvidmv.evaluation.reconstruction_metrics import fit_global_pointmap_sim3
from tapvidmv.evaluation.tapvid2d_metrics import compute_tapvid_metrics
from tapvidmv.predictors.reconstruction_sources import RECONSTRUCTION_SOURCES
from tapvidmv.predictors.reconstruction_sources import load_cached_reconstruction_source
from tapvidmv.splits import tapvidmv_splits

TAPVID2D_EVAL_RESOLUTION = 256.0
TAPVID2D_LOCATION_KEYS = {
    "average_pts_within_thresh",
    "pts_within_1",
    "pts_within_2",
    "pts_within_4",
    "pts_within_8",
    "pts_within_16",
}
SHARED_VGGT_PREDICTOR_TYPES = {
    "reconstruction_conditioned",
    "lapa",
    "mvtap_multiview_query",
    "mvtap_oracle_multitimestep_query",
    "mvtap_oracle_multiview_query",
    "mvtap_oracle_multitimestep_query_no_depth",
    "mvtap_oracle_multiview_query_no_depth",
}

_TAPVIDMV_DIR = flags.DEFINE_string(
    'tapvidmv_dir',
    'tapvidmv_dataset/',
    'Path to ground truth dataset folder. Should contain subfolders for each '
    'data source (e.g. waymo, harmony4d, droid).',
)

_TAPVIDMV_PREDICTIONS = flags.DEFINE_string(
    'tapvidmv_predictions',
    'tapvidmv_predictions/',
    'Path to predictions folder. Should contain per-data-source subfolders, '
    'each with per-sequence directories holding evaluator-ready prediction arrays.',
)

_DEPTH_SCALINGS = flags.DEFINE_list(
    'depth_scalings',
    ['median'],
    'Depth scaling strategies to evaluate '
    '(supported: median, median_on_queries, mean, per_trajectory, none).',
)

_WORLD_SCALINGS = flags.DEFINE_list(
    'world_scalings',
    ['median'],
    'World-space alignment strategies to evaluate '
    '(median, mean, median_on_queries, mean_on_queries, per_track_median, '
    'umeyama, umeyama_geometry, none).',
)

_DATA_SOURCES_TO_EVALUATE = flags.DEFINE_list(
    'data_sources_to_evaluate',
    ['waymo', 'harmony4d'],
    'Which data source subsets to evaluate.',
)

_DEBUG = flags.DEFINE_boolean(
    'debug',
    False,
    'Evaluate only one sequence per data source.',
)

_AVERAGE_OVER_VIEWS = flags.DEFINE_boolean(
    'average_over_views',
    True,
    'If True, average metrics across views within each sequence.',
)

_AVERAGE_OVER_SEQUENCES = flags.DEFINE_boolean(
    'average_over_sequences',
    True,
    'If True, average metrics across sequences within each data source.',
)

_METRIC_EVAL_RESOLUTION = flags.DEFINE_integer(
    'metric_eval_resolution',
    256,
    'Smallest-side resolution used for intrinsics rescaling.',
)

_PREVIEW_ROOT = flags.DEFINE_string(
    'preview_root',
    'tapvidmv_predictions/previews/',
    'Root where per-sequence metrics.json files are written for reports/previews.',
)

_RESOLUTION = flags.DEFINE_string(
    'resolution', '512',
    'Evaluation resolution: long side in pixels, or "native". Must match the '
    'resolution the predictions were computed at.',
)

_VIEW_SUBSET = flags.DEFINE_string(
    'view_subset', '',
    "Views-scaling study: 'A:k' evaluates only view A's queries with the k views nearest to A (must match the prediction run).",
)
_SEQUENCES = flags.DEFINE_list(
    'sequences',
    [],
    'Optional subset of split sequence names to evaluate. Empty evaluates the '
    'full split. Subset previews are NOT comparable to full-split previews.',
)


def world_to_camera(
        tracks_xyz: np.ndarray,
        extrinsics_w2c: np.ndarray,
) -> np.ndarray:
    """Transform world-space tracks to camera-space.

    Args:
      tracks_xyz: (T, N, 3) world-space 3D point tracks.
      extrinsics_w2c: (T, 4, 4) per-frame world-to-camera transforms.

    Returns:
      (T, N, 3) camera-space 3D point tracks.
    """
    R = extrinsics_w2c[:, :3, :3]
    t = extrinsics_w2c[:, :3, 3]
    return (R[:, np.newaxis] @ tracks_xyz[..., np.newaxis]).squeeze(-1) + t[:, np.newaxis, :]


def camera_to_pixel(points_cam: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-space points and return pixel coordinates plus depth."""
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    z = points_cam[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        x = fx * points_cam[..., 0] / z + cx
        y = fy * points_cam[..., 1] / z + cy
    return np.stack([x, y], axis=-1).astype(np.float32), z.astype(np.float32)


def _load_reconstruction_arrays(
        sequence: dataloading.SequenceData,
        pred_dir: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None:
    """Load saved geometry or the exact shared reconstruction source used.

    Shared-source sidecars (VGGT-Omega, VGGT, Pi3, Pi3X) are intentionally not
    duplicated in every method's prediction directory; predictor metadata
    identifies the shared sequence reconstruction instead. Whether the saved geometry forms one scene is
    derived from the tracking contract: cross-view track support comes exactly
    from a view-consistent geometry source, so ``supports_cross_view_tracking``
    also decides between one sequence-level alignment and per-view alignments
    (world-only methods imply one shared frame).
    """
    pred_path = Path(pred_dir)
    estimated_depth_path = pred_path / "estimated_depth.npy"
    estimated_intrinsics_path = pred_path / "estimated_intrinsics.npy"
    estimated_extrinsics_path = pred_path / "estimated_extrinsics_w2c.npy"
    reconstruction_paths = (estimated_depth_path, estimated_intrinsics_path)
    if any(path.exists() for path in reconstruction_paths):
        geometry_paths = (*reconstruction_paths, estimated_extrinsics_path)
        missing = [path for path in geometry_paths if not path.exists()]
        assert not missing, f"Incomplete estimated-geometry sidecars in {pred_path}: {missing}"
        supports_path = pred_path / "supports_cross_view_tracking.npy"
        is_multiview = bool(np.load(supports_path)) if supports_path.exists() else True
        pointmap_path = pred_path / "estimated_pointmap.npy"
        return (
            np.load(estimated_depth_path),
            np.load(estimated_intrinsics_path),
            np.load(estimated_extrinsics_path),
            is_multiview,
            np.load(pointmap_path) if pointmap_path.exists() else None,
        )

    config_path = pred_path / "config.yaml"
    if not config_path.exists():
        return None
    config = OmegaConf.load(config_path)
    source_name = OmegaConf.select(config, "predictor.reconstruction_source")
    if source_name is None or str(source_name) == "gt":
        return None
    source_name = str(source_name)
    assert source_name in RECONSTRUCTION_SOURCES, source_name
    vggt_mode = OmegaConf.select(config, "predictor.vggt_mode")
    if vggt_mode is None:
        predictor_type = OmegaConf.select(config, "predictor.predictor_type")
        assert predictor_type in SHARED_VGGT_PREDICTOR_TYPES, (
            f"Predictor {predictor_type!r} must declare how its shared "
            "reconstruction-source geometry is constructed"
        )
    elif vggt_mode != "repo reconstruction source over all timesteps":
        return None

    cache_root = pred_path.parent.parent.parent / "_reconstruction_cache"
    source = load_cached_reconstruction_source(source_name, sequence, cache_root)
    if source is None:
        raise FileNotFoundError(
            f"Missing valid {source_name} reconstruction cache for {sequence.root}: "
            f"{cache_root / source_name / sequence.root.parent.name / (sequence.root.name + '.npz')}"
        )
    if estimated_extrinsics_path.exists():
        saved_extrinsics = np.load(estimated_extrinsics_path)
        assert saved_extrinsics.shape == source.extrinsics_w2c.shape
        # The source forwards are not bit-reproducible, so a regenerated
        # source cache can differ from the one the predictions consumed. Mixing
        # the current cache with predictions made against the old one would
        # report geometry-dependent metrics for a combination that never
        # existed, so skip them instead: tracking metrics stay valid, and the
        # diagnostics come back after re-predicting against the new cache.
        max_diff = float(np.max(np.abs(saved_extrinsics - source.extrinsics_w2c)))
        if max_diff > 1e-4:
            print(
                f"WARNING: reconstruction cache differs from the extrinsics "
                f"saved with the predictions (max abs diff {max_diff:.3g}) for "
                f"{pred_dir}; skipping geometry-dependent metrics."
            )
            return None
    return source.depths, source.intrinsics, source.extrinsics_w2c, True, None


def _compute_tapvid2d_metrics(
        *,
        gt_tracks_xy: np.ndarray,
        gt_visibility: np.ndarray,
        pred_tracks_xy: np.ndarray,
        pred_visibility: np.ndarray | None,
        query_t: np.ndarray,
        image_hw: tuple[int, int],
) -> dict[str, float]:
    """Adapt one target view to the official TAP-Vid strided protocol."""
    num_frames, num_tracks, _ = gt_tracks_xy.shape
    assert gt_visibility.shape == (num_frames, num_tracks)
    assert pred_tracks_xy.shape == (num_frames, num_tracks, 2)
    assert query_t.shape == (num_tracks,)
    assert num_frames > 1

    evaluation_points = np.arange(num_frames)[None, :] != query_t[:, None]
    if not np.any(gt_visibility.T & evaluation_points):
        return {}

    height, width = image_hw
    scale_xy = np.array(
        [TAPVID2D_EVAL_RESOLUTION / width, TAPVID2D_EVAL_RESOLUTION / height],
        dtype=np.float32,
    )
    gt_tracks = gt_tracks_xy.transpose(1, 0, 2) * scale_xy
    pred_tracks = pred_tracks_xy.transpose(1, 0, 2) * scale_xy
    # A non-finite position is a missing prediction: substituting a far-away
    # point makes it fail every distance threshold. The visibility channel is
    # scored exactly as saved (matching the 3D metrics below); a method that
    # claims "visible" without a finite position therefore earns a false
    # positive rather than a rewritten occlusion claim.
    finite_prediction = np.isfinite(pred_tracks).all(axis=-1)
    pred_tracks = np.where(finite_prediction[..., None], pred_tracks, 1e9)

    gt_occluded = np.logical_not(gt_visibility.T)
    if pred_visibility is None:
        pred_occluded = np.zeros_like(gt_occluded)
    else:
        assert pred_visibility.shape == (num_frames, num_tracks)
        pred_occluded = np.logical_not(pred_visibility.T)

    track_ids = np.arange(num_tracks)
    query_xy = gt_tracks[track_ids, query_t]
    query_points = np.stack(
        [query_t, query_xy[:, 1], query_xy[:, 0]],
        axis=-1,
    ).astype(np.float32)
    result = compute_tapvid_metrics(
        query_points=query_points[None],
        gt_occluded=gt_occluded[None],
        gt_tracks=gt_tracks[None],
        pred_occluded=pred_occluded[None],
        pred_tracks=pred_tracks[None],
        query_mode="strided",
    )
    result = {
        name: float(np.asarray(value).reshape(-1)[0])
        for name, value in result.items()
    }
    if pred_visibility is None:
        result = {
            name: value
            for name, value in result.items()
            if name in TAPVID2D_LOCATION_KEYS
        }
    return result


# Buckets and blocks that a view can lack by construction: a view with no
# query-view evaluation point has no query_view block, a view where a bucket is
# never visible has no bucket at all, and a bucket visible only at its query
# frames has 3D metrics but no tapvid2d block. Averaging the remaining views is
# the intended semantics; every other missing key is a computation failure.
STRUCTURAL_VIEW_KEYS = frozenset({"query_view", "non_query_view", "tapvid2d"})


def get_average_over_metrics(
        list_of_metrics: list[dict],
        allow_partial_keys: frozenset[str] = frozenset(),
) -> dict:
    """Average matching nested metric dictionaries.

    A key must be present either in every dictionary or in none: averaging a
    key over a strict subset would silently bias the mean toward the items
    where the metric happened to be computable (for example sequences whose
    umeyama_geometry fit succeeded), while the reported sequence count still
    suggests the full set.

    Keys in ``allow_partial_keys`` may be present in a strict subset and are
    averaged over that subset, at this level and below. This is for structural
    absence rather than computation failure: a view without any query-view
    evaluation point has no query_view block by construction, and a bucket
    visible only at its query frames has 3D metrics but no tapvid2d block,
    so excluding them from the view average is the intended semantics, not a
    bias.
    """
    assert list_of_metrics and not any(not metric_dict for metric_dict in list_of_metrics)
    avg = {}
    keys = []
    for metric_dict in list_of_metrics:
        keys.extend(key for key in metric_dict if key not in keys)
    for key in keys:
        values = [metric_dict[key] for metric_dict in list_of_metrics if key in metric_dict]
        if len(values) != len(list_of_metrics) and key not in allow_partial_keys:
            raise ValueError(
                f"Metric key {key!r} is present in {len(values)}/{len(list_of_metrics)} "
                "aggregated dictionaries; averaging over the subset would be "
                "silently biased. Regenerate the metrics so the key is present "
                "for every item, or remove it everywhere."
            )
        if isinstance(values[0], dict):
            avg[key] = get_average_over_metrics(values, allow_partial_keys=allow_partial_keys)
        else:
            avg[key] = np.mean(values)
    return avg


def metrics_to_jsonable(value):
    """Recursively convert NumPy metric values to JSON-native objects."""
    if isinstance(value, dict):
        return {key: metrics_to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [metrics_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return metrics_to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hash_array(hasher, name: str, value: np.ndarray) -> str:
    """Add a compact shape-, dtype-, and content-sensitive array hash."""
    array = np.ascontiguousarray(value)
    digest = hashlib.sha1()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    part = digest.hexdigest()[:12]
    hasher.update(name.encode())
    hasher.update(str(array.shape).encode())
    hasher.update(str(array.dtype).encode())
    hasher.update(part.encode())
    return part


def _sequence_label_metadata_from_arrays(
        *,
        sequence_name: str,
        tracks_xyz: np.ndarray,
        queries_xytv: np.ndarray,
        views: list[dict],
) -> dict:
    """Describe and hash exactly the labels consumed for one sequence."""
    hasher = hashlib.sha1()
    view_parts = []
    query_part = _hash_array(hasher, "queries_xytv", queries_xytv)
    tracks_part = _hash_array(hasher, "tracks_xyz", tracks_xyz)
    for view in views:
        view_hasher = hashlib.sha1()
        view_hasher.update(str(view["view_id"]).encode())
        view_hasher.update(str(view["image_hw"]).encode())
        intr_part = _hash_array(view_hasher, "intrinsics", view["intrinsics"])
        extr_part = _hash_array(view_hasher, "extrinsics_w2c", view["extrinsics_w2c"])
        vis_part = _hash_array(view_hasher, "visibility", view["visibility"])
        depth = view.get("depth")
        if depth is None:
            depth_part = "none"
        else:
            # Reconstruction metrics consume GT depth, so the hash must cover
            # it. A deterministic stride caps hashing cost on 2,000-frame
            # clips; full-array moments (sum, min, max, non-finite count)
            # additionally catch edits at unsampled pixels.
            view_hasher.update(str(depth.shape).encode())
            stride = max(1, depth.size // 4_000_000)
            depth_part = _hash_array(view_hasher, "depth", depth.reshape(-1)[::stride])
            finite_depth = depth[np.isfinite(depth)]
            moments = (
                float(np.sum(finite_depth, dtype=np.float64)),
                float(np.min(finite_depth)) if finite_depth.size else 0.0,
                float(np.max(finite_depth)) if finite_depth.size else 0.0,
                int(depth.size - finite_depth.size),
            )
            view_hasher.update(repr(moments).encode())
        view_hash = view_hasher.hexdigest()[:12]
        hasher.update(view_hash.encode())
        view_parts.append(
            f'view{view["view_id"]}:hw={view["image_hw"]},intr={intr_part},extr={extr_part},'
            f'vis={vis_part},depth={depth_part}'
        )
    label_hash = hasher.hexdigest()[:12]
    text = (
        f"T={tracks_xyz.shape[0]},N={tracks_xyz.shape[1]},V={len(views)},"
        f"queries={query_part},tracks={tracks_part},views=[{';'.join(view_parts)}]"
    )
    return {
        "label_hash": label_hash,
        "label_text": text,
        "num_frames": int(tracks_xyz.shape[0]),
        "num_tracks": int(tracks_xyz.shape[1]),
        "num_views": len(views),
        "sequence_name": sequence_name,
    }


def sequence_label_metadata(sequence: dataloading.SequenceData) -> dict:
    """Build reproducibility metadata from the in-memory evaluation labels."""
    return _sequence_label_metadata_from_arrays(
        sequence_name=sequence.root.name,
        tracks_xyz=sequence.tracks_xyz,
        queries_xytv=sequence.queries_xytv,
        views=[
            {
                "view_id": view.view_id,
                "image_hw": view.image_hw,
                "intrinsics": view.intrinsics,
                "extrinsics_w2c": view.extrinsics_w2c,
                "visibility": view.visibility,
                "depth": view.depth,
            }
            for view in sequence.views
        ],
    )


def evaluate_sequence(
        sequence: dataloading.SequenceData,
        pred_dir: str,
        depth_scalings: list[str],
        world_scalings: Sequence[str] = ('median',),
        metric_eval_resolution: int = 256,
) -> dict:
    """Evaluate one multi-view sequence across all views.

    Expected directory layout::

      Ground truth (loaded into ``sequence``):
        tracks_xyz.npy          (T, N, 3)   world-space point tracks
        queries_xytv.npy        (N, 4)      sequence-level queries (x, y, t, view)
        <view_id>/              view_id is 0-indexed: "0", "1", ...
          images_jpeg_bytes.npy (T,)        JPEG-encoded frames
          intrinsics.npy        (4,)        (fx, fy, cx, cy)
          extrinsics_w2c.npy    (T, 4, 4)   world-to-camera transforms
          visibility.npy        (T, N)      bool visibility per frame/track

      Predictions (pred_dir/), grouped into two families of which at least one
      must be present. Camera-space family (per-view methods):
        tracks_xy_pixelspace.npy    (T, N, V, 2) per-view predicted pixels
        tracks_xyz_cameraspace.npy  (T, N, V, 3) per-view predicted camera-space tracks
        supports_cross_view_tracking.npy ()          bool, whether All/NQV metrics are valid
        visibility_perview.npy      (T, N, V)    per-view predicted visibility (optional)
      World-space family (consistent-world-frame methods):
        tracks_xyz_worldspace.npy   (T, N, 3)    predicted world-space tracks
        visibility_global.npy       (T, N)       predicted global visibility (optional)
      Optional estimated-geometry sidecars:
        estimated_depth.npy         (V, T, H, W) predicted depth
        estimated_pointmap.npy      (V, T, H, W, 3) optional world points per pixel
        estimated_intrinsics.npy    (V, T, 3, 3) predicted intrinsics
        estimated_extrinsics_w2c.npy (V, T, 4, 4) predicted w2c poses; when
            world tracks are present, they use this estimated world frame

    Predicted tracks may contain non-finite values where a method emits no
    prediction (missing predictions); the metrics tolerate these, so this
    function does not assert finiteness on the predicted tracks themselves.

    Args:
      sequence: Loaded GT sequence.
      pred_dir: Prediction directory containing the evaluator-ready arrays of
          at least one prediction family.
      depth_scalings: Scaling strategies for the per-view camera-space metrics.
      world_scalings: Rescaling strategies for the world-space metrics.
      metric_eval_resolution: Smallest-side resolution for intrinsics rescaling.

    Returns:
      Evaluation payload with metadata from the exact loaded sequence used for
      metrics, plus both prediction families' results. Keys:
        "metrics": list of per-target-view camera-space metric dicts, each
            mapping ``track_bucket -> protocol_or_scaling -> metrics``. The
            ``tapvid2d`` protocol is unscaled; other keys are camera-space 3D
            depth-scaling strategies.
            (an entry is empty when that target view has no evaluable support;
            the list is empty when no camera-space prediction family is present).
        "metadata": GT-hash metadata for the exact loaded sequence.
        "reconstruction": depth, intrinsics, extrinsics, and point-map
            diagnostics from embedded geometry or the exact shared source cache.
        "scale_factors": list, one entry per view, of the shared per-view
            ``{scaling_name: float}`` depth-scale factors (empty list when no
            camera-space prediction family is present).
        "world": ``scaling_name -> {metric_name: value}`` world-space metrics
            (empty dict when no world-space prediction family is present).
    """
    assert world_scalings
    supported_depth_scalings = {"none", "median", "mean", "median_on_queries", "per_trajectory"}
    unsupported = [s for s in depth_scalings if s not in supported_depth_scalings]
    assert not unsupported, (
        f"Unsupported depth scalings {unsupported}; "
        f"supported: {sorted(supported_depth_scalings)}"
    )
    tracks_xyz = sequence.tracks_xyz

    num_views = sequence.num_views
    num_frames, num_tracks, _ = tracks_xyz.shape
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)

    camera_paths = [
        os.path.join(pred_dir, filename)
        for filename in (
            'tracks_xy_pixelspace.npy',
            'tracks_xyz_cameraspace.npy',
            'supports_cross_view_tracking.npy',
        )
    ]
    world_paths = [
        os.path.join(pred_dir, filename)
        for filename in ('tracks_xyz_worldspace.npy',)
    ]
    if any(os.path.exists(path) for path in camera_paths):
        missing = [path for path in camera_paths if not os.path.exists(path)]
        assert not missing, f'Incomplete camera-space prediction family: {missing}'
    if any(os.path.exists(path) for path in world_paths):
        missing = [path for path in world_paths if not os.path.exists(path)]
        assert not missing, f'Incomplete world-space prediction family: {missing}'
    has_camera_prediction = all(os.path.exists(path) for path in camera_paths)
    has_world_prediction = all(os.path.exists(path) for path in world_paths)
    assert has_camera_prediction or has_world_prediction

    # Cross-resolution scoring compares pixels at different scales; refuse
    # predictions that do not state their resolution.
    config_path = os.path.join(pred_dir, 'config.yaml')
    assert os.path.exists(config_path), f'{pred_dir} has no config.yaml'
    run_config = OmegaConf.load(config_path)
    recorded = OmegaConf.select(run_config, 'run.resolution')
    assert recorded is not None, (
        f'{pred_dir} records no resolution in config.yaml; every evaluated '
        'prediction must state the resolution it was computed at')
    if not flags.FLAGS.is_parsed():
        # Library callers reach this check without a CLI; flag defaults apply.
        flags.FLAGS(['evaluate_model'])
    assert str(recorded) == str(_RESOLUTION.value), (
        f'prediction computed at resolution {recorded}, '
        f'evaluation running at {_RESOLUTION.value}')
    # A view subset changes which cameras the arrays describe, so a prediction
    # that states one must be scored with the same one.
    recorded_subset = OmegaConf.select(run_config, 'run.view_subset')
    if recorded_subset is not None:
        assert str(recorded_subset or '') == str(_VIEW_SUBSET.value or ''), (
            f'prediction computed with view subset {recorded_subset!r}, '
            f'evaluation running with {_VIEW_SUBSET.value!r}')

    if has_camera_prediction:
        supports_cross_view_tracking_array = np.load(camera_paths[2])
        assert supports_cross_view_tracking_array.shape == ()
        assert supports_cross_view_tracking_array.dtype == np.bool_
        supports_cross_view_tracking = bool(supports_cross_view_tracking_array)

    per_view_metrics = []
    per_view_scale_factors = []
    if has_camera_prediction:
        pred_xy_all = np.load(os.path.join(pred_dir, 'tracks_xy_pixelspace.npy'))
        pred_tracks_cam_all = np.load(os.path.join(pred_dir, 'tracks_xyz_cameraspace.npy'))
        # A method without per-view visibility reports its single estimate for
        # every view (monocular trackers: the query view's), and is scored on it
        # in every view like any other prediction.
        pred_visibility_global_path = os.path.join(pred_dir, 'visibility_global.npy')
        pred_visibility_shared = (
            np.load(pred_visibility_global_path)
            if os.path.exists(pred_visibility_global_path)
            else None
        )
        if pred_visibility_shared is not None:
            assert pred_visibility_shared.shape == (num_frames, num_tracks)
            assert pred_visibility_shared.dtype == np.bool_
        pred_visibility_all_path = os.path.join(pred_dir, 'visibility_perview.npy')
        pred_visibility_all = (
            np.load(pred_visibility_all_path)
            if os.path.exists(pred_visibility_all_path)
            else None
        )
        assert pred_xy_all.shape == (num_frames, num_tracks, num_views, 2)
        assert pred_tracks_cam_all.shape == (num_frames, num_tracks, num_views, 3)
        if pred_visibility_all is not None:
            assert pred_visibility_all.shape == (num_frames, num_tracks, num_views)
            assert pred_visibility_all.dtype == np.bool_

        for v, view in enumerate(sequence.views):
            if not supports_cross_view_tracking and not np.any(query_v == v):
                logging.warning(
                    'No tracks were queried in %s view %d; excluding the view '
                    'from query-view-only metric averaging.',
                    sequence.root,
                    v,
                )
                per_view_metrics.append({})
                per_view_scale_factors.append({scaling: 1.0 for scaling in depth_scalings})
                continue
            if not np.any(view.visibility):
                logging.warning(
                    'No visible GT observations for %s view %d; excluding the '
                    'view from metric averaging.',
                    sequence.root,
                    v,
                )
                per_view_metrics.append({})
                per_view_scale_factors.append({scaling: 1.0 for scaling in depth_scalings})
                continue

            gt_tracks_cam = world_to_camera(tracks_xyz, view.extrinsics_w2c)
            gt_xy, _ = camera_to_pixel(gt_tracks_cam, view.intrinsics)

            video_h, video_w = view.image_hw
            assert metric_eval_resolution > 1 and min(video_h, video_w) > 1
            # Integer-center resizing maps pixel center 0 to 0 and center W-1 to W'-1.
            intrinsics_resized = view.intrinsics * (metric_eval_resolution - 1) / (min(video_h, video_w) - 1)

            pred_tracks_v = pred_tracks_cam_all[:, :, v]
            pred_xy_v = pred_xy_all[:, :, v]
            pred_visibility_v = None
            if pred_visibility_all is not None:
                pred_visibility_v = pred_visibility_all[:, :, v]
            track_ids = np.arange(num_tracks)
            query_points = np.stack(
                [
                    query_t.astype(np.float32),
                    gt_xy[query_t, track_ids, 1],
                    gt_xy[query_t, track_ids, 0],
                ],
                axis=-1,
            ).astype(np.float32)

            # Estimate one depth scale per view over all tracks and share it
            # across the track buckets, so query-view and non-query-view metrics
            # use a consistent scale instead of each re-estimating from its own
            # subset. Predicted tracks may carry non-finite values where the
            # method made no prediction; those entries are excluded from the
            # estimate via valid_for_scale.
            gt_norms = np.linalg.norm(gt_tracks_cam, axis=-1)
            pred_norms = np.linalg.norm(pred_tracks_v, axis=-1)
            valid_for_scale = view.visibility & np.isfinite(pred_tracks_v).all(axis=-1)
            gt_norms = np.where(valid_for_scale, gt_norms, np.nan)
            pred_norms = np.where(valid_for_scale, pred_norms, np.nan)
            shared_scale_factors = {}
            if 'none' in depth_scalings:
                shared_scale_factors['none'] = 1.0
            if 'median' in depth_scalings:
                shared_scale_factors['median'] = float(np.nanmedian(gt_norms) / np.nanmedian(pred_norms))
            if 'mean' in depth_scalings:
                shared_scale_factors['mean'] = float(np.nanmean(gt_norms) / np.nanmean(pred_norms))
            if 'median_on_queries' in depth_scalings:
                gt_query_norms = gt_norms[query_t, track_ids]
                pred_query_norms = pred_norms[query_t, track_ids]
                query_scale_support = np.isfinite(gt_query_norms) & np.isfinite(pred_query_norms)
                if np.any(query_scale_support):
                    scale_factor = (
                        np.median(gt_query_norms[query_scale_support])
                        / np.median(pred_query_norms[query_scale_support])
                    )
                else:
                    logging.warning(
                        'No visible query-frame scale support for %s view %d; '
                        'using the all-visible median scale.',
                        sequence.root,
                        v,
                    )
                    scale_factor = np.nanmedian(gt_norms) / np.nanmedian(pred_norms)
                shared_scale_factors['median_on_queries'] = float(scale_factor)
            for depth_scaling in depth_scalings:
                if depth_scaling not in shared_scale_factors:
                    # Per-track scalings (per_trajectory) are estimated inside
                    # the metric itself and are track-subset invariant.
                    continue
                scale_factor = shared_scale_factors[depth_scaling]
                if not (np.isfinite(scale_factor) and scale_factor > 0.0):
                    # No finite prediction where GT is visible: nothing to fit
                    # a scale on. Score the view unscaled, so its all-missing
                    # tracks count as misses instead of aborting the run. A
                    # degenerate fit on finite predictions is a wrapper bug.
                    assert not valid_for_scale.any(), (
                        f'degenerate {depth_scaling} scale {scale_factor} for {sequence.root} view {v} '
                        'with finite predictions')
                    logging.warning(
                        'No finite predictions to fit the %s scale for %s view %d; using 1.0.',
                        depth_scaling, sequence.root, v,
                    )
                    shared_scale_factors[depth_scaling] = 1.0
            per_view_scale_factors.append(shared_scale_factors)

            view_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {}
            track_buckets = {
                'all': np.ones(num_tracks, dtype=bool),
                'query_view': query_v == v,
                'non_query_view': query_v != v,
            }
            if not supports_cross_view_tracking:
                # Method only tracks within the query view: the All and
                # non-query-view buckets would score predictions it never makes.
                track_buckets = {'query_view': track_buckets['query_view']}
            for bucket_name, track_mask in track_buckets.items():
                if not np.any(track_mask):
                    continue
                # A bucket whose tracks are never visible in this view has
                # nothing to score at all: the 3D metrics would divide by zero
                # visible points, so the bucket is structurally absent here.
                # Visibility only at the query frames is a different case: the
                # 3D metrics score those frames, while the 2D block excludes
                # them and comes back empty, which the view average allows.
                if not np.any(view.visibility[:, track_mask]):
                    logging.debug(
                        'No visible ground-truth point for %s view %d bucket %s; skipping the bucket.',
                        sequence.root, v, bucket_name,
                    )
                    continue
                bucket_visibility = pred_visibility_v if pred_visibility_v is not None else pred_visibility_shared
                view_metrics[bucket_name] = {}
                tapvid2d_result = _compute_tapvid2d_metrics(
                    gt_tracks_xy=gt_xy[:, track_mask],
                    gt_visibility=view.visibility[:, track_mask],
                    pred_tracks_xy=pred_xy_v[:, track_mask],
                    pred_visibility=(
                        None
                        if bucket_visibility is None
                        else bucket_visibility[:, track_mask]
                    ),
                    query_t=query_t[track_mask],
                    image_hw=view.image_hw,
                )
                if tapvid2d_result:
                    view_metrics[bucket_name]["tapvid2d"] = tapvid2d_result
                for depth_scaling in depth_scalings:
                    result = metrics.compute_tapvid3d_metrics(
                        gt_occluded=np.logical_not(view.visibility[:, track_mask]),
                        gt_tracks=gt_tracks_cam[:, track_mask],
                        pred_occluded=(
                            None
                            if bucket_visibility is None
                            else np.logical_not(bucket_visibility[:, track_mask])
                        ),
                        pred_tracks=pred_tracks_v[:, track_mask],
                        intrinsics_params=intrinsics_resized,
                        fixed_scale_factor=shared_scale_factors.get(depth_scaling),
                        scaling=depth_scaling,
                        # Batched to match the '() n t' layout the vendored
                        # code rearranges unbatched track inputs into.
                        query_points=query_points[track_mask][None],
                        order='t n',
                    )
                    view_metrics[bucket_name][depth_scaling] = result
            per_view_metrics.append(view_metrics)
        assert per_view_metrics

    reconstruction = _load_reconstruction_arrays(sequence, pred_dir)
    world_scaling_metrics = {}
    if has_world_prediction:
        pred_tracks_world_all = np.load(os.path.join(pred_dir, 'tracks_xyz_worldspace.npy'))
        assert pred_tracks_world_all.shape == (num_frames, num_tracks, 3)
        pred_visibility_global_path = os.path.join(pred_dir, 'visibility_global.npy')
        pred_visibility_global = (
            np.load(pred_visibility_global_path)
            if os.path.exists(pred_visibility_global_path)
            else None
        )
        if pred_visibility_global is not None:
            assert pred_visibility_global.shape == (num_frames, num_tracks)
            assert pred_visibility_global.dtype == np.bool_

        # Fixed per-sequence world-space threshold: median over queries of GT
        # query-point depth in the query view, over that view's mean focal
        # length (rescaled to metric_eval_resolution, matching the
        # camera-space thresholds).
        query_depth_over_focal = np.full(num_tracks, np.nan)
        for v, view in enumerate(sequence.views):
            queried_here = query_v == v
            if not np.any(queried_here):
                continue
            track_ids = np.flatnonzero(queried_here)
            query_points_world = tracks_xyz[query_t[track_ids], track_ids]
            query_z = world_to_camera(
                query_points_world[:, np.newaxis],
                view.extrinsics_w2c[query_t[track_ids]],
            )[:, 0, 2]
            assert np.all(query_z > 0.0)
            video_h, video_w = view.image_hw
            assert metric_eval_resolution > 1 and min(video_h, video_w) > 1
            # Integer-center resizing maps pixel center 0 to 0 and center W-1 to W'-1.
            intrinsics_resized = view.intrinsics * (metric_eval_resolution - 1) / (min(video_h, video_w) - 1)
            query_depth_over_focal[track_ids] = query_z / np.sqrt(
                intrinsics_resized[0] * intrinsics_resized[1]
            )
        assert np.isfinite(query_depth_over_focal).all()
        world_threshold_multiplier = float(np.median(query_depth_over_focal))

        # Express both track families relative to camera 0 at frame 0. A saved
        # estimated pose defines the prediction's world frame; without one, the
        # prediction contract says tracks are already in the dataset world.
        # This removes arbitrary method-specific world origins without doing
        # any Sim(3) alignment; future analyses can add explicit
        # 4D-reconstruction or track-based Umeyama variants separately.
        gt_union_visibility = np.logical_or.reduce(
            [view.visibility for view in sequence.views]
        )
        gt_reference_w2c = np.broadcast_to(
            sequence.views[0].extrinsics_w2c[0], (num_frames, 4, 4)
        )
        estimated_extrinsics_path = os.path.join(pred_dir, 'estimated_extrinsics_w2c.npy')
        if os.path.exists(estimated_extrinsics_path):
            estimated_extrinsics = np.load(estimated_extrinsics_path)
            assert estimated_extrinsics.shape == (num_views, num_frames, 4, 4)
            assert np.isfinite(estimated_extrinsics).all()
            pred_reference_w2c = np.broadcast_to(
                estimated_extrinsics[0, 0], (num_frames, 4, 4)
            )
        else:
            pred_reference_w2c = gt_reference_w2c
        gt_tracks_ref = world_to_camera(tracks_xyz, gt_reference_w2c)
        pred_tracks_ref = world_to_camera(pred_tracks_world_all, pred_reference_w2c)
        active_world_scalings = list(world_scalings)
        geometry_sim3_ref = None
        if 'umeyama_geometry' in active_world_scalings:
            # Align through the method's reconstruction: fit one Sim(3) from
            # its estimated geometry onto GT (world to world), then compose
            # with the GT reference camera so the comparison happens in the
            # same frame as every other scaling. Methods without estimated
            # geometry (gt-source, world-only) skip this column; for them the
            # alignment would be the identity, i.e. the "none" row. Per-view
            # independent geometry is skipped too: one global fit over
            # unrelated per-view frames would be meaningless.
            geometry_sim3 = None
            if reconstruction is not None:
                est_depths, est_intrinsics, est_extrinsics, est_is_multiview, est_pointmaps = reconstruction
                if est_is_multiview:
                    geometry_sim3 = fit_global_pointmap_sim3(
                        sequence, est_depths, est_intrinsics, est_extrinsics, est_pointmaps
                    )
            if geometry_sim3 is None:
                active_world_scalings.remove('umeyama_geometry')
            else:
                scale, rotation, translation = geometry_sim3
                reference_rotation = gt_reference_w2c[0, :3, :3]
                reference_translation = gt_reference_w2c[0, :3, 3]
                geometry_sim3_ref = (
                    scale,
                    reference_rotation @ rotation,
                    reference_rotation @ translation + reference_translation,
                )
        world_scaling_metrics = {
            world_scaling: world_metrics.compute_tapvidmv_world_metrics(
                gt_visible=gt_union_visibility,
                gt_tracks=gt_tracks_ref,
                pred_visible=pred_visibility_global,
                pred_tracks=(
                    pred_tracks_world_all
                    if world_scaling == 'umeyama_geometry'
                    else pred_tracks_ref
                ),
                threshold_multiplier=world_threshold_multiplier,
                scaling=world_scaling,
                query_t=query_t,
                geometry_sim3=(
                    geometry_sim3_ref
                    if world_scaling == 'umeyama_geometry'
                    else None
                ),
            )
            for world_scaling in active_world_scalings
        }

    reconstruction_metrics = {}
    reconstruction_view0 = {}
    if reconstruction is not None:
        estimated_depths, estimated_intrinsics, estimated_extrinsics, is_multiview, estimated_pointmaps = reconstruction
        reconstruction_metrics = compute_reconstruction_metrics(
            sequence,
            estimated_depths,
            estimated_intrinsics,
            estimated_extrinsics,
            estimated_pointmaps,
            is_multiview=is_multiview,
        )
        # The same diagnostics for view 0 alone. The views-scaling study puts
        # its fixed query view at index 0, so this isolates how that view's
        # geometry changes as more views are fed to the method, instead of
        # averaging in the added, farther cameras.
        view0 = dataloading.SequenceData(
            root=sequence.root,
            tracks_xyz=sequence.tracks_xyz,
            queries_xytv=sequence.queries_xytv,
            views=[sequence.views[0]],
        )
        reconstruction_view0 = compute_reconstruction_metrics(
            view0,
            estimated_depths[:1],
            estimated_intrinsics[:1],
            estimated_extrinsics[:1],
            None if estimated_pointmaps is None else estimated_pointmaps[:1],
            is_multiview=False,
        )

    metadata = sequence_label_metadata(sequence)
    return {
        "metrics": per_view_metrics,
        "metadata": metadata,
        "reconstruction": reconstruction_metrics,
        "reconstruction_view0": reconstruction_view0,
        "scale_factors": per_view_scale_factors,
        "world": world_scaling_metrics,
    }


def evaluate_data_source(
        data_source: str,
        ground_truth_dir: str,
        predictions_dir: str,
        depth_scalings: list[str],
        world_scalings: Sequence[str] = ('median',),
        metric_eval_resolution: int = 256,
        average_over_views: bool = True,
        average_over_sequences: bool = True,
        metrics_root: Path | None = None,
        method_name: str | None = None,
        debug: bool = False,
        sequences: Sequence[str] = (),
) -> dict:
    """Compute metrics for all sequences of a data source.

    Args:
      data_source: Name of the data source (e.g. 'harmony4d', 'waymo', 'droid').
          Used to look up the sequence split.
      ground_truth_dir: Path to GT data-source directory.
      predictions_dir: Path to predictions data-source directory.
      depth_scalings: Scaling strategies for the per-view camera-space metrics.
      world_scalings: Rescaling strategies for the world-space metrics.
      metric_eval_resolution: Smallest-side resolution for intrinsics rescaling.
      average_over_views: Average camera-space metrics across views within each
          sequence. World-space metrics are sequence-level and unaffected.
      average_over_sequences: Average metrics across sequences.
      metrics_root: Optional root for cached per-sequence metrics.json files.
      method_name: Method directory name under metrics_root.
      debug: Stop after the first sequence.

    Returns:
      Camera-space metrics are keyed by track bucket ('all', 'query_view',
      'non_query_view'); world-space metrics appear under the sibling key
      'world'. Camera-only methods produce only the bucket keys and world-only
      methods produce only 'world'. Structure depends on averaging flags:
        views=True,  seqs=True  -> {bucket_or_world: {scaling: {metric: value}}}
        views=True,  seqs=False -> {seq_name: {bucket_or_world: {scaling: {metric: value}}}}
        views=False, seqs=True  -> {bucket_or_world: {scaling: {metric: value}}}
        views=False, seqs=False -> {seq_name: {'views': [per_view_metrics_list],
                                               'world': {scaling: {metric: value}}}}
    """
    sequence_names = tapvidmv_splits.get_eval_sequences(data_source)
    assert sequence_names
    if sequences:
        requested = set(sequences)
        sequence_names = [name for name in sequence_names if name in requested]
        assert sequence_names, (
            f"--sequences matched nothing in the {data_source} split; "
            f"requested: {sorted(requested)}"
        )

    if debug:
        sequence_names = sequence_names[:1]
    sequence_dirs = [Path(ground_truth_dir) / seq_name for seq_name in sequence_names]

    evaluated_names: list[str] = []
    per_sequence_views: dict[str, list[dict]] = {}
    per_sequence_world: dict[str, dict] = {}
    per_sequence_reconstruction: dict[str, dict] = {}
    for seq_name, sequence in zip(
            tqdm.tqdm(sequence_names, desc='Sequences'),
            dataloading.load_sequences_prefetched(
                sequence_dirs,
                resolution=dataloading.parse_resolution(_RESOLUTION.value)),
    ):
        seq_pred = os.path.join(predictions_dir, seq_name)
        view_subset = dataloading.parse_view_subset(_VIEW_SUBSET.value)
        if view_subset is not None:
            sequence = dataloading.restrict_sequence(sequence, *view_subset)

        payload = evaluate_sequence(
            sequence=sequence,
            pred_dir=seq_pred,
            depth_scalings=depth_scalings,
            world_scalings=world_scalings,
            metric_eval_resolution=metric_eval_resolution,
        )
        evaluated_names.append(seq_name)
        if payload["metrics"]:
            per_sequence_views[seq_name] = payload["metrics"]
        if payload["world"]:
            per_sequence_world[seq_name] = payload["world"]
        if payload["reconstruction"]:
            per_sequence_reconstruction[seq_name] = payload["reconstruction"]
        if metrics_root is not None:
            assert method_name is not None
            metrics_path = metrics_root / method_name / data_source / seq_name / "metrics.json"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics_to_jsonable(payload), indent=2) + "\n")

    # A method's prediction families must be consistent across sequences;
    # otherwise per-family averages would silently cover different subsets.
    assert len(per_sequence_views) in (0, len(evaluated_names))
    assert len(per_sequence_world) in (0, len(evaluated_names))
    assert len(per_sequence_reconstruction) in (0, len(evaluated_names))
    assert per_sequence_views or per_sequence_world

    if average_over_views:
        per_seq_averaged = {}
        for name in evaluated_names:
            seq_metrics = {}
            if name in per_sequence_views:
                visible_view_metrics = [
                    view_metrics for view_metrics in per_sequence_views[name]
                    if view_metrics
                ]
                seq_metrics.update(get_average_over_metrics(
                    visible_view_metrics,
                    allow_partial_keys=STRUCTURAL_VIEW_KEYS,
                ))
            if name in per_sequence_world:
                seq_metrics['world'] = per_sequence_world[name]
            if name in per_sequence_reconstruction:
                seq_metrics['reconstruction'] = per_sequence_reconstruction[name]
            per_seq_averaged[name] = seq_metrics
        if average_over_sequences:
            return get_average_over_metrics(list(per_seq_averaged.values()))
        return per_seq_averaged

    if average_over_sequences:
        averaged = {}
        if per_sequence_views:
            flat = []
            for views in per_sequence_views.values():
                flat.extend(view_metrics for view_metrics in views if view_metrics)
            averaged.update(get_average_over_metrics(flat, allow_partial_keys=STRUCTURAL_VIEW_KEYS))
        if per_sequence_world:
            averaged['world'] = get_average_over_metrics(list(per_sequence_world.values()))
        if per_sequence_reconstruction:
            averaged['reconstruction'] = get_average_over_metrics(list(per_sequence_reconstruction.values()))
        return averaged

    raw = {}
    for name in evaluated_names:
        seq_metrics = {}
        if name in per_sequence_views:
            seq_metrics['views'] = per_sequence_views[name]
        if name in per_sequence_world:
            seq_metrics['world'] = per_sequence_world[name]
        if name in per_sequence_reconstruction:
            seq_metrics['reconstruction'] = per_sequence_reconstruction[name]
        raw[name] = seq_metrics
    return raw


def main(argv: Sequence[str]) -> None:
    """Evaluate requested method/dataset pairs and write metrics payloads."""
    if len(argv) > 1:
        raise app.UsageError('Too many command-line arguments.')

    console = Console(stderr=True)
    if _SEQUENCES.value:
        known = set()
        for data_source in _DATA_SOURCES_TO_EVALUATE.value:
            known.update(tapvidmv_splits.get_eval_sequences(data_source))
        unknown = sorted(set(_SEQUENCES.value) - known)
        assert not unknown, (
            f"--sequences names not in any evaluated split: {unknown}"
        )
    predictions_root = Path(_TAPVIDMV_PREDICTIONS.value)
    method_name = predictions_root.name
    all_source_metrics = []
    for data_source in _DATA_SOURCES_TO_EVALUATE.value:
        source_gt = os.path.join(_TAPVIDMV_DIR.value, data_source)
        source_pred = os.path.join(str(predictions_root), data_source)
        source_metrics = evaluate_data_source(
            data_source=data_source,
            ground_truth_dir=source_gt,
            predictions_dir=source_pred,
            depth_scalings=_DEPTH_SCALINGS.value,
            world_scalings=_WORLD_SCALINGS.value,
            metric_eval_resolution=_METRIC_EVAL_RESOLUTION.value,
            average_over_views=_AVERAGE_OVER_VIEWS.value,
            average_over_sequences=_AVERAGE_OVER_SEQUENCES.value,
            sequences=_SEQUENCES.value,
            metrics_root=Path(_PREVIEW_ROOT.value),
            method_name=method_name,
            debug=_DEBUG.value,
        )
        logging.info('Metrics for %s:', data_source)
        source_metrics_pretty = json.loads(
            json.dumps(source_metrics, default=float),
            parse_float=lambda x: float(f'{float(x):.3g}'),
        )
        console.print_json(data=source_metrics_pretty)
        all_source_metrics.append(source_metrics)

    if _AVERAGE_OVER_VIEWS.value and _AVERAGE_OVER_SEQUENCES.value:
        avg_metrics = get_average_over_metrics(all_source_metrics)
        logging.info('Metrics averaged across all data sources:')
        avg_metrics_pretty = json.loads(
            json.dumps(avg_metrics, default=float),
            parse_float=lambda x: float(f'{float(x):.3g}'),
        )
        console.print_json(data=avg_metrics_pretty)

    logging.info('Finished computing metrics!')


if __name__ == '__main__':
    app.run(main)
