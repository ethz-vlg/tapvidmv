"""Small predictor contract for TAPVid-MV methods."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from tapvidmv.dataloading import SequenceData


@dataclass(frozen=True)
class Prediction:
    """Evaluator-ready TAPVid-MV prediction arrays.

    Arrays are grouped into a camera-space family and a world-space family; a
    method provides whichever families it can predict (at least one). Camera-
    only methods (e.g. monocular trackers run per view, with no consistent
    world frame) set the world-space family to None; world-only methods set
    the camera-space family to None.
    """

    # Camera-space family: all None for world-only methods.
    tracks_xy_pixelspace: np.ndarray | None  # [T, N, V, 2]: per-view pixel-space trajectories
    tracks_xyz_cameraspace: np.ndarray | None  # [T, N, V, 3]: per-view camera-space trajectories
    visibility_perview: np.ndarray | None  # [T, N, V]: optional per-view visibility predictions
    # World-space family: both None for camera-only methods.
    tracks_xyz_worldspace: np.ndarray | None  # [T, N, 3]: predicted world-space trajectories
    visibility_global: np.ndarray | None  # [T, N]: global track visibility; also used for every view when visibility_perview is None; None when the method predicts no visibility
    # False for methods that only track within the query view (e.g. monocular
    # per-view trackers): the All/non-query-view camera-space metric buckets
    # are not valid for them and are skipped during evaluation. None when the
    # camera-space family is absent.
    supports_cross_view_tracking: bool | None
    # Estimated depth/intrinsics form a reconstruction family with extrinsics.
    # Extrinsics may also be saved alone to define the coordinate frame of
    # world-space tracks without duplicating dense depth. Whether the views
    # share one estimated world frame follows from supports_cross_view_tracking:
    # cross-view track support comes exactly from a view-consistent geometry
    # source, so independently reconstructed views imply query-view-only tracks.
    estimated_depth: np.ndarray | None = None  # [V, T, H, W]: estimated depth
    # [V, T, H, W, 3]: optional world points per pixel, in the same frame as
    # estimated_extrinsics_w2c. Point-map methods should supply it so the
    # metrics do not have to unproject depth through a pinhole they may not
    # satisfy.
    estimated_pointmap: np.ndarray | None = None
    estimated_intrinsics: np.ndarray | None = None  # [V, T, 3, 3]: estimated K
    estimated_extrinsics_w2c: np.ndarray | None = None  # [V, T, 4, 4]: estimated w2c


class TapVidMvPredictor(Protocol):
    """Interface implemented by TAPVid-MV method adapters."""

    name: str
    requires_depth: bool

    def predict_sequence(self, sequence: SequenceData, *, debug_logs_path: Path | None = None) -> Prediction:
        """Produce one evaluator-ready sequence prediction."""


def save_prediction(output_dir: Path, prediction: Prediction) -> None:
    """Save predictions in the evaluator format.

    Writes the camera-space and/or world-space prediction family (at least one
    must be present) and removes stale files of absent optional arrays so a
    re-run cannot leave a mixed prediction directory behind.
    """
    has_camera = prediction.tracks_xyz_cameraspace is not None
    has_world = prediction.tracks_xyz_worldspace is not None
    assert has_camera or has_world

    tracks_xy = None
    tracks_xyz_cam = None
    visibility_perview = None
    if has_camera:
        assert prediction.tracks_xy_pixelspace is not None
        assert isinstance(prediction.supports_cross_view_tracking, (bool, np.bool_))
        tracks_xy = np.asarray(prediction.tracks_xy_pixelspace)
        tracks_xyz_cam = np.asarray(prediction.tracks_xyz_cameraspace)
        if prediction.visibility_perview is not None:
            visibility_perview = np.asarray(prediction.visibility_perview)
    else:
        assert prediction.tracks_xy_pixelspace is None
        assert prediction.visibility_perview is None
        assert prediction.supports_cross_view_tracking is None
    tracks_xyz_world = None
    if has_world:
        tracks_xyz_world = np.asarray(prediction.tracks_xyz_worldspace)
    visibility_global = None
    if prediction.visibility_global is not None:
        assert has_world, "visibility_global requires tracks_xyz_worldspace"
        visibility_global = np.asarray(prediction.visibility_global)
    estimated_depth = None
    if prediction.estimated_depth is not None:
        estimated_depth = np.asarray(prediction.estimated_depth)
    estimated_pointmap = None
    if prediction.estimated_pointmap is not None:
        estimated_pointmap = np.asarray(prediction.estimated_pointmap)
        assert estimated_depth is not None, "a point map needs its depth sidecar too"
        assert estimated_pointmap.shape == estimated_depth.shape + (3,)
    estimated_intrinsics = None
    if prediction.estimated_intrinsics is not None:
        estimated_intrinsics = np.asarray(prediction.estimated_intrinsics)
    estimated_extrinsics = None
    if prediction.estimated_extrinsics_w2c is not None:
        estimated_extrinsics = np.asarray(prediction.estimated_extrinsics_w2c)
    assert (estimated_depth is None) == (estimated_intrinsics is None)
    if estimated_depth is None:
        assert estimated_extrinsics is None or has_world, (
            "Extrinsics without depth/intrinsics only define a world-space prediction frame"
        )
    else:
        assert estimated_extrinsics is not None

    # Non-finite track coordinates are valid missing predictions (a method that
    # cannot lift every 2D track to 3D, or cannot place every point in a shared
    # world frame): the metric code treats them as incorrect rather than letting
    # callers fabricate geometry, so only shapes are checked here.
    if has_camera:
        assert tracks_xy.ndim == 4
        t, n, v, xy = tracks_xy.shape
        assert xy == 2
        assert tracks_xyz_cam.shape == (t, n, v, 3)
        if visibility_perview is not None:
            assert visibility_perview.shape == (t, n, v)
            assert visibility_perview.dtype == np.bool_
    else:
        t, n, _ = tracks_xyz_world.shape
        v = None
    if has_world:
        assert tracks_xyz_world.shape == (t, n, 3)
    if visibility_global is not None:
        assert visibility_global.shape == (t, n)
        assert visibility_global.dtype == np.bool_
    if estimated_depth is not None:
        assert estimated_depth.ndim == 4
        if v is None:
            v = estimated_depth.shape[0]
        assert estimated_depth.shape[:2] == (v, t)
        assert np.isfinite(estimated_depth).all()
        assert estimated_intrinsics is not None
        assert estimated_extrinsics is not None
        assert estimated_intrinsics.shape == (v, t, 3, 3)
        assert np.isfinite(estimated_intrinsics).all()
    if estimated_extrinsics is not None:
        assert estimated_extrinsics.ndim == 4
        if v is None:
            v = estimated_extrinsics.shape[0]
        assert estimated_extrinsics.shape == (v, t, 4, 4)
        assert np.isfinite(estimated_extrinsics).all()
        # Rigid-transform contract: the pose metrics assume SE(3), and a
        # sheared or reflected "rotation" would flow through them silently.
        flat = estimated_extrinsics.reshape(-1, 4, 4)
        rotations = flat[:, :3, :3]
        gram = rotations @ np.swapaxes(rotations, -1, -2)
        assert np.allclose(gram, np.eye(3), atol=1e-3), (
            "estimated_extrinsics_w2c rotations must be orthonormal"
        )
        assert np.all(np.linalg.det(rotations) > 0.0), (
            "estimated_extrinsics_w2c rotations must not be reflections"
        )
        assert np.allclose(flat[:, 3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6), (
            "estimated_extrinsics_w2c must have homogeneous last row [0, 0, 0, 1]"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    def save_or_unlink(filename: str, array: np.ndarray | None, dtype=None) -> None:
        """Write one array, removing any stale optional file when absent."""
        path = output_dir / filename
        if array is None:
            if path.exists():
                path.unlink()
        else:
            np.save(path, array if dtype is None else array.astype(dtype, copy=False))

    save_or_unlink("tracks_xy_pixelspace.npy", tracks_xy, np.float32)
    save_or_unlink("tracks_xyz_cameraspace.npy", tracks_xyz_cam, np.float32)
    # Only meaningful for the camera-space family; recorded so evaluation can
    # skip the All/non-query-view buckets for query-view-only methods.
    save_or_unlink(
        "supports_cross_view_tracking.npy",
        np.asarray(prediction.supports_cross_view_tracking) if has_camera else None,
    )
    save_or_unlink("visibility_perview.npy", visibility_perview)
    save_or_unlink("tracks_xyz_worldspace.npy", tracks_xyz_world, np.float32)
    save_or_unlink("visibility_global.npy", visibility_global)
    save_or_unlink("estimated_depth.npy", estimated_depth, np.float32)
    save_or_unlink("estimated_pointmap.npy", estimated_pointmap, np.float32)
    save_or_unlink("estimated_intrinsics.npy", estimated_intrinsics, np.float32)
    save_or_unlink("estimated_extrinsics_w2c.npy", estimated_extrinsics, np.float32)
