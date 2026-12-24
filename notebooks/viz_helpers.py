"""Loading and drawing helpers for the prediction-visualization notebook.

Everything here follows the benchmark's own conventions so what the notebook
draws matches what ``evaluation/evaluate_model.py`` scores:

* ground truth lives in world space (``tracks_xyz.npy``) and is projected into
  a view with that view's per-frame ``extrinsics_w2c`` and ``intrinsics``;
* predictions are already stored per view, in the 512-long-side pixel grid
  (``tracks_xy_pixelspace.npy``), so the ground truth must be loaded at the
  same ``resolution=512`` for the two to be comparable.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from omegaconf import DictConfig, OmegaConf

from tapvidmv import dataloading
from tapvidmv.evaluation.evaluate_model import camera_to_pixel, world_to_camera

ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "tapvidmv_dataset"
PREDICTION_ROOT = ROOT / "tapvidmv_predictions"


@dataclass(frozen=True)
class Prediction:
    """One method's saved output for one sequence."""

    method: str
    dataset: str
    sequence: str
    tracks_xy: np.ndarray            # (T, N, V, 2) pixel space at load resolution
    tracks_xyz_cam: np.ndarray       # (T, N, V, 3) camera space of each view
    visibility: np.ndarray           # (T, N, V) bool
    supports_cross_view: bool
    config: DictConfig

    @property
    def num_frames(self) -> int:
        """Return the number of frames the method predicted."""
        return int(self.tracks_xy.shape[0])

    @property
    def num_tracks(self) -> int:
        """Return the number of predicted point identities."""
        return int(self.tracks_xy.shape[1])

    @property
    def num_views(self) -> int:
        """Return the number of views the method predicted into."""
        return int(self.tracks_xy.shape[2])


def list_methods() -> list[str]:
    """Return the method names that have predictions on disk."""
    return sorted(p.name for p in PREDICTION_ROOT.iterdir() if p.is_dir())


def list_datasets(method: str) -> list[str]:
    """Return the data sources this method has predictions for."""
    return sorted(p.name for p in (PREDICTION_ROOT / method).iterdir() if p.is_dir())


def list_sequences(method: str, dataset: str) -> list[str]:
    """Return the sequences this method has predictions for."""
    root = PREDICTION_ROOT / method / dataset
    return sorted(p.name for p in root.iterdir() if p.is_dir())


@functools.lru_cache(maxsize=4)
def load_gt(dataset: str, sequence: str, resolution: int | None = 512) -> dataloading.SequenceData:
    """Load a ground-truth sequence, cached because decoding costs ~15 s."""
    return dataloading.load_sequence(DATASET_ROOT / dataset / sequence, resolution=resolution)


@functools.lru_cache(maxsize=8)
def load_prediction(method: str, dataset: str, sequence: str) -> Prediction:
    """Load one method's saved arrays for one sequence."""
    base = PREDICTION_ROOT / method / dataset / sequence
    assert base.exists(), f"no predictions at {base}"
    return Prediction(
        method=method,
        dataset=dataset,
        sequence=sequence,
        tracks_xy=np.load(base / "tracks_xy_pixelspace.npy"),
        tracks_xyz_cam=np.load(base / "tracks_xyz_cameraspace.npy"),
        visibility=np.load(base / "visibility_perview.npy"),
        supports_cross_view=bool(np.load(base / "supports_cross_view_tracking.npy")),
        config=OmegaConf.load(base / "config.yaml"),
    )


def sequence_metadata(dataset: str, sequence: str) -> dict:
    """Return the sequence's export metadata."""
    with open(DATASET_ROOT / dataset / sequence / "metadata.json") as stream:
        return json.load(stream)


def gt_pixel_tracks(sequence: dataloading.SequenceData, view: int) -> tuple[np.ndarray, np.ndarray]:
    """Project world-space ground truth into one view; returns (T, N, 2) xy and (T, N) depth."""
    view_data = sequence.views[view]
    points_cam = world_to_camera(sequence.tracks_xyz, view_data.extrinsics_w2c)
    return camera_to_pixel(points_cam, view_data.intrinsics)


def gt_camera_tracks(sequence: dataloading.SequenceData, view: int) -> np.ndarray:
    """Return ground-truth tracks in one view's camera space, (T, N, 3)."""
    return world_to_camera(sequence.tracks_xyz, sequence.views[view].extrinsics_w2c)


def query_view(sequence: dataloading.SequenceData) -> np.ndarray:
    """Return each track's query view id, (N,)."""
    return np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)


def predicted_in_view(prediction: Prediction, view: int) -> np.ndarray:
    """Return the boolean mask of tracks this method predicts at all in ``view``.

    A monocular method (``supports_cross_view=False``) only emits a track in
    the view that track was queried from; everywhere else it writes NaN. Taking
    a track subset without this mask silently selects mostly empty predictions.
    """
    return np.isfinite(prediction.tracks_xy[:, :, view, :]).all(axis=-1).any(axis=0)


def pick_tracks(
        sequence: dataloading.SequenceData,
        view: int,
        *,
        count: int = 60,
        seed: int = 72,
        prediction: Prediction | None = None,
        visible_only: bool = True,
) -> np.ndarray:
    """Choose a readable subset of track indices, preferring long-visible ones.

    Pass ``prediction`` to keep only tracks the method actually predicts in
    this view — required for monocular methods, which would otherwise fill the
    picture with ground truth that has no counterpart to compare against.
    """
    visibility = sequence.views[view].visibility
    keep = np.ones(sequence.num_tracks, dtype=bool)
    if prediction is not None:
        keep &= predicted_in_view(prediction, view)
    if visible_only:
        keep &= visibility.any(axis=0)
    candidates = np.flatnonzero(keep)
    assert candidates.size, f"no track is both visible and predicted in view {view}"

    # Rank by how long the track is visible in this view, then sample from the
    # top half so the picture is not dominated by two-frame appearances.
    frames_visible = visibility.sum(axis=0)
    order = candidates[np.argsort(-frames_visible[candidates])]
    candidates = order[: max(count, order.size // 2)]
    count = min(count, candidates.size)
    chosen = np.random.default_rng(seed).choice(candidates, count, replace=False)
    chosen.sort()
    return chosen


def track_colors(track_ids: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """Return one stable BGR uint8 color per track id."""
    cmap = matplotlib.colormaps[colormap]
    positions = np.linspace(0.05, 0.95, len(track_ids))
    rgb = np.array([cmap(p)[:3] for p in positions]) * 255.0
    return rgb[:, ::-1].astype(np.uint8)


def draw_overlay(
        image: np.ndarray,
        gt_xy: np.ndarray | None,
        pred_xy: np.ndarray | None,
        *,
        gt_visible: np.ndarray | None = None,
        pred_visible: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        gt_trail: np.ndarray | None = None,
        pred_trail: np.ndarray | None = None,
        draw_error_line: bool = True,
        radius: int = 4,
) -> np.ndarray:
    """Draw one frame's ground truth (circles) and prediction (crosses).

    ``image`` is RGB uint8; the returned copy is RGB too. A point that is
    invisible in the relevant channel is drawn hollow / dimmed rather than
    dropped, so occlusion mistakes stay visible.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR).copy()
    count = len(gt_xy) if gt_xy is not None else len(pred_xy)
    if colors is None:
        colors = track_colors(np.arange(count))

    for trail, thickness in ((gt_trail, 1), (pred_trail, 1)):
        if trail is None:
            continue
        for index in range(count):
            points = trail[:, index]
            points = points[np.isfinite(points).all(axis=-1)]
            if len(points) < 2:
                continue
            color = tuple(int(c) for c in colors[index])
            cv2.polylines(canvas, [points.astype(np.int32)], False, color, thickness, cv2.LINE_AA)

    for index in range(count):
        color = tuple(int(c) for c in colors[index])
        gt_point = gt_xy[index] if gt_xy is not None else None
        pred_point = pred_xy[index] if pred_xy is not None else None
        gt_ok = gt_point is not None and np.isfinite(gt_point).all()
        pred_ok = pred_point is not None and np.isfinite(pred_point).all()

        if draw_error_line and gt_ok and pred_ok:
            cv2.line(canvas, _pt(gt_point), _pt(pred_point), (200, 200, 200), 1, cv2.LINE_AA)
        if gt_ok:
            filled = gt_visible is None or bool(gt_visible[index])
            cv2.circle(canvas, _pt(gt_point), radius, color, -1 if filled else 1, cv2.LINE_AA)
        if pred_ok:
            filled = pred_visible is None or bool(pred_visible[index])
            _draw_cross(canvas, _pt(pred_point), radius + 1, color, 2 if filled else 1)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _pt(xy: np.ndarray) -> tuple[int, int]:
    """Round a float xy pair to integer pixel coordinates."""
    return int(round(float(xy[0]))), int(round(float(xy[1])))


def _draw_cross(canvas: np.ndarray, center: tuple[int, int], size: int, color, thickness: int) -> None:
    """Draw an x-shaped marker in place."""
    x, y = center
    cv2.line(canvas, (x - size, y - size), (x + size, y + size), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x - size, y + size), (x + size, y - size), color, thickness, cv2.LINE_AA)


def overlay_frames(
        sequence: dataloading.SequenceData,
        prediction: Prediction,
        view: int,
        track_ids: np.ndarray,
        *,
        trail_length: int = 10,
        draw_error_line: bool = True,
) -> np.ndarray:
    """Render every frame of one view with ground truth and prediction drawn."""
    gt_xy, _ = gt_pixel_tracks(sequence, view)
    gt_xy = gt_xy[:, track_ids]
    gt_visible = sequence.views[view].visibility[:, track_ids]
    pred_xy = prediction.tracks_xy[:, track_ids, view]
    pred_visible = prediction.visibility[:, track_ids, view]
    colors = track_colors(track_ids)

    frames = []
    for frame in range(sequence.num_frames):
        start = max(0, frame - trail_length)
        frames.append(draw_overlay(
            sequence.views[view].images[frame],
            gt_xy[frame],
            pred_xy[frame],
            gt_visible=gt_visible[frame],
            pred_visible=pred_visible[frame],
            colors=colors,
            gt_trail=gt_xy[start:frame + 1],
            pred_trail=pred_xy[start:frame + 1],
            draw_error_line=draw_error_line,
        ))
    return np.stack(frames)


def pixel_error(
        sequence: dataloading.SequenceData,
        prediction: Prediction,
        view: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-(frame, track) 2D pixel error and the mask of scored entries.

    Scored entries follow the benchmark: ground truth visible in this view, and
    not the track's own query frame. A non-finite prediction stays in the mask
    with an infinite error rather than being quietly dropped.
    """
    gt_xy, _ = gt_pixel_tracks(sequence, view)
    pred_xy = prediction.tracks_xy[..., view, :]
    error = np.linalg.norm(pred_xy - gt_xy, axis=-1)
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    not_query = np.arange(sequence.num_frames)[:, None] != query_t[None, :]
    mask = sequence.views[view].visibility & not_query
    return error, mask


def error_per_frame(
        sequence: dataloading.SequenceData,
        prediction: Prediction,
        view: int,
        *,
        thresholds: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
) -> dict[str, np.ndarray]:
    """Summarize pixel error per frame: median, mean, and threshold accuracy."""
    error, mask = pixel_error(sequence, prediction, view)
    finite = mask & np.isfinite(error)
    counts = mask.sum(axis=1)
    with np.errstate(invalid="ignore"):
        coverage = np.where(counts > 0, finite.sum(axis=1) / counts, np.nan)
    summary: dict[str, np.ndarray] = {
        "frame": np.arange(sequence.num_frames),
        "num_scored": counts,
        # Fraction of scored entries the method actually emitted a position
        # for. Threshold accuracy below counts a missing position as a miss
        # (the benchmark's rule), so read it against this.
        "coverage": coverage,
        "median_px": np.array([
            np.median(error[t][finite[t]]) if finite[t].any() else np.nan
            for t in range(sequence.num_frames)
        ]),
        "mean_px": np.array([
            error[t][finite[t]].mean() if finite[t].any() else np.nan
            for t in range(sequence.num_frames)
        ]),
    }
    for threshold in thresholds:
        within = (error <= threshold) & finite & mask
        with np.errstate(invalid="ignore"):
            summary[f"acc<{threshold:g}px"] = np.where(counts > 0, within.sum(axis=1) / counts, np.nan)
    return summary


def camera_space_pair(
        sequence: dataloading.SequenceData,
        prediction: Prediction,
        view: int,
        track_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground-truth and predicted 3D tracks in one view's camera space."""
    gt = gt_camera_tracks(sequence, view)[:, track_ids]
    pred = prediction.tracks_xyz_cam[:, track_ids, view]
    return gt, pred


def align_to_gt(
        gt_xyz: np.ndarray,
        pred_xyz: np.ndarray,
        *,
        known_scale: bool = False,
) -> tuple[np.ndarray, float]:
    """Sim(3)-align a prediction onto the ground truth over their common points.

    A monocular predictor recovers geometry only up to a similarity transform,
    so raw camera-space coordinates are not directly comparable. Returns the
    aligned prediction and the fitted scale.
    """
    from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama

    finite = np.isfinite(pred_xyz).all(axis=-1) & np.isfinite(gt_xyz).all(axis=-1)
    assert finite.sum() >= 3, "need at least 3 common points to align"
    scale, rotation, translation = align_umeyama(
        gt_xyz[finite], pred_xyz[finite], known_scale=known_scale)
    aligned = scale * (pred_xyz @ rotation.T) + translation
    return aligned.astype(np.float32), float(scale)


def plotly_tracks_3d(
        gt_xyz: np.ndarray,
        pred_xyz: np.ndarray | None,
        track_ids: np.ndarray,
        *,
        max_tracks: int = 12,
        title: str = "",
):
    """Build an interactive 3D figure: solid ground truth, dashed prediction."""
    import plotly.graph_objects as go

    shown = min(max_tracks, len(track_ids))
    colors = track_colors(track_ids[:shown])[:, ::-1]  # BGR -> RGB
    figure = go.Figure()
    for index in range(shown):
        color = "rgb(%d,%d,%d)" % tuple(int(c) for c in colors[index])
        label = f"track {int(track_ids[index])}"
        figure.add_trace(go.Scatter3d(
            x=gt_xyz[:, index, 0], y=gt_xyz[:, index, 1], z=gt_xyz[:, index, 2],
            mode="lines", line=dict(color=color, width=4),
            name=f"{label} GT", legendgroup=label))
        if pred_xyz is not None:
            figure.add_trace(go.Scatter3d(
                x=pred_xyz[:, index, 0], y=pred_xyz[:, index, 1], z=pred_xyz[:, index, 2],
                mode="lines", line=dict(color=color, width=3, dash="dot"),
                name=f"{label} pred", legendgroup=label, showlegend=False))
    figure.update_layout(
        title=title,
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z (depth)"),
        height=600, margin=dict(l=0, r=0, t=40, b=0))
    return figure


def log_to_rerun(
        sequence: dataloading.SequenceData,
        prediction: Prediction,
        view: int,
        track_ids: np.ndarray,
        *,
        align: bool = True,
        max_frames: int | None = None,
) -> None:
    """Log one view's camera, image, and GT-vs-prediction tracks to Rerun.

    Call ``rr.init(..., spawn=False)`` and ``rr.notebook_show()`` around this
    from the notebook; this function only writes into the active recording.
    """
    import rerun as rr

    gt_xyz, pred_xyz = camera_space_pair(sequence, prediction, view, track_ids)
    if align:
        pred_xyz, _ = align_to_gt(gt_xyz, pred_xyz)
    colors = track_colors(track_ids)[:, ::-1]
    view_data = sequence.views[view]
    height, width = view_data.image_hw
    fx, fy, cx, cy = [float(v) for v in view_data.intrinsics]
    frame_count = sequence.num_frames if max_frames is None else min(max_frames, sequence.num_frames)

    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    for frame in range(frame_count):
        rr.set_time("frame", sequence=frame)
        rr.log("world/camera/image", rr.Image(view_data.images[frame]).compress(jpeg_quality=80))
        rr.log("world/camera", rr.Pinhole(
            image_from_camera=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32),
            width=width, height=height))
        rr.log("world/gt", rr.Points3D(gt_xyz[frame], colors=colors, radii=0.01))
        finite = np.isfinite(pred_xyz[frame]).all(axis=-1)
        rr.log("world/pred", rr.Points3D(
            pred_xyz[frame][finite], colors=colors[finite], radii=0.008))
        segments = np.stack([gt_xyz[frame][finite], pred_xyz[frame][finite]], axis=1)
        rr.log("world/error", rr.LineStrips3D(segments, colors=[160, 160, 160], radii=0.001))


def ensure_ffmpeg() -> str:
    """Point mediapy at a usable ffmpeg and return its path.

    The VM has no system ffmpeg, so fall back to the wheel-provided binary the
    same way ``visualize_tracks.py`` does.
    """
    import shutil

    import mediapy

    path = shutil.which("ffmpeg")
    if path is None:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
    mediapy.set_ffmpeg(path)
    return path
