"""Notebook helpers for comparing several predictors on one TAPVid-MV sequence.

The released standalone predictors (l4p, trajvg, 4rc) are monocular and
query-view-only: ``supports_cross_view_tracking`` is False and
``tracks_xy_pixelspace`` is finite only for tracks whose query view is the view
being rendered. Every helper here masks to that subset, so a per-view figure
shows the tracks the method was actually asked to predict.

Predictions are written at the resolution recorded in each ``config.yaml``
(512 for the current runs), so ground truth is always loaded through
``dataloading.load_sequence`` at the same resolution; that is what puts GT
pixels and predicted pixels in the same frame.
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from omegaconf import OmegaConf

from tapvidmv import dataloading
from tapvidmv.evaluation.evaluate_model import camera_to_pixel, world_to_camera

WORKSPACE = Path(__file__).resolve().parents[2]
DATASET_ROOT = WORKSPACE / "tapvidmv_dataset"
PREDICTION_ROOT = WORKSPACE / "tapvidmv_predictions"

RESOLUTION = 512

#: Drawing colors, RGB. Ground truth is always green.
GT_COLOR = (0, 220, 0)
MODEL_COLORS = {
    "l4p": (0, 160, 255),
    "trajvg": (255, 130, 0),
    "4rc": (230, 60, 200),
}
_FALLBACK_COLORS = [(255, 80, 80), (140, 200, 60), (180, 120, 255)]


def model_color(model: str) -> tuple[int, int, int]:
    """Return a stable RGB color for a model name."""
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    index = abs(hash(model)) % len(_FALLBACK_COLORS)
    return _FALLBACK_COLORS[index]


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def list_models() -> list[str]:
    """Return prediction directories that look like predictor outputs."""
    models = []
    for path in sorted(PREDICTION_ROOT.iterdir()):
        if not path.is_dir() or path.name in {"report", "previews", "previews_single"}:
            continue
        if any(p.is_dir() for p in path.iterdir()):
            models.append(path.name)
    return models


def list_datasets() -> list[str]:
    """Return data source names present in the packaged dataset."""
    return sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())


def common_sequences(dataset: str, models: list[str]) -> list[str]:
    """Return sequences that exist in the dataset and in every listed model."""
    required = {"tracks_xy_pixelspace.npy", "tracks_xyz_cameraspace.npy"}
    available = {p.name for p in (DATASET_ROOT / dataset).iterdir() if p.is_dir()}
    for model in models:
        model_dir = PREDICTION_ROOT / model / dataset
        if not model_dir.is_dir():
            return []
        have = {
            p.name for p in model_dir.iterdir()
            if p.is_dir() and required.issubset({f.name for f in p.iterdir()})
        }
        available &= have
    return sorted(available)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def load_gt(dataset: str, sequence: str, resolution: int = RESOLUTION):
    """Load one sequence at the prediction resolution (cached; ~8s uncached)."""
    return dataloading.load_sequence(
        DATASET_ROOT / dataset / sequence, resolution=resolution
    )


@dataclass(frozen=True)
class ModelPrediction:
    """Per-view prediction arrays for one model on one sequence."""

    name: str
    xy: np.ndarray            # (T, N, V, 2) pixel space at the run resolution
    cam: np.ndarray           # (T, N, V, 3) camera space, method scale
    visibility: np.ndarray | None   # (T, N, V) or None (4rc predicts none)
    supports_cross_view: bool
    config: dict

    @property
    def resolution(self) -> int:
        """Resolution the prediction was produced at."""
        return int(self.config["run"]["resolution"])


def load_prediction(model: str, dataset: str, sequence: str) -> ModelPrediction:
    """Load one model's prediction arrays for one sequence."""
    pred_dir = PREDICTION_ROOT / model / dataset / sequence
    visibility_path = pred_dir / "visibility_perview.npy"
    cross_view_path = pred_dir / "supports_cross_view_tracking.npy"
    return ModelPrediction(
        name=model,
        xy=np.load(pred_dir / "tracks_xy_pixelspace.npy"),
        cam=np.load(pred_dir / "tracks_xyz_cameraspace.npy"),
        visibility=np.load(visibility_path) if visibility_path.exists() else None,
        supports_cross_view=(
            bool(np.load(cross_view_path)) if cross_view_path.exists() else False
        ),
        config=OmegaConf.to_container(OmegaConf.load(pred_dir / "config.yaml")),
    )


def load_predictions(models: list[str], dataset: str, sequence: str) -> dict[str, ModelPrediction]:
    """Load several models for the same sequence and check shapes agree."""
    predictions = {m: load_prediction(m, dataset, sequence) for m in models}
    shapes = {m: p.xy.shape for m, p in predictions.items()}
    assert len(set(shapes.values())) == 1, f"prediction shapes disagree: {shapes}"
    return predictions


def sequence_metadata(dataset: str, sequence: str) -> dict:
    """Return the packaged metadata.json for a sequence."""
    with open(DATASET_ROOT / dataset / sequence / "metadata.json") as stream:
        return json.load(stream)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def queries(seq) -> tuple[np.ndarray, np.ndarray]:
    """Return per-track query frame indices and query view indices."""
    query_t = np.rint(seq.queries_xytv[:, 2]).astype(np.int64)
    query_v = np.rint(seq.queries_xytv[:, 3]).astype(np.int64)
    return query_t, query_v


def query_view_mask(seq, view: int) -> np.ndarray:
    """Return the (N,) mask of tracks queried in ``view``.

    Monocular predictors only produce finite output for these tracks, so every
    comparison in this module is restricted to them.
    """
    _, query_v = queries(seq)
    return query_v == view


def gt_camera_and_pixels(seq, view: int) -> tuple[np.ndarray, np.ndarray]:
    """Return GT camera-space tracks (T, N, 3) and pixels (T, N, 2) for a view."""
    view_data = seq.views[view]
    gt_cam = world_to_camera(seq.tracks_xyz, view_data.extrinsics_w2c)
    gt_xy, _ = camera_to_pixel(gt_cam, view_data.intrinsics)
    return gt_cam, gt_xy


def depth_scale_factor(seq, pred: ModelPrediction, view: int,
                       mode: str = "median_on_queries") -> float:
    """Estimate the per-view depth scale the evaluator applies before 3D metrics.

    Mirrors ``evaluate_model``: one shared scale per view, estimated from the
    ratio of GT to predicted camera-space norms over entries that are both
    GT-visible and finite in the prediction.
    """
    gt_cam, _ = gt_camera_and_pixels(seq, view)
    pred_cam = pred.cam[:, :, view]
    valid = seq.views[view].visibility & np.isfinite(pred_cam).all(axis=-1)
    gt_norms = np.where(valid, np.linalg.norm(gt_cam, axis=-1), np.nan)
    pred_norms = np.where(valid, np.linalg.norm(pred_cam, axis=-1), np.nan)
    if mode == "none":
        return 1.0
    if mode == "median_on_queries":
        query_t, _ = queries(seq)
        track_ids = np.arange(seq.num_tracks)
        gt_q = gt_norms[query_t, track_ids]
        pred_q = pred_norms[query_t, track_ids]
        support = np.isfinite(gt_q) & np.isfinite(pred_q)
        if np.any(support):
            return float(np.median(gt_q[support]) / np.median(pred_q[support]))
    if mode == "mean":
        return float(np.nanmean(gt_norms) / np.nanmean(pred_norms))
    return float(np.nanmedian(gt_norms) / np.nanmedian(pred_norms))


def reprojection_error(seq, pred: ModelPrediction, view: int,
                       visible_only: bool = True) -> np.ndarray:
    """Return per-frame per-track 2D pixel error (T, N), NaN where not comparable.

    Entries are NaN outside the view's query-track subset, where the prediction
    is non-finite, and (by default) where the GT point is not visible.
    """
    _, gt_xy = gt_camera_and_pixels(seq, view)
    pred_xy = pred.xy[:, :, view]
    error = np.linalg.norm(pred_xy - gt_xy, axis=-1)
    keep = np.isfinite(pred_xy).all(axis=-1) & query_view_mask(seq, view)[None, :]
    if visible_only:
        keep = keep & seq.views[view].visibility
    return np.where(keep, error, np.nan)


def error_table(seq, predictions: dict[str, ModelPrediction], view: int) -> "list[dict]":
    """Summarize 2D error per model for one view as a list of rows."""
    rows = []
    for name, pred in predictions.items():
        error = reprojection_error(seq, pred, view)
        finite = error[np.isfinite(error)]
        rows.append({
            "model": name,
            "n_obs": int(finite.size),
            "mean_px": float(np.mean(finite)) if finite.size else float("nan"),
            "median_px": float(np.median(finite)) if finite.size else float("nan"),
            "p90_px": float(np.percentile(finite, 90)) if finite.size else float("nan"),
            "frac_within_8px": float(np.mean(finite < 8.0)) if finite.size else float("nan"),
            "scale": depth_scale_factor(seq, pred, view),
        })
    return rows


def worst_tracks(seq, pred: ModelPrediction, view: int, count: int = 5) -> np.ndarray:
    """Return track ids with the largest mean 2D error in a view."""
    error = reprojection_error(seq, pred, view)
    comparable = np.isfinite(error)
    totals = np.where(comparable, error, 0.0).sum(axis=0)
    counts = comparable.sum(axis=0)
    # Tracks with no comparable observation (not queried in this view, or never
    # GT-visible) sort last rather than first.
    per_track = np.where(counts > 0, totals / np.maximum(counts, 1), -np.inf)
    order = np.argsort(-per_track)
    return order[:count]


def sample_tracks(seq, view: int, count: int, seed: int = 72) -> np.ndarray:
    """Return up to ``count`` track ids queried in ``view``, deterministically."""
    candidates = np.flatnonzero(query_view_mask(seq, view))
    if candidates.size <= count:
        return candidates
    chosen = np.random.default_rng(seed).choice(candidates, count, replace=False)
    chosen.sort()
    return chosen


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def _draw_panel(image: np.ndarray, gt_xy: np.ndarray, pred_xy: np.ndarray,
                gt_visible: np.ndarray, pred_visible: np.ndarray | None,
                color: tuple[int, int, int], label: str,
                trail_gt: np.ndarray | None = None,
                trail_pred: np.ndarray | None = None) -> np.ndarray:
    """Draw one model's GT/prediction overlay for a single frame.

    ``gt_xy`` and ``pred_xy`` are (K, 2) for the selected tracks; trails are
    (L, K, 2) histories ending at the current frame.
    """
    canvas = image.copy()
    if trail_gt is not None:
        _draw_trail(canvas, trail_gt, GT_COLOR)
    if trail_pred is not None:
        _draw_trail(canvas, trail_pred, color)

    for k in range(gt_xy.shape[0]):
        gx, gy = gt_xy[k]
        px, py = pred_xy[k]
        gt_ok = gt_visible[k] and np.isfinite([gx, gy]).all()
        pred_ok = np.isfinite([px, py]).all()
        if gt_ok and pred_ok:
            cv2.line(canvas, (int(gx), int(gy)), (int(px), int(py)), (110, 110, 110), 1,
                     cv2.LINE_AA)
        if gt_ok:
            cv2.circle(canvas, (int(gx), int(gy)), 3, GT_COLOR, -1, cv2.LINE_AA)
        if pred_ok:
            hidden = pred_visible is not None and not pred_visible[k]
            cv2.circle(canvas, (int(px), int(py)), 3, color, 1 if hidden else -1,
                       cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 22), (0, 0, 0), -1)
    cv2.putText(canvas, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                cv2.LINE_AA)
    return canvas


def _draw_trail(canvas: np.ndarray, trail: np.ndarray, color: tuple[int, int, int]) -> None:
    """Draw fading polylines for a (L, K, 2) history."""
    length = trail.shape[0]
    for step in range(length - 1):
        alpha = (step + 1) / length
        faded = tuple(int(c * alpha) for c in color)
        a, b = trail[step], trail[step + 1]
        for k in range(trail.shape[1]):
            if np.isfinite(a[k]).all() and np.isfinite(b[k]).all():
                cv2.line(canvas, (int(a[k, 0]), int(a[k, 1])),
                         (int(b[k, 0]), int(b[k, 1])), faded, 1, cv2.LINE_AA)


def comparison_frames(seq, predictions: dict[str, ModelPrediction], view: int,
                      track_ids: np.ndarray | None = None, max_tracks: int = 48,
                      trail_len: int = 8, frames: range | None = None) -> np.ndarray:
    """Render side-by-side model panels for a view as a (T, H, W*M, 3) uint8 array.

    Green is ground truth, each model has its own color, and the grey segment
    between the two is that track's 2D error. A hollow marker means the model
    predicted the point as occluded.
    """
    if track_ids is None:
        track_ids = sample_tracks(seq, view, max_tracks)
    view_data = seq.views[view]
    _, gt_xy_all = gt_camera_and_pixels(seq, view)
    gt_xy_all = gt_xy_all[:, track_ids]
    gt_vis_all = view_data.visibility[:, track_ids]
    frames = frames if frames is not None else range(seq.num_frames)

    rendered = []
    for t in frames:
        start = max(0, t - trail_len + 1)
        panels = []
        for name, pred in predictions.items():
            pred_xy_all = pred.xy[:, track_ids, view]
            pred_vis = None
            if pred.visibility is not None:
                pred_vis = pred.visibility[t, track_ids, view]
            panels.append(_draw_panel(
                view_data.images[t], gt_xy_all[t], pred_xy_all[t],
                gt_vis_all[t], pred_vis, model_color(name),
                f"{name}  view {view}  frame {t}",
                trail_gt=gt_xy_all[start:t + 1],
                trail_pred=pred_xy_all[start:t + 1],
            ))
        rendered.append(np.hstack(panels))
    return np.stack(rendered)


def ensure_ffmpeg() -> str:
    """Point mediapy at a usable ffmpeg and return its path.

    ``venv/bin/ffmpeg`` is a dangling symlink into a retired virtualenv, so
    prefer a real system install and otherwise fall back to the binary
    ``imageio_ffmpeg`` ships, the same order ``visualize_tracks.py`` uses.
    """
    import shutil

    import mediapy

    path = shutil.which("ffmpeg")
    if path is None or not os.path.exists(os.path.realpath(path)):
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
    mediapy.set_ffmpeg(path)
    return path


def write_comparison_video(seq, predictions: dict[str, ModelPrediction], view: int,
                           out_path: str | Path, fps: int = 10, **kwargs) -> Path:
    """Render the side-by-side comparison and write it as an MP4."""
    import mediapy

    ensure_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video = comparison_frames(seq, predictions, view, **kwargs)
    mediapy.write_video(out_path, video, fps=fps)
    return out_path


def plot_frame(seq, predictions: dict[str, ModelPrediction], view: int, frame: int,
               max_tracks: int = 48, track_ids: np.ndarray | None = None,
               figsize_per_panel: float = 5.0):
    """Show one frame per model as a matplotlib figure."""
    video = comparison_frames(
        seq, predictions, view, track_ids=track_ids, max_tracks=max_tracks,
        frames=range(frame, frame + 1),
    )
    count = len(predictions)
    width = video.shape[2] // count
    fig, axes = plt.subplots(
        1, count, figsize=(figsize_per_panel * count, figsize_per_panel * 1.3)
    )
    axes = np.atleast_1d(axes)
    for index, ax in enumerate(axes):
        ax.imshow(video[0, :, index * width:(index + 1) * width])
        ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Plotly figures
# --------------------------------------------------------------------------

def _rgb(color: tuple[int, int, int], alpha: float = 1.0) -> str:
    """Format an RGB tuple for plotly."""
    return f"rgba({color[0]},{color[1]},{color[2]},{alpha})"


def plot_error_over_time(seq, predictions: dict[str, ModelPrediction], view: int,
                         statistic: str = "median"):
    """Plot per-frame 2D error for every model in one view."""
    reduce = {"median": np.nanmedian, "mean": np.nanmean}[statistic]
    fig = go.Figure()
    for name, pred in predictions.items():
        error = reprojection_error(seq, pred, view)
        with np.errstate(invalid="ignore"):
            per_frame = reduce(error, axis=1)
        fig.add_trace(go.Scatter(
            y=per_frame, name=name, mode="lines",
            line=dict(color=_rgb(model_color(name)), width=2),
        ))
    fig.update_layout(
        title=f"Per-frame {statistic} 2D error, view {view} (query tracks, GT-visible)",
        xaxis_title="frame", yaxis_title="pixels",
        template="plotly_white", height=380,
    )
    return fig


def plot_error_distribution(seq, predictions: dict[str, ModelPrediction], view: int,
                            clip_px: float = 120.0):
    """Overlay per-observation 2D error histograms for every model."""
    fig = go.Figure()
    for name, pred in predictions.items():
        error = reprojection_error(seq, pred, view)
        finite = error[np.isfinite(error)]
        fig.add_trace(go.Histogram(
            x=np.clip(finite, 0, clip_px), name=name, nbinsx=60, opacity=0.55,
            marker_color=_rgb(model_color(name)),
        ))
    fig.update_layout(
        barmode="overlay",
        title=f"2D error distribution, view {view} (clipped at {clip_px:g}px)",
        xaxis_title="pixels", yaxis_title="observations",
        template="plotly_white", height=380,
    )
    return fig


def plot_tracks_3d(seq, predictions: dict[str, ModelPrediction], view: int,
                   track_ids: np.ndarray, scaling: str = "median_on_queries"):
    """Plot GT and predicted camera-space trajectories for a few tracks.

    Predictions are multiplied by the evaluator's per-view depth scale, so the
    method's arbitrary scale does not dominate the picture. Everything is in
    the camera frame of ``view``.
    """
    gt_cam, _ = gt_camera_and_pixels(seq, view)
    fig = go.Figure()
    for track in track_ids:
        visible = seq.views[view].visibility[:, track]
        points = np.where(visible[:, None], gt_cam[:, track], np.nan)
        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
            line=dict(color=_rgb(GT_COLOR), width=5),
            name="ground truth", legendgroup="gt",
            showlegend=bool(track == track_ids[0]),
        ))
    for name, pred in predictions.items():
        scale = depth_scale_factor(seq, pred, view, scaling)
        for track in track_ids:
            points = pred.cam[:, track, view] * scale
            fig.add_trace(go.Scatter3d(
                x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                line=dict(color=_rgb(model_color(name)), width=3),
                name=name, legendgroup=name,
                showlegend=bool(track == track_ids[0]),
            ))
    fig.update_layout(
        title=(f"Camera-space tracks, view {view}, {len(track_ids)} tracks "
               f"(predictions scaled: {scaling})"),
        scene=dict(xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="depth (m)",
                   aspectmode="data"),
        template="plotly_white", height=620,
    )
    return fig


def plot_depth_over_time(seq, predictions: dict[str, ModelPrediction], view: int,
                         track: int, scaling: str = "median_on_queries"):
    """Plot GT vs predicted camera-space depth for one track."""
    gt_cam, _ = gt_camera_and_pixels(seq, view)
    visible = seq.views[view].visibility[:, track]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=np.where(visible, gt_cam[:, track, 2], np.nan), name="ground truth",
        mode="lines", line=dict(color=_rgb(GT_COLOR), width=3),
    ))
    for name, pred in predictions.items():
        scale = depth_scale_factor(seq, pred, view, scaling)
        fig.add_trace(go.Scatter(
            y=pred.cam[:, track, view, 2] * scale, name=name, mode="lines",
            line=dict(color=_rgb(model_color(name)), width=2),
        ))
    fig.update_layout(
        title=f"Camera-space depth, track {track}, view {view}",
        xaxis_title="frame", yaxis_title="depth (m)",
        template="plotly_white", height=360,
    )
    return fig
