"""Build a TAPVid-MV prediction preview with MP4 overlays and Rerun RGB-D."""

from __future__ import annotations

import argparse
import colorsys
import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import tqdm
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont

from tapvidmv import dataloading
from tapvidmv.evaluation.evaluate_model import (
    _load_reconstruction_arrays,
    get_average_over_metrics,
    world_to_camera,
)
from tapvidmv.splits import tapvidmv_splits
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama

RERUN_RGBD_RADIUS = -2.0
RERUN_CAMERA_CENTER_RADIUS = 0.02
RERUN_CAMERA_CENTER_LINE_RADIUS = 0.0025
RERUN_RGBD_ERROR_MAX = 0.10
RERUN_GT_TRACK_RADIUS = -3.6
RERUN_PRED_TRACK_RADIUS = -3.6
RERUN_TRACK_HISTORY_RADIUS = -1.8
RERUN_ERROR_LINE_RADIUS = 0.0005
RERUN_TRACK_HISTORY_FRAMES = 10
RERUN_MAX_TRACKS = 72
RERUN_REVIEW_MAX_TRACKS = 20
RERUN_REVIEW_TRACK_RADIUS = -6.0
RERUN_REVIEW_HISTORY_RADIUS = -2.5
RERUN_REVIEW_REPROJECTION_THRESHOLD_PX = 2.0
RERUN_GT_TRACK_COLOR = np.array([255, 0, 255], dtype=np.uint8)
RERUN_REVIEW_GT_TRACK_COLOR = np.array([0, 255, 80], dtype=np.uint8)
RERUN_REVIEW_PRED_TRACK_COLOR = np.array([0, 190, 255], dtype=np.uint8)
RERUN_REVIEW_REPROJECTED_TRACK_COLOR = np.array([255, 64, 200], dtype=np.uint8)
RERUN_GT_CAMERA_COLOR = np.array([0, 255, 0], dtype=np.uint8)
VIDEO_LABEL_FONT = ImageFont.load_default(size=22)
RERUN_PRED_CAMERA_COLOR = np.array([255, 0, 0], dtype=np.uint8)
RERUN_UNMATCHED_RGBD_COLOR = np.array([80, 80, 80], dtype=np.uint8)
DEPTH_SOURCE_NAMES = {
    "gt": "GT",
    "vdpm": "V-DPM",
    "vggt_omega": "VGGT-Omega",
    "vggt": "VGGT",
    "pi3": "Pi3",
    "pi3x": "Pi3X",
    "dust3r": "DUSt3R",
}
STANDALONE_DEPTH_SOURCE_NAMES = {
    "st4rtrack": "-",
}
METHOD_DISPLAY_NAMES = {
    "st4rtrack": "St4RTrack",
}


def _track_review_crop_size(
        sequence: dataloading.SequenceData,
        view_idx: int,
) -> tuple[int, int]:
    """Return the source-image crop used by per-track review views."""
    _, image_width = sequence.views[view_idx].image_hw
    if sequence.root.parent.name == "harmony4d":
        assert sequence.num_views == 4
        crop_width = 320 if view_idx < 2 else 64
    else:
        crop_width = min(image_width, 320)
    return crop_width, round(crop_width * 9 / 16)


def parse_args() -> argparse.Namespace:
    """Parse prediction, dataset, artifact, and rendering options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapvidmv_dir", type=Path, default=Path("tapvidmv_dataset"))
    parser.add_argument("--tapvidmv_predictions", type=Path, default=Path("tapvidmv_predictions"))
    parser.add_argument("--preview_root", type=Path, default=Path("tapvidmv_predictions/previews"))
    parser.add_argument("--method", required=True)
    parser.add_argument("--data_source", required=True)
    parser.add_argument(
        "--sequences", default="",
        help="Comma-separated sequence names; empty means every sequence of the split.")
    parser.add_argument("--preview_depth_scaling", default="median_on_queries")
    parser.add_argument("--max_tracks", type=int, default=RERUN_MAX_TRACKS)
    parser.add_argument(
        "--jump_tracks", type=int, default=0,
        help="Instead of a random sample, show the N tracks whose lifted depth jumps most "
             "while the ground truth holds still.")
    parser.add_argument("--fps", type=int, default=10)
    # Paper visualisations need every pixel; a coarser cloud is a
    # sampling artefact a reader would read as missing geometry.
    parser.add_argument("--rrd_rgbd_stride", type=int, default=1)
    parser.add_argument("--metrics_only", action="store_true")
    parser.add_argument("--skip_mp4", action="store_true")
    parser.add_argument("--skip_rrd", action="store_true")
    parser.add_argument("--write_visuals_for_all_sequences", action="store_true")
    parser.add_argument("--report_href", default="../../../report/index.html")
    return parser.parse_args()


def project_camera(points_cam: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-space points and return pixel coordinates plus depth."""
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    z = points_cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = fx * points_cam[..., 0] / z + cx
        y = fy * points_cam[..., 1] / z + cy
    return np.stack([x, y], axis=-1).astype(np.float32), z.astype(np.float32)


def rainbow_colors(count: int) -> list[tuple[int, int, int]]:
    """Return ``count`` evenly spaced saturated RGB colors."""
    colors = []
    for idx in range(max(1, count)):
        r, g, b = colorsys.hsv_to_rgb(idx / max(1, count), 0.85, 1.0)
        colors.append((int(255 * r), int(255 * g), int(255 * b)))
    return colors


def draw_track_panel(
        image_rgb: np.ndarray,
        xy: np.ndarray,
        visibility: np.ndarray,
        track_ids: np.ndarray,
        colors: list[tuple[int, int, int]],
        frame_idx: int,
        label: str,
        query_t: np.ndarray,
        direction: str,
) -> np.ndarray:
    """Draw one frame's track trails and markers onto an image."""
    assert direction in ("forward", "backward")
    image = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(image)
    for local_idx, track_id in enumerate(track_ids):
        q = int(query_t[track_id])
        if direction == "forward":
            if frame_idx < q:
                continue
            trail_frames = range(max(q, frame_idx - 8), frame_idx + 1)
        elif direction == "backward":
            if frame_idx > q:
                continue
            trail_frames = range(min(q, frame_idx + 8), frame_idx - 1, -1)

        color = colors[local_idx]
        points = []
        for t in trail_frames:
            if visibility[t, track_id] and np.isfinite(xy[t, track_id]).all():
                points.append(tuple(np.rint(xy[t, track_id]).astype(int)))
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        if np.isfinite(xy[frame_idx, track_id]).all():
            x, y = np.rint(xy[frame_idx, track_id]).astype(int)
            if visibility[frame_idx, track_id]:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
            else:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
            if frame_idx == q:
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 255, 255), width=3)
    text_box = draw.textbbox((0, 0), label, font=VIDEO_LABEL_FONT)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    draw.rectangle((0, 0, text_w + 18, text_h + 14), fill=(255, 255, 255))
    draw.text((9, 7), label, fill=(0, 0, 0), font=VIDEO_LABEL_FONT)
    return np.asarray(image)


def write_mp4(frames: list[np.ndarray], out_path: Path, fps: int) -> None:
    """Encode frames to an H.264 MP4 via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        tmp_dir = Path(tmp)
        for idx, frame in enumerate(frames):
            Image.fromarray(frame).save(tmp_dir / f"{idx:06d}.png")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "%06d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            check=True,
        )


def rank_jumping_tracks(pred_cam_z, sequence, count, jump_m=0.15, gt_still_m=0.05):
    """Tracks whose lifted depth moves while the ground truth does not.

    The query view owns a track's depth, so the jump is measured there. A
    step counts only when the ground truth stays put over the same frame,
    which leaves the sampling artefact and excludes real motion.
    """
    query_view = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    tracks = np.arange(sequence.num_tracks)
    pred_z = pred_cam_z[:, tracks, query_view]
    gt_z = np.stack([
        world_to_camera(sequence.tracks_xyz, sequence.views[v].extrinsics_w2c)[:, :, 2][:, n]
        for n, v in zip(tracks, query_view)], axis=1)
    pred_step = np.abs(np.diff(pred_z, axis=0))
    gt_step = np.abs(np.diff(gt_z, axis=0))
    jump = np.isfinite(pred_step) & (pred_step > jump_m) & (gt_step < gt_still_m)
    score = np.where(jump, pred_step, 0.0).sum(axis=0)
    ranked = [int(i) for i in np.argsort(-score) if score[i] > 0][:count]
    return np.array(sorted(ranked), dtype=np.int64), jump


def choose_track_ids(visibility: np.ndarray, max_tracks: int, track_mask: np.ndarray | None = None) -> np.ndarray:
    """Choose up to ``max_tracks`` ever-visible (optionally masked) tracks."""
    visible_mask = visibility.any(axis=(0, 2))
    if track_mask is not None:
        assert track_mask.shape == visible_mask.shape
        visible_mask &= track_mask
    visible = np.flatnonzero(visible_mask)
    if max_tracks > 0 and len(visible) > max_tracks:
        rng = np.random.default_rng(72)
        visible = np.sort(rng.choice(visible, size=max_tracks, replace=False))
    return visible.astype(np.int64)


def load_preview_visibility(pred_dir: Path, num_views: int) -> np.ndarray:
    """Load per-view visibility, broadcasting global visibility if needed.

    Methods with no visibility head save neither file; every point is then
    drawn (visibility here only styles the preview).
    """
    perview_path = pred_dir / "visibility_perview.npy"
    if perview_path.exists():
        return np.load(perview_path)
    global_path = pred_dir / "visibility_global.npy"
    if global_path.exists():
        global_visibility = np.load(global_path)
        return np.repeat(global_visibility[:, :, None], num_views, axis=2)
    tracks = np.load(pred_dir / "tracks_xy_pixelspace.npy")
    return np.ones(tracks.shape[:2] + (num_views,), dtype=bool)


def mp4_label(path: Path) -> str:
    """Derive a human-readable label from an overlay MP4 filename."""
    parts = path.stem.split("_")
    view = parts[0].replace("view", "View ")
    direction = "Forward" if "forward" in parts else "Backward"
    if "queried" in parts:
        subset = "Query-view tracks"
    elif "non" in parts and "query" in parts:
        subset = "Non-query-view tracks"
    elif "all" in parts:
        subset = "All selected tracks"
    else:
        subset = "Track overlay"
    return f"{view} · {subset} · {direction}"


def write_preview_html(
        video_sections: list[tuple[str, str, list[Path]]],
        rrd_paths: list[Path],
        out_path: Path,
        report_href: str | None,
        pred_dir: Path,
        method_name: str,
        sequence_name: str,
        metrics_text: str,
) -> None:
    """Write the per-sequence preview page with videos and recordings."""
    video_html = []
    for title, description, paths in video_sections:
        cards = "\n".join(
            f"<article class=\"video-card\"><h3>{html.escape(mp4_label(path))}</h3>"
            f"<p class=\"video-filename\"><code>{html.escape(path.name)}</code></p>"
            f"<video controls preload=\"metadata\" src=\"{html.escape(path.name)}\"></video></article>"
            for path in paths
        )
        video_html.append(
            f"<section class=\"panel\"><div class=\"section-head\"><h2>{html.escape(title)}</h2>"
            f"<p>{html.escape(description)}</p></div><div class=\"video-grid\">{cards}</div></section>"
        )
    rrd_cards = []
    for path in rrd_paths:
        direction = path.stem.split("__")[-1].replace("_", " ").title()
        rrd_cards.append(f"""
<a class="rrd-card" href="{html.escape(path.name)}" download="{html.escape(path.name)}">
  <span class="rrd-icon">RRD</span>
  <span class="rrd-text"><strong>{html.escape(direction)}</strong><em>Download Rerun recording</em></span>
</a>
""")
    rrd_section = ""
    if rrd_cards:
        rrd_section = f"""
  <section class="panel">
    <div class="section-head"><h2>Rerun Recordings</h2><p>Saved RGB-D point-cloud recordings for qualitative inspection.</p></div>
    <div class="rrd-grid">{''.join(rrd_cards)}</div>
  </section>
"""
    track_review_section = ""
    track_review_dir = out_path.parent / "track_previews"
    track_review_index = track_review_dir / "index.html"
    if track_review_index.exists():
        track_review_count = len(json.loads((track_review_dir / "manifest.json").read_text()))
        track_review_section = f"""
  <section class="panel">
    <div class="section-head"><h2>Per-track Review</h2><p>Native Rerun captures with a GT-following 3D orbit and synchronized per-view overlays.</p></div>
    <div class="rrd-grid">
      <a class="rrd-card track-review-card" href="track_previews/index.html">
        <span class="rrd-icon track-review-icon">3D</span>
        <span class="rrd-text"><strong>{track_review_count} track videos</strong><em>Open the track-quality gallery</em></span>
      </a>
    </div>
  </section>
"""
    debug_section = ""
    debug_index = pred_dir / "debug_logs" / "index.html"
    if debug_index.exists():
        debug_href = os.path.relpath(debug_index, start=out_path.parent)
        debug_section = f"""
  <section class="panel">
    <div class="section-head"><h2>Debug Logs</h2><p>Method-specific intermediate diagnostics saved next to the prediction outputs.</p></div>
    <div class="rrd-grid">
      <a class="rrd-card" href="{html.escape(debug_href)}">
        <span class="rrd-icon">DBG</span>
        <span class="rrd-text"><strong>Debug Folder</strong><em>Open raw intermediate visualizations</em></span>
      </a>
    </div>
  </section>
"""
    config_cards = []
    config_path = pred_dir / "config.yaml"
    if config_path.exists():
        config_text = config_path.read_text()
        config_cards.append(f"""
<div class="config-card">
  <div class="config-title"><strong>{html.escape(config_path.name)}</strong><em>{html.escape(str(config_path))}</em></div>
  <pre class="config-code"><code>{html.escape(config_text)}</code></pre>
</div>
""")
    config_section = f"""
  <section class="panel">
    <div class="section-head"><h2>Config YAML</h2><p>Exact YAML configuration saved with this prediction output.</p></div>
    <div class="config-grid">{''.join(config_cards) if config_cards else '<p class="missing-config">No saved config.yaml found in this prediction directory.</p>'}</div>
  </section>
"""
    metrics_section = f"""
  <section class="panel">
    <div class="section-head"><h2>Metrics JSON</h2><p>Cached per-view metrics used by the aggregate report.</p></div>
    <pre class="config-code metrics-code"><code>{html.escape(metrics_text)}</code></pre>
  </section>
"""
    report_link = "" if report_href is None else f'<a class="pill" href="{html.escape(report_href)}">aggregate report</a>'
    method_parts = method_name.split("__")
    method_base = method_parts[1] if len(method_parts) >= 2 and method_parts[0] == "reconstruction" else method_name
    display_method = METHOD_DISPLAY_NAMES.get(method_base, method_base.replace("_", " "))
    depth_source = STANDALONE_DEPTH_SOURCE_NAMES.get(method_name, "standalone")
    if method_parts[0] == "reconstruction":
        source = "gt" if len(method_parts) == 2 else "__".join(method_parts[2:])
        depth_source = DEPTH_SOURCE_NAMES.get(source, source.replace("__", " / ").replace("_", " "))
        if depth_source.lower() == "gt":
            depth_source = "GT"
    out_path.write_text(
        f"""<!doctype html>
<meta charset=\"utf-8\">
<title>{html.escape(display_method)} · TAPVid-MV Preview</title>
<style>
:root {{
  color-scheme: light;
  --ink: #18201c;
  --muted: #66736d;
  --line: #d9e1dc;
  --panel: rgba(255, 255, 255, 0.88);
  --accent: #176c52;
  --wash: #f1f6ee;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink);
  background:
    radial-gradient(circle at 0 0, rgba(23, 108, 82, 0.14), transparent 28rem),
    linear-gradient(135deg, #fbfbf4 0%, #edf4f1 52%, #f8f3ed 100%);
}}
.page {{ width: min(1480px, calc(100vw - 48px)); margin: 0 auto; padding: 32px 0 48px; }}
.hero {{ margin-bottom: 18px; }}
h1 {{ margin: 0; font-size: clamp(28px, 4vw, 54px); letter-spacing: -0.045em; }}
.hero p, .section-head p {{ margin: 6px 0 0; color: var(--muted); }}
.panel {{
  margin-top: 18px;
  padding: 18px;
  border: 1px solid var(--line);
  border-radius: 22px;
  background: var(--panel);
  box-shadow: 0 18px 48px rgba(27, 45, 37, 0.10);
}}
.section-head {{ display: flex; gap: 14px; align-items: end; justify-content: space-between; flex-wrap: wrap; }}
h2 {{ margin: 0; font-size: 20px; letter-spacing: -0.02em; }}
.table-wrap {{ margin-top: 14px; overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; }}
table {{ width: 100%; border-collapse: collapse; background: white; }}
td, th {{ border-bottom: 1px solid #e6ece8; padding: 8px 10px; text-align: right; white-space: nowrap; }}
th {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); background: #f8faf8; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
tr:last-child td {{ border-bottom: 0; }}
tr.view-avg {{ background: #eaf3ff; font-weight: 650; }}
tr.view-0 {{ background: #f5fbef; }}
tr.view-1 {{ background: #fff8eb; }}
tr.view-2 {{ background: #f4f0ff; }}
tr.view-3 {{ background: #ecfbfb; }}
tr.view-4 {{ background: #fff0f5; }}
tr.view-5 {{ background: #f6f6f6; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
.pill {{
  display: inline-flex;
  padding: 7px 10px;
  border-radius: 999px;
  color: var(--accent);
  background: rgba(23, 108, 82, 0.10);
  text-decoration: none;
  font-size: 13px;
}}
.rrd-grid {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; }}
.rrd-card {{
  display: inline-flex;
  align-items: center;
  gap: 12px;
  min-width: 250px;
  padding: 13px 16px;
  border: 2px solid #0f766e;
  border-radius: 14px;
  background: linear-gradient(135deg, #ccfbf1, #ecfeff);
  color: #0f172a;
  text-decoration: none;
  box-shadow: 0 10px 28px rgba(15, 118, 110, 0.16);
}}
.rrd-icon {{
  display: grid;
  place-items: center;
  width: 56px;
  height: 56px;
  border-radius: 16px;
  background: #0f766e;
  color: white;
  font-size: 18px;
  font-weight: 900;
  letter-spacing: 0.04em;
}}
.track-review-card {{
  border-color: #c2410c;
  background: linear-gradient(135deg, #ffedd5, #fff7ed);
  box-shadow: 0 10px 28px rgba(194, 65, 12, 0.16);
}}
.track-review-icon {{ background: #c2410c; }}
.rrd-text {{ display: block; min-width: 0; }}
.rrd-text strong {{ display: block; color: #0f172a; font-size: 17px; line-height: 1.15; }}
.rrd-text em {{ display: block; margin-top: 3px; color: #334155; font-size: 14px; font-style: normal; }}
.video-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-top: 14px; }}
.video-card {{ padding: 10px; border: 1px solid var(--line); border-radius: 16px; background: #fbfdfb; }}
.video-card h3 {{ margin: 0 0 4px; color: #0f172a; font-size: 15px; font-weight: 800; }}
.video-filename {{ margin: 0 0 8px; color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }}
video {{ display: block; width: 100%; border-radius: 12px; background: #e8ece9; }}
.method-detail {{
  margin-top: 10px;
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 4px 12px;
  color: var(--muted);
  font-size: 14px;
}}
.method-detail code {{
  color: #0f172a;
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  overflow-wrap: anywhere;
}}
.config-grid {{ display: grid; gap: 12px; margin-top: 12px; }}
.config-card {{
  overflow: hidden;
  border: 1px solid #1e293b;
  border-radius: 16px;
  background: #0f172a;
  box-shadow: 0 18px 40px rgba(15, 23, 42, 0.18);
}}
.config-title {{
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.26);
  color: #f8fafc;
}}
.config-title em {{
  min-width: 0;
  color: #94a3b8;
  font-size: 12px;
  font-style: normal;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
.config-code {{
  max-height: 420px;
  margin: 0;
  padding: 14px;
  overflow: auto;
  color: #dbeafe;
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 13px;
  line-height: 1.45;
}}
.metrics-code {{
  margin-top: 12px;
  border: 1px solid #1e293b;
  border-radius: 16px;
  background: #0f172a;
  color: #e2e8f0;
}}
.metrics-code code {{ color: inherit; }}
.missing-config {{ margin: 10px 0 0; color: var(--muted); }}
@media (max-width: 680px) {{
  .page {{ width: min(100vw - 24px, 1480px); padding-top: 20px; }}
  .panel {{ padding: 12px; border-radius: 16px; }}
  .video-grid {{ grid-template-columns: 1fr; }}
  .method-detail {{ grid-template-columns: 1fr; }}
}}
</style>
<main class=\"page\">
  <header class=\"hero\">
    <h1>{html.escape(display_method)}</h1>
    <p>TAPVid-MV qualitative preview with GT-vs-prediction videos and Rerun RGB-D recordings for one sequence.</p>
    <div class=\"method-detail\"><strong>Method id</strong><code>{html.escape(method_name)}</code><strong>Sequence</strong><code>{html.escape(sequence_name)}</code><strong>Depth source</strong><code>{html.escape(depth_source)}</code></div>
    <div class=\"pill-row\">{report_link}<span class=\"pill\">method: {html.escape(method_name)}</span><span class=\"pill\">depth: {html.escape(depth_source)}</span></div>
  </header>
  {rrd_section}
  {track_review_section}
  {debug_section}
  {config_section}
  {''.join(video_html)}
  {metrics_section}
</main>
""",
        encoding="utf-8",
    )


def write_data_source_index(
        *,
        out_dir: Path,
        method: str,
        data_source: str,
        sequence_names: list[str],
        report_href: str | None,
) -> None:
    """Write the per-method/data-source index of sequence previews."""
    sequence_cards = []
    metric_sections = []
    per_sequence_metrics = []
    for sequence_name in sequence_names:
        sequence_dir = out_dir / sequence_name
        metrics_path = sequence_dir / "metrics.json"
        assert metrics_path.exists()
        metrics_text = metrics_path.read_text()
        metrics_payload = json.loads(metrics_text)
        metrics = metrics_payload["metrics"] if isinstance(metrics_payload, dict) and "metrics" in metrics_payload else metrics_payload
        if isinstance(metrics, list):
            metrics = [view_metrics for view_metrics in metrics if view_metrics]
            per_sequence_metrics.append(get_average_over_metrics(metrics) if metrics else {})
        else:
            per_sequence_metrics.append(metrics)
        mp4s = sorted(sequence_dir.glob("*.mp4"))
        rrds = sorted(sequence_dir.glob("*.rrd"))
        preview_href = f"{html.escape(sequence_name)}/index.html" if (sequence_dir / "index.html").exists() else ""
        track_review_dir = sequence_dir / "track_previews"
        track_review_index = track_review_dir / "index.html"
        track_review_badge = ""
        if track_review_index.exists():
            track_review_count = len(json.loads((track_review_dir / "manifest.json").read_text()))
            track_review_badge = (
                f'<a class="badge track-review" href="{html.escape(sequence_name)}/track_previews/index.html">'
                f"Tracks {track_review_count}</a>"
            )
        title = html.escape(sequence_name)
        card_class = "sequence-card" if preview_href else "sequence-card no-preview"
        preview_badge = (
            f'<a class="badge preview" href="{preview_href}">Preview</a>'
            if preview_href
            else '<span class="badge muted">No preview</span>'
        )
        rrd_badges = "".join(
            f'<a class="badge rrd" href="{html.escape(os.path.relpath(path, out_dir))}" '
            f'title="{html.escape(path.name)}">{"RRD" if len(rrds) == 1 else f"RRD {idx + 1}"}</a>'
            for idx, path in enumerate(rrds)
        )
        if not rrd_badges:
            rrd_badges = '<span class="badge muted">RRD x0</span>'
        mp4_badges = "".join(
            f'<a class="badge mp4" href="{html.escape(os.path.relpath(path, out_dir))}" '
            f'title="{html.escape(path.name)}">{html.escape(mp4_label(path))}</a>'
            for path in mp4s
        )
        if not mp4_badges:
            mp4_badges = '<span class="badge muted">MP4 x0</span>'
        sequence_cards.append(f"""
      <article class="{card_class}">
        <strong>{title}</strong>
        <span class="badge-row">{preview_badge}{track_review_badge}{rrd_badges}{mp4_badges}</span>
      </article>
""")
        metric_sections.append(f"""
      <details class="metric-details">
        <summary>{title} metrics.json</summary>
        <pre class="code"><code>{html.escape(metrics_text)}</code></pre>
      </details>
""")
    available_metrics = [metrics for metrics in per_sequence_metrics if metrics]
    aggregate_metrics_text = json.dumps(get_average_over_metrics(available_metrics), indent=2, sort_keys=True)
    report_link = "" if report_href is None else f'<a class="pill" href="{html.escape(report_href)}">aggregate report</a>'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(f"""<!doctype html>
<meta charset="utf-8">
<title>{html.escape(method)} · {html.escape(data_source)} · TAPVid-MV Metrics</title>
<style>
body {{
  margin: 0;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #18201c;
  background: linear-gradient(135deg, #fbfbf4 0%, #edf4f1 52%, #f8f3ed 100%);
}}
.page {{ width: min(1300px, calc(100vw - 48px)); margin: 0 auto; padding: 32px 0 48px; }}
h1 {{ margin: 0; font-size: clamp(28px, 4vw, 50px); letter-spacing: -0.045em; }}
.hero p {{ color: #66736d; }}
.panel {{
  margin-top: 18px;
  padding: 18px;
  border: 1px solid #d9e1dc;
  border-radius: 22px;
  background: rgba(255, 255, 255, 0.88);
  box-shadow: 0 18px 48px rgba(27, 45, 37, 0.10);
}}
.section-head {{ display: flex; gap: 14px; align-items: center; justify-content: space-between; flex-wrap: wrap; }}
h2 {{ margin: 0; font-size: 18px; letter-spacing: -0.02em; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.pill {{
  display: inline-flex;
  padding: 7px 10px;
  border-radius: 999px;
  color: #176c52;
  background: rgba(23, 108, 82, 0.10);
  text-decoration: none;
  font-size: 13px;
}}
.sequence-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-top: 14px; }}
.sequence-card {{
  display: grid;
  gap: 10px;
  padding: 14px;
  border: 2px solid #0f766e;
  border-radius: 16px;
  background: linear-gradient(135deg, #ecfeff, #f0fdf4);
  color: #0f172a;
  text-decoration: none;
  box-shadow: 0 12px 30px rgba(15, 118, 110, .14);
}}
.sequence-card.no-preview {{ border-color: #cbd5e1; background: #f8fafc; box-shadow: none; }}
.sequence-card strong {{ overflow-wrap: anywhere; }}
.badge-row {{ display: flex; flex-wrap: wrap; gap: 7px; }}
.badge {{
  display: inline-flex;
  align-items: center;
  padding: 6px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 900;
  letter-spacing: .035em;
  text-transform: uppercase;
  text-decoration: none;
}}
.badge.preview {{ color: #064e3b; background: #bbf7d0; }}
.badge.track-review {{ color: #831843; background: #fbcfe8; }}
.badge.rrd {{ color: #7c2d12; background: #fed7aa; }}
.badge.mp4 {{ color: #1e3a8a; background: #bfdbfe; }}
.badge.muted {{ color: #64748b; background: #e2e8f0; }}
.metric-details {{
  margin-top: 10px;
  border: 1px solid #d9e1dc;
  border-radius: 14px;
  background: rgba(255, 255, 255, .82);
  overflow: hidden;
}}
.metric-details summary {{ cursor: pointer; padding: 11px 13px; font-weight: 800; }}
.metric-details .code {{ margin: 0; border-radius: 0; }}
.code {{
  max-height: 520px;
  margin: 12px 0 0;
  padding: 14px;
  overflow: auto;
  border-radius: 16px;
  background: #0f172a;
  color: #dbeafe;
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 13px;
  line-height: 1.45;
}}
</style>
<main class="page">
  <header class="hero">
    <h1>{html.escape(method)}</h1>
    <p>Cached TAPVid-MV metrics for <code>{html.escape(data_source)}</code>. {len(sequence_names)} sequence(s).</p>
    <div class="pill-row">{report_link}<span class="pill">method: {html.escape(method)}</span><span class="pill">data: {html.escape(data_source)}</span></div>
  </header>
  <section class="panel">
    <div class="section-head"><h2>Sequences</h2><p>Open a sequence preview; badges show whether visual artifacts are already present.</p></div>
    <div class="sequence-grid">{''.join(sequence_cards)}</div>
  </section>
  <section class="panel">
    <div class="section-head"><h2>Aggregate Metrics</h2><p>Average over the cached per-sequence evaluator metrics.</p></div>
    <pre class="code"><code>{html.escape(aggregate_metrics_text)}</code></pre>
  </section>
  <section class="panel">
    <div class="section-head"><h2>Metrics JSON</h2><p>Cached per-sequence metrics used by the aggregate report.</p></div>
    {''.join(metric_sections)}
  </section>
</main>
""")


def _intrinsics_matrix(intrinsics: np.ndarray) -> np.ndarray:
    """Convert compact ``(fx, fy, cx, cy)`` or preserve a full 3x3 matrix."""
    if intrinsics.shape == (3, 3):
        return intrinsics.astype(np.float32, copy=False)
    fx, fy, cx, cy = [float(value) for value in intrinsics]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _depth_points_world(
        depth: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
        valid: np.ndarray,
) -> np.ndarray:
    """Unproject masked depth pixels into the camera's world frame."""
    height, width = depth.shape
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    z = depth[valid].astype(np.float32)
    x = (xs[valid].astype(np.float32) - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (ys[valid].astype(np.float32) - intrinsics[1, 2]) * z / intrinsics[1, 1]
    points_cam = np.stack([x, y, z], axis=-1)
    world_from_camera = np.linalg.inv(extrinsics_w2c)
    return points_cam @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def _apply_sim3(points: np.ndarray, alignment: tuple[float, np.ndarray, np.ndarray]) -> np.ndarray:
    """Apply a row-vector Sim(3) alignment to 3D points."""
    scale, rotation, translation = alignment
    return scale * (points @ rotation.T) + translation


def _apply_sim3_to_w2c(extrinsics_w2c: np.ndarray, alignment: tuple[float, np.ndarray, np.ndarray]) -> np.ndarray:
    """Express one world-to-camera matrix after a world-frame Sim(3)."""
    scale, rotation, translation = alignment
    rot_old = extrinsics_w2c[:3, :3]
    trans_old = extrinsics_w2c[:3, 3]
    rot_new = rot_old @ rotation.T
    out = extrinsics_w2c.copy()
    out[:3, :3] = rot_new
    out[:3, 3] = scale * trans_old - rot_new @ translation
    return out


def _error_colors(error: np.ndarray) -> np.ndarray:
    """Map point errors to JET colors, gray where the error is undefined."""
    error = np.asarray(error, dtype=np.float32)
    colors = np.tile(RERUN_UNMATCHED_RGBD_COLOR[None], (error.size, 1))
    finite = np.isfinite(error)
    if finite.any():
        clipped = np.clip(error[finite], 0.0, RERUN_RGBD_ERROR_MAX)
        error_u8 = np.round(clipped / RERUN_RGBD_ERROR_MAX * 255.0).astype(np.uint8)
        colors[finite] = cv2.applyColorMap(error_u8[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
    return colors.astype(np.uint8, copy=False)


def _track_history_strips(
        tracks: np.ndarray,
        visibility: np.ndarray,
        query_t: np.ndarray,
        query_view_mask: np.ndarray,
        frame_idx: int,
        direction: str,
        require_visible: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Build per-track line strips over the trailing history window."""
    strips = []
    track_ids = []
    strip_visibility = []
    for track_id in np.flatnonzero(query_view_mask):
        if direction == "forward":
            frames = range(max(int(query_t[track_id]), frame_idx - RERUN_TRACK_HISTORY_FRAMES), frame_idx)
        else:
            frames = range(frame_idx, min(int(query_t[track_id]), frame_idx + RERUN_TRACK_HISTORY_FRAMES))
        for first_frame in frames:
            second_frame = first_frame + 1
            if require_visible and not (visibility[first_frame, track_id] and visibility[second_frame, track_id]):
                continue
            strip = np.stack([tracks[first_frame, track_id], tracks[second_frame, track_id]], axis=0)
            if not np.isfinite(strip).all():
                continue
            strips.append(strip)
            track_ids.append(track_id)
            strip_visibility.append(visibility[second_frame, track_id])
    if len(strips) == 0:
        return None, None, None
    return (
        np.stack(strips, axis=0).astype(np.float32),
        np.asarray(track_ids, dtype=np.int64),
        np.asarray(strip_visibility, dtype=bool),
    )


def _error_history_strips(
        gt_tracks: np.ndarray,
        pred_tracks: np.ndarray,
        pred_finite: np.ndarray,
        query_t: np.ndarray,
        query_view_mask: np.ndarray,
        frame_idx: int,
        direction: str,
) -> np.ndarray | None:
    """Build recent GT-to-prediction error strips for track histories."""
    strips = []
    for track_id in np.flatnonzero(query_view_mask):
        if direction == "forward":
            frames = range(max(int(query_t[track_id]), frame_idx - RERUN_TRACK_HISTORY_FRAMES), frame_idx + 1)
        else:
            frames = range(frame_idx, min(int(query_t[track_id]), frame_idx + RERUN_TRACK_HISTORY_FRAMES) + 1)
        for history_frame in frames:
            if not pred_finite[history_frame, track_id]:
                continue
            strip = np.stack([gt_tracks[history_frame, track_id], pred_tracks[history_frame, track_id]], axis=0)
            if not np.isfinite(strip).all():
                continue
            strips.append(strip)
    if len(strips) == 0:
        return None
    return np.stack(strips, axis=0).astype(np.float32)


def _send_track_points(
        path: str,
        points: np.ndarray,
        valid: np.ndarray,
        visible: np.ndarray,
        color: np.ndarray,
        radius: float,
) -> None:
    """Log one independently toggleable point over the complete frame timeline."""
    assert points.ndim == 2 and points.shape[1] in (2, 3)
    assert points.shape[0] == valid.shape[0] == visible.shape[0]
    positions = points.astype(np.float32, copy=True)
    positions[~valid] = np.nan
    dim_color = (color.astype(np.float32) * 0.55).astype(np.uint8)
    packed_color = np.uint32(
        (int(color[0]) << 24) | (int(color[1]) << 16) | (int(color[2]) << 8) | 255
    )
    packed_dim_color = np.uint32(
        (int(dim_color[0]) << 24) | (int(dim_color[1]) << 16) | (int(dim_color[2]) << 8) | 255
    )
    colors = np.where(visible, packed_color, packed_dim_color).astype(np.uint32)
    archetype = rr.Points2D if points.shape[1] == 2 else rr.Points3D
    rr.send_columns(
        path,
        indexes=[rr.TimeColumn("frame", sequence=np.arange(points.shape[0]))],
        columns=archetype.columns(
            positions=positions,
            colors=colors,
            radii=np.full(points.shape[0], radius, dtype=np.float32),
        ),
    )


def _send_track_history(
        path: str,
        points: np.ndarray,
        valid: np.ndarray,
        color: np.ndarray,
        radius: float,
        direction: str,
) -> None:
    """Log a causal rolling history without exposing future trajectory points."""
    assert direction in ("forward", "backward")
    assert points.ndim == 2 and points.shape[0] == valid.shape[0]
    valid = valid & np.isfinite(points).all(axis=-1)
    empty = np.empty((0, points.shape[1]), dtype=np.float32)
    strips = []
    for frame_idx in range(points.shape[0]):
        if not valid[frame_idx]:
            strips.append(empty)
            continue
        if direction == "forward":
            start = max(0, frame_idx - RERUN_TRACK_HISTORY_FRAMES)
            invalid = np.flatnonzero(~valid[start:frame_idx + 1])
            if invalid.size:
                start += int(invalid[-1]) + 1
            strip = points[start:frame_idx + 1]
        else:
            end = min(points.shape[0], frame_idx + RERUN_TRACK_HISTORY_FRAMES + 1)
            invalid = np.flatnonzero(~valid[frame_idx:end])
            if invalid.size:
                end = frame_idx + int(invalid[0])
            strip = points[frame_idx:end]
        strips.append(strip.astype(np.float32) if len(strip) >= 2 else empty)

    archetype = rr.LineStrips2D if points.shape[1] == 2 else rr.LineStrips3D
    packed_color = np.uint32(
        (int(color[0]) << 24) | (int(color[1]) << 16) | (int(color[2]) << 8) | 255
    )
    rr.send_columns(
        path,
        indexes=[rr.TimeColumn("frame", sequence=np.arange(points.shape[0]))],
        columns=archetype.columns(
            strips=strips,
            colors=np.full(points.shape[0], packed_color, dtype=np.uint32),
            radii=np.full(points.shape[0], radius, dtype=np.float32),
        ),
    )


def _log_individual_track_inspection(
        sequence: dataloading.SequenceData,
        pred_xy: np.ndarray,
        pred_projected_xy: np.ndarray,
        pred_world: np.ndarray,
        pred_visibility: np.ndarray,
        pred_cam_z: np.ndarray,
        track_ids: np.ndarray,
        query_t: np.ndarray,
        direction: str,
        gt_root: str,
        pred_root: str,
) -> None:
    """Log matched GT/prediction tracks as individually toggleable 2D/3D entities."""
    num_frames = sequence.num_frames
    assert pred_xy.shape == (num_frames, sequence.num_tracks, sequence.num_views, 2)
    assert pred_projected_xy.shape == pred_xy.shape
    assert pred_world.shape == (num_frames, sequence.num_tracks, sequence.num_views, 3)
    assert pred_visibility.shape == (num_frames, sequence.num_tracks, sequence.num_views)
    frames = np.arange(num_frames)[:, None]
    active = frames >= query_t[None] if direction == "forward" else frames <= query_t[None]
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    gt_visibility = np.stack([view.visibility for view in sequence.views], axis=-1)
    visible_anywhere = gt_visibility.any(axis=-1)
    gt_color = RERUN_REVIEW_GT_TRACK_COLOR
    pred_color = RERUN_REVIEW_PRED_TRACK_COLOR
    gt_dim_color = (gt_color.astype(np.float32) * 0.55).astype(np.uint8)
    pred_dim_color = (pred_color.astype(np.float32) * 0.55).astype(np.uint8)

    for track_id in track_ids:
        track_name = f"track-{track_id:04d}"
        active_track = active[:, track_id]
        query_frame = int(query_t[track_id])
        query_view = int(query_v[track_id])
        query_reference_root = f"{gt_root}/query-reference/{track_name}"
        rr.log(
            f"{query_reference_root}/image",
            rr.Image(sequence.views[query_view].images[query_frame]),
            static=True,
        )
        rr.log(
            f"{query_reference_root}/point",
            rr.Points2D(
                sequence.queries_xytv[track_id, :2][None],
                colors=gt_color,
                radii=RERUN_REVIEW_TRACK_RADIUS,
            ),
            static=True,
        )
        gt_track = sequence.tracks_xyz[:, track_id]
        gt_finite = active_track & np.isfinite(gt_track).all(axis=-1)
        gt_visible = visible_anywhere[:, track_id]
        gt_3d_path = f"{gt_root}/tracks/individual-track/{track_name}"
        _send_track_points(
            f"{gt_3d_path}/location",
            gt_track,
            gt_finite,
            gt_visible,
            gt_color,
            RERUN_REVIEW_TRACK_RADIUS,
        )
        _send_track_history(
            f"{gt_3d_path}/history-visible",
            gt_track,
            gt_finite & gt_visible,
            gt_color,
            RERUN_REVIEW_HISTORY_RADIUS,
            direction,
        )
        _send_track_history(
            f"{gt_3d_path}/history-occluded",
            gt_track,
            gt_finite & ~gt_visible,
            gt_dim_color,
            RERUN_REVIEW_HISTORY_RADIUS,
            direction,
        )

        for view_idx, view in enumerate(sequence.views):
            view_name = f"view{view_idx}"
            gt_cam = world_to_camera(gt_track[:, None], view.extrinsics_w2c)[:, 0]
            gt_xy, gt_z = project_camera(gt_cam, view.intrinsics)
            gt_visible_v = view.visibility[:, track_id]
            gt_valid_2d = active_track & gt_visible_v & np.isfinite(gt_xy).all(axis=-1) & (gt_z > 0.0)
            gt_2d_path = f"{gt_root}/cameras/{view_name}/overlays/gt/individual-track/{track_name}"
            _send_track_points(
                f"{gt_2d_path}/location",
                gt_xy,
                gt_valid_2d,
                gt_visible_v,
                gt_color,
                RERUN_REVIEW_TRACK_RADIUS,
            )
            _send_track_history(
                f"{gt_2d_path}/history",
                gt_xy,
                gt_valid_2d,
                gt_color,
                RERUN_REVIEW_HISTORY_RADIUS,
                direction,
            )

            pred_track_xy = pred_xy[:, track_id, view_idx]
            pred_visible_v = pred_visibility[:, track_id, view_idx]
            # A point behind the camera projects to a finite but mirrored
            # pixel; a trail through it sweeps across the image.
            pred_valid_2d = (active_track & np.isfinite(pred_track_xy).all(axis=-1)
                             & (pred_cam_z[:, track_id, view_idx] > 0.0))
            pred_2d_path = f"{gt_root}/cameras/{view_name}/overlays/pred/individual-track/{track_name}"
            _send_track_points(
                f"{pred_2d_path}/location",
                pred_track_xy,
                pred_valid_2d,
                pred_visible_v,
                pred_color,
                RERUN_REVIEW_TRACK_RADIUS,
            )
            _send_track_history(
                f"{pred_2d_path}/history-visible",
                pred_track_xy,
                pred_valid_2d & pred_visible_v,
                pred_color,
                RERUN_REVIEW_HISTORY_RADIUS,
                direction,
            )
            _send_track_history(
                f"{pred_2d_path}/history-occluded",
                pred_track_xy,
                pred_valid_2d & ~pred_visible_v,
                pred_dim_color,
                RERUN_REVIEW_HISTORY_RADIUS,
                direction,
            )
            projected_xy = pred_projected_xy[:, track_id, view_idx]
            projection_disagreement = (
                    pred_valid_2d
                    & np.isfinite(projected_xy).all(axis=-1)
                    & (
                            np.linalg.norm(projected_xy - pred_track_xy, axis=-1)
                            > RERUN_REVIEW_REPROJECTION_THRESHOLD_PX
                    )
            )
            if np.any(projection_disagreement):
                _send_track_points(
                    f"{pred_2d_path}/camera-space-projection-disagreement",
                    projected_xy,
                    projection_disagreement,
                    pred_visible_v,
                    RERUN_REVIEW_REPROJECTED_TRACK_COLOR,
                    RERUN_REVIEW_TRACK_RADIUS,
                )

            if view_idx != query_v[track_id]:
                continue
            pred_track_world = pred_world[:, track_id, view_idx]
            pred_finite = active_track & np.isfinite(pred_track_world).all(axis=-1)
            pred_3d_path = (
                f"{pred_root}/tracks/2-transformed-for-camera-space-metrics/individual-track/"
                f"{track_name}/{view_name}"
            )
            _send_track_points(
                f"{pred_3d_path}/location",
                pred_track_world,
                pred_finite,
                pred_visible_v,
                pred_color,
                RERUN_REVIEW_TRACK_RADIUS,
            )
            _send_track_history(
                f"{pred_3d_path}/history-visible",
                pred_track_world,
                pred_finite & pred_visible_v,
                pred_color,
                RERUN_REVIEW_HISTORY_RADIUS,
                direction,
            )
            _send_track_history(
                f"{pred_3d_path}/history-occluded",
                pred_track_world,
                pred_finite & ~pred_visible_v,
                pred_dim_color,
                RERUN_REVIEW_HISTORY_RADIUS,
                direction,
            )
            error_valid = pred_finite & gt_finite
            error_strips = np.stack([gt_track, pred_track_world], axis=1).astype(np.float32)
            error_strips[~error_valid] = np.nan
            rr.send_columns(
                f"{pred_3d_path}/to-gt-error",
                indexes=[rr.TimeColumn("frame", sequence=np.arange(num_frames))],
                columns=rr.LineStrips3D.columns(
                    strips=error_strips,
                    colors=np.full(num_frames, 0xFF0000FF, dtype=np.uint32),
                    radii=np.full(num_frames, RERUN_ERROR_LINE_RADIUS, dtype=np.float32),
                ),
            )


def _rerun_2d_track_grids(
        sequence: dataloading.SequenceData,
        gt_root: str,
        track_name: str | None,
) -> tuple[rrb.Grid, rrb.Grid]:
    """Build matched per-view grids for GT and predicted 2D overlays."""
    gt_views = []
    pred_views = []
    for view_idx, view in enumerate(sequence.views):
        camera_path = f"{gt_root}/cameras/view{view_idx}"
        height, width = view.image_hw
        bounds = rrb.VisualBounds2D(
            x_range=[-0.5, width - 0.5],
            y_range=[-0.5, height - 0.5],
        )
        if track_name is None:
            gt_overlay = f"/{camera_path}/overlays/gt/all-tracks"
            pred_overlay = f"/{camera_path}/overlays/pred/all-tracks"
        else:
            gt_overlay = f"/{camera_path}/overlays/gt/individual-track/{track_name}/**"
            pred_overlay = f"/{camera_path}/overlays/pred/individual-track/{track_name}/**"
        gt_views.append(
            rrb.Spatial2DView(
                origin=camera_path,
                contents=[
                    f"/{camera_path}/rgb",
                    gt_overlay,
                ],
                name=f"GT · view {view_idx}",
                visual_bounds=bounds,
            )
        )
        pred_views.append(
            rrb.Spatial2DView(
                origin=camera_path,
                contents=[
                    f"/{camera_path}/rgb",
                    pred_overlay,
                ],
                name=f"Prediction · view {view_idx}",
                visual_bounds=bounds,
            )
        )

    return (
        rrb.Grid(*gt_views, grid_columns=sequence.num_views, name="GT 2D tracks"),
        rrb.Grid(*pred_views, grid_columns=sequence.num_views, name="Predicted 2D tracks"),
    )


def _rerun_track_review_layout(
        sequence: dataloading.SequenceData,
        direction_path: str,
        gt_root: str,
        pred_root: str,
        track_name: str,
        spin_speed: float = 0.0,
) -> rrb.Vertical:
    """Compose synchronized 3D, 2D, and query-reference review panels."""
    pred_tracks_root = f"{pred_root}/tracks/2-transformed-for-camera-space-metrics"
    gt_query = f"/{gt_root}"
    pred_query = f"/{pred_root}"
    pred_tracks_query = f"/{pred_tracks_root}"
    track_contents = [
        f"{gt_query}/tracks/individual-track/{track_name}/**",
        f"{pred_tracks_query}/individual-track/{track_name}/**",
    ]
    track_id = int(track_name.removeprefix("track-"))
    query_frame = int(round(float(sequence.queries_xytv[track_id, 2])))
    query_view = int(round(float(sequence.queries_xytv[track_id, 3])))
    look_target = sequence.tracks_xyz[query_frame, track_id].astype(np.float64)

    def track_view(
            name: str,
            tracking_entity: str,
            geometry_contents: list[str],
            eye_offset: np.ndarray,
            overrides: dict[str, rr.Points3D | rr.LineStrips3D] | None = None,
    ) -> rrb.Spatial3DView:
        """Create one orbital 3D panel centered on the selected track."""
        return rrb.Spatial3DView(
            origin=direction_path,
            contents=[*geometry_contents, *track_contents],
            overrides=overrides,
            name=name,
            background=[18, 20, 24],
            line_grid=rrb.LineGrid3D(visible=False),
            spatial_information=rrb.SpatialInformation(
                target_frame=f"tf#{direction_path}",
                show_axes=False,
                show_bounding_box=False,
            ),
            eye_controls=rrb.EyeControls3D(
                kind=rrb.Eye3DKind.Orbital,
                position=look_target + eye_offset,
                look_target=look_target,
                eye_up=[0.0, 0.0, 1.0],
                tracking_entity=tracking_entity,
                spin_speed=spin_speed,
            ),
        )

    gt_tracking_entity = f"{gt_query}/tracks/individual-track/{track_name}/location"
    pred_track_view_root = f"{pred_tracks_query}/individual-track/{track_name}/view{query_view}"
    pred_tracking_entity = f"{pred_track_view_root}/location"
    error_view_overrides = {
        gt_tracking_entity: rr.Points3D.from_fields(radii=-2.5),
        pred_tracking_entity: rr.Points3D.from_fields(radii=-2.5),
        f"{pred_track_view_root}/to-gt-error": rr.LineStrips3D.from_fields(radii=-1.0),
    }
    has_gt_depth = sequence.views[0].depth is not None
    assert all((view.depth is not None) == has_gt_depth for view in sequence.views)
    gt_geometry = (
        [f"{gt_query}/rgbd/**"]
        if has_gt_depth
        else [f"{gt_query}/tracks/locations/**"]
    )
    context_eye_offset = np.array([0.8, -0.8, 0.5])
    error_eye_offset = 0.25 * context_eye_offset
    predicted_geometry = [
        f"{pred_query}/rgbd/**",
        f"{pred_query}/pointmap-error/**",
    ]
    prediction_geometry = [*gt_geometry, *predicted_geometry]
    gt_grid, pred_grid = _rerun_2d_track_grids(sequence, gt_root, track_name)
    query_reference_root = f"{gt_root}/query-reference/{track_name}"
    query_height, query_width = sequence.views[query_view].image_hw
    query_reference = rrb.Spatial2DView(
        origin=query_reference_root,
        contents=[f"/{query_reference_root}/image", f"/{query_reference_root}/point"],
        name=f"Query · frame {query_frame} · view {query_view}",
        visual_bounds=rrb.VisualBounds2D(
            x_range=[-0.5, query_width - 0.5],
            y_range=[-0.5, query_height - 0.5],
        ),
    )
    return rrb.Vertical(
        rrb.Horizontal(
            track_view("GT-following 3D", gt_tracking_entity, gt_geometry, context_eye_offset),
            track_view("Prediction-following 3D", pred_tracking_entity, prediction_geometry, context_eye_offset),
            track_view("Unoccluded track error", gt_tracking_entity, [], error_eye_offset, error_view_overrides),
            column_shares=[1.0, 1.0, 0.45],
            name="3D track review",
        ),
        rrb.Horizontal(
            rrb.Vertical(gt_grid, pred_grid, row_shares=[1.0, 1.0], name="GT and prediction 2D tracks"),
            query_reference,
            column_shares=[4.0, 1.0],
            name="2D track review",
        ),
        row_shares=[2.0, 2.0],
        name=track_name,
    )


# GT depth too sparse or unreliable to constrain a geometry fit; these
# datasets align on cameras instead.
CAMERA_ALIGNED_DATASETS = {"harmony4d", "egoexo4d"}



def _camera_centers(extrinsics_w2c: np.ndarray) -> np.ndarray:
    """Return camera centers in world coordinates for (..., 4, 4) poses."""
    rotations = extrinsics_w2c[..., :3, :3].astype(np.float64)
    translations = extrinsics_w2c[..., :3, 3].astype(np.float64)
    return -np.einsum("...ji,...j->...i", rotations, translations)


def static_view_alignment(
        sequence: dataloading.SequenceData,
        pred_dir: Path,
        estimated_extrinsics: np.ndarray,
        view_idx: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Align a static view by its camera pose, scaled by query-median depth.

    A static camera's path is a single point, so no trajectory fit exists.
    The pose still fixes everything except size: placing the predicted
    camera exactly onto the GT camera sets rotation and translation. The
    remaining unknown, the monocular scale, comes from the tracked points:
    the median ratio of GT to predicted depth at each track's query frame,
    computed with the evaluator's exact statistic: the median GT norm over
    the median predicted norm at the visible query-frame points, falling
    back to the all-visible medians when no query point supports it.
    """
    est_w2c = estimated_extrinsics[view_idx, 0].astype(np.float64)
    gt_w2c = sequence.views[view_idx].extrinsics_w2c[0].astype(np.float64)
    camera_path = Path(pred_dir) / "tracks_xyz_cameraspace.npy"
    assert camera_path.exists(), camera_path
    view = sequence.views[view_idx]
    pred_cam = np.load(camera_path)[:, :, view_idx].astype(np.float64)
    gt_h = np.concatenate([sequence.tracks_xyz,
                           np.ones((*sequence.tracks_xyz.shape[:2], 1), dtype=np.float32)], axis=-1)
    gt_cam = np.einsum("tij,tnj->tni", view.extrinsics_w2c, gt_h)[..., :3].astype(np.float64)
    gt_norms = np.linalg.norm(gt_cam, axis=-1)
    pred_norms = np.linalg.norm(pred_cam, axis=-1)
    valid = view.visibility & np.isfinite(pred_cam).all(axis=-1)
    gt_norms = np.where(valid, gt_norms, np.nan)
    pred_norms = np.where(valid, pred_norms, np.nan)
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    track_ids = np.arange(sequence.num_tracks)
    gt_query = gt_norms[query_t, track_ids]
    pred_query = pred_norms[query_t, track_ids]
    support = np.isfinite(gt_query) & np.isfinite(pred_query)
    if np.any(support):
        scale = float(np.median(gt_query[support]) / np.median(pred_query[support]))
    else:
        # The evaluator's own fallback: the all-visible median scale.
        scale = float(np.nanmedian(gt_norms) / np.nanmedian(pred_norms))
    assert np.isfinite(scale) and scale > 0.0
    rotation = gt_w2c[:3, :3].T @ est_w2c[:3, :3]
    gt_center = -gt_w2c[:3, :3].T @ gt_w2c[:3, 3]
    est_center = -est_w2c[:3, :3].T @ est_w2c[:3, 3]
    translation = gt_center - scale * rotation @ est_center
    return (scale, rotation, translation)


def camera_alignments(
        sequence: dataloading.SequenceData,
        pred_dir: Path,
        estimated_extrinsics: np.ndarray,
        *,
        per_view: bool,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Fit Sim(3) alignments from estimated onto GT cameras, per view group.

    A shared reconstruction gets one fit on all camera centers, repeated
    per view. A monocular method fits each view on its own camera path; a
    view whose GT camera moves less than 5 cm anchors on the camera pose
    with a query-median scale instead.
    """
    gt_centers = np.stack([_camera_centers(view.extrinsics_w2c) for view in sequence.views])
    est_centers = _camera_centers(np.asarray(estimated_extrinsics))
    if not per_view:
        scale, rotation, translation = align_umeyama(
            model=gt_centers.reshape(-1, 3), data=est_centers.reshape(-1, 3))
        return [(float(scale), rotation, translation)] * sequence.num_views
    alignments = []
    for view_idx in range(sequence.num_views):
        spread = gt_centers[view_idx] - gt_centers[view_idx].mean(axis=0)
        if float(np.linalg.norm(spread, axis=-1).max()) < 0.05:
            alignments.append(static_view_alignment(
                sequence, pred_dir, estimated_extrinsics, view_idx))
            continue
        scale, rotation, translation = align_umeyama(
            model=gt_centers[view_idx], data=est_centers[view_idx])
        alignments.append((float(scale), rotation, translation))
    return alignments


def _estimated_to_gt_alignments(
        sequence: dataloading.SequenceData,
        estimated_depths: np.ndarray,
        estimated_intrinsics: np.ndarray,
        estimated_extrinsics: np.ndarray,
        per_view: bool,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Fit Sim(3) alignments from estimated to GT geometry per view group."""
    assert all(view.depth is not None for view in sequence.views)
    rng = np.random.default_rng(72)
    view_groups = [[view_idx] for view_idx in range(sequence.num_views)] if per_view else [list(range(sequence.num_views))]
    alignments: list[tuple[float, np.ndarray, np.ndarray] | None] = [None] * sequence.num_views
    for view_group in view_groups:
        source_points = []
        target_points = []
        per_frame_cap = max(64, 200_000 // (len(view_group) * sequence.num_frames))
        for view_idx in view_group:
            view = sequence.views[view_idx]
            for frame_idx in range(sequence.num_frames):
                estimated_depth = estimated_depths[view_idx, frame_idx].astype(np.float32, copy=False)
                gt_depth = view.depth[frame_idx].astype(np.float32, copy=False)
                gt_intrinsics = _intrinsics_matrix(view.intrinsics)
                assert gt_depth.shape == estimated_depth.shape
                valid = (
                        np.isfinite(estimated_depth)
                        & (estimated_depth > 0.0)
                        & np.isfinite(gt_depth)
                        & (gt_depth > 0.0)
                )
                flat = np.flatnonzero(valid.reshape(-1))
                if flat.size == 0:
                    continue
                if flat.size > per_frame_cap:
                    flat = rng.choice(flat, size=per_frame_cap, replace=False)
                sampled_valid = np.zeros_like(valid)
                sampled_valid.reshape(-1)[flat] = True
                source_points.append(
                    _depth_points_world(
                        estimated_depth,
                        estimated_intrinsics[view_idx, frame_idx],
                        estimated_extrinsics[view_idx, frame_idx],
                        sampled_valid,
                    )
                )
                target_points.append(
                    _depth_points_world(
                        gt_depth,
                        gt_intrinsics,
                        view.extrinsics_w2c[frame_idx],
                        sampled_valid,
                    )
                )
        source = np.concatenate(source_points, axis=0)
        target = np.concatenate(target_points, axis=0)
        assert source.shape == target.shape and source.shape[0] >= 3
        scale, rotation, translation = align_umeyama(model=target, data=source)
        alignment = (float(scale), rotation.astype(np.float32), translation.astype(np.float32))
        for view_idx in view_group:
            alignments[view_idx] = alignment
    assert all(alignment is not None for alignment in alignments)
    return alignments  # type: ignore[return-value]


def _camera_tracks_to_world(
        sequence: dataloading.SequenceData,
        pred_tracks_cam: np.ndarray,
        scale_factors: list[float],
) -> np.ndarray:
    """Lift scaled benchmark camera tracks through GT poses for display."""
    assert pred_tracks_cam.shape == (sequence.num_frames, sequence.num_tracks, sequence.num_views, 3)
    assert len(scale_factors) == sequence.num_views
    pred_world = np.empty_like(pred_tracks_cam)
    for view_idx, view in enumerate(sequence.views):
        scale_factor = float(scale_factors[view_idx])
        assert np.isfinite(scale_factor) and scale_factor > 0.0
        pred_cam_scaled = pred_tracks_cam[:, :, view_idx] * scale_factor
        rotation = view.extrinsics_w2c[:, :3, :3]
        translation = view.extrinsics_w2c[:, :3, 3]
        pred_world[:, :, view_idx] = (
            rotation.transpose(0, 2, 1)[:, None] @ (pred_cam_scaled - translation[:, None])[..., None]
        ).squeeze(-1)
    return pred_world


def _project_prediction_camera_tracks(
        sequence: dataloading.SequenceData,
        pred_dir: Path,
        pred_tracks_cam: np.ndarray,
) -> np.ndarray:
    """Project saved camera-space tracks with the intrinsics that produced them."""
    expected_shape = (sequence.num_frames, sequence.num_tracks, sequence.num_views, 3)
    assert pred_tracks_cam.shape == expected_shape
    estimated_intrinsics_path = pred_dir / "estimated_intrinsics.npy"
    estimated_intrinsics = (
        np.load(estimated_intrinsics_path)
        if estimated_intrinsics_path.exists()
        else None
    )
    if estimated_intrinsics is None:
        # Shared-cache methods (VGGT-Omega) save no intrinsics sidecar; resolve
        # their geometry through the same loader evaluation uses so tracks are
        # projected with the intrinsics that actually produced them.
        reconstruction = _load_reconstruction_arrays(sequence, pred_dir)
        if reconstruction is not None:
            estimated_intrinsics = np.asarray(reconstruction[1])
    if estimated_intrinsics is not None:
        assert estimated_intrinsics.shape == (
            sequence.num_views,
            sequence.num_frames,
            3,
            3,
        )

    projected = np.empty((*pred_tracks_cam.shape[:-1], 2), dtype=np.float32)
    for view_idx, view in enumerate(sequence.views):
        points = pred_tracks_cam[:, :, view_idx]
        z = points[..., 2]
        if estimated_intrinsics is None:
            projected[:, :, view_idx], _ = project_camera(points, view.intrinsics)
        else:
            intrinsics = estimated_intrinsics[view_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                projected[:, :, view_idx, 0] = (
                        intrinsics[:, None, 0, 0] * points[..., 0] / z
                        + intrinsics[:, None, 0, 2]
                )
                projected[:, :, view_idx, 1] = (
                        intrinsics[:, None, 1, 1] * points[..., 1] / z
                        + intrinsics[:, None, 1, 2]
                )
        valid = np.isfinite(points).all(axis=-1) & (z > 0.0)
        projected[:, :, view_idx][~valid] = np.nan
    return projected


def log_rerun_track_review(
        sequence: dataloading.SequenceData,
        pred_dir: Path,
        out_path: Path,
        direction: str,
        recording_id: str,
        method_name: str,
        scale_factors: list[float],
        track_ids: np.ndarray,
) -> None:
    """Write the individual-track entities used only by gallery captures."""
    assert direction in ("forward", "backward")
    assert track_ids.ndim == 1 and track_ids.size
    assert np.all((0 <= track_ids) & (track_ids < sequence.num_tracks))
    pred_xy = np.load(pred_dir / "tracks_xy_pixelspace.npy")
    pred_tracks_cam = np.load(pred_dir / "tracks_xyz_cameraspace.npy")
    pred_projected_xy = _project_prediction_camera_tracks(sequence, pred_dir, pred_tracks_cam)
    pred_visibility = load_preview_visibility(pred_dir, sequence.num_views)
    assert pred_xy.shape == (sequence.num_frames, sequence.num_tracks, sequence.num_views, 2)
    assert pred_visibility.shape == (sequence.num_frames, sequence.num_tracks, sequence.num_views)
    pred_world = _camera_tracks_to_world(sequence, pred_tracks_cam, scale_factors)
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    direction_path = f"world/{direction}"
    gt_root = f"{direction_path}/gt"
    pred_root = f"{direction_path}/pred-{method_name}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("tapvidmv_preview", recording_id=recording_id)
    rr.save(str(out_path))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    _log_individual_track_inspection(
        sequence=sequence,
        pred_xy=pred_xy,
        pred_projected_xy=pred_projected_xy,
        pred_world=pred_world,
        pred_visibility=pred_visibility,
        pred_cam_z=pred_tracks_cam[..., 2],
        track_ids=track_ids,
        query_t=query_t,
        direction=direction,
        gt_root=gt_root,
        pred_root=pred_root,
    )
    recording = rr.get_data_recording()
    assert recording is not None
    recording.flush()


def log_rerun_rgbd(
        sequence: dataloading.SequenceData,
        pred_dir: Path,
        out_path: Path,
        rgbd_stride: int,
        rgbd_radius: float,
        direction: str,
        recording_id: str,
        method_name: str,
        depth_scaling: str,
        scale_factors: list[float],
        track_ids: np.ndarray,
) -> None:
    """Write the full RGB-D, camera, trajectory, and error Rerun recording."""
    assert direction in ("forward", "backward")
    assert depth_scaling in ("none", "median", "mean", "median_on_queries")
    has_gt_depth = all(view.depth is not None for view in sequence.views)
    assert has_gt_depth or all(view.depth is None for view in sequence.views)
    tracks_world = sequence.tracks_xyz
    pred_tracks_cam = np.load(pred_dir / "tracks_xyz_cameraspace.npy")
    pred_visibility = load_preview_visibility(pred_dir, sequence.num_views)
    assert pred_tracks_cam.shape == (sequence.num_frames, sequence.num_tracks, sequence.num_views, 3)
    assert pred_visibility.shape == (sequence.num_frames, sequence.num_tracks, sequence.num_views)
    reconstruction = _load_reconstruction_arrays(sequence, str(pred_dir))
    if reconstruction is not None:
        estimated_depths, estimated_intrinsics, estimated_extrinsics, estimated_multiview, _ = (
            reconstruction
        )
        assert estimated_depths.shape[:2] == (sequence.num_views, sequence.num_frames)
        assert estimated_intrinsics.shape == (sequence.num_views, sequence.num_frames, 3, 3)
        assert estimated_extrinsics.shape == (sequence.num_views, sequence.num_frames, 4, 4)
        if sequence.root.parent.name in CAMERA_ALIGNED_DATASETS:
            estimated_alignments = camera_alignments(
                sequence,
                pred_dir,
                estimated_extrinsics,
                per_view=not estimated_multiview,
            )
        elif has_gt_depth:
            estimated_alignments = _estimated_to_gt_alignments(
                sequence,
                estimated_depths,
                estimated_intrinsics,
                estimated_extrinsics,
                per_view=not estimated_multiview,
            )
        else:
            estimated_alignments = [
                (1.0, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
                for _ in range(sequence.num_views)
            ]
    else:
        estimated_depths = None
        estimated_intrinsics = None
        estimated_extrinsics = None
        estimated_alignments = None
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    final_xyz = tracks_world[-1].astype(np.float64)
    assert np.isfinite(final_xyz).all()
    centered_final_xyz = final_xyz - final_xyz.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered_final_xyz, full_matrices=False)
    pca_values = centered_final_xyz @ vh[0]
    pca_values = (pca_values - pca_values.min()) / (np.ptp(pca_values) + 1e-8)
    track_colors = (matplotlib.colormaps["gist_rainbow"](pca_values)[:, :3] * 255.0).astype(np.uint8)
    gt_track_colors = np.tile(RERUN_GT_TRACK_COLOR[None], (sequence.num_tracks, 1))
    assert track_ids.ndim == 1
    assert np.all((0 <= track_ids) & (track_ids < sequence.num_tracks))
    rrd_track_mask = np.zeros(sequence.num_tracks, dtype=bool)
    rrd_track_mask[track_ids] = True

    scaled_pred_world = _camera_tracks_to_world(sequence, pred_tracks_cam, scale_factors)
    estimated_pred_world = None
    if estimated_extrinsics is not None:
        estimated_pred_world = np.zeros_like(scaled_pred_world)
        for view_idx in range(sequence.num_views):
            world_from_camera = np.linalg.inv(estimated_extrinsics[view_idx])
            pred_tracks_v = pred_tracks_cam[:, :, view_idx]
            tracks_estimated = (
                    world_from_camera[:, None, :3, :3] @ pred_tracks_v[..., None]
            ).squeeze(-1) + world_from_camera[:, None, :3, 3]
            estimated_pred_world[:, :, view_idx] = _apply_sim3(
                tracks_estimated.reshape(-1, 3),
                estimated_alignments[view_idx],
            ).reshape(tracks_estimated.shape)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("tapvidmv_preview", recording_id=recording_id)
    rr.save(str(out_path))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    direction_path = f"world/{direction}"
    gt_root = f"{direction_path}/gt"
    pred_root = f"{direction_path}/pred-{method_name}"
    rgbd_stride = max(1, rgbd_stride)
    for frame_idx in tqdm.trange(tracks_world.shape[0], desc=f"rrd {method_name}/{direction}", leave=False):
        rr.set_time("frame", sequence=frame_idx)
        active_tracks = frame_idx >= query_t if direction == "forward" else frame_idx <= query_t
        for view_idx, view in enumerate(sequence.views):
            view_name = f"view{view_idx}"
            gt_camera_path = f"{gt_root}/cameras/{view_name}"
            gt_center_path = f"{gt_root}/cameras/centers/{view_name}"
            gt_rgbd_path = f"{gt_root}/rgbd/{view_name}"
            pred_camera_path = f"{pred_root}/cameras/{view_name}"
            pred_center_path = f"{pred_root}/cameras/centers/{view_name}"
            pred_center_error_path = f"{pred_root}/cameras/center-error/{view_name}"
            pred_rgbd_path = f"{pred_root}/rgbd/{view_name}"
            pred_pointmap_path = f"{pred_root}/pointmap-error/{view_name}"
            image = view.images[frame_idx]
            intr = view.intrinsics
            extr = view.extrinsics_w2c[frame_idx]
            height, width = image.shape[:2]
            camera_from_world = extr
            world_from_camera = np.linalg.inv(camera_from_world)
            gt_intrinsics_matrix = _intrinsics_matrix(intr)
            rr.log(
                gt_camera_path,
                rr.Transform3D(
                    translation=world_from_camera[:3, 3],
                    mat3x3=world_from_camera[:3, :3],
                ),
            )
            rr.log(gt_camera_path, rr.ViewCoordinates.RDF, static=True)
            rr.log(
                gt_camera_path,
                rr.Pinhole(
                    image_from_camera=gt_intrinsics_matrix,
                    width=width,
                    height=height,
                ),
            )
            rr.log(
                gt_center_path,
                rr.Points3D(
                    world_from_camera[:3, 3][None].astype(np.float32),
                    colors=RERUN_GT_CAMERA_COLOR[None],
                    radii=RERUN_CAMERA_CENTER_RADIUS,
                ),
            )
            rr.log(f"{gt_camera_path}/rgb", rr.Image(image))
            if view.depth is not None:
                depth = view.depth[frame_idx].astype(np.float32)
                gt_valid = np.isfinite(depth) & (depth > 0.0)
                ys, xs = np.meshgrid(
                    np.arange(0, height, rgbd_stride),
                    np.arange(0, width, rgbd_stride),
                    indexing="ij",
                )
                z = depth[ys, xs]
                valid = gt_valid[ys, xs]
                colors = image[ys, xs][valid].astype(np.uint8, copy=False)
                xs = xs[valid].astype(np.float32)
                ys = ys[valid].astype(np.float32)
                z = z[valid]
                x = (xs - intr[2]) * z / intr[0]
                y = (ys - intr[3]) * z / intr[1]
                points_cam = np.stack([x, y, z], axis=-1)
                points_world = points_cam @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
                rr.log(gt_rgbd_path, rr.Points3D(points_world, colors=colors, radii=rgbd_radius))
            if estimated_depths is not None:
                estimated_intr = estimated_intrinsics[view_idx, frame_idx]
                estimated_extr = estimated_extrinsics[view_idx, frame_idx]
                estimated_world_from_camera = np.linalg.inv(estimated_extr)
                alignment = estimated_alignments[view_idx]
                aligned_extr = _apply_sim3_to_w2c(estimated_extr, alignment)
                aligned_world_from_camera = np.linalg.inv(aligned_extr)

                rr.log(
                    pred_camera_path,
                    rr.Transform3D(
                        translation=aligned_world_from_camera[:3, 3],
                        mat3x3=aligned_world_from_camera[:3, :3],
                    ),
                )
                rr.log(pred_camera_path, rr.ViewCoordinates.RDF, static=True)
                rr.log(
                    pred_camera_path,
                    rr.Pinhole(
                        image_from_camera=estimated_intr,
                        width=width,
                        height=height,
                    ),
                )
                rr.log(
                    pred_center_path,
                    rr.Points3D(
                        aligned_world_from_camera[:3, 3][None].astype(np.float32),
                        colors=RERUN_PRED_CAMERA_COLOR[None],
                        radii=RERUN_CAMERA_CENTER_RADIUS,
                    ),
                )
                if has_gt_depth:
                    rr.log(
                        pred_center_error_path,
                        rr.LineStrips3D(
                            np.stack([aligned_world_from_camera[:3, 3], world_from_camera[:3, 3]], axis=0)[
                                None
                            ].astype(np.float32),
                            colors=RERUN_PRED_CAMERA_COLOR[None],
                            radii=RERUN_CAMERA_CENTER_LINE_RADIUS,
                        ),
                    )
                else:
                    rr.log(pred_center_error_path, rr.Clear(recursive=True))
                estimated_depth = estimated_depths[view_idx, frame_idx].astype(np.float32)
                estimated_valid = np.isfinite(estimated_depth) & (estimated_depth > 0.0)
                estimated_height, estimated_width = estimated_depth.shape
                assert image.shape[:2] == (estimated_height, estimated_width)
                estimated_image = image

                rr.log(f"{pred_camera_path}/rgb", rr.Image(estimated_image))
                ys, xs = np.meshgrid(
                    np.arange(0, estimated_height, rgbd_stride),
                    np.arange(0, estimated_width, rgbd_stride),
                    indexing="ij",
                )
                z = estimated_depth[ys, xs]
                valid = estimated_valid[ys, xs]
                xs = xs[valid].astype(np.float32)
                ys = ys[valid].astype(np.float32)
                z = z[valid]
                colors = image[ys.astype(np.int64), xs.astype(np.int64)].astype(np.uint8, copy=False)
                x = (xs - estimated_intr[0, 2]) * z / estimated_intr[0, 0]
                y = (ys - estimated_intr[1, 2]) * z / estimated_intr[1, 1]
                points_cam = np.stack([x, y, z], axis=-1)
                points_world = (
                        points_cam @ estimated_world_from_camera[:3, :3].T
                        + estimated_world_from_camera[:3, 3]
                )
                points_world = _apply_sim3(points_world, alignment)
                gt_depth = view.depth[frame_idx].astype(np.float32) if view.depth is not None else None
                if gt_depth is not None:
                    ys_i = ys.astype(np.int64)
                    xs_i = xs.astype(np.int64)
                    gt_z = gt_depth[ys_i, xs_i]
                    gt_valid_for_error = np.isfinite(gt_z) & (gt_z > 0.0)
                    gt_x = (xs[gt_valid_for_error] - intr[2]) * gt_z[gt_valid_for_error] / intr[0]
                    gt_y = (ys[gt_valid_for_error] - intr[3]) * gt_z[gt_valid_for_error] / intr[1]
                    gt_points_cam = np.stack([gt_x, gt_y, gt_z[gt_valid_for_error]], axis=-1)
                    gt_points_world = gt_points_cam @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
                    error = np.linalg.norm(
                        points_world[gt_valid_for_error] - gt_points_world,
                        axis=-1,
                    )
                    rr.log(
                        pred_pointmap_path,
                        rr.Points3D(
                            points_world[gt_valid_for_error],
                            colors=_error_colors(error),
                            radii=rgbd_radius,
                        ),
                    )
                    # The two clouds are alternatives, not halves: each
                    # covers every predicted pixel it can, so either one
                    # alone shows the whole surface.
                    rgbd_mask = np.ones(points_world.shape[0], dtype=bool)
                else:
                    rr.log(pred_pointmap_path, rr.Clear(recursive=True))
                    rgbd_mask = np.ones(points_world.shape[0], dtype=bool)
                rr.log(
                    pred_rgbd_path,
                    rr.Points3D(points_world[rgbd_mask], colors=colors[rgbd_mask], radii=rgbd_radius),
                )

            pred_world = scaled_pred_world[frame_idx, :, view_idx]
            finite_pred = np.isfinite(pred_world).all(axis=-1)
            query_view_mask = query_v == view_idx
            query_view_mask &= rrd_track_mask
            finite_gt = np.isfinite(tracks_world[frame_idx]).all(axis=-1)
            gt_mask = active_tracks & query_view_mask & finite_gt
            pred_mask = active_tracks & query_view_mask & finite_pred
            pred_visible_mask = pred_mask & pred_visibility[frame_idx, :, view_idx]
            # Error strips only score frames where GT is visible in this view:
            # occluded GT coordinates can be unreliable, and the quantitative
            # metrics never score them either.
            error_mask = pred_mask & finite_gt & view.visibility[frame_idx]
            gt_tracks_path = f"{gt_root}/tracks/locations/{view_name}"
            gt_history_path = f"{gt_root}/tracks/history/{view_name}"
            pred_method_frame_root = f"{pred_root}/tracks/1-raw-method-output"
            pred_metric_frame_root = f"{pred_root}/tracks/2-transformed-for-camera-space-metrics"
            pred_estimated_tracks_path = f"{pred_method_frame_root}/locations/{view_name}"
            pred_estimated_history_path = f"{pred_method_frame_root}/history/{view_name}"
            pred_estimated_error_path = f"{pred_method_frame_root}/error/{view_name}"
            pred_estimated_error_history_path = f"{pred_method_frame_root}/error-history/{view_name}"
            pred_tracks_path = f"{pred_metric_frame_root}/locations/{view_name}"
            pred_history_path = f"{pred_metric_frame_root}/history/{view_name}"
            pred_error_path = f"{pred_metric_frame_root}/error/{view_name}"
            pred_error_history_path = f"{pred_metric_frame_root}/error-history/{view_name}"
            gt_history_strips, gt_history_ids, gt_history_visibility = _track_history_strips(
                tracks_world,
                view.visibility,
                query_t,
                query_view_mask,
                frame_idx,
                direction,
            )
            if gt_history_strips is None:
                rr.log(gt_history_path, rr.Clear(recursive=True))
            else:
                gt_history_colors = np.where(
                    gt_history_visibility[:, None],
                    gt_track_colors[gt_history_ids],
                    (gt_track_colors[gt_history_ids].astype(np.float32) * 0.7).astype(np.uint8),
                )
                rr.log(
                    gt_history_path,
                    rr.LineStrips3D(
                        strips=gt_history_strips,
                        radii=RERUN_TRACK_HISTORY_RADIUS,
                        colors=gt_history_colors,
                    ),
                )
            if np.any(gt_mask):
                gt_point_colors = np.where(
                    view.visibility[frame_idx, gt_mask, None],
                    gt_track_colors[gt_mask],
                    (gt_track_colors[gt_mask].astype(np.float32) * 0.7).astype(np.uint8),
                )
                rr.log(
                    gt_tracks_path,
                    rr.Points3D(
                        tracks_world[frame_idx, gt_mask],
                        radii=RERUN_GT_TRACK_RADIUS,
                        colors=gt_point_colors,
                    ),
                )
            else:
                rr.log(gt_tracks_path, rr.Clear(recursive=True))
            if estimated_pred_world is not None:
                pred_estimated_world = estimated_pred_world[frame_idx, :, view_idx]
                finite_estimated = np.isfinite(pred_estimated_world).all(axis=-1)
                estimated_mask = active_tracks & query_view_mask & finite_estimated
                estimated_error_mask = estimated_mask & finite_gt & has_gt_depth
                estimated_visibility_v = pred_visibility[:, :, view_idx]
                estimated_finite_v = np.isfinite(estimated_pred_world[:, :, view_idx]).all(axis=-1)
                estimated_history_strips, estimated_history_ids, estimated_history_visibility = _track_history_strips(
                    estimated_pred_world[:, :, view_idx],
                    estimated_visibility_v,
                    query_t,
                    query_view_mask,
                    frame_idx,
                    direction,
                )
                if estimated_history_strips is None:
                    rr.log(pred_estimated_history_path, rr.Clear(recursive=True))
                else:
                    estimated_history_colors = np.where(
                        estimated_history_visibility[:, None],
                        track_colors[estimated_history_ids],
                        (track_colors[estimated_history_ids].astype(np.float32) * 0.7).astype(np.uint8),
                    )
                    rr.log(
                        pred_estimated_history_path,
                        rr.LineStrips3D(
                            strips=estimated_history_strips,
                            radii=RERUN_TRACK_HISTORY_RADIUS,
                            colors=estimated_history_colors,
                        ),
                    )
                estimated_error_history_strips = None if not has_gt_depth else _error_history_strips(
                    tracks_world,
                    estimated_pred_world[:, :, view_idx],
                    estimated_finite_v,
                    query_t,
                    query_view_mask,
                    frame_idx,
                    direction,
                )
                if estimated_error_history_strips is None:
                    rr.log(pred_estimated_error_history_path, rr.Clear(recursive=True))
                else:
                    rr.log(
                        pred_estimated_error_history_path,
                        rr.LineStrips3D(
                            strips=estimated_error_history_strips,
                            radii=RERUN_ERROR_LINE_RADIUS,
                            colors=[255, 0, 0],
                        ),
                    )
                if np.any(estimated_mask):
                    estimated_point_colors = np.where(
                        pred_visibility[frame_idx, estimated_mask, view_idx, None],
                        track_colors[estimated_mask],
                        (track_colors[estimated_mask].astype(np.float32) * 0.7).astype(np.uint8),
                    )
                    rr.log(
                        pred_estimated_tracks_path,
                        rr.Points3D(
                            pred_estimated_world[estimated_mask],
                            radii=RERUN_PRED_TRACK_RADIUS,
                            colors=estimated_point_colors,
                        ),
                    )
                else:
                    rr.log(pred_estimated_tracks_path, rr.Clear(recursive=True))
                if np.any(estimated_error_mask):
                    strips = np.stack(
                        [tracks_world[frame_idx, estimated_error_mask], pred_estimated_world[estimated_error_mask]],
                        axis=1,
                    ).astype(np.float32)
                    assert strips.shape == (estimated_error_mask.sum(), 2, 3)
                    rr.log(
                        pred_estimated_error_path,
                        rr.LineStrips3D(strips=strips, radii=RERUN_ERROR_LINE_RADIUS, colors=[255, 0, 0]),
                    )
                else:
                    rr.log(pred_estimated_error_path, rr.Clear(recursive=True))
            pred_visibility_v = pred_visibility[:, :, view_idx]
            pred_finite_v = np.isfinite(scaled_pred_world[:, :, view_idx]).all(axis=-1)
            pred_history_strips, pred_history_ids, pred_history_visibility = _track_history_strips(
                scaled_pred_world[:, :, view_idx],
                pred_visibility_v,
                query_t,
                query_view_mask,
                frame_idx,
                direction,
            )
            if pred_history_strips is None:
                rr.log(pred_history_path, rr.Clear(recursive=True))
            else:
                pred_history_colors = np.where(
                    pred_history_visibility[:, None],
                    track_colors[pred_history_ids],
                    (track_colors[pred_history_ids].astype(np.float32) * 0.7).astype(np.uint8),
                )
                rr.log(
                    pred_history_path,
                    rr.LineStrips3D(
                        strips=pred_history_strips,
                        radii=RERUN_TRACK_HISTORY_RADIUS,
                        colors=pred_history_colors,
                    ),
                )
            error_history_strips = _error_history_strips(
                tracks_world,
                scaled_pred_world[:, :, view_idx],
                pred_finite_v,
                query_t,
                query_view_mask,
                frame_idx,
                direction,
            )
            if error_history_strips is None:
                rr.log(pred_error_history_path, rr.Clear(recursive=True))
            else:
                rr.log(
                    pred_error_history_path,
                    rr.LineStrips3D(
                        strips=error_history_strips,
                        radii=RERUN_ERROR_LINE_RADIUS,
                        colors=[255, 0, 0],
                    ),
                )
            if np.any(pred_mask):
                pred_point_colors = np.where(
                    pred_visible_mask[pred_mask, None],
                    track_colors[pred_mask],
                    (track_colors[pred_mask].astype(np.float32) * 0.7).astype(np.uint8),
                )
                rr.log(
                    pred_tracks_path,
                    rr.Points3D(
                        pred_world[pred_mask],
                        radii=RERUN_PRED_TRACK_RADIUS,
                        colors=pred_point_colors,
                    ),
                )
            else:
                rr.log(pred_tracks_path, rr.Clear(recursive=True))
            if not np.any(error_mask):
                rr.log(pred_error_path, rr.Clear(recursive=True))
            else:
                strips = np.stack([tracks_world[frame_idx, error_mask], pred_world[error_mask]], axis=1).astype(
                    np.float32
                )
                assert strips.shape == (error_mask.sum(), 2, 3)
                rr.log(
                    pred_error_path,
                    rr.LineStrips3D(strips=strips, radii=RERUN_ERROR_LINE_RADIUS, colors=[255, 0, 0]),
                )
    recording = rr.get_data_recording()
    assert recording is not None
    recording.flush()



def build_sequence_artifacts(
        *,
        sequence_dir: Path,
        pred_dir: Path,
        out_dir: Path,
        args: argparse.Namespace,
        write_visuals: bool,
) -> None:
    """Build one sequence's optional visuals from evaluator-saved metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_visuals:
        patterns = ["preview_rgbd_tracks*.rrd"]
        if not args.skip_mp4:
            patterns.append("view*.mp4")
        if not args.skip_rrd:
            patterns.append("rerun_*.rrd")
        for pattern in patterns:
            for old_file in out_dir.glob(pattern):
                old_file.unlink()
        for old_tmp in out_dir.glob("tmp*"):
            if old_tmp.is_dir():
                shutil.rmtree(old_tmp)
    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    metrics_text = metrics_path.read_text()
    metrics_payload = json.loads(metrics_text)
    assert isinstance(metrics_payload, dict) and "scale_factors" in metrics_payload
    scale_factors_by_scaling = metrics_payload["scale_factors"]
    scale_factors = [float(item[args.preview_depth_scaling]) for item in scale_factors_by_scaling]
    if not write_visuals:
        print(metrics_path)
        return

    # Previews must render the raster the prediction was computed at.
    prediction_config = pred_dir / "config.yaml"
    assert prediction_config.exists(), f"{pred_dir} has no config.yaml"
    recorded = OmegaConf.select(OmegaConf.load(prediction_config), "run.resolution")
    assert recorded is not None, (
        f"{pred_dir} records no resolution in config.yaml; every previewed "
        "prediction must state the resolution it was computed at")
    sequence = dataloading.load_sequence(
        sequence_dir, resolution=dataloading.parse_resolution(str(recorded)))
    view_subset = dataloading.parse_view_subset(
        OmegaConf.select(OmegaConf.load(prediction_config), "run.view_subset") or None)
    if view_subset is not None:
        sequence = dataloading.restrict_sequence(sequence, *view_subset)
    assert len(scale_factors) == sequence.num_views
    tracks_world = sequence.tracks_xyz
    query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    pred_xy = np.load(pred_dir / "tracks_xy_pixelspace.npy")
    pred_cam_z = np.load(pred_dir / "tracks_xyz_cameraspace.npy")[..., 2]
    pred_visibility = load_preview_visibility(pred_dir, sequence.num_views)
    if args.jump_tracks:
        track_ids, _jump_frames = rank_jumping_tracks(pred_cam_z, sequence, args.jump_tracks)
        assert track_ids.size, "no depth jumps found in this sequence"
        print(f"jump-ranked tracks: {list(track_ids)}")
    else:
        track_ids = choose_track_ids(pred_visibility, args.max_tracks)
    colors = rainbow_colors(len(track_ids))
    assert pred_dir.name == sequence_dir.name
    method_name = args.method
    sequence_name = sequence_dir.name
    recording_id = "v0.1"

    all_video_paths = []
    query_view_video_paths = []
    if not args.skip_mp4:
        for view_idx, view in enumerate(sequence.views):
            intr = view.intrinsics
            extr = view.extrinsics_w2c
            gt_cam = world_to_camera(tracks_world, extr)
            xy_gt, z_gt = project_camera(gt_cam, intr)
            xy_pred = pred_xy[:, :, view_idx]
            gt_visibility = view.visibility & (z_gt > 0)
            # A point behind the camera projects to a finite but mirrored
            # pixel; a trail through it sweeps across the image.
            pred_vis = pred_visibility[:, :, view_idx] & (pred_cam_z[:, :, view_idx] > 0)
            query_view_track_ids = (
                track_ids[query_v[track_ids] == view_idx] if args.jump_tracks
                else choose_track_ids(
                    pred_visibility[:, :, view_idx:view_idx + 1],
                    args.max_tracks,
                    query_v == view_idx,
                )
            )
            query_view_colors = rainbow_colors(len(query_view_track_ids))
            for direction, frame_order in (
                    ("forward", range(tracks_world.shape[0])),
                    ("backward", range(tracks_world.shape[0] - 1, -1, -1)),
            ):
                for subset_name, subset_track_ids, subset_colors, subset_paths in (
                        ("all", track_ids, colors, all_video_paths),
                        ("queried_in_view", query_view_track_ids, query_view_colors, query_view_video_paths),
                ):
                    if subset_name == "all" and view_idx != 0:
                        continue
                    if subset_name == "queried_in_view" and direction == "backward":
                        continue
                    if subset_name == "queried_in_view" and view_idx >= 2:
                        continue
                    subset_label = {
                        "all": "all selected",
                        "queried_in_view": "query-view",
                        "non_query_view": "non-query-view",
                    }[subset_name]
                    direction_label = "fwd" if direction == "forward" else "bwd"
                    frames = []
                    for frame_idx in frame_order:
                        image = view.images[frame_idx]
                        gt_panel = draw_track_panel(
                            image,
                            xy_gt,
                            gt_visibility,
                            subset_track_ids,
                            subset_colors,
                            frame_idx,
                            f"GT · V{view_idx} · {subset_label} · {direction_label}",
                            query_t,
                            direction,
                        )
                        pred_panel = draw_track_panel(
                            image,
                            xy_pred,
                            pred_vis,
                            subset_track_ids,
                            subset_colors,
                            frame_idx,
                            f"Pred · V{view_idx} · {subset_label} · {direction_label}",
                            query_t,
                            direction,
                        )
                        spacer = np.full((image.shape[0], 12, 3), 245, dtype=np.uint8)
                        frames.append(
                            np.concatenate([gt_panel, spacer, pred_panel], axis=1)
                        )
                    out_video = out_dir / f"view{view_idx}_{subset_name}_{direction}_gt_left_pred_right.mp4"
                    write_mp4(frames, out_video, args.fps)
                    subset_paths.append(out_video)

    rrd_paths = []
    for direction in ("forward",):
        rrd_path = out_dir / f"rerun__{method_name}__{sequence_name}__{direction}.rrd"
        if args.skip_rrd:
            if rrd_path.exists():
                rrd_paths.append(rrd_path)
        else:
            log_rerun_rgbd(
                sequence=sequence,
                pred_dir=pred_dir,
                out_path=rrd_path,
                rgbd_stride=args.rrd_rgbd_stride,
                rgbd_radius=RERUN_RGBD_RADIUS,
                direction=direction,
                recording_id=recording_id,
                method_name=method_name,
                depth_scaling=args.preview_depth_scaling,
                scale_factors=scale_factors,
                track_ids=track_ids,
            )
            rrd_paths.append(rrd_path)
    sequence_report_href = args.report_href
    if sequence_report_href is not None and not ("://" in sequence_report_href or sequence_report_href.startswith("/")):
        sequence_report_href = "../" + sequence_report_href
    write_preview_html(
        [
            (
                "All Selected Tracks",
                "GT and prediction overlays for the shared track subset selected across all views.",
                all_video_paths,
            ),
            (
                "Tracks Queried In Each View",
                "For each target view, these videos only show tracks whose query point was defined in that view.",
                query_view_video_paths,
            ),
        ],
        rrd_paths,
        out_dir / "index.html",
        sequence_report_href,
        pred_dir,
        method_name,
        sequence_name,
        metrics_text,
    )
    print(out_dir / "index.html")


def main() -> None:
    """Build previews for all predicted sequences of one method/dataset pair."""
    args = parse_args()
    pred_source_dir = args.tapvidmv_predictions / args.method / args.data_source
    assert pred_source_dir.exists()
    available_sequences = {
        path.name
        for path in pred_source_dir.iterdir()
        if path.is_dir() and (path / "tracks_xy_pixelspace.npy").exists()
    }
    sequence_names = [
        sequence_name
        for sequence_name in tapvidmv_splits.get_eval_sequences(args.data_source)
        if sequence_name in available_sequences
    ]
    requested = [name.strip() for name in args.sequences.split(",") if name.strip()]
    if requested:
        missing = [name for name in requested if name not in sequence_names]
        assert not missing, f"requested sequences without predictions: {missing}"
        sequence_names = [name for name in sequence_names if name in set(requested)]
    assert sequence_names
    for sequence_idx, sequence_name in enumerate(sequence_names):
        build_sequence_artifacts(
            sequence_dir=args.tapvidmv_dir / args.data_source / sequence_name,
            pred_dir=pred_source_dir / sequence_name,
            out_dir=args.preview_root / args.method / args.data_source / sequence_name,
            args=args,
            write_visuals=(args.write_visuals_for_all_sequences or sequence_idx == 0) and not args.metrics_only,
        )
    write_data_source_index(
        out_dir=args.preview_root / args.method / args.data_source,
        method=args.method,
        data_source=args.data_source,
        sequence_names=sequence_names,
        report_href=args.report_href,
    )


if __name__ == "__main__":
    main()
