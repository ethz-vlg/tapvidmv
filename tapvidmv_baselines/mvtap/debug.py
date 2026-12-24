"""Debug visualization helpers for MV-TAP wrappers."""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MVTAP_DEBUG_2D_ENV = "MVTAP_DEBUG_2D"


def debug_2d_enabled() -> bool:
    return os.environ.get(MVTAP_DEBUG_2D_ENV, "0").lower() in ("1", "true", "yes")


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 10) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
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


def _write_debug_index(debug_root: Path) -> None:
    sections = []
    for tag_dir in sorted(path for path in debug_root.iterdir() if path.is_dir()):
        links = []
        for path in sorted(tag_dir.iterdir()):
            if path.suffix.lower() not in (".mp4", ".npz"):
                continue
            rel = f"{tag_dir.name}/{path.name}"
            links.append(f'<li><a href="{html.escape(rel)}">{html.escape(path.name)}</a></li>')
        if links:
            sections.append(f"<h2>{html.escape(tag_dir.name)}</h2><ul>{''.join(links)}</ul>")
    debug_root.mkdir(parents=True, exist_ok=True)
    debug_root.joinpath("index.html").write_text(
        "<!doctype html><meta charset=\"utf-8\"><title>MV-TAP Debug Logs</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:32px;max-width:1100px}"
        "a{color:#0f766e}h1{margin-bottom:8px}h2{margin-top:24px}</style>"
        "<h1>MV-TAP Debug Logs</h1>"
        "<p>Per-view 2D tracks before triangulation, drawn on the exact model input video tensor.</p>"
        + ("".join(sections) if sections else "<p>No debug artifacts found.</p>"),
        encoding="utf-8",
    )


def write_mvtap_2d_debug(
        video: np.ndarray,
        tracks_xy: np.ndarray,
        visibility: np.ndarray,
        queries: np.ndarray,
        view_ids: np.ndarray,
        track_ids_global: np.ndarray,
        debug_root: Path,
        tag: str,
        max_tracks: int = 48,
) -> None:
    assert tracks_xy.shape[:3] == visibility.shape
    assert video.ndim == 5 and video.shape[:2] == (len(view_ids), tracks_xy.shape[0])
    tag_dir = debug_root / tag
    if tag_dir.exists():
        for old_file in tag_dir.iterdir():
            if old_file.is_file():
                old_file.unlink()
    tag_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        tag_dir / "raw_mvtap_2d_tracks.npz",
        tracks_xy=tracks_xy.astype(np.float32, copy=False),
        visibility=visibility.astype(bool, copy=False),
        queries=queries.astype(np.float32, copy=False),
        view_ids=view_ids.astype(np.int64, copy=False),
        track_ids_global=track_ids_global.astype(np.int64, copy=False),
        video_shape=np.asarray(video.shape, dtype=np.int64),
    )

    candidate_local = np.flatnonzero(visibility.any(axis=(0, 2)))
    if candidate_local.size == 0:
        _write_debug_index(debug_root)
        return
    if candidate_local.size > max_tracks:
        rng = np.random.default_rng(72)
        candidate_local = np.sort(rng.choice(candidate_local, size=max_tracks, replace=False))
    colors = []
    for idx in range(max(1, len(candidate_local))):
        hue = idx / max(1, len(candidate_local))
        rgb = np.array(
            [
                abs(hue * 6 - 3) - 1,
                2 - abs(hue * 6 - 2),
                2 - abs(hue * 6 - 4),
            ]
        )
        colors.append(tuple(np.clip(rgb, 0, 1).dot(255).astype(np.uint8).tolist()))

    for local_view_idx, view_id in enumerate(view_ids):
        frames = []
        for frame_idx, image in enumerate(video[local_view_idx]):
            panel = Image.fromarray(image.copy())
            draw = ImageDraw.Draw(panel)
            for color, local_track_id in zip(colors, candidate_local):
                if not np.isfinite(tracks_xy[frame_idx, local_track_id, local_view_idx]).all():
                    continue
                x, y = np.rint(tracks_xy[frame_idx, local_track_id, local_view_idx]).astype(int)
                if visibility[frame_idx, local_track_id, local_view_idx]:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
                else:
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
                trail = []
                for t in range(max(0, frame_idx - 8), frame_idx + 1):
                    visible = visibility[t, local_track_id, local_view_idx]
                    finite = np.isfinite(tracks_xy[t, local_track_id, local_view_idx]).all()
                    if visible and finite:
                        trail.append(tuple(np.rint(tracks_xy[t, local_track_id, local_view_idx]).astype(int)))
                if len(trail) > 1:
                    draw.line(trail, fill=color, width=2)
            draw.rectangle((0, 0, min(video.shape[3], 420), 28), fill=(255, 255, 255))
            draw.text((8, 6), f"{tag} | view {int(view_id)} | model-space 2D", fill=(0, 0, 0))
            frames.append(np.asarray(panel))
        _write_mp4(frames, tag_dir / f"raw_2d_view{int(view_id)}.mp4")
    _write_debug_index(debug_root)
