"""Windowed per-view 4D inference shared by the long-video wrappers.

A backend runs a feed-forward 4D model on one temporal window of a view and
returns :class:`WindowRun` (point maps, cameras, sampled query trajectories and
the trajectory fields anchored at the window's first and last image).  This
module owns what is model-agnostic: window planning, Sim(3) chaining of
consecutive windows on their shared frames, forward/backward track handover
with coasting, and per-frame camera/depth/point-map assembly.  It was factored
out of the OmniX wrapper without numeric changes (OmniX outputs reproduce
bit-for-bit) so that V-DPM and Any4D can share the scheme.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama

# Frames of the shared overlap used to align two neighbouring windows.
CHAIN_FIT_FRAMES = 8


@dataclass(frozen=True)
class Sim3:
    """Similarity transform ``x -> scale * rotation @ x + translation``."""

    scale: float
    rotation: np.ndarray  # (3, 3) float64
    translation: np.ndarray  # (3,) float64

    @staticmethod
    def identity() -> "Sim3":
        """Return the identity similarity transform."""
        return Sim3(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Apply to row-vector points of shape ``(..., 3)``."""
        out = self.scale * (points.astype(np.float64) @ self.rotation.T) + self.translation
        return out.astype(np.float32)

    def compose(self, other: "Sim3") -> "Sim3":
        """Return ``self after other``: ``x -> self(other(x))``."""
        return Sim3(
            self.scale * other.scale,
            self.rotation @ other.rotation,
            self.scale * (self.rotation @ other.translation) + self.translation,
        )

    def inverse(self) -> "Sim3":
        """Return the inverse similarity transform."""
        rot_inv = self.rotation.T
        return Sim3(
            1.0 / self.scale,
            rot_inv,
            -(rot_inv @ self.translation) / self.scale,
        )

    def apply_c2w(self, c2w: np.ndarray) -> np.ndarray:
        """Move a camera-to-world pose into this Sim(3)'s target frame.

        The returned pose stays SE(3): the rotation is composed and the camera
        center is mapped through the Sim(3); camera-space coordinates measured
        with the returned pose relate to the source camera space by
        ``x_target_cam = scale * x_source_cam``.
        """
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self.rotation @ c2w[:3, :3].astype(np.float64)
        out[:3, 3] = self.apply(c2w[:3, 3]).astype(np.float64)
        return out.astype(np.float32)


@dataclass
class WindowRun:
    """Kept dense-span outputs of one hybrid OmniX forward over frames [start, end].

    The forward also contained strided support frames from other views (for
    cross-view parallax); only the query view's dense span is kept — all
    arrays below cover exactly frames ``start..end`` of that view.
    """

    start: int
    end: int  # inclusive
    pts3d: np.ndarray  # [L, mh, mw, 3] world point maps (window-local frame)
    traj_first: np.ndarray  # [L, mh, mw, 3] trajectory field of the first dense image's pixels
    traj_last: np.ndarray  # [L, mh, mw, 3] trajectory field of the last dense image's pixels
    c2w: np.ndarray  # [L, 4, 4] the model's camera-to-world, window-local frame
    intrinsics: np.ndarray  # [L, 3, 3] the model's model-raster intrinsics
    camera_residuals: np.ndarray  # [L] median px error of reprojecting the point map
    query_samples: dict  # frame -> [L, nq, 3] trajectory sampled at that frame's query pixels

    @property
    def length(self) -> int:
        """Number of frames covered by this window."""
        return self.end - self.start + 1


def _sample_map(values: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Sample ``(L, H, W, C)`` maps at the nearest pixel to each query.

    Nearest, not bilinear: 3D points must not be blended across depth edges.
    Query pixels always land inside the raster, so anything else is a bug.
    """
    height, width = values.shape[1:3]
    xs = np.floor(xy[:, 0] + 0.5).astype(np.int64)
    ys = np.floor(xy[:, 1] + 0.5).astype(np.int64)
    assert xs.min() >= 0 and xs.max() < width and ys.min() >= 0 and ys.max() < height, (
        f"query pixel outside the {height}x{width} raster: "
        f"x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}"
    )
    return values[:, ys, xs]


def _sample_map_anchored(
    values: np.ndarray,
    reference_slot: int,
    xy: np.ndarray,
    anchor_points: np.ndarray,
    radius: int = 4,
) -> np.ndarray:
    """Sample trajectory fields at the pixel whose 3D best matches an anchor.

    A projected pixel at a depth edge can straddle two surfaces (a thin
    foreground structure and the background behind it); reading the field at
    the nearest pixel then silently switches the track to the wrong depth
    layer. Each query therefore runs a 3D nearest-neighbor search over the
    ``(2*radius+1)^2`` neighborhood of its projected pixel and reads the
    whole trajectory from the pixel whose position in the field's reference
    slot (where the field reproduces that image's point map) is closest to
    the incoming 3D anchor point. The projection only serves as the search
    prior and frustum gate; the match criterion is purely 3D.

    Args:
        values: ``(L, H, W, C)`` trajectory field stack.
        reference_slot: slot index whose map matches the anchoring frame.
        xy: ``(M, 2)`` integer-center model-raster pixels.
        anchor_points: ``(M, 3)`` 3D points in the field's coordinate frame.

    Returns:
        ``(L, M, C)`` samples; NaN where the pixel is out of bounds.
    """
    length, height, width, channels = values.shape
    out = np.full((length, xy.shape[0], channels), np.nan, dtype=np.float32)
    x = xy[:, 0]
    y = xy[:, 1]
    valid = (
        (x >= -0.5) & (x < width - 0.5) & (y >= -0.5) & (y < height - 0.5)
        & np.isfinite(anchor_points).all(axis=-1)
    )
    if not np.any(valid):
        return out
    sample_ids = np.flatnonzero(valid)
    xs = np.clip(np.floor(x[valid] + 0.5), 0, width - 1).astype(np.int64)
    ys = np.clip(np.floor(y[valid] + 0.5), 0, height - 1).astype(np.int64)
    anchors = anchor_points[valid]
    reference = values[reference_slot]
    best_dist = np.full(sample_ids.size, np.inf)
    best_xs = xs.copy()
    best_ys = ys.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            cand_xs = np.clip(xs + dx, 0, width - 1)
            cand_ys = np.clip(ys + dy, 0, height - 1)
            dist = np.linalg.norm(reference[cand_ys, cand_xs] - anchors, axis=-1)
            better = dist < best_dist
            best_dist[better] = dist[better]
            best_xs[better] = cand_xs[better]
            best_ys[better] = cand_ys[better]
    out[:, sample_ids] = values[:, best_ys, best_xs]
    return out


def _dense_umeyama(source_pts: np.ndarray, target_pts: np.ndarray) -> tuple[Sim3, float, int]:
    """Sim(3)-align dense point correspondences ``source -> target``.

    Correspondences come from the model's own predictions of the same pixels
    in two runs; no GT signals enter the prediction path. Far-background
    pixels (e.g. sky at the clamped-exp depth ceiling,
    ``OmniX/src/models/model.py:32-53``) would dominate a least-squares fit,
    so points beyond each cloud's 98th distance percentile are dropped and the
    fit is repeated on the 80% best-aligned pairs.

    Returns:
        ``(sim3, rmse, num_points)`` of the final trimmed alignment.
    """
    source = source_pts.reshape(-1, 3)
    target = target_pts.reshape(-1, 3)
    keep = np.flatnonzero(
        np.isfinite(source).all(axis=-1) & np.isfinite(target).all(axis=-1)
    )
    if keep.size > 8192:
        keep = keep[:: keep.size // 8192]
    assert keep.size >= 128, f"Sim3 alignment support too small: {keep.size}"
    source = source[keep].astype(np.float64)
    target = target[keep].astype(np.float64)
    source_norm = np.linalg.norm(source, axis=-1)
    target_norm = np.linalg.norm(target, axis=-1)
    near = (
        (source_norm <= np.percentile(source_norm, 98.0))
        & (target_norm <= np.percentile(target_norm, 98.0))
    )
    if near.sum() >= 128:
        source = source[near]
        target = target[near]

    def fit(src: np.ndarray, tgt: np.ndarray) -> tuple[Sim3, np.ndarray]:
        scale, rotation, translation = align_umeyama(model=tgt, data=src)
        sim3 = Sim3(
            float(scale),
            np.asarray(rotation, dtype=np.float64),
            np.asarray(translation, dtype=np.float64),
        )
        residuals = np.sum((sim3.apply(src).astype(np.float64) - tgt) ** 2, axis=-1)
        return sim3, residuals

    _, residuals = fit(source, target)
    trimmed = np.argsort(residuals)[: max(128, int(0.8 * residuals.size))]
    sim3, residuals = fit(source[trimmed], target[trimmed])
    rmse = float(np.sqrt(np.mean(residuals)))
    # A degenerate point set (all points coincident) makes the closed form
    # divide by zero, and the NaN would spread through every chained window.
    assert np.isfinite(sim3.scale) and sim3.scale > 0.0, f"degenerate Sim(3) fit: scale {sim3.scale}"
    return sim3, rmse, int(trimmed.size)


def _homogeneous_c2w(camera_pose: np.ndarray) -> np.ndarray:
    """Pad ``[L, 3, 4]`` camera-to-world poses to ``[L, 4, 4]`` (pass 4x4 through)."""
    if camera_pose.shape[-2:] == (4, 4):
        return camera_pose.astype(np.float32)
    assert camera_pose.shape[-2:] == (3, 4)
    out = np.tile(np.eye(4, dtype=np.float32), (camera_pose.shape[0], 1, 1))
    out[:, :3, :] = camera_pose
    return out


def _pointmap_reprojection_residuals(
        pts3d: np.ndarray,
        c2w: np.ndarray,
        intrinsics: np.ndarray,
) -> np.ndarray:
    """Median pixel error of reprojecting each frame's point map through its camera.

    The point map assigns a 3D point to every pixel, so reprojecting it must
    return that same pixel for a camera consistent with the map. Used both to
    score how well the model's own cameras agree with its own point maps

    """
    length, height, width = pts3d.shape[:3]
    grid_u, grid_v = np.meshgrid(np.arange(width), np.arange(height))
    residuals = np.zeros(length, dtype=np.float32)
    for index in range(length):
        w2c = np.linalg.inv(c2w[index].astype(np.float64))
        points = pts3d[index].reshape(-1, 3).astype(np.float64)
        cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        keep = np.isfinite(cam).all(axis=-1) & (cam[:, 2] > 1e-6)
        k = intrinsics[index].astype(np.float64)
        u = k[0, 0] * cam[keep, 0] / cam[keep, 2] + k[0, 2]
        v = k[1, 1] * cam[keep, 1] / cam[keep, 2] + k[1, 2]
        residuals[index] = np.median(
            np.hypot(u - grid_u.reshape(-1)[keep], v - grid_v.reshape(-1)[keep])
        )
    return residuals


def _windows_strided(num_frames: int, window_len: int, stride: int) -> list[tuple[int, int]]:
    """Cover ``[0, num_frames)`` with fixed-length windows at a fixed stride.

    Multi-frame overlap (``window_len - stride`` shared frames) conditions the
    inter-window Sim(3) fits on many shared point maps instead of one. Both
    ``window_len`` and ``stride`` must be even (see ``_windows`` on the
    Deformable-DETR even-image constraint; even stride keeps every window
    even-length).
    """
    assert window_len >= 4 and window_len % 2 == 0
    assert 2 <= stride < window_len and stride % 2 == 0
    if num_frames <= window_len:
        length = num_frames - num_frames % 2
        if length == num_frames:
            return [(0, num_frames - 1)]
        # Odd short clip: two even windows overlapping by length-1 frames so
        # both frame 0 and the last frame are covered.
        return [(0, length - 1), (num_frames - length, num_frames - 1)]
    starts = list(range(0, num_frames - window_len, stride))
    starts.append(num_frames - window_len)
    windows = [(start, start + window_len - 1) for start in starts]
    assert windows[-1][1] == num_frames - 1
    for prev, cur in zip(windows, windows[1:]):
        assert cur[0] <= prev[1], "strided windows must overlap"
    return windows


def chain_windows(window_runs: list, view_id: int, debug_rows: list[str]) -> list[Sim3]:
    """Sim(3) of every window's frame into the view frame (window 0's).

    Consecutive windows are aligned on their shared frames' point maps with a
    dense Umeyama fit (at most ``CHAIN_FIT_FRAMES`` evenly spread frames).
    """
    sim3_to_view = [Sim3.identity()]
    for index in range(1, len(window_runs)):
        run = window_runs[index]
        prev = window_runs[index - 1]
        assert run.start <= prev.end, "windows must share at least one frame"
        shared = np.arange(run.start, prev.end + 1)
        if shared.size > CHAIN_FIT_FRAMES:
            shared = shared[
                np.rint(np.linspace(0, shared.size - 1, CHAIN_FIT_FRAMES)).astype(np.int64)
            ]
        sim3_step, rmse, support = _dense_umeyama(
            np.concatenate([run.pts3d[f - run.start].reshape(-1, 3) for f in shared]),
            np.concatenate([prev.pts3d[f - prev.start].reshape(-1, 3) for f in shared]),
        )
        sim3_to_view.append(sim3_to_view[index - 1].compose(sim3_step))
        debug_rows.append(
            f"{view_id},window_chain,{run.start},{run.end},{rmse:.6g},{support},{sim3_step.scale:.6g}"
        )
    return sim3_to_view


def primary_window_index(windows: list[tuple[int, int]], frame: int) -> int:
    """Index of the first window containing ``frame``."""
    for index, (start, end) in enumerate(windows):
        if start <= frame <= end:
            return index
    raise AssertionError(f"frame {frame} not covered by windows {windows}")


def track_query_group(
        window_runs: list,
        sim3_to_view: list[Sim3],
        windows: list[tuple[int, int]],
        frame: int,
        num_tracks_in_group: int,
        num_frames: int,
        project,
        handover,
) -> np.ndarray:
    """Trajectory of one query group (all queried at ``frame``) over the whole view.

    ``project(points_local, c2w, intrinsics) -> (xy, valid)`` projects window-local
    3D points into the model raster; ``handover(run, at_first, xy, points_local)``
    returns the window-local trajectory ``[L, nq, 3]`` of points re-anchored at
    the window's first (``at_first``) or last image.  Handover semantics are
    OmniX's original: a track that cannot be projected into the next window
    coasts (holds its last position) and retries at later handovers; handovers
    that project are always accepted.
    """
    start_index = primary_window_index(windows, frame)
    start_run = window_runs[start_index]
    segment = start_run.query_samples[frame]  # [L, nq, 3] window-local
    assert segment.shape == (start_run.length, num_tracks_in_group, 3)
    track_view = np.full((num_frames, num_tracks_in_group, 3), np.nan, dtype=np.float32)
    track_view[start_run.start:start_run.end + 1] = sim3_to_view[start_index].apply(segment)
    for index in range(start_index + 1, len(window_runs)):
        run = window_runs[index]
        prev = window_runs[index - 1]
        write_from = max(run.start + 1, prev.end + 1)
        assert write_from <= run.end
        points_local = sim3_to_view[index].inverse().apply(track_view[run.start])
        eligible = np.isfinite(points_local).all(axis=-1)
        if not eligible.any():
            break
        xy, valid = project(points_local, run.c2w[0], run.intrinsics[0])
        xy[~(eligible & valid)] = np.nan
        segment_next = handover(run, True, xy, points_local)  # [L, nq, 3]
        reanchored = eligible & valid & np.isfinite(segment_next).all(axis=(0, 2))
        coasting = eligible & ~reanchored
        segment_next[:, ~reanchored] = np.nan
        track_view[write_from:run.end + 1] = sim3_to_view[index].apply(
            segment_next[write_from - run.start:]
        )
        if np.any(coasting):
            held_source = track_view[write_from - 1, coasting]
            track_view[write_from:run.end + 1, coasting] = held_source[None]
    for index in range(start_index - 1, -1, -1):
        run = window_runs[index]
        later = window_runs[index + 1]
        write_to = min(run.end - 1, later.start - 1)
        assert write_to >= run.start
        points_local = sim3_to_view[index].inverse().apply(track_view[run.end])
        eligible = np.isfinite(points_local).all(axis=-1)
        if not eligible.any():
            break
        xy, valid = project(points_local, run.c2w[-1], run.intrinsics[-1])
        xy[~(eligible & valid)] = np.nan
        segment_prev = handover(run, False, xy, points_local)
        reanchored = eligible & valid & np.isfinite(segment_prev).all(axis=(0, 2))
        coasting = eligible & ~reanchored
        segment_prev[:, ~reanchored] = np.nan
        track_view[run.start:write_to + 1] = sim3_to_view[index].apply(
            segment_prev[:write_to - run.start + 1]
        )
        if np.any(coasting):
            held_source = track_view[write_to + 1, coasting]
            track_view[run.start:write_to + 1, coasting] = held_source[None]
    return track_view


def project_to_raster(
        points_local: np.ndarray,
        c2w_local: np.ndarray,
        intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project window-local world points into one window-local camera.

    Returns ``(xy, valid)``: integer-center model-raster pixels ``(M, 2)`` and
    a mask that is False where the point is non-finite or not strictly in
    front of the camera (identical to OmniX's ``_project_model_raster``).
    """
    w2c = np.linalg.inv(c2w_local.astype(np.float64))
    cam = points_local.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    valid = np.isfinite(cam).all(axis=-1) & (z > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = intrinsics[0, 0] * cam[:, 0] / z + intrinsics[0, 2]
        y = intrinsics[1, 1] * cam[:, 1] / z + intrinsics[1, 2]
    xy = np.stack([x, y], axis=-1).astype(np.float32)
    xy[~valid] = np.nan
    return xy, valid


def handover_from_fields(run, at_first: bool, xy: np.ndarray, points_local: np.ndarray) -> np.ndarray:
    """Default handover: re-anchor on the window's stored trajectory fields."""
    return _sample_map_anchored(
        run.traj_first if at_first else run.traj_last, 0 if at_first else -1, xy, points_local
    )


def assemble_view_geometry(
        window_runs: list,
        sim3_to_view: list[Sim3],
        windows: list[tuple[int, int]],
        num_frames: int,
        sim3_view_to_global: Sim3 | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame cameras, own-frame depth and point maps of one view in the
    (globally registered) view frame, read from each frame's primary window.

    Returns ``(w2c [T,4,4], intrinsics [T,3,3] model raster, depth [T,h,w],
    pointmap [T,h,w,3])``; depth is NaN/<=0 where the point map is invalid.
    """
    sim3_view_to_global = sim3_view_to_global or Sim3.identity()
    height, width = window_runs[0].pts3d.shape[1:3]
    w2c_all = np.zeros((num_frames, 4, 4), dtype=np.float32)
    intrinsics_all = np.zeros((num_frames, 3, 3), dtype=np.float32)
    depth_all = np.zeros((num_frames, height, width), dtype=np.float32)
    pointmap_all = np.zeros((num_frames, height, width, 3), dtype=np.float32)
    for frame in range(num_frames):
        window_index = primary_window_index(windows, frame)
        run = window_runs[window_index]
        sim3_window_to_global = sim3_view_to_global.compose(sim3_to_view[window_index])
        c2w_global = sim3_window_to_global.apply_c2w(run.c2w[frame - run.start])
        w2c_global = np.linalg.inv(c2w_global.astype(np.float64)).astype(np.float32)
        w2c_all[frame] = w2c_global
        intrinsics_all[frame] = run.intrinsics[frame - run.start]
        pts_global = sim3_window_to_global.apply(run.pts3d[frame - run.start])
        depth_all[frame] = (
            pts_global.reshape(-1, 3).astype(np.float64) @ w2c_global[:3, :3].T.astype(np.float64)
            + w2c_global[:3, 3].astype(np.float64)
        )[:, 2].reshape(height, width).astype(np.float32)
        pointmap_all[frame] = pts_global.astype(np.float32)
    return w2c_all, intrinsics_all, depth_all, pointmap_all
