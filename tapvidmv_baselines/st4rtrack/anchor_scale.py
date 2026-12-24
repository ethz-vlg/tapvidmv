"""Scale of one St4RTrack anchor pass relative to the frame-0 pass.

St4RTrack reconstructs up to one scale per pass. The standalone predictor
fits cameras in a frame-0 pass and tracks each query group in its own anchor
pass, so a trajectory must be brought to the frame-0 scale before those
cameras can move it into each frame's camera. In frame t's camera a
trajectory point is ``s R_t X + t_t``, and its depth has to agree with the
frame-0 pass's depth map of frame t at the point's pixel, so every valid
(frame, track) sample gives ``s = (d - t_z) / (R_t X)_z``. The median over
all samples of an anchor group is the factor. The pixel moves with ``s``
only through the camera translation, so a few refinement rounds from ``s = 1``
settle it.
"""

from __future__ import annotations

import numpy as np

ROUNDS = 3
# Points whose projection falls this close outside the image still sample the
# nearest pixel: border queries project a few pixels out through the fitted
# intrinsics, and a single-track anchor group would otherwise have no evidence.
MARGIN_PX = 8


def anchor_pass_scale(
        track_anchor: np.ndarray,
        relative: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
) -> float:
    """Factor from the anchor pass's scale to the frame-0 pass's scale.

    Args:
        track_anchor: ``[T, M, 3]`` anchor-pass trajectories in the anchor camera frame.
        relative: ``[T, 4, 4]`` frame t's camera relative to the anchor camera,
            from the frame-0 pass (``w2c_t @ c2w_anchor``).
        depth: ``[T, H, W]`` the frame-0 pass's depth of every frame in its own
            camera, on the pixel grid of ``intrinsics``; non-positive is invalid.
        intrinsics: ``(3, 3)`` for that grid.
    """
    assert track_anchor.ndim == 3 and track_anchor.shape[2] == 3
    assert relative.shape == (track_anchor.shape[0], 4, 4)
    assert depth.shape[0] == track_anchor.shape[0]
    num_frames, height, width = depth.shape
    rotated = np.einsum("tij,tmj->tmi", relative[:, :3, :3].astype(np.float64), track_anchor.astype(np.float64))
    translation = np.broadcast_to(relative[:, None, :3, 3].astype(np.float64), rotated.shape)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    frame_index = np.broadcast_to(np.arange(num_frames)[:, None], rotated.shape[:2])

    scale = 1.0
    for _ in range(ROUNDS):
        cam = scale * rotated + translation
        z = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.rint(fx * cam[..., 0] / z + cx)
            v = np.rint(fy * cam[..., 1] / z + cy)
        valid = (
            np.isfinite(u) & np.isfinite(v) & (z > 0.0) & (rotated[..., 2] > 0.0)
            & (u >= -MARGIN_PX) & (u < width + MARGIN_PX) & (v >= -MARGIN_PX) & (v < height + MARGIN_PX)
        )
        sampled = np.zeros_like(z)
        rows = np.clip(v[valid], 0, height - 1).astype(np.int64)
        cols = np.clip(u[valid], 0, width - 1).astype(np.int64)
        sampled[valid] = depth[frame_index[valid], rows, cols]
        valid &= sampled > 0.0
        if not valid.any():
            # No evidence at all (every sample off-frame or on invalid depth):
            # the pass scale stays as it is.
            return scale
        estimate = float(np.median((sampled[valid] - translation[..., 2][valid]) / rotated[..., 2][valid]))
        if not (np.isfinite(estimate) and estimate > 0.0):
            return scale
        scale = estimate
    return scale
