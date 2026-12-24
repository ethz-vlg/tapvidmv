"""Shared engine for feed-forward reconstruction sources (VGGT, Pi3, Pi3X).

Mirrors the served VGGT-Omega source's protocol (``vggt_omega.py``): one
forward over all (view, timestep) images when they fit on the device,
otherwise overlapping windows stitched into one similarity frame by dense
per-pixel correspondence. The engine is kept separate from ``vggt_omega.py``
so the served benchmark source stays frozen; the pure geometry helpers are
imported from there. Each concrete source supplies a
:class:`FeedForwardSpec` whose runner maps an image batch to depth, camera
intrinsics, and world-to-camera extrinsics at the model's own raster and in
the model's own frame and scale.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from tapvidmv import dataloading
from tapvidmv.predictors.reconstruction_sources import ReconstructionSource
from tapvidmv.predictors.reconstruction_sources.vggt_omega import (
    MAX_IMAGES_PER_FORWARD,
    WINDOW_OVERLAP_FRAMES,
    _apply_sim3_to_w2c,
    _camera_centers,
    _fit_frame_sim3,
    _grid_world_points,
    _load_cache,
    _pixel_grid,
)


@dataclass(frozen=True)
class FeedForwardModelHandle:
    """A loaded model: a runner over one image batch, plus provenance.

    ``run_images`` maps float32 images ``(S, H, W, 3)`` in ``[0, 1]`` to CPU
    float32 tensors at the model raster: ``depth (S, h, w)``,
    ``intrinsics (S, 3, 3)``, ``extrinsics_w2c (S, 4, 4)``. ``metadata`` is
    written into the cache entry; ``release`` frees the model.
    """

    run_images: Callable[[np.ndarray], dict[str, torch.Tensor]]
    metadata: dict
    release: Callable[[], None]


@dataclass(frozen=True)
class FeedForwardSpec:
    """One feed-forward reconstruction source served through this engine.

    ``max_images_per_forward`` and ``window_overlap_frames`` override the
    engine defaults for models that cannot take the standard batch (DUSt3R's
    pairwise inference plus global alignment scales quadratically in the
    window); None keeps the shared defaults.
    """

    name: str
    all_frames_impl: str
    windowed_impl: str
    load_model: Callable[[], FeedForwardModelHandle]
    max_images_per_forward: int | None = None
    window_overlap_frames: int | None = None


def _max_images(spec: FeedForwardSpec) -> int:
    return spec.max_images_per_forward if spec.max_images_per_forward is not None else MAX_IMAGES_PER_FORWARD


def _overlap_frames(spec: FeedForwardSpec) -> int:
    return spec.window_overlap_frames if spec.window_overlap_frames is not None else WINDOW_OVERLAP_FRAMES


def _cache_signature(spec: FeedForwardSpec, sequence: dataloading.SequenceData, variant: str = "all_timesteps") -> str:
    """Fingerprint all sequence inputs that can affect the source's output."""
    windowed = variant == "all_timesteps" and sequence.num_views * sequence.num_frames > _max_images(spec)
    image_files = []
    label_files = []
    for view in sequence.views:
        path = sequence.root / str(view.view_id) / "images_jpeg_bytes.npy"
        stat = path.stat()
        image_files.append((view.view_id, stat.st_size, stat.st_mtime_ns))
        for filename in (
                "depth.npy",
                "depth.npy.gz",
                "depth.npz",
                "foreground_mask.npy",
                "intrinsics.npy",
                "extrinsics_w2c.npy",
        ):
            label_path = sequence.root / str(view.view_id) / filename
            if label_path.exists():
                label_stat = label_path.stat()
                label_files.append((view.view_id, filename, label_stat.st_size, label_stat.st_mtime_ns))
    if variant == "all_timesteps":
        source_impl = spec.windowed_impl if windowed else spec.all_frames_impl
    else:
        source_impl = f"{spec.name}_{variant}_v1"
    signature = {
        "source_impl": source_impl,
        "root": str(sequence.root),
        "num_views": sequence.num_views,
        "num_frames": sequence.num_frames,
        "image_hw": [view.image_hw for view in sequence.views],
        "max_tracking_depth_m": dataloading.max_tracking_depth_m(sequence.root),
        "images": image_files,
        "labels": label_files,
    }
    if windowed:
        signature.update({
            "window_max_images": _max_images(spec),
            "window_overlap_frames": _overlap_frames(spec),
        })
    return json.dumps(signature, sort_keys=True)


def _cache_file(spec: FeedForwardSpec, sequence: dataloading.SequenceData, cache_root: Path, variant: str = "all_timesteps") -> Path:
    name = spec.name if variant == "all_timesteps" else f"{spec.name}_{variant}"
    return cache_root / name / sequence.root.parent.name / f"{sequence.root.name}.npz"


def _write_cache(
        cache_file: Path,
        signature: str,
        depths: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        metadata: dict,
) -> ReconstructionSource:
    """Write a reconstruction to the cache and return it."""
    depths = np.nan_to_num(depths, nan=0.0, posinf=0.0, neginf=0.0)
    depths[depths <= 0.0] = 0.0
    assert np.any(depths > 0.0)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_tmp = cache_file.with_name(f"{cache_file.name}.tmp{os.getpid()}")
    cache_tmp.unlink(missing_ok=True)
    with cache_tmp.open("wb") as handle:
        np.savez(
            handle,
            depths=depths,
            intrinsics=intrinsics,
            extrinsics_w2c=extrinsics,
            shape=np.asarray(depths.shape, dtype=np.int64),
            signature=signature,
            metadata=json.dumps(metadata),
        )
    cache_tmp.replace(cache_file)
    return ReconstructionSource(depths=depths, intrinsics=intrinsics, extrinsics_w2c=extrinsics)


def _run_at_native(
        handle: FeedForwardModelHandle,
        sequence: dataloading.SequenceData,
        view_time_list: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One forward over (view, timestep) images; outputs at the sequence raster."""
    height, width = sequence.views[0].image_hw
    images = np.stack(
        [sequence.views[v].images[t] for v, t in view_time_list], axis=0,
    ).astype(np.float32) / 255.0
    output = handle.run_images(images)
    depth_model = output["depth"].detach().cpu().float()
    intrinsics = output["intrinsics"].detach().cpu().float().clone()
    extrinsics = output["extrinsics_w2c"].detach().cpu().float()
    num_images = len(view_time_list)
    model_height, model_width = depth_model.shape[-2:]
    assert depth_model.shape == (num_images, model_height, model_width)
    assert intrinsics.shape == (num_images, 3, 3)
    assert extrinsics.shape == (num_images, 4, 4)
    # Resize the depth map itself (matching the served VGGT-Omega source):
    # interpolating 3D point maps instead blends foreground and background
    # coordinates across depth edges into off-ray flying points.
    depth = F.interpolate(
        depth_model[:, None], size=(height, width),
        mode="bilinear", align_corners=False,
    )[:, 0].numpy()
    scale_x = float(model_width) / float(width)
    scale_y = float(model_height) / float(height)
    intrinsics[..., 0, 0] /= scale_x
    intrinsics[..., 0, 2] = (intrinsics[..., 0, 2] + 0.5) / scale_x - 0.5
    intrinsics[..., 1, 1] /= scale_y
    intrinsics[..., 1, 2] = (intrinsics[..., 1, 2] + 0.5) / scale_y - 0.5
    return depth, intrinsics.numpy(), extrinsics.numpy()


def _all_time_view_list(sequence: dataloading.SequenceData, start: int, end: int) -> list[tuple[int, int]]:
    return [(v, t) for t in range(start, end) for v in range(sequence.num_views)]


def _load_all_frames(
        spec: FeedForwardSpec,
        handle: FeedForwardModelHandle,
        sequence: dataloading.SequenceData,
        cache_file: Path,
        signature: str,
) -> ReconstructionSource:
    """Run the whole sequence in one forward, in the model's own frame."""
    num_views, num_frames = sequence.num_views, sequence.num_frames
    print(
        f"  [{spec.name}_source] all-timesteps forward: {num_views * num_frames} images",
        flush=True,
    )
    depth, intrinsics, extrinsics = _run_at_native(
        handle, sequence, _all_time_view_list(sequence, 0, num_frames))
    height, width = sequence.views[0].image_hw
    depths = depth.reshape(num_frames, num_views, height, width).transpose(1, 0, 2, 3)
    intrinsics = intrinsics.reshape(num_frames, num_views, 3, 3).transpose(1, 0, 2, 3)
    extrinsics = extrinsics.reshape(num_frames, num_views, 4, 4).transpose(1, 0, 2, 3)
    assert np.isfinite(intrinsics).all()
    assert np.isfinite(extrinsics).all()
    return _write_cache(
        cache_file, signature,
        np.ascontiguousarray(depths).astype(np.float32),
        np.ascontiguousarray(intrinsics).astype(np.float32),
        np.ascontiguousarray(extrinsics).astype(np.float32),
        {"source": f"{spec.name}_all_timesteps", **handle.metadata},
    )


def _load_windowed(
        spec: FeedForwardSpec,
        handle: FeedForwardModelHandle,
        sequence: dataloading.SequenceData,
        cache_file: Path,
        signature: str,
) -> ReconstructionSource:
    """Run a long sequence in overlapping windows and stitch one reconstruction.

    The model predicts each window in an independent similarity frame. Each
    new window is fitted to the geometry already written in the overlap by
    dense per-pixel correspondence (the overlap frames exist in both), then a
    seam inside that overlap is chosen by the smallest maximum camera jump.
    The stitched reconstruction stays in the first window's frame and scale.
    """
    num_views = sequence.num_views
    num_frames = sequence.num_frames
    height, width = sequence.views[0].image_hw
    overlap_frames = _overlap_frames(spec)
    window_frames = _max_images(spec) // num_views
    assert window_frames > overlap_frames

    depths = np.empty((num_views, num_frames, height, width), dtype=np.float32)
    intrinsics = np.empty((num_views, num_frames, 3, 3), dtype=np.float32)
    extrinsics = np.empty((num_views, num_frames, 4, 4), dtype=np.float32)
    written_frames = np.zeros(num_frames, dtype=bool)
    final_start = max(0, num_frames - window_frames)
    max_stride = window_frames - overlap_frames
    window_starts = list(range(0, final_start + 1, max_stride))
    if window_starts[-1] != final_start:
        window_starts.append(final_start)
    assert all(a < b for a, b in zip(window_starts, window_starts[1:]))

    previous_end = None
    window_alignments = []
    rng = np.random.default_rng(72)

    for start in window_starts:
        end = min(start + window_frames, num_frames)
        print(
            f"  [{spec.name}_source] windowed forward: frames {start}:{end} "
            f"({(end - start) * num_views} images)",
            flush=True,
        )
        window_length = end - start
        depth_native, window_intrinsics, window_extrinsics = _run_at_native(
            handle, sequence, _all_time_view_list(sequence, start, end))
        depth_native = depth_native.reshape(window_length, num_views, height, width)
        window_intrinsics = window_intrinsics.reshape(window_length, num_views, 3, 3)
        window_extrinsics = window_extrinsics.reshape(window_length, num_views, 4, 4)

        if previous_end is None:
            window_scale = 1.0
            window_rotation = np.eye(3, dtype=np.float32)
            window_translation = np.zeros(3, dtype=np.float32)
            overlap = 0
            write_offset = 0
            seam_jump = 0.0
        else:
            overlap = previous_end - start
            assert overlap_frames <= overlap < window_length
            grid_ys, grid_xs = _pixel_grid(sequence)
            source_points, reference_points, paired = [], [], []
            for frame in range(start, previous_end):
                inside = frame - start
                for v in range(num_views):
                    points, ok = _grid_world_points(
                        depth_native[inside, v], window_intrinsics[inside, v],
                        window_extrinsics[inside, v], grid_ys, grid_xs)
                    ref, ref_ok = _grid_world_points(
                        depths[v, frame], intrinsics[v, frame], extrinsics[v, frame],
                        grid_ys, grid_xs)
                    source_points.append(points)
                    reference_points.append(ref)
                    paired.append(ok & ref_ok)
            source_points = np.concatenate(source_points)
            reference_points = np.concatenate(reference_points)
            paired = np.concatenate(paired)
            index = np.flatnonzero(paired)
            if index.size > 400_000:
                # A Sim(3) needs far fewer points; keep the fit bounded.
                keep = rng.choice(index, size=400_000, replace=False)
                paired = np.zeros_like(paired)
                paired[keep] = True
            window_scale, window_rotation, window_translation = _fit_frame_sim3(
                source_points, reference_points, paired)
            window_rotation = window_rotation.astype(np.float32)
            window_translation = window_translation.astype(np.float32)
            depth_native *= float(window_scale)
            window_extrinsics = _apply_sim3_to_w2c(
                torch.from_numpy(window_extrinsics),
                float(window_scale),
                torch.from_numpy(window_rotation),
                torch.from_numpy(window_translation),
            ).numpy()

            current_centers = _camera_centers(window_extrinsics[:overlap + 1])
            previous_centers = _camera_centers(
                extrinsics[:, start - 1:previous_end]
            ).transpose(1, 0, 2)
            assert current_centers.shape == previous_centers.shape == (overlap + 1, num_views, 3)
            seam_jumps = np.linalg.norm(current_centers - previous_centers, axis=-1).max(axis=1)
            assert np.isfinite(seam_jumps).all()
            write_offset = int(np.argmin(seam_jumps))
            seam_jump = float(seam_jumps[write_offset])

        previous_end = end
        window_alignments.append({
            "start": start,
            "end": end,
            "overlap": overlap,
            "write_offset": write_offset,
            "seam_max_camera_jump": seam_jump,
            "scale": float(window_scale),
            "rotation": window_rotation.tolist(),
            "translation": window_translation.tolist(),
        })

        output_start = start + write_offset
        depths[:, output_start:end] = depth_native[write_offset:].transpose(1, 0, 2, 3)
        intrinsics[:, output_start:end] = window_intrinsics[write_offset:].transpose(1, 0, 2, 3)
        extrinsics[:, output_start:end] = window_extrinsics[write_offset:].transpose(1, 0, 2, 3)
        written_frames[output_start:end] = True
        del depth_native
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert np.all(written_frames), "Window stitching left frames without predictions"
    assert np.isfinite(intrinsics).all()
    assert np.isfinite(extrinsics).all()
    return _write_cache(
        cache_file, signature, depths, intrinsics, extrinsics,
        {
            "source": f"{spec.name}_windowed_overlap",
            **handle.metadata,
            "window_frames": window_frames,
            "overlap_frames": overlap_frames,
            "window_alignments": window_alignments,
        },
    )


def _load_per_frame_anchored(
        spec: FeedForwardSpec,
        handle: FeedForwardModelHandle,
        sequence: dataloading.SequenceData,
        cache_file: Path,
        signature: str,
        anchor_lag: int = 0,
) -> ReconstructionSource:
    """Pair-to-zero (the VGGT-Omega DROID protocol, generalized).

    Frame 0's solo reconstruction fixes the world. Every other timestep is
    reconstructed jointly with frame 0 in one forward, so both instants share
    one similarity frame; fitting the frame-0 half onto the fixed reference
    places the frame-t half with no chaining and no error accumulation. Each
    forward sees exactly two instants, so a static-scene model is never asked
    to fuse more than the anchor pair.
    """
    from tapvidmv.predictors.reconstruction_sources.vggt_omega import (
        _fit_frame_sim3 as _sim3,
        _grid_world_points as _gwp,
        _pixel_grid as _pgrid,
        _place_frame,
    )
    num_views = sequence.num_views
    ys, xs = _pgrid(sequence)
    tag = "per_frame_anchored" if anchor_lag == 0 else f"per_frame_anchored_lag{anchor_lag}"
    print(f"  [{spec.name}_{tag}] {sequence.num_frames} pair forwards of {2 * num_views} images", flush=True)
    zero = _run_at_native(handle, sequence, [(v, 0) for v in range(num_views)])

    def _frame_reference(frame):
        depth_f, intr_f, extr_f = frame
        points_list, valid_list = [], []
        for v in range(num_views):
            points, valid = _gwp(depth_f[v], intr_f[v], extr_f[v], ys, xs)
            points_list.append(points)
            valid_list.append(valid)
        return np.concatenate(points_list), np.concatenate(valid_list)

    reference, reference_valid = _frame_reference(zero)
    placed = [zero]
    scales = []
    for t in range(1, sequence.num_frames):
        anchor = 0 if anchor_lag == 0 else max(0, t - anchor_lag)
        if anchor_lag != 0:
            # Anchor to the placed reconstruction of a recent frame: drift can
            # only accumulate once per lag span, and the pair stays visually
            # close, unlike a t0 anchor on a long sequence.
            reference, reference_valid = _frame_reference(placed[anchor])
        listing = [(v, anchor) for v in range(num_views)] + [(v, t) for v in range(num_views)]
        depth, intr, extr = _run_at_native(handle, sequence, listing)
        source_points, source_valid = [], []
        for v in range(num_views):
            points, valid = _gwp(depth[v], intr[v], extr[v], ys, xs)
            source_points.append(points)
            source_valid.append(valid)
        sim3 = _sim3(np.concatenate(source_points), reference, np.concatenate(source_valid) & reference_valid)
        scales.append(float(sim3[0]))
        moved_depth, moved_extr = _place_frame(sim3, depth[num_views:], extr[num_views:])
        placed.append((moved_depth, intr[num_views:], moved_extr))
    depths = np.stack([p[0] for p in placed], axis=0).transpose(1, 0, 2, 3)
    intrinsics = np.stack([p[1] for p in placed], axis=0).transpose(1, 0, 2, 3)
    extrinsics = np.stack([p[2] for p in placed], axis=0).transpose(1, 0, 2, 3)
    return _write_cache(
        cache_file, signature,
        np.ascontiguousarray(depths).astype(np.float32),
        np.ascontiguousarray(intrinsics).astype(np.float32),
        np.ascontiguousarray(extrinsics).astype(np.float32),
        {"source": f"{spec.name}_per_frame_anchored_to_t0", **handle.metadata,
         "registration_scales": scales},
    )


def _load_per_timestep_chained(
        spec: FeedForwardSpec,
        handle: FeedForwardModelHandle,
        sequence: dataloading.SequenceData,
        cache_file: Path,
        signature: str,
) -> ReconstructionSource:
    """One forward per timestep, chained by dense Sim(3) across adjacent frames.

    Each timestep is reconstructed alone (V images, a single instant, exactly
    the static-scene contract), then registered onto the previous placed
    timestep by per-pixel correspondence at the shared pixel grid. Adjacent
    frames are near-identical, so the mostly-static pixels dominate the fit;
    dynamic pixels enter as outliers and chaining can accumulate drift, which
    the anchored variant avoids at double the forward cost.
    """
    from tapvidmv.predictors.reconstruction_sources.vggt_omega import (
        _fit_frame_sim3 as _sim3,
        _grid_world_points as _gwp,
        _pixel_grid as _pgrid,
        _place_frame,
    )
    num_views = sequence.num_views
    ys, xs = _pgrid(sequence)
    print(f"  [{spec.name}_per_timestep_chained] {sequence.num_frames} forwards of {num_views} images", flush=True)
    placed = [_run_at_native(handle, sequence, [(v, 0) for v in range(num_views)])]
    scales = []
    for t in range(1, sequence.num_frames):
        depth, intr, extr = _run_at_native(handle, sequence, [(v, t) for v in range(num_views)])
        prev_depth, prev_intr, prev_extr = placed[-1]
        source_points, reference_points, paired = [], [], []
        for v in range(num_views):
            points, ok = _gwp(depth[v], intr[v], extr[v], ys, xs)
            ref, ref_ok = _gwp(prev_depth[v], prev_intr[v], prev_extr[v], ys, xs)
            source_points.append(points)
            reference_points.append(ref)
            paired.append(ok & ref_ok)
        sim3 = _sim3(np.concatenate(source_points), np.concatenate(reference_points), np.concatenate(paired))
        scales.append(float(sim3[0]))
        moved_depth, moved_extr = _place_frame(sim3, depth, extr)
        placed.append((moved_depth, intr, moved_extr))
    depths = np.stack([p[0] for p in placed], axis=0).transpose(1, 0, 2, 3)
    intrinsics = np.stack([p[1] for p in placed], axis=0).transpose(1, 0, 2, 3)
    extrinsics = np.stack([p[2] for p in placed], axis=0).transpose(1, 0, 2, 3)
    return _write_cache(
        cache_file, signature,
        np.ascontiguousarray(depths).astype(np.float32),
        np.ascontiguousarray(intrinsics).astype(np.float32),
        np.ascontiguousarray(extrinsics).astype(np.float32),
        {"source": f"{spec.name}_per_timestep_chained", **handle.metadata,
         "registration_scales": scales},
    )


FEEDFORWARD_VARIANTS = (
    "all_timesteps",
    "per_frame_anchored_to_t0",
    "per_frame_anchored_lag5",
    "per_frame_anchored_lag10",
    "per_timestep_chained",
)


def load_cached_feedforward_source(
        spec: FeedForwardSpec,
        sequence: dataloading.SequenceData,
        cache_root: Path,
        variant: str = "all_timesteps",
) -> ReconstructionSource | None:
    """Load a valid cache without running the model; None if missing or stale."""
    assert variant in FEEDFORWARD_VARIANTS, variant
    return _load_cache(
        _cache_file(spec, sequence, cache_root, variant),
        _cache_signature(spec, sequence, variant), sequence)


def load_feedforward_source(
        spec: FeedForwardSpec,
        sequence: dataloading.SequenceData,
        cache_root: Path,
        variant: str = "all_timesteps",
) -> ReconstructionSource:
    """Cached or freshly inferred geometry, in the model's own frame and scale."""
    assert variant in FEEDFORWARD_VARIANTS, variant
    cache_file = _cache_file(spec, sequence, cache_root, variant)
    signature = _cache_signature(spec, sequence, variant)
    cached = _load_cache(cache_file, signature, sequence)
    if cached is not None:
        return cached

    handle = spec.load_model()
    try:
        if variant == "per_frame_anchored_to_t0":
            return _load_per_frame_anchored(spec, handle, sequence, cache_file, signature)
        if variant.startswith("per_frame_anchored_lag"):
            lag = int(variant.removeprefix("per_frame_anchored_lag"))
            return _load_per_frame_anchored(spec, handle, sequence, cache_file, signature, anchor_lag=lag)
        if variant == "per_timestep_chained":
            return _load_per_timestep_chained(spec, handle, sequence, cache_file, signature)
        if sequence.num_views * sequence.num_frames > _max_images(spec):
            return _load_windowed(spec, handle, sequence, cache_file, signature)
        return _load_all_frames(spec, handle, sequence, cache_file, signature)
    finally:
        # Release the model so a downstream tracker has the full device to
        # itself; the source is cached to disk, so the reload on the next
        # sequence is cheap relative to the forward.
        handle.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
