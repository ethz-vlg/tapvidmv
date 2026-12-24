"""VGGT-Omega reconstruction source for TAPVid-MV RGB-D predictors."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.reconstruction_sources import ReconstructionSource
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama


# Upstream: https://github.com/facebookresearch/vggt-omega at this commit.
VGGT_OMEGA_REPO_COMMIT = "39a0cb8af88554f15ddcb5354cd52bde588fa014"

# Upstream publishes no reference digest for vggt_omega_1b_512.pt, so this is
# the hash of the copy that produced every reported number here. It pins the
# weights against silent replacement; it is not an upstream-verified value.
VGGT_OMEGA_CHECKPOINT_SHA256 = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"

MAX_IMAGES_PER_FORWARD = 500
PER_FRAME_PIXEL_STRIDE = 4
PER_FRAME_INLIER_PERCENTILE = 80.0
WINDOW_OVERLAP_FRAMES = 8


def _cache_signature(sequence: dataloading.SequenceData, impl_override: str | None = None) -> str:
    """Fingerprint all sequence inputs that can affect VGGT-Omega output."""
    windowed = sequence.num_views * sequence.num_frames > MAX_IMAGES_PER_FORWARD
    if impl_override is not None:
        windowed = False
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
    signature = {
        "source_impl": impl_override or "vggt_omega_all_timesteps_v5",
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
            "source_impl": "vggt_omega_windowed_overlap_v6",
            "window_max_images": MAX_IMAGES_PER_FORWARD,
            "window_overlap_frames": WINDOW_OVERLAP_FRAMES,
        })
    return json.dumps(signature, sort_keys=True)


def _preprocess_images(images):
    """Apply official VGGT-Omega resizing at an approximately 512² budget."""
    images = torch.as_tensor(images).float().cpu().clamp(0.0, 1.0)
    assert images.ndim == 4 and images.shape[-1] == 3
    image_resolution = 512
    patch_size = 16
    token_number = (image_resolution // patch_size) ** 2
    processed = []
    shapes = set()
    for image in images:
        height, width = image.shape[:2]
        aspect_ratio = height / max(width, 1)
        assert 0.5 <= aspect_ratio <= 2.0
        width_patches = np.sqrt(token_number / aspect_ratio)
        height_patches = token_number / width_patches
        target_w = max(1, int(np.round(width_patches))) * patch_size
        target_h = max(1, int(np.round(height_patches))) * patch_size
        image_u8 = (image.numpy() * 255.0).round().astype(np.uint8)
        image_pil = Image.fromarray(image_u8)
        resized_np = np.asarray(
            image_pil.resize((target_w, target_h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        resized = torch.from_numpy(resized_np)
        processed.append(resized)
        shapes.add((target_h, target_w))
    assert len(shapes) == 1
    return torch.stack(processed, dim=0)


def _sha256_file(path: Path) -> str:
    """Hash a file in 16 MiB chunks so multi-GB checkpoints stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@cache
def _load_vggt_omega_model(device: str):
    """Load the pinned VGGT-Omega model once per process and device."""
    omega_root = Path("vggt-omega")
    checkpoint_path = Path("checkpoints/vggt_omega_1b_512.pt")
    assert omega_root.exists()
    assert checkpoint_path.exists()
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    assert checkpoint_sha256 == VGGT_OMEGA_CHECKPOINT_SHA256, (
        f"Incompatible VGGT-Omega checkpoint at {checkpoint_path}: expected "
        f"sha256 {VGGT_OMEGA_CHECKPOINT_SHA256}, got {checkpoint_sha256}."
    )
    if str(omega_root) not in sys.path:
        sys.path.insert(0, str(omega_root))

    from vggt_omega.models import VGGTOmega

    model = VGGTOmega()
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict):
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        elif "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
    state = {str(key).replace("module.", ""): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), checkpoint_path


def _is_pre_ampere_cuda() -> bool:
    """Whether the active CUDA device predates the Ampere architecture (sm_80).

    Returns:
        True on Pascal/Volta/Turing (compute capability < 8.0), where neither
        FlashAttention (sm_80+) nor the bf16 memory-efficient attention kernel is
        available.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major < 8


@contextlib.contextmanager
def _pre_ampere_attention_ctx():
    """Force fp32 + memory-efficient attention for the VGGT-Omega forward.

    VGGT-Omega autocasts its aggregator to bf16, but pre-Ampere GPUs cannot run
    FlashAttention (needs sm_80+) and their memory-efficient SDPA kernel rejects
    bf16, so bf16 falls back to the math kernel that materializes the full
    attention-score matrix and OOMs on long multi-frame sequences. fp16 would let
    the memory-efficient kernel engage but Pascal runs fp16 at ~1/64 of fp32
    throughput, making it impractically slow. Running the model in fp32 (its
    parameter dtype) under the memory-efficient kernel both fits in memory and is
    fast on these cards. Neutralizing ``torch.autocast`` here is what drops the
    forward to fp32; it is restored on exit so later models (e.g. the tracker)
    keep their normal autocast behavior.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    saved_autocast = torch.autocast
    torch.autocast = lambda *args, **kwargs: contextlib.nullcontext()
    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            yield
    finally:
        torch.autocast = saved_autocast


def _run_vggt_omega_images(model, images):
    """Run one image batch and return CPU depth, cameras, and point maps."""
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images_ff = _preprocess_images(images).to(next(model.parameters()).device)
    attention_ctx = _pre_ampere_attention_ctx() if _is_pre_ampere_cuda() else contextlib.nullcontext()
    with torch.inference_mode(), attention_ctx:
        raw = model(images_ff.permute(0, 3, 1, 2).unsqueeze(0).contiguous())
        depth = raw["depth"][0, ..., 0].float()
        extrinsics, intrinsics = encoding_to_camera(raw["pose_enc"], images_ff.shape[1:3])
        extrinsics = extrinsics[0].float()
        intrinsics = intrinsics[0].float()
    return {
        "depth": depth.detach().cpu().float(),
        "extrinsics": extrinsics.detach().cpu().float(),
        "intrinsics": intrinsics.detach().cpu().float(),
    }


def _apply_sim3_to_w2c(extrinsics, scale, rotation, translation):
    """Express world-to-camera matrices after a world-frame Sim(3)."""
    rotation = rotation.to(extrinsics.device, extrinsics.dtype)
    translation = translation.to(extrinsics.device, extrinsics.dtype)
    rot_old = extrinsics[..., :3, :3]
    trans_old = extrinsics[..., :3, 3]
    rot_new = rot_old @ rotation.T
    trans_new = scale * trans_old - (rot_new @ translation[..., None])[..., 0]
    out = extrinsics.clone()
    out[..., :3, :3] = rot_new
    out[..., :3, 3] = trans_new
    return out


def _camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    """Recover camera centers from world-to-camera transforms."""
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    return -(rotation.swapaxes(-1, -2) @ translation[..., None])[..., 0]


def _load_windowed_source(
        model,
        checkpoint_path: Path,
        sequence: dataloading.SequenceData,
        cache_file: Path,
        signature: str,
) -> ReconstructionSource:
    """Run a long sequence in overlapping windows and stitch one reconstruction.

    VGGT-Omega predicts each window in an independent similarity frame. Each
    new window is fitted to the geometry already written in the overlap by
    dense per-pixel correspondence (the overlap frames exist in both), then a
    seam inside that overlap is chosen by the smallest maximum camera jump.
    The stitched reconstruction stays in the first window's frame and scale.
    """
    num_views = sequence.num_views
    num_frames = sequence.num_frames
    height, width = sequence.views[0].image_hw
    window_frames = MAX_IMAGES_PER_FORWARD // num_views
    assert window_frames > WINDOW_OVERLAP_FRAMES

    depths = np.empty((num_views, num_frames, height, width), dtype=np.float32)
    intrinsics = np.empty((num_views, num_frames, 3, 3), dtype=np.float32)
    extrinsics = np.empty((num_views, num_frames, 4, 4), dtype=np.float32)
    written_frames = np.zeros(num_frames, dtype=bool)
    final_start = max(0, num_frames - window_frames)
    max_stride = window_frames - WINDOW_OVERLAP_FRAMES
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
            f"  [vggt_omega_source] windowed forward: frames {start}:{end} "
            f"({(end - start) * num_views} images)",
            flush=True,
        )
        images = np.stack(
            [sequence.views[v].images[t] for t in range(start, end) for v in range(num_views)],
            axis=0,
        ).astype(np.float32) / 255.0
        output = _run_vggt_omega_images(model, torch.from_numpy(images))
        model_height, model_width = output["depth"].shape[-2:]
        window_length = end - start
        window_depth = output["depth"].reshape(
            window_length, num_views, model_height, model_width
        ).numpy()
        window_intrinsics = output["intrinsics"].reshape(window_length, num_views, 3, 3).numpy()
        window_extrinsics = output["extrinsics"].numpy()
        if window_extrinsics.shape[-2:] == (3, 4):
            extrinsics4 = np.broadcast_to(
                np.eye(4, dtype=np.float32),
                (window_extrinsics.shape[0], 4, 4),
            ).copy()
            extrinsics4[:, :3] = window_extrinsics
            window_extrinsics = extrinsics4
        window_extrinsics = window_extrinsics.reshape(window_length, num_views, 4, 4)

        scale_x = float(model_width) / float(width)
        scale_y = float(model_height) / float(height)
        window_intrinsics[..., 0, 0] /= scale_x
        window_intrinsics[..., 0, 2] = (window_intrinsics[..., 0, 2] + 0.5) / scale_x - 0.5
        window_intrinsics[..., 1, 1] /= scale_y
        window_intrinsics[..., 1, 2] = (window_intrinsics[..., 1, 2] + 0.5) / scale_y - 0.5
        depth_native = F.interpolate(
            torch.from_numpy(window_depth).reshape(-1, 1, model_height, model_width),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).reshape(window_length, num_views, height, width).numpy()

        if previous_end is None:
            window_scale = 1.0
            window_rotation = np.eye(3, dtype=np.float32)
            window_translation = np.zeros(3, dtype=np.float32)
            overlap = 0
            write_offset = 0
            seam_jump = 0.0
        else:
            overlap = previous_end - start
            assert WINDOW_OVERLAP_FRAMES <= overlap < window_length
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
        del images, output, window_depth, depth_native
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert np.all(written_frames), "Window stitching left frames without predictions"
    assert np.isfinite(intrinsics).all()
    assert np.isfinite(extrinsics).all()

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
            metadata=json.dumps({
                "source": "vggt_omega_windowed_overlap",
                "repo_commit": VGGT_OMEGA_REPO_COMMIT,
                "checkpoint_path": str(checkpoint_path),
                "window_frames": window_frames,
                "overlap_frames": WINDOW_OVERLAP_FRAMES,
                "window_alignments": window_alignments,
            }),
        )
    cache_tmp.replace(cache_file)
    return ReconstructionSource(depths=depths, intrinsics=intrinsics, extrinsics_w2c=extrinsics)


def _load_cache(cache_file: Path, signature: str, sequence: dataloading.SequenceData) -> ReconstructionSource | None:
    """Load a cache entry only when its signature and tensor shapes match."""
    if not cache_file.exists():
        return None

    cached = np.load(cache_file)
    assert {"depths", "intrinsics", "extrinsics_w2c", "shape", "signature"} <= set(cached.files)
    if str(cached["signature"].item()) != signature:
        return None
    if "metadata" in cached.files and "alignment" in json.loads(str(cached["metadata"].item())):
        raise AssertionError(
            f"{cache_file} holds geometry registered to the ground-truth world; the benchmark serves the "
            "model's own frame, so delete the file and let it be recomputed"
        )
    depths = cached["depths"].astype(np.float32, copy=False)
    intrinsics = cached["intrinsics"].astype(np.float32, copy=False)
    extrinsics = cached["extrinsics_w2c"].astype(np.float32, copy=False)
    assert tuple(cached["shape"].tolist()) == depths.shape
    assert depths.shape[:2] == (sequence.num_views, sequence.num_frames)
    assert intrinsics.shape == (sequence.num_views, sequence.num_frames, 3, 3)
    assert extrinsics.shape == (sequence.num_views, sequence.num_frames, 4, 4)
    assert np.isfinite(depths).all()
    assert np.isfinite(intrinsics).all()
    assert np.isfinite(extrinsics).all()
    return ReconstructionSource(depths=depths, intrinsics=intrinsics, extrinsics_w2c=extrinsics)


def load_cached_vggt_omega_source(sequence: dataloading.SequenceData, cache_root: Path) -> ReconstructionSource | None:
    """Load a valid VGGT-Omega cache without running the model."""
    cache_file = cache_root / "vggt_omega" / sequence.root.parent.name / f"{sequence.root.name}.npz"
    return _load_cache(cache_file, _cache_signature(sequence), sequence)


def load_vggt_omega_source(sequence: dataloading.SequenceData, cache_root: Path) -> ReconstructionSource:
    """Cached or freshly inferred VGGT-Omega geometry, in the model's own frame and scale."""
    cache_file = cache_root / "vggt_omega" / sequence.root.parent.name / f"{sequence.root.name}.npz"
    signature = _cache_signature(sequence)
    cached = _load_cache(cache_file, signature, sequence)
    if cached is not None:
        return cached

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint_path = _load_vggt_omega_model(device)

    if sequence.num_views * sequence.num_frames > MAX_IMAGES_PER_FORWARD:
        source = _load_windowed_source(
            model,
            checkpoint_path,
            sequence,
            cache_file,
            signature,
        )
        _load_vggt_omega_model.cache_clear()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return source

    height, width = sequence.views[0].image_hw
    images = np.stack(
        [sequence.views[v].images[t] for t in range(sequence.num_frames) for v in range(sequence.num_views)],
        axis=0,
    ).astype(np.float32) / 255.0
    print(f"  [vggt_omega_source] all-timesteps forward: {images.shape[0]} images", flush=True)
    omega_out = _run_vggt_omega_images(model, torch.from_numpy(images))
    extrinsics = omega_out["extrinsics"]
    intrinsics = omega_out["intrinsics"]
    omega_depth = omega_out["depth"]

    # The VGGT-Omega outputs are already on the CPU; release the ~4.5 GB model
    # from the GPU so a downstream tracker has the full device to itself. The
    # loader is functools.cache'd, so the cache must be cleared too or it keeps
    # the model pinned on the GPU (depth is cached to disk, so the rare reload on
    # the next sequence is cheap relative to the forward).
    _load_vggt_omega_model.cache_clear()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_hw = tuple(int(x) for x in omega_depth.shape[1:3])
    # Resize the depth map itself (matching the windowed path): interpolating
    # 3D point maps instead blends foreground and background coordinates
    # across depth edges into off-ray flying points.
    depth_native = F.interpolate(
        omega_depth.float()[:, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    source_depths = depth_native.reshape(
        sequence.num_frames,
        sequence.num_views,
        height,
        width,
    ).permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
    intrinsics = intrinsics.detach().cpu().float().clone()
    if model_hw != (height, width):
        scale_x = float(model_hw[1]) / float(width)
        scale_y = float(model_hw[0]) / float(height)
        intrinsics[..., 0, 0] /= scale_x
        intrinsics[..., 0, 2] = (intrinsics[..., 0, 2] + 0.5) / scale_x - 0.5
        intrinsics[..., 1, 1] /= scale_y
        intrinsics[..., 1, 2] = (intrinsics[..., 1, 2] + 0.5) / scale_y - 0.5
    source_intrinsics = intrinsics.reshape(
        sequence.num_frames,
        sequence.num_views,
        3,
        3,
    ).permute(1, 0, 2, 3).numpy().astype(np.float32)
    extrinsics = extrinsics.detach().cpu()
    if tuple(extrinsics.shape[-2:]) == (3, 4):
        extrinsics4 = torch.eye(4, dtype=extrinsics.dtype).view(1, 4, 4).repeat(extrinsics.shape[0], 1, 1)
        extrinsics4[:, :3, :] = extrinsics
        extrinsics = extrinsics4
    assert extrinsics.shape == (sequence.num_frames * sequence.num_views, 4, 4)
    source_extrinsics = extrinsics.reshape(
        sequence.num_frames,
        sequence.num_views,
        4,
        4,
    ).permute(1, 0, 2, 3).numpy().astype(np.float32)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    depths = np.nan_to_num(source_depths, nan=0.0, posinf=0.0, neginf=0.0)
    depths[depths <= 0.0] = 0.0
    assert np.any(depths > 0.0)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_tmp = cache_file.with_name(f"{cache_file.name}.tmp{os.getpid()}")
    cache_tmp.unlink(missing_ok=True)
    with cache_tmp.open("wb") as handle:
        np.savez(
            handle,
            depths=depths,
            intrinsics=source_intrinsics,
            extrinsics_w2c=source_extrinsics,
            shape=np.asarray(depths.shape, dtype=np.int64),
            signature=signature,
            metadata=json.dumps(
                {
                    "source": "vggt_omega_all_timesteps",
                    "repo_commit": VGGT_OMEGA_REPO_COMMIT,
                "checkpoint_path": str(checkpoint_path),
                }
            ),
        )
    cache_tmp.replace(cache_file)
    return ReconstructionSource(depths=depths, intrinsics=source_intrinsics, extrinsics_w2c=source_extrinsics)


def _grid_world_points(depth, intrinsics3, extrinsics4, ys, xs):
    """Unproject a fixed pixel grid to world points; returns points and validity."""
    z = depth[ys, xs].astype(np.float64)
    pixels = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)], axis=0)
    camera = (np.linalg.inv(intrinsics3.astype(np.float64)) @ pixels).T * z[:, None]
    world = (np.linalg.inv(extrinsics4.astype(np.float64)) @ np.concatenate(
        [camera, np.ones((z.size, 1))], axis=1).T)[:3].T
    return world, np.isfinite(z) & (z > 0.0)


def _fit_frame_sim3(source_points, reference_points, paired):
    """Robust Sim(3) between paired grid clouds: fit, drop worst residuals, refit."""
    assert int(paired.sum()) >= 3
    scale, rotation, translation = align_umeyama(
        model=reference_points[paired], data=source_points[paired])
    residuals = np.linalg.norm(
        scale * source_points[paired] @ rotation.T + translation - reference_points[paired], axis=-1)
    keep = residuals <= np.percentile(residuals, PER_FRAME_INLIER_PERCENTILE)
    assert int(keep.sum()) >= 3
    scale, rotation, translation = align_umeyama(
        model=reference_points[paired][keep], data=source_points[paired][keep])
    return float(scale), rotation.astype(np.float64), translation.astype(np.float64)


def _forward_views(model, sequence, view_time_list):
    """One forward over (view, timestep) images; outputs at the sequence raster."""
    height, width = sequence.views[0].image_hw
    images = np.stack(
        [sequence.views[v].images[t] for v, t in view_time_list], axis=0,
    ).astype(np.float32) / 255.0
    output = _run_vggt_omega_images(model, torch.from_numpy(images))
    model_height, model_width = output["depth"].shape[-2:]
    depth = F.interpolate(
        output["depth"].float()[:, None], size=(height, width),
        mode="bilinear", align_corners=False,
    )[:, 0].numpy()
    intrinsics = output["intrinsics"].detach().cpu().float().clone()
    scale_x = float(model_width) / float(width)
    scale_y = float(model_height) / float(height)
    intrinsics[..., 0, 0] /= scale_x
    intrinsics[..., 0, 2] = (intrinsics[..., 0, 2] + 0.5) / scale_x - 0.5
    intrinsics[..., 1, 1] /= scale_y
    intrinsics[..., 1, 2] = (intrinsics[..., 1, 2] + 0.5) / scale_y - 0.5
    extrinsics = output["extrinsics"].detach().cpu()
    if tuple(extrinsics.shape[-2:]) == (3, 4):
        padded = torch.eye(4, dtype=extrinsics.dtype).view(1, 4, 4).repeat(extrinsics.shape[0], 1, 1)
        padded[:, :3, :] = extrinsics
        extrinsics = padded
    return depth, intrinsics.numpy(), extrinsics.numpy()


def _place_frame(sim3, depth, extrinsics):
    """Move one frame's depth and cameras by a Sim(3)."""
    scale, rotation, translation = sim3
    moved = _apply_sim3_to_w2c(
        torch.from_numpy(extrinsics.astype(np.float32)),
        float(scale),
        torch.from_numpy(rotation.astype(np.float32)),
        torch.from_numpy(translation.astype(np.float32)),
    ).numpy().astype(np.float32)
    return depth * float(scale), moved


def _pixel_grid(sequence):
    height, width = sequence.views[0].image_hw
    ys, xs = np.mgrid[0:height:PER_FRAME_PIXEL_STRIDE, 0:width:PER_FRAME_PIXEL_STRIDE]
    return ys.reshape(-1), xs.reshape(-1)


def _cache_source(
        sequence, cache_file, signature, checkpoint_path,
        depths, intrinsics, extrinsics, metadata_source, metadata_extra):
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
            metadata=json.dumps(
                {
                    "source": metadata_source,
                    "repo_commit": VGGT_OMEGA_REPO_COMMIT,
                "checkpoint_path": str(checkpoint_path),
                    **metadata_extra,
                }
            ),
        )
    cache_tmp.replace(cache_file)
    return ReconstructionSource(depths=depths, intrinsics=intrinsics, extrinsics_w2c=extrinsics)


OMEGA_VARIANT_IMPLS = {
    "vggt_omega": None,
    "vggt_omega_per_frame_anchored_to_t0": "vggt_omega_per_frame_anchored_to_t0_v1",
}


def _variant_cache_file(cache_root, source_name, sequence):
    return cache_root / source_name / sequence.root.parent.name / f"{sequence.root.name}.npz"


def load_cached_omega_variant_source(source_name, sequence, cache_root):
    """Load a valid cache for a VGGT-Omega variant without running the model; None if missing or stale."""
    impl = OMEGA_VARIANT_IMPLS[source_name]
    signature = _cache_signature(sequence) if impl is None else _cache_signature(sequence, impl_override=impl)
    return _load_cache(_variant_cache_file(cache_root, source_name, sequence), signature, sequence)


def _collect_variant_arrays(sequence, placed):
    num_views, num_frames = sequence.num_views, sequence.num_frames
    height, width = sequence.views[0].image_hw
    depths = np.empty((num_views, num_frames, height, width), dtype=np.float32)
    intrinsics = np.empty((num_views, num_frames, 3, 3), dtype=np.float32)
    extrinsics = np.empty((num_views, num_frames, 4, 4), dtype=np.float32)
    for t, (depth, intr, extr) in enumerate(placed):
        depths[:, t] = depth
        intrinsics[:, t] = intr
        extrinsics[:, t] = extr
    return depths, intrinsics, extrinsics


def load_vggt_omega_per_frame_anchored_to_t0_source(sequence, cache_root):
    """Pair-to-zero: forward {frame 0, frame t} together and register through frame 0.

    Frame 0's solo reconstruction fixes the world. Every other timestep is
    reconstructed jointly with frame 0 in one forward, so both instants share
    one similarity frame; fitting the frame-0 half onto the fixed reference
    places the frame-t half with no chaining and no error accumulation.
    """
    cache_file = _variant_cache_file(cache_root, "vggt_omega_per_frame_anchored_to_t0", sequence)
    signature = _cache_signature(sequence, impl_override=OMEGA_VARIANT_IMPLS["vggt_omega_per_frame_anchored_to_t0"])
    cached = _load_cache(cache_file, signature, sequence)
    if cached is not None:
        return cached
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint_path = _load_vggt_omega_model(device)
    num_views = sequence.num_views
    ys, xs = _pixel_grid(sequence)
    print(f"  [vggt_omega_per_frame_anchored_to_t0] {sequence.num_frames} pair forwards of {2 * num_views} images", flush=True)

    zero = _forward_views(model, sequence, [(v, 0) for v in range(num_views)])
    reference, reference_valid = [], []
    for v in range(num_views):
        points, valid = _grid_world_points(zero[0][v], zero[1][v], zero[2][v], ys, xs)
        reference.append(points)
        reference_valid.append(valid)
    reference = np.concatenate(reference)
    reference_valid = np.concatenate(reference_valid)

    placed = [zero]
    scales = []
    for t in range(1, sequence.num_frames):
        listing = [(v, 0) for v in range(num_views)] + [(v, t) for v in range(num_views)]
        depth, intr, extr = _forward_views(model, sequence, listing)
        source_points, source_valid = [], []
        for v in range(num_views):
            points, valid = _grid_world_points(depth[v], intr[v], extr[v], ys, xs)
            source_points.append(points)
            source_valid.append(valid)
        sim3 = _fit_frame_sim3(
            np.concatenate(source_points), reference, np.concatenate(source_valid) & reference_valid)
        scales.append(sim3[0])
        moved_depth, moved_extr = _place_frame(sim3, depth[num_views:], extr[num_views:])
        placed.append((moved_depth, intr[num_views:], moved_extr))

    _load_vggt_omega_model.cache_clear()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    depths, intrinsics, extrinsics = _collect_variant_arrays(sequence, placed)
    return _cache_source(
        sequence, cache_file, signature, checkpoint_path, depths, intrinsics, extrinsics,
        "vggt_omega_per_frame_anchored_to_t0",
        {"registration_scales": [float(s) for s in scales]})
