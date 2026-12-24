"""Plain VGGT reconstruction source (the depther VGGT-Omega was built from)."""

from __future__ import annotations

import contextlib
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tapvidmv.predictors.reconstruction_sources.feedforward import (
    FeedForwardModelHandle,
    FeedForwardSpec,
)
from tapvidmv.predictors.reconstruction_sources.vggt_omega import _sha256_file

# The vggt package is pip-installed from github.com/facebookresearch/vggt at
# this commit (see requirements.txt).
VGGT_PACKAGE_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"

# Upstream digest of model.pt, published by the Git-LFS pointer at
# huggingface.co/facebook/VGGT-1B.
VGGT_CHECKPOINT_SHA256 = "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"

VGGT_IMAGE_RESOLUTION = 518
VGGT_PATCH_SIZE = 14


def _preprocess_images(images: np.ndarray) -> torch.Tensor:
    """Aspect-preserving resize at VGGT's 518² token budget.

    VGGT's official ``load_and_preprocess_images`` center-crops portrait
    frames, which would discard rows that hold query pixels; this keeps the
    full frame instead, at the same token budget, the way the served
    VGGT-Omega source does for its own resolution.
    """
    images = torch.as_tensor(images).float().cpu().clamp(0.0, 1.0)
    assert images.ndim == 4 and images.shape[-1] == 3
    token_number = (VGGT_IMAGE_RESOLUTION // VGGT_PATCH_SIZE) ** 2
    processed = []
    shapes = set()
    for image in images:
        height, width = image.shape[:2]
        aspect_ratio = height / max(width, 1)
        assert 0.5 <= aspect_ratio <= 2.0
        width_patches = np.sqrt(token_number / aspect_ratio)
        height_patches = token_number / width_patches
        target_w = max(1, int(np.round(width_patches))) * VGGT_PATCH_SIZE
        target_h = max(1, int(np.round(height_patches))) * VGGT_PATCH_SIZE
        image_u8 = (image.numpy() * 255.0).round().astype(np.uint8)
        image_pil = Image.fromarray(image_u8)
        resized_np = np.asarray(
            image_pil.resize((target_w, target_h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        processed.append(torch.from_numpy(resized_np))
        shapes.add((target_h, target_w))
    assert len(shapes) == 1
    return torch.stack(processed, dim=0)


@cache
def _load_vggt_model(device: str):
    """Load the pinned VGGT-1B model once per process and device."""
    checkpoint_path = Path("checkpoints/vggt_1b.pt")
    assert checkpoint_path.exists()
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    assert checkpoint_sha256 == VGGT_CHECKPOINT_SHA256, (
        f"Incompatible VGGT checkpoint at {checkpoint_path}: expected "
        f"sha256 {VGGT_CHECKPOINT_SHA256}, got {checkpoint_sha256}."
    )

    from vggt.models.vggt import VGGT

    model = VGGT()
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), checkpoint_path


def _autocast_ctx():
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _run_vggt_images(model, images: np.ndarray) -> dict[str, torch.Tensor]:
    """Run one image batch and return CPU depth and cameras at the model raster."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images_ff = _preprocess_images(images).to(next(model.parameters()).device)
    with torch.no_grad(), _autocast_ctx():
        predictions = model(images_ff.permute(0, 3, 1, 2).contiguous())
    depth = predictions["depth"][0, ..., 0].float()
    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images_ff.shape[1:3])
    extrinsics = extrinsics[0].float()
    intrinsics = intrinsics[0].float()
    extrinsics4 = torch.eye(4, dtype=extrinsics.dtype).view(1, 4, 4).repeat(extrinsics.shape[0], 1, 1)
    extrinsics4[:, :3, :] = extrinsics
    return {
        "depth": depth.detach().cpu().float(),
        "intrinsics": intrinsics.detach().cpu().float(),
        "extrinsics_w2c": extrinsics4.detach().cpu().float(),
    }


def _load_model_handle() -> FeedForwardModelHandle:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint_path = _load_vggt_model(device)
    holder = {"model": model}

    def release():
        # Drop every reference so the ~5 GB model actually leaves the GPU.
        _load_vggt_model.cache_clear()
        holder.clear()

    return FeedForwardModelHandle(
        run_images=lambda images: _run_vggt_images(holder["model"], images),
        metadata={
            "package_commit": VGGT_PACKAGE_COMMIT,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": VGGT_CHECKPOINT_SHA256,
        },
        release=release,
    )


VGGT_SPEC = FeedForwardSpec(
    name="vggt",
    all_frames_impl="vggt_all_timesteps_v1",
    windowed_impl="vggt_windowed_overlap_v1",
    load_model=_load_model_handle,
)
