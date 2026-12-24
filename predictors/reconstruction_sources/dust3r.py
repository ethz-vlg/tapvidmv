"""DUSt3R reconstruction source (github.com/naver/dust3r).

DUSt3R is pairwise: a forward covers one batch of images through the official
complete pair graph plus the global aligner, so the per-forward budget is far
below the shared engine default and long sequences run through the engine's
windowed stitching instead.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from tapvidmv.predictors.reconstruction_sources.feedforward import (
    FeedForwardModelHandle,
    FeedForwardSpec,
)
from tapvidmv.predictors.reconstruction_sources.vggt_omega import _sha256_file

# Upstream: https://github.com/naver/dust3r at this commit, cloned with
# --recursive (the croco submodule) as a workspace sibling named dust3r.
DUST3R_REPO_COMMIT = "4c24a6ebf04809f2cfe59915e51779c8984aaa40"

# Upstream digest of model.safetensors, published by the Git-LFS pointer at
# huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt.
DUST3R_CHECKPOINT_SHA256 = "7c300a89534113436bde52732d3151212bcbd90f0aa3c8d1496f86d84bfe4b42"

# Complete pair graph + global alignment scale quadratically in the window, so
# the per-forward budget stays small and long sequences are stitched by the
# engine. 24 images keeps at least 3 frames per window on the 8-view split.
DUST3R_MAX_IMAGES_PER_FORWARD = 24
DUST3R_WINDOW_OVERLAP_FRAMES = 2
DUST3R_IMAGE_LONG_SIDE = 512
DUST3R_PATCH_SIZE = 16
DUST3R_INFERENCE_BATCH_SIZE = 8
DUST3R_ALIGNER_ITERS = 300
DUST3R_ALIGNER_LR = 0.01


def _dust3r_target_hw(height: int, width: int) -> tuple[int, int]:
    """Long side 512, both dims rounded to the patch grid.

    A pure resize (unlike the official loader's center crop, which would
    discard query pixels); the at-most ~2% aspect distortion from rounding is
    undone exactly by the engine's intrinsics rescale back to the sequence
    raster.
    """
    scale = DUST3R_IMAGE_LONG_SIDE / max(height, width)
    target_h = max(1, round(height * scale / DUST3R_PATCH_SIZE)) * DUST3R_PATCH_SIZE
    target_w = max(1, round(width * scale / DUST3R_PATCH_SIZE)) * DUST3R_PATCH_SIZE
    return target_h, target_w


@cache
def _load_dust3r_model(device: str):
    """Load the pinned DUSt3R 512-DPT model once per process and device."""
    dust3r_root = Path("dust3r")
    checkpoint_dir = Path("checkpoints/dust3r_512_dpt")
    checkpoint_path = checkpoint_dir / "model.safetensors"
    assert dust3r_root.exists()
    assert (dust3r_root / "croco" / "models").exists(), (
        "dust3r must be cloned with --recursive (the croco submodule)"
    )
    assert checkpoint_path.exists()
    assert (checkpoint_dir / "config.json").exists()
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    assert checkpoint_sha256 == DUST3R_CHECKPOINT_SHA256, (
        f"Incompatible DUSt3R checkpoint at {checkpoint_path}: expected "
        f"sha256 {DUST3R_CHECKPOINT_SHA256}, got {checkpoint_sha256}."
    )
    if str(dust3r_root) not in sys.path:
        sys.path.insert(0, str(dust3r_root))

    from dust3r.cloud_opt import init_im_poses
    from dust3r.model import AsymmetricCroCo3DStereo

    _guard_fast_pnp(init_im_poses)
    model = AsymmetricCroCo3DStereo.from_pretrained(str(checkpoint_dir))
    return model.to(device).eval(), checkpoint_path


def _guard_fast_pnp(init_im_poses) -> None:
    """Make the aligner's PnP pose init survive degenerate pointmaps.

    OpenCV's SQPnP asserts (rather than failing) when the confident points of
    an image are near-coplanar or collapsed, which aborts the whole window.
    Upstream already handles a PnP that returns None by keeping the identity
    pose for that image, so the assertion is folded into that path.
    """
    upstream_fast_pnp = init_im_poses.fast_pnp
    if getattr(upstream_fast_pnp, "_guarded", False):
        return

    def fast_pnp(*args, **kwargs):
        try:
            return upstream_fast_pnp(*args, **kwargs)
        except cv2.error:
            return None

    fast_pnp._guarded = True
    init_im_poses.fast_pnp = fast_pnp


def _run_dust3r_images(model, device: str, images: np.ndarray) -> dict[str, torch.Tensor]:
    """Complete-graph pair inference + global alignment for one image batch."""
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.utils.image import ImgNorm

    assert images.ndim == 4 and images.shape[-1] == 3
    num_images = images.shape[0]
    assert num_images >= 3, "the global aligner needs at least three images"
    target_h, target_w = _dust3r_target_hw(*images.shape[1:3])
    frames = []
    for index, image in enumerate(images):
        image_u8 = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        resized = Image.fromarray(image_u8).resize((target_w, target_h), Image.Resampling.LANCZOS)
        frames.append(dict(
            img=ImgNorm(resized)[None],
            true_shape=np.int32([resized.size[::-1]]),
            idx=index,
            instance=str(index),
        ))

    pairs = make_pairs(frames, scene_graph="complete", prefilter=None, symmetrize=True)
    output = inference(pairs, model, device, batch_size=DUST3R_INFERENCE_BATCH_SIZE, verbose=False)
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
    scene.compute_global_alignment(
        init="mst", niter=DUST3R_ALIGNER_ITERS, schedule="cosine", lr=DUST3R_ALIGNER_LR)

    depth = torch.stack([d.detach() for d in scene.get_depthmaps()], dim=0).cpu().float()
    intrinsics = scene.get_intrinsics().detach().cpu().float()
    poses_c2w = scene.get_im_poses().detach().cpu().float()
    del scene, output, pairs, frames
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert depth.shape == (num_images, target_h, target_w)
    assert intrinsics.shape == (num_images, 3, 3)
    assert poses_c2w.shape == (num_images, 4, 4)
    rotation = poses_c2w[:, :3, :3]
    translation = poses_c2w[:, :3, 3]
    extrinsics_w2c = torch.eye(4).repeat(num_images, 1, 1)
    extrinsics_w2c[:, :3, :3] = rotation.transpose(1, 2)
    extrinsics_w2c[:, :3, 3] = -(rotation.transpose(1, 2) @ translation[..., None])[..., 0]
    return {
        "depth": depth,
        "intrinsics": intrinsics,
        "extrinsics_w2c": extrinsics_w2c,
    }


def _load_model_handle() -> FeedForwardModelHandle:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint_path = _load_dust3r_model(device)
    holder = {"model": model}

    def release():
        # Drop every reference so the model actually leaves the GPU.
        _load_dust3r_model.cache_clear()
        holder.clear()

    return FeedForwardModelHandle(
        run_images=lambda images: _run_dust3r_images(holder["model"], device, images),
        metadata={
            "repo_commit": DUST3R_REPO_COMMIT,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": DUST3R_CHECKPOINT_SHA256,
            "aligner": {"init": "mst", "niter": DUST3R_ALIGNER_ITERS, "lr": DUST3R_ALIGNER_LR},
        },
        release=release,
    )


DUST3R_SPEC = FeedForwardSpec(
    name="dust3r",
    all_frames_impl="dust3r_all_timesteps_v1",
    windowed_impl="dust3r_windowed_overlap_v1",
    load_model=_load_model_handle,
    max_images_per_forward=DUST3R_MAX_IMAGES_PER_FORWARD,
    window_overlap_frames=DUST3R_WINDOW_OVERLAP_FRAMES,
)
