"""Pi3 and Pi3X reconstruction sources (github.com/yyfz/Pi3)."""

from __future__ import annotations

import contextlib
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tapvidmv.predictors.reconstruction_sources.feedforward import (
    FeedForwardModelHandle,
    FeedForwardSpec,
)
from tapvidmv.predictors.reconstruction_sources.vggt_omega import _sha256_file

# Upstream: https://github.com/yyfz/Pi3 at this commit, cloned as a workspace
# sibling named Pi3 (Pi3X shipped in the same repo on 2025-12-28).
PI3_REPO_COMMIT = "9fa3ddb3f8d53041f8b2738df404f62223bbaa7b"

# Upstream digests of model.safetensors, published by the Git-LFS pointers at
# huggingface.co/yyfz233/Pi3 and huggingface.co/yyfz233/Pi3X.
PI3_CHECKPOINT_SHA256 = "33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d"
PI3X_CHECKPOINT_SHA256 = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"

# Official sizing rule from pi3.utils.basic.load_images_as_tensor: resize to
# multiples of 14 under this pixel budget (about 504x504 for square frames).
PI3_PIXEL_LIMIT = 255000
PI3_PATCH_SIZE = 14

_CHECKPOINTS = {
    "pi3": (Path("checkpoints/pi3.safetensors"), PI3_CHECKPOINT_SHA256),
    "pi3x": (Path("checkpoints/pi3x.safetensors"), PI3X_CHECKPOINT_SHA256),
}


def _pi3_target_hw(height: int, width: int) -> tuple[int, int]:
    """The official Pi3 target size for one frame shape."""
    scale = math.sqrt(PI3_PIXEL_LIMIT / (width * height))
    target_w, target_h = width * scale, height * scale
    k, m = round(target_w / PI3_PATCH_SIZE), round(target_h / PI3_PATCH_SIZE)
    while (k * PI3_PATCH_SIZE) * (m * PI3_PATCH_SIZE) > PI3_PIXEL_LIMIT:
        if k / m > target_w / target_h:
            k -= 1
        else:
            m -= 1
    return max(1, m) * PI3_PATCH_SIZE, max(1, k) * PI3_PATCH_SIZE


def _preprocess_images(images: np.ndarray) -> torch.Tensor:
    """Apply the official Pi3 resizing (LANCZOS, shared target per batch)."""
    images = torch.as_tensor(images).float().cpu().clamp(0.0, 1.0)
    assert images.ndim == 4 and images.shape[-1] == 3
    heights = {int(image.shape[0]) for image in images}
    widths = {int(image.shape[1]) for image in images}
    assert len(heights) == 1 and len(widths) == 1
    target_h, target_w = _pi3_target_hw(heights.pop(), widths.pop())
    processed = []
    for image in images:
        image_u8 = (image.numpy() * 255.0).round().astype(np.uint8)
        resized_np = np.asarray(
            Image.fromarray(image_u8).resize((target_w, target_h), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        processed.append(torch.from_numpy(resized_np))
    return torch.stack(processed, dim=0)


@cache
def _load_pi3_model(variant: str, device: str):
    """Load the pinned Pi3 or Pi3X model once per process and device."""
    pi3_root = Path("Pi3")
    checkpoint_path, expected_sha256 = _CHECKPOINTS[variant]
    assert pi3_root.exists()
    assert checkpoint_path.exists()
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    assert checkpoint_sha256 == expected_sha256, (
        f"Incompatible {variant} checkpoint at {checkpoint_path}: expected "
        f"sha256 {expected_sha256}, got {checkpoint_sha256}."
    )
    if str(pi3_root) not in sys.path:
        sys.path.insert(0, str(pi3_root))

    from safetensors.torch import load_file

    state = load_file(checkpoint_path)
    if variant == "pi3":
        from pi3.models.pi3 import Pi3

        model = Pi3()
        model.load_state_dict(state, strict=True)
    else:
        from pi3.models.pi3x import Pi3X

        # Load the full checkpoint strictly, then drop the condition-injection
        # branches: that is the upstream no-condition inference path
        # (example_mm.py), and it keeps the weight loading verifiable.
        model = Pi3X()
        model.load_state_dict(state, strict=True)
        model.disable_multimodal()
    return model.to(device).eval(), checkpoint_path


def _autocast_ctx():
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _run_pi3_images(model, images: np.ndarray) -> dict[str, torch.Tensor]:
    """Run one image batch and return CPU depth and cameras at the model raster."""
    from pi3.utils.geometry import recover_intrinsic_from_rays_d, se3_inverse

    images_ff = _preprocess_images(images).to(next(model.parameters()).device)
    with torch.no_grad(), _autocast_ctx():
        result = model(images_ff.permute(0, 3, 1, 2).unsqueeze(0).contiguous())
    local_points = result["local_points"][0].float()
    assert local_points.shape == (*images_ff.shape[:3], 3)
    depth = local_points[..., 2]
    # The upstream intrinsics recovery (example_mm.py): least-squares focal
    # lengths from the predicted ray field, principal point at the center.
    rays_d = F.normalize(local_points, dim=-1)
    intrinsics = recover_intrinsic_from_rays_d(rays_d, force_center_principal_point=True)
    camera_poses_c2w = result["camera_poses"][0].float()
    assert camera_poses_c2w.shape == (images_ff.shape[0], 4, 4)
    extrinsics_w2c = se3_inverse(camera_poses_c2w)
    return {
        "depth": depth.detach().cpu().float(),
        "intrinsics": intrinsics.detach().cpu().float(),
        "extrinsics_w2c": extrinsics_w2c.detach().cpu().float(),
    }


def _load_model_handle(variant: str) -> FeedForwardModelHandle:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint_path = _load_pi3_model(variant, device)
    holder = {"model": model}

    def release():
        # Drop every reference so the multi-GB model actually leaves the GPU.
        _load_pi3_model.cache_clear()
        holder.clear()

    return FeedForwardModelHandle(
        run_images=lambda images: _run_pi3_images(holder["model"], images),
        metadata={
            "repo_commit": PI3_REPO_COMMIT,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": _CHECKPOINTS[variant][1],
        },
        release=release,
    )


PI3_SPEC = FeedForwardSpec(
    name="pi3",
    all_frames_impl="pi3_all_timesteps_v1",
    windowed_impl="pi3_windowed_overlap_v1",
    load_model=lambda: _load_model_handle("pi3"),
)

PI3X_SPEC = FeedForwardSpec(
    name="pi3x",
    all_frames_impl="pi3x_all_timesteps_v1",
    windowed_impl="pi3x_windowed_overlap_v1",
    load_model=lambda: _load_model_handle("pi3x"),
)
