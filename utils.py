"""General TAPVid-MV utilities."""

import random

import cv2
import numpy as np
import torch

def resolution_hw(image_hw: tuple[int, int], long_side: int, multiple: int = 8) -> tuple[int, int]:
    """Aspect-preserving pixel grid for one evaluation resolution.

    ``long_side`` is the user-facing resolution knob. The short side rounds to
    a multiple of 8 so strided backbones divide it; the residual aspect error
    is under 1%. Square stays square.
    """
    height, width = image_hw
    assert min(height, width) > 1 and long_side > 1
    source_long, source_short = max(height, width), min(height, width)
    target_short = max(multiple, int(round(long_side * source_short / source_long / multiple)) * multiple)
    target = (long_side, target_short) if height >= width else (target_short, long_side)
    return target


def endpoint_nearest_indices(source_size: int, target_size: int) -> np.ndarray:
    """Nearest source indices under the integer-center endpoint mapping.

    Used to resize depth and masks by exact gather: every output value is a
    genuine source sample, so no values are invented across depth edges.
    """
    assert source_size > 1 and target_size > 1
    return np.rint(np.linspace(0, source_size - 1, target_size)).astype(np.int64)


def endpoint_resize_image(image: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize an image on the pixel lattice the benchmark's cameras live on.

    Invariant: a feature at source pixel u lands at target pixel
    u * (target - 1) / (source - 1) -- exactly where the correspondingly
    scaled intrinsics and queries say it is (first and last pixels map to
    first and last). Stock resizers (PIL, cv2.resize, F.interpolate) align
    pixel *edges* instead, sliding content up to half a source pixel against
    the cameras, worst at the image borders. cv2.remap over linspace grids
    implements the lattice mapping exactly but never low-passes, so
    downscales first get the standard antialias prefilter (scikit-image's
    sigma) to avoid aliasing.
    """
    source_height, source_width = image.shape[:2]
    target_height, target_width = target_hw
    assert min(source_height, source_width, target_height, target_width) > 1
    map_x, map_y = np.meshgrid(
        np.linspace(0, source_width - 1, target_width, dtype=np.float32),
        np.linspace(0, source_height - 1, target_height, dtype=np.float32),
    )
    sigma_x = max(0.0, ((source_width - 1) / (target_width - 1) - 1.0) / 2.0)
    sigma_y = max(0.0, ((source_height - 1) / (target_height - 1) - 1.0) / 2.0)
    if sigma_x > 0.0 or sigma_y > 0.0:
        image = cv2.GaussianBlur(
            image, (0, 0), sigmaX=max(sigma_x, 1e-6), sigmaY=max(sigma_y, 1e-6)
        )
    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )


def fixed_input_hw(
        image_hw: tuple[int, int],
        landscape_hw: tuple[int, int],
) -> tuple[int, int]:
    """Orient a fixed landscape input without rotating, cropping, or padding.

    Portrait inputs transpose the requested shape; square inputs use its long
    side in both dimensions so they remain square.
    """
    image_h, image_w = image_hw
    target_h, target_w = landscape_hw
    assert min(image_h, image_w, target_h, target_w) > 1
    assert target_h <= target_w
    if target_h == target_w:
        return landscape_hw
    if image_h == image_w:
        return target_w, target_w
    return landscape_hw if image_h < image_w else landscape_hw[::-1]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for one sequence run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
