"""RGB-D reconstruction sources consumed by reconstruction-conditioned predictors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tapvidmv import dataloading

# Sources served through the shared feed-forward engine (feedforward.py).
FEEDFORWARD_SOURCE_NAMES = ("vggt", "pi3", "pi3x", "dust3r")
# Serving variants for the feed-forward sources: the whole sequence in one
# static-scene forward (windowed when long), the VGGT-Omega DROID pair-to-zero
# protocol, and one forward per timestep chained by adjacent-frame Sim(3).
FEEDFORWARD_VARIANT_SUFFIXES = (
    "_per_frame_anchored_to_t0",
    "_per_frame_anchored_lag5",
    "_per_frame_anchored_lag10",
    "_per_timestep_chained",
)

RECONSTRUCTION_SOURCES = (
    "gt",
    "vggt_omega",
    "vggt_omega_per_frame_anchored_to_t0",
    *FEEDFORWARD_SOURCE_NAMES,
    *(f"{name}{suffix}" for name in FEEDFORWARD_SOURCE_NAMES for suffix in FEEDFORWARD_VARIANT_SUFFIXES),
)

# Served VGGT-Omega variant per data source, selected by downstream tracking
# quality (tapip3d Q/N/W) in the 2026-08-15 variant sweep. The variant is part
# of the benchmark definition: methods consume it through the matching
# reconstruction__<model>__<source> predictor name.
SERVED_VGGT_OMEGA_SOURCE = {
    "droid": "vggt_omega_per_frame_anchored_to_t0",
    "perpetua": "vggt_omega",
    "harmony4d": "vggt_omega",
    "egoexo4d": "vggt_omega",
    "pace": "vggt_omega",
    "waymo": "vggt_omega",
    "hi4d": "vggt_omega",
    "hi4d_static": "vggt_omega",
}


@dataclass(frozen=True)
class ReconstructionSource:
    depths: np.ndarray
    intrinsics: np.ndarray
    extrinsics_w2c: np.ndarray
    query_depths: np.ndarray | None = None


def nearest_valid_depth(depth_frame: np.ndarray, py: int, px: int) -> float:
    """Depth for a query pixel: the spatially nearest valid sample.

    The pixel's own value when it is valid, otherwise the nearest valid
    sample in the same frame. The frame must hold at least one valid
    sample. The returned value is a plain depth scalar for the query
    pixel's ray.
    """
    value = float(depth_frame[py, px])
    if np.isfinite(value) and value > 0.0:
        return value
    valid = np.isfinite(depth_frame) & (depth_frame > 0.0)
    ys, xs = np.nonzero(valid)
    assert ys.size, "no valid depth sample in the query frame"
    nearest = np.argmin((ys - py) ** 2 + (xs - px) ** 2)
    return float(depth_frame[ys[nearest], xs[nearest]])


def _intrinsics_matrix(intrinsics: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]], dtype=np.float32
    )


def _gt_source(sequence: dataloading.SequenceData) -> ReconstructionSource:
    assert all(view.depth is not None for view in sequence.views)
    depths = np.stack([view.depth for view in sequence.views], axis=0).astype(np.float32, copy=False)
    intrinsics = np.stack(
        [
            np.repeat(_intrinsics_matrix(view.intrinsics)[None], sequence.num_frames, axis=0)
            for view in sequence.views
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    extrinsics = np.stack([view.extrinsics_w2c for view in sequence.views], axis=0).astype(np.float32, copy=False)
    return ReconstructionSource(depths=depths, intrinsics=intrinsics, extrinsics_w2c=extrinsics)


def load_reconstruction_source(
        source_name: str,
        sequence: dataloading.SequenceData,
        cache_root: Path,
) -> ReconstructionSource:
    assert source_name in RECONSTRUCTION_SOURCES
    if source_name == "gt":
        return _gt_source(sequence)
    if source_name == "vggt_omega":
        from tapvidmv.predictors.reconstruction_sources.vggt_omega import load_vggt_omega_source

        return load_vggt_omega_source(sequence, cache_root)
    if source_name == "vggt_omega_per_frame_anchored_to_t0":
        from tapvidmv.predictors.reconstruction_sources.vggt_omega import (
            load_vggt_omega_per_frame_anchored_to_t0_source,
        )

        return load_vggt_omega_per_frame_anchored_to_t0_source(sequence, cache_root)
    base_name, variant = _feedforward_base_and_variant(source_name)
    if base_name is not None:
        from tapvidmv.predictors.reconstruction_sources.feedforward import load_feedforward_source

        return load_feedforward_source(_feedforward_spec(base_name), sequence, cache_root, variant)
    raise AssertionError(source_name)


def _feedforward_base_and_variant(source_name: str) -> tuple[str | None, str]:
    """Split a feed-forward source name into (base spec name, serving variant)."""
    if source_name in FEEDFORWARD_SOURCE_NAMES:
        return source_name, "all_timesteps"
    for suffix in FEEDFORWARD_VARIANT_SUFFIXES:
        if source_name.endswith(suffix) and source_name[: -len(suffix)] in FEEDFORWARD_SOURCE_NAMES:
            return source_name[: -len(suffix)], suffix[1:]
    return None, "all_timesteps"


def _feedforward_spec(source_name: str):
    """The FeedForwardSpec registered under ``source_name``, imported lazily."""
    if source_name == "vggt":
        from tapvidmv.predictors.reconstruction_sources.vggt import VGGT_SPEC

        return VGGT_SPEC
    if source_name == "pi3":
        from tapvidmv.predictors.reconstruction_sources.pi3 import PI3_SPEC

        return PI3_SPEC
    if source_name == "pi3x":
        from tapvidmv.predictors.reconstruction_sources.pi3 import PI3X_SPEC

        return PI3X_SPEC
    if source_name == "dust3r":
        from tapvidmv.predictors.reconstruction_sources.dust3r import DUST3R_SPEC

        return DUST3R_SPEC
    raise AssertionError(source_name)


def load_cached_reconstruction_source(
        source_name: str,
        sequence: dataloading.SequenceData,
        cache_root: Path,
) -> ReconstructionSource | None:
    """Load a valid shared-reconstruction cache without running the model.

    Returns None when the cache is missing or stale. Only non-gt sources have
    a shared cache; the evaluator uses this to reuse the exact reconstruction
    a prediction consumed for its geometry diagnostics.
    """
    assert source_name in RECONSTRUCTION_SOURCES and source_name != "gt"
    if source_name.startswith("vggt_omega"):
        from tapvidmv.predictors.reconstruction_sources.vggt_omega import (
            load_cached_omega_variant_source,
        )

        return load_cached_omega_variant_source(source_name, sequence, cache_root)
    from tapvidmv.predictors.reconstruction_sources.feedforward import (
        load_cached_feedforward_source,
    )

    base_name, variant = _feedforward_base_and_variant(source_name)
    assert base_name is not None, source_name
    return load_cached_feedforward_source(_feedforward_spec(base_name), sequence, cache_root, variant)
