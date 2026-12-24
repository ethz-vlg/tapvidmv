"""Label-free, reconstruction-conditioned inference for the current LAPA.

The pinned official LAPA model uses weighted multi-view DLT: row ``m`` in
every input view must observe the same query ``m``. Benchmark trajectories are
labels and are never used here. Instead, each source-lifted query is projected
through the selected reconstruction into every configured LAPA input camera,
then those matched pixels are tracked with offline CoTracker3 in both temporal
directions. DINOv2 features are sampled at the resulting CoTracker positions.

The reconstruction also supplies calibrated cameras, query depth, robust scene
bounds, and per-view output visibility. Queries are batched at the checkpoint's
64-point training limit; automatic groups use the query camera and two
farthest-baseline companions, matching the official three-camera protocol.
The public ``SequenceData``/``Prediction`` contract is unchanged.

Pinned setup::

    git clone https://github.com/ostadabbas/Look-Around-and-Pay-Attention-LAPA- LAPA
    git -C LAPA checkout 30012d6b1be7d658abdfe945f716e7619aff0a12
    curl -L -o checkpoints/lapa/lapa_joint.pt \
      https://huggingface.co/bishoygaloaa/LAPA-Joint/resolve/0cce9285a629fb05a843edd690d38ca4107de177/lapa.pt

The checkpoint SHA-256 is
``57ee94f1e76811a2145d3a6c715419d3e2ce12151de744820e955acf27e1b76a``.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.predictors.reconstruction_sources import (
    RECONSTRUCTION_SOURCES,
    ReconstructionSource,
    load_reconstruction_source,
    nearest_valid_depth,
)

LAPA_COMMIT = "30012d6b1be7d658abdfe945f716e7619aff0a12"
LAPA_HF_CHECKPOINT_REVISION = "0cce9285a629fb05a843edd690d38ca4107de177"
LAPA_HF_CHECKPOINT = (
    "https://huggingface.co/bishoygaloaa/LAPA-Joint/resolve/"
    f"{LAPA_HF_CHECKPOINT_REVISION}/lapa.pt"
)
LAPA_CHECKPOINT = Path("checkpoints/lapa/lapa_joint.pt")
LAPA_CHECKPOINT_SHA256 = "57ee94f1e76811a2145d3a6c715419d3e2ce12151de744820e955acf27e1b76a"
# Same CoTracker pin as the monocular CoTracker wrappers.
COTRACKER_HUB_REPO = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
DEFAULT_MAX_QUERIES_PER_BATCH = 64
DEFAULT_INPUT_CAMERA_COUNT = 3
DEFAULT_AABB_PERCENTILES = (1.0, 99.0)
DEFAULT_AABB_PADDING = 0.05
DEFAULT_AABB_MAX_SAMPLES = 200_000
DEFAULT_AABB_MIN_HALF_EXTENT = 1e-3
DEFAULT_VISIBILITY_ABSOLUTE_TOLERANCE = 0.02
DEFAULT_VISIBILITY_RELATIVE_TOLERANCE = 0.03
DEFAULT_VISIBILITY_NEIGHBORHOOD_RADIUS = 1


def _resolve_lapa_root() -> Path:
    """Locate the pinned upstream LAPA checkout.

    Returns:
        Absolute path to the LAPA repository. Tries ``LAPA_ROOT``, then
        ``LAPA`` relative to the current working directory, then the
        workspace root that contains this package (``<workspace>/LAPA``).
    """
    candidates = []
    env_root = os.environ.get("LAPA_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path("LAPA"))
    # wrapper.py -> lapa -> tapvidmv_baselines -> tapvidmv -> <workspace>
    candidates.append(Path(__file__).resolve().parents[3] / "LAPA")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise AssertionError(
        "LAPA checkout not found. Set LAPA_ROOT to the official LAPA "
        f"repository path. Tried: {[str(c) for c in candidates]}"
    )


def _shim_broken_torchaudio() -> None:
    """Keep transformers importable next to a torchaudio it cannot load.

    transformers imports torchaudio whenever the package metadata exists;
    the audio helpers that would use it never run on the DINOv2 path. The
    shim carries a ModuleSpec because transformers probes it via
    ``importlib.util.find_spec``.
    """
    try:
        import torchaudio  # noqa: F401
    except Exception:
        shim = types.ModuleType("torchaudio")
        shim.__spec__ = importlib.machinery.ModuleSpec("torchaudio", loader=None)
        sys.modules["torchaudio"] = shim


class LapaReconstructionPredictor:
    """Run current LAPA with label-free matched CoTracker observations."""

    predictor_type = "lapa"

    def __init__(
            self,
            reconstruction_source: str = "gt",
            cache_root: Path | None = None,
            *,
            input_camera_ids: tuple[int, ...] | None = None,
            max_queries_per_batch: int = DEFAULT_MAX_QUERIES_PER_BATCH,
            aabb_percentiles: tuple[float, float] = DEFAULT_AABB_PERCENTILES,
            aabb_padding: float = DEFAULT_AABB_PADDING,
            aabb_max_samples: int = DEFAULT_AABB_MAX_SAMPLES,
            visibility_absolute_tolerance: float = DEFAULT_VISIBILITY_ABSOLUTE_TOLERANCE,
            visibility_relative_tolerance: float = DEFAULT_VISIBILITY_RELATIVE_TOLERANCE,
            visibility_neighborhood_radius: int = DEFAULT_VISIBILITY_NEIGHBORHOOD_RADIUS,
    ):
        """Configure LAPA with one geometry source; defer model loading."""
        assert reconstruction_source in RECONSTRUCTION_SOURCES
        assert cache_root is not None
        self.reconstruction_source = reconstruction_source
        self.cache_root = Path(cache_root)
        assert input_camera_ids is None or len(input_camera_ids) > 0
        assert len(set(input_camera_ids or ())) == len(input_camera_ids or ())
        assert 0 < max_queries_per_batch <= DEFAULT_MAX_QUERIES_PER_BATCH
        assert 0.0 <= aabb_percentiles[0] < aabb_percentiles[1] <= 100.0
        assert aabb_padding >= 0.0 and aabb_max_samples > 0
        assert visibility_absolute_tolerance >= 0.0
        assert visibility_relative_tolerance >= 0.0
        assert visibility_neighborhood_radius >= 0
        self.input_camera_ids = input_camera_ids
        self.max_queries_per_batch = int(max_queries_per_batch)
        self.aabb_percentiles = tuple(float(x) for x in aabb_percentiles)
        self.aabb_padding = float(aabb_padding)
        self.aabb_max_samples = int(aabb_max_samples)
        self.visibility_absolute_tolerance = float(visibility_absolute_tolerance)
        self.visibility_relative_tolerance = float(visibility_relative_tolerance)
        self.visibility_neighborhood_radius = int(visibility_neighborhood_radius)
        self.requires_depth = reconstruction_source == "gt"
        self.name = (
            f"reconstruction__{self.predictor_type}"
            if reconstruction_source == "gt"
            else f"reconstruction__{self.predictor_type}__{reconstruction_source}"
        )
        self.repo_path = _resolve_lapa_root()
        checkpoint_candidates = [
            LAPA_CHECKPOINT,
            Path(__file__).resolve().parents[3] / LAPA_CHECKPOINT,
        ]
        checkpoint_path = next((path for path in checkpoint_candidates if path.exists()), None)
        assert checkpoint_path is not None, (
            "LAPA checkpoint not found. Download it first: "
            f"{LAPA_HF_CHECKPOINT} -> {LAPA_CHECKPOINT}. "
            f"Tried: {[str(path) for path in checkpoint_candidates]}"
        )
        self.checkpoint_path = checkpoint_path.resolve()
        checkpoint_sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        assert checkpoint_sha256 == LAPA_CHECKPOINT_SHA256, (
            f"Incompatible LAPA checkpoint at {self.checkpoint_path}: expected "
            f"sha256 {LAPA_CHECKPOINT_SHA256}, got {checkpoint_sha256}. Download "
            f"the immutable current checkpoint from {LAPA_HF_CHECKPOINT}."
        )
        self._model = None
        self._dino = None
        self._cotracker = None
        self._build_w2c_normalized = None
        self._last_diagnostics: dict = {}

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        config = {
            "predictor_type": self.predictor_type,
            "predictor_name": self.name,
            "reconstruction_source": self.reconstruction_source,
            "cache_root": str(self.cache_root),
            "repo": str(self.repo_path),
            "repo_commit": LAPA_COMMIT,
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_url": LAPA_HF_CHECKPOINT,
            "checkpoint_huggingface_revision": LAPA_HF_CHECKPOINT_REVISION,
            "checkpoint_sha256": LAPA_CHECKPOINT_SHA256,
            "checkpoint_variant": (
                "LAPA-Joint (TAPVid-3D-MC + PointOdyssey-MC), the broadest "
                "released training coverage; upstream names no per-dataset rule"
            ),
            "observation_source": "reconstruction_projected_queries_then_cotracker",
            "cross_view_correspondence_source": (
                "source-lifted query projected with reconstruction cameras; no labels"
            ),
            "query_batch_budget": self.max_queries_per_batch,
            "cotracker": {
                "repository_revision": COTRACKER_HUB_REPO,
                "mode": "offline",
                "backward_tracking": True,
                "visibility_threshold": 0.5,
            },
            "lapa_input_camera_policy": (
                f"explicit {list(self.input_camera_ids)}" if self.input_camera_ids is not None
                else (
                    "query/source camera plus farthest-baseline companions; "
                    f"{DEFAULT_INPUT_CAMERA_COUNT} total, matching official evaluation"
                )
            ),
            "features": (
                "upstream DINOv2FeatureExtractor: facebook/dinov2-base patch "
                "tokens at 518x518, nearest patch at each observation, "
                "sampled at the tracker's own positions"
            ),
            "queries": (
                "each 2D query unprojected through the source depth at its "
                "pixel and the source camera at its query frame; a depth "
                "hole takes the query frame's nearest valid sample (the "
                "shared nearest_valid_depth rule)"
            ),
            "scene_aabb": {
                "method": "reconstruction_depth_robust_percentiles",
                "percentiles": list(self.aabb_percentiles),
                "padding_fraction": self.aabb_padding,
                "maximum_geometry_samples": self.aabb_max_samples,
                "minimum_half_extent": DEFAULT_AABB_MIN_HALF_EXTENT,
                "always_expand_to_queries": True,
            },
            "cameras": (
                "the reconstruction source's per-frame intrinsics/extrinsics "
                "feed the model (calibrated-rig method); on static rigs this "
                "equals upstream's static per-view cameras; inputs, not "
                "estimates"
            ),
            "tracking": (
                "one forward and one backward sweep of the per-frame model "
                "call with query momentum 0.8; each query activates at its "
                "query frame; frames before the query time come from the "
                "backward sweep; each input camera supplies the matched "
                "CoTracker observation for every query while every output "
                "camera receives projections"
            ),
            "visibility": {
                "method": "per_view_reconstruction_depth_test",
                "condition": "predicted_depth <= reconstructed_depth + tolerance",
                "absolute_tolerance": self.visibility_absolute_tolerance,
                "relative_tolerance": self.visibility_relative_tolerance,
                "neighborhood_radius": self.visibility_neighborhood_radius,
                "unknown_perview_boolean": False,
                "all_unknown_global_fallback": "raw_lapa_logit_gt_0",
            },
            "world_frame": (
                "the reconstruction source's camera frame (queries and "
                "cameras are source-lifted); the vggt_omega arm saves the "
                "source extrinsics to define it"
            ),
        }
        if self._last_diagnostics:
            config["resolved_sequence"] = self._last_diagnostics
        return config

    def _load_models(self):
        """Import the pinned checkout, load LAPA, DINOv2, and CoTracker3."""
        if self._model is not None:
            return
        assert torch.cuda.is_available()
        repo = str(self.repo_path)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        _shim_broken_torchaudio()
        from lapa.features.precompute import DINOv2FeatureExtractor
        from lapa.models.lapa import LAPA, build_w2c_normalized

        self._build_w2c_normalized = build_w2c_normalized
        model = LAPA()
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        self._model = model.cuda().eval()
        self._dino = DINOv2FeatureExtractor(torch.device("cuda"))
        self._cotracker = torch.hub.load(COTRACKER_HUB_REPO, "cotracker3_offline").cuda().eval()

    @classmethod
    def _lift_queries_to_world(
            cls,
            source: ReconstructionSource,
            sequence: dataloading.SequenceData,
            diagnostics: dict | None = None,
    ) -> np.ndarray:
        """Unproject each 2D query through source depth and camera.

        A query pixel in a depth hole takes the query frame's nearest
        valid sample, the shared ``nearest_valid_depth`` rule. Only the
        depth scalar is borrowed; the unprojection stays at the query
        pixel's ray and the query frame's camera.
        """
        depths = source.query_depths if source.query_depths is not None else source.depths
        height, width = depths.shape[2:]
        points = np.zeros((sequence.num_tracks, 3), dtype=np.float64)
        fallback_count = 0
        for track_id, (x, y, t_float, v_float) in enumerate(sequence.queries_xytv):
            t = int(round(float(t_float)))
            v = int(round(float(v_float)))
            px, py = dataloading.pixel_center_index(float(x), float(y), height=height, width=width)
            depth_frame = np.asarray(depths[v, t])
            direct_depth = float(depth_frame[py, px])
            if not np.isfinite(direct_depth) or direct_depth <= 0.0:
                fallback_count += 1
            depth = nearest_valid_depth(depth_frame, py, px)
            pixel_h = np.array([float(x), float(y), 1.0], dtype=np.float64)
            point_cam = np.linalg.inv(source.intrinsics[v, t].astype(np.float64)) @ pixel_h * depth
            c2w = np.linalg.inv(source.extrinsics_w2c[v, t].astype(np.float64))
            points[track_id] = (c2w @ np.append(point_cam, 1.0))[:3]
        if diagnostics is not None:
            diagnostics["nearest_valid_depth_query_fallbacks"] = fallback_count
        return points.astype(np.float32)

    @staticmethod
    def _scene_aabb(
            reconstruction_world: np.ndarray,
            query_world: np.ndarray,
            percentiles: tuple[float, float] = DEFAULT_AABB_PERCENTILES,
            padding: float = DEFAULT_AABB_PADDING,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Robust reconstruction bounds, expanded to contain every query."""
        assert reconstruction_world.ndim == 2 and reconstruction_world.shape[1] == 3
        assert query_world.ndim == 2 and query_world.shape[1] == 3
        valid = np.isfinite(reconstruction_world).all(axis=1)
        geometry = reconstruction_world[valid].astype(np.float64, copy=False)
        assert geometry.size, "no finite reconstruction geometry for LAPA scene AABB"
        lo = np.percentile(geometry, percentiles[0], axis=0)
        hi = np.percentile(geometry, percentiles[1], axis=0)
        span = np.maximum(hi - lo, 2.0 * DEFAULT_AABB_MIN_HALF_EXTENT)
        lo -= padding * span
        hi += padding * span
        lo = np.minimum(lo, query_world.min(axis=0).astype(np.float64))
        hi = np.maximum(hi, query_world.max(axis=0).astype(np.float64))
        center = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), DEFAULT_AABB_MIN_HALF_EXTENT)
        geometry_inside = np.all(np.abs((geometry - center) / half) <= 1.0 + 1e-6, axis=1)
        query_inside = np.all(
            np.abs((query_world.astype(np.float64) - center) / half) <= 1.0 + 1e-6,
            axis=1,
        )
        stats = {
            "method": "reconstruction_depth_robust_percentiles",
            "percentiles": list(percentiles),
            "padding_fraction": float(padding),
            "center": center.tolist(),
            "half_extents": half.tolist(),
            "sampled_geometry_inside_fraction": float(geometry_inside.mean()),
            "queries_inside_fraction": float(query_inside.mean()),
        }
        return center.astype(np.float32), half.astype(np.float32), stats

    @staticmethod
    def _sample_reconstruction_world(
            source: ReconstructionSource,
            input_camera_ids: list[int],
            max_samples: int,
    ) -> tuple[np.ndarray, dict]:
        """Deterministically subsample valid source depth and unproject it."""
        _num_views, num_frames, height, width = source.depths.shape
        total_pixels = len(input_camera_ids) * num_frames * height * width
        spatial_stride = max(1, int(math.ceil(math.sqrt(total_pixels / max_samples))))
        ys = np.arange(spatial_stride // 2, height, spatial_stride, dtype=np.int64)
        xs = np.arange(spatial_stride // 2, width, spatial_stride, dtype=np.int64)
        if ys.size == 0:
            ys = np.array([height // 2], dtype=np.int64)
        if xs.size == 0:
            xs = np.array([width // 2], dtype=np.int64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sampled_world = []
        valid_depth_total = 0
        sampled_valid_depth = 0
        for view_id in input_camera_ids:
            for frame in range(num_frames):
                depth_frame = np.asarray(source.depths[view_id, frame])
                valid_depth_total += int(np.count_nonzero(np.isfinite(depth_frame) & (depth_frame > 0.0)))
                sampled_depth = depth_frame[yy, xx]
                valid = np.isfinite(sampled_depth) & (sampled_depth > 0.0)
                sampled_valid_depth += int(valid.sum())
                if not valid.any():
                    continue
                uv1 = np.stack(
                    [xx[valid].astype(np.float64), yy[valid].astype(np.float64), np.ones(valid.sum())],
                    axis=0,
                )
                rays = np.linalg.inv(source.intrinsics[view_id, frame].astype(np.float64)) @ uv1
                points_cam = rays * sampled_depth[valid].astype(np.float64)[None]
                c2w = np.linalg.inv(source.extrinsics_w2c[view_id, frame].astype(np.float64))
                points_world = (c2w[:3, :3] @ points_cam + c2w[:3, 3:4]).T
                sampled_world.append(points_world)
        assert sampled_world, "no valid reconstruction depth in configured LAPA input cameras"
        geometry = np.concatenate(sampled_world, axis=0)
        if len(geometry) > max_samples:
            selected = np.linspace(0, len(geometry) - 1, max_samples, dtype=np.int64)
            geometry = geometry[selected]
        stats = {
            "valid_depth_pixels": valid_depth_total,
            "sampled_valid_depth_pixels_before_cap": sampled_valid_depth,
            "sampled_geometry_points": int(len(geometry)),
            "sampled_valid_geometry_fraction": (
                float(len(geometry) / valid_depth_total) if valid_depth_total else 0.0
            ),
            "spatial_stride": spatial_stride,
        }
        return geometry.astype(np.float32), stats

    @staticmethod
    def _camera_center(extrinsics_w2c: np.ndarray) -> np.ndarray:
        """Return one camera center in the reconstruction world frame."""
        w2c = np.asarray(extrinsics_w2c, dtype=np.float64)
        return -w2c[:3, :3].T @ w2c[:3, 3]

    @classmethod
    def _automatic_input_camera_ids(
            cls,
            source: ReconstructionSource,
            query_view: int,
            query_time: int,
            camera_count: int = DEFAULT_INPUT_CAMERA_COUNT,
    ) -> list[int]:
        """Select the query camera and farthest-baseline companions.

        This mirrors upstream's reference-camera protocol while supporting
        per-frame reconstruction cameras. Camera ID breaks equal-distance ties.
        """
        num_views = source.extrinsics_w2c.shape[0]
        assert 0 <= query_view < num_views
        reference_center = cls._camera_center(
            source.extrinsics_w2c[query_view, query_time]
        )
        companions = []
        for view_id in range(num_views):
            if view_id == query_view:
                continue
            center = cls._camera_center(source.extrinsics_w2c[view_id, query_time])
            baseline = float(np.linalg.norm(center - reference_center))
            companions.append((-baseline, view_id))
        companions.sort()
        selected = [query_view] + [
            view_id for _negative_baseline, view_id in companions[:camera_count - 1]
        ]
        return selected

    def _project_query_observations(
            self,
            source: ReconstructionSource,
            query_world: np.ndarray,
            query_views: np.ndarray,
            query_pixels: np.ndarray,
            view_id: int,
            query_time: int,
            image_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project matched query seeds into one camera without label tracks.

        Reconstruction depth rejects projections hidden behind another surface.
        Invalid seeds are clipped to a finite location only so CoTracker and the
        volume encoder remain numerically safe; their validity mask stays false.
        The supplied observation is exact and known-valid in its source view.
        """
        width, height = image_size
        w2c = source.extrinsics_w2c[view_id, query_time].astype(np.float64)
        intrinsics = source.intrinsics[view_id, query_time].astype(np.float64)
        world_h = np.concatenate([
            query_world.astype(np.float64),
            np.ones((len(query_world), 1), dtype=np.float64),
        ], axis=1)
        camera = (w2c @ world_h.T).T[:, :3]
        depth = camera[:, 2]
        projected = (intrinsics @ camera.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            seeds = projected[:, :2] / projected[:, 2:3]
        valid = (
            np.isfinite(seeds).all(axis=1)
            & np.isfinite(depth)
            & (depth > 0.0)
            & (seeds[:, 0] >= -0.5)
            & (seeds[:, 0] < width - 0.5)
            & (seeds[:, 1] >= -0.5)
            & (seeds[:, 1] < height - 0.5)
        )

        depth_frame = np.asarray(source.depths[view_id, query_time], dtype=np.float64)
        radius = self.visibility_neighborhood_radius
        for query_id in np.flatnonzero(valid):
            px = int(np.clip(round(float(seeds[query_id, 0])), 0, width - 1))
            py = int(np.clip(round(float(seeds[query_id, 1])), 0, height - 1))
            y_lo, y_hi = max(0, py - radius), min(height, py + radius + 1)
            x_lo, x_hi = max(0, px - radius), min(width, px + radius + 1)
            support = depth_frame[y_lo:y_hi, x_lo:x_hi]
            support = support[np.isfinite(support) & (support > 0.0)]
            if not support.size:
                valid[query_id] = False
                continue
            tolerance = (
                self.visibility_absolute_tolerance
                + self.visibility_relative_tolerance * support
            )
            valid[query_id] = bool(np.any(depth[query_id] <= support + tolerance))

        source_rows = query_views == view_id
        seeds[source_rows] = query_pixels[source_rows]
        valid[source_rows] = True
        seeds = np.nan_to_num(
            seeds, nan=0.5 * (width - 1), posinf=width - 1.0, neginf=0.0,
        )
        seeds[:, 0] = np.clip(seeds[:, 0], 0.0, width - 1.0)
        seeds[:, 1] = np.clip(seeds[:, 1], 0.0, height - 1.0)
        return seeds.astype(np.float32), valid

    @staticmethod
    def _query_time_batches(track_ids: np.ndarray, budget: int) -> list[np.ndarray]:
        """Preserve query identity while respecting the training point budget."""
        assert budget > 0
        return [
            np.asarray(track_ids[start:start + budget], dtype=np.int64)
            for start in range(0, len(track_ids), budget)
        ]

    def _cotracker_cache_path(
            self,
            sequence: dataloading.SequenceData,
            view_id: int,
            query_time: int,
            image_size: tuple[int, int],
            seeds: np.ndarray,
    ) -> Path:
        """Content-address one deterministic matched-observation request."""
        descriptor = {
            "sequence": str(sequence.root.resolve()),
            "view_id": int(view_id),
            "query_time": int(query_time),
            "cotracker_revision": COTRACKER_HUB_REPO,
            "image_size": list(image_size),
            "observation_source": "reconstruction_projected_queries",
            "backward_tracking": True,
            "seeds": np.asarray(seeds, dtype=np.float32).round(5).tolist(),
        }
        digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_root / "lapa_cotracker_correspondences" / f"{digest}.npz"

    def _track_observations(
            self,
            sequence: dataloading.SequenceData,
            view_id: int,
            query_time: int,
            seeds: np.ndarray,
            device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Track one matched query set, reusing a persistent cache."""
        height, width = sequence.views[view_id].image_hw
        cache_path = self._cotracker_cache_path(
            sequence, view_id, query_time, (width, height), seeds,
        )
        if cache_path.exists():
            with np.load(cache_path) as cached:
                tracks = np.asarray(cached["tracks"], dtype=np.float32)
                visibility = np.asarray(cached["visibility"], dtype=bool)
            expected_tracks = (sequence.num_frames, len(seeds), 2)
            if tracks.shape == expected_tracks and visibility.shape == expected_tracks[:2]:
                return tracks, visibility, True

        view = sequence.views[view_id]
        video = torch.from_numpy(view.images).permute(0, 3, 1, 2).float()[None].to(device)
        queries = torch.empty(1, len(seeds), 3, device=device)
        queries[0, :, 0] = float(query_time)
        queries[0, :, 1:] = torch.from_numpy(seeds).to(device)
        pred_tracks, pred_visibility = self._cotracker(
            video, queries=queries, backward_tracking=True,
        )
        tracks = pred_tracks[0].detach().cpu().numpy().astype(np.float32)
        visibility = pred_visibility[0].detach().cpu().numpy()
        if visibility.dtype != np.bool_:
            visibility = visibility > 0.5
        visibility = visibility.astype(bool, copy=False)
        assert tracks.shape == (sequence.num_frames, len(seeds), 2)
        assert visibility.shape == tracks.shape[:2]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # The GT-source and served-source runs of one scene share this cache;
        # publish it atomically so a concurrent reader never sees a partial file.
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        with open(tmp_path, "wb") as handle:
            np.savez_compressed(handle, tracks=tracks, visibility=visibility)
        os.replace(tmp_path, cache_path)
        del video, queries, pred_tracks, pred_visibility
        torch.cuda.empty_cache()
        return tracks, visibility, False

    @staticmethod
    def _valid_observation_rows(
            tracks: np.ndarray,
            visibility: np.ndarray,
            image_size: tuple[int, int],
    ) -> np.ndarray:
        """CoTracker validity used identically for positions and DINO rows."""
        width, height = image_size
        return (
            np.isfinite(tracks).all(axis=-1)
            & visibility.astype(bool)
            & (tracks[..., 0] >= -0.5)
            & (tracks[..., 0] < width - 0.5)
            & (tracks[..., 1] >= -0.5)
            & (tracks[..., 1] < height - 0.5)
        )

    @staticmethod
    def _project_world_tracks(
            source: ReconstructionSource,
            tracks_world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project world tracks through every output camera."""
        num_frames, num_tracks, _ = tracks_world.shape
        num_views = source.depths.shape[0]
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        for view_id in range(num_views):
            rot = source.extrinsics_w2c[view_id, :, :3, :3]
            trans = source.extrinsics_w2c[view_id, :, :3, 3]
            cam = np.einsum("tij,tnj->tni", rot, tracks_world) + trans[:, None, :]
            tracks_cam[:, :, view_id] = cam
            intrinsics = source.intrinsics[view_id]
            z = cam[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(
                    z > 0.0,
                    intrinsics[:, None, 0, 0] * cam[..., 0] / z + intrinsics[:, None, 0, 2],
                    np.nan,
                )
                y = np.where(
                    z > 0.0,
                    intrinsics[:, None, 1, 1] * cam[..., 1] / z + intrinsics[:, None, 1, 2],
                    np.nan,
                )
            tracks_xy[:, :, view_id] = np.stack([x, y], axis=-1)
        return tracks_cam, tracks_xy

    def _geometric_visibility(
            self,
            source: ReconstructionSource,
            tracks_cam: np.ndarray,
            tracks_xy: np.ndarray,
            raw_vis_logits: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Depth-test predictions in each output view, retaining unknown internally."""
        num_frames, num_tracks, num_views, _ = tracks_cam.shape
        height, width = source.depths.shape[2:]
        visibility = np.zeros((num_frames, num_tracks, num_views), dtype=bool)
        known = np.zeros_like(visibility)
        invalid_depth_count = 0
        boundary_neighborhood_count = 0
        radius = self.visibility_neighborhood_radius
        for view_id in range(num_views):
            for frame in range(num_frames):
                depth_frame = np.asarray(source.depths[view_id, frame], dtype=np.float64)
                for track_id in range(num_tracks):
                    predicted_depth = float(tracks_cam[frame, track_id, view_id, 2])
                    x, y = tracks_xy[frame, track_id, view_id]
                    if (
                        not np.isfinite(predicted_depth) or predicted_depth <= 0.0
                        or not np.isfinite(x) or not np.isfinite(y)
                        or x < -0.5 or x >= width - 0.5 or y < -0.5 or y >= height - 0.5
                    ):
                        known[frame, track_id, view_id] = True
                        continue

                    x0 = int(np.floor(x))
                    y0 = int(np.floor(y))
                    x1 = min(max(x0 + 1, 0), width - 1)
                    y1 = min(max(y0 + 1, 0), height - 1)
                    x0 = min(max(x0, 0), width - 1)
                    y0 = min(max(y0, 0), height - 1)
                    support = np.array([
                        depth_frame[y0, x0], depth_frame[y0, x1],
                        depth_frame[y1, x0], depth_frame[y1, x1],
                    ])
                    support_valid = np.isfinite(support) & (support > 0.0)
                    candidate_depths: list[float] = []
                    if support_valid.all():
                        dx = float(np.clip(x - x0, 0.0, 1.0))
                        dy = float(np.clip(y - y0, 0.0, 1.0))
                        bilinear = (
                            support[0] * (1.0 - dx) * (1.0 - dy)
                            + support[1] * dx * (1.0 - dy)
                            + support[2] * (1.0 - dx) * dy
                            + support[3] * dx * dy
                        )
                        candidate_depths.append(float(bilinear))

                    px = int(np.clip(round(float(x)), 0, width - 1))
                    py = int(np.clip(round(float(y)), 0, height - 1))
                    y_lo, y_hi = max(0, py - radius), min(height, py + radius + 1)
                    x_lo, x_hi = max(0, px - radius), min(width, px + radius + 1)
                    neighborhood = depth_frame[y_lo:y_hi, x_lo:x_hi]
                    neighborhood = neighborhood[np.isfinite(neighborhood) & (neighborhood > 0.0)]
                    if neighborhood.size:
                        discontinuity = (
                            float(neighborhood.max() - neighborhood.min())
                            > self.visibility_absolute_tolerance
                            + self.visibility_relative_tolerance * float(np.median(neighborhood))
                        )
                        if discontinuity or not candidate_depths:
                            candidate_depths.extend(float(value) for value in neighborhood)
                            boundary_neighborhood_count += 1
                    if not candidate_depths:
                        invalid_depth_count += 1
                        continue

                    known[frame, track_id, view_id] = True
                    for reconstructed_depth in candidate_depths:
                        tolerance = (
                            self.visibility_absolute_tolerance
                            + self.visibility_relative_tolerance * reconstructed_depth
                        )
                        if predicted_depth <= reconstructed_depth + tolerance:
                            visibility[frame, track_id, view_id] = True
                            break

        geometric_global = visibility.any(axis=2)
        all_unknown = ~known.any(axis=2)
        raw_visibility = raw_vis_logits > 0.0
        visibility_global = geometric_global.copy()
        visibility_global[all_unknown] = raw_visibility[all_unknown]
        comparable = ~all_unknown
        agreement = (
            float(np.mean(geometric_global[comparable] == raw_visibility[comparable]))
            if comparable.any() else None
        )
        stats = {
            "absolute_tolerance": self.visibility_absolute_tolerance,
            "relative_tolerance": self.visibility_relative_tolerance,
            "neighborhood_radius": radius,
            "invalid_depth_unknown_perview_count": invalid_depth_count,
            "depth_boundary_neighborhood_count": boundary_neighborhood_count,
            "all_unknown_global_fallback_count": int(all_unknown.sum()),
            "geometric_raw_lapa_agreement_fraction": agreement,
        }
        return visibility, visibility_global, stats

    def _run_sweep(
            self,
            frame_order: list[int],
            query_t: np.ndarray,
            q0_norm: torch.Tensor,
            view_pts: list[list[torch.Tensor] | torch.Tensor],
            view_feats: list[list[torch.Tensor] | torch.Tensor],
            view_valid: list[list[torch.Tensor] | torch.Tensor],
            view_k: list[torch.Tensor],
            view_w2c_norm: list[torch.Tensor],
            image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One directional pass: activate queries at their frame, carry momentum.

        Per-view positions, features, and masks preserve the same M query rows;
        camera tensors have shapes ``(T, 3, 3)`` and ``(T, 4, 4)``.
        Returns ``(points_norm, vis_logits)`` of shape ``(T, M, 3)`` / ``(T, M)``,
        NaN where a query is not yet active in this direction.
        """
        num_frames = len(frame_order)
        num_tracks = q0_norm.shape[0]
        device = q0_norm.device
        state = torch.full((num_tracks, 3), float("nan"), device=device)
        points_out = torch.full((num_frames, num_tracks, 3), float("nan"), device=device)
        vis_out = torch.full((num_frames, num_tracks), float("nan"), device=device)
        activation = torch.from_numpy(query_t).to(device)
        momentum = self._model.query_momentum
        for frame in frame_order:
            starting = activation == frame
            if starting.any():
                state[starting] = q0_norm[starting]
            active = torch.isfinite(state).all(dim=-1)
            if not active.any():
                continue
            out = self._model.forward_frame(
                [pts[frame][active] for pts in view_pts],
                [feats[frame][active] for feats in view_feats],
                [k[frame] for k in view_k],
                [w2c[frame] for w2c in view_w2c_norm],
                state[active],
                image_size,
                view_valid=[valid[frame][active] for valid in view_valid],
            )
            points_out[frame, active] = out["points_3d"]
            vis_out[frame, active] = out["vis_logit"]
            # Upstream momentum update, eq. 14 (LAPA/lapa/models/lapa.py:520-525).
            state[active] = momentum * state[active] + (1.0 - momentum) * out["points_3d"]
        return points_out, vis_out

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Track all queries in one world frame shared by every view."""
        self._load_models()
        device = next(self._model.parameters()).device
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        height, width = sequence.views[0].image_hw
        for view in sequence.views:
            assert view.image_hw == (height, width)
            assert view.images.dtype == np.uint8
        image_size = (width, height)

        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        assert source.depths.shape == (num_views, num_frames, height, width)
        assert source.intrinsics.shape == (num_views, num_frames, 3, 3)
        assert source.extrinsics_w2c.shape == (num_views, num_frames, 4, 4)

        queries = sequence.queries_xytv
        query_t = np.rint(queries[:, 2]).astype(np.int64)
        query_v = np.rint(queries[:, 3]).astype(np.int64)
        assert np.all((query_t >= 0) & (query_t < num_frames))
        assert np.all((query_v >= 0) & (query_v < num_views))
        explicit_input_view_ids = None
        if self.input_camera_ids is not None:
            explicit_input_view_ids = [int(view_id) for view_id in self.input_camera_ids]
            assert explicit_input_view_ids
            assert all(0 <= view_id < num_views for view_id in explicit_input_view_ids)

        group_specs: list[dict] = []
        if explicit_input_view_ids is not None:
            for group_time in sorted(np.unique(query_t).tolist()):
                group_specs.append({
                    "query_time": int(group_time),
                    "query_view": None,
                    "track_ids": np.flatnonzero(query_t == group_time),
                    "input_view_ids": explicit_input_view_ids,
                })
        else:
            group_keys = sorted(set(zip(query_t.tolist(), query_v.tolist())))
            for group_time, query_view in group_keys:
                group_specs.append({
                    "query_time": int(group_time),
                    "query_view": int(query_view),
                    "track_ids": np.flatnonzero(
                        (query_t == group_time) & (query_v == query_view)
                    ),
                    "input_view_ids": self._automatic_input_camera_ids(
                        source, int(query_view), int(group_time),
                    ),
                })
        geometry_input_view_ids = sorted({
            view_id
            for group in group_specs
            for view_id in group["input_view_ids"]
        })
        output_view_ids = list(range(num_views))

        diagnostics: dict = {
            "sequence": str(sequence.root),
            "observation_source": "reconstruction_projected_queries_then_cotracker",
            "cross_view_correspondences_are_label_free": True,
            "query_batch_budget": self.max_queries_per_batch,
            "lapa_input_camera_policy": (
                "explicit_fixed" if explicit_input_view_ids is not None
                else "query_camera_plus_farthest_baseline_companions"
            ),
            "lapa_input_camera_ids": geometry_input_view_ids,
            "output_camera_ids": output_view_ids,
            "checkpoint_training_camera_count": DEFAULT_INPUT_CAMERA_COUNT,
            "camera_count_matches_checkpoint_training": all(
                len(group["input_view_ids"]) == DEFAULT_INPUT_CAMERA_COUNT
                for group in group_specs
            ),
        }
        query_world = self._lift_queries_to_world(source, sequence, diagnostics)
        geometry_world, geometry_stats = self._sample_reconstruction_world(
            source, geometry_input_view_ids, self.aabb_max_samples,
        )
        center, half, aabb_stats = self._scene_aabb(
            geometry_world, query_world, self.aabb_percentiles, self.aabb_padding,
        )
        volume_size = int(getattr(self._model, "volume_size", 16))
        aabb_stats.update(geometry_stats)
        aabb_stats["physical_voxel_size"] = (2.0 * half / max(volume_size - 1, 1)).tolist()
        diagnostics["aabb"] = aabb_stats

        center_t = torch.from_numpy(center).to(device)
        half_t = torch.from_numpy(half).to(device)
        build_w2c_normalized = self._build_w2c_normalized
        view_k_by_id = {
            view_id: torch.from_numpy(source.intrinsics[view_id]).float().to(device)
            for view_id in geometry_input_view_ids
        }
        view_w2c_norm_by_id = {}
        for view_id in geometry_input_view_ids:
            w2c = torch.from_numpy(source.extrinsics_w2c[view_id]).float().to(device)
            view_w2c_norm_by_id[view_id] = torch.stack([
                build_w2c_normalized(w2c[frame], center_t, half_t)
                for frame in range(num_frames)
            ])

        # DINO patch tokens are image-only and therefore shared by every query-time group.
        patch_tokens = {
            view_id: self._dino.extract_video_features(sequence.views[view_id].images)
            for view_id in geometry_input_view_ids
        }
        points_norm = torch.full((num_frames, num_tracks, 3), float("nan"), device=device)
        vis_logits_t = torch.full((num_frames, num_tracks), float("nan"), device=device)
        observation_count_rows: list[dict] = []
        group_rows: list[dict] = []
        cache_hits = 0
        cache_misses = 0
        budget = self.max_queries_per_batch
        with torch.no_grad():
            for group in group_specs:
                group_time = int(group["query_time"])
                group_track_ids = group["track_ids"]
                input_view_ids = group["input_view_ids"]
                batches = self._query_time_batches(group_track_ids, budget)
                group_rows.append({
                    "query_time": group_time,
                    "query_view": group["query_view"],
                    "lapa_input_camera_ids": input_view_ids,
                    "query_count": int(len(group_track_ids)),
                    "batch_count": len(batches),
                    "batch_track_ids": [batch.tolist() for batch in batches],
                })
                for batch_id, batch_track_ids in enumerate(batches):
                    view_pts: list[list[torch.Tensor]] = []
                    view_feats: list[list[torch.Tensor]] = []
                    view_valid: list[list[torch.Tensor]] = []
                    initial_valid_per_view: list[np.ndarray] = []
                    for view_id in input_view_ids:
                        seeds, initial_valid = self._project_query_observations(
                            source,
                            query_world[batch_track_ids],
                            query_v[batch_track_ids],
                            queries[batch_track_ids, :2],
                            view_id,
                            group_time,
                            image_size,
                        )
                        tracks, cotracker_visibility, cache_hit = self._track_observations(
                            sequence, view_id, group_time, seeds, device,
                        )
                        cache_hits += int(cache_hit)
                        cache_misses += int(not cache_hit)
                        tracks[group_time] = seeds
                        cotracker_visibility[group_time] |= initial_valid
                        valid_rows = self._valid_observation_rows(
                            tracks, cotracker_visibility, image_size,
                        ) & initial_valid[None, :]
                        safe_tracks = np.nan_to_num(
                            tracks, nan=0.0, posinf=0.0, neginf=0.0,
                        )
                        safe_tracks[..., 0] = np.clip(safe_tracks[..., 0], 0.0, width - 1.0)
                        safe_tracks[..., 1] = np.clip(safe_tracks[..., 1], 0.0, height - 1.0)
                        features = self._dino.sample_at_points(
                            patch_tokens[view_id], safe_tracks, image_size,
                        )
                        features = np.asarray(features)
                        features[~valid_rows] = 0
                        positions_per_frame: list[torch.Tensor] = []
                        features_per_frame: list[torch.Tensor] = []
                        valid_per_frame: list[torch.Tensor] = []
                        for frame in range(num_frames):
                            valid_count = int(valid_rows[frame].sum())
                            observation_count_rows.append({
                                "query_time": group_time,
                                "batch": batch_id,
                                "view": view_id,
                                "frame": frame,
                                "before": int(len(batch_track_ids)),
                                "after": valid_count,
                            })
                            positions_per_frame.append(
                                torch.from_numpy(safe_tracks[frame]).float().to(device)
                            )
                            features_per_frame.append(
                                torch.from_numpy(features[frame]).float().to(device)
                            )
                            valid_per_frame.append(
                                torch.from_numpy(valid_rows[frame]).to(device)
                            )
                        view_pts.append(positions_per_frame)
                        view_feats.append(features_per_frame)
                        view_valid.append(valid_per_frame)
                        initial_valid_per_view.append(valid_rows[group_time])

                    initial_view_counts = np.stack(initial_valid_per_view).sum(axis=0)
                    group_rows[-1].setdefault("initial_valid_view_counts", []).append(
                        initial_view_counts.astype(int).tolist()
                    )

                    q0_norm = torch.from_numpy(
                        (query_world[batch_track_ids] - center) / half
                    ).float().to(device)
                    batch_query_t = query_t[batch_track_ids]
                    view_k = [view_k_by_id[view_id] for view_id in input_view_ids]
                    view_w2c_norm = [
                        view_w2c_norm_by_id[view_id] for view_id in input_view_ids
                    ]
                    forward_points, forward_vis = self._run_sweep(
                        list(range(num_frames)), batch_query_t, q0_norm,
                        view_pts, view_feats, view_valid,
                        view_k, view_w2c_norm, image_size,
                    )
                    backward_points, backward_vis = self._run_sweep(
                        list(range(num_frames - 1, -1, -1)), batch_query_t, q0_norm,
                        view_pts, view_feats, view_valid,
                        view_k, view_w2c_norm, image_size,
                    )
                    use_backward = (
                        torch.arange(num_frames, device=device)[:, None]
                        < torch.from_numpy(batch_query_t).to(device)[None, :]
                    )
                    points_norm[:, batch_track_ids] = torch.where(
                        use_backward[..., None], backward_points, forward_points,
                    )
                    vis_logits_t[:, batch_track_ids] = torch.where(
                        use_backward, backward_vis, forward_vis,
                    )

        tracks_world = (points_norm * half_t + center_t).cpu().numpy().astype(np.float32)
        vis_logits = vis_logits_t.cpu().numpy()
        assert np.isfinite(tracks_world).all()
        assert np.isfinite(vis_logits).all()

        # The query observation is part of the predictor input. Keep the saved
        # trajectory anchored to the source-lifted query point.
        track_ids = np.arange(num_tracks)
        tracks_world[query_t, track_ids] = query_world
        tracks_cam, tracks_xy = self._project_world_tracks(source, tracks_world)
        visibility_perview, visibility_global, visibility_stats = self._geometric_visibility(
            source, tracks_cam, tracks_xy, vis_logits,
        )
        visibility_perview[query_t, track_ids, query_v] = True
        visibility_global[query_t, track_ids] = True
        diagnostics["visibility"] = visibility_stats
        diagnostics["query_time_groups"] = group_rows
        diagnostics["cotracker_cache_hits"] = cache_hits
        diagnostics["cotracker_cache_misses"] = cache_misses
        diagnostics["observation_counts_before_after_per_frame_view"] = observation_count_rows
        self._last_diagnostics = diagnostics

        if debug_logs_path is not None:
            debug_logs_path.mkdir(parents=True, exist_ok=True)
            (debug_logs_path / "lapa_diagnostics.json").write_text(
                json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
            )
            count_header = "query_time,batch,view,frame,before,after"
            count_lines = [count_header] + [
                ",".join(str(row[key]) for key in (
                    "query_time", "batch", "view", "frame", "before", "after",
                ))
                for row in observation_count_rows
            ]
            (debug_logs_path / "lapa_observation_counts.csv").write_text(
                "\n".join(count_lines) + "\n"
            )
            np.save(debug_logs_path / "raw_lapa_visibility_logits.npy", vis_logits.astype(np.float32))

        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            visibility_perview=visibility_perview,
            tracks_xyz_worldspace=tracks_world,
            visibility_global=visibility_global,
            supports_cross_view_tracking=True,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )
