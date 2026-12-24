"""OmniX predictor for TAPVid-MV, in multi-view and monocular variants.

OmniX ("OmniX: Any-view and Any-time 4D Reconstruction via Feed-forward
Trajectory Fields", Jiang et al., ECCV 2026; upstream commit 5c6c8928)
reconstructs 4D scenes from RGB alone. It takes a set of images plus an
``image_info`` table ``[image_idx, video_idx, local_time_idx,
global_time_idx]``. It returns everything in one world frame, up to scale,
anchored at the first image's camera.

What the model returns
----------------------
* ``pts3d`` ``[im, h, w, 3]``: a world point per pixel, per image.
* ``trajectory`` ``[im, t, h, w, 3]``: where each pixel's surface point is at
  each time. The time axis has one slot per input image, because ``t = im``
  is hardcoded (``st_module.py:620``). Slot ``j`` means "at the time of image
  ``j``". Each image's field is normalized so its own slot reproduces its
  point map (``trajectory.py:217-241``).
* ``camera_pose`` ``[im, 4, 4]``: camera-to-world, OpenCV axes, +Z into the
  scene (trained against GT c2w, ``loss_utils.py:76-84``; decoded in
  ``model.py:403-422``).
* ``intrinsics`` ``[im, 3, 3]``: on the model raster, principal point pinned
  to ``(W/2, H/2)`` (DA3 commit 3d835ec1, ``transform.py:41-65``).

Conventions
-----------
Pixels are integer-center. Upstream unprojects with ``u = arange(W)`` against
its own intrinsics (``projection.py:143-167``), so only the mapping between
the benchmark raster and the model raster carries half-pixel terms.

Images are RGB in ``[0, 1]``; the model normalizes them internally
(``model.py:212-214``).

The model raster puts the long side at 504, the trained long side, and rounds
the short side to a patch multiple at the source aspect. Each axis is then
resized independently onto that raster, where the upstream demo scales to
cover and crops (``visualize_simple.py:57-75``). Resizing keeps every query
point inside the image.

How time is declared
--------------------
The temporal embedding is ``f(video_idx) + g(local_time_idx)``. There is no
global-time term (``st_module.py:548-550``, ``vision_transformer.py:160-162``;
the released checkpoint has no ``global_time`` key). ``global_time_idx`` only
selects which slot each image is normalized at.

Upstream declares time two ways. Unsynchronized videos get a flat ``arange``
for global time (``base_dataset.py:379-381``, and the demo at
``visualize_simple.py:119-133``). Synchronized videos instead share one clock:
local and global time both hold the shared frame index (``base_dataset.py:447``).

Inside a window, this wrapper gives the support frames their true frame
offset as local time, so they carry the same clock as the dense span they sit
in. The separate keyframe pass keeps upstream's ordinal numbering, since its
frames are sparse and share no span. That helped
on every dataset we tested. Sharing the global time
index as well changed nothing, bit for bit, because global time is not a
feature.

Why this wrapper needs windows
------------------------------
Compute grows with the square of the image count. The released demo and the
released evaluations run one forward per scene, and the trained sampling caps
a sample at 16 dynamic images (24 static ones). Benchmark sequences are far
longer, so this wrapper splits them into windows and joins the results.

Windows
-------
Each window covers a dense span of consecutive frames from one view. Windows
advance by half their length, so neighbours share half their frames.

Each window also holds a few strided frames from two other views. A single
static camera gives a window no parallax, which leaves its scale ill-posed:
that scale drifts between windows. The cross-view frames pin it.

Joining windows
---------------
Neighbouring windows are aligned by a dense Umeyama Sim(3) fit on the point
maps of the frames they share. Against a 1-frame overlap, mean sanity Q rose
from 2.61 to 4.86 (monocular) and from 4.90 to 5.68 (multi-view).

A track crosses into the next window by projection. The wrapper projects the
track's 3D point into that window's first image, then reads the trajectory
field at the pixel whose own 3D point is nearest in 3D
(``_sample_map_anchored``, a 9x9 search). This keeps a track on its own
surface at depth edges, instead of jumping to the background behind it. A
track that cannot be projected holds its last 3D point and retries later.

One extra forward pass holds strided keyframes of every view. It reconstructs
all views in one frame, and each view is Sim(3)-registered into it.

Cameras
-------
The wrapper reports the model's own cameras. OmniX predicts all cameras of a
window in one pass, so they are mutually consistent. We also tried discarding
them and solving each frame's camera from its own point map instead. That
scored worse on every metric, so we kept the model's cameras.

Setup
-----
Clone the pinned checkout beside this workspace and download the released
checkpoint as the README describes:

```sh
git clone https://github.com/yanqinJiang/OmniX.git OmniX
git -C OmniX checkout 5c6c8928f85552d78bb80cd8b9bbc36f7b4987db
```

FlashAttention-3 (``flash_attn_interface``) is optional. Without it the
wrapper substitutes ``torch.nn.functional.scaled_dot_product_attention``,
which computes the same softmax attention.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama
from tapvidmv.tapvidmv_baselines.windowed import (
    CHAIN_FIT_FRAMES,
    Sim3,
    WindowRun,
    _dense_umeyama,
    _homogeneous_c2w,
    _pointmap_reprojection_residuals,
    _sample_map,
    _sample_map_anchored,
    _windows_strided,
    chain_windows,
    primary_window_index,
    track_query_group,
)

OMNIX_COMMIT = "5c6c8928f85552d78bb80cd8b9bbc36f7b4987db"
OMNIX_HF_CHECKPOINT = "https://huggingface.co/yanqinJiang/omnix/resolve/main/eccv_release.ckpt"
OMNIX_CHECKPOINT = Path("checkpoints/omnix/eccv_release.ckpt")
PATCH_SIZE = 14
# Long side of the trained 504x280 raster.
TRAINED_LONG_SIDE = 504
# Per-dataset window size: 48 images is the sweep optimum, but the 512x512-ish
# 3-4 view datasets exceed 95 GB at 48 in OmniX's trajectory head; these are the
# largest windows that fit.
WINDOW_LEN_BY_DATASET = {"egoexo4d": 32, "perpetua": 32, "harmony4d": 24}


def _resolve_omnix_root() -> Path:
    """Locate the pinned upstream OmniX checkout.

    Returns:
        Absolute path to the OmniX repository. Tries ``OMNIX_ROOT``, then
        ``OmniX`` relative to the current working directory, then the
        workspace root that contains this package (``<workspace>/OmniX``).
    """
    candidates = []
    env_root = os.environ.get("OMNIX_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path("OmniX"))
    # wrapper.py -> omnix -> tapvidmv_baselines -> tapvidmv -> <workspace>
    candidates.append(Path(__file__).resolve().parents[3] / "OmniX")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise AssertionError(
        "OmniX checkout not found. Set OMNIX_ROOT to the official OmniX "
        f"repository path. Tried: {[str(c) for c in candidates]}"
    )


@dataclass(frozen=True)
class FrameTransform:
    """Benchmark-to-model image mapping: model raster and per-axis scale."""

    model_hw: tuple[int, int]
    scale_x: float
    scale_y: float



def _long_side_resolution(height: int, width: int) -> tuple[int, int]:
    """Long side 504, short side the nearest patch multiple at the same aspect."""
    if width >= height:
        model_w = TRAINED_LONG_SIDE
        model_h = max(PATCH_SIZE, int(round(height * TRAINED_LONG_SIDE / width / PATCH_SIZE)) * PATCH_SIZE)
    else:
        model_h = TRAINED_LONG_SIDE
        model_w = max(PATCH_SIZE, int(round(width * TRAINED_LONG_SIDE / height / PATCH_SIZE)) * PATCH_SIZE)
    return model_h, model_w








class OmniXPredictor:
    """Run OmniX with windowed per-view tracking and one cross-view registration."""

    name = "omnix"
    requires_depth = False

    def __init__(
            self,
            window_len: int = 48,
            max_images_per_forward: int = 48,
            multiview: bool = True,
            max_support_views: int = 2,
            support_frames_per_view: int = 4,
    ):
        """Pin repo/checkpoint paths and defer heavyweight model loading.

        A window of 48 images beat 16, 24 and 32 in a sweep over four
        datasets: fewer window boundaries mean less chaining. A 48-image
        forward peaks at about 55 GB, a 24-image one at about 20 GB.

        ``multiview=False`` runs the group-2.a monocular protocol: no support
        views, no joint cross-view registration - each query view is tracked
        in its own per-view coordinate frame and only the camera-space family is
        reported. Without support views the per-window monocular scale is
        ill-posed on static rigs; the Sim(3) chain absorbs it link by link, but the
        wobble is part of the method's honest monocular behaviour.

        """
        self.multiview = multiview
        self.max_support_views = int(max_support_views)
        self.support_frames_per_view = int(support_frames_per_view)
        self.repo_path = _resolve_omnix_root()
        checkpoint_candidates = [
            OMNIX_CHECKPOINT,
            Path(__file__).resolve().parents[3] / OMNIX_CHECKPOINT,
        ]
        checkpoint_path = next((path for path in checkpoint_candidates if path.exists()), None)
        assert checkpoint_path is not None, (
            "OmniX checkpoint not found. Download it first: "
            f"{OMNIX_HF_CHECKPOINT} -> {OMNIX_CHECKPOINT}. "
            f"Tried: {[str(path) for path in checkpoint_candidates]}"
        )
        self.checkpoint_path = checkpoint_path.resolve()
        self.window_len = int(window_len)
        self.max_images_per_forward = int(max_images_per_forward)
        assert self.window_len <= self.max_images_per_forward
        self.name = "omnix" if multiview else "omnix_monocular"
        self._model = None

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        return {
            "predictor_type": "standalone_multiview" if self.multiview else "standalone_monocular",
            "predictor_name": self.name,
            "repo": str(self.repo_path),
            "repo_commit": OMNIX_COMMIT,
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_url": OMNIX_HF_CHECKPOINT,
            "window_len": self.window_len,
            "window_len_by_dataset": dict(WINDOW_LEN_BY_DATASET),
            "max_images_per_forward": self.max_images_per_forward,
            "multiview": self.multiview,
            "max_support_views": self.max_support_views,
            "support_frames_per_view": self.support_frames_per_view,
            "chain_fit_frames": CHAIN_FIT_FRAMES,
            "model_resolution": (
                "long side 504, short side the source aspect rounded to a "
                "multiple of 14; per-axis resize, no crop"
            ),
            "tracking": (
                "per view: overlapping windows over a dense query-view span "
                + ("plus strided support frames of two other views (cross-view "
                   "parallax pins the per-window scale), " if self.multiview else
                   "with no support frames (monocular protocol), ")
                + "one forward each; every image carries its true frame "
                "offset as local time; query pixels read the query image's "
                "trajectory field; tracks continue across windows by "
                "reprojecting into the next window's first image and "
                "re-reading its trajectory field at the 3D-nearest pixel"
            ),
            "registration": (
                "window frames chained per view via dense Umeyama Sim3 on the "
                "shared frames' point maps; one joint multi-view forward over "
                "strided keyframes of all views (distinct video_idx per view, "
                "flat global times) defines the global world frame that all "
                "views are Sim3-registered into"
                if self.multiview else
                "window frames chained per view via dense Umeyama Sim3 on the "
                "shared frames' point maps; no cross-view registration, each "
                "view stays in its own frame"
            ),
            "world_frame": (
                "OmniX's own up-to-scale reconstruction frame from the joint "
                "multi-view keyframe pass; no GT cameras or depth are consumed"
                if self.multiview else
                "none; per-view frames only (camera-space family)"
            ),
            "visibility": (
                "none; the released model predicts no visibility, so no "
                "visibility arrays are written and only localization metrics "
                "apply"
            ),
            "cameras": (
                "the model's own predicted per-frame cameras; no GT is used"
            ),
            "estimated_reconstruction": (
                "per-frame depth/intrinsics/extrinsics from each frame's "
                "primary window run, in "
                + ("the global frame" if self.multiview else "that view's own frame")
            ),
        }

    def _load_model(self):
        """Import the pinned OmniX checkout and load its released checkpoint.

        Mirrors ``OmniX/visualize_simple.py:382-387`` but instantiates the
        inner ``CustomModel`` directly and loads the Lightning checkpoint's
        ``net.*`` weights strictly.
        """
        if self._model is not None:
            return self._model
        assert torch.cuda.is_available()
        for path in (self.repo_path, self.repo_path / "dependencies" / "Deformable_DETR"):
            assert path.exists()
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            # Exact drop-in: FA3's flash_attn_func takes/returns [B, S, H, D];
            # SDPA computes the same exact softmax attention in [B, H, S, D].
            shim = types.ModuleType("flash_attn_interface")

            def flash_attn_func(q, k, v, *args, **kwargs):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )
                return out.transpose(1, 2)

            shim.flash_attn_func = flash_attn_func
            sys.modules["flash_attn_interface"] = shim

        # Upstream demo sets TF32 matmuls before inference (visualize_simple.py:373).
        torch.set_float32_matmul_precision("medium")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        hydra.initialize_config_dir(
            version_base="1.3",
            config_dir=str(self.repo_path / "configs"),
        )
        cfg = hydra.compose(config_name="train", overrides=["+experiment=release_train"])
        model = hydra.utils.instantiate(cfg.model.net)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        state_dict = {
            key[len("net."):]: value
            for key, value in state_dict.items()
            if key.startswith("net.")
        }
        assert state_dict, "checkpoint has no net.* weights"
        load_info = model.load_state_dict(state_dict, strict=False)
        assert not load_info.missing_keys, load_info.missing_keys
        assert not load_info.unexpected_keys, load_info.unexpected_keys
        self._model = model.cuda().eval()
        return self._model

    def _preprocess_view(self, images: np.ndarray, model_hw: tuple[int, int]) -> tuple[torch.Tensor, FrameTransform]:
        """Resize one view's video onto the model raster.

        Each axis is resized independently. The intrinsics head predicts
        horizontal and vertical field of view separately, so a per-axis scale
        is representable. Returns float RGB in ``[0, 1]``.
        """
        model_h, model_w = model_hw
        height, width = images.shape[1:3]
        resample = (
            Image.Resampling.LANCZOS
            if model_w < width or model_h < height
            else Image.Resampling.BICUBIC
        )
        frames = []
        for image in images:
            pil = Image.fromarray(image).convert("RGB").resize((model_w, model_h), resample=resample)
            frames.append(np.asarray(pil, dtype=np.float32) / 255.0)
        tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
        return tensor, FrameTransform((model_h, model_w), model_w / width, model_h / height)

    def _run_images(
            self,
            images: torch.Tensor,
            video_idx: np.ndarray,
            local_time: np.ndarray,
    ) -> dict:
        """Run one OmniX forward pass.

        ``global_time_idx = arange`` (the default) gives every image its own
        trajectory time slot and makes each image's reference slot its own,
        exactly like the upstream demo (``visualize_simple.py:119-133``).
        """
        num_images = images.shape[0]
        assert video_idx.shape == (num_images,) and local_time.shape == (num_images,)
        flat = np.arange(num_images, dtype=np.int64)
        image_info = np.stack(
            [flat, video_idx.astype(np.int64), local_time.astype(np.int64), flat],
            axis=1,
        )
        batch = {
            "image": images[None].cuda(non_blocking=True),
            "image_info": torch.from_numpy(image_info)[None].cuda(),
        }
        with torch.no_grad():
            preds = self._model(batch)
        return preds

    def _run_window(
            self,
            view_tensors: list[torch.Tensor],
            view_id: int,
            support_view_ids: list[int],
            support_frames_per_view: int,
            start: int,
            end: int,
            query_pixels_by_frame: dict[int, np.ndarray],
    ) -> WindowRun:
        """Run one hybrid window and keep only the query view's dense span.

        The input is the query view's dense frames ``start..end`` followed by
        ``support_frames_per_view`` strided frames of each support view inside
        the same span. On static rigs a single view has no parallax, leaving
        each window's monocular scale ill-posed; the cross-view support frames pin
        it. Support frames carry their true frame offset as local time, which
        is the encoded clock. Global times stay flat, since
        that index never becomes a feature. Only the dense span's trajectory
        slots are read.
        """
        length = end - start + 1
        pieces = [view_tensors[view_id][start:end + 1]]
        video_idx = [np.zeros(length, dtype=np.int64)]
        local_time = [np.arange(length, dtype=np.int64)]
        support_frames = np.rint(np.linspace(start, end, support_frames_per_view)).astype(np.int64)
        for support_index, support_view in enumerate(support_view_ids):
            assert support_view != view_id
            pieces.append(view_tensors[support_view][support_frames])
            video_idx.append(np.full(support_frames.size, support_index + 1, dtype=np.int64))
            local_time.append((support_frames - start).astype(np.int64))
        num_images = length + len(support_view_ids) * support_frames_per_view
        preds = self._run_images(
            torch.cat(pieces, dim=0),
            video_idx=np.concatenate(video_idx),
            local_time=np.concatenate(local_time),
        )
        model_h, model_w = view_tensors[view_id].shape[2], view_tensors[view_id].shape[3]
        trajectory = preds["trajectory"][0].float()
        assert trajectory.shape == (num_images, num_images, model_h, model_w, 3)
        pts3d = preds["pts3d"][0, :length].float().cpu().numpy()
        assert pts3d.shape == (length, model_h, model_w, 3)
        # The model's own predicted cameras. OmniX predicts all cameras of a
        # window together, so they agree with each other. Solving each frame's
        # camera separately from its point map scored worse on every metric.
        c2w = _homogeneous_c2w(preds["camera_pose"][0, :length].float().cpu().numpy())
        intrinsics = preds["intrinsics"][0, :length].float().cpu().numpy()
        camera_residuals = _pointmap_reprojection_residuals(pts3d, c2w, intrinsics)
        assert np.isfinite(c2w).all() and np.isfinite(intrinsics).all()
        query_samples = {}
        for frame, pixels in query_pixels_by_frame.items():
            assert start <= frame <= end
            frame_map = trajectory[frame - start, :length].cpu().numpy()
            query_samples[frame] = _sample_map(frame_map, pixels)
        window = WindowRun(
            start=start,
            end=end,
            pts3d=pts3d,
            traj_first=trajectory[0, :length].cpu().numpy(),
            traj_last=trajectory[length - 1, :length].cpu().numpy(),
            c2w=c2w,
            intrinsics=intrinsics,
            camera_residuals=camera_residuals,
            query_samples=query_samples,
        )
        del preds, trajectory
        torch.cuda.empty_cache()
        return window

    @staticmethod
    def _project_model_raster(
            points_local: np.ndarray,
            c2w_local: np.ndarray,
            intrinsics: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project window-local world points into one window-local camera.

        Returns:
            ``(xy, valid)``: integer-center model-raster pixels ``(M, 2)`` and
            a mask that is False where the point is non-finite or not strictly
            in front of the camera.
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

    def _intrinsics_to_benchmark(self, intrinsics: np.ndarray, transform: FrameTransform) -> np.ndarray:
        """Rescale model-raster intrinsics to the benchmark raster (integer-center)."""
        out = intrinsics.astype(np.float32).copy()
        out[0, 0] /= transform.scale_x
        out[1, 1] /= transform.scale_y
        out[0, 2] = (out[0, 2] + 0.5) / transform.scale_x - 0.5
        out[1, 2] = (out[1, 2] + 0.5) / transform.scale_y - 0.5
        return out

    @staticmethod
    def _map_to_benchmark(
            values_model: np.ndarray,
            valid_model: np.ndarray,
            bench_hw: tuple[int, int],
    ) -> np.ndarray:
        """Resize one model-raster map to the benchmark raster.

        Invalid pixels become 0, the sidecar convention for "no prediction",
        and are excluded from the interpolation so they cannot drag their
        neighbours toward zero. Validity comes from the caller because a point
        map's x and y are legitimately negative.
        """
        bench_h, bench_w = bench_hw
        values_model = np.where(valid_model, values_model, 0.0).astype(np.float32)
        resized = np.asarray(
            Image.fromarray(values_model, mode="F").resize(
                (bench_w, bench_h), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        resized_valid = np.asarray(
            Image.fromarray(valid_model.astype(np.float32), mode="F").resize(
                (bench_w, bench_h), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.where(resized_valid > 0.5, resized / resized_valid, 0.0)
        return normalized.astype(np.float32)

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Track all query groups and reconstruct all views in one world frame."""
        dataset_name = sequence.root.parent.name
        window_len = int(WINDOW_LEN_BY_DATASET.get(dataset_name, self.window_len))
        max_images_per_forward = min(self.max_images_per_forward, window_len)
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        assert num_frames >= 2
        native_h, native_w = sequence.views[0].images.shape[1:3]
        for view in sequence.views:
            assert view.images.shape[1:3] == (native_h, native_w)
        # OmniX is trained on landscape rasters only; portrait inputs degrade
        # both the predicted cameras and the long-range trajectory fields, so
        # portrait sequences are processed rotated 90 deg clockwise and every
        # output is mapped back below.
        rotate = native_h > native_w
        bench_h, bench_w = (native_w, native_h) if rotate else (native_h, native_w)
        model_h, model_w = _long_side_resolution(bench_h, bench_w)

        queries = sequence.queries_xytv
        if rotate:
            # Clockwise np.rot90(k=-1): array (y, x) -> (x, H-1-y) in
            # integer-center pixel coordinates.
            queries = queries.copy()
            queries[:, 0], queries[:, 1] = (
                native_h - 1 - sequence.queries_xytv[:, 1],
                sequence.queries_xytv[:, 0].copy(),
            )
        query_t = np.rint(queries[:, 2]).astype(np.int64)
        query_v = np.rint(queries[:, 3]).astype(np.int64)

        if self.multiview:
            assert 2 * num_views <= max_images_per_forward, (
                f"too many views ({num_views}) for the {max_images_per_forward}-image forward budget"
            )
            keyframes_per_view = max(2, max_images_per_forward // num_views)
            keyframes = np.unique(np.rint(np.linspace(0, num_frames - 1, keyframes_per_view)).astype(np.int64))
            if (num_views * keyframes.size) % 2 != 0:
                # The Deformable-DETR kernel requires an even image count (see
                # _windows); drop one interior keyframe to keep both endpoints.
                assert keyframes.size >= 3
                keyframes = np.delete(keyframes, keyframes.size // 2)
        # Hybrid windows: dense query-view span plus strided support frames of
        # up to two other views for cross-view parallax (see _run_window).
        # The monocular protocol uses no support views: the full window budget
        # is dense query-view frames.
        num_support_views = min(self.max_support_views, num_views - 1) if self.multiview else 0
        support_frames_per_view = self.support_frames_per_view if num_support_views else 0
        # Round to a multiple of 4 so both the span and its half-stride stay
        # even, which the kernel requires.
        dense_len = (window_len - num_support_views * support_frames_per_view) // 4 * 4
        assert dense_len >= 4
        windows = _windows_strided(num_frames, dense_len, dense_len // 2)
        debug_rows = ["view_id,event,window_start,window_end,value,count,extra"]
        # camera_reprojection: value = median px error, count = frames, extra = max px
        # window_chain / view_to_global: value = fit rmse, count = points, extra = scale

        # Per-view preprocessing (shared between window and keyframe passes).
        view_tensors: list[torch.Tensor] = []
        transform: FrameTransform | None = None
        for view in sequence.views:
            images = view.images
            if rotate:
                images = np.ascontiguousarray(np.rot90(images, k=-1, axes=(1, 2)))
            tensor, view_transform = self._preprocess_view(images, (model_h, model_w))
            if transform is None:
                transform = view_transform
            else:
                assert view_transform == transform
            view_tensors.append(tensor)

        # Joint multi-view keyframe pass: defines the global world frame.
        # The monocular protocol has no shared frame; each view stays in its
        # own per-view coordinate frame.
        global_pts3d = None
        if self.multiview:
            keyframe_images = torch.cat([view_tensors[v][keyframes] for v in range(num_views)], dim=0)
            keyframe_video_idx = np.repeat(np.arange(num_views, dtype=np.int64), keyframes.size)
            keyframe_local_time = np.tile(np.arange(keyframes.size, dtype=np.int64), num_views)
            global_preds = self._run_images(keyframe_images, keyframe_video_idx, keyframe_local_time)
            global_pts3d = global_preds["pts3d"][0].float().cpu().numpy().reshape(
                num_views, keyframes.size, model_h, model_w, 3
            )
            del global_preds, keyframe_images
            torch.cuda.empty_cache()

        tracks_world = np.full((num_frames, num_tracks, 3), np.nan, dtype=np.float32)
        estimated_depth = np.zeros((num_views, num_frames, bench_h, bench_w), dtype=np.float32)
        estimated_pointmap = np.zeros((num_views, num_frames, bench_h, bench_w, 3), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)

        for view_id in range(num_views):
            view_track_ids = np.flatnonzero(query_v == view_id)
            # Query pixels in the model raster, grouped by query frame.
            xy_model = queries[:, :2].astype(np.float32).copy()
            xy_model[:, 0] = (xy_model[:, 0] + 0.5) * transform.scale_x - 0.5
            xy_model[:, 1] = (xy_model[:, 1] + 0.5) * transform.scale_y - 0.5
            query_frames = np.unique(query_t[view_track_ids]) if view_track_ids.size else np.array([], dtype=np.int64)

            def primary_window(frame: int) -> int:
                return primary_window_index(windows, frame)

            # Window runs for this view, with evenly spread support views.
            support_view_ids = [
                (view_id + 1 + (offset * (num_views - 1)) // (num_support_views + 1)) % num_views
                for offset in range(1, num_support_views + 1)
            ] if num_support_views else []
            assert len(set(support_view_ids)) == num_support_views
            assert view_id not in support_view_ids
            window_runs: list[WindowRun] = []
            for window_index, (start, end) in enumerate(windows):
                pixels_by_frame = {
                    int(frame): xy_model[view_track_ids[query_t[view_track_ids] == frame]]
                    for frame in query_frames
                    if primary_window(int(frame)) == window_index
                }
                run = self._run_window(
                    view_tensors,
                    view_id,
                    support_view_ids,
                    support_frames_per_view,
                    start,
                    end,
                    pixels_by_frame,
                )
                window_runs.append(run)
                debug_rows.append(
                    f"{view_id},camera_reprojection,{start},{end},"
                    f"{float(np.median(run.camera_residuals)):.6g},"
                    f"{run.length},{float(np.max(run.camera_residuals)):.6g}"
                )

            # Chain window coordinate frames into the view frame (window 0's).
            sim3_to_view = chain_windows(window_runs, view_id, debug_rows)
            # Register the view frame into the global keyframe frame. The
            # monocular protocol keeps each view in its own coordinate frame.
            if self.multiview:
                source_points = []
                target_points = []
                for keyframe_index, frame in enumerate(keyframes):
                    window_index = primary_window(int(frame))
                    run = window_runs[window_index]
                    pts_view = sim3_to_view[window_index].apply(run.pts3d[int(frame) - run.start])
                    source_points.append(pts_view.reshape(-1, 3)[:: max(1, (model_h * model_w) // 4096)])
                    target_points.append(
                        global_pts3d[view_id, keyframe_index].reshape(-1, 3)[:: max(1, (model_h * model_w) // 4096)]
                    )
                sim3_view_to_global, rmse, support = _dense_umeyama(
                    np.concatenate(source_points, axis=0),
                    np.concatenate(target_points, axis=0),
                )
                debug_rows.append(
                    f"{view_id},view_to_global,-1,-1,{rmse:.6g},{support},{sim3_view_to_global.scale:.6g}"
                )
            else:
                sim3_view_to_global = Sim3.identity()

            # Per-frame global-frame cameras and reconstruction sidecars.
            for frame in range(num_frames):
                window_index = primary_window(frame)
                run = window_runs[window_index]
                sim3_window_to_global = sim3_view_to_global.compose(sim3_to_view[window_index])
                c2w_global = sim3_window_to_global.apply_c2w(run.c2w[frame - run.start])
                w2c_global = np.linalg.inv(c2w_global.astype(np.float64)).astype(np.float32)
                estimated_extrinsics_w2c[view_id, frame] = w2c_global
                estimated_intrinsics[view_id, frame] = self._intrinsics_to_benchmark(
                    run.intrinsics[frame - run.start], transform
                )
                pts_global = sim3_window_to_global.apply(run.pts3d[frame - run.start])
                depth_model = (
                    pts_global.reshape(-1, 3).astype(np.float64) @ w2c_global[:3, :3].T.astype(np.float64)
                    + w2c_global[:3, 3].astype(np.float64)
                )[:, 2].reshape(model_h, model_w).astype(np.float32)
                valid_model = np.isfinite(depth_model) & (depth_model > 0.0)
                estimated_depth[view_id, frame] = self._map_to_benchmark(
                    depth_model, valid_model, (bench_h, bench_w)
                )
                for axis in range(3):
                    estimated_pointmap[view_id, frame, :, :, axis] = self._map_to_benchmark(
                        pts_global[:, :, axis].astype(np.float32), valid_model, (bench_h, bench_w)
                    )

            # Track every query group of this view.
            for frame in query_frames:
                frame = int(frame)
                track_ids = view_track_ids[query_t[view_track_ids] == frame]
                assert track_ids.size > 0
                track_view = track_query_group(
                    window_runs, sim3_to_view, windows, frame, track_ids.size, num_frames,
                    self._project_model_raster,
                    lambda run, at_first, xy, points_local: _sample_map_anchored(
                        run.traj_first if at_first else run.traj_last, 0 if at_first else -1, xy, points_local),
                )
                tracks_world[:, track_ids] = sim3_view_to_global.apply(track_view)
            del window_runs
            torch.cuda.empty_cache()

        # Project world tracks into estimated cameras. Multi-view: all tracks
        # share the global frame, so every view's camera applies. Monocular:
        # each track lives in its query view's own frame, so only that view's
        # camera is valid - other columns stay NaN.
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        for view_id in range(num_views):
            cols = (
                np.arange(num_tracks)
                if self.multiview
                else np.flatnonzero(query_v == view_id)
            )
            if cols.size == 0:
                continue
            rot = estimated_extrinsics_w2c[view_id, :, :3, :3]
            trans = estimated_extrinsics_w2c[view_id, :, :3, 3]
            cam = np.einsum("tij,tnj->tni", rot, tracks_world[:, cols]) + trans[:, None, :]
            tracks_cam[:, cols, view_id] = cam
            intrinsics = estimated_intrinsics[view_id]
            z = cam[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(z > 0.0, intrinsics[:, None, 0, 0] * cam[..., 0] / z + intrinsics[:, None, 0, 2], np.nan)
                y = np.where(z > 0.0, intrinsics[:, None, 1, 1] * cam[..., 1] / z + intrinsics[:, None, 1, 2], np.nan)
            tracks_xy[:, cols, view_id] = np.stack([x, y], axis=-1)

        if rotate:
            # Map every rotated-raster output back to the native portrait
            # raster: pixels (x, y) = (y', H-1-x'); camera axes rotate by Rz
            # about the optical axis (z and the world frame are unchanged, so
            # world tracks and the extrinsics stay mutually consistent).
            rz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            tracks_xy = np.stack(
                [tracks_xy[..., 1], native_h - 1 - tracks_xy[..., 0]], axis=-1
            )
            tracks_cam = tracks_cam @ rz.T
            rz4 = np.eye(4, dtype=np.float32)
            rz4[:3, :3] = rz
            estimated_extrinsics_w2c = np.einsum("ij,vtjk->vtik", rz4, estimated_extrinsics_w2c)
            native_intrinsics = np.zeros_like(estimated_intrinsics)
            native_intrinsics[..., 0, 0] = estimated_intrinsics[..., 1, 1]
            native_intrinsics[..., 1, 1] = estimated_intrinsics[..., 0, 0]
            native_intrinsics[..., 0, 2] = estimated_intrinsics[..., 1, 2]
            native_intrinsics[..., 1, 2] = native_h - 1 - estimated_intrinsics[..., 0, 2]
            native_intrinsics[..., 2, 2] = 1.0
            estimated_intrinsics = native_intrinsics
            estimated_depth = np.ascontiguousarray(np.rot90(estimated_depth, k=1, axes=(2, 3)))
            # Only the raster axes rotate; the stored points are world-frame.
            estimated_pointmap = np.ascontiguousarray(np.rot90(estimated_pointmap, k=1, axes=(2, 3)))

        if debug_logs_path is not None:
            debug_logs_path.mkdir(parents=True, exist_ok=True)
            (debug_logs_path / "omnix_alignments.csv").write_text("\n".join(debug_rows) + "\n")

        # The released model predicts no visibility, so none is reported:
        # the evaluation then keeps only localization metrics for this method
        # instead of scoring frustum membership as if it were an occlusion
        # prediction.
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            visibility_perview=None,
            tracks_xyz_worldspace=tracks_world if self.multiview else None,
            visibility_global=None,
            supports_cross_view_tracking=self.multiview,
            estimated_depth=estimated_depth,
            estimated_pointmap=estimated_pointmap,
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics_w2c,
        )
