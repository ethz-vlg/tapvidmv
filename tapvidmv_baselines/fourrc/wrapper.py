"""Standalone monocular 4RC predictor for TAPVid-MV.

4RC ("4RC: 4D Reconstruction via Conditional Querying Anytime and Anywhere",
ICML 2026, https://github.com/Luo-Yihang/4RC, pinned commit
a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a) is a feed-forward monocular 4D
reconstructor: a DINOv2 ViT-g video backbone encodes all frames of one video
once, and a conditional motion decoder is then queried per source frame index.
For query frame q it predicts, on q's pixel grid, a dense world-space offset
map per target frame t; upstream composes the track as
``track_q(t) = offset_q(t) + world_points[q]`` (arc/models/arc/arc.py:153),
where ``world_points`` come from the model's own per-frame depth and cameras
(arc.py:129-139). Per-frame depth is the DualDPT main output
(arc.py:45-49, arc/models/arc/heads/dualdpt.py:269-280, "exp" activation so
depth > 0), and cameras come from a pose-token decoder
(arc.py:51,236-238,295-303).

Upstream output conventions mapped here (all at the model's processed raster):

* Extrinsics: ``extrinsics_token = affine_inverse(pose_enc extrinsics)``
  (arc.py:300-302) is consumed by ``unproject_depth_map_to_point_map`` as an
  OpenCV world-to-camera matrix (arc/models/arc/utils/geometry.py:59,
  "cam from world"), so the model's world frame is defined by treating
  ``extrinsics_token`` as w2c; empirically the first frame's pose is the
  identity (world = first camera). This wrapper reuses exactly that w2c.
* Intrinsics: ``pose_encoding_to_extri_intri`` builds K from per-frame FOV
  with ``cx = W/2, cy = H/2`` (arc/models/arc/utils/transform.py:56-64).
  The unprojection samples depth on the integer ``np.arange`` pixel grid with
  this K (geometry.py:106-113), i.e. model coordinates are integer-center
  grid indices; K is used unmodified inside that grid space.
* Raster: upstream's tracking evaluation resizes the long edge to 512 and then
  squeeze-resizes (no crop) both dimensions to multiples of the 14px patch
  (eval/track/track_eval.py:34-58, ``crop=False``), so native-to-model pixel
  mapping is a pure per-axis scale. Native benchmark integer-center pixels map
  as ``x_model = (x_native + 0.5) * (W_model / W_native) - 0.5``; the
  benchmark intrinsics sidecar applies the inverse map to the model K.
* Query sampling: upstream scales query pixels by the raster size ratio and
  integer-indexes the dense track map (track_eval.py:215-240). This wrapper
  keeps nearest-pixel indexing of the 3D maps (bilinear would blend across
  depth/motion edges) but uses the benchmark's integer-center scaling above
  instead of upstream's corner-style truncation (a <=0.5px difference).
* Images: the model consumes RGB in [0, 1]; upstream's ImgNorm followed by
  the in-model ImgRenormalize is arithmetically the identity on ToTensor
  output (arc/dust3r/utils/image.py:33-34, arc.py:73-74).
* Precision: upstream inference wraps the model in bf16 autocast
  (arc/dust3r/inference_multiview.py:41-56, dtype "bf16-mixed") with nested
  fp32 autocast for the dense heads and the track head (arc.py:234-238,255).
  This wrapper reproduces that nesting around the same submodule calls.

Protocol: standalone monocular, run independently per camera view (only RGB
enters the model; no GT depth/cameras are consumed). One backbone encode per
view, then one motion-decoder query per distinct query timestamp; tracks are
reported in the view's own per-frame camera frames at the model's own scale
(camera family only, ``supports_cross_view_tracking=False``, world family
absent because each view has its own coordinate frame). ``Arc.forward`` itself is
bypassed: it stacks every query's dense track map on GPU
(arc.py:262-265) which is O(num_query_timestamps * T*H*W) memory, while this
wrapper mirrors its exact submodule calls (arc.py:225-257) one query at a
time, sampling and discarding each dense map.

Environment setup (clone the upstream repo next to this workspace and
download the checkpoint; both paths resolve relative to the workspace root):
```sh
git clone https://github.com/Luo-Yihang/4RC 4RC
git -C 4RC checkout a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a
hf download Luo-Yihang/4RC --local-dir checkpoints/4rc
```
"""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction

FOURRC_REPO_COMMIT = "a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a"
FOURRC_HF_MODEL = "Luo-Yihang/4RC"
FOURRC_CHECKPOINT_DIR = Path("checkpoints/4rc")
FOURRC_CHECKPOINT_SHA256 = "33d3eb652d8571a988807161b513f10c0d768bbb71cdfe51741ea63bf2cb4b05"


def _sha256_file(path: Path) -> str:
    """Hash a file in 16 MiB chunks so multi-GB checkpoints stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(relative: Path) -> Path:
    """Resolve a workspace-relative path from the cwd or the workspace root."""
    candidates = [
        relative,
        # wrapper.py -> fourrc -> tapvidmv_baselines -> tapvidmv -> <workspace>
        Path(__file__).resolve().parents[3] / relative,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise AssertionError(f"{relative} not found; tried {[str(c) for c in candidates]}")


@dataclass(frozen=True)
class FrameTransform:
    """Native-to-model raster mapping: model size and pure per-axis scales."""

    model_hw: tuple[int, int]
    scale_x: float
    scale_y: float


class FourRCPredictor:
    """Run 4RC independently for each camera view, one query per timestamp."""

    name = "4rc"
    requires_depth = False

    def __init__(
            self,
            image_size: int = 512,
            patch_size: int = 14,
            track_head_chunk: int = 8,
            long_sequence_threshold: int = 300,
            long_sequence_image_size: int = 256,
    ):
        """Pin upstream protocol constants and defer heavyweight model loading."""
        self.image_size = int(image_size)
        self.base_image_size = int(image_size)
        self.patch_size = int(patch_size)
        # Upstream inference default (arc.py:241); chunking is exact, only a
        # memory/speed trade-off.
        self.track_head_chunk = int(track_head_chunk)
        self.long_sequence_threshold = int(long_sequence_threshold)
        self.long_sequence_image_size = int(long_sequence_image_size)
        self._model = None
        self._pose_encoding_to_extri_intri = None
        self._unproject_depth_map_to_point_map = None

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": "4RC",
            "repo_commit": FOURRC_REPO_COMMIT,
            "hf_model": FOURRC_HF_MODEL,
            "checkpoint_dir": str(FOURRC_CHECKPOINT_DIR),
            "checkpoint_sha256": FOURRC_CHECKPOINT_SHA256,
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "track_head_chunk": self.track_head_chunk,
            "long_sequence_threshold": self.long_sequence_threshold,
            "long_sequence_image_size": self.long_sequence_image_size,
            "precision": "bf16-mixed autocast with fp32 dense heads (upstream inference default)",
            "propagation": (
                "one backbone encode per view; per distinct query timestamp the "
                "conditional motion decoder predicts dense world-space offsets, "
                "composed with the model's own query-frame unprojection"
            ),
            "camera_space_output": (
                "model world tracks mapped through the model's own per-frame w2c; "
                "per-view coordinate frame at the model's own scale; query view only"
            ),
            "visibility": (
                "none; the released model predicts no visibility, so no "
                "visibility arrays are written and only localization metrics "
                "apply"
            ),
            "estimated_reconstruction": (
                "per-view per-frame depth, intrinsics, and w2c from the model's "
                "own depth and pose heads"
            ),
            "outputs": (
                "query-view camera-space tracks only; cross-view/world-space "
                "metrics are intentionally unsupported"
            ),
        }

    def _load_model(self):
        """Import the pinned 4RC checkout and load its checkpoint once."""
        if self._model is not None:
            return self._model
        assert torch.cuda.is_available()
        repo_path = _resolve_path(Path("4RC"))
        repo_str = str(repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from arc.models.arc import Arc
        from arc.models.arc.utils.geometry import unproject_depth_map_to_point_map
        from arc.models.arc.utils.transform import pose_encoding_to_extri_intri

        checkpoint_dir = _resolve_path(FOURRC_CHECKPOINT_DIR)
        checkpoint_file = checkpoint_dir / "model.safetensors"
        assert checkpoint_file.exists()
        checkpoint_sha256 = _sha256_file(checkpoint_file)
        assert checkpoint_sha256 == FOURRC_CHECKPOINT_SHA256, (
            f"Incompatible 4RC checkpoint at {checkpoint_file}: expected sha256 "
            f"{FOURRC_CHECKPOINT_SHA256}, got {checkpoint_sha256}."
        )
        # The HF repo ships no config.json; Arc's constructor defaults are the
        # released architecture (arc.py:32).
        model = Arc.from_pretrained(str(checkpoint_dir)).cuda().eval()
        self._pose_encoding_to_extri_intri = pose_encoding_to_extri_intri
        self._unproject_depth_map_to_point_map = unproject_depth_map_to_point_map
        self._model = model
        return model

    def _preprocess_images(self, images: np.ndarray) -> tuple[torch.Tensor, FrameTransform]:
        """Resize frames to 4RC's patch-multiple raster without cropping.

        Mirrors eval/track/track_eval.py:34-58 (``size=512, crop=False,
        square_ok=True``): long edge to ``image_size`` (LANCZOS when
        downscaling, BICUBIC otherwise), then both dimensions squeeze-resized
        (PIL default BICUBIC) to multiples of the patch size.
        """
        height, width = images.shape[1:3]
        tensors = []
        model_wh = None
        for image in images:
            pil = Image.fromarray(image)
            long_edge = max(pil.size)
            interp = Image.Resampling.LANCZOS if long_edge > self.image_size else Image.Resampling.BICUBIC
            pil = pil.resize(
                tuple(int(round(x * self.image_size / long_edge)) for x in pil.size),
                interp,
            )
            scaled_w, scaled_h = pil.size
            half_w = ((2 * (scaled_w // 2)) // self.patch_size) * (self.patch_size // 2)
            half_h = ((2 * (scaled_h // 2)) // self.patch_size) * (self.patch_size // 2)
            pil = pil.resize((2 * half_w, 2 * half_h))
            if model_wh is None:
                model_wh = pil.size
            assert pil.size == model_wh
            array = np.asarray(pil, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1))
        model_w, model_h = model_wh
        assert model_w % self.patch_size == 0 and model_h % self.patch_size == 0
        return torch.stack(tensors), FrameTransform(
            (model_h, model_w),
            model_w / width,
            model_h / height,
        )

    def _encode_view(self, images_t: torch.Tensor):
        """Encode one view's video once and decode its depth and cameras.

        Mirrors arc.py:225-238 and arc.py:295-303 under upstream's autocast
        nesting. Returns the repacked backbone features (kept on GPU for the
        per-query decodes) plus fp32 numpy ``depth [S, H, W]``,
        ``intrinsics [S, 3, 3]`` (model raster), and ``w2c [S, 4, 4]``.

        The backbone returns, per output layer, patch tokens plus camera/time
        tokens that are views into the pre-norm token tensor
        (arc/models/arc/dinov2/vision_transformer.py:391-419); cloning the two
        small token slices releases those full-size base tensors, which is
        what keeps a 100-frame video under the GPU budget.
        """
        model = self._model
        height_m, width_m = images_t.shape[-2:]
        x = images_t[None].cuda(non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats_raw, _ = model.backbone(x, ref_view_strategy="first")
            feats = [(f[0], f[1].clone(), f[2].clone()) for f in feats_raw]
            del feats_raw
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                dense = model.head(feats, height_m, width_m, patch_start_idx=0)
                pose_enc = model.cam_dec(feats[-1][1])
        depth = dense["depth"][0].float().cpu().numpy()
        assert depth.shape == (x.shape[1], height_m, width_m)
        assert np.isfinite(depth).all() and (depth > 0.0).all()
        del dense
        extrinsics_34, intrinsics = self._pose_encoding_to_extri_intri(
            pose_enc.float(),
            (height_m, width_m),
        )
        intrinsics = intrinsics[0].cpu().numpy().astype(np.float64)
        pose_34 = extrinsics_34[0].cpu().numpy().astype(np.float64)
        # arc.py:300-302: the pose-token extrinsics are inverted into
        # ``extrinsics_token``, which geometry.py:59 consumes as w2c.
        rotations = pose_34[:, :, :3]
        translations = pose_34[:, :, 3]
        w2c = np.zeros((pose_34.shape[0], 4, 4), dtype=np.float64)
        w2c[:, :3, :3] = np.swapaxes(rotations, 1, 2)
        w2c[:, :3, 3] = -np.einsum("tji,tj->ti", rotations, translations)
        w2c[:, 3, 3] = 1.0
        return feats, x, depth, intrinsics, w2c

    def _decode_query(self, feats, x: torch.Tensor, query_t: int) -> np.ndarray:
        """Decode one query timestamp's dense world-offset maps.

        Mirrors arc.py:240-261: per backbone layer, the motion decoder
        consumes [camera token, time token, global-half patch tokens] and the
        track head fuses the four levels into ``offset [S, H, W, 3]`` (the
        world-space displacement of query-frame pixels per target frame).
        The confidence channel is dropped: peers report geometric support
        only, with no appearance/occlusion reasoning.
        """
        model = self._model
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            aggregated = []
            for f in feats:
                feature = torch.cat(
                    [f[1].unsqueeze(2), f[2].unsqueeze(2), f[0]],
                    dim=2,
                )[..., 1536:]
                aggregated.append(
                    model.motion_decoder(
                        feature,
                        images=x,
                        patch_start_idx=2,
                        track_query_idx=int(query_t),
                    )
                )
                del feature
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                offsets, _conf = model.track_head(
                    aggregated,
                    images=x,
                    patch_start_idx=1,
                    frames_chunk_size=self.track_head_chunk,
                )
        del aggregated
        result = offsets[0].float().cpu().numpy()
        assert result.shape == (x.shape[1],) + x.shape[-2:] + (3,)
        return result

    @staticmethod
    def _native_to_model_index(
            query_xy: np.ndarray,
            transform: FrameTransform,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map integer-center native pixels to nearest model grid indices."""
        model_h, model_w = transform.model_hw
        x_model = (query_xy[:, 0] + 0.5) * transform.scale_x - 0.5
        y_model = (query_xy[:, 1] + 0.5) * transform.scale_y - 0.5
        # A native pixel in the final half column/row maps just past the last
        # model-grid centre (``model_w - 0.5``) while still lying inside the
        # image; the clip below already folds it onto the edge index, so the
        # bound here is the image extent rather than the last centre.
        assert (x_model >= -0.5).all() and (x_model < model_w).all()
        assert (y_model >= -0.5).all() and (y_model < model_h).all()
        cols = np.clip(np.rint(x_model), 0, model_w - 1).astype(np.int64)
        rows = np.clip(np.rint(y_model), 0, model_h - 1).astype(np.int64)
        return rows, cols

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Encode each view once and query every distinct query timestamp."""
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        height, width = sequence.views[0].images.shape[1:3]
        self.image_size = (
            self.long_sequence_image_size
            if num_frames > self.long_sequence_threshold
            else self.base_image_size
        )

        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        estimated_depth = np.zeros((num_views, num_frames, height, width), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)

        query_xy = sequence.queries_xytv[:, :2].astype(np.float64)
        query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
        query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
        debug_rows = ["view_id,query_t,num_tracks,model_h,model_w,decode_seconds"]

        for view_id, view in enumerate(sequence.views):
            assert view.images.shape == (num_frames, height, width, 3)
            images_t, transform = self._preprocess_images(view.images)
            feats, x, depth_model, intrinsics_model, w2c = self._encode_view(images_t)
            model_h, model_w = transform.model_hw

            for frame_t in range(num_frames):
                resized = Image.fromarray(depth_model[frame_t], mode="F").resize(
                    (width, height),
                    resample=Image.Resampling.BILINEAR,
                )
                estimated_depth[view_id, frame_t] = np.asarray(resized, dtype=np.float32)
            # Model K lives on the integer-center model grid; the sidecar K is
            # that same camera expressed in integer-center native pixels via
            # x_native = (x_model + 0.5) / scale_x - 0.5.
            intrinsics_native = intrinsics_model.copy()
            intrinsics_native[:, 0, 0] /= transform.scale_x
            intrinsics_native[:, 1, 1] /= transform.scale_y
            intrinsics_native[:, 0, 2] = (intrinsics_model[:, 0, 2] + 0.5) / transform.scale_x - 0.5
            intrinsics_native[:, 1, 2] = (intrinsics_model[:, 1, 2] + 0.5) / transform.scale_y - 0.5
            estimated_intrinsics[view_id] = intrinsics_native.astype(np.float32)
            estimated_extrinsics_w2c[view_id] = w2c.astype(np.float32)

            view_track_ids = np.flatnonzero(query_v == view_id)
            for source_t in np.unique(query_t[view_track_ids]):
                source_t = int(source_t)
                track_ids = view_track_ids[query_t[view_track_ids] == source_t]
                assert track_ids.size > 0
                decode_start = time.time()
                offsets = self._decode_query(feats, x, source_t)

                # arc.py:129-139,153: query-frame world points come from the
                # model's own depth/w2c/K unprojection on the integer grid.
                world_map, _cam_map = self._unproject_depth_map_to_point_map(
                    depth_model[source_t][None, ..., None],
                    w2c[source_t][:3][None],
                    intrinsics_model[source_t][None],
                )
                rows, cols = self._native_to_model_index(query_xy[track_ids], transform)
                world_tracks = offsets[:, rows, cols] + world_map[0][rows, cols][None]
                assert np.isfinite(world_tracks).all()

                cam = (
                    np.einsum("tij,tnj->tni", w2c[:, :3, :3], world_tracks)
                    + w2c[:, None, :3, 3]
                )
                z = cam[..., 2]
                fx = intrinsics_model[:, 0, 0][:, None]
                fy = intrinsics_model[:, 1, 1][:, None]
                cx = intrinsics_model[:, 0, 2][:, None]
                cy = intrinsics_model[:, 1, 2][:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    x_model = np.where(z > 0.0, fx * cam[..., 0] / z + cx, np.nan)
                    y_model = np.where(z > 0.0, fy * cam[..., 1] / z + cy, np.nan)
                x_native = (x_model + 0.5) / transform.scale_x - 0.5
                y_native = (y_model + 0.5) / transform.scale_y - 0.5

                tracks_cam[:, track_ids, view_id] = cam.astype(np.float32)
                tracks_xy[:, track_ids, view_id] = np.stack(
                    [x_native, y_native],
                    axis=-1,
                ).astype(np.float32)
                debug_rows.append(
                    ",".join(
                        str(value)
                        for value in (
                            view_id,
                            source_t,
                            int(track_ids.size),
                            model_h,
                            model_w,
                            f"{time.time() - decode_start:.2f}",
                        )
                    )
                )
                del offsets

            del feats, x
            torch.cuda.empty_cache()

        if debug_logs_path is not None:
            debug_logs_path.mkdir(parents=True, exist_ok=True)
            (debug_logs_path / "fourrc_queries.csv").write_text("\n".join(debug_rows) + "\n")

        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            visibility_perview=None,
            tracks_xyz_worldspace=None,
            visibility_global=None,
            supports_cross_view_tracking=False,
            estimated_depth=estimated_depth,
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics_w2c,
        )
