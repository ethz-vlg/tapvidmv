"""Standalone monocular Any4D predictor."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import hydra
import os

import numpy as np
import torch
import torchvision.transforms as tvf
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import align_umeyama

# Targets per Any4D forward pass (0 = whole view in one pass).
MAX_TARGETS_PER_PASS = 0   # single pass over all targets (faithful to the released model); chunking changes results (p90 8.5 px on DROID)



@dataclass(frozen=True)


class FrameTransform:
    """Native-to-model image mapping: scales, scaled size, and crop offset."""

    model_hw: tuple[int, int]
    scaled_hw: tuple[int, int]
    scale_x: float
    scale_y: float
    crop_xy: tuple[int, int]


class Any4DPredictor:
    """Run standalone Any4D independently for each query camera view."""

    name = "any4d"
    requires_depth = False

    def __init__(self):
        """Pin the repo/checkpoint paths and defer heavyweight model loading."""
        self.repo_path = Path("Any4D")
        self.checkpoint_path = Path("checkpoints/any4d_4v_combined.pth")
        self.resolution_set = 518
        self.patch_size = 14
        self.model_task = "images_only"
        self._model = None
        self._image_normalizer = None
        self._find_closest_aspect_ratio = None
        self._loss_of_one_batch_multi_view = None
        self._quaternion_to_rotation_matrix = None
        self._recover_intrinsics = None

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": str(self.repo_path),
            "checkpoint": str(self.checkpoint_path),
            "resolution_set": self.resolution_set,
            "patch_size": self.patch_size,
            "model_task": self.model_task,
            "propagation": (
                "direct source-query frame to every target frame using "
                "Any4D scene flow"
            ),
            "alignment": (
                "source-time reconstructions are Sim3-aligned to the "
                "t=0 reconstruction over all frames"
            ),
            "alignment_support": (
                "model-finite predicted points only, subsampled per frame; "
                "no GT signals enter the prediction path"
            ),
            "visibility": (
                "geometric finite/in-front/in-bounds support in the tracked "
                "view (no appearance/occlusion reasoning)"
            ),
            "camera_space_output": "Any4D predicted target-camera coordinates",
            "estimated_reconstruction": (
                "one t=0 reference reconstruction per query view for "
                "debugging/depth diagnostics"
            ),
            "outputs": (
                "query-view camera-space tracks only; cross-view/world-space "
                "metrics are intentionally unsupported"
            ),
        }

    def _load_model(self):
        """Import the pinned Any4D checkout and load its checkpoint once."""
        if self._model is not None:
            return self._model
        assert self.repo_path.exists()
        assert self.checkpoint_path.exists()
        repo_str = str(self.repo_path.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from any4d.models import init_model
        from any4d.utils.geometry import (
            quaternion_to_rotation_matrix,
            recover_pinhole_intrinsics_from_ray_directions,
        )
        from any4d.utils.image import find_closest_aspect_ratio
        from any4d.utils.inference import loss_of_one_batch_multi_view
        from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

        hydra.core.global_hydra.GlobalHydra.instance().clear()
        hydra.initialize_config_dir(
            version_base=None,
            config_dir=str((self.repo_path / "configs").resolve()),
        )
        overrides = [
            "machine=local",
            "model=any4d",
            "model.encoder.uses_torch_hub=false",
            f"model/task={self.model_task}",
        ]
        cfg = hydra.compose(
            config_name="train",
            overrides=overrides,
        )
        model = init_model(
            cfg.model.model_str,
            cfg.model.model_config,
            torch_hub_force_reload=bool(cfg.model.torch_hub_force_reload),
        ).cuda().eval()
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        load_info = model.load_state_dict(state_dict, strict=False)
        assert not load_info.missing_keys

        image_norm = IMAGE_NORMALIZATION_DICT["dinov2"]
        self._image_normalizer = tvf.Compose(
            [tvf.ToTensor(), tvf.Normalize(mean=image_norm.mean, std=image_norm.std)]
        )
        self._find_closest_aspect_ratio = find_closest_aspect_ratio
        self._loss_of_one_batch_multi_view = loss_of_one_batch_multi_view
        self._quaternion_to_rotation_matrix = quaternion_to_rotation_matrix
        self._recover_intrinsics = recover_pinhole_intrinsics_from_ray_directions
        self._model = model
        return model

    def _preprocess_images(self, images: np.ndarray) -> tuple[torch.Tensor, FrameTransform]:
        """Resize and center-crop frames to Any4D's aspect-ratio resolution set."""
        assert self._image_normalizer is not None
        assert self._find_closest_aspect_ratio is not None
        height, width = images.shape[1:3]
        target_w, target_h = self._find_closest_aspect_ratio(width / height, self.resolution_set)
        scaled_w = int(np.floor(width * (max(target_w / width, target_h / height) + 1e-8)))
        scaled_h = int(np.floor(height * (max(target_w / width, target_h / height) + 1e-8)))
        crop_x = (scaled_w - target_w) // 2
        crop_y = (scaled_h - target_h) // 2
        assert crop_x >= 0 and crop_y >= 0
        tensors = []
        for image in images:
            pil = Image.fromarray(image).convert("RGB")
            resample = (
                Image.Resampling.LANCZOS
                if scaled_w < width or scaled_h < height
                else Image.Resampling.BICUBIC
            )
            pil = pil.resize((scaled_w, scaled_h), resample=resample)
            pil = pil.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))
            tensors.append(self._image_normalizer(pil))
        return torch.stack(tensors), FrameTransform(
            (target_h, target_w),
            (scaled_h, scaled_w),
            scaled_w / width,
            scaled_h / height,
            (crop_x, crop_y),
        )

    def _make_view(self, image: torch.Tensor, idx: int) -> dict:
        """Wrap one normalized frame as an Any4D model input view."""
        return {
            "img": image[None],
            "true_shape": np.int32([image.shape[1:]]),
            "idx": idx,
            "instance": str(idx),
            "data_norm_type": ["dinov2"],
        }

    def _run_source_frame(
            self,
            images_t: torch.Tensor,
            source_t: int,
            target_ts: list[int],
    ) -> dict:
        """Run the source frame against all targets, in chunks of at most
        ``MAX_TARGETS_PER_PASS`` targets per forward pass.

        One pass over a whole 600-frame view needs >95 GB; chunking bounds the
        joint context per pass (Any4D is trained on far fewer views than that
        anyway). Outputs are renumbered so ``pred{k}`` still indexes
        ``target_ts[k - 2]`` for the caller; ``pred1`` is the source from the
        first chunk.
        """
        max_targets = MAX_TARGETS_PER_PASS
        if max_targets <= 0 or len(target_ts) <= max_targets:
            return self._run_source_frame_single(images_t, source_t, target_ts)
        merged: dict = {}
        for start in range(0, len(target_ts), max_targets):
            chunk = target_ts[start:start + max_targets]
            out = self._run_source_frame_single(images_t, source_t, chunk)
            if not merged:
                merged["pred1"] = out["pred1"]
                merged.update({k: v for k, v in out.items() if not k.startswith("pred")})
            for local_idx in range(len(chunk)):
                merged[f"pred{start + local_idx + 2}"] = out[f"pred{local_idx + 2}"]
            del out
            torch.cuda.empty_cache()
        return merged

    def _run_source_frame_single(
            self,
            images_t: torch.Tensor,
            source_t: int,
            target_ts: list[int],
    ) -> dict:
        """Run Any4D with one source frame against all target frames."""
        assert self._model is not None
        assert self._loss_of_one_batch_multi_view is not None
        views = [self._make_view(images_t[source_t], 0)]
        views.extend(
            self._make_view(images_t[target_t], idx + 1)
            for idx, target_t in enumerate(target_ts)
        )
        with torch.inference_mode():
            return self._loss_of_one_batch_multi_view(
                views,
                self._model,
                criterion=None,
                device=torch.device("cuda"),
                use_amp=True,
                amp_dtype="bf16",
            )

    def _sample_map(self, values: torch.Tensor, xy: np.ndarray) -> torch.Tensor:
        """Sample a dense ``(H, W, C)`` map at the nearest model-space pixel.

        These maps hold 3D points and scene flow; bilinear sampling would blend
        foreground and background values across depth/motion edges into
        off-surface points, so each query takes its nearest pixel instead.
        """
        height, width = values.shape[:2]
        out = torch.full(
            (xy.shape[0], values.shape[-1]),
            float("nan"),
            dtype=values.dtype,
            device=values.device,
        )
        x = xy[:, 0]
        y = xy[:, 1]
        valid = (x >= -0.5) & (x < width - 0.5) & (y >= -0.5) & (y < height - 0.5)
        if np.any(valid):
            valid_ids = torch.from_numpy(np.flatnonzero(valid)).to(values.device)
            xs = (
                torch.from_numpy(np.clip(np.rint(x[valid]), 0, width - 1))
                .long()
                .to(values.device)
            )
            ys = (
                torch.from_numpy(np.clip(np.rint(y[valid]), 0, height - 1))
                .long()
                .to(values.device)
            )
            out[valid_ids] = values[ys, xs]
        return out

    def _model_to_original_xy(self, xy: np.ndarray, transform: FrameTransform) -> np.ndarray:
        """Map model-space pixels back to native image coordinates."""
        out = xy.astype(np.float32, copy=True)
        out[:, 0] = (out[:, 0] + transform.crop_xy[0] + 0.5) / transform.scale_x - 0.5
        out[:, 1] = (out[:, 1] + transform.crop_xy[1] + 0.5) / transform.scale_y - 0.5
        return out

    def _fill_reconstruction_sidecar(
            self,
            pred: dict,
            transform: FrameTransform,
            estimated_depth: np.ndarray,
            estimated_intrinsics: np.ndarray,
            estimated_extrinsics_w2c: np.ndarray,
            view_id: int,
            frame_t: int,
    ) -> None:
        """Write one frame's depth, intrinsics, and pose into the sidecars."""
        assert self._quaternion_to_rotation_matrix is not None
        assert self._recover_intrinsics is not None
        pts_cam = pred["pts3d_cam"][0].float()
        depth_model = pts_cam[..., 2].detach().cpu().numpy()
        target_h, target_w = estimated_depth.shape[2:]
        model_h, model_w = transform.model_hw
        scaled_h, scaled_w = transform.scaled_hw
        crop_x, crop_y = transform.crop_xy
        scaled_depth = np.zeros((scaled_h, scaled_w), dtype=np.float32)
        scaled_valid = np.zeros((scaled_h, scaled_w), dtype=np.uint8)
        scaled_depth[crop_y:crop_y + model_h, crop_x:crop_x + model_w] = (
            depth_model.astype(np.float32)
        )
        scaled_valid[crop_y:crop_y + model_h, crop_x:crop_x + model_w] = 1
        resized = Image.fromarray(scaled_depth, mode="F").resize(
            (target_w, target_h),
            resample=Image.Resampling.BILINEAR,
        )
        resized_valid = Image.fromarray(scaled_valid).resize(
            (target_w, target_h),
            resample=Image.Resampling.NEAREST,
        )
        estimated_depth[view_id, frame_t] = np.where(
            np.asarray(resized_valid, dtype=bool),
            np.asarray(resized, dtype=np.float32),
            0.0,
        )

        intrinsics = (
            self._recover_intrinsics(pred["ray_directions"][0])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        intrinsics[0, 0] /= transform.scale_x
        intrinsics[1, 1] /= transform.scale_y
        intrinsics[0, 2] = (
            (intrinsics[0, 2] + transform.crop_xy[0] + 0.5)
            / transform.scale_x
            - 0.5
        )
        intrinsics[1, 2] = (
            (intrinsics[1, 2] + transform.crop_xy[1] + 0.5)
            / transform.scale_y
            - 0.5
        )
        estimated_intrinsics[view_id, frame_t] = intrinsics

        rotation = (
            self._quaternion_to_rotation_matrix(pred["cam_quats"][0])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        translation = pred["cam_trans"][0].detach().cpu().numpy().astype(np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = translation
        estimated_extrinsics_w2c[view_id, frame_t] = np.linalg.inv(c2w)

    def _pred_for_frame(
            self,
            output: dict,
            source_t: int,
            target_ts: list[int],
            frame_t: int,
    ) -> dict:
        """Select one target frame's prediction dict from a model output."""
        if frame_t == source_t:
            return output["pred1"]
        return output[f"pred{target_ts.index(frame_t) + 2}"]

    def _source_to_reference_sim3(
            self,
            output: dict,
            source_t: int,
            target_ts: list[int],
            reference_output: dict,
            reference_t: int,
            reference_target_ts: list[int],
    ):
        """Align one source-frame reconstruction to the t=0 reference."""
        if source_t == reference_t:
            return (
                1.0,
                np.eye(3, dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                0.0,
                0,
            )

        num_frames = len(reference_target_ts) + 1
        source_points = []
        reference_points = []
        for frame_t in range(num_frames):
            source_pred = self._pred_for_frame(output, source_t, target_ts, frame_t)
            reference_pred = self._pred_for_frame(
                reference_output,
                reference_t,
                reference_target_ts,
                frame_t,
            )
            source_world = source_pred["pts3d"][0].detach().float().cpu().numpy()
            reference_world = reference_pred["pts3d"][0].detach().float().cpu().numpy()
            # Correspondences come from the model's own predictions only; GT
            # depth/foreground validity must not influence an RGB-only method.
            keep = np.flatnonzero(
                np.isfinite(source_world).all(axis=-1).reshape(-1)
                & np.isfinite(reference_world).all(axis=-1).reshape(-1)
            )
            if keep.size > 2048:
                keep = keep[:: keep.size // 2048]
            if keep.size:
                source_points.append(source_world.reshape(-1, 3)[keep])
                reference_points.append(reference_world.reshape(-1, 3)[keep])
        assert source_points
        source_world = np.concatenate(source_points, axis=0)
        reference_world = np.concatenate(reference_points, axis=0)
        if source_world.shape[0] > 8192:
            stride = int(np.ceil(source_world.shape[0] / 8192))
            source_world = source_world[::stride]
            reference_world = reference_world[::stride]
        assert source_world.shape[0] >= 32
        scale, rotation, translation = align_umeyama(model=reference_world, data=source_world)
        rotation = rotation.astype(np.float32)
        translation = translation.astype(np.float32)
        aligned = float(scale) * (source_world @ rotation.T) + translation
        squared_errors = np.sum((aligned - reference_world) ** 2, axis=-1)
        rmse = float(np.sqrt(np.mean(squared_errors)))
        return float(scale), rotation, translation, rmse, int(source_world.shape[0])

    @staticmethod
    def _offload_output(output: dict) -> dict:
        """Move every tensor in a model output dict to CPU in place.

        Two resident multi-view output dicts do not fit next to a long-sequence
        forward on one GPU; consumers upload the slices they read.
        """
        for key, value in output.items():
            if torch.is_tensor(value):
                output[key] = value.detach().cpu()
            elif isinstance(value, dict):
                Any4DPredictor._offload_output(value)
        return output

    @staticmethod
    def _apply_sim3(
            points: torch.Tensor,
            scale: float,
            rotation: np.ndarray,
            translation: np.ndarray,
    ) -> torch.Tensor:
        """Apply a Sim(3) to row-vector points on the model's device."""
        rot = torch.as_tensor(rotation, dtype=points.dtype, device=points.device)
        trans = torch.as_tensor(translation, dtype=points.dtype, device=points.device)
        return float(scale) * (points @ rot.T) + trans

    def _world_to_camera_and_project(
            self,
            pred: dict,
            points_world: torch.Tensor,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Transform reference-world points to camera space and pixels.

        The math must run on the GPU with the exact prediction bits, so
        CPU-offloaded pred tensors are uploaded here; ``.cuda()`` is a no-op
        for tensors that never left the device.
        """
        rotation = self._quaternion_to_rotation_matrix(pred["cam_quats"][0].cuda())
        translation = pred["cam_trans"][0].cuda().float()
        points_cam = (points_world - translation) @ rotation
        intrinsics = self._recover_intrinsics(pred["ray_directions"][0].cuda()).float()
        z = points_cam[:, 2].clamp(min=1e-6)
        projected = torch.stack(
            [
                intrinsics[0, 0] * points_cam[:, 0] / z + intrinsics[0, 2],
                intrinsics[1, 1] * points_cam[:, 1] / z + intrinsics[1, 2],
            ],
            dim=-1,
        )
        return points_cam, projected.detach().cpu().numpy().astype(np.float32)


    # ------------------------------------------------------------------
    # Windowed inference for long views (shared scheme, see windowed.py).
    # Any4D's released inference reconstructs a whole view against one source
    # frame in a single forward (memory grows with the target count, ~58 GB at
    # 135 frames for a 288x512 view), so a view whose frames times pixels exceeds
    # SINGLE_PASS_PIXEL_BUDGET does not fit a 95 GB GPU and is processed in
    # overlapping windows whose first frame is the window's
    # source frame, chained with Sim(3) on shared frames and tracked across
    # handovers on the window's first/last image. Within a window the model runs
    # exactly as released.
    SINGLE_PASS_PIXEL_BUDGET = 30_000_000  # frames * height * width (benchmark resolution)
    # A window must itself fit one forward pass, so its frame count is the pixel
    # budget divided by the per-frame area; windows advance by half their span.
    WINDOW_MAX_LEN = 256   # cap for low-resolution views so few frames stay few windows
    WINDOW_MIN_LEN = 32    # floor so the overlap always spans the chaining fit

    def _dense_trajectory(self, source_output: dict, source_t: int, target_ts: list[int], frames: list[int]) -> np.ndarray:
        """[len(frames), h, w, 3] positions of the source frame's pixels at ``frames``
        (source point map + the released scene_flow field), in the source frame."""
        base = source_output["pred1"]["pts3d"][0].float().cuda()
        out = np.zeros((len(frames), *base.shape[:2], 3), dtype=np.float32)
        for i, frame_t in enumerate(frames):
            if frame_t == source_t:
                out[i] = base.detach().cpu().numpy()
            else:
                flow = source_output[f"pred{target_ts.index(frame_t) + 2}"]["scene_flow"][0].float().cuda()
                out[i] = (base + flow).detach().cpu().numpy()
        return out

    def _camera_from_pred(self, pred: dict) -> tuple[np.ndarray, np.ndarray]:
        """(c2w [4,4], intrinsics [3,3] in the model raster) of one target prediction."""
        rotation = self._quaternion_to_rotation_matrix(pred["cam_quats"][0].cuda()).detach().cpu().numpy().astype(np.float32)
        translation = pred["cam_trans"][0].cuda().float().detach().cpu().numpy().astype(np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = translation
        intrinsics = self._recover_intrinsics(pred["ray_directions"][0].cuda()).float().detach().cpu().numpy().astype(np.float32)
        return c2w, intrinsics

    def _align_outputs_on_frames(self, src_output, src_t, src_targets, dst_output, dst_t, dst_targets, frames):
        """Sim(3) aligning ``src_output`` to ``dst_output`` over the point maps of
        the given absolute ``frames`` (both outputs cover the same window).

        Same fit as :meth:`_source_to_reference_sim3` but indexed by an explicit
        frame list, so it works for windows whose frames are not ``0..N-1``.
        """
        src_pts, dst_pts = [], []
        for frame_t in frames:
            sp = self._pred_for_frame(src_output, src_t, src_targets, frame_t)["pts3d"][0].detach().float().cpu().numpy()
            dp = self._pred_for_frame(dst_output, dst_t, dst_targets, frame_t)["pts3d"][0].detach().float().cpu().numpy()
            keep = np.flatnonzero(np.isfinite(sp).all(-1).reshape(-1) & np.isfinite(dp).all(-1).reshape(-1))
            if keep.size > 2048:
                keep = keep[:: keep.size // 2048]
            if keep.size:
                src_pts.append(sp.reshape(-1, 3)[keep]); dst_pts.append(dp.reshape(-1, 3)[keep])
        assert src_pts
        src = np.concatenate(src_pts, 0); dst = np.concatenate(dst_pts, 0)
        if src.shape[0] > 8192:
            stride = int(np.ceil(src.shape[0] / 8192)); src = src[::stride]; dst = dst[::stride]
        assert src.shape[0] >= 32
        scale, rotation, translation = align_umeyama(model=dst, data=src)
        return float(scale), rotation.astype(np.float32), translation.astype(np.float32)

    def _window_run(self, images_t: torch.Tensor, start: int, end: int, query_pixels_by_frame: dict):
        """One window: source = first frame, released forwards only -> WindowRun."""
        from tapvidmv.tapvidmv_baselines.windowed import WindowRun, _pointmap_reprojection_residuals
        frames = list(range(start, end + 1))
        length = len(frames)
        ref_targets = [t for t in frames if t != start]
        ref = self._run_source_frame(images_t, start, ref_targets)
        pts3d_own = np.zeros((length, *ref["pred1"]["pts3d"][0].shape[:2], 3), dtype=np.float32)
        c2w = np.zeros((length, 4, 4), dtype=np.float32)
        intrinsics = np.zeros((length, 3, 3), dtype=np.float32)
        for i, frame_t in enumerate(frames):
            pred = self._pred_for_frame(ref, start, ref_targets, frame_t)
            pts3d_own[i] = pred["pts3d"][0].float().cuda().detach().cpu().numpy()
            c2w[i], intrinsics[i] = self._camera_from_pred(pred)
        traj_first = self._dense_trajectory(ref, start, ref_targets, frames)
        # Trajectory field anchored at the window's last image (one extra released forward).
        last_targets = [t for t in frames if t != end]
        last = self._offload_output(self._run_source_frame(images_t, end, last_targets))
        scale, rot, trans = self._align_outputs_on_frames(last, end, last_targets, ref, start, ref_targets, frames)
        traj_last = self._dense_trajectory(last, end, last_targets, frames)
        traj_last = (float(scale) * (traj_last.reshape(-1, 3) @ rot.T) + trans).reshape(traj_last.shape).astype(np.float32)
        del last
        torch.cuda.empty_cache()
        query_samples = {}
        for frame_t, pixels in query_pixels_by_frame.items():
            if frame_t == start:
                src, src_targets, s_scale, s_rot, s_trans = ref, ref_targets, 1.0, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
            else:
                src_targets = [t for t in frames if t != frame_t]
                src = self._offload_output(self._run_source_frame(images_t, frame_t, src_targets))
                s_scale, s_rot, s_trans = self._align_outputs_on_frames(src, frame_t, src_targets, ref, start, ref_targets, frames)
            base = self._sample_map(src["pred1"]["pts3d"][0].float().cuda(), pixels)
            seg = np.zeros((length, pixels.shape[0], 3), dtype=np.float32)
            for i, t in enumerate(frames):
                pts = base if t == frame_t else base + self._sample_map(src[f"pred{src_targets.index(t) + 2}"]["scene_flow"][0].float().cuda(), pixels)
                seg[i] = self._apply_sim3(pts, s_scale, s_rot, s_trans).detach().cpu().numpy()
            query_samples[frame_t] = seg
            if src is not ref:
                del src
                torch.cuda.empty_cache()
        del ref
        torch.cuda.empty_cache()
        return WindowRun(start=start, end=end, pts3d=pts3d_own, traj_first=traj_first, traj_last=traj_last, c2w=c2w,
                         intrinsics=intrinsics, camera_residuals=_pointmap_reprojection_residuals(pts3d_own, c2w, intrinsics),
                         query_samples=query_samples)

    def _predict_view_windowed(self, images_t: torch.Tensor, transform, xy_model: np.ndarray, query_t: np.ndarray,
                               view_track_ids: np.ndarray, num_frames: int, height: int, width: int):
        """Per-view windowed tracking; returns (tracks_cam [T,nq,3], tracks_xy_model [T,nq,2], w2c [T,4,4], intr_model [T,3,3], depth_model [T,h,w])."""
        from tapvidmv.tapvidmv_baselines.windowed import (
            _windows_strided, chain_windows, track_query_group, assemble_view_geometry, project_to_raster,
            handover_from_fields, primary_window_index,
        )
        # _windows_strided needs window_len and stride both even, so window_len
        # is a multiple of 4 (its half, the stride, then stays even).
        window_len = min(self.WINDOW_MAX_LEN, max(self.WINDOW_MIN_LEN, self.SINGLE_PASS_PIXEL_BUDGET // (height * width)))
        window_len = (window_len // 4) * 4
        windows = _windows_strided(num_frames, window_len, window_len // 2)
        qt = query_t[view_track_ids]
        query_frames = np.unique(qt)
        print(f"Any4D windowed view: frames={num_frames} windows={len(windows)} queries={view_track_ids.size}", flush=True)
        runs = []
        for window_index, (start, end) in enumerate(windows):
            pixels_by_frame = {int(f): xy_model[view_track_ids[qt == f]] for f in query_frames if primary_window_index(windows, int(f)) == window_index}
            runs.append(self._window_run(images_t, start, end, pixels_by_frame))
        sim3_to_view = chain_windows(runs, 0, [])
        w2c, intr_model, depth_model, _pm = assemble_view_geometry(runs, sim3_to_view, windows, num_frames)
        tracks_view = np.full((num_frames, view_track_ids.size, 3), np.nan, dtype=np.float32)
        for f in query_frames:
            local_ids = np.flatnonzero(qt == f)
            tracks_view[:, local_ids] = track_query_group(runs, sim3_to_view, windows, int(f), local_ids.size, num_frames, project_to_raster, handover_from_fields)
        tracks_cam = np.einsum("tij,tnj->tni", w2c[:, :3, :3], tracks_view) + w2c[:, None, :3, 3]
        z = tracks_cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(z > 0, intr_model[:, None, 0, 0] * tracks_cam[..., 0] / z + intr_model[:, None, 0, 2], np.nan)
            y = np.where(z > 0, intr_model[:, None, 1, 1] * tracks_cam[..., 1] / z + intr_model[:, None, 1, 2], np.nan)
        return tracks_cam.astype(np.float32), np.stack([x, y], axis=-1).astype(np.float32), w2c, intr_model, depth_model

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Propagate each query group with scene flow and save camera tracks."""
        assert torch.cuda.is_available()
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        height, width = sequence.views[0].images.shape[1:3]
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        estimated_depth = np.zeros((num_views, num_frames, height, width), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)
        query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
        query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)

        for view_id, view in enumerate(sequence.views):
            assert view.images.shape[1:3] == (height, width)
            images_t, transform = self._preprocess_images(view.images)
            images_t = images_t.pin_memory()
            view_track_ids = np.flatnonzero(query_v == view_id)
            xy_model = sequence.queries_xytv[:, :2].astype(np.float32, copy=True)
            xy_model[:, 0] = (
                (xy_model[:, 0] + 0.5) * transform.scale_x
                - 0.5
                - transform.crop_xy[0]
            )
            xy_model[:, 1] = (
                (xy_model[:, 1] + 0.5) * transform.scale_y
                - 0.5
                - transform.crop_xy[1]
            )
            if num_frames * height * width > self.SINGLE_PASS_PIXEL_BUDGET:
                # Released single-forward inference does not fit this view;
                # use the windowed scheme.
                w_tracks_cam, w_tracks_xy, w_w2c, w_intr, w_depth = self._predict_view_windowed(
                    images_t, transform, xy_model, query_t, view_track_ids, num_frames, height, width
                )
                if view_track_ids.size:
                    tracks_cam[:, view_track_ids, view_id] = w_tracks_cam
                    for t in range(num_frames):
                        tracks_xy[t, view_track_ids, view_id] = self._model_to_original_xy(w_tracks_xy[t], transform)
                estimated_extrinsics_w2c[view_id] = w_w2c
                model_h, model_w = transform.model_hw
                scaled_h, scaled_w = transform.scaled_hw
                crop_x, crop_y = transform.crop_xy
                for t in range(num_frames):
                    scaled_depth = np.zeros((scaled_h, scaled_w), dtype=np.float32)
                    scaled_valid = np.zeros((scaled_h, scaled_w), dtype=np.uint8)
                    scaled_depth[crop_y:crop_y + model_h, crop_x:crop_x + model_w] = np.nan_to_num(w_depth[t], nan=0.0)
                    scaled_valid[crop_y:crop_y + model_h, crop_x:crop_x + model_w] = 1
                    resized = Image.fromarray(scaled_depth, mode="F").resize((width, height), resample=Image.Resampling.BILINEAR)
                    resized_valid = Image.fromarray(scaled_valid).resize((width, height), resample=Image.Resampling.NEAREST)
                    estimated_depth[view_id, t] = np.where(np.asarray(resized_valid, dtype=bool), np.asarray(resized, dtype=np.float32), 0.0)
                    intr = w_intr[t].copy()
                    intr[0, 0] /= transform.scale_x
                    intr[1, 1] /= transform.scale_y
                    intr[0, 2] = (w_intr[t][0, 2] + crop_x + 0.5) / transform.scale_x - 0.5
                    intr[1, 2] = (w_intr[t][1, 2] + crop_y + 0.5) / transform.scale_y - 0.5
                    estimated_intrinsics[view_id, t] = intr
                continue
            reference_t = 0
            reference_target_ts = [
                target_t for target_t in range(num_frames)
                if target_t != reference_t
            ]
            reference_output = self._run_source_frame(images_t, reference_t, reference_target_ts)
            self._fill_reconstruction_sidecar(
                reference_output["pred1"],
                transform,
                estimated_depth,
                estimated_intrinsics,
                estimated_extrinsics_w2c,
                view_id,
                reference_t,
            )
            for pred_idx, target_t in enumerate(reference_target_ts, start=2):
                self._fill_reconstruction_sidecar(
                    reference_output[f"pred{pred_idx}"],
                    transform,
                    estimated_depth,
                    estimated_intrinsics,
                    estimated_extrinsics_w2c,
                    view_id,
                    target_t,
                )
            self._offload_output(reference_output)
            torch.cuda.empty_cache()

            for source_t in np.unique(query_t[view_track_ids]):
                source_t = int(source_t)
                target_ts = [target_t for target_t in range(num_frames) if target_t != source_t]
                output = (
                    reference_output
                    if source_t == reference_t
                    else self._offload_output(self._run_source_frame(images_t, source_t, target_ts))
                )
                alignment = self._source_to_reference_sim3(
                    output,
                    source_t,
                    target_ts,
                    reference_output,
                    reference_t,
                    reference_target_ts,
                )
                scale, rotation, translation = alignment[:3]

                source_query_ids = view_track_ids[query_t[view_track_ids] == source_t]
                assert source_query_ids.size > 0
                source_xy = xy_model[source_query_ids]
                source_pts_world = self._sample_map(output["pred1"]["pts3d"][0].float().cuda(), source_xy)
                source_pts_world_ref = self._apply_sim3(
                    source_pts_world,
                    scale,
                    rotation,
                    translation,
                )
                reference_pred = self._pred_for_frame(
                    reference_output,
                    reference_t,
                    reference_target_ts,
                    source_t,
                )
                source_pts_cam, source_xy_next = self._world_to_camera_and_project(
                    reference_pred,
                    source_pts_world_ref,
                )
                valid_source = (
                    torch.isfinite(source_pts_cam).all(dim=-1)
                    & torch.isfinite(source_pts_world).all(dim=-1)
                    & (source_pts_cam[:, 2] > 0.0)
                ).detach().cpu().numpy()
                tracks_cam[source_t, source_query_ids, view_id] = (
                    source_pts_cam.detach().cpu().numpy().astype(np.float32)
                )
                tracks_xy[source_t, source_query_ids[valid_source], view_id] = (
                    self._model_to_original_xy(source_xy_next[valid_source], transform)
                )
                for pred_idx, target_t in enumerate(target_ts, start=2):
                    pred = output[f"pred{pred_idx}"]
                    pts_world = source_pts_world + self._sample_map(
                        pred["scene_flow"][0].float().cuda(),
                        source_xy,
                    )
                    pts_world = self._apply_sim3(
                        pts_world,
                        scale,
                        rotation,
                        translation,
                    )
                    camera_pred = self._pred_for_frame(
                        reference_output,
                        reference_t,
                        reference_target_ts,
                        target_t,
                    )
                    pts_cam, xy_next = self._world_to_camera_and_project(camera_pred, pts_world)
                    tracks_cam[target_t, source_query_ids, view_id] = (
                        pts_cam.detach().cpu().numpy().astype(np.float32)
                    )
                    tracks_xy[target_t, source_query_ids, view_id] = (
                        self._model_to_original_xy(xy_next, transform)
                    )

                if output is not reference_output:
                    del output
                    torch.cuda.empty_cache()
            del reference_output
            torch.cuda.empty_cache()

        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=None,
            supports_cross_view_tracking=False,
            visibility_perview=None,
            visibility_global=None,
            estimated_depth=estimated_depth,
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics_w2c,
        )
