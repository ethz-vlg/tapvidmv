"""Standalone and reconstruction-scaled St4RTrack predictors for TAPVid-MV.

St4RTrack (https://github.com/HavenFeng/St4RTrack) is a DUSt3R-based monocular
model: given one view's RGB video and an anchor frame, it predicts, for every
frame t, the anchor pixels' 3D positions at time t in the anchor camera's
coordinate frame, up to one unknown global scale. Sampling a fixed anchor
pixel across the per-frame maps traces that scene point's 3D trajectory.
Upstream confirms ``pred1['pts3d']`` is this tracking branch (the training
loss supervises it against trajectory point clouds and the upstream tracking
benchmark gathers it); ``pred2['pts3d_in_other_view']`` is the reconstruction
branch and must not be used for tracks.

Two protocols are exposed:

* ``st4rtrack`` — completely standalone (RGB-only). Each query group is
  tracked in its query view, anchored at its query frame. No dataset cameras
  are consumed: intrinsics are fitted from the model's own anchor-frame point
  map and per-frame poses come from PnP on the reconstruction branch of one
  frame-0 pass, both via the upstream camera solver (the paper's Sec. 3
  recipe). Each anchor trajectory is brought to the frame-0 pass's scale
  (ratio of the two passes' depth maps of the anchor frame) and moved by the
  fitted cameras from the anchor camera frame into every frame's own camera
  frame, so camera-space tracks follow the benchmark's per-frame camera
  convention at one scale per view, which the evaluator's camera-space depth
  scalings absorb. Only the query view is scored
  (``supports_cross_view_tracking=False``).
* ``reconstruction__st4rtrack`` / ``reconstruction__st4rtrack__vggt_omega`` —
  multi-view adapted through a geometry source (GT RGB-D or the shared
  VGGT-Omega reconstruction). The source supplies the metric scale and the
  cameras that lift each anchor trajectory into the source world frame and
  reproject it into every view. With the VGGT-Omega source, the saved
  extrinsics define the world frame of the world-space tracks.

The checkpoint runs frozen and feed-forward (no upstream test-time PnP
adaptation), so this does not reproduce the paper's adapted numbers.

Environment setup (clone the upstream repo next to this workspace, or point
ST4RTRACK_ROOT at it; download the sequence checkpoint into
``checkpoints/st4rtrack_seq`` as described in the README):
```sh
git clone https://github.com/HavenFeng/St4RTrack.git St4RTrack
```
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.tapvidmv_baselines.st4rtrack.anchor_scale import anchor_pass_scale
from tapvidmv.predictors.reconstruction_sources import (
    RECONSTRUCTION_SOURCES,
    ReconstructionSource,
    load_reconstruction_source,
)

ST4RTRACK_HF_MODEL = "yupengchengg147/St4RTrack"
ST4RTRACK_CHECKPOINT_DIR = Path("checkpoints/st4rtrack_seq")


def _resolve_st4rtrack_root() -> Path:
    """Locate the upstream St4RTrack checkout.

    Returns:
        Absolute path to the St4RTrack repository. Tries ``ST4RTRACK_ROOT``,
        then ``St4RTrack`` relative to the current working directory, then the
        workspace root that contains this package (``<workspace>/St4RTrack``).
    """
    candidates = []
    env_root = os.environ.get("ST4RTRACK_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path("St4RTrack"))
    # wrapper.py -> st4rtrack -> tapvidmv_baselines -> tapvidmv -> <workspace>
    candidates.append(Path(__file__).resolve().parents[3] / "St4RTrack")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise AssertionError(
        "St4RTrack checkout not found. Set ST4RTRACK_ROOT to the official "
        f"St4RTrack repository path. Tried: {[str(c) for c in candidates]}"
    )


def make_st4rtrack_images_landscape(st4r_images: list[dict]) -> list[dict]:
    """Keep St4RTrack tensors landscape while preserving original true_shape."""
    for image_dict in st4r_images:
        if image_dict["img"].shape[-2] <= image_dict["img"].shape[-1]:
            continue
        # ManyAR_PatchEmbed expects the tensor canvas to be landscape and uses
        # true_shape to recover whether the original image was portrait.
        image_dict["img"] = image_dict["img"].swapaxes(-1, -2).contiguous()
        image_dict["mask"] = image_dict["mask"].swapaxes(-1, -2).contiguous()
        image_dict["dynamic_mask"] = image_dict["dynamic_mask"].swapaxes(-1, -2).contiguous()
    return st4r_images


class _St4RTrackBase:
    """Shared model loading, inference, and point-map sampling."""

    def __init__(self, image_size: int = 512, batch_size: int = 4):
        """Configure upstream image size, batch size, and lazy model state."""
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self._model = None
        self._inference = None
        self._load_images = None

    def _load_model(self):
        """Locate the pinned checkout/checkpoint and load St4RTrack once."""
        assert torch.cuda.is_available()
        if self._model is not None:
            return self._model
        root = _resolve_st4rtrack_root()
        for path in (root, root / "croco"):
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
        from dust3r.inference import inference
        from dust3r.model import AsymmetricCroCo3DStereo
        from dust3r.utils.image import load_images

        checkpoint_candidates = [
            ST4RTRACK_CHECKPOINT_DIR,
            Path(__file__).resolve().parents[3] / ST4RTRACK_CHECKPOINT_DIR,
        ]
        checkpoint_dir = next((path for path in checkpoint_candidates if path.exists()), None)
        assert checkpoint_dir is not None, (
            "St4RTrack checkpoint directory not found. Run the README checkpoint "
            f"download first. Tried: {[str(path) for path in checkpoint_candidates]}"
        )
        assert (checkpoint_dir / "config.json").exists()
        assert (checkpoint_dir / "model.safetensors").exists()
        self._inference = inference
        self._load_images = load_images
        self._model = AsymmetricCroCo3DStereo.from_pretrained(str(checkpoint_dir)).cuda().eval()
        return self._model

    def _load_view_images(self, view: dataloading.ViewData, num_frames: int) -> list[dict]:
        """Preprocess one view's video into St4RTrack image dicts."""
        frames = [Image.fromarray(np.asarray(view.images[t], dtype=np.uint8)) for t in range(num_frames)]
        st4r_images = self._load_images(
            frames,
            size=self.image_size,
            square_ok=True,
            verbose=False,
            crop=False,
            num_frames=num_frames,
        )
        return make_st4rtrack_images_landscape(st4r_images)

    def _run_anchor(self, st4r_images, anchor_frame: int) -> np.ndarray:
        """Run St4RTrack anchored at one frame; return its tracked point map.

        Returns:
            ``points_cam`` as a CPU NumPy array of shape ``[T, ph, pw, 3]`` in
            the anchor camera frame and at the model's processed resolution
            ``(ph, pw)``. ``points_cam[t]`` is the tracked position of the
            anchor's scene points at frame ``t``. St4RTrack's per-pixel
            confidence is deliberately not returned: it is not a reliable
            visibility signal (it is finite almost everywhere).
        """
        with torch.inference_mode():
            outputs = self._inference(
                st4r_images,
                self._model,
                "cuda",
                batch_size=self.batch_size,
                verbose=False,
                anchor_view=int(anchor_frame),
            )
        points_cam = torch.cat([out["pred1"]["pts3d"] for out in outputs], dim=0).float().cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return points_cam.astype(np.float32)

    def _sample_cam(
            self,
            points_cam: np.ndarray,
            sample_xy: np.ndarray,
            view: dataloading.ViewData,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample the anchor-camera point map at fixed pixels (no lift).

        Args:
            points_cam: ``[T, ph, pw, 3]`` anchor-camera point map (up to scale).
            sample_xy: ``[M, 2]`` native-resolution pixel per track (held fixed
                across frames per the anchor's correspondence grid).
            view: The view providing native resolution.

        Returns:
            ``(track_cam, in_bounds)`` of shapes ``[T, M, 3]`` and ``[M]`` —
            points still in the anchor camera frame; ``in_bounds`` flags whether
            each query pixel sampled inside the processed frame.
        """
        processed_h, processed_w = int(points_cam.shape[1]), int(points_cam.shape[2])
        height, width = view.image_hw
        # Match upstream St4RTrack's TAPVid-3D evaluator: scale native query
        # pixels into the processed pointmap grid, then use integer array
        # indexing. Rounding instead of truncating can move a query to the next
        # pixel/patch and is especially damaging near depth discontinuities.
        xs_f = sample_xy[:, 0] * (processed_w / width)
        ys_f = sample_xy[:, 1] * (processed_h / height)
        in_bounds = (xs_f >= 0.0) & (xs_f < processed_w) & (ys_f >= 0.0) & (ys_f < processed_h)
        xs = np.clip(xs_f.astype(np.int64), 0, processed_w - 1)
        ys = np.clip(ys_f.astype(np.int64), 0, processed_h - 1)
        return points_cam[:, ys, xs], in_bounds


def run_anchor_full(predictor: "_St4RTrackBase", st4r_images, anchor_frame: int):
    """One anchor pass keeping both branches (``_run_anchor`` keeps only pred1)."""
    with torch.inference_mode():
        outputs = predictor._inference(
            st4r_images,
            predictor._model,
            "cuda",
            batch_size=predictor.batch_size,
            verbose=False,
            anchor_view=int(anchor_frame),
        )
    pts3d_track = torch.cat([out["pred1"]["pts3d"] for out in outputs], dim=0).float()
    pts3d_recon = torch.cat(
        [out["pred2"]["pts3d_in_other_view"] for out in outputs], dim=0
    ).float()
    conf_recon = torch.cat([out["pred2"]["conf"] for out in outputs], dim=0).float()
    return pts3d_track, pts3d_recon, conf_recon


def fit_view_geometry(predictor: "_St4RTrackBase", st4r_images):
    """Upstream camera recovery: focal from the anchor frame, poses via PnP.

    One extra anchor pass at frame 0 per view. Returns ``(K_model, w2c,
    depth_model)`` at the model's processed resolution: ``K_model`` ``[3, 3]``,
    ``w2c`` ``[T, 4, 4]`` mapping the anchor camera frame into each frame's
    camera, and ``depth_model`` ``[T, ph, pw]``.
    """
    from dust3r.camera_solver import CameraLoss

    pts3d_track, pts3d_recon, conf_recon = run_anchor_full(predictor, st4r_images, 0)
    solver = CameraLoss()
    K = solver.intrinsics_solver({"pts3d": pts3d_track.cuda()})
    w2c = solver.pose_solver(
        K,
        {"pts3d_in_other_view": pts3d_recon.cuda(), "conf": conf_recon.cuda()},
    )
    w2c = w2c.detach().cpu().to(torch.float64)
    # The LM solver builds rotations from quaternions, so the blocks are
    # orthonormal up to float drift; renormalize to meet the SE(3) contract.
    rot = w2c[:, :3, :3]
    u, _, vt = torch.linalg.svd(rot)
    flip = torch.linalg.det(u @ vt) < 0
    u[flip, :, -1] *= -1
    w2c[:, :3, :3] = u @ vt
    points = pts3d_recon.cpu().to(torch.float64)
    cam = torch.einsum("tij,thwj->thwi", w2c[:, :3, :3], points) + w2c[:, None, None, :3, 3]
    depth_model = cam[..., 2].float()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return K[0].detach().cpu().numpy().astype(np.float64), w2c.numpy(), depth_model.numpy()


class St4RTrackPredictor(_St4RTrackBase):
    """Completely standalone St4RTrack: query-view tracks at model scale."""

    name = "st4rtrack"
    requires_depth = False

    def config_dict(self) -> dict:
        """Describe the RGB-only protocol and its dataset inputs."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": "St4RTrack",
            "hf_model": ST4RTRACK_HF_MODEL,
            "checkpoint_dir": str(ST4RTRACK_CHECKPOINT_DIR),
            "image_size": self.image_size,
            "batch_size": self.batch_size,
            "anchor_strategy": "per-query-frame",
            "camera_space_output": (
                "anchor trajectories rescaled to the frame-0 pass and moved into "
                "each frame's camera by the fitted cameras; query view only"
            ),
            "dataset_inputs": (
                "RGB only; intrinsics and per-frame poses are fitted from the "
                "model's own point maps with the upstream camera solver"
            ),
            "visibility": (
                "geometric frustum membership in the query view (no "
                "appearance/occlusion reasoning)"
            ),
            "outputs": "query-view camera-space tracks only; cross-view/world-space metrics are intentionally unsupported",
        }

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Track each query group in its own view and anchor camera frame."""
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views

        queries = sequence.queries_xytv
        query_xy = queries[:, :2].astype(np.float32)
        query_t = np.rint(queries[:, 2]).astype(np.int64)
        query_v = np.rint(queries[:, 3]).astype(np.int64)

        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        height, width = sequence.views[0].image_hw
        estimated_depth = np.zeros((num_views, num_frames, height, width), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)
        estimated_extrinsics[:, :] = np.eye(4, dtype=np.float32)
        debug_rows = ["view_id,anchor_frame,num_tracks,num_oob,anchor_scale,processed_h,processed_w"]

        for view_id in range(num_views):
            view = sequence.views[view_id]
            assert view.image_hw == (height, width)
            view_track_ids = np.flatnonzero(query_v == view_id)
            st4r_images = self._load_view_images(view, num_frames)

            # The model predicts no cameras; fit them from its own point maps
            # (one anchor pass at frame 0) and draw pixel tracks through the
            # fitted intrinsics. The processed grid resizes the native frame,
            # so the intrinsics scale by the resolution ratio per axis.
            K_model, w2c, depth_model = fit_view_geometry(self, st4r_images)
            ph, pw = depth_model.shape[1:3]
            K_native = K_model.copy()
            K_native[0, :] *= width / pw
            K_native[1, :] *= height / ph
            estimated_intrinsics[view_id] = K_native[None].astype(np.float32)
            estimated_extrinsics[view_id] = w2c.astype(np.float32)
            for t in range(num_frames):
                resized = Image.fromarray(depth_model[t], mode="F").resize(
                    (width, height), resample=Image.Resampling.BILINEAR
                )
                estimated_depth[view_id, t] = np.asarray(resized, dtype=np.float32)
            fx, fy = float(K_native[0, 0]), float(K_native[1, 1])
            cx, cy = float(K_native[0, 2]), float(K_native[1, 2])
            if view_track_ids.size == 0:
                continue

            c2w = np.linalg.inv(w2c.astype(np.float64))
            for anchor_frame in np.unique(query_t[view_track_ids]):
                anchor_frame = int(anchor_frame)
                track_ids = view_track_ids[query_t[view_track_ids] == anchor_frame]
                points_cam = self._run_anchor(st4r_images, anchor_frame)
                track_anchor, in_bounds = self._sample_cam(points_cam, query_xy[track_ids], view)

                # Each anchor pass has its own scale. The trajectory's depth in
                # every frame must agree with the frame-0 pass's depth map, which
                # gives the factor to the frame-0 scale (anchor_scale.py); the
                # fitted cameras then move it from the anchor camera frame into
                # every frame's own camera frame, which is what camera-space
                # tracks are.
                relative = np.einsum("tij,jk->tik", w2c.astype(np.float64), c2w[anchor_frame])
                anchor_scale = anchor_pass_scale(track_anchor, relative, estimated_depth[view_id], K_native)
                track_cam = np.einsum(
                    "tij,tnj->tni", relative[:, :3, :3], anchor_scale * track_anchor.astype(np.float64)
                ) + relative[:, None, :3, 3]
                track_cam = track_cam.astype(np.float32)
                tracks_cam[:, track_ids, view_id] = track_cam

                z = track_cam[..., 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = np.where(z > 0.0, fx * track_cam[..., 0] / z + cx, np.nan)
                    y = np.where(z > 0.0, fy * track_cam[..., 1] / z + cy, np.nan)
                tracks_xy[:, track_ids, view_id] = np.stack([x, y], axis=-1)
                debug_rows.append(
                    ",".join(
                        str(value)
                        for value in (
                            view_id,
                            anchor_frame,
                            int(track_ids.size),
                            int((~in_bounds).sum()),
                            f"{anchor_scale:.4f}",
                            int(points_cam.shape[1]),
                            int(points_cam.shape[2]),
                        )
                    )
                )

        if debug_logs_path is not None:
            debug_logs_path.mkdir(parents=True, exist_ok=True)
            (debug_logs_path / "st4rtrack_anchors.csv").write_text("\n".join(debug_rows) + "\n")

        estimated_depth = np.nan_to_num(estimated_depth, nan=0.0, posinf=0.0, neginf=0.0)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            visibility_perview=None,
            tracks_xyz_worldspace=None,
            visibility_global=None,
            supports_cross_view_tracking=False,
            estimated_depth=estimated_depth,
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics,
        )


class St4RTrackReconstructionPredictor(_St4RTrackBase):
    """St4RTrack lifted through a reconstruction source's scale and cameras."""

    def __init__(
            self,
            reconstruction_source: str = "gt",
            cache_root: Path | None = None,
            image_size: int = 512,
            batch_size: int = 4,
    ):
        """Configure the geometry source that adapts St4RTrack to multi-view."""
        super().__init__(image_size=image_size, batch_size=batch_size)
        assert reconstruction_source in RECONSTRUCTION_SOURCES
        assert cache_root is not None
        self.reconstruction_source = reconstruction_source
        self.cache_root = Path(cache_root)
        self.requires_depth = reconstruction_source == "gt"
        self.name = (
            "reconstruction__st4rtrack"
            if reconstruction_source == "gt"
            else f"reconstruction__st4rtrack__{reconstruction_source}"
        )

    def config_dict(self) -> dict:
        """Describe scale recovery, lifting, reprojection, and visibility."""
        config = {
            "predictor_type": "st4rtrack_reconstruction_scaled",
            "predictor_name": self.name,
            "repo": "St4RTrack",
            "hf_model": ST4RTRACK_HF_MODEL,
            "checkpoint_dir": str(ST4RTRACK_CHECKPOINT_DIR),
            "image_size": self.image_size,
            "batch_size": self.batch_size,
            "anchor_strategy": "per-query-frame",
            "reconstruction_source": self.reconstruction_source,
            "cache_root": str(self.cache_root),
            "metric_scale": (
                "per-anchor dense median ||source camera point|| / "
                "||St4RTrack anchor point|| (point map is up to scale)"
            ),
            "world_lift": (
                "x_world = R_src^T (metric_scale * x_cam - t_src) with the "
                "source's anchor-frame camera"
            ),
            "camera_space": "world tracks reprojected into every view via the source cameras",
            "visibility": (
                "geometric frustum membership via the source cameras (no "
                "appearance/occlusion reasoning); global = visible in >=1 view"
            ),
        }
        if self.reconstruction_source != "gt":
            # The evaluator reads this to reuse the exact shared reconstruction
            # for geometry diagnostics instead of duplicated sidecars.
            config["vggt_mode"] = "repo reconstruction source over all timesteps"
        return config

    def _source_metric_scale(
            self,
            anchor_points: np.ndarray,
            anchor_frame: int,
            view_id: int,
            source: ReconstructionSource,
    ) -> float:
        """Estimate the metric scale of one anchor run from the source.

        The source's depth map at the anchor (view, frame) is unprojected into
        that camera's frame on the point-map pixel grid and matched to the
        St4RTrack anchor points by median point-norm ratio.
        """
        anchor_points = anchor_points.astype(np.float32, copy=False)
        processed_h, processed_w = anchor_points.shape[:2]
        native_h, native_w = source.depths.shape[2:]
        depth_map = source.depths[view_id, anchor_frame]
        intrinsics = source.intrinsics[view_id, anchor_frame]

        xs = np.floor((np.arange(processed_w, dtype=np.float32) + 0.5) * native_w / processed_w).astype(np.int64)
        ys = np.floor((np.arange(processed_h, dtype=np.float32) + 0.5) * native_h / processed_h).astype(np.int64)
        xs = np.clip(xs, 0, native_w - 1)
        ys = np.clip(ys, 0, native_h - 1)
        grid_x, grid_y = np.meshgrid(xs, ys)
        depth = depth_map[grid_y, grid_x].astype(np.float32, copy=False)

        pixel_h = np.stack(
            [
                grid_x.astype(np.float32),
                grid_y.astype(np.float32),
                np.ones_like(depth, dtype=np.float32),
            ],
            axis=-1,
        )
        rays = np.einsum("ij,hwj->hwi", np.linalg.inv(intrinsics).astype(np.float32), pixel_h)
        source_cam = (rays * depth[..., None]).reshape(-1, 3)

        pred = anchor_points.reshape(-1, 3)
        source_norm = np.linalg.norm(source_cam, axis=-1)
        pred_norm = np.linalg.norm(pred, axis=-1)
        valid = (
                np.isfinite(pred).all(axis=-1)
                & np.isfinite(depth.reshape(-1))
                & (depth.reshape(-1) > 0.0)
                & (pred[:, 2] > 1e-6)
                & (pred_norm > 1e-6)
                & (source_norm > 1e-6)
        )
        assert np.any(valid), "St4RTrack source metric scale has no valid source samples"
        ratios = source_norm[valid] / pred_norm[valid]
        ratios = ratios[np.isfinite(ratios) & (ratios > 0.0)]
        assert ratios.size > 0, "St4RTrack source metric scale has no finite positive ratios"
        return float(np.median(ratios))

    def _lift(
            self,
            track_cam: np.ndarray,
            in_bounds: np.ndarray,
            metric_scale: float,
            extrinsics_w2c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Scale to metric then lift the anchor trajectory to the source world.

        Args:
            track_cam: ``[T, M, 3]`` anchor-camera trajectory (up to scale).
            in_bounds: ``[M]`` per-track in-frame flag.
            metric_scale: Scalar applied to ``track_cam`` before the lift.
            extrinsics_w2c: The source's ``(4, 4)`` camera at the anchor
                (view, frame), whose inverse lifts the trajectory.

        Returns:
            ``(world, world_valid)`` of shapes ``[T, M, 3]`` and ``[T, M]``.
        """
        rot = extrinsics_w2c[:3, :3].astype(np.float32)
        trans = extrinsics_w2c[:3, 3].astype(np.float32)
        # x_world = R^T (s * x_cam - t): the scale must be applied to the points
        # *before* subtracting the metric translation, or the (correct)
        # translation gets corrupted by the unknown model scale.
        world = np.einsum("ji,tnj->tni", rot, metric_scale * track_cam - trans)
        world_valid = np.isfinite(world).all(axis=-1) & in_bounds[None, :]
        return world, world_valid

    def _project_to_source_cameras(
            self,
            source: ReconstructionSource,
            tracks_world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reproject source-world tracks into every source camera and raster.

        Returns:
            ``(tracks_cam, tracks_xy, visible_geom)`` of shapes ``[T, N, V, 3]``,
            ``[T, N, V, 2]``, and ``[T, N, V]`` bool. Pixels are NaN at or
            behind the camera; ``visible_geom`` is True where the point is
            finite, in front of the camera, and projects inside the image.
        """
        num_frames, num_tracks, _ = tracks_world.shape
        num_views = source.depths.shape[0]
        height, width = source.depths.shape[2:]
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        visible_geom = np.zeros((num_frames, num_tracks, num_views), dtype=bool)
        for view_id in range(num_views):
            rot = source.extrinsics_w2c[view_id, :, :3, :3].astype(np.float32)
            trans = source.extrinsics_w2c[view_id, :, :3, 3].astype(np.float32)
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
            visible_geom[:, :, view_id] = (
                    np.isfinite(cam).all(axis=-1)
                    & (x >= -0.5) & (x < width - 0.5)
                    & (y >= -0.5) & (y < height - 0.5)
            )
        return tracks_cam, tracks_xy, visible_geom

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Track, scale, and lift each query group through the source cameras."""
        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views

        queries = sequence.queries_xytv
        query_xy = queries[:, :2].astype(np.float32)
        query_t = np.rint(queries[:, 2]).astype(np.int64)
        query_v = np.rint(queries[:, 3]).astype(np.int64)

        tracks_world = np.full((num_frames, num_tracks, 3), np.nan, dtype=np.float32)
        debug_rows = ["view_id,anchor_frame,num_tracks,num_oob,metric_scale,processed_h,processed_w"]

        for view_id in range(num_views):
            view = sequence.views[view_id]
            view_track_ids = np.flatnonzero(query_v == view_id)
            if view_track_ids.size == 0:
                continue
            st4r_images = self._load_view_images(view, num_frames)

            for anchor_frame in np.unique(query_t[view_track_ids]):
                anchor_frame = int(anchor_frame)
                track_ids = view_track_ids[query_t[view_track_ids] == anchor_frame]
                points_cam = self._run_anchor(st4r_images, anchor_frame)
                track_cam, in_bounds = self._sample_cam(points_cam, query_xy[track_ids], view)
                metric_scale = self._source_metric_scale(
                    points_cam[anchor_frame],
                    anchor_frame,
                    view_id,
                    source,
                )
                world, _ = self._lift(
                    track_cam,
                    in_bounds,
                    metric_scale,
                    source.extrinsics_w2c[view_id, anchor_frame],
                )
                tracks_world[:, track_ids] = world
                debug_rows.append(
                    ",".join(
                        str(value)
                        for value in (
                            view_id,
                            anchor_frame,
                            int(track_ids.size),
                            int((~in_bounds).sum()),
                            f"{metric_scale:.8g}",
                            int(points_cam.shape[1]),
                            int(points_cam.shape[2]),
                        )
                    )
                )

        if debug_logs_path is not None:
            debug_logs_path.mkdir(parents=True, exist_ok=True)
            (debug_logs_path / "st4rtrack_reconstruction_anchors.csv").write_text("\n".join(debug_rows) + "\n")

        tracks_cam, tracks_xy, _ = self._project_to_source_cameras(source, tracks_world)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            visibility_perview=None,
            tracks_xyz_worldspace=tracks_world,
            visibility_global=None,
            supports_cross_view_tracking=True,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )
