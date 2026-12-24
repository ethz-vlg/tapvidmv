"""Standalone monocular L4P predictor.

Upstream: https://github.com/NVlabs/L4P at commit
8701a4ba8f216ffd80a626b630d421d968afebc8 with checkpoint
``l4p_depth_flow_2d3dtrack_camray_dynseg_v1.ckpt`` (sha256
a9811f8815ebcc55b3f1676b529cd77d69ffdae9c8ce549427580c84f2fa6e1b, Google
Drive file 1jN3VHBeDoYWZHFMT7VXV2tVmfadR7WgI per ``L4P/weights/download.sh``).

L4P runs a frozen-resolution ``(16, 224, 224)`` VideoMAE-g video encoder as a
temporal sliding window (stride 8) with task heads for dense depth, camera
Plucker rays, and query-prompted 2D tracking with per-frame visibility and
depth logits (``L4P/configs/model.yaml``). All geometry is estimated from RGB
alone; no GT depth or cameras enter the prediction path (the ``camray`` head
runs with ``use_intrinsics: false``).

Upstream conventions mapped to the benchmark:

- Raster: frames are anisotropically resized to 224x224 exactly like the
  upstream DAVIS demo (``L4P/l4p/data/davis.py:86-91`` antialias resize trick
  followed by ``L4P/l4p/data/l4p_dataset_mini.py:266`` trilinear resize), and
  videos are temporally mirror-padded to a stride multiple
  (``L4P/l4p/data/l4p_dataset_mini.py:546-560``); padded-frame outputs are
  discarded.
- Pixels: the tracking head reads/writes coordinates whose pixel-i center is
  ``i + 0.5`` (softargmax grid offset,
  ``L4P/l4p/models/task_heads/sparse_heads.py:147``), and query time
  coordinates are ``frame_index + 0.5``
  (``L4P/l4p/data/l4p_dataset_mini.py:403``); queries are ``(t, x, y)``
  ordered (``L4P/l4p/models/task_heads/sparse_heads.py:467-479``). Benchmark
  integer-center pixels therefore convert with +0.5 in / -0.5 out. Intrinsics
  matrices instead use integer-center pixels at every raster
  (``L4P/l4p/utils/geometry_utils.py:110-125`` shifts cx, cy by +/-0.5 while
  rescaling), so softargmax outputs are shifted back by 0.5 before
  unprojection; the upstream demo conflates the two conventions by half a
  pixel (``L4P/l4p/utils/geometry_utils.py:69-78``).
- Tracking direction: windowed tracking is forward-only
  (``estimation_directions: [1]``); the upstream-prescribed protocol for
  points queried mid-video is to run again on the temporally flipped video
  and combine (assert message in
  ``L4P/l4p/models/task_heads/sparse_heads.py:242-246``), which this wrapper
  does whenever a view owns queries with t > 0.
- Depth: dense and per-track depths use an ``exp`` parametrization and are
  up-to-scale; sliding windows are Sim3-aligned jointly with the camera
  trajectory (``L4P/l4p/models/l4p_videomae.py:299-319``,
  ``L4P/l4p/models/aligner.py:158-265``). Per-track depth is brought onto the
  dense-depth scale with the official median-ratio fix
  (``L4P/l4p/utils/vis.py:149-169``), computed per direction run; the
  backward run is additionally stitched per track to the forward run's
  query-frame depth so the merged track has no depth seam.
- Cameras: ``traj3d_est_b16t`` holds camera-to-world poses
  (``L4P/l4p/models/task_heads/dense_heads.py:346-348``); the demo inverts
  them to world-to-camera and re-references frame 0 as the world
  (``L4P/l4p/utils/vis.py:133-141``, ``geometry_utils.py:128-143``), mirrored
  here. Intrinsics are estimated once from the first window's rays via
  RANSAC homography + RQ decomposition
  (``L4P/l4p/utils/geometry_utils.py:493-579``) in 224-raster integer-center
  pixels; the small RQ skew term is dropped because the upstream unprojection
  assumes a pure pinhole (``L4P/l4p/utils/geometry_utils.py:56-81``). Dummy
  input intrinsics (fx = fy = min(H, W), cx = W/2, cy = H/2 at the native
  raster) mirror the demo (``L4P/l4p/data/davis.py:117-131``); upstream uses
  them for pose extraction in windows > 0 even in estimated-intrinsics mode
  (``L4P/l4p/models/task_heads/dense_heads.py:326-334``), behavior preserved.
- Depth sign / handedness: depth is camera-space +Z (pinhole unprojection
  ``X = (x - cx) Z / fx``, ``L4P/l4p/utils/geometry_utils.py:69-78``),
  matching the benchmark convention directly.

Outputs: query-view camera-space tracks only (no cross-view correspondence),
plus per-view estimated depth/intrinsics/extrinsics sidecars in each view's
own frame-0-referenced coordinate frame.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as tvf
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction

L4P_CHECKPOINT_SHA256 = "a9811f8815ebcc55b3f1676b529cd77d69ffdae9c8ce549427580c84f2fa6e1b"
_MODEL_HW = (224, 224)
_WINDOW_T = 16
_WINDOW_STRIDE_T = 8
# ImageNet normalization, L4P/l4p/data/l4p_dataset_mini.py:103-104.
_INPUT_MEAN = (0.485, 0.456, 0.406)
_INPUT_STD = (0.229, 0.224, 0.225)


def _sha256_file(path: Path) -> str:
    """Hash a file in 16 MiB chunks so multi-GB checkpoints stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class L4PPredictor:
    """Run standalone L4P independently for each camera view."""

    name = "l4p"
    requires_depth = False

    def __init__(self):
        """Pin the repo/checkpoint paths and defer heavyweight model loading."""
        self.repo_path = Path("L4P")
        self.repo_commit = "8701a4ba8f216ffd80a626b630d421d968afebc8"
        self.checkpoint_path = Path("checkpoints/l4p_depth_flow_2d3dtrack_camray_dynseg_v1.ckpt")
        self.model_config_path = self.repo_path / "configs" / "model.yaml"
        # Query chunk size of the upstream low-memory demo mode (L4P/demo/demo.py:38-40).
        self.max_queries = 64
        self.precision = "16-mixed"   # upstream default (prepare_model); bf16 outputs cannot be converted by the aligner
        # Visibility threshold on sigmoid(vis logits), L4P/l4p/utils/vis.py:89-92.
        self.visibility_threshold = 0.5
        # Support threshold of the official track-depth scale fix, L4P/l4p/utils/vis.py:147.
        self.scale_fix_visibility_threshold = 0.75
        self._model = None

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": str(self.repo_path),
            "repo_commit": self.repo_commit,
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": L4P_CHECKPOINT_SHA256,
            "model_config": str(self.model_config_path),
            "model_resolution_hw": list(_MODEL_HW),
            "window_size_t": _WINDOW_T,
            "window_stride_t": _WINDOW_STRIDE_T,
            "max_queries": self.max_queries,
            "precision": self.precision,
            "visibility_threshold": self.visibility_threshold,
            "scale_fix_visibility_threshold": self.scale_fix_visibility_threshold,
            "tracking_protocol": (
                "forward sliding-window tracking plus a temporally flipped "
                "backward run merged at each track's query frame"
            ),
            "track_depth_scale": (
                "per-run median ratio against the window-aligned dense depth "
                "sampled at visible track positions (official demo fix); "
                "backward run stitched per track to the forward query-frame "
                "depth"
            ),
            "estimated_geometry": (
                "dense depth head plus camray-head poses/intrinsics per view, "
                "frame-0-referenced, shared window-0 scale frame"
            ),
            "outputs": (
                "query-view camera-space tracks only; cross-view/world-space "
                "metrics are intentionally unsupported"
            ),
        }

    def _load_model(self):
        """Import the pinned L4P checkout and load its checkpoint once."""
        if self._model is not None:
            return self._model
        assert torch.cuda.is_available()
        assert self.repo_path.exists()
        assert self.checkpoint_path.exists()
        checkpoint_sha256 = _sha256_file(self.checkpoint_path)
        assert checkpoint_sha256 == L4P_CHECKPOINT_SHA256, (
            f"Incompatible L4P checkpoint at {self.checkpoint_path}: expected "
            f"sha256 {L4P_CHECKPOINT_SHA256}, got {checkpoint_sha256}. Download "
            "Google Drive file 1jN3VHBeDoYWZHFMT7VXV2tVmfadR7WgI per "
            "L4P/weights/download.sh."
        )
        assert self.model_config_path.exists()
        repo_str = str(self.repo_path.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from l4p.models.utils import prepare_model

        model = prepare_model(
            model_config_path=str(self.model_config_path),
            ckpt_path=str(self.checkpoint_path),
            max_queries=self.max_queries,
            precision=self.precision,
            accelerator="gpu",
        )
        assert model.l4p_model.window_size == (_WINDOW_T, *_MODEL_HW)
        assert model.l4p_model.window_stride_T == _WINDOW_STRIDE_T
        assert model.l4p_model.always_use_windowed_version
        assert model.l4p_model.joint_alignment
        self._model = model
        return model

    def _preprocess_images(self, images: np.ndarray) -> torch.Tensor:
        """Resize one view's frames to the model raster, upstream-demo style.

        Mirrors the DAVIS demo: a PIL bilinear down-up pass at native
        resolution as an antialias prefilter (L4P/l4p/data/davis.py:86-91),
        then the dataset's trilinear resize to 224x224
        (L4P/l4p/data/l4p_dataset_mini.py:266) and ImageNet normalization.
        """
        num_frames, height, width = images.shape[:3]
        model_h, model_w = _MODEL_HW
        frames = []
        for image in images:
            pil = Image.fromarray(image)
            pil = pil.resize((model_w, model_h), resample=Image.Resampling.BILINEAR)
            pil = pil.resize((width, height), resample=Image.Resampling.BILINEAR)
            frames.append(tvf.to_tensor(pil))
        rgb_3thw = torch.stack(frames, dim=1)
        assert rgb_3thw.shape == (3, num_frames, height, width)
        rgb_3thw = F.interpolate(rgb_3thw[None], (num_frames, model_h, model_w), mode="trilinear")[0]
        mean = torch.tensor(_INPUT_MEAN)[:, None, None, None]
        std = torch.tensor(_INPUT_STD)[:, None, None, None]
        return (rgb_3thw - mean) / std

    @staticmethod
    def _mirror_pad(rgb_3thw: torch.Tensor, padded_t: int) -> torch.Tensor:
        """Temporally mirror-extend and crop, L4P/l4p/data/l4p_dataset_mini.py:126-190."""
        assert rgb_3thw.shape[1] >= 2
        while rgb_3thw.shape[1] < padded_t:
            rgb_3thw = torch.cat([rgb_3thw, torch.flip(rgb_3thw, dims=[1])[:, 1:]], dim=1)
        return rgb_3thw[:, :padded_t]

    @staticmethod
    def _dummy_intrinsics_b44t(height: int, width: int, padded_t: int) -> torch.Tensor:
        """Demo dummy intrinsics at the model raster (L4P/l4p/data/davis.py:117-131).

        The native-raster dummy K (fx = fy = min(H, W), cx = W/2, cy = H/2) is
        rescaled with the dataset's integer-center resize rule
        (L4P/l4p/data/l4p_dataset_mini.py:281-285).
        """
        model_h, model_w = _MODEL_HW
        focal = float(min(height, width))
        intrinsics = torch.zeros(4, 4)
        intrinsics[0, 0] = focal * model_w / width
        intrinsics[1, 1] = focal * model_h / height
        intrinsics[0, 2] = (width / 2 + 0.5) * model_w / width - 0.5
        intrinsics[1, 2] = (height / 2 + 0.5) * model_h / height - 0.5
        intrinsics[2, 2] = 1.0
        intrinsics[3, 3] = 1.0
        return intrinsics[None, :, :, None].repeat(1, 1, 1, padded_t)

    def _forward(
            self,
            rgb_pad_3thw: torch.Tensor,
            intrinsics_b44t: torch.Tensor,
            queries_txy: np.ndarray | None,
            tasks: list[str],
    ) -> dict:
        """Run one full sliding-window forward pass on one view's video."""
        model = self._model
        assert model is not None
        batch = {
            "rgb_b3thw": rgb_pad_3thw[None].cuda(),
            "intrinsics_b44t": intrinsics_b44t.cuda(),
        }
        if queries_txy is not None:
            assert queries_txy.ndim == 2 and queries_txy.shape[1] == 3
            assert queries_txy.shape[0] > 0
            batch["track_2d_pointquerries_bn3"] = (
                torch.from_numpy(queries_txy.astype(np.float32))[None].cuda()
            )
            batch["track_2d_pointlabels_bn"] = torch.ones(1, queries_txy.shape[0]).cuda()
        with torch.no_grad():
            out = model.forward(batch, tasks)
        # The per-window encoder feature pyramid dominates GPU memory and is
        # not needed after the heads have run.
        out.pop("enc_features_bpc_2dlist", None)
        return out

    def _track_depth_scale(
            self,
            depth_dense_t1hw: torch.Tensor,
            traj_n2t: torch.Tensor,
            vis_logits_n1t: torch.Tensor,
            track_depth_n1t: torch.Tensor,
            support_nt: torch.Tensor,
    ) -> float:
        """Official median-ratio track-depth scale fix, L4P/l4p/utils/vis.py:149-169.

        ``support_nt`` restricts the fit to this run's direction-valid,
        unpadded frames; mirrored padding frames duplicate real frames and
        direction-invalid entries hold buffer-initialization values
        (L4P/l4p/models/task_heads/sparse_heads.py:236-237).
        """
        model_h, model_w = _MODEL_HW
        traj_norm = traj_n2t.clone()
        traj_norm[:, 0, :] = traj_norm[:, 0, :] / (model_w - 1) * 2 - 1
        traj_norm[:, 1, :] = traj_norm[:, 1, :] / (model_h - 1) * 2 - 1
        sampled_nt = F.grid_sample(
            depth_dense_t1hw.float(),
            traj_norm.permute(2, 0, 1).unsqueeze(2).float(),
            mode="nearest",
            align_corners=False,
        )[:, 0, :, 0].permute(1, 0)
        visible_nt = torch.sigmoid(vis_logits_n1t[:, 0]) > self.scale_fix_visibility_threshold
        support = visible_nt & support_nt
        if not support.any():
            # Every queried point is predicted occluded in this direction (a
            # short clip, or points occluded right after the query). Upstream
            # has no fallback; fall back to all valid track-frames rather than
            # failing the whole sequence.
            support = support_nt
        if not support.any():
            return 1.0
        scale = torch.median(sampled_nt[support] / track_depth_n1t[:, 0][support])
        scale = float(scale)
        if not (np.isfinite(scale) and scale > 0.0):
            return 1.0
        return scale

    @staticmethod
    def _intrinsics_to_benchmark(intrinsics_model: np.ndarray, height: int, width: int) -> np.ndarray:
        """Rescale a 224-raster integer-center pinhole K to the native raster."""
        model_h, model_w = _MODEL_HW
        scale_x = width / model_w
        scale_y = height / model_h
        intrinsics = np.zeros((3, 3), dtype=np.float32)
        intrinsics[0, 0] = intrinsics_model[0, 0] * scale_x
        intrinsics[1, 1] = intrinsics_model[1, 1] * scale_y
        intrinsics[0, 2] = (intrinsics_model[0, 2] + 0.5) * scale_x - 0.5
        intrinsics[1, 2] = (intrinsics_model[1, 2] + 0.5) * scale_y - 0.5
        intrinsics[2, 2] = 1.0
        return intrinsics

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Predict query-view tracks and monocular geometry for all views."""
        self._load_model()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        height, width = sequence.views[0].images.shape[1:3]
        padded_t = int(np.ceil(max(num_frames, _WINDOW_T) / _WINDOW_STRIDE_T)) * _WINDOW_STRIDE_T

        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        visibility_perview = np.zeros((num_frames, num_tracks, num_views), dtype=bool)
        estimated_depth = np.zeros((num_views, num_frames, height, width), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)

        query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
        query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
        model_h, model_w = _MODEL_HW

        for view_id, view in enumerate(sequence.views):
            assert view.images.shape == (num_frames, height, width, 3)
            rgb_pad = self._mirror_pad(self._preprocess_images(view.images), padded_t)
            intrinsics_b44t = self._dummy_intrinsics_b44t(height, width, padded_t)
            track_ids = np.flatnonzero(query_v == view_id)

            # Benchmark integer-center pixels -> model half-pixel coordinates.
            query_x_model = (sequence.queries_xytv[track_ids, 0] + 0.5) * model_w / width
            query_y_model = (sequence.queries_xytv[track_ids, 1] + 0.5) * model_h / height
            view_query_t = query_t[track_ids]

            if track_ids.size > 0:
                queries_fwd = np.stack(
                    [view_query_t + 0.5, query_x_model, query_y_model], axis=-1
                )
                out_fwd = self._forward(
                    rgb_pad, intrinsics_b44t, queries_fwd, ["depth", "camray", "track_2d"]
                )
            else:
                out_fwd = self._forward(rgb_pad, intrinsics_b44t, None, ["depth", "camray"])

            depth_dense_b1thw = out_fwd["depth_est_b1thw"].detach().float().cpu()
            assert depth_dense_b1thw.shape == (1, 1, padded_t, model_h, model_w)
            depth_dense_t1hw = depth_dense_b1thw[0].permute(1, 0, 2, 3)

            # --- Estimated-geometry sidecars (padded frames dropped). ---
            estimated_depth[view_id] = (
                F.interpolate(
                    depth_dense_t1hw[:num_frames],
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                .numpy()
                .astype(np.float32)
            )

            intrinsics_est_b44t = (
                out_fwd["traj3d_intrinsics_est_b16t"].detach().float().cpu().reshape(1, 4, 4, padded_t)
            )
            # fixed_intrinsics: one first-window estimate repeated over time
            # (L4P/l4p/models/task_heads/dense_heads.py:316-334).
            assert torch.allclose(
                intrinsics_est_b44t,
                intrinsics_est_b44t[..., :1].expand_as(intrinsics_est_b44t),
                atol=1e-4,
            )
            intrinsics_model = intrinsics_est_b44t[0, :3, :3, 0].numpy()
            intrinsics_bench = self._intrinsics_to_benchmark(intrinsics_model, height, width)
            estimated_intrinsics[view_id] = intrinsics_bench[None].repeat(num_frames, axis=0)

            pose_c2w_t44 = (
                out_fwd["traj3d_est_b16t"]
                .detach()
                .float()
                .cpu()
                .reshape(4, 4, padded_t)
                .permute(2, 0, 1)
                .numpy()
                .astype(np.float64)
            )
            # The joint window alignment casts its Sim3 to the fp16 activation
            # dtype (L4P/l4p/models/aligner.py:231-236), leaving ~1e-3 scale
            # noise on the pose rotations; the SE(3) sidecar contract requires
            # exactly orthonormal rotations, so project to the nearest SO(3).
            u, singular, vh = np.linalg.svd(pose_c2w_t44[:, :3, :3])
            assert np.all(np.abs(singular - 1.0) < 5e-2)
            rot_t33 = u @ vh
            det_fix = np.sign(np.linalg.det(rot_t33))
            assert np.all(det_fix > 0.0)
            pose_c2w_t44[:, :3, :3] = rot_t33
            w2c_t44 = np.linalg.inv(pose_c2w_t44)
            # Frame-0 camera as the world frame (L4P/l4p/utils/vis.py:141).
            w2c_t44 = w2c_t44 @ np.linalg.inv(w2c_t44[0])
            estimated_extrinsics_w2c[view_id] = w2c_t44[:num_frames].astype(np.float32)

            if track_ids.size > 0:
                traj_fwd = out_fwd["track_2d_traj_est_bn2t"].detach().float().cpu()[0]
                vis_fwd = out_fwd["track_2d_vis_est_bn1t"].detach().float().cpu()[0]
                depth_fwd = out_fwd["track_2d_depth_est_bn1t"].detach().float().cpu()[0]
                assert traj_fwd.shape == (track_ids.size, 2, padded_t)

                time_grid = torch.arange(padded_t)[None, :]
                query_t_torch = torch.from_numpy(view_query_t)[:, None]
                unpadded = time_grid < num_frames
                fwd_support = (time_grid >= query_t_torch) & unpadded
                scale_fwd = self._track_depth_scale(
                    depth_dense_t1hw, traj_fwd, vis_fwd, depth_fwd, fwd_support
                )

                needs_backward = bool(np.any(view_query_t > 0))
                if needs_backward:
                    queries_bwd = np.stack(
                        [
                            (padded_t - 1 - view_query_t) + 0.5,
                            query_x_model,
                            query_y_model,
                        ],
                        axis=-1,
                    )
                    out_bwd = self._forward(
                        torch.flip(rgb_pad, dims=[1]),
                        intrinsics_b44t,
                        queries_bwd,
                        ["track_2d"],
                    )
                    traj_bwd = torch.flip(
                        out_bwd["track_2d_traj_est_bn2t"].detach().float().cpu()[0], dims=[-1]
                    )
                    vis_bwd = torch.flip(
                        out_bwd["track_2d_vis_est_bn1t"].detach().float().cpu()[0], dims=[-1]
                    )
                    depth_bwd = torch.flip(
                        out_bwd["track_2d_depth_est_bn1t"].detach().float().cpu()[0], dims=[-1]
                    )
                    bwd_support = (time_grid <= query_t_torch) & unpadded
                    scale_bwd = self._track_depth_scale(
                        depth_dense_t1hw, traj_bwd, vis_bwd, depth_bwd, bwd_support
                    )
                    # The runs are independent and each is only up-to-scale, so
                    # a global per-run scale still leaves a per-track depth
                    # seam at the merge boundary. Both runs predict the query
                    # frame itself, so stitch each backward track to the
                    # forward run's query-frame depth (its anchor point).
                    track_index = torch.arange(track_ids.size)
                    z_fwd_at_query = scale_fwd * depth_fwd[track_index, 0, query_t_torch[:, 0]]
                    z_bwd_at_query = scale_bwd * depth_bwd[track_index, 0, query_t_torch[:, 0]]
                    # Avoid division by zero or NaN in depth stitching; use forward scale if backward is invalid
                    epsilon = 1e-8
                    valid_bwd = torch.isfinite(z_bwd_at_query) & (z_bwd_at_query > epsilon)
                    if not valid_bwd.all():
                        # Some backward depth estimates are invalid; fall back to forward-only depth
                        z_bwd_at_query = torch.where(valid_bwd, z_bwd_at_query, z_fwd_at_query)
                    stitch_n = z_fwd_at_query / torch.clamp(z_bwd_at_query, min=epsilon)
                    # Ensure stitch_n is finite and positive
                    stitch_n = torch.where(torch.isfinite(stitch_n) & (stitch_n > 0.0), stitch_n, torch.ones_like(stitch_n))
                    scale_bwd_n11 = scale_bwd * stitch_n[:, None, None]
                    del out_bwd
                else:
                    traj_bwd = traj_fwd
                    vis_bwd = vis_fwd
                    depth_bwd = depth_fwd
                    scale_bwd_n11 = torch.full((track_ids.size, 1, 1), scale_fwd)

                # Merge at each track's query frame: forward covers t >= t_q,
                # the flipped run covers t <= t_q.
                use_fwd_n1t = (time_grid >= query_t_torch)[:, None, :]
                traj = torch.where(use_fwd_n1t, traj_fwd, traj_bwd)
                vis_logits = torch.where(use_fwd_n1t, vis_fwd, vis_bwd)
                track_depth = torch.where(
                    use_fwd_n1t, scale_fwd * depth_fwd, scale_bwd_n11 * depth_bwd
                )

                traj = traj[..., :num_frames].numpy()
                vis_logits = vis_logits[..., :num_frames].numpy()
                track_depth = track_depth[..., :num_frames].numpy()
                assert np.isfinite(traj).all()
                valid_depth = np.isfinite(track_depth) & (track_depth > 0.0)
                if not valid_depth.all():
                    traj_norm = torch.from_numpy(traj).float()
                    traj_norm[:, 0, :] = traj_norm[:, 0, :] / (model_w - 1) * 2 - 1
                    traj_norm[:, 1, :] = traj_norm[:, 1, :] / (model_h - 1) * 2 - 1
                    dense_track_depth = F.grid_sample(
                        depth_dense_t1hw[:num_frames].float(),
                        traj_norm.permute(2, 0, 1).unsqueeze(2),
                        mode="nearest",
                        align_corners=False,
                    )[:, 0, :, 0].permute(1, 0).numpy()
                    dense_valid = np.isfinite(dense_track_depth) & (dense_track_depth > 0.0)
                    fallback_depth = np.where(dense_valid, dense_track_depth, 1.0)
                    track_depth = np.where(valid_depth, track_depth, fallback_depth[:, None, :])

                # Model half-pixel coordinates -> benchmark integer-center.
                xy_bench_tn2 = np.stack(
                    [
                        traj[:, 0].T * width / model_w - 0.5,
                        traj[:, 1].T * height / model_h - 0.5,
                    ],
                    axis=-1,
                ).astype(np.float32)
                depth_tn = track_depth[:, 0].T.astype(np.float32)
                fx, fy = intrinsics_bench[0, 0], intrinsics_bench[1, 1]
                cx, cy = intrinsics_bench[0, 2], intrinsics_bench[1, 2]
                cam_tn3 = np.stack(
                    [
                        (xy_bench_tn2[..., 0] - cx) / fx * depth_tn,
                        (xy_bench_tn2[..., 1] - cy) / fy * depth_tn,
                        depth_tn,
                    ],
                    axis=-1,
                ).astype(np.float32)

                tracks_xy[:, track_ids, view_id] = xy_bench_tn2
                tracks_cam[:, track_ids, view_id] = cam_tn3
                visibility_perview[:, track_ids, view_id] = (
                    1.0 / (1.0 + np.exp(-vis_logits[:, 0].T)) > self.visibility_threshold
                )

            del out_fwd
            torch.cuda.empty_cache()

        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=None,
            supports_cross_view_tracking=False,
            visibility_perview=visibility_perview,
            visibility_global=None,
            estimated_depth=estimated_depth,
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics_w2c,
        )
