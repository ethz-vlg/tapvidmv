"""Standalone monocular SpatialTrackerV2 predictor."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.utils import fixed_input_hw



def _orthonormalized_c2w(c2w: np.ndarray) -> np.ndarray:
    # The visual odometry accumulates float drift over long sequences, so the
    # returned rotations can miss the SE(3) contract tolerance; project them
    # back to the nearest rotation (det +1) before inverting.
    u, _, vt = np.linalg.svd(c2w[:, :3, :3])
    flip = np.linalg.det(u @ vt) < 0
    u[flip, :, -1] *= -1
    out = c2w.copy()
    out[:, :3, :3] = u @ vt
    return out


def _w2c_from_c2w(c2w: np.ndarray) -> np.ndarray:
    # Invert the SE(3) analytically: a drifted trajectory can put the camera
    # far from the origin, where a general 4x4 inverse loses enough precision
    # to corrupt the rotation block past the contract tolerance.
    c2w = _orthonormalized_c2w(c2w)
    rot_t = np.swapaxes(c2w[:, :3, :3], -1, -2)
    out = np.zeros_like(c2w)
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = rot_t
    out[:, :3, 3] = -np.einsum("nij,nj->ni", rot_t, c2w[:, :3, 3])
    return out

class SpatialTrackerV2Predictor:
    """Run SpatialTrackerV2 independently in each query camera view."""
    name = "spatialtrackerv2"
    requires_depth = False

    def __init__(self):
        """Set the official tracker parameters and lazy model handles."""
        self.input_hw = (392, 518)
        self.vo_points = 756
        self.iters_track = 4
        self.full_point = True
        self.replace_ratio = 0.2
        self.visibility_threshold = 0.5
        self._front_model = None
        self._tracker_model = None

    def config_dict(self) -> dict:
        """Describe preprocessing, checkpoints, and supported output families."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": "spatialtrackerv2",
            "front_model": "Yuxihenry/SpatialTrackerV2_Front",
            "tracker_model": "Yuxihenry/SpatialTrackerV2-Offline",
            "input_hw_landscape": list(self.input_hw),
            "input_hw_square": [max(self.input_hw), max(self.input_hw)],
            "preprocessing": "fixed orientation-aware resize; no crop or pad",
            "vo_points": self.vo_points,
            "iters_track": self.iters_track,
            "full_point": self.full_point,
            "replace_ratio": self.replace_ratio,
            "visibility_threshold": self.visibility_threshold,
            "camera_space_output": "raw SpatialTrackerV2 predicted camera-space tracks",
            "outputs": "query-view camera-space tracks only; cross-view/world-space metrics are intentionally unsupported",
            "estimated_geometry_sidecars": "native resolution",
        }

    def _load_models(self):
        """Load and configure the front-end reconstruction and track refiner."""
        spatialtrackerv2_root = Path("spatialtrackerv2")
        assert spatialtrackerv2_root.exists()
        spatialtrackerv2_root_str = str(spatialtrackerv2_root)
        if spatialtrackerv2_root_str not in sys.path:
            sys.path.insert(0, spatialtrackerv2_root_str)
        from models.SpaTrackV2.models.vggt4track.models import vggt_moe
        from models.SpaTrackV2.models.predictor import Predictor
        from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track

        # The benchmark adapter owns the single native<->model pixel mapping.
        # Disable VGGT4Track's internal crop/pad so all outputs invert cleanly.
        vggt_moe.preprocess_image = lambda images, *args, **kwargs: images
        if self._front_model is None:
            self._front_model = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front").eval().to("cuda")
        if self._tracker_model is None:
            self._tracker_model = Predictor.from_pretrained("Yuxihenry/SpatialTrackerV2-Offline")
            self._tracker_model.spatrack.track_num = self.vo_points
            self._tracker_model.eval()
            self._tracker_model.to("cuda")
        return self._front_model, self._tracker_model

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Predict query-view tracks and per-view monocular reconstruction."""
        assert torch.cuda.is_available()
        front_model, tracker_model = self._load_models()
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        tracks_xy = np.full((num_frames, num_tracks, num_views, 2), np.nan, dtype=np.float32)
        visibility_perview = np.zeros((num_frames, num_tracks, num_views), dtype=bool)
        height, width = sequence.views[0].images.shape[1:3]
        estimated_depth = np.zeros((num_views, num_frames, height, width), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_views, num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_views, num_frames, 4, 4), dtype=np.float32)
        query_view = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
        model_h, model_w = fixed_input_hw((height, width), self.input_hw)
        assert width > 1 and height > 1
        assert model_w > 1 and model_h > 1
        scale_x = (model_w - 1) / (width - 1)
        scale_y = (model_h - 1) / (height - 1)

        for view_id, view in enumerate(sequence.views):
            assert view.images.shape[1:3] == (height, width)
            track_ids = np.flatnonzero(query_view == view_id)

            rgbs = torch.from_numpy(view.images).permute(0, 3, 1, 2).float()
            rgbs_model = F.interpolate(
                rgbs,
                size=(model_h, model_w),
                mode="bicubic",
                align_corners=True,
                antialias=True,
            )
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                predictions = front_model(rgbs_model[None].cuda() / 255.0)
                depth_tensor = predictions["points_map"][..., 2].reshape(num_frames, model_h, model_w).float()
                conf_tensor = predictions["unc_metric"].reshape(num_frames, model_h, model_w).float()
                depth = depth_tensor.detach().cpu().numpy()
                intrs = predictions["intrs"].squeeze(0).detach().cpu().numpy()
                c2w = predictions["poses_pred"].squeeze(0).detach().cpu().numpy()
                unc_metric = conf_tensor.detach().cpu().numpy() > 0.5
                assert depth.shape == (num_frames, model_h, model_w)
                assert intrs.shape == (num_frames, 3, 3)
                assert c2w.shape == (num_frames, 4, 4)
                depth_native = F.interpolate(
                    depth_tensor[:, None],
                    size=(height, width),
                    mode="bilinear",
                    align_corners=True,
                )[:, 0]
                depth_native = depth_native.detach().cpu().numpy()
                estimated_depth[view_id] = np.nan_to_num(depth_native, nan=0.0, posinf=0.0, neginf=0.0)
                intrs_native = intrs.copy()
                intrs_native[..., 0, :] /= scale_x
                intrs_native[..., 1, :] /= scale_y
                estimated_intrinsics[view_id] = intrs_native
                estimated_extrinsics_w2c[view_id] = _w2c_from_c2w(c2w)
                # The tracker consumes only the CPU copies above; release the
                # front-end GPU outputs before its window loop runs.
                del predictions, depth_tensor, conf_tensor

                if track_ids.size == 0:
                    continue
                queries = sequence.queries_xytv[track_ids][:, [2, 0, 1]].astype(np.float32)
                queries[:, 1] *= scale_x
                queries[:, 2] *= scale_y

                (
                    c2w_traj,
                    intrs,
                    point_map,
                    conf_depth,
                    track3d_pred,
                    track2d_pred,
                    vis_pred,
                    _conf_pred,
                    _video,
                ) = tracker_model.forward(
                    rgbs_model,
                    depth=depth,
                    intrs=intrs,
                    extrs=c2w,
                    queries=queries,
                    fps=1,
                    full_point=self.full_point,
                    iters_track=self.iters_track,
                    query_no_BA=True,
                    fixed_cam=False,
                    stage=1,
                    unc_metric=unc_metric,
                    support_frame=num_frames - 1,
                    replace_ratio=self.replace_ratio,
                )
                assert track2d_pred.shape == (num_frames, track_ids.size, 3)
                assert track3d_pred.shape == (num_frames, track_ids.size, 6)
                assert vis_pred.shape == (num_frames, track_ids.size, 1)
                point_map_tensor = point_map.float()
                intrs_np = intrs.detach().cpu().numpy()
                c2w_np = c2w_traj.detach().cpu().numpy()
                conf_depth_tensor = conf_depth.float()
                assert point_map_tensor.shape == (num_frames, 3, model_h, model_w)
                assert intrs_np.shape == (num_frames, 3, 3)
                assert c2w_np.shape == (num_frames, 4, 4)
                depth_native = F.interpolate(
                    point_map_tensor[:, 2:3],
                    size=(height, width),
                    mode="bilinear",
                    align_corners=True,
                )[:, 0]
                depth_native = depth_native.detach().cpu().numpy()
                estimated_depth[view_id] = np.nan_to_num(depth_native, nan=0.0, posinf=0.0, neginf=0.0)
                intrs_native = intrs_np.copy()
                intrs_native[..., 0, :] /= scale_x
                intrs_native[..., 1, :] /= scale_y
                estimated_intrinsics[view_id] = intrs_native
                estimated_extrinsics_w2c[view_id] = _w2c_from_c2w(c2w_np)

            xy = track2d_pred[:, :, :2].detach().cpu().numpy()
            xy[..., 0] /= scale_x
            xy[..., 1] /= scale_y
            query_t = np.rint(sequence.queries_xytv[track_ids, 2]).astype(np.int64)
            xy[query_t, np.arange(track_ids.size)] = sequence.queries_xytv[track_ids, :2]
            track3d = track3d_pred[:, :, :3].detach().cpu().numpy()
            local_ids = np.arange(track_ids.size)
            query_xy = sequence.queries_xytv[track_ids, :2].astype(np.float32)
            query_z = track3d[query_t, local_ids, 2]
            query_k = estimated_intrinsics[view_id, query_t]
            valid_query_z = np.isfinite(query_z) & (query_z > 0.0)
            if np.any(valid_query_z):
                fx = query_k[valid_query_z, 0, 0]
                fy = query_k[valid_query_z, 1, 1]
                cx = query_k[valid_query_z, 0, 2]
                cy = query_k[valid_query_z, 1, 2]
                z = query_z[valid_query_z]
                track3d[query_t[valid_query_z], local_ids[valid_query_z], 0] = (
                    query_xy[valid_query_z, 0] - cx
                ) * z / fx
                track3d[query_t[valid_query_z], local_ids[valid_query_z], 1] = (
                    query_xy[valid_query_z, 1] - cy
                ) * z / fy
            tracks_xy[:, track_ids, view_id] = xy
            tracks_cam[:, track_ids, view_id] = track3d
            visibility_perview[:, track_ids, view_id] = (
                vis_pred.squeeze(-1).detach().cpu().numpy() > self.visibility_threshold
            )
            # Everything saved above is a CPU copy; drop the per-view GPU
            # outputs so they do not sit alongside the next view's forward.
            del c2w_traj, intrs, point_map, conf_depth, track3d_pred, track2d_pred, vis_pred
            del point_map_tensor, conf_depth_tensor
            if torch.cuda.is_available():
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
