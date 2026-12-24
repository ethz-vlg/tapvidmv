"""Standalone monocular V-DPM predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.tapvidmv_baselines.vdpm.runner import load_config
from tapvidmv.tapvidmv_baselines.vdpm.runner import load_model
from tapvidmv.tapvidmv_baselines.vdpm.runner import SINGLE_PASS_MAX_FRAMES
from tapvidmv.tapvidmv_baselines.vdpm.runner import predict_view
from tapvidmv.tapvidmv_baselines.vdpm.runner import predict_view_windowed
from tapvidmv.tapvidmv_baselines.vdpm.runner import resolved_checkpoint_path
from tapvidmv.tapvidmv_baselines.vdpm.runner import resolved_repo_path


def _project_camera_tracks(tracks_cam: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Project per-view camera tracks with V-DPM's estimated intrinsics."""
    tracks_xy = np.full(tracks_cam.shape[:3] + (2,), np.nan, dtype=np.float32)
    assert intrinsics.shape == tracks_cam.shape[2:3] + tracks_cam.shape[:1] + (3, 3)
    for view_id in range(tracks_cam.shape[2]):
        z = tracks_cam[:, :, view_id, 2]
        k = intrinsics[view_id]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.stack([
                k[:, None, 0, 0] * tracks_cam[:, :, view_id, 0] / z + k[:, None, 0, 2],
                k[:, None, 1, 1] * tracks_cam[:, :, view_id, 1] / z + k[:, None, 1, 2],
            ], axis=-1)
        tracks_xy[:, :, view_id] = xy
    return tracks_xy


class VdpmPredictor:
    """Run standalone V-DPM independently for each query camera view."""

    name = "vdpm"
    requires_depth = False

    def __init__(self):
        """Load configuration now and defer heavyweight model loading."""
        self.cfg = load_config()
        self._model = None
        self._device = None

    def config_dict(self) -> dict:
        """Return the resolved model and output-protocol configuration."""
        return {
            "predictor_type": "standalone_monocular",
            "predictor_name": self.name,
            "repo": str(resolved_repo_path(self.cfg)),
            "checkpoint": str(resolved_checkpoint_path(self.cfg)),
            "model_config": OmegaConf.to_container(self.cfg, resolve=True),
            "outputs": (
                "query-view camera-space tracks only; cross-view/world-space metrics are intentionally unsupported"
            ),
        }

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Predict query-view tracks and monocular geometry for all views."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._model is None or self._device != device:
            self._model = load_model(self.cfg, device)
            self._device = device
        model = self._model
        num_frames = sequence.num_frames
        num_tracks = sequence.num_tracks
        num_views = sequence.num_views
        tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
        estimated_depths = []
        estimated_intrinsics = []
        estimated_extrinsics = []
        query_view = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)

        for view_id, view in enumerate(sequence.views):
            track_ids = np.flatnonzero(query_view == view_id)
            # Standalone monocular methods only receive the camera view where the query pixel exists.
            query_xyt = sequence.queries_xytv[track_ids][:, [0, 1, 2]].astype(np.float32)
            # Released full-sequence inference whenever it fits a 95 GB GPU; longer
            # views use the shared windowed scheme (see runner.SINGLE_PASS_MAX_FRAMES).
            view_predict = predict_view if view.images.shape[0] <= SINGLE_PASS_MAX_FRAMES else predict_view_windowed
            view_tracks_cam, _, view_depth, view_intrinsics, view_extrinsics = view_predict(
                model,
                view.images,
                query_xyt,
                self.cfg,
                device,
            )
            if track_ids.size > 0:
                tracks_cam[:, track_ids, view_id] = view_tracks_cam
            estimated_depths.append(view_depth)
            estimated_intrinsics.append(view_intrinsics)
            estimated_extrinsics.append(view_extrinsics)

        estimated_intrinsics = np.stack(estimated_intrinsics, axis=0)
        estimated_extrinsics = np.stack(estimated_extrinsics, axis=0)
        return Prediction(
            tracks_xy_pixelspace=_project_camera_tracks(tracks_cam, estimated_intrinsics),
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=None,
            supports_cross_view_tracking=False,
            visibility_perview=None,
            visibility_global=None,
            estimated_depth=np.stack(estimated_depths, axis=0),
            estimated_intrinsics=estimated_intrinsics,
            estimated_extrinsics_w2c=estimated_extrinsics,
        )
