"""Adapters for predictors that consume RGB-D reconstructions and cameras."""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file as load_safetensors

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction
from tapvidmv.predictors.reconstruction_sources import (
    RECONSTRUCTION_SOURCES,
    ReconstructionSource,
    load_reconstruction_source,
    nearest_valid_depth,
)
from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import transform_scene
from tapvidmv.tapvidmv_baselines.mvtracker.models.evaluation_predictor_3dpt import EvaluationPredictor
from tapvidmv.tapvidmv_baselines.mvtracker.utils.scene_normalization import (
    compute_auto_scene_normalization,
    compute_gravity_direction,
    rotation_taking_to,
)

MODEL_NAMES = (
    "alltracker",
    "copycat",
    "cowtracker",
    "cotracker1_online",
    "cotracker1_offline",
    "cotracker2_online",
    "cotracker2_offline",
    "cotracker3_online",
    "cotracker3_offline",
    "dot",
    "locotrack",
    "megaflow",
    "pips",
    "pips2",
    "scenetracker",
    "tapir",
    "track_on",
    "bootstapir",
    "tapnextpp",
    "taptrv3",
    "delta",
    "spatracker_monocular_pretrained",
    "spatialtrackerv2",
    "tapip3d",
    "st4rtrack",
    "mvtracker_cleandepth",
    "mvtracker",
    "mvtracker_finetuned",
)


def _query_points_3d_from_depth(source: ReconstructionSource, sequence: dataloading.SequenceData) -> np.ndarray:
    """Lift each 2D query through its reconstruction-source depth and camera.

    A query pixel in a depth hole takes the query frame's nearest valid
    sample, unprojected through the query pixel's own ray and the query
    frame's camera.
    """
    depths = source.query_depths if source.query_depths is not None else source.depths
    assert depths.shape[:2] == (sequence.num_views, sequence.num_frames)
    query_points = np.zeros((sequence.num_tracks, 4), dtype=np.float32)
    for track_id, (x, y, t_float, v_float) in enumerate(sequence.queries_xytv):
        t = int(round(float(t_float)))
        v = int(round(float(v_float)))
        height, width = depths.shape[2:]
        px, py = dataloading.pixel_center_index(float(x), float(y), height=height, width=width)
        depth = nearest_valid_depth(depths[v, t], py, px)

        pixel_h = np.array([float(x), float(y), 1.0], dtype=np.float32)
        point_cam = np.linalg.inv(source.intrinsics[v, t]) @ pixel_h * depth
        point_world = np.linalg.inv(source.extrinsics_w2c[v, t]) @ np.array(
            [point_cam[0], point_cam[1], point_cam[2], 1.0],
            dtype=np.float32,
        )
        query_points[track_id] = np.array([t, point_world[0], point_world[1], point_world[2]], dtype=np.float32)
    return query_points


def _sequence_tensors(sequence: dataloading.SequenceData, source: ReconstructionSource, device: str):
    """Materialize one reconstruction as batched device tensors."""
    image_hw = {view.image_hw for view in sequence.views}
    assert len(image_hw) == 1
    height, width = next(iter(image_hw))
    depths = source.depths
    assert depths.dtype == np.float32
    assert depths.shape == (sequence.num_views, sequence.num_frames, height, width)
    assert source.intrinsics.shape == (sequence.num_views, sequence.num_frames, 3, 3)
    assert source.extrinsics_w2c.shape == (sequence.num_views, sequence.num_frames, 4, 4)

    rgbs = np.stack([view.images for view in sequence.views], axis=0)
    depths = np.nan_to_num(depths, nan=0.0, posinf=0.0, neginf=0.0)
    intrinsics = source.intrinsics
    extrinsics = source.extrinsics_w2c[:, :, :3]

    rgbs_t = torch.from_numpy(rgbs).permute(0, 1, 4, 2, 3)[None].float().to(device)
    depths_t = torch.from_numpy(depths[:, :, None])[None].float().to(device)
    intrinsics_t = torch.from_numpy(intrinsics)[None].float().to(device)
    extrinsics_t = torch.from_numpy(extrinsics)[None].float().to(device)
    return rgbs_t, depths_t, intrinsics_t, extrinsics_t


def _project_world_tracks(source: ReconstructionSource, tracks_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project source-world trajectories into every source camera."""
    num_frames, num_tracks, _ = tracks_world.shape
    num_views = source.depths.shape[0]
    assert source.extrinsics_w2c.shape[:2] == (num_views, num_frames)
    assert source.intrinsics.shape[:2] == (num_views, num_frames)
    tracks_cam = np.zeros((num_frames, num_tracks, num_views, 3), dtype=np.float32)
    tracks_xy = np.zeros((num_frames, num_tracks, num_views, 2), dtype=np.float32)
    for view_id in range(num_views):
        rot = source.extrinsics_w2c[view_id, :, :3, :3]
        trans = source.extrinsics_w2c[view_id, :, :3, 3]
        points_cam = (rot[:, None] @ tracks_world[:, :, :, None]).squeeze(-1) + trans[:, None]
        intrinsics = source.intrinsics[view_id]
        z = points_cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = intrinsics[:, None, 0, 0] * points_cam[..., 0] / z + intrinsics[:, None, 0, 2]
            y = intrinsics[:, None, 1, 1] * points_cam[..., 1] / z + intrinsics[:, None, 1, 2]
        tracks_cam[:, :, view_id] = points_cam
        tracks_xy[:, :, view_id] = np.stack([x, y], axis=-1)
    return tracks_cam, tracks_xy


def _load_model_config(model_name: str):
    """Resolve one model YAML and its explicit local defaults chain."""
    config_dir = Path(__file__).resolve().parents[1] / "tapvidmv_baselines/mvtracker/configs"
    config_path = config_dir / f"{model_name}.yaml"
    assert config_path.exists()
    cfg = OmegaConf.load(config_path)
    base_cfg = OmegaConf.load(config_dir / "default.yaml")
    for entry in cfg.get("defaults", []):
        if entry == "default":
            continue
        assert isinstance(entry, str)
        parent_cfg = OmegaConf.load(config_dir / f"{entry}.yaml")
        if "defaults" in parent_cfg:
            del parent_cfg.defaults
        base_cfg = OmegaConf.merge(base_cfg, parent_cfg)
    if "defaults" in cfg:
        del cfg.defaults
    return OmegaConf.merge(base_cfg, cfg)


def _build_model(model_name: str, device: str):
    """Instantiate a configured tracker and restore its checkpoint."""
    cfg = _load_model_config(model_name)
    model = hydra.utils.instantiate(cfg.model)
    if "restore_ckpt_path" in cfg:
        checkpoint_path = Path(cfg.restore_ckpt_path)
    else:
        checkpoint_path = None
    if checkpoint_path is not None:
        assert checkpoint_path.exists()
        if checkpoint_path.suffix == ".safetensors":
            state_dict = load_safetensors(str(checkpoint_path), device=device)
        else:
            assert checkpoint_path.suffix in {".ckpt", ".pth", ".pt"}
            state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if "model" in state_dict:
                state_dict = state_dict["model"]
        load_info = model.load_state_dict(state_dict, strict=bool(cfg.get("load_state_dict_strict", True)))
        assert not load_info.missing_keys
    return cfg, model


def _predictor_kwargs(cfg, data_source: str) -> dict:
    """Resolve generic and dataset-specific inference settings."""
    settings = cfg.evaluation.predictor_settings
    kwargs_cfg = settings.generic
    if data_source in settings:
        kwargs_cfg = OmegaConf.merge(kwargs_cfg, settings[data_source])
    kwargs = OmegaConf.to_container(kwargs_cfg, resolve=True)
    interp_shape = cfg.evaluation.interp_shape
    kwargs["interp_shape"] = None if interp_shape is None else list(interp_shape)
    kwargs["n_iters"] = int(cfg.evaluation.eval_iters)
    return kwargs


class ReconstructionConditionedPredictor:
    """Run one MVTracker-style reconstruction-conditioned model config."""

    def __init__(self, model_name: str, reconstruction_source: str = "gt", cache_root: Path | None = None):
        """Configure one tracker and reconstruction-source combination."""
        assert model_name in MODEL_NAMES
        assert reconstruction_source in RECONSTRUCTION_SOURCES
        assert cache_root is not None
        self.model_name = model_name
        self.reconstruction_source = reconstruction_source
        self.cache_root = Path(cache_root)
        self.requires_depth = reconstruction_source == "gt"
        self.name = (
            f"reconstruction__{model_name}"
            if reconstruction_source == "gt"
            else f"reconstruction__{model_name}__{reconstruction_source}"
        )

    def config_dict(self) -> dict:
        """Return the fully resolved configuration saved with predictions."""
        return {
            "predictor_type": "reconstruction_conditioned",
            "predictor_name": self.name,
            "model_name": self.model_name,
            "reconstruction_source": self.reconstruction_source,
            "cache_root": str(self.cache_root),
            "model_config": OmegaConf.to_container(_load_model_config(self.model_name), resolve=True),
        }

    def predict_sequence(
            self,
            sequence: dataloading.SequenceData,
            *,
            debug_logs_path: Path | None = None,
    ) -> Prediction:
        """Track all sequence queries and convert outputs to benchmark frames."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        source = load_reconstruction_source(self.reconstruction_source, sequence, self.cache_root)
        query_points_3d = torch.from_numpy(_query_points_3d_from_depth(source, sequence))[None].to(device)
        if self.model_name == "copycat":
            # CopyCat only repeats the query points; dense RGB-D values are not
            # read by the model, so avoid materializing an O(VTHW) float tensor.
            shape = (1, sequence.num_views, sequence.num_frames)
            rgbs = torch.zeros((*shape, 3, 1, 1), device=device)
            depths = torch.zeros((*shape, 1, 1, 1), device=device)
            intrinsics = torch.from_numpy(source.intrinsics)[None].float().to(device)
            extrinsics = torch.from_numpy(source.extrinsics_w2c[:, :, :3])[None].float().to(device)
        else:
            rgbs, depths, intrinsics, extrinsics = _sequence_tensors(sequence, source, device)
        queries = sequence.queries_xytv
        query_points_view = torch.from_numpy(queries[:, 3].astype(np.int64))[None].to(device)
        query_points_xy = torch.from_numpy(queries[:, :2].astype(np.float32))[None].to(device)
        query_xyz_input_world = query_points_3d[0, :, 1:].detach().cpu().numpy().astype(np.float32)
        norm_scale = None
        norm_translation = None
        norm_rotation = None
        if self.model_name.startswith("mvtracker"):
            # Gravity on -z first: the normalization's floor quantile and camera
            # radius assume an upright scene.
            down = compute_gravity_direction(depths[0], extrinsics[0], intrinsics[0])
            norm_rotation = rotation_taking_to(
                down.to(depths.dtype), torch.tensor([0.0, 0.0, -1.0], dtype=depths.dtype, device=depths.device)
            )
            depths_in, extrinsics_in, query_points_in, _, _ = transform_scene(
                1.0,
                norm_rotation,
                torch.zeros(3, dtype=depths.dtype, device=depths.device),
                depths[0],
                extrinsics[0],
                query_points_3d[0],
                None,
                None,
            )
            norm_scale, norm_translation = compute_auto_scene_normalization(
                depths_in,
                extrinsics_in,
                intrinsics[0],
            )
            depths_norm, extrinsics_norm, query_points_3d_norm, _, _ = transform_scene(
                norm_scale,
                torch.eye(3, dtype=depths.dtype, device=depths.device),
                norm_translation,
                depths_in,
                extrinsics_in,
                query_points_in,
                None,
                None,
            )
            depths = depths_norm[None]
            extrinsics = extrinsics_norm[None]
            query_points_3d = query_points_3d_norm[None]

        cfg, mvtracker_model = _build_model(self.model_name, device)
        model = EvaluationPredictor(
            mvtracker_model.to(device),
            **_predictor_kwargs(cfg, sequence.root.parent.name),
        ).to(device)
        with torch.no_grad():
            result_fwd = model(
                rgbs=rgbs,
                depths=depths,
                query_points_3d=query_points_3d,
                query_points_view=query_points_view,
                query_points_xy=query_points_xy,
                intrs=intrinsics,
                extrs=extrinsics,
                save_debug_logs=debug_logs_path is not None,
                debug_logs_path="" if debug_logs_path is None else str(debug_logs_path / "forward"),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            query_points_3d_bwd = query_points_3d.clone()
            query_points_3d_bwd[..., 0] = sequence.num_frames - 1 - query_points_3d_bwd[..., 0]
            result_bwd = model(
                rgbs=rgbs.flip(dims=[2]),
                depths=depths.flip(dims=[2]),
                query_points_3d=query_points_3d_bwd,
                query_points_view=query_points_view,
                query_points_xy=query_points_xy,
                intrs=intrinsics.flip(dims=[2]),
                extrs=extrinsics.flip(dims=[2]),
                save_debug_logs=debug_logs_path is not None,
                debug_logs_path="" if debug_logs_path is None else str(debug_logs_path / "backward"),
            )

            traj_bwd = result_bwd["traj_e"].flip(dims=[1])
            query_t = query_points_3d[..., 0].round().long().to(device)
            use_bwd = torch.arange(sequence.num_frames, device=device)[None, :, None] < query_t[:, None, :]
            traj_e = torch.where(use_bwd[..., None], traj_bwd, result_fwd["traj_e"])
            # vis_e is None for models with no visibility head.
            assert (result_fwd["vis_e"] is None) == (result_bwd["vis_e"] is None)
            if result_fwd["vis_e"] is None:
                vis_e = None
            else:
                vis_bwd = result_bwd["vis_e"].flip(dims=[1])
                vis_e = torch.where(use_bwd, vis_bwd, result_fwd["vis_e"])

        tracks_world = traj_e[0].detach().cpu().numpy().astype(np.float32)
        if norm_scale is not None:
            scale = float(norm_scale.detach().cpu())
            translation = norm_translation.detach().cpu().numpy().astype(np.float32)
            tracks_world = (tracks_world - translation) / scale
            # X_norm = t + s (R X), so undo the rotation last.
            tracks_world = tracks_world @ norm_rotation.detach().cpu().numpy().astype(np.float32)
        visibility_global = None
        if vis_e is not None:
            visibility_global = vis_e[0].detach().cpu().numpy().astype(bool)
            finite_world = np.isfinite(tracks_world).all(axis=-1)
            visibility_global &= finite_world

        # The query observation is part of the predictor input. Keep the saved
        # trajectory anchored to the 3D point obtained by unprojecting the 2D
        # query through the configured reconstruction source.
        query_t = np.rint(sequence.queries_xytv[:, 2]).astype(np.int64)
        track_ids = np.arange(sequence.num_tracks)
        tracks_world[query_t, track_ids] = query_xyz_input_world
        if visibility_global is not None:
            visibility_global[query_t, track_ids] = True

        tracks_cam, tracks_xy = _project_world_tracks(source, tracks_world)
        return Prediction(
            tracks_xy_pixelspace=tracks_xy,
            tracks_xyz_cameraspace=tracks_cam,
            tracks_xyz_worldspace=tracks_world,
            supports_cross_view_tracking=True,
            visibility_global=visibility_global,
            visibility_perview=None,
            estimated_extrinsics_w2c=(
                source.extrinsics_w2c
                if self.reconstruction_source != "gt" else None
            ),
        )
