"""Small MV-TAP model runner used by TAPVid-MV predictors."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from tapvidmv.tapvidmv_baselines.mvtap.debug import debug_2d_enabled
from tapvidmv.tapvidmv_baselines.mvtap.debug import write_mvtap_2d_debug

if TYPE_CHECKING:
    from tapvidmv import dataloading
    from tapvidmv.predictors.reconstruction_sources import ReconstructionSource

MVTAP_CONFIG_PATH = Path(__file__).resolve().parent / "configs/default.yaml"


def load_config():
    """Load MV-TAP settings and verify the configured repo and checkpoint."""
    cfg = OmegaConf.load(MVTAP_CONFIG_PATH)
    repo = resolved_repo_path(cfg)
    checkpoint = resolved_checkpoint_path(cfg)
    assert repo.exists(), f"MV-TAP repo not found: {repo}"
    assert checkpoint.exists(), f"MV-TAP checkpoint not found: {checkpoint}"
    return cfg


def resolved_repo_path(cfg) -> Path:
    """Return the absolute upstream MV-TAP checkout path."""
    return Path(cfg.paths.repo).resolve()


def resolved_checkpoint_path(cfg) -> Path:
    """Return the absolute MV-TAP checkpoint path."""
    return Path(cfg.paths.checkpoint).resolve()


def load_model(cfg, device: str):
    """Instantiate MV-TAP and restore its Lightning checkpoint strictly."""
    assert cfg.model.model_resolution_H is not None
    assert cfg.model.model_resolution_W is not None
    repo = resolved_repo_path(cfg)
    checkpoint_path = resolved_checkpoint_path(cfg)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from models.mvtap import MVTAP

    model = MVTAP(**cfg.model).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = {key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()}
    load_info = model.load_state_dict(state_dict, strict=True)
    assert not load_info.missing_keys and not load_info.unexpected_keys
    model.eval()
    return model


def mvtap_forward(
        cfg,
        model,
        sequence: dataloading.SequenceData,
        source: ReconstructionSource,
        queries_native: np.ndarray,
        view_ids: np.ndarray,
        device: str,
        *,
        support_queries_native: np.ndarray | None = None,
        debug_root: Path | None = None,
        debug_tag: str = "mvtap",
        debug_track_ids: np.ndarray | None = None,
):
    """Run forward and optional backward passes, returning native-resolution tracks."""
    eval_count = queries_native.shape[1]
    if support_queries_native is not None and support_queries_native.shape[1] > 0:
        queries_for_model = np.concatenate([queries_native, support_queries_native], axis=1)
    else:
        queries_for_model = queries_native
    tracks_fwd, vis_fwd, debug_video, tracks_fwd_model, queries_model = _mvtap_single_direction(
        cfg,
        model,
        sequence,
        source,
        queries_for_model,
        view_ids,
        device,
        reverse_time=False,
        return_debug=debug_root is not None and debug_2d_enabled(),
    )
    if bool(cfg.inference.bidirectional):
        tracks_bwd, vis_bwd, _debug_video_bwd, tracks_bwd_model, _queries_model_bwd = _mvtap_single_direction(
            cfg,
            model,
            sequence,
            source,
            queries_for_model,
            view_ids,
            device,
            reverse_time=True,
            return_debug=debug_root is not None and debug_2d_enabled(),
        )
        valid_query = queries_for_model[..., 0] < sequence.num_frames
        query_t = np.rint(np.where(valid_query, queries_for_model[..., 0], 0.0)).astype(np.int64)
        use_bwd = np.arange(sequence.num_frames)[:, None, None] < query_t.T[None]
        use_bwd &= valid_query.T[None]
        tracks_xy = np.where(use_bwd[..., None], tracks_bwd, tracks_fwd)
        visibility = np.where(use_bwd, vis_bwd, vis_fwd)
        tracks_xy_model = np.where(use_bwd[..., None], tracks_bwd_model, tracks_fwd_model)
        tracks_xy = tracks_xy[:, :eval_count]
        visibility = visibility[:, :eval_count]
        tracks_xy_model = tracks_xy_model[:, :eval_count]
    else:
        tracks_xy = tracks_fwd[:, :eval_count]
        visibility = vis_fwd[:, :eval_count]
        tracks_xy_model = tracks_fwd_model[:, :eval_count]
    if debug_root is not None and debug_2d_enabled():
        if debug_track_ids is None:
            debug_track_ids = np.arange(eval_count, dtype=np.int64)
        write_mvtap_2d_debug(
            debug_video,
            tracks_xy_model,
            visibility,
            queries_model[:, :eval_count],
            view_ids,
            debug_track_ids,
            debug_root,
            debug_tag,
        )
    return tracks_xy, visibility


def _mvtap_single_direction(
        cfg,
        model,
        sequence: dataloading.SequenceData,
        source: ReconstructionSource,
        queries_native: np.ndarray,
        view_ids: np.ndarray,
        device: str,
        *,
        reverse_time: bool,
        return_debug: bool,
):
    """Run MV-TAP in one temporal direction with integer-center resizing."""
    image_hw = {view.image_hw for view in sequence.views}
    assert len(image_hw) == 1
    native_h, native_w = next(iter(image_hw))
    model_h = int(cfg.model.model_resolution_H)
    model_w = int(cfg.model.model_resolution_W)
    assert native_w > 1 and native_h > 1
    assert model_w > 1 and model_h > 1
    scale_x = (model_w - 1) / (native_w - 1)
    scale_y = (model_h - 1) / (native_h - 1)
    assert queries_native.ndim == 3
    assert queries_native.shape[0] == len(view_ids)
    assert queries_native.shape[2] == 3

    video = np.stack([sequence.views[int(view_id)].images for view_id in view_ids], axis=0)
    intrinsics = source.intrinsics[view_ids].copy()
    extrinsics = source.extrinsics_w2c[view_ids].copy()
    if reverse_time:
        video = video[:, ::-1].copy()
        intrinsics = intrinsics[:, ::-1].copy()
        extrinsics = extrinsics[:, ::-1].copy()
    video_t = torch.from_numpy(video).permute(0, 1, 4, 2, 3).float()
    video_t = video_t.reshape(len(view_ids) * sequence.num_frames, 3, native_h, native_w)
    video_t = F.interpolate(video_t, size=(model_h, model_w), mode="bilinear", align_corners=True)
    video_t = video_t.reshape(len(view_ids), sequence.num_frames, 3, model_h, model_w)
    debug_video = None
    if return_debug:
        debug_video = video_t.permute(0, 1, 3, 4, 2).clamp(0, 255).byte().cpu().numpy()
    video_t = video_t[None].to(device)

    queries = queries_native.copy()
    valid_query = queries[..., 0] < sequence.num_frames
    queries_model = queries_native.copy()
    valid_query_model = queries_model[..., 0] < sequence.num_frames
    queries_model[..., 1] = np.where(valid_query_model, queries_model[..., 1] * scale_x, queries_model[..., 1])
    queries_model[..., 2] = np.where(valid_query_model, queries_model[..., 2] * scale_y, queries_model[..., 2])
    if reverse_time:
        queries[..., 0] = np.where(valid_query, sequence.num_frames - 1 - queries[..., 0], queries[..., 0])
    queries[..., 0] = np.where(valid_query, queries[..., 0], sequence.num_frames + int(cfg.model.window_len))
    queries[..., 1:] = np.where(valid_query[..., None], queries[..., 1:], 0.0)
    queries[..., 1] = np.where(valid_query, queries[..., 1] * scale_x, queries[..., 1])
    queries[..., 2] = np.where(valid_query, queries[..., 2] * scale_y, queries[..., 2])

    intrinsics[..., 0, :] *= scale_x
    intrinsics[..., 1, :] *= scale_y
    with torch.no_grad():
        coords, vis, conf, _train_data = model(
            video_t,
            torch.from_numpy(queries)[None].float().to(device),
            torch.from_numpy(intrinsics)[None].float().to(device),
            torch.from_numpy(extrinsics)[None].float().to(device),
            iters=int(cfg.inference.iters),
            is_train=False,
        )

    tracks_xy_model = coords[0].permute(1, 2, 0, 3).detach().cpu().numpy().astype(np.float32)
    tracks_xy = tracks_xy_model.copy()
    tracks_xy[..., 0] /= scale_x
    tracks_xy[..., 1] /= scale_y
    visibility = (vis * conf)[0].permute(1, 2, 0).detach().cpu().numpy() > float(cfg.inference.visibility_threshold)
    if reverse_time:
        tracks_xy = tracks_xy[::-1].copy()
        tracks_xy_model = tracks_xy_model[::-1].copy()
        visibility = visibility[::-1].copy()
    visibility &= valid_query.T[None]
    for local_view_idx in range(len(view_ids)):
        valid = queries_native[local_view_idx, :, 0] < sequence.num_frames
        query_t = np.rint(queries_native[local_view_idx, valid, 0]).astype(np.int64)
        track_ids = np.flatnonzero(valid)
        tracks_xy[query_t, track_ids, local_view_idx] = queries_native[local_view_idx, valid, 1:]
        tracks_xy_model[query_t, track_ids, local_view_idx] = queries_model[local_view_idx, valid, 1:]
        visibility[query_t, track_ids, local_view_idx] = True
    return tracks_xy, visibility, debug_video, tracks_xy_model, queries_model
