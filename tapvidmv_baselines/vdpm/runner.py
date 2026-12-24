"""Small runner around the official V-DPM implementation."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms as TF

VDPM_CONFIG_PATH = Path(__file__).resolve().parent / "configs/default.yaml"


@dataclass(frozen=True)
class PreprocessTransform:
    model_hw: tuple[int, int]
    scale_x: float
    scale_y: float


def load_config():
    return OmegaConf.load(VDPM_CONFIG_PATH)


def resolved_repo_path(cfg) -> Path:
    path = Path(cfg.paths.repo)
    assert path.exists(), f"V-DPM repo not found: {path}"
    return path


def resolved_checkpoint_path(cfg) -> Path:
    path = Path(cfg.paths.checkpoint)
    assert path.exists(), f"V-DPM checkpoint not found: {path}"
    return path


@contextmanager
def _repo_on_path(repo_path: Path):
    repo_str = str(repo_path.resolve())
    already_present = repo_str in sys.path
    if not already_present:
        sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        if not already_present:
            sys.path.remove(repo_str)


def _patch_dpt_posembed_cache():
    """Memoize the DPT head's positional-embedding builders.

    ``create_uv_grid`` and ``position_grid_to_embed`` are pure functions of the
    patch-grid size, yet the head rebuilds them on every decode pass. Windowed
    inference runs one decode per target frame (``windows * length`` per view),
    so a four-view sequence rebuilds the same grids thousands of times. Caching
    turns every call after the first into a lookup. Bit-identical: the cached
    tensors are exactly what the originals return, and the head only reads them.
    """
    import vggt.heads.dpt_head as dpt

    if getattr(dpt, "_tapvidmv_posembed_cached", False):
        return
    orig_uv = dpt.create_uv_grid
    orig_embed = dpt.position_grid_to_embed
    uv_cache: dict = {}
    embed_cache: dict = {}

    def cached_uv(width, height, aspect_ratio=None, dtype=None, device=None):
        key = (width, height, aspect_ratio, dtype, str(device))
        grid = uv_cache.get(key)
        if grid is None:
            grid = orig_uv(width, height, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
            uv_cache[key] = grid
        return grid

    def cached_embed(pos_grid, embed_dim, omega_0=100):
        key = (id(pos_grid), embed_dim, omega_0)
        emb = embed_cache.get(key)
        if emb is None:
            emb = orig_embed(pos_grid, embed_dim, omega_0=omega_0)
            embed_cache[key] = emb
        return emb

    dpt.create_uv_grid = cached_uv
    dpt.position_grid_to_embed = cached_embed
    dpt._tapvidmv_posembed_cached = True

    # The RoPE forward reads ``int(positions.max())`` to size its frequency
    # table, a GPU->CPU sync run twice per attention layer -- tens of
    # thousands of pipeline stalls per windowed view. Patch coordinates are
    # bounded by the patch grid, so a fixed-size table selects the exact same
    # rows through ``F.embedding`` and the sync can be dropped entirely.
    from vggt.layers.rope import RotaryPositionEmbedding2D

    if not getattr(RotaryPositionEmbedding2D, "_tapvidmv_fixed_table", False):
        _ROPE_TABLE_POSITIONS = 512

        def _forward_fixed_table(self, tokens, positions):
            assert tokens.size(-1) % 2 == 0, "Feature dimension must be even"
            assert positions.ndim == 3 and positions.shape[-1] == 2
            feature_dim = tokens.size(-1) // 2
            cos_comp, sin_comp = self._compute_frequency_components(
                feature_dim, _ROPE_TABLE_POSITIONS, tokens.device, tokens.dtype
            )
            vertical_features, horizontal_features = tokens.chunk(2, dim=-1)
            vertical_features = self._apply_1d_rope(vertical_features, positions[..., 0], cos_comp, sin_comp)
            horizontal_features = self._apply_1d_rope(horizontal_features, positions[..., 1], cos_comp, sin_comp)
            return torch.cat((vertical_features, horizontal_features), dim=-1)

        RotaryPositionEmbedding2D.forward = _forward_fixed_table
        RotaryPositionEmbedding2D._tapvidmv_fixed_table = True


def load_model(cfg, device: str):
    repo_path = resolved_repo_path(cfg)
    checkpoint_path = resolved_checkpoint_path(cfg)
    with _repo_on_path(repo_path):
        from dpm.model import VDPM

        _patch_dpt_posembed_cache()
        model_cfg = OmegaConf.create({"model": {"decoder_depth": int(cfg.model.decoder_depth)}})
        model = VDPM(model_cfg).to(device)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        load_info = model.load_state_dict(state_dict, strict=True)
        assert not load_info.missing_keys and not load_info.unexpected_keys
        model.eval()
        return model


def preprocess_video(images: np.ndarray, cfg) -> tuple[torch.Tensor, PreprocessTransform]:
    assert images.ndim == 4 and images.shape[-1] == 3
    height, width = images.shape[1:3]
    target_size = int(cfg.preprocess.target_size)
    patch_size = int(cfg.preprocess.patch_size)
    scale = target_size / max(height, width)
    model_h = max(patch_size, round(height * scale / patch_size) * patch_size)
    model_w = max(patch_size, round(width * scale / patch_size) * patch_size)

    to_tensor = TF.ToTensor()
    frames = []
    for frame in images:
        pil = Image.fromarray(frame).convert("RGB")
        pil = pil.resize((model_w, model_h), Image.Resampling.BICUBIC)
        frames.append(to_tensor(pil))

    transform = PreprocessTransform(
        model_hw=(model_h, model_w),
        scale_x=model_w / width,
        scale_y=model_h / height,
    )
    return torch.stack(frames), transform


def xy_to_model_pixels(xy: np.ndarray, transform: PreprocessTransform) -> np.ndarray:
    out = xy.astype(np.float32, copy=True)
    out[:, 0] = (out[:, 0] + 0.5) * transform.scale_x - 0.5
    out[:, 1] = (out[:, 1] + 0.5) * transform.scale_y - 0.5
    return out


def _sample_nearest(pointmap: torch.Tensor, query_t: np.ndarray, query_xy_model: np.ndarray) -> torch.Tensor:
    height, width = pointmap.shape[1:3]
    x = np.floor(query_xy_model[:, 0] + 0.5).astype(np.int64)
    y = np.floor(query_xy_model[:, 1] + 0.5).astype(np.int64)
    valid = (
        (query_xy_model[:, 0] >= -0.5)
        & (query_xy_model[:, 0] < width - 0.5)
        & (query_xy_model[:, 1] >= -0.5)
        & (query_xy_model[:, 1] < height - 0.5)
    )
    points = torch.full((query_t.shape[0], 3), float("nan"), dtype=pointmap.dtype, device=pointmap.device)
    if np.any(valid):
        ids = torch.from_numpy(np.flatnonzero(valid)).to(pointmap.device)
        points[ids] = pointmap[
            torch.from_numpy(query_t[valid]).to(pointmap.device),
            torch.from_numpy(y[valid]).to(pointmap.device),
            torch.from_numpy(x[valid]).to(pointmap.device),
        ]
    return points


def _sample_confidence(confmap: torch.Tensor, query_t: np.ndarray, query_xy_model: np.ndarray) -> torch.Tensor:
    height, width = confmap.shape[1:3]
    x = np.floor(query_xy_model[:, 0] + 0.5).astype(np.int64)
    y = np.floor(query_xy_model[:, 1] + 0.5).astype(np.int64)
    valid = (
        (query_xy_model[:, 0] >= -0.5)
        & (query_xy_model[:, 0] < width - 0.5)
        & (query_xy_model[:, 1] >= -0.5)
        & (query_xy_model[:, 1] < height - 0.5)
    )
    conf = torch.full((query_t.shape[0],), -torch.inf, dtype=confmap.dtype, device=confmap.device)
    if np.any(valid):
        ids = torch.from_numpy(np.flatnonzero(valid)).to(confmap.device)
        conf_values = confmap[
            torch.from_numpy(query_t[valid]).to(confmap.device),
            torch.from_numpy(y[valid]).to(confmap.device),
            torch.from_numpy(x[valid]).to(confmap.device),
        ]
        conf[ids] = conf_values.reshape(-1)
    return conf


def _decode_target_pointmap(model, images: torch.Tensor, features, patch_start_idx: int, target_t: int):
    num_frames = images.shape[1]
    cond_view_idxs = torch.full(
        (images.shape[0], num_frames),
        int(target_t),
        dtype=torch.int64,
        device=images.device,
    )
    decoded_tokens = model.decoder(images, features, patch_start_idx, cond_view_idxs)
    padded_decoded_tokens = [None] * len(features)
    for idx, layer_idx in enumerate(model.point_head.intermediate_layer_idx):
        padded_decoded_tokens[layer_idx] = decoded_tokens[idx]
    return model.point_head(padded_decoded_tokens, images, patch_start_idx)


# The released V-DPM decodes a view in one attention pass over all of its
# frames, which fits a 95 GB GPU up to SINGLE_PASS_MAX_FRAMES frames; longer
# views run in overlapping windows chained with the shared scheme in
# tapvidmv_baselines/windowed.py (Sim(3) fits on the windows' shared frames,
# track handover on the window's first/last image). Within a window the model
# runs exactly as its released inference.
SINGLE_PASS_MAX_FRAMES = 160
WINDOW_LEN = 128
WINDOW_STRIDE = 64


def predict_view(
        model,
        images: np.ndarray,
        query_xyt: np.ndarray,
        cfg,
        device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert query_xyt.ndim == 2 and query_xyt.shape[1] == 3

    images_t, transform = preprocess_video(images, cfg)
    images_t = images_t.to(device)
    query_t = np.rint(query_xyt[:, 2]).astype(np.int64)
    query_xy_model = xy_to_model_pixels(query_xyt[:, :2], transform)

    with _repo_on_path(resolved_repo_path(cfg)):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        autocast_amp = torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.bfloat16)
        num_frames = images.shape[0]
        num_queries = query_xyt.shape[0]
        tracks_cam = torch.full((num_frames, num_queries, 3), float("nan"), dtype=torch.float32, device=device)
        visibility = torch.zeros((num_frames, num_queries), dtype=torch.bool, device=device)
        estimated_depth = np.zeros((num_frames, *transform.model_hw), dtype=np.float32)
        estimated_intrinsics = np.zeros((num_frames, 3, 3), dtype=np.float32)
        estimated_extrinsics_w2c = np.zeros((num_frames, 4, 4), dtype=np.float32)
        confidence_min = float(cfg.inference.confidence_min)

        full_images = images_t.unsqueeze(0)
        print(f"V-DPM full-sequence forward frames=0:{num_frames} queries={num_queries}", flush=True)
        with torch.no_grad(), autocast_amp:
            features, patch_start_idx = model.aggregator(full_images)
            assert features[-1].device.type == "cpu", (
                "vdpm aggregator returned GPU intermediates; apply "
                "tapvidmv_baselines/vdpm/upstream.patch to the vdpm checkout")
            # The aggregator hands back CPU-resident intermediates; only the
            # camera head, the decoder taps, and its last-layer conditioning
            # tokens are read again, so upload just those entries.
            used_layer_idxs = sorted(
                set(model.decoder.intermediate_layer_idx)
                | set(model.point_head.intermediate_layer_idx)
                | {len(features) - 1}
            )
            for layer_idx in used_layer_idxs:
                features[layer_idx] = features[layer_idx].to(device)
            torch.cuda.empty_cache()
            pose_enc = model.camera_head(features)[-1]
        extrinsics_cw, intrinsics = pose_encoding_to_extri_intri(pose_enc, transform.model_hw)
        extrinsics_cw = extrinsics_cw[0].float()
        intrinsics = intrinsics[0].float()
        # The AMP pose head can emit rotations slightly off SO(3), which the
        # saved-extrinsics orthonormality contract rejects; project each
        # rotation to the nearest one before any downstream use.
        rot = extrinsics_cw[:, :3, :3]
        gram_dev = (rot @ rot.transpose(1, 2) - torch.eye(3, device=rot.device)).abs().max()
        print(f"V-DPM pose orthonormality max deviation {gram_dev:.2e}", flush=True)
        u, _, vt = torch.linalg.svd(rot)
        flip = torch.linalg.det(u @ vt) < 0
        u[flip, :, -1] *= -1
        extrinsics_cw[:, :3, :3] = u @ vt
        assert extrinsics_cw.shape[0] == num_frames
        assert intrinsics.shape[0] == num_frames

        query_ids = torch.arange(num_queries, device=device)
        for target_t in range(num_frames):
            with torch.no_grad(), autocast_amp:
                pts3d, confmap = _decode_target_pointmap(
                    model,
                    full_images,
                    features,
                    patch_start_idx,
                    target_t,
                )
            assert tuple(pts3d.shape[2:4]) == transform.model_hw
            rot = extrinsics_cw[target_t, :3, :3].float()
            trans = extrinsics_cw[target_t, :3, 3].float()
            points_world = pts3d[0].float()
            points_cam_self = torch.einsum("ij,hwj->hwi", rot, points_world[target_t]) + trans
            estimated_depth[target_t] = points_cam_self[..., 2].detach().cpu().numpy().astype(np.float32)
            estimated_intrinsics[target_t] = intrinsics[target_t].detach().cpu().numpy().astype(np.float32)
            extrinsic_4x4 = torch.eye(4, dtype=torch.float32, device=device)
            extrinsic_4x4[:3, :] = extrinsics_cw[target_t]
            estimated_extrinsics_w2c[target_t] = extrinsic_4x4.detach().cpu().numpy()

            points_ref = _sample_nearest(points_world, query_t, query_xy_model).float()
            conf = _sample_confidence(confmap[0], query_t, query_xy_model).float()
            points_cam = (rot @ points_ref[..., None]).squeeze(-1) + trans
            candidate_visible = (
                    torch.isfinite(points_cam).all(dim=-1)
                    & (points_cam[:, 2] > 0.0)
                    & torch.isfinite(conf)
                    & (conf >= confidence_min)
            )
            tracks_cam[target_t, query_ids[candidate_visible]] = points_cam[candidate_visible]
            visibility[target_t, query_ids[candidate_visible]] = True
            del pts3d, confmap, points_world, points_cam_self

        del features, full_images, pose_enc, extrinsics_cw, intrinsics
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tracks_np = tracks_cam.detach().cpu().numpy().astype(np.float32)
    original_h, original_w = images.shape[1:3]
    estimated_depth_original = np.zeros((num_frames, original_h, original_w), dtype=np.float32)
    for frame_t in range(num_frames):
        estimated_depth_original[frame_t] = np.asarray(
            Image.fromarray(estimated_depth[frame_t]).resize((original_w, original_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    estimated_intrinsics_original = estimated_intrinsics.copy()
    estimated_intrinsics_original[:, 0, :] /= transform.scale_x
    estimated_intrinsics_original[:, 1, :] /= transform.scale_y
    estimated_intrinsics_original[:, 0, 2] = (estimated_intrinsics[:, 0, 2] + 0.5) / transform.scale_x - 0.5
    estimated_intrinsics_original[:, 1, 2] = (estimated_intrinsics[:, 1, 2] + 0.5) / transform.scale_y - 0.5

    assert np.isfinite(estimated_intrinsics_original).all()
    assert np.isfinite(estimated_extrinsics_w2c).all()
    return (
        tracks_np,
        visibility.detach().cpu().numpy(),
        np.nan_to_num(estimated_depth_original, nan=0.0, posinf=0.0, neginf=0.0),
        estimated_intrinsics_original,
        estimated_extrinsics_w2c,
    )


def _window_run(model, window_images, query_pixels_by_frame, start, end, cfg, device):
    """One released-style V-DPM forward over frames ``start..end`` -> WindowRun."""
    from tapvidmv.tapvidmv_baselines.windowed import WindowRun, _pointmap_reprojection_residuals
    with _repo_on_path(resolved_repo_path(cfg)):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        autocast_amp = torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.bfloat16)
        length = end - start + 1
        confidence_min = float(cfg.inference.confidence_min)
        full_images = window_images.unsqueeze(0)
        with torch.no_grad(), autocast_amp:
            features, patch_start_idx = model.aggregator(full_images)
            assert features[-1].device.type == "cpu", "apply tapvidmv_baselines/vdpm/upstream.patch"
            used_layer_idxs = sorted(
                set(model.decoder.intermediate_layer_idx)
                | set(model.point_head.intermediate_layer_idx)
                | {len(features) - 1}
            )
            for layer_idx in used_layer_idxs:
                features[layer_idx] = features[layer_idx].to(device)
            torch.cuda.empty_cache()
            pose_enc = model.camera_head(features)[-1]
        extrinsics_cw, intrinsics = pose_encoding_to_extri_intri(pose_enc, tuple(window_images.shape[2:4]))
        extrinsics_cw = extrinsics_cw[0].float()
        intrinsics = intrinsics[0].float()
        rot = extrinsics_cw[:, :3, :3]
        u, _, vt = torch.linalg.svd(rot)
        flip = torch.linalg.det(u @ vt) < 0
        u[flip, :, -1] *= -1
        extrinsics_cw[:, :3, :3] = u @ vt
        height, width = window_images.shape[2:4]
        pts3d_own = np.zeros((length, height, width, 3), dtype=np.float32)
        traj_first = np.zeros((length, height, width, 3), dtype=np.float32)
        traj_last = np.zeros((length, height, width, 3), dtype=np.float32)
        query_samples = {
            frame: np.full((length, pixels.shape[0], 3), np.nan, dtype=np.float32)
            for frame, pixels in query_pixels_by_frame.items()
        }
        for target_t in range(length):
            with torch.no_grad(), autocast_amp:
                pts3d, confmap = _decode_target_pointmap(model, full_images, features, patch_start_idx, target_t)
            points_world = pts3d[0].float()   # [L, h, w, 3]: every window frame's pixels at time target_t
            pts3d_own[target_t] = points_world[target_t].cpu().numpy()
            traj_first[target_t] = points_world[0].cpu().numpy()
            traj_last[target_t] = points_world[length - 1].cpu().numpy()
            for frame, pixels in query_pixels_by_frame.items():
                local = np.full(pixels.shape[0], frame - start, dtype=np.int64)
                pts = _sample_nearest(points_world, local, pixels).float()
                conf = _sample_confidence(confmap[0], local, pixels).float()
                keep = torch.isfinite(pts).all(dim=-1) & torch.isfinite(conf) & (conf >= confidence_min)
                pts[~keep] = float("nan")
                query_samples[frame][target_t] = pts.cpu().numpy()
            del pts3d, confmap, points_world
        c2w = np.zeros((length, 4, 4), dtype=np.float32)
        for t in range(length):
            e = np.eye(4, dtype=np.float64)
            e[:3, :] = extrinsics_cw[t].detach().cpu().numpy().astype(np.float64)
            c2w[t] = np.linalg.inv(e).astype(np.float32)
        intrinsics_np = intrinsics.detach().cpu().numpy().astype(np.float32)
        del features, full_images, pose_enc, extrinsics_cw, intrinsics
        torch.cuda.empty_cache()
    return WindowRun(
        start=start, end=end, pts3d=pts3d_own, traj_first=traj_first, traj_last=traj_last,
        c2w=c2w, intrinsics=intrinsics_np,
        camera_residuals=_pointmap_reprojection_residuals(pts3d_own, c2w, intrinsics_np),
        query_samples=query_samples,
    )


def predict_view_windowed(model, images: np.ndarray, query_xyt: np.ndarray, cfg, device: str):
    """Windowed counterpart of :func:`predict_view` (same return contract)."""
    from tapvidmv.tapvidmv_baselines.windowed import (
        _windows_strided, chain_windows, track_query_group, assemble_view_geometry,
        project_to_raster, handover_from_fields, primary_window_index,
    )
    images_t, transform = preprocess_video(images, cfg)
    num_frames = images.shape[0]
    query_t = np.rint(query_xyt[:, 2]).astype(np.int64)
    query_xy_model = xy_to_model_pixels(query_xyt[:, :2], transform)
    windows = _windows_strided(num_frames, WINDOW_LEN, WINDOW_STRIDE)
    query_frames = np.unique(query_t) if query_t.size else np.array([], dtype=np.int64)
    print(f"V-DPM windowed forward frames={num_frames} windows={len(windows)} queries={query_xyt.shape[0]}", flush=True)
    window_runs = []
    for window_index, (start, end) in enumerate(windows):
        pixels_by_frame = {
            int(frame): query_xy_model[query_t == frame]
            for frame in query_frames
            if primary_window_index(windows, int(frame)) == window_index
        }
        window_runs.append(_window_run(model, images_t[start:end + 1].to(device), pixels_by_frame, start, end, cfg, device))
    debug_rows: list[str] = []
    sim3_to_view = chain_windows(window_runs, 0, debug_rows)
    w2c, intrinsics_model, depth_model, _pointmap = assemble_view_geometry(window_runs, sim3_to_view, windows, num_frames)
    num_queries = query_xyt.shape[0]
    tracks_view = np.full((num_frames, num_queries, 3), np.nan, dtype=np.float32)
    for frame in query_frames:
        ids = np.flatnonzero(query_t == frame)
        tracks_view[:, ids] = track_query_group(
            window_runs, sim3_to_view, windows, int(frame), ids.size, num_frames, project_to_raster, handover_from_fields
        )
    # Camera-space tracks per frame (the released contract) and the same
    # front-of-camera gating as the full-sequence path.
    tracks_cam = np.einsum("tij,tnj->tni", w2c[:, :3, :3], tracks_view) + w2c[:, None, :3, 3]
    tracks_cam[~(np.isfinite(tracks_cam).all(axis=-1) & (tracks_cam[..., 2] > 0.0))] = np.nan
    visibility = np.isfinite(tracks_cam).all(axis=-1)
    original_h, original_w = images.shape[1:3]
    depth_native = np.zeros((num_frames, original_h, original_w), dtype=np.float32)
    for frame_t in range(num_frames):
        d = np.nan_to_num(depth_model[frame_t], nan=0.0, posinf=0.0, neginf=0.0)
        depth_native[frame_t] = np.asarray(
            Image.fromarray(d).resize((original_w, original_h), Image.Resampling.BILINEAR), dtype=np.float32
        )
    intrinsics_native = intrinsics_model.copy()
    intrinsics_native[:, 0, :] /= transform.scale_x
    intrinsics_native[:, 1, :] /= transform.scale_y
    intrinsics_native[:, 0, 2] = (intrinsics_model[:, 0, 2] + 0.5) / transform.scale_x - 0.5
    intrinsics_native[:, 1, 2] = (intrinsics_model[:, 1, 2] + 0.5) / transform.scale_y - 0.5
    assert np.isfinite(intrinsics_native).all() and np.isfinite(w2c).all()
    return tracks_cam.astype(np.float32), visibility, depth_native, intrinsics_native, w2c
