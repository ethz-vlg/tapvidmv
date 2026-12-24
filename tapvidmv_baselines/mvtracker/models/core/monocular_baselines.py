"""Wrappers that expose monocular trackers through MVTracker's model API.

Each wrapper translates the shared RGB-D/query contract to one upstream
baseline. ``MonocularToMultiViewAdapter`` runs such models independently in
the query view and returns world trajectories to the common evaluator.
"""

import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Tuple

import math
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn as nn

from tapvidmv.tapvidmv_baselines.mvtracker.datasets.utils import transform_scene
from tapvidmv.tapvidmv_baselines.mvtracker.models.core.model_utils import bilinear_sample2d, \
    get_points_on_a_grid, pixel_xy_and_camera_z_to_world_space
from tapvidmv.tapvidmv_baselines.mvtracker.utils.visualizer_mp4 import Visualizer
from tapvidmv.tapvidmv_baselines.st4rtrack.wrapper import make_st4rtrack_images_landscape

COTRACKER_HUB_REPO = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"


def fill_depth_last_valid_in_time(camera_z, invalid):
    """Replace invalid per-track depth samples with the track's most recent
    valid sample; leading gaps take the first valid sample instead, and
    all-invalid tracks stay NaN. Temporal distance is not compared: any
    previous valid sample wins over a closer future one.

    camera_z: (T, N) float with NaN at invalid entries; invalid: (T, N) bool.
    """
    T, N = camera_z.shape
    time_index = torch.arange(T, device=camera_z.device)[:, None].expand(T, N)
    valid = ~invalid & torch.isfinite(camera_z)
    # Most recent valid index at or before t (-1 when none yet).
    prev_idx = torch.where(valid, time_index, torch.full_like(time_index, -1))
    prev_idx = torch.cummax(prev_idx, dim=0).values
    # Earliest valid index at or after t (T when none).
    next_idx = torch.where(valid, time_index, torch.full_like(time_index, T))
    next_idx = torch.flip(torch.cummin(torch.flip(next_idx, dims=[0]), dim=0).values, dims=[0])
    use_prev = prev_idx >= 0
    source_idx = torch.where(use_prev, prev_idx.clamp(min=0), next_idx.clamp(max=T - 1))
    filled = torch.gather(camera_z, 0, source_idx)
    has_any = use_prev | (next_idx < T)
    return torch.where(invalid & has_any, filled, camera_z)


class CoTrackerOfflineWrapper(nn.Module):
    """Expose offline CoTracker inference as a monocular 2D tracker."""

    def __init__(self, model_name="cotracker3_offline", grid_size=10, backward_tracking=False):
        """Load a pinned CoTracker hub model and support-grid settings."""
        super(CoTrackerOfflineWrapper, self).__init__()
        self.grid_size = grid_size
        self.backward_tracking = backward_tracking
        self.cotracker = torch.hub.load(COTRACKER_HUB_REPO, model_name)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries through one complete video."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape

        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)

        # Forward pass: https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py#L36
        pred_tracks, pred_visibility = self.cotracker(
            video=rgbs[None].float(),
            queries=queries[None].float(),
            grid_size=self.grid_size,
            backward_tracking=self.backward_tracking,
        )

        return {"traj_2d": pred_tracks[0], "vis": pred_visibility[0]}


class CoTrackerOnlineWrapper(nn.Module):
    """Expose streaming CoTracker inference without retaining GPU video input."""

    accepts_cpu_video = True

    def __init__(self, model_name="cotracker3_online", grid_size=10):
        """Load a pinned online CoTracker and support-grid setting."""
        super(CoTrackerOnlineWrapper, self).__init__()
        self.grid_size = grid_size
        self.cotracker = torch.hub.load(COTRACKER_HUB_REPO, model_name)
        # The hub predictor sizes its support grid from this attribute; the
        # grid_size call argument is ignored whenever queries are provided.
        if self.grid_size > 0:
            self.cotracker.support_grid_size = self.grid_size

    def forward(self, rgbs, queries, **kwargs):
        """Initialize queries once and stream overlapping model windows."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape

        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        assert T > self.cotracker.step

        # Forward pass: https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py#L230
        model_device = next(self.cotracker.parameters()).device
        self.cotracker(
            video_chunk=rgbs[None, :1].to(device=model_device, dtype=torch.float32),
            queries=queries[None].to(device=model_device, dtype=torch.float32),
            grid_size=self.grid_size,
            is_first_step=True,
            add_support_grid=self.grid_size > 0,
        )
        for t in range(0, T - self.cotracker.step, self.cotracker.step):
            video_chunk = rgbs[None, t: t + self.cotracker.step * 2].to(
                device=model_device,
                dtype=torch.float32,
            )
            # add_support_grid must be repeated on every streamed window: the
            # hub predictor only slices the appended support-grid points off
            # its output when the flag is set, otherwise it returns N+grid^2
            # tracks and the per-view concatenation downstream misaligns.
            pred_tracks, pred_visibility = self.cotracker(
                video_chunk=video_chunk,
                add_support_grid=self.grid_size > 0,
            )
        assert pred_tracks.shape[:3] == (1, T, N), pred_tracks.shape

        return {"traj_2d": pred_tracks[0], "vis": pred_visibility[0]}


class AllTrackerWrapper(nn.Module):
    """Expose AllTracker's dense all-pairs tracker as a monocular 2D tracker.

    Upstream contract (github.com/aharley/alltracker @ e7553135, nets/alltracker.py):
      - ``forward_sliding(images, iters, ...)`` takes RGB ``(B, T, 3, H, W)``
        float in 0..255; normalization is internal (/255 + ImageNet mean/std,
        alltracker.py:370-374) so inputs must NOT be pre-normalized.
      - Arbitrary H, W (replicate-padded to multiples of 64 internally).
      - The model tracks DENSELY and only from frame 0 of the clip it is
        given: it returns per-frame flow ``(B, T, 2, H, W)`` w.r.t. clip
        frame 0 plus visconf ``(B, T, 2, H, W)`` (ch0 visibility, ch1
        confidence, both sigmoid [0,1]), accumulated on CPU
        (alltracker.py:363,430-431). CUDA is mandatory (get_fmaps calls
        .cuda(), alltracker.py:192).
      - No support points; the dense field is its own support.

    Wrapper contract (the shared monocular-adapter signature):
      - ``rgbs``: ``(T, 3, H, W)`` float 0..255 on the benchmark's resized
        raster; may live on CPU (windows are moved to GPU internally).
      - ``queries``: ``(N, 3)`` rows ``[t, x, y]`` in pixels of that raster,
        integer-center convention, arbitrary query timesteps.
      - Returns ``{"traj_2d": (T, N, 2) pixels, "vis": (T, N) bool}``.

    Conversion performed here: queries are grouped by timestep; per unique t
    one dense forward pass runs on ``video[t:]``. Sparse tracks are read from
    the dense maps at the query pixel rounded to the nearest integer, matching
    the official sparse evaluation (test_dense_on_sparse.py:163-195).
    Visibility is the official visibility*confidence product thresholded at
    0.6, with the query frame forced visible. Frames BEFORE a query's
    timestep are NaN, covered by the evaluation harness's own pass on the
    time-flipped video (reconstruction_conditioned.py, result_bwd).
    """

    accepts_cpu_video = True

    def __init__(self, checkpoint_path="checkpoints/alltracker_e755313.pth", iters=4):
        super(AllTrackerWrapper, self).__init__()
        alltracker_root = Path("alltracker")
        assert alltracker_root.exists()
        sys.path.insert(0, str(alltracker_root))
        from nets.alltracker import Net

        self.iters = iters
        # init_weights=True would download a convnext backbone only to be
        # overwritten by the checkpoint below.
        self.model = Net(seqlen=16, init_weights=False)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict["model"], strict=True)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries via dense passes per query timestep."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)

        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij",
        )
        grid_xy = torch.stack([grid_x, grid_y], dim=0)[None, None]  # (1, 1, 2, H, W)

        video = rgbs[None].cpu().float()  # forward_sliding accumulates on CPU

        def dense_pass(clip):
            # forward_sliding mishandles very short clips; pad by repeating
            # the last frame and slice the outputs back to the true length.
            clip_len = clip.shape[1]
            if clip_len < 8:
                clip = torch.cat([clip, clip[:, -1:].repeat(1, 8 - clip_len, 1, 1, 1)], dim=1)
            flows, visconfs, _, _ = self.model.forward_sliding(
                clip, iters=self.iters, sw=None, is_training=False)
            return flows.cpu()[:, :clip_len], visconfs.cpu()[:, :clip_len]

        traj_2d = torch.zeros(T, N, 2)
        vis = torch.zeros(T, N)
        query_t_all = queries[:, 0].long().cpu()
        with torch.no_grad():
            for query_t in query_t_all.unique():
                mask = query_t_all == query_t
                traj_maps = grid_xy.repeat(1, T, 1, 1, 1)
                visconf_maps = torch.zeros(1, T, 2, H, W)
                if query_t < T - 1:
                    flows, visconfs = dense_pass(video[:, query_t:])
                    traj_maps[:, query_t:] = flows + grid_xy
                    visconf_maps[:, query_t:] = visconfs
                xy = queries[mask, 1:].round().long().cpu()
                xy[:, 0] = xy[:, 0].clamp(0, W - 1)
                xy[:, 1] = xy[:, 1].clamp(0, H - 1)
                traj_2d[:, mask] = traj_maps[0, :, :, xy[:, 1], xy[:, 0]].permute(0, 2, 1)
                visconf = visconf_maps[0, :, :, xy[:, 1], xy[:, 0]].permute(0, 2, 1)
                vis[:, mask] = visconf[..., 0] * visconf[..., 1]
                # NaN the identity-grid readouts before the query frame so a
                # missing backward stitch screams.
                traj_2d[:query_t, mask] = float("nan")
                vis[query_t, mask] = 1.0

        device = queries.device
        return {"traj_2d": traj_2d.to(device), "vis": (vis > 0.6).to(device)}


class MegaFlowWrapper(nn.Module):
    """Expose MegaFlow's dense first-frame tracking as a monocular 2D tracker.

    Upstream contract (github.com/cvg/megaflow @ ee5b6181,
    megaflow/model/megaflow.py):
      - ``MegaFlow(fuse_cnn=True, use_temporal_attn=True, fix_width=True)``
        with the ``megaflow-track.safetensors`` checkpoint (Kubric-finetuned
        tracking variant; strict load verified).
      - ``forward_track(imgs, num_reg_refine=8)`` takes RGB
        ``(B, T, 3, H, W)`` float 0..255 (ImageNet normalization internal,
        megaflow.py:615) and returns dense ``flow_final (B, T, 2, H, W)`` =
        flow from FRAME 0 of the clip to every frame, each matched DIRECTLY
        against the anchor — the official demo's path.
        ``forward_track_sliding`` must NOT be used: it chains 16-frame
        windows via flow priors and drifts badly on long clips (errors
        rising to hundreds of px, verified on VOTSp with jumps at the
        window stride).
      - forward_track memory is linear in T, so long clips run as chunks of
        ``[frame0, chunk...]``: every frame still matches the global anchor
        and no state is carried between chunks.
      - Demo raster (calculate_dynamic_size): width 518, height quantized
        to the 14px ViT patch.
      - Point tracks = dense map sampled at query pixels rounded to integers
        (track_trainer.py:135-160); per unique query timestep one suffix-clip
        pass; frames before the query stay untracked.
      - NO visibility/occlusion output (RAFTUpdateBlock built without
        predict_visconf, megaflow.py:233): visibility is None and the
        prediction omits the visibility file (same treatment as PIPs++).
      - Official iteration count num_reg_refine=8; bf16 autocast.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis None. Pre-query frames are NaN, covered by the evaluation
    harness's time-flipped second pass.
    """

    accepts_cpu_video = True

    def __init__(self, checkpoint_path="checkpoints/megaflow-track.safetensors", num_reg_refine=8, chunk=100):
        super(MegaFlowWrapper, self).__init__()
        from safetensors.torch import load_file as _load_safetensors

        megaflow_root = Path("megaflow")
        assert megaflow_root.exists()
        sys.path.insert(0, str(megaflow_root))
        from megaflow.model import MegaFlow

        self.num_reg_refine = num_reg_refine
        self.chunk = chunk
        self.model = MegaFlow(fuse_cnn=True, use_temporal_attn=True, fix_width=True)
        load_info = self.model.load_state_dict(
            _load_safetensors(checkpoint_path, device="cpu"), strict=False)
        assert not load_info.missing_keys and not load_info.unexpected_keys

    def _anchored_track(self, clip, device):
        """flow_final for every frame of ``clip`` vs clip frame 0, chunked."""
        n = clip.shape[1]
        anchor = clip[:, :1]
        parts = [torch.zeros(1, 2, clip.shape[3], clip.shape[4])]
        for start in range(1, n, self.chunk):
            frames = torch.cat([anchor, clip[:, start:start + self.chunk]], dim=1).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                flow = self.model.forward_track(frames, num_reg_refine=self.num_reg_refine)["flow_final"]
            expected = frames.shape[1] - 1
            if flow.dim() == 4:
                # 2-frame segments short-circuit to the pairwise forward
                # (megaflow.py:609) whose flow_final may come without a time
                # dim: (B, 2, H, W) with dim 1 the flow channel, not time.
                rows = flow[0][None]
            else:
                # (B, t, 2, H, W); t is either the full segment (row 0 = the
                # anchor's zero flow) or only the non-anchor frames — the
                # 2-frame short-circuit keeps a singleton time dim.
                rows = flow[0]
                if rows.shape[0] == expected + 1:
                    rows = rows[1:]
            assert rows.shape[0] == expected, (rows.shape, frames.shape)
            parts.append(rows.float().cpu())
            del flow, frames
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.cat(parts, dim=0)  # (n, 2, h, w)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries via chunked anchored dense passes."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        w = 518
        h = max(14, int(round(H * (w / W) / 14)) * 14)
        video = F.interpolate(rgbs.float(), size=(h, w), mode="bilinear", align_corners=False)[None].cpu()
        scale = torch.tensor([w / W, h / H])

        grid_y, grid_x = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        grid_xy = torch.stack([grid_x, grid_y], dim=0)  # (2, h, w)

        traj_2d = torch.zeros(T, N, 2)
        query_t_all = queries[:, 0].long().cpu()
        for query_t in query_t_all.unique():
            mask = query_t_all == query_t
            # Integer-center -> boundary convention (+0.5 in, -0.5 out).
            xy = (queries[mask, 1:].cpu() + 0.5) * scale - 0.5
            # Pre-query frames are NaN so a missing backward stitch screams.
            traj_2d[:, mask] = float("nan")
            qt = int(query_t)
            flow = self._anchored_track(video[:, qt:], device)  # (T-qt, 2, h, w)
            traj_map = flow + grid_xy[None]
            xi = xy[:, 0].round().long().clamp(0, w - 1)
            yi = xy[:, 1].round().long().clamp(0, h - 1)
            traj_2d[qt:, mask] = (traj_map[:, :, yi, xi].permute(0, 2, 1) + 0.5) / scale - 0.5
            traj_2d[qt, mask] = queries[mask, 1:].float().cpu()
        return {"traj_2d": traj_2d.to(queries.device), "vis": None}


class TrackOnWrapper(nn.Module):
    """Expose Track-On-R (online) as a monocular 2D tracker.

    Upstream contract (github.com/gorkaydemir/track_on @ 7e838e84,
    model/trackon_predictor.py):
      - ``Predictor(model_args=None, checkpoint_path, support_grid_size)``
        builds Track_On2 with the built-in test defaults (input 384x512,
        M_i=72, delta_v=0.8, trackon_predictor.py:32-49) and loads the
        HuggingFace ``track_on_r.pt`` state dict; the DINOv3 ViT-S+ backbone
        is fetched separately from the GATED ``facebook/dinov3-vits16plus``
        repo at construction (needs an authorized HF token) and requires the
        compiled mmcv deformable-attention ops — this wrapper therefore runs
        in the dedicated ``trackon`` conda env, not 3dpt.
      - ``model(video, queries)`` takes video ``(1, T, 3, H, W)`` float
        0..255 (any raster; frames are resized to 384x512 internally and
        outputs rescaled back) and queries ``(1, N, 3)`` rows ``(t, x, y)``
        in pixels. Official eval wraps the call in fp16 autocast.
      - Returns ``traj (1, T, N, 2)`` pixels and ``vis (1, T, N)`` bool
        (sigmoid >= 0.8), both on CPU. Online tracker: output rows before a
        query's timestep stay zero-initialized (trackon_predictor.py:228).
      - ``support_grid_size=20`` adds 400 auxiliary t=0 grid queries that are
        tracked internally but excluded from the output — the official eval
        setting.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool. Pre-query rows are NaN, covered by the
    evaluation harness's time-flipped second pass.
    """

    def __init__(self, checkpoint_path="checkpoints/track_on_r_dinov3.pt", support_grid_size=20):
        super(TrackOnWrapper, self).__init__()
        trackon_root = Path("track_on")
        assert trackon_root.exists()
        sys.path.insert(0, str(trackon_root))
        from model.trackon_predictor import Predictor

        self.model = Predictor(
            model_args=None,
            checkpoint_path=str(Path(checkpoint_path).resolve()),
            support_grid_size=support_grid_size,
        )

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries with the official online predictor."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        video = rgbs[None].float().to(device)
        # Integer-center -> boundary convention (+0.5 in, -0.5 out): the
        # model normalizes query pixels by W/H with align_corners=False.
        q_txy = queries[None].float().to(device).clone()
        q_txy[..., 1:] += 0.5
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            traj, vis = self.model(video, q_txy)
        traj = traj[0].float().to(device) - 0.5
        vis = vis[0].to(device)

        # NaN pre-query rows (upstream zero-inits them) so a missing
        # backward stitch screams.
        time_index = torch.arange(T, device=device)[:, None]
        before_query = time_index < queries[:, 0].to(device)[None, :]
        traj = torch.where(
            before_query[..., None], torch.full_like(traj, float("nan")), traj)
        vis = vis & ~before_query
        return {"traj_2d": traj, "vis": vis}


class DotWrapper(nn.Module):
    """Expose DOT (Dense Optical Tracking) as a monocular 2D tracker.

    Upstream contract (github.com/16lemoing/dot @ 8c6ef1e1,
    dot/models/dense_optical_tracking.py):
      - ``DenseOpticalTracker(height, width, ...)`` builds a 3-module
        pipeline (RAFT boundary estimator + CoTracker2 seeder + RAFT
        refiner); ``height/width`` fix the refiner raster at construction
        and should equal the video raster (H, W divisible by 8; the seeder
        resizes itself to its fixed 384x512 internally).
      - ``model({"video", "query_points"}, mode="tracks_for_queries", ...)``
        takes video ``(1, T, 3, H, W)`` float in [0, 1] and query points
        ``(1, N, 3)`` as ``[t, y, x]`` PIXELS (y before x,
        dense_optical_tracking.py:102-104).
      - Returns ``tracks (1, T, N, 3)`` = [x_px, y_px, vis] with visibility
        already binarized (alpha threshold 0.8, optical_flow.py:83).
      - Arbitrary query timesteps native (one dense refinement sweep per
        unique query timestep — cost grows with #unique t * T).
      - No support points; ``num_tracks=8192`` seeds are internal.
      - Peak memory ~0.09 GiB/frame at 384x512 (T=600 ~54 GiB).

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.

    Conversion: video divided by 255; queries reordered [t,x,y] -> [t,y,x];
    the model is (re)built lazily when the raster changes so the refiner
    always runs at the native benchmark raster; the pure-torch interpolation
    fallback is used (compiled KNN extension not built).
    """

    def __init__(self, num_tracks=8192, sim_tracks=2048):
        super(DotWrapper, self).__init__()
        dot_root = Path("dot").resolve()
        assert dot_root.exists()
        sys.path.insert(0, str(dot_root))
        self.dot_root = dot_root
        self.checkpoint_root = Path("checkpoints").resolve()
        self.num_tracks = num_tracks
        self.sim_tracks = sim_tracks
        self.model_impl = None
        self.model_hw = None
        # Device anchor so the adapter's parameters()-based device probing
        # works before the lazy build has happened.
        self._device_anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _build(self, height, width, device):
        from dot.models.dense_optical_tracking import DenseOpticalTracker

        model = DenseOpticalTracker(
            height=height,
            width=width,
            tracker_config=str(self.dot_root / "configs/cotracker2_patch_4_wind_8.json"),
            tracker_path=str(self.checkpoint_root / "dot_movi_f_cotracker2_patch_4_wind_8.pth"),
            estimator_config=str(self.dot_root / "configs/raft_patch_8.json"),
            estimator_path=str(self.checkpoint_root / "dot_cvo_raft_patch_8.pth"),
            refiner_config=str(self.dot_root / "configs/raft_patch_4_alpha.json"),
            refiner_path=str(self.checkpoint_root / "dot_movi_f_raft_patch_4_alpha.pth"),
        )
        self.model_impl = model.to(device).eval()
        self.model_hw = (height, width)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries through DOT's query-tracking mode."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert H % 8 == 0 and W % 8 == 0, (H, W)
        device = self._device_anchor.device
        if self.model_hw != (H, W):
            self._build(H, W, device)

        data = {
            "video": (rgbs.float().to(device) / 255.0)[None],
            "query_points": queries[:, [0, 2, 1]].float()[None].to(device),
        }
        with torch.no_grad():
            pred = self.model_impl(
                data,
                mode="tracks_for_queries",
                num_tracks=self.num_tracks,
                sim_tracks=self.sim_tracks,
                sample_mode="all",
                interpolation_version="torch",
            )
        tracks = pred["tracks"][0]  # (T, N, 3): [x, y, vis]
        return {"traj_2d": tracks[..., :2].float(), "vis": tracks[..., 2] > 0.5}


class CoWTrackerWrapper(nn.Module):
    """Expose CoWTracker's dense-from-frame-0 tracker as a monocular 2D tracker.

    Upstream contract (github.com/facebookresearch/cowtracker @ 1454f200,
    cowtracker/models/cowtracker.py):
      - ``model(video, queries=None)`` takes ``(T, 3, H, W)`` float 0..255
        (normalization internal: /255 + ImageNet inside the VGGT aggregator);
        the ``queries`` argument is IGNORED (cowtracker.py:91) — the model is
        dense-only, anchored at frame 0 (tracking_head.py:238-242).
      - H and W must each be divisible by 112 (DINOv2 patch 14 x ResNet
        deconv 16); official raster 336x560, training aspect tolerant.
      - Returns dense ``track (1, T, H, W, 2)`` pixel xy of every frame-0
        pixel (pixel-center convention), plus ``vis``/``conf`` (1, T, H, W)
        sigmoid scores; official visibility binarization is
        (vis * conf) > 0.1 (demo.py:83-84).
      - Long clips: CoWTrackerWindowed (window 64 + 10 memory frames)
        keeps peak memory ~T-independent; whole-video mode is O(T).
      - Imports pull a pinned ``vggt`` submodule onto sys.path — do not load
        together with the vdpm baseline in one process (both bind ``vggt``).
      - No support points; needs xformers (flash attention) at import.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.

    Conversion (readout protocol from the HF Space demo app.py — not in
    the sibling repo checkout): video is resized (non-aspect-preserving) to 448x560 — the
    official HF-space recipe letterboxes to 336x560 instead, but a measured
    A/B on benchmark data preferred the plain stretch (84.6 vs 84.1/83.6
    d_avg) and it avoids padding entirely; per unique query timestep one dense
    pass runs on ``video[t:]`` — pre-query frames are NaN, covered by the
    evaluation harness's time-flipped second pass. The dense track/vis/conf
    fields are bilinearly sampled at the (scaled) query pixels with
    align_corners=True (matching the model's own sampler, utils/ops.py:82-96);
    tracks are scaled back to the benchmark raster and visibility uses the
    official (vis*conf) > 0.1 with the query frame forced visible. Runs
    under fp16 autocast per the official demo.
    """

    MODEL_HW = (448, 560)

    # Window length of CoWTracker's long-video mode (CoWTrackerWindowed); 100 is
    # the released default. Clips <= windowed_above use the released full-video
    # model instead. The whole per-sequence pipeline (multi-view RGB-D + depth
    # source + this model) needs ~90 GB on the longest Harmony4D scenes, so those
    # are run on 143 GB GPUs.
    WINDOWED_MODEL_WINDOW_LEN = 100

    def __init__(self, checkpoint_path="checkpoints/cowtracker_model.pth", windowed_above=150):
        super(CoWTrackerWrapper, self).__init__()
        cow_root = Path("cowtracker")
        assert cow_root.exists()
        sys.path.insert(0, str(cow_root))
        from cowtracker import CoWTracker, CoWTrackerWindowed

        self.windowed_above = windowed_above
        self.checkpoint_path = checkpoint_path
        self.model = CoWTracker.from_checkpoint(checkpoint_path, device="cuda", dtype=torch.float16)
        # CoWTrackerWindowed builds its own inner model (its constructor's
        # first argument is window_len, not a model) and does not share
        # weights; construct it lazily on the first long clip.
        self._windowed_cls = CoWTrackerWindowed
        self.model_windowed = None

    def _dense(self, video):
        """One dense pass; returns track (T,h,w,2), vis (T,h,w), conf (T,h,w)."""
        if video.shape[0] > self.windowed_above:
            if self.model_windowed is None:
                self.model_windowed = self._windowed_cls.from_checkpoint(
                    self.checkpoint_path, device="cuda", dtype=torch.float16,
                    window_len=self.WINDOWED_MODEL_WINDOW_LEN)
            model = self.model_windowed
        else:
            model = self.model
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(video=video, queries=None)
        return pred["track"][0].float(), pred["vis"][0].float(), pred["conf"][0].float()

    @staticmethod
    def _sample(fields, xy, h, w):
        """Bilinear-sample (T,h,w,C) fields at (n,2) pixel coords."""
        T = fields.shape[0]
        grid = xy.clone()
        grid[:, 0] = grid[:, 0] / (w - 1) * 2 - 1
        grid[:, 1] = grid[:, 1] / (h - 1) * 2 - 1
        grid = grid[None, None].expand(T, 1, -1, 2)
        sampled = F.grid_sample(
            fields.permute(0, 3, 1, 2), grid, align_corners=True, padding_mode="border")
        return sampled[:, :, 0].permute(0, 2, 1)  # (T, n, C)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries via sampled dense passes per timestep."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        h, w = self.MODEL_HW
        video = F.interpolate(rgbs.float().to(device), size=(h, w), mode="bilinear", align_corners=False)
        scale_x, scale_y = w / W, h / H

        traj_2d = torch.zeros(T, N, 2, device=device)
        vis = torch.zeros(T, N, device=device)
        for query_t in queries[:, 0].long().unique():
            mask = queries[:, 0].long() == query_t
            qt = int(query_t)
            # Integer-center -> boundary convention (+0.5 in, -0.5 out).
            xy = (queries[mask, 1:].float().to(device) + 0.5) * torch.tensor([scale_x, scale_y], device=device) - 0.5
            # Dense fields live on the CPU: at 741 frames the three (T,h,w,*)
            # fp32 maps are ~3 GB per query timestep and, kept on the GPU next
            # to the windowed model, pushed long Harmony4D scenes past 95 GB.
            track_f = torch.zeros(T, h, w, 2)
            vis_f = torch.zeros(T, h, w)
            conf_f = torch.zeros(T, h, w)
            # Pre-query frames keep zeroed fields; the harness's time-flipped
            # second pass covers them.
            if qt < T - 1:
                tr, vi, co = self._dense(video[qt:])
                track_f[qt:], vis_f[qt:], conf_f[qt:] = tr.cpu(), vi.cpu(), co.cpu()
                del tr, vi, co
                torch.cuda.empty_cache()
            xy_cpu = xy.cpu()
            tracks = self._sample(track_f, xy_cpu, h, w).to(device)
            visconf = self._sample(torch.stack([vis_f, conf_f], dim=-1), xy_cpu, h, w).to(device)
            del track_f, vis_f, conf_f
            traj_2d[:, mask, 0] = (tracks[..., 0] + 0.5) / scale_x - 0.5
            traj_2d[:, mask, 1] = (tracks[..., 1] + 0.5) / scale_y - 0.5
            vis[:, mask] = visconf[..., 0] * visconf[..., 1]
            # NaN the zero-field readouts before the query frame so a missing
            # backward stitch screams.
            traj_2d[:qt, mask] = float("nan")
            traj_2d[qt, mask] = queries[mask.to(queries.device), 1:].float().to(device)
            vis[qt, mask] = 1.0
        return {"traj_2d": traj_2d, "vis": vis > 0.1}


class TapirWrapper(nn.Module):
    """Expose torch TAPIR / BootsTAPIR as a monocular 2D tracker.

    Upstream contract (github.com/google-deepmind/tapnet @ c2cbab81,
    tapnet/torch/tapir_model.py):
      - ``model(frames, query_points)`` takes video ``(1, T, H, W, 3)``
        CHANNELS-LAST float in [-1, 1] (tapir_model.py:255-256) and queries
        ``(1, N, 3)`` as ``[t, y, x]`` in PIXELS of the fed raster
        (coordinate_format='tyx', tapir_model.py:270; note y before x).
      - H, W must be multiples of 8 (tapir_model.py:333); the official
        protocol feeds the 256x256 training raster and rescales outputs.
      - Returns ``tracks (1, N, T, 2)`` as ``[x, y]`` raster pixels (N before
        T!) plus ``occlusion``/``expected_dist`` logits (higher = occluded).
      - Offline: tracks all frames both before and after the query timestep
        natively; arbitrary query timesteps supported.
      - TAPIR = TAPIR(pyramid_level=0, extra_convs=False); BootsTAPIR =
        TAPIR(pyramid_level=1) (kwargs verified against the state dicts).
      - No support points.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.

    Conversion: video is bilinearly resized to 256x256 and mapped to [-1,1]
    channels-last; queries are scaled into 256-space and reordered t,x,y ->
    t,y,x; output tracks are scaled back to the benchmark raster; visibility
    is the official (1-sigmoid(occlusion))*(1-sigmoid(expected_dist)) > 0.5.
    Queries are chunked to bound the T*N correlation memory on long clips.
    """

    def __init__(self, checkpoint_path, bootstapir=False, chunk=256):
        super(TapirWrapper, self).__init__()
        tapnet_root = Path("tapnet")
        assert tapnet_root.exists()
        sys.path.insert(0, str(tapnet_root))
        from tapnet.torch import tapir_model

        self.chunk = chunk
        self.inference_hw = (256, 256)
        if bootstapir:
            self.model = tapir_model.TAPIR(pyramid_level=1)
        else:
            self.model = tapir_model.TAPIR(pyramid_level=0, extra_convs=False)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries at the configured inference raster."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        ih, iw = self.inference_hw
        frames = F.interpolate(rgbs.float(), size=(ih, iw), mode="bilinear", align_corners=False)
        frames = (frames.permute(0, 2, 3, 1) / 255.0 * 2.0 - 1.0)[None].to(device)  # (1,T,ih,iw,3)
        scale_x, scale_y = iw / W, ih / H

        traj_2d = torch.zeros(T, N, 2, device=device)
        vis = torch.zeros(T, N, dtype=torch.bool, device=device)
        chunk = self.chunk if T <= 700 else max(32, self.chunk // 4)
        with torch.no_grad():
            for start in range(0, N, chunk):
                idx = slice(start, min(start + chunk, N))
                # Integer-center benchmark coords -> the model's boundary
                # convention: +0.5 into the scale, -0.5 back out.
                q_tyx = torch.stack([
                    queries[idx, 0],
                    (queries[idx, 2] + 0.5) * scale_y,
                    (queries[idx, 1] + 0.5) * scale_x,
                ], dim=-1)[None].float().to(device)
                out = self.model(frames, q_tyx)
                tracks = out["tracks"][0].permute(1, 0, 2)  # (N,T,2) -> (T,n,2), [x,y]
                traj_2d[:, idx, 0] = tracks[..., 0] / scale_x - 0.5
                traj_2d[:, idx, 1] = tracks[..., 1] / scale_y - 0.5
                visible = (1.0 - torch.sigmoid(out["occlusion"][0])) * (
                    1.0 - torch.sigmoid(out["expected_dist"][0])) > 0.5
                vis[:, idx] = visible.permute(1, 0)
        return {"traj_2d": traj_2d, "vis": vis}


class TapnextPPWrapper(nn.Module):
    """Expose torch TAPNext++ as a monocular 2D tracker.

    Upstream contract (github.com/google-deepmind/tapnet @ c2cbab81,
    tapnet/tapnext/tapnext_torch.py):
      - ``TAPNext(image_size=(256, 256))`` with the Lightning-style
        ``tapnextpp_ckpt.pt`` state dict ('tapnext.' prefix stripped,
        votsp2026/model.py:97-102).
      - ``model(video, query_points, state)`` takes video ``(1, T, 256, 256,
        3)`` CHANNELS-LAST float in [-1, 1] and queries ``(1, N, 3)`` as
        ``[t, y, x]`` pixels in 256-space (votsp2026/utils.py:105-121).
      - Output tracks are ``(1, T, N, 2)`` in **[y, x]** order despite head
        names (tapnext_torch_utils.py:45-48; colabs flip with [..., ::-1]);
        visibility = vis_logits > 0. The model is a recurrent TRecViT:
        passing one frame plus ``state`` continues the stream bit-identically
        to the offline pass (verified upstream demo).
      - Frames BEFORE a query's timestep receive unknown-token garbage
        (tapnext_torch.py:216-221); the official protocol runs a second pass
        on the reversed video and stitches.
      - No support points.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.

    Conversion: video resized to 256x256 / [-1,1] channels-last; queries
    scaled into 256-space and reordered to [t, y, x]; a streaming per-frame
    forward pass (bounded memory on 2000-frame clips) covers frames >= each
    query's t; earlier frames are NaN, covered by the evaluation harness's
    time-flipped second pass. Outputs are flipped [y,x] -> [x,y], scaled
    back, and run under the official fp16 autocast.
    """

    def __init__(self, checkpoint_path="checkpoints/tapnet_tapnextpp_ckpt.pt"):
        super(TapnextPPWrapper, self).__init__()
        tapnet_root = Path("tapnet")
        assert tapnet_root.exists()
        sys.path.insert(0, str(tapnet_root))
        from tapnet.tapnext.tapnext_torch import TAPNext

        self.model = TAPNext(image_size=(256, 256))
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]
        self.model.load_state_dict({k.removeprefix("tapnext."): v for k, v in state_dict.items()})
        self.inference_hw = (256, 256)

    def _stream(self, frames, q_tyx):
        """Per-frame streaming pass; returns (T, n, 2) [y,x] + (T, n) bool."""
        T = frames.shape[1]
        tracks_out, vis_out = [], []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            tracks, _, vis_logits, state = self.model(video=frames[:, :1], query_points=q_tyx)
            tracks_out.append(tracks[0, 0].float())
            vis_out.append(vis_logits[0, 0, :, 0] > 0)
            for t in range(1, T):
                tracks, _, vis_logits, state = self.model(video=frames[:, t:t + 1], state=state)
                tracks_out.append(tracks[0, 0].float())
                vis_out.append(vis_logits[0, 0, :, 0] > 0)
        return torch.stack(tracks_out), torch.stack(vis_out)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries with a streaming forward pass."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        frames = F.interpolate(rgbs.float(), size=self.inference_hw, mode="bilinear", align_corners=False)
        frames = (frames.permute(0, 2, 3, 1) / 255.0 * 2.0 - 1.0)[None].to(device)
        # Queries and output tracks live in the model's 256-binned coordinate
        # space regardless of the fed raster (prediction_heads' fixed bins).
        scale_x, scale_y = 256.0 / W, 256.0 / H
        q_t = queries[:, 0].float()
        # Integer-center -> boundary convention (+0.5 in, -0.5 out below).
        q_yx256 = torch.stack([(queries[:, 2] + 0.5) * scale_y, (queries[:, 1] + 0.5) * scale_x], dim=-1)

        fwd_q = torch.cat([q_t[:, None], q_yx256], dim=-1)[None].float().to(device)
        tracks_yx, vis = self._stream(frames, fwd_q)

        # Frames before a query's timestep carry unknown-token garbage
        # (tapnext_torch.py:216-221); hold the query position there — the
        # harness's time-flipped second pass covers those frames.
        time_index = torch.arange(T, device=tracks_yx.device)[:, None]
        before_query = time_index < q_t[None, :].to(tracks_yx.device)
        # NaN so a missing backward stitch screams instead of silently
        # scoring garbage or a held position.
        tracks_yx = torch.where(
            before_query[..., None], torch.full_like(tracks_yx, float("nan")), tracks_yx)
        vis = vis & ~before_query.to(vis.device)

        traj_2d = torch.zeros(T, N, 2, device=device)
        traj_2d[..., 0] = tracks_yx[..., 1].to(device) / scale_x - 0.5
        traj_2d[..., 1] = tracks_yx[..., 0].to(device) / scale_y - 0.5
        return {"traj_2d": traj_2d, "vis": vis.to(device)}


class PipsWrapper(nn.Module):
    """Expose PIPS (ECCV'22) chained 8-frame windows as a monocular 2D tracker.

    Upstream contract (github.com/aharley/pips @ a05a120b, nets/pips.py):
      - ``model(xy, rgbs, iters, feat_init, return_feat)`` takes one 8-frame
        window ``rgbs (1, 8, 3, H, W)`` float 0..255 RGB (normalized to [-1,1]
        internally, pips.py:436) and ``xy (1, N, 2)`` pixel coords anchored at
        WINDOW FRAME 0 (appearance template sampled there, pips.py:463).
      - Returns per-iter track lists (last is final, (1,8,N,2) pixels) and
        visibility LOGITS (1,8,N); callers apply sigmoid (chain_demo.py:59).
      - Forward-only: no backward mechanism exists upstream.
      - No support points. Arbitrary H, W (encoder interpolates); reference
        eval rasters are 360x640..480x1024.
      - Namespace caveat: repo root exports bare ``nets``/``utils`` packages —
        only one such baseline may be imported per process.

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.

    Conversion: one batched left-to-right sweep with per-point chain state
    (the SAM-PT linking algorithm, SysCV/sam-pt
    sam_pt/point_tracker/pips/tracker.py): points activate at their query
    frame, templates are extracted there and injected into a shared
    per-point ``feat_init``, co-anchored points from different query
    timesteps share window forwards, and each point re-anchors adaptively by
    the official visibility rule (threshold 0.9 decaying 0.02) in tensorized
    form. Frames before the query frame
    are NaN, covered by the evaluation harness's time-flipped second pass
    (upstream drops queries not visible at frame 0). Visibility is
    sigmoid(logits) > 0.5. Short windows are padded by repeating the last
    frame (chain_demo.py:52).
    """

    def __init__(self, checkpoint_path="checkpoints/pips_reference_model-000200000.pth", stride=4, iters=6):
        super(PipsWrapper, self).__init__()
        pips_root = Path("pips")
        assert pips_root.exists()
        sys.path.insert(0, str(pips_root))
        from nets.pips import Pips

        self.iters = iters
        self.window = 8
        self.model = Pips(S=self.window, stride=stride)
        state_dict = torch.load(checkpoint_path, map_location="cpu")["model_state_dict"]
        self.model.load_state_dict(state_dict, strict=True)

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries with one batched linking sweep."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device
        rgbs = rgbs.float().to(device)
        S = self.window

        # Pre-query rows are NaN so a missing backward stitch screams; the
        # evaluation harness covers them with its time-flipped second pass.
        traj = torch.full((T, N, 2), float("nan"), device=device)
        vis = torch.zeros(T, N, device=device)
        point_ids = torch.arange(N, device=device)
        start = queries[:, 0].long().to(device)
        traj[start, point_ids] = queries[:, 1:].float().to(device)
        vis[start, point_ids] = 1.0

        feat_init = torch.zeros((1, N, self.model.latent_dim), device=device)
        cur = start.clone()
        with torch.no_grad():
            for frame in range(T - 1):
                active = cur == frame
                if not active.any():
                    continue
                window_rgbs = rgbs[frame:frame + S][None]
                miss = S - window_rgbs.shape[1]
                if miss > 0:
                    window_rgbs = torch.cat(
                        [window_rgbs, window_rgbs[:, -1:].repeat(1, miss, 1, 1, 1)], dim=1)
                fresh = active & (start == frame)
                if fresh.any():
                    _, _, _, template, _ = self.model(
                        xys=traj[None, frame, fresh], rgbs=window_rgbs,
                        feat_init=None, iters=self.iters, return_feat=True)
                    feat_init[:, fresh] = template
                preds, _, vis_logits, _, _ = self.model(
                    xys=traj[None, frame, active], rgbs=window_rgbs,
                    feat_init=feat_init[:, active], iters=self.iters, return_feat=True)
                out_traj = preds[-1][0].float()
                out_vis = torch.sigmoid(vis_logits)[0].float()
                valid = S - miss
                traj[frame + 1:frame + valid, active] = out_traj[1:valid]
                vis[frame + 1:frame + valid, active] = out_vis[1:valid]
                # Official adaptive re-anchor: walk back from the window end
                # until visibility clears a decaying threshold.
                thr = torch.where(active, torch.full_like(vis[0], 0.9), torch.zeros_like(vis[0]))
                earliest = torch.where(active, cur + 1, cur)
                last = torch.where(active, cur + valid - 1, cur)
                nxt = last.clone()
                while (vis[nxt, point_ids] <= thr).any():
                    nxt = torch.where(vis[nxt, point_ids] <= thr, nxt - 1, nxt)
                    thr = torch.where(nxt < earliest, thr - 0.02, thr)
                    nxt = torch.where(nxt < earliest, last, nxt)
                cur = torch.where(active, nxt, cur)
        return {"traj_2d": traj, "vis": vis > 0.5}


class Pips2Wrapper(nn.Module):
    """Expose PIPS++ (ICCV'23) sliding-window tracking as a monocular 2D tracker.

    Upstream contract (github.com/aharley/pips2 @ 8b5bd9ec, nets/pips2.py):
      - ``model(trajs_e, rgbs, iters, feat_init)`` takes a variable-length
        window ``rgbs (1, S, 3, H, W)`` float 0..255 RGB (normalized to [-1,1]
        internally, pips2.py:435) and a per-frame track INITIALIZATION
        ``trajs_e (1, S, N, 2)`` in pixels; frame 0 of the window is the
        anchor (template sampled there, coords locked, pips2.py:459,466).
      - Returns per-iter track lists (last is final). NO VISIBILITY HEAD
        EXISTS — the model cannot report occlusion (pips2.py:534).
      - Forward-only; upstream eval drops queries not visible at frame 0
        (datasets/tapviddataset_fullseq.py:30-32).
      - Official long-video protocol (test_on_tap.py:59-103): windows advance
        by S-1 with zero-velocity init beyond the frontier and ``feat_init``
        carried between windows.
      - Namespace caveat: bare ``nets``/``utils`` roots; one such baseline
        per process (both PIPS repos even share the class name ``Pips``).

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis None.

    Conversion: queries grouped by timestep; the official sliding protocol
    runs forward from the query frame (window S=64 instead of the official
    DAVIS S=128 to bound correlation-pyramid memory, queries chunked by 256);
    earlier frames are NaN, covered by the evaluation harness's time-flipped
    second pass. Visibility is None — the model has no occlusion output.
    """

    def __init__(self, checkpoint_path="checkpoints/pips2_reference_model-000200000.pth", window=64, iters=16, chunk=256):
        super(Pips2Wrapper, self).__init__()
        pips2_root = Path("pips2")
        assert pips2_root.exists()
        sys.path.insert(0, str(pips2_root))
        from nets.pips2 import Pips

        self.window = window
        self.iters = iters
        self.chunk = chunk
        self.model = Pips(stride=8)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model_state_dict"]
        self.model.load_state_dict(state_dict, strict=True)

    def _slide_direction(self, rgbs, xy0):
        """Official sliding-window forward pass from frame-0 queries ``xy0``.

        Mirrors test_on_tap.py:59-103 exactly: every window is a full
        ``self.window`` frames (the final window is shifted BACK to end at T),
        and ``feat_init`` is truncated to the current window length before
        each call.
        """
        T = rgbs.shape[0]
        device = next(self.model.parameters()).device
        traj = xy0[None].repeat(T, 1, 1).to(device)  # zero-velocity init
        if T < 2:
            return traj
        cur = 0
        done = False
        feat_init = None
        while not done:
            end = cur + self.window
            if end > T:
                diff = end - T
                end -= diff
                cur = max(cur - diff, 0)
            s_local = end - cur
            if feat_init is not None:
                feat_init = [fi[:, :s_local] for fi in feat_init]
            preds, _, feat_init, _ = self.model(
                traj[cur:end][None],
                rgbs[cur:end][None].to(device),
                iters=self.iters,
                feat_init=feat_init,
            )
            traj[cur:end] = preds[-1][0, :s_local]
            traj[end:] = traj[end - 1][None]  # re-init frontier at last prediction
            if end >= T:
                done = True
            else:
                cur = cur + self.window - 1
        return traj

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries by forward sliding windows."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)
        device = next(self.model.parameters()).device

        traj_2d = torch.zeros(T, N, 2, device=device)
        rgbs = rgbs.float()
        with torch.no_grad():
            for query_t in queries[:, 0].long().unique():
                mask = queries[:, 0].long() == query_t
                idx = torch.nonzero(mask).squeeze(-1)
                qt = int(query_t)
                for chunk_start in range(0, len(idx), self.chunk):
                    chunk_idx = idx[chunk_start:chunk_start + self.chunk]
                    xy0 = queries[chunk_idx, 1:].float().to(device)
                    # Pre-query frames are NaN so a missing backward stitch screams instead of
            # silently scoring the query position.
                    traj_2d[:, chunk_idx] = float('nan')
                    if qt < T - 1:
                        traj_2d[qt:, chunk_idx] = self._slide_direction(rgbs[qt:], xy0)
                    traj_2d[qt, chunk_idx] = xy0
        return {"traj_2d": traj_2d, "vis": None}


class TaptrV3Wrapper(nn.Module):
    """Expose TAPTRv3 (streaming) as a monocular 2D tracker.

    Upstream contract (github.com/IDEA-Research/TAPTR branch v3 @ a05a084d):
      - Model built from ``config/TAPTRv3_resnet18_384x512.py`` via SLConfig +
        MODULE_BUILD_FUNCS (evaluate.py:338-344); the checkpoint stores ONLY
        an EMA state dict under ``ema_model`` with a ``module.`` prefix
        (evaluate.py:421-428). Needs the compiled MultiScaleDeformableAttention
        extension (models/dino/ops; installed in the 3dpt env).
      - ``streaming_forward(samples, targets)`` (taptr.py:499) takes ImageNet-
        normalized video wrapped in a nested temporal tensor (1, T, 3, H, W),
        H, W divisible by 32 (trained at 384x512 for the resnet18 checkpoint),
        and per-point targets: ``pt_boxes (N, T, 4)`` cxcywh normalized by
        (W-1, H-1) with a 0.01 mini-box (transforms.py:914-915), tracking
        mask True from each query's frame on (tapvid.py:445-448),
        ``query_frames`` ints and ``num_real_pt``. Only the box at each
        point's first tracked frame is read (taptr.py:133-134).
      - Returns normalized cxcywh tracks (T, N, 4) and visibility logits;
        official protocol: sigmoid > 0.45, coordinates scaled by (res-1)
        (evaluate.py:306,496). Arbitrary query timesteps native; frames
        before a query's frame are masked (NaN in our output — the model
        does not track backward; the harness's flipped pass covers them).
      - Support points: the official DAVIS eval pads each real query with 63
        local + 36 global grid supports feeding the context attention
        (evaluate.sh:34-42). Per-query locals are infeasible at this
        benchmark's query density (up to ~2600/scene), so this wrapper adds
        ONLY the 36-point global grid; dense benchmark queries already supply
        the local context the padding emulates. Supports are appended after
        the real queries and sliced off the output.
      - Streaming mode hardcodes cuda:0 (taptr.py:518) — GPU selection must
        happen via CUDA_VISIBLE_DEVICES (the benchmark runner does this).

    Wrapper contract: rgbs (T, 3, H, W) float 0..255 benchmark raster;
    queries (N, 3) [t, x, y] pixels, arbitrary t; returns traj_2d (T, N, 2)
    pixels + vis (T, N) bool.
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, checkpoint_path="checkpoints/taptrv3_resnet18_384x512.pth", grid_size=6):
        super(TaptrV3Wrapper, self).__init__()
        import argparse

        taptr_root = Path("taptr")
        assert taptr_root.exists()
        sys.path.insert(0, str(taptr_root))
        from util.slconfig import SLConfig
        from models.registry import MODULE_BUILD_FUNCS
        import models.dino  # noqa: F401  (registers the 'taptr' build func)

        self.grid_size = grid_size
        cfg = SLConfig.fromfile(str(taptr_root / "config/TAPTRv3_resnet18_384x512.py"))
        args = argparse.Namespace(device="cuda")
        for key, value in cfg._cfg_dict.to_dict().items():
            setattr(args, key, value)
        self.model, _, _ = MODULE_BUILD_FUNCS.get(args.modelname)(args)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict({k.replace("module.", ""): v for k, v in checkpoint["ema_model"].items()})

    def forward(self, rgbs, queries, **kwargs):
        """Track ``[t,x,y]`` queries with a 36-point global support grid."""
        from util.misc import nested_temporal_tensor_from_tensor_list

        T, _, H, W = rgbs.shape
        N, _ = queries.shape
        assert rgbs.shape == (T, 3, H, W)
        device = next(self.model.parameters()).device

        # TAPTRv3's backbone requires H, W divisible by 32. Benchmark rasters that
        # are not (e.g. Waymo 344x512) are bilinearly resized to the nearest
        # multiple of 32 (a slight stretch, ~2% for 344->352), tracked in that
        # raster, and the output track pixels are scaled back to the benchmark
        # raster. Query pixels are scaled in the same way. No padding is used.
        H0, W0 = H, W
        H = max(32, int(round(H0 / 32)) * 32)
        W = max(32, int(round(W0 / 32)) * 32)
        # pixel scale from the benchmark raster into the model raster
        scale_in = torch.tensor(
            [(W - 1) / (W0 - 1) if W0 > 1 else 1.0,
             (H - 1) / (H0 - 1) if H0 > 1 else 1.0],
            device=device,
        )

        mean = torch.tensor(self.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.IMAGENET_STD, device=device).view(1, 3, 1, 1)
        frames = (rgbs.float().to(device) / 255.0 - mean) / std
        if (H, W) != (H0, W0):
            frames = F.interpolate(frames, size=(H, W), mode="bilinear", align_corners=False)

        grid = get_points_on_a_grid(self.grid_size, (H, W), device=device)[0]  # (grid^2, 2) [x,y]
        support_xy = grid
        support_t = torch.zeros(len(support_xy), device=device)
        all_t = torch.cat([queries[:, 0].float().to(device), support_t])
        all_xy = torch.cat([queries[:, 1:].float().to(device) * scale_in, support_xy])
        num_pts = len(all_t)

        norm = torch.tensor([W - 1.0, H - 1.0], device=device)
        boxes = torch.zeros(num_pts, T, 4, device=device)
        boxes[:, :, :2] = (all_xy / norm)[:, None, :]
        boxes[:, :, 2:] = 0.01
        tracking_mask = torch.arange(T, device=device)[None, :] >= all_t[:, None]
        targets = {
            "pt_boxes": boxes,
            "pt_tracking_mask": tracking_mask,
            "pt_labels": torch.ones(num_pts, T, dtype=torch.long, device=device),
            "query_frames": all_t.int(),
            "num_real_pt": torch.tensor([num_pts]),
        }
        samples = nested_temporal_tensor_from_tensor_list([frames])

        with torch.no_grad():
            outputs, _ = self.model.streaming_forward(samples, [targets])
        pred_boxes = outputs["full_seq_output"]["pred_boxes"]  # (T, num_pts, 4)
        pred_logits = outputs["full_seq_output"]["pred_logits"]
        traj_2d = pred_boxes[:, :N, :2] * norm / scale_in  # model raster -> benchmark raster
        vis = torch.sigmoid(pred_logits[:, :N, 1]) > 0.45

        # The model masks frames before each query's frame (it cannot track
        # backward); NaN them so a missing backward stitch screams.
        before = torch.arange(T, device=device)[:, None] < queries[:, 0].to(device)[None, :]
        traj_2d = torch.where(
            before[..., None], torch.full_like(traj_2d, float("nan")), traj_2d)
        vis = vis & ~before
        return {"traj_2d": traj_2d.float(), "vis": vis}


class SpaTrackerV2Wrapper(nn.Module):
    """Run SpatialTrackerV2 with supplied RGB-D geometry and cameras.

    The wrapper restores the model's local camera normalization so the common
    adapter receives trajectories in the reconstruction's input world frame.

    Environment setup:
    ```bash
    git clone https://github.com/henry123-boy/SpaTrackerV2.git spatialtrackerv2
    cd spatialtrackerv2
    git checkout 1673230
    git submodule update --init --recursive
    pip install pycolmap==3.11.1
    pip install git+https://github.com/EasternJournalist/utils3d.git@40fea687e2f5f43ba56ec7cbed6a6bd6008f4956#egg=utils3d
    pip install pyceres==2.4
    pip install jaxtyping==0.3.3
    pip install decord==0.6.0

    # Update the threshold for weighted_procrustes_torch from 1e-3 to 5e-3
    sed -i 's/(torch.det(R) - 1).abs().max() < 1e-3/(torch.det(R) - 1).abs().max() < 5e-3/' ./models/SpaTrackV2/models/tracker3D/spatrack_modules/utils.py

    # Verify the change: this should print a line with 5e-3
    cat ./models/SpaTrackV2/models/tracker3D/spatrack_modules/utils.py | grep "(torch.det(R) - 1).abs().max()"
    ```
    """

    def __init__(
            self,
            model_type="offline",
            vo_points=756,
            force_fixed_cam=False,
    ):
        """Load the selected SpatialTrackerV2 checkpoint and VO grid size."""
        super(SpaTrackerV2Wrapper, self).__init__()
        self.force_fixed_cam = force_fixed_cam

        spatialtrackerv2_root = Path("spatialtrackerv2")
        assert spatialtrackerv2_root.exists()
        sys.path.insert(0, str(spatialtrackerv2_root))
        from models.SpaTrackV2.models.predictor import Predictor
        if model_type == "offline":
            self.model = Predictor.from_pretrained("Yuxihenry/SpatialTrackerV2-Offline")
        elif model_type == "online":
            self.model = Predictor.from_pretrained("Yuxihenry/SpatialTrackerV2-Online")
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        self.model.spatrack.track_num = vo_points  # the track_num is the number of points in the grid
        self.model.eval()
        self.model.to("cuda")

    def forward(self, rgbs, depths, queries, queries_xyz_worldspace, intrs, extrs, **kwargs):
        """Run SpatialTrackerV2 and restore trajectories to input world space."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape

        assert rgbs.shape == (T, 3, H, W)
        assert depths.shape == (T, 1, H, W)
        assert intrs.shape == (T, 3, 3)
        assert extrs.shape == (T, 3, 4)
        assert queries.shape == (N, 3)
        assert queries_xyz_worldspace.shape == (N, 4)

        extrs_square = torch.eye(4).to(extrs.device)[None].repeat(T, 1, 1)
        extrs_square[:, :3, :] = extrs

        # Transform the extrinsics so that the camera is in the origin, and later revert.
        transform = extrs_square[0]
        transform_inv = torch.inverse(transform)
        extrs, queries_xyz_worldspace = extrs.clone(), queries_xyz_worldspace.clone()
        (
            _, extrs, queries_xyz_worldspace, _, _
        ) = transform_scene(1, transform[:3, :3], transform[:3, 3], None, extrs[None], queries_xyz_worldspace)
        extrs = extrs[0]
        extrs_square[:, :3, :] = extrs

        # Check if the camera is fixed
        extrs_delta = torch.linalg.norm(extrs - extrs[0], dim=(1, 2))
        fixed_cam = self.force_fixed_cam or (extrs_delta < 1e-3).all().item()

        # Run inference
        extrs_inv = torch.inverse(extrs_square)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            (
                c2w_traj, intrs, point_map, conf_depth,
                track3d_pred, track2d_pred, vis_pred, conf_pred, video
            ) = self.model.forward(rgbs.cpu(), depth=depths.squeeze(1).cpu().numpy(),
                                   intrs=intrs.cpu(), extrs=extrs_inv.cpu().numpy(),
                                   queries=queries.cpu().numpy(), queries_3d=queries_xyz_worldspace.cpu().numpy(),
                                   fps=1, full_point=True, iters_track=4,
                                   query_no_BA=True, fixed_cam=fixed_cam, stage=1, unc_metric=None,
                                   support_frame=T - 1, replace_ratio=0.2)

        trajectories_3d = (
                torch.einsum("tij,tnj->tni", c2w_traj[:, :3, :3].to(track3d_pred.device), track3d_pred[:, :, :3])
                + c2w_traj[:, :3, 3][:, None, :].to(track3d_pred.device)
        )
        (
            _, _, _, trajectories_3d, _
        ) = transform_scene(1, transform_inv[:3, :3], transform_inv[:3, 3], None, None, None, trajectories_3d, None)
        visibilities = vis_pred.squeeze(2)

        assert trajectories_3d.shape == (T, N, 3)
        assert visibilities.shape == (T, N)

        return {"traj_2d": None, "traj_3d_worldspace": trajectories_3d, "vis": visibilities}


class LocoTrackWrapper(nn.Module):
    r"""Run LocoTrack as a monocular 2D trajectory/occlusion predictor.

    Environment setup:
    ```sh
    git clone https://github.com/cvlab-kaist/locotrack locotrack
    cd locotrack
    find ./locotrack_pytorch -type f -name "*.py" -exec sed -i 's/\bimport models\b/import locotrack_pytorch.models/g' {} \;
    find ./locotrack_pytorch -type f -name "*.py" -exec sed -i 's/\bfrom models\b/from locotrack_pytorch.models/g' {} \;
    cd ..
    ```
    """

    def __init__(self, model_size="base"):
        """Load the pinned LocoTrack checkpoint of the requested size."""
        super(LocoTrackWrapper, self).__init__()
        locotrack_root = Path("locotrack")
        assert locotrack_root.exists()
        sys.path.insert(0, str(locotrack_root))
        from locotrack_pytorch.models.locotrack_model import load_model
        self.model = load_model(model_size=model_size).cuda()
        self.model.eval()

    def forward(self, rgbs, queries, **kwargs):
        """Run LocoTrack for one view and return trajectories and visibility."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape

        assert rgbs.shape == (T, 3, H, W)
        assert queries.shape == (N, 3)

        # Forward pass: https://github.com/cvlab-kaist/locotrack/blob/6f3f9cad46b06c3de9c38fbf21006271056baf45/locotrack_pytorch/models/locotrack_model.py#L323
        video = (rgbs.permute(0, 2, 3, 1)[None] / 255.0) * 2 - 1
        queries_tyx = torch.stack([queries[:, 0], queries[:, 2], queries[:, 1]], dim=1)[None]
        # queries_tyx = queries_tyx / torch.tensor([1, H, W], dtype=queries_tyx.dtype, device=queries_tyx.device)

        with torch.no_grad():
            output = self.model(video=video, query_points=queries_tyx)
        pred_occ = torch.sigmoid(output['occlusion'])
        if 'expected_dist' in output:
            pred_occ = 1 - (1 - pred_occ) * (1 - torch.sigmoid(output['expected_dist']))
        pred_occ = (pred_occ > 0.5)[0]

        trajectories_2d = output['tracks'][0].permute(1, 0, 2)
        # trajectories_2d[..., 0] *= W
        # trajectories_2d[..., 1] *= H
        visibilities = ~pred_occ.permute(1, 0)

        assert not torch.isnan(trajectories_2d).any()
        assert not torch.isnan(visibilities).any()

        return {"traj_2d": trajectories_2d, "vis": visibilities}


class SceneTrackerWrapper(nn.Module):
    """Run SceneTracker on one RGB-D view and camera-space query depth.

    Environment setup:
    ```sh
    wget --directory-prefix=checkpoints https://huggingface.co/wwcreator/SceneTracker/resolve/a55625022f202760aba691e1826f953f8ea0da18/scenetracker-odyssey-200k.pth
    git clone https://github.com/wwsource/SceneTracker.git scenetracker

    python eval.py experiment_path=logs/scenetracker model=scenetracker

    ```
    """

    def __init__(
            self,
            ckpt="checkpoints/scenetracker-odyssey-200k.pth",
            return_2d_track=False,
    ):
        """Import the pinned SceneTracker checkout and restore its checkpoint."""
        super(SceneTrackerWrapper, self).__init__()

        scenetracker_root = Path("scenetracker")
        assert scenetracker_root.exists()
        sys.path.insert(0, str(scenetracker_root))
        from model.model_scenetracker import SceneTracker
        model = SceneTracker()
        pre_replace_list = [['module.', '']]
        checkpoint = torch.load(ckpt)
        for l in pre_replace_list:
            checkpoint = {k.replace(l[0], l[1]): v for k, v in checkpoint.items()}
        model.load_state_dict(checkpoint, strict=True)
        model.eval().cuda()

        self.return_2d_track = return_2d_track
        self.model = model

    def forward(self, rgbs, depths, queries_with_z, **kwargs):
        """Track ``[t, x, y, z]`` queries through one RGB-D video."""
        T, _, H, W = rgbs.shape
        N, _ = queries_with_z.shape

        assert rgbs.shape == (T, 3, H, W)
        assert depths.shape == (T, 1, H, W)
        assert queries_with_z.shape == (N, 4)

        trajs_uv_e, trajs_z_e, _, _ = self.model.infer(
            self.model,
            input_list=[
                rgbs[None].float(),
                depths[None].float(),
                queries_with_z[None].float(),
            ],
            iters=4,
            is_train=False,
        )

        trajectories_2d = trajs_uv_e[0].type(queries_with_z.dtype)
        trajectories_z = trajs_z_e[0].type(queries_with_z.dtype)
        # SceneTracker does not predict visibility; keep tracks eligible for scale estimation.
        visibilities = torch.ones_like(trajectories_2d[..., 0], dtype=torch.bool)

        if self.return_2d_track:
            return {"traj_2d": trajectories_2d, "vis": visibilities}
        else:
            return {"traj_2d": trajectories_2d, "traj_z": trajectories_z, "vis": visibilities}


class DELTAWrapper(nn.Module):
    """Run DELTA's dense 2D tracker and associated trajectory depth.

    Environment setup:
    ```sh
    mkdir -p ./checkpoints/
    gdown --fuzzy https://drive.google.com/file/d/18d5M3nl3AxbG4ZkT7wssvMXZXbmXrnjz/view?usp=sharing -O ./checkpoints/ # 3D ckpt
    gdown --fuzzy https://drive.google.com/file/d/1S_T7DzqBXMtr0voRC_XUGn1VTnPk_7Rm/view?usp=sharing -O ./checkpoints/ # 2D ckpt
    git clone --recursive https://github.com/snap-research/DELTA_densetrack3d delta
    pip install jaxtyping

    python eval.py experiment_path=logs/delta model=delta
    ```
    """

    def __init__(
            self,
            ckpt="checkpoints/densetrack3d.pth",
            upsample_factor=4,
            grid_size=20,
            return_2d_track=False,
    ):
        """Import the pinned DELTA checkout and restore its checkpoint."""
        super(DELTAWrapper, self).__init__()

        self.grid_size = grid_size
        self.return_2d_track = return_2d_track

        delta_root = Path("delta")
        assert delta_root.exists()
        sys.path.insert(0, str(delta_root))
        from densetrack3d.models.densetrack3d.densetrack3d import DenseTrack3D
        from densetrack3d.models.predictor.predictor import Predictor3D
        model = DenseTrack3D(
            stride=4,
            window_len=16,
            add_space_attn=True,
            num_virtual_tracks=64,
            model_resolution=(384, 512),
            upsample_factor=upsample_factor
        )
        with open(ckpt, "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
            if "model" in state_dict:
                state_dict = state_dict["model"]
        model.load_state_dict(state_dict, strict=False)
        predictor = Predictor3D(model=model)
        predictor = predictor.eval().cuda()
        self.model = model
        self.predictor = predictor

    def forward(self, rgbs, depths, queries, **kwargs):
        """Track ``[t, x, y]`` queries with DELTA over one RGB-D video."""
        T, _, H, W = rgbs.shape
        N, _ = queries.shape

        assert rgbs.shape == (T, 3, H, W)
        assert depths.shape == (T, 1, H, W)
        assert queries.shape == (N, 3)

        out_dict = self.predictor(
            rgbs[None],
            depths[None],
            queries=queries[None],
            segm_mask=None,
            grid_size=self.grid_size,
            grid_query_frame=0,
            backward_tracking=False,
            predefined_intrs=None
        )

        trajectories_2d = out_dict["trajs_uv"][0]
        trajectories_z = out_dict["trajs_depth"][0]
        trajectories_3d = out_dict["trajs_3d_dict"]["coords"][0]
        visibilities = out_dict["vis"][0]

        if self.return_2d_track:
            return {"traj_2d": trajectories_2d, "vis": visibilities}
        else:
            return {"traj_2d": trajectories_2d, "traj_z": trajectories_z, "vis": visibilities}


class TAPIP3DWrapper(nn.Module):
    """Run TAPIP3D in the supplied reconstruction world coordinate frame.

    Environment setup:
    ```sh
    git clone git@github.com:zbw001/TAPIP3D.git tapip3d
    cd tapip3d
    git checkout 9359ae236f16a58a103dc1c55ad1919360dc6f8b
    cd third_party/pointops2
    LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH python setup.py install
    pip install python-box[all]~=7.0
    pip install av
    cd ../..

    mkdir -p checkpoints
    wget --directory-prefix=checkpoints https://huggingface.co/zbww/tapip3d/resolve/08730a588204f258f7a86530df15b2a6426e5f5b/tapip3d_final.pth
    """

    def __init__(
            self,
            ckpt="checkpoints/tapip3d_final.pth",
            num_iters=6,
            grid_size=8,
            resolution_factor=None,
            transform_to_camera_space=False,
    ):
        """Import the pinned TAPIP3D checkout and restore its checkpoint."""
        super(TAPIP3DWrapper, self).__init__()

        self.num_iters = num_iters
        self.support_grid_size = grid_size
        self.resolution_factor = resolution_factor
        self.transform_to_camera_space = transform_to_camera_space

        tapip3d_root = Path("tapip3d")
        assert tapip3d_root.exists()
        sys.path.insert(0, str(tapip3d_root))
        from utils.inference_utils import load_model
        assert Path(ckpt).exists()
        self.model = load_model(ckpt)
        self.model.cuda()

    def forward(self, rgbs, depths, intrs, extrs, queries_xyz_worldspace, **kwargs):
        """Track world-space queries through one calibrated RGB-D video."""
        T, _, H, W = rgbs.shape
        N, _ = queries_xyz_worldspace.shape

        assert rgbs.shape == (T, 3, H, W)
        assert depths.shape == (T, 1, H, W)
        assert intrs.shape == (T, 3, 3)
        assert extrs.shape == (T, 3, 4)
        assert queries_xyz_worldspace.shape == (N, 4)

        extrs_square = torch.eye(4).to(extrs.device)[None].repeat(T, 1, 1)
        extrs_square[:, :3, :] = extrs

        # Transform the extrinsics (and query points) so that
        # the camera is in the origin, and later revert.
        # But it's about the same performance either way.
        if self.transform_to_camera_space:
            T = extrs_square[0]
            T_inv = torch.inverse(T)
            extrs = extrs.clone()
            (
                _, extrs, queries_xyz_worldspace, _, _
            ) = transform_scene(1, T[:3, :3], T[:3, 3], None, extrs[None], queries_xyz_worldspace, None, None)
            extrs = extrs[0]
            extrs_square[:, :3, :] = extrs

        if self.resolution_factor is not None:
            inference_res = (
                int(self.model.image_size[0] * math.sqrt(float(self.resolution_factor))),
                int(self.model.image_size[1] * math.sqrt(float(self.resolution_factor))),
            )
            assert H > 1 and W > 1
            assert inference_res[0] > 1 and inference_res[1] > 1
            scale_y = (inference_res[0] - 1) / (H - 1)
            scale_x = (inference_res[1] - 1) / (W - 1)
            rgbs = F.interpolate(rgbs, inference_res, mode="bilinear", align_corners=True)
            valid_depth = (depths > 0).float()
            depths_resized = F.interpolate(depths * valid_depth, inference_res, mode="bilinear", align_corners=True)
            valid_depth_resized = F.interpolate(valid_depth, inference_res, mode="bilinear", align_corners=True)
            depths = depths_resized / (valid_depth_resized + 1e-6)
            depths[valid_depth_resized <= 1e-6] = 0.0
            intrs = intrs.clone()
            intrs[:, 0, :] *= scale_x
            intrs[:, 1, :] *= scale_y

        # Run inference
        with torch.autocast("cuda", dtype=torch.bfloat16):
            trajectories_3d, visibilities = TAPIP3DWrapper.inference(
                model=self.model,
                video=rgbs / 255.0,
                depths=depths.squeeze(1),
                intrinsics=intrs,
                extrinsics=extrs_square,
                query_point=queries_xyz_worldspace,
                num_iters=self.num_iters,
                grid_size=self.support_grid_size,
                bidrectional=False,
            )

        if self.transform_to_camera_space:
            (
                _, _, _, trajectories_3d, _
            ) = transform_scene(1, T_inv[:3, :3], T_inv[:3, 3], None, None, None, trajectories_3d, None)

        if N == 1:
            trajectories_3d = trajectories_3d.unsqueeze(1)
            visibilities = visibilities.unsqueeze(1)
        assert trajectories_3d.shape == (T, N, 3)
        assert visibilities.shape == (T, N)

        return {"traj_2d": None, "traj_3d_worldspace": trajectories_3d.clone(), "vis": visibilities.clone()}

    @staticmethod
    @torch.no_grad()
    def inference(
            *,
            model: torch.nn.Module,
            video: torch.Tensor,
            depths: torch.Tensor,
            intrinsics: torch.Tensor,
            extrinsics: torch.Tensor,
            query_point: torch.Tensor,
            num_iters: int = 6,
            grid_size: int = 8,
            bidrectional: bool = True,
            vis_threshold=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run TAPIP3D's official sliding-window inference loop."""
        from utils.inference_utils import _inference_with_grid
        from einops import repeat

        _depths = depths.clone()
        _depths = _depths[_depths > 0].reshape(-1)
        q25 = torch.kthvalue(_depths, int(0.25 * len(_depths))).values
        q75 = torch.kthvalue(_depths, int(0.75 * len(_depths))).values
        iqr = q75 - q25
        _depth_roi = torch.tensor(
            [1e-7, (q75 + 1.5 * iqr).item()],
            dtype=torch.float32,
            device=video.device
        )

        T, C, H, W = video.shape
        assert depths.shape == (T, H, W)
        N = query_point.shape[0]

        model.set_image_size((H, W))

        preds, _ = _inference_with_grid(
            model=model,
            video=video[None],
            depths=depths[None],
            intrinsics=intrinsics[None],
            extrinsics=extrinsics[None],
            query_point=query_point[None],
            num_iters=num_iters,
            depth_roi=_depth_roi,
            grid_size=grid_size
        )

        if bidrectional and not model.bidirectional and (query_point[..., 0] > 0).any():
            preds_backward, _ = _inference_with_grid(
                model=model,
                video=video[None].flip(dims=(1,)),
                depths=depths[None].flip(dims=(1,)),
                intrinsics=intrinsics[None].flip(dims=(1,)),
                extrinsics=extrinsics[None].flip(dims=(1,)),
                query_point=torch.cat([T - 1 - query_point[..., :1], query_point[..., 1:]], dim=-1)[None],
                num_iters=num_iters,
                depth_roi=_depth_roi,
                grid_size=grid_size,
            )
            preds.coords = torch.where(
                repeat(torch.arange(T, device=video.device), 't -> b t n 3', b=1, n=N) < repeat(
                    query_point[..., 0][None], 'b n -> b t n 3', t=T, n=N),
                preds_backward.coords.flip(dims=(1,)),
                preds.coords
            )
            preds.visibs = torch.where(
                repeat(torch.arange(T, device=video.device), 't -> b t n', b=1, n=N) < repeat(
                    query_point[..., 0][None], 'b n -> b t n', t=T, n=N),
                preds_backward.visibs.flip(dims=(1,)),
                preds.visibs
            )

        coords, visib_logits = preds.coords, preds.visibs
        visibs = torch.sigmoid(visib_logits)
        if vis_threshold is not None:
            visibs = visibs >= vis_threshold
        return coords.squeeze(), visibs.squeeze()


class St4RTrackWrapper(nn.Module):
    """St4RTrack monocular 3D point tracker, wrapped for the multi-view adapter.

    St4RTrack (https://github.com/HavenFeng/St4RTrack) is a DUSt3R-based model
    that, given a single RGB stream and an anchor frame, predicts a dense
    per-pixel 3D point map for every frame in the anchor camera's coordinate
    system. This wrapper runs that inference once per distinct query anchor
    frame, samples the dense field at each query pixel, and lifts the sampled
    anchor-camera-space tracks into the benchmark world frame using the query
    view's extrinsics. It returns world-space trajectories directly, so the
    surrounding ``MonocularToMultiViewAdapter`` consumes them through its
    ``traj_3d_worldspace`` branch (no depth-based 2D->3D lifting).

    Environment setup:
    ```sh
    git clone https://github.com/HavenFeng/St4RTrack.git St4RTrack
    # Weights are pulled from Hugging Face (yupengchengg147/St4RTrack) on first
    # use. Set ST4RTRACK_ROOT if the checkout is not in the working directory.
    ```
    """

    def __init__(
            self,
            st4rtrack_root=None,
            hf_model="yupengchengg147/St4RTrack",
            image_size=512,
            batch_size=1,
    ):
        """Locate the St4RTrack checkout and load the sequence checkpoint."""
        super(St4RTrackWrapper, self).__init__()
        root = Path(
            st4rtrack_root if st4rtrack_root is not None
            else os.environ.get("ST4RTRACK_ROOT", "St4RTrack")
        ).resolve()
        assert root.exists(), (
            f"St4RTrack checkout not found at {root}. "
            "Set ST4RTRACK_ROOT to the official St4RTrack repository path."
        )
        for path in (root, root / "croco"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from dust3r.inference import inference
        from dust3r.model import AsymmetricCroCo3DStereo
        from dust3r.utils.image import load_images

        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self._inference = inference
        self._load_images = load_images
        self.model = AsymmetricCroCo3DStereo.from_pretrained(hf_model).cuda().eval()

    def forward(self, rgbs, queries, extrs, **kwargs):
        """Track ``[t, x, y]`` queries via St4RTrack's anchored point maps."""
        num_frames, _, height, width = rgbs.shape
        num_points, _ = queries.shape

        assert rgbs.shape == (num_frames, 3, height, width)
        assert queries.shape == (num_points, 3)
        assert extrs.shape == (num_frames, 3, 4)
        device = rgbs.device

        # St4RTrack ingests PIL frames and applies its own (crop=False) resize,
        # so the dense point map comes back at a processed resolution that we
        # rescale the query pixels into below.
        rgb_frames = rgbs.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        st4r_images = self._load_images(
            [Image.fromarray(frame) for frame in rgb_frames],
            size=self.image_size,
            square_ok=True,
            verbose=False,
            crop=False,
            num_frames=num_frames,
        )
        st4r_images = make_st4rtrack_images_landscape(st4r_images)

        query_t = queries[:, 0].round().long()
        query_xy = queries[:, 1:3]
        trajectories_3d = rgbs.new_zeros((num_frames, num_points, 3))
        visibilities = torch.zeros((num_frames, num_points), dtype=torch.bool, device=device)

        for anchor_frame in torch.unique(query_t):
            track_mask = query_t == anchor_frame
            with torch.inference_mode():
                outputs = self._inference(
                    st4r_images,
                    self.model,
                    str(device),
                    batch_size=self.batch_size,
                    verbose=False,
                    anchor_view=int(anchor_frame),
                )
            points_cam = torch.cat([out["pred1"]["pts3d"] for out in outputs], dim=0).to(device).float()
            conf = torch.cat([out["pred1"]["conf"] for out in outputs], dim=0).to(device)
            processed_h, processed_w = points_cam.shape[1:3]

            selected_xy = query_xy[track_mask]
            xs = (selected_xy[:, 0] * (processed_w / width)).round().long()
            ys = (selected_xy[:, 1] * (processed_h / height)).round().long()
            in_bounds = (xs >= 0) & (xs < processed_w) & (ys >= 0) & (ys < processed_h)
            xs = xs.clamp(0, processed_w - 1)
            ys = ys.clamp(0, processed_h - 1)

            track_cam = points_cam[:, ys, xs]  # [num_frames, num_selected, 3]
            track_conf = conf[:, ys, xs]  # [num_frames, num_selected]

            # Anchor camera space -> world space. With the world-to-camera
            # extrinsics written as [R | t] (so x_cam = R x_world + t), the
            # inverse is x_world = R^T (x_cam - t).
            rot = extrs[int(anchor_frame), :3, :3]
            translation = extrs[int(anchor_frame), :3, 3]
            track_world = torch.einsum("ji,tnj->tni", rot, track_cam - translation)

            finite = torch.isfinite(track_world).all(dim=-1) & torch.isfinite(track_conf)
            trajectories_3d[:, track_mask] = torch.nan_to_num(track_world, nan=0.0, posinf=0.0, neginf=0.0)
            visibilities[:, track_mask] = finite & in_bounds[None, :]

        assert trajectories_3d.shape == (num_frames, num_points, 3)
        assert visibilities.shape == (num_frames, num_points)
        return {"traj_2d": None, "traj_3d_worldspace": trajectories_3d, "vis": visibilities}


class MonocularToMultiViewAdapter(nn.Module):
    """Run a monocular model only in each track's designated query view.

    The returned visibility is the query-view prediction and is deliberately
    scored as the global any-view answer downstream: a monocular pipeline
    cannot observe other cameras, and that capability gap is part of what
    the multi-view benchmark measures.
    """

    accepts_cpu_dense_inputs = True

    def __init__(self, model, **kwargs):
        """Wrap one monocular tracker using the shared multiview signature."""
        super(MonocularToMultiViewAdapter, self).__init__()
        self.model = model

    def forward(
            self,
            rgbs,
            depths,
            query_points,
            intrs,
            extrs,
            save_debug_logs=False,
            debug_logs_path="",
            query_points_view=None,
            query_points_xy=None,
            **kwargs,
    ):
        """Run the wrapped monocular model per query view and merge world tracks."""
        batch_size, num_views, num_frames, _, height, width = rgbs.shape
        _, num_points, _ = query_points.shape

        assert rgbs.shape == (batch_size, num_views, num_frames, 3, height, width)
        assert depths.shape == (batch_size, num_views, num_frames, 1, height, width)
        assert query_points.shape == (batch_size, num_points, 4)
        assert intrs.shape == (batch_size, num_views, num_frames, 3, 3)
        assert extrs.shape == (batch_size, num_views, num_frames, 3, 4)
        assert query_points_xy is None or query_points_xy.shape == (batch_size, num_points, 2)
        assert query_points_xy is None or query_points_view is not None

        # Project the queries to each view
        query_points_t = query_points[:, :, :1].long()
        query_points_xyz_worldspace = query_points[:, :, 1:]

        query_points_xy_pixelspace_per_view = query_points.new_zeros((batch_size, num_views, num_points, 2))
        query_points_z_cameraspace_per_view = query_points.new_zeros((batch_size, num_views, num_points, 1))
        for batch_idx in range(batch_size):
            for t in query_points_t[batch_idx].unique():
                query_points_t_mask = query_points_t[batch_idx].squeeze(-1) == t
                point_3d_world = query_points_xyz_worldspace[batch_idx][query_points_t_mask]

                # World to camera space
                point_4d_world_homo = torch.cat(
                    [point_3d_world, point_3d_world.new_ones(point_3d_world[..., :1].shape)], -1)
                point_3d_camera = torch.einsum('Aij,Bj->ABi', extrs[batch_idx, :, t, :, :], point_4d_world_homo[:, :])

                # Camera to pixel space
                point_2d_pixel_homo = torch.einsum('Aij,ABj->ABi', intrs[batch_idx, :, t, :, :], point_3d_camera[:, :])
                point_2d_pixel = point_2d_pixel_homo[..., :2] / point_2d_pixel_homo[..., 2:]

                query_points_xy_pixelspace_per_view[batch_idx, :, query_points_t_mask] = point_2d_pixel
                query_points_z_cameraspace_per_view[batch_idx, :, query_points_t_mask] = point_3d_camera[..., -1:]

        # Estimate occlusion mask in each view based on depth maps
        query_points_depth_in_view = query_points.new_zeros((batch_size, num_views, num_points, 1))
        for batch_idx in range(batch_size):
            for view_idx in range(num_views):
                for t in query_points_t[batch_idx].unique():
                    query_points_t_mask = query_points_t[batch_idx].squeeze(-1) == t
                    interpolated_depth = bilinear_sample2d(
                        im=depths[batch_idx, view_idx, t][None],
                        x=query_points_xy_pixelspace_per_view[batch_idx, view_idx, query_points_t_mask, 0][None],
                        y=query_points_xy_pixelspace_per_view[batch_idx, view_idx, query_points_t_mask, 1][None],
                    )[0].permute(1, 0).type(query_points.dtype)
                    query_points_depth_in_view[batch_idx, view_idx, query_points_t_mask] = interpolated_depth

        query_points_depth_in_view_masked = query_points_depth_in_view.clone()
        query_points_outside_of_view_box = (
                (query_points_xy_pixelspace_per_view[..., 0] < -0.5) |
                (query_points_xy_pixelspace_per_view[..., 0] >= width - 0.5) |
                (query_points_xy_pixelspace_per_view[..., 1] < -0.5) |
                (query_points_xy_pixelspace_per_view[..., 1] >= height - 0.5) |
                (query_points_z_cameraspace_per_view[..., 0] < 0)
        )
        if query_points_outside_of_view_box.all(1).any():
            warnings.warn(f"There are some query points that are outside of the frame of every view: "
                          f"{query_points_xy_pixelspace_per_view[query_points_outside_of_view_box.all(1)[:, None, :].repeat(1, num_views, 1)].reshape(num_views, -1, 2).permute(1, 0, 2)}")
        query_points_depth_in_view_masked[query_points_outside_of_view_box] = -1e4
        query_points_best_visibility_view = (
                query_points_depth_in_view_masked - query_points_z_cameraspace_per_view).argmax(1)
        query_points_best_visibility_view = query_points_best_visibility_view.squeeze(-1)

        if query_points_view is not None:
            query_points_best_visibility_view = query_points_view
            logging.info(f"Using the provided query_points_view instead of the estimated one")

        assert batch_size == 1, "Batch size > 1 is not supported yet"
        batch_idx = 0
        model_device = next(self.model.parameters()).device

        # Call the 2D tracker for each view
        traj_e_per_view = {}
        vis_e_per_view = {}
        for view_idx in range(num_views):
            track_mask = query_points_best_visibility_view[batch_idx] == view_idx
            if track_mask.sum() == 0:
                continue

            view_rgbs = rgbs[batch_idx, view_idx]
            if not (view_rgbs.device.type == "cpu" and getattr(self.model, "accepts_cpu_video", False)):
                view_rgbs = view_rgbs.to(device=model_device, dtype=torch.float32)
            view_depths = depths[batch_idx, view_idx].to(model_device)
            view_intrs = intrs[batch_idx, view_idx].to(model_device)
            view_extrs = extrs[batch_idx, view_idx].to(model_device)
            query_xy = query_points_xy_pixelspace_per_view[batch_idx, view_idx]
            if query_points_xy is not None:
                query_xy = query_points_xy[batch_idx]
            view_query_points = torch.concat([
                query_points_t[batch_idx, :, :][track_mask],
                query_xy[track_mask],
            ], dim=-1).to(model_device)
            view_query_points_with_z = torch.concat([
                query_points_t[batch_idx, :, :][track_mask],
                query_xy[track_mask],
                query_points_z_cameraspace_per_view[batch_idx, view_idx, :][track_mask],
            ], dim=-1).to(model_device)
            view_query_points_xyz_worldspace = torch.concat([
                query_points_t[batch_idx, :, :][track_mask],
                query_points_xyz_worldspace[batch_idx, :][track_mask],
            ], dim=-1).to(model_device)

            results = self.model(
                rgbs=view_rgbs,
                depths=view_depths,
                intrs=view_intrs,
                extrs=view_extrs,
                queries=view_query_points,
                queries_with_z=view_query_points_with_z,
                queries_xyz_worldspace=view_query_points_xyz_worldspace,
            )
            view_traj_e = results["traj_2d"]
            view_vis_e = results["vis"]

            view_vis_for_viz = view_vis_e
            if view_vis_for_viz is None and view_traj_e is not None:
                # Draw-styling only: all points drawn when the model predicts
                # no visibility.
                view_vis_for_viz = torch.ones(view_traj_e.shape[:2], dtype=torch.bool,
                                              device=view_traj_e.device)
            if save_debug_logs and view_traj_e is not None:
                visualizer = Visualizer(
                    save_dir=debug_logs_path,
                    pad_value=16,
                    fps=12,
                    show_first_frame=0,
                    tracks_leave_trace=3,
                )
                visualizer.visualize(
                    video=view_rgbs[None].cpu(),
                    tracks=view_traj_e[None].cpu(),
                    visibility=view_vis_for_viz[None].cpu(),
                    filename=f"view_{view_idx}.mp4",
                    query_frame=query_points_t[batch_idx, :, 0][track_mask][None],
                    save_video=True,
                )

            # Project the trajectories to the world space
            if "traj_3d_worldspace" in results:
                view_traj_e = results["traj_3d_worldspace"]
            else:
                if "traj_z" in results:
                    view_camera_z = results["traj_z"]
                else:
                    view_camera_z = bilinear_sampler(view_depths, view_traj_e.reshape(num_frames, -1, 1, 2))[:, 0, :, :]
                    # A depth sample is only defined for in-raster 2D
                    # predictions over valid (positive, finite) depth;
                    # border-padded samples of out-of-frame tracks and depth
                    # holes stored as zero must not mint finite 3D points.
                    # Invalid samples take the track's most recent valid
                    # depth (first valid one for leading gaps) so brief holes
                    # and frustum exits keep a plausible lift; tracks with no
                    # valid depth anywhere stay NaN.
                    lift_invalid = (
                        (view_traj_e[..., 0] < -0.5)
                        | (view_traj_e[..., 0] >= width - 0.5)
                        | (view_traj_e[..., 1] < -0.5)
                        | (view_traj_e[..., 1] >= height - 0.5)
                        | ~torch.isfinite(view_camera_z[..., 0])
                        | (view_camera_z[..., 0] <= 0)
                    )
                    view_camera_z = view_camera_z.clone()
                    view_camera_z[lift_invalid] = float("nan")
                    view_camera_z = fill_depth_last_valid_in_time(view_camera_z[..., 0], lift_invalid)[..., None]

                intrs_inv = torch.inverse(view_intrs.float())
                view_extrs_square = torch.eye(4).to(view_extrs.device)[None].repeat(num_frames, 1, 1)
                view_extrs_square[:, :3, :] = view_extrs
                extrs_inv = torch.inverse(view_extrs_square.float())
                view_traj_e = pixel_xy_and_camera_z_to_world_space(
                    pixel_xy=view_traj_e[..., :].float(),
                    camera_z=view_camera_z.float(),
                    intrs_inv=intrs_inv,
                    extrs_inv=extrs_inv,
                )

            traj_e_per_view[view_idx] = view_traj_e[None]
            vis_e_per_view[view_idx] = None if view_vis_e is None else view_vis_e[None]
            del (
                view_rgbs,
                view_depths,
                view_intrs,
                view_extrs,
                view_query_points,
                view_query_points_with_z,
                view_query_points_xyz_worldspace,
                results,
            )
            if rgbs.device.type == "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Merging the results from all views
        views_to_keep = list(traj_e_per_view.keys())
        traj_e = torch.cat([traj_e_per_view[view_idx] for view_idx in views_to_keep], dim=2)
        # A model either predicts visibility in every view or in none — mixed
        # per-view behavior would mean an inconsistent wrapper.
        vis_is_none = [vis_e_per_view[view_idx] is None for view_idx in views_to_keep]
        assert all(vis_is_none) or not any(vis_is_none)
        vis_e = None if all(vis_is_none) else torch.cat(
            [vis_e_per_view[view_idx] for view_idx in views_to_keep], dim=2)

        # Sort the traj_e and vis_e based on the original indices, since concatenating the results from all views
        # will first put the results from the first view, then the results from the second view, and so on.
        # But we want to keep the trajectories order to match the original query points order.
        sort_inds = []
        for view_idx in views_to_keep:
            track_mask = query_points_best_visibility_view[batch_idx] == view_idx
            if track_mask.sum() == 0:
                continue
            global_indices = torch.nonzero(track_mask).squeeze(-1)
            sort_inds += [global_indices]
        sort_inds = torch.cat(sort_inds, dim=0)
        inv_sort_inds = torch.argsort(sort_inds, dim=0).to(traj_e.device)

        # Use the inv_sort_inds to sort the traj_e and vis_e
        traj_e = traj_e[:, :, inv_sort_inds]
        vis_e = None if vis_e is None else vis_e[:, :, inv_sort_inds]

        # Save to results
        results = {"traj_e": traj_e, "vis_e": vis_e}
        return results


# From https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/models/core/model_utils.py#L286
def bilinear_sampler(input, coords, align_corners=True, padding_mode="border"):
    r"""Sample a tensor using bilinear interpolation

    `bilinear_sampler(input, coords)` samples a tensor :attr:`input` at
    coordinates :attr:`coords` using bilinear interpolation. It is the same
    as `torch.nn.functional.grid_sample()` but with a different coordinate
    convention.

    The input tensor is assumed to be of shape :math:`(B, C, H, W)`, where
    :math:`B` is the batch size, :math:`C` is the number of channels,
    :math:`H` is the height of the image, and :math:`W` is the width of the
    image. The tensor :attr:`coords` of shape :math:`(B, H_o, W_o, 2)` is
    interpreted as an array of 2D point coordinates :math:`(x_i,y_i)`.

    Alternatively, the input tensor can be of size :math:`(B, C, T, H, W)`,
    in which case sample points are triplets :math:`(t_i,x_i,y_i)`. Note
    that in this case the order of the components is slightly different
    from `grid_sample()`, which would expect :math:`(x_i,y_i,t_i)`.

    If `align_corners` is `True`, the coordinate :math:`x` is assumed to be
    in the range :math:`[0,W-1]`, with 0 corresponding to the center of the
    left-most image pixel :math:`W-1` to the center of the right-most
    pixel.

    If `align_corners` is `False`, the coordinate :math:`x` is assumed to
    be in the range :math:`[0,W]`, with 0 corresponding to the left edge of
    the left-most pixel :math:`W` to the right edge of the right-most
    pixel.

    Similar conventions apply to the :math:`y` for the range
    :math:`[0,H-1]` and :math:`[0,H]` and to :math:`t` for the range
    :math:`[0,T-1]` and :math:`[0,T]`.

    Args:
        input (Tensor): batch of input images.
        coords (Tensor): batch of coordinates.
        align_corners (bool, optional): Coordinate convention. Defaults to `True`.
        padding_mode (str, optional): Padding mode. Defaults to `"border"`.

    Returns:
        Tensor: sampled points.
    """

    sizes = input.shape[2:]

    assert len(sizes) in [2, 3]

    if len(sizes) == 3:
        # t x y -> x y t to match dimensions T H W in grid_sample
        coords = coords[..., [1, 2, 0]]

    if align_corners:
        coords = coords * torch.tensor(
            [2 / max(size - 1, 1) for size in reversed(sizes)], device=coords.device
        )
    else:
        coords = coords * torch.tensor(
            [2 / size for size in reversed(sizes)], device=coords.device
        )

    coords -= 1

    return F.grid_sample(
        input, coords, align_corners=align_corners, padding_mode=padding_mode
    )
