"""Shared RGB-D predictor adapter for MVTracker-family baseline models.

The adapter owns benchmark resizing, query/support-point preparation, device
transfer, and output trimming. Wrapped models therefore receive one consistent
``[B,V,T,C,H,W]`` contract regardless of their native implementation.
"""

import numpy as np
import torch
import torch.nn.functional as F

from tapvidmv.tapvidmv_baselines.mvtracker.models.core.model_utils import bilinear_sample2d, get_points_on_a_grid
from tapvidmv.tapvidmv_baselines.mvtracker.models.core.model_utils import world_space_to_pixel_xy_and_camera_z
from tapvidmv.tapvidmv_baselines.mvtracker.utils.basic import time_now
from tapvidmv.tapvidmv_baselines.mvtracker.utils.basic import to_homogeneous, from_homogeneous
from tapvidmv.tapvidmv_baselines.mvtracker.utils.visualizer_mp4 import MultiViewVisualizer
from tapvidmv.utils import endpoint_nearest_indices, endpoint_resize_image, fixed_input_hw


class EvaluationPredictor(torch.nn.Module):
    """Normalize TAPVid-MV inputs around one MVTracker-style model."""

    def __init__(
            self,
            multiview_model: torch.nn.Module,
            interp_shape: tuple[int, int] | None,
            visibility_threshold=0.5,
            grid_size: int = 5,
            n_grids_per_view: int = 1,
            n_iters: int = 6,
    ) -> None:
        """Configure spatial resizing, support grids, and refinement count."""
        super(EvaluationPredictor, self).__init__()
        self.model = multiview_model
        self.interp_shape = interp_shape
        assert interp_shape is None or len(tuple(interp_shape)) == 2
        self.visibility_threshold = visibility_threshold
        self.grid_size = grid_size
        self.n_grids_per_view = n_grids_per_view
        self.n_iters = n_iters

        self.model.eval()

    def forward(
            self,
            rgbs,
            depths,
            query_points_3d,
            intrs,
            extrs,
            save_debug_logs=False,
            debug_logs_path="",
            query_points_view=None,
            query_points_xy=None,
            **kwargs,
    ):
        """Resize inputs, append support tracks, run the model, and trim support."""
        batch_size, num_views, num_frames, _, height_raw, width_raw = rgbs.shape
        assert rgbs.shape == (batch_size, num_views, num_frames, 3, height_raw, width_raw)
        assert depths.shape == (batch_size, num_views, num_frames, 1, height_raw, width_raw)
        assert intrs.shape == (batch_size, num_views, num_frames, 3, 3)
        assert extrs.shape == (batch_size, num_views, num_frames, 3, 4)
        if batch_size != 1:
            raise NotImplementedError
        assert query_points_3d is not None

        _, num_points, _ = query_points_3d.shape
        assert query_points_3d.shape == (batch_size, num_points, 4)
        assert query_points_view is None or query_points_view.shape == (batch_size, num_points)
        assert query_points_xy is None or query_points_xy.shape == (batch_size, num_points, 2)

        if rgbs.device.type == "cpu":
            query_points_3d = query_points_3d.cpu()
            query_points_view = None if query_points_view is None else query_points_view.cpu()
            query_points_xy = None if query_points_xy is None else query_points_xy.cpu()

        height, width = height_raw, width_raw

        if self.interp_shape is not None:
            height_target, width_target = fixed_input_hw(
                (height, width),
                tuple(self.interp_shape),
            )
            assert height > 1 and width > 1 and height_target > 1 and width_target > 1
            scale_x = (width_target - 1) / (width - 1)
            scale_y = (height_target - 1) / (height - 1)
            # Content follows the same lattice (endpoint) mapping the scaled
            # intrinsics and queries below assume; see endpoint_resize_image.
            rgbs = rgbs.reshape(-1, 3, height, width)
            dtype = rgbs.dtype
            device = rgbs.device
            rgb_frames = rgbs.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            rgbs = torch.from_numpy(np.stack([
                endpoint_resize_image(frame, (height_target, width_target))
                for frame in rgb_frames
            ])).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            rgbs = rgbs.reshape(batch_size, num_views, num_frames, 3, height_target, width_target)
            source_y = torch.from_numpy(endpoint_nearest_indices(height, height_target))
            source_x = torch.from_numpy(endpoint_nearest_indices(width, width_target))
            depths = depths.reshape(-1, 1, height, width)
            depths = depths[:, :, source_y][:, :, :, source_x]
            depths = depths.reshape(batch_size, num_views, num_frames, 1, height_target, width_target)
            intrs_resize_transform = torch.tensor([
                [scale_x, 0, 0],
                [0, scale_y, 0],
                [0, 0, 1],
            ], device=intrs.device, dtype=intrs.dtype)
            intrs = torch.einsum("ij,BVTjk->BVTik", intrs_resize_transform, intrs)
            if query_points_xy is not None:
                query_points_xy = query_points_xy.clone()
                query_points_xy[..., 0] = query_points_xy[..., 0] * scale_x
                query_points_xy[..., 1] = query_points_xy[..., 1] * scale_y
            height, width = height_target, width_target

        model_device = next(self.model.parameters()).device
        if rgbs.device != model_device and not getattr(self.model, "accepts_cpu_dense_inputs", False):
            rgbs = rgbs.to(device=model_device, dtype=torch.float32)
            depths = depths.to(model_device)
            intrs = intrs.to(model_device)
            extrs = extrs.to(model_device)
            query_points_3d = query_points_3d.to(model_device)
            query_points_view = None if query_points_view is None else query_points_view.to(model_device)
            query_points_xy = None if query_points_xy is None else query_points_xy.to(model_device)

        intrs_inv = torch.inverse(intrs.float()).type(intrs.dtype)
        extrs_square = torch.eye(4).to(extrs.device)[None].repeat(batch_size, num_views, num_frames, 1, 1)
        extrs_square[:, :, :, :3, :] = extrs
        extrs_inv = torch.inverse(extrs_square.float()).type(extrs.dtype)

        support_points = torch.zeros((batch_size, 0, 4), device=rgbs.device)
        support_point_view_ids = torch.zeros((batch_size, 0), dtype=torch.long, device=rgbs.device)

        if self.grid_size > 0:
            grid_points = []
            grid_view_ids = []
            grid_xys = []
            pixel_xy = get_points_on_a_grid(self.grid_size, (height, width), device=rgbs.device)
            pixel_xy_homo = to_homogeneous(pixel_xy)
            for t in range(0, num_frames, max(1, num_frames // self.n_grids_per_view)):
                for view_idx in range(num_views):
                    camera_z = bilinear_sample2d(
                        depths[0, view_idx, t][None],
                        pixel_xy[..., 0],
                        pixel_xy[..., 1],
                    ).permute(0, 2, 1)
                    camera_xyz = torch.einsum('Bij,BNj->BNi', intrs_inv[:, view_idx, t, :, :], pixel_xy_homo)
                    camera_xyz = camera_xyz * camera_z
                    camera_xyz_homo = to_homogeneous(camera_xyz)
                    world_xyz_homo = torch.einsum('Bij,BNj->BNi', extrs_inv[:, view_idx, t, :, :], camera_xyz_homo)
                    world_xyz = from_homogeneous(world_xyz_homo)
                    grid_points_i = torch.cat([torch.ones_like(world_xyz[:, :, :1]) * t, world_xyz], dim=2)
                    valid_depth = torch.isfinite(camera_z[0, :, 0]) & (camera_z[0, :, 0] > 0)
                    grid_points_i = grid_points_i[:, valid_depth]
                    grid_points.append(grid_points_i)
                    grid_view_ids.append(torch.full(
                        (batch_size, int(grid_points_i.shape[1])),
                        view_idx,
                        dtype=torch.long,
                        device=rgbs.device,
                    ))
                    grid_xys.append(pixel_xy[:, valid_depth])
            grid_points = torch.cat(grid_points, dim=1)
            support_point_view_ids = torch.cat(grid_view_ids, dim=1)
            support_point_xys = torch.cat(grid_xys, dim=1)
            support_points = torch.concat([support_points, grid_points], dim=1)
            # The per-point routing labels must cover the appended supports,
            # or view-routed models (the monocular adapter) see more points
            # than labels. Each support routes to the view it was seeded in.
            if query_points_view is not None:
                query_points_view = torch.cat([
                    query_points_view,
                    support_point_view_ids.to(device=query_points_view.device, dtype=query_points_view.dtype),
                ], dim=1)
            if query_points_xy is not None:
                query_points_xy = torch.cat([
                    query_points_xy,
                    support_point_xys.to(device=query_points_xy.device, dtype=query_points_xy.dtype),
                ], dim=1)
        query_points_3d = torch.cat([query_points_3d, support_points], dim=1)
        results = self.model(
            rgbs,
            depths=depths,
            query_points=query_points_3d,
            intrs=intrs,
            extrs=extrs,
            iters=self.n_iters,
            save_debug_logs=save_debug_logs,
            debug_logs_path=debug_logs_path,
            query_points_view=query_points_view,
            query_points_xy=query_points_xy,
            **kwargs,
        )
        traj_e = results["traj_e"][:, :, :num_points, :]
        # vis_e is None for models with no visibility head; nothing here may
        # fabricate a placeholder for it.
        vis_e = None if results["vis_e"] is None else results["vis_e"][:, :, :num_points]

        if save_debug_logs and results["vis_e"] is None:
            # Draw-styling only: with no predicted visibility every point is
            # drawn, which never touches the returned (None) vis_e.
            results = dict(results)
            results["vis_e"] = torch.ones(results["traj_e"].shape[:3], dtype=torch.bool,
                                          device=results["traj_e"].device)
        if save_debug_logs:
            visualizer = MultiViewVisualizer(
                save_dir=debug_logs_path,
                pad_value=16,
                fps=12,
                show_first_frame=0,
                tracks_leave_trace=0,
            )
            vis_e_viz = vis_e if vis_e is not None else results["vis_e"][:, :, :num_points]
            tuples_to_process = [
                ("predictor__viz_A_pred", traj_e, vis_e_viz, query_points_3d[:, :num_points, :]),
                ("predictor__viz_B_pred_w_support_grid", results["traj_e"], results["vis_e"], query_points_3d),
                (
                    "predictor__viz_C_support_grid_only",
                    results["traj_e"][:, :, num_points:, :],
                    results["vis_e"][:, :, num_points:],
                    query_points_3d[:, num_points:, :],
                ),
            ]
            for view_idx in range(num_views):
                view_support_indices = torch.nonzero(support_point_view_ids[0] == view_idx).flatten() + num_points
                tuples_to_process.append((
                    f"predictor__viz_D_support_grid_only__t-0_view-{view_idx}",
                    results["traj_e"][:, :, view_support_indices, :],
                    results["vis_e"][:, :, view_support_indices],
                    query_points_3d[:, view_support_indices, :],
                ))

            for filename, pred_trajectories, pred_visibilities, qps in tuples_to_process:
                pred_trajectories_pixel_xy_camera_z_per_view = torch.stack([
                    torch.cat(world_space_to_pixel_xy_and_camera_z(
                        world_xyz=pred_trajectories[0],
                        intrs=intrs[0, view_idx],
                        extrs=extrs[0, view_idx],
                    ), dim=-1)
                    for view_idx in range(num_views)
                ], dim=0)[None]
                visualizer.visualize(
                    video=rgbs,
                    video_depth=depths,
                    tracks=pred_trajectories_pixel_xy_camera_z_per_view,
                    visibility=pred_visibilities > 0.5,
                    query_frame=qps[..., 0].long().clone(),
                    filename=time_now() + "__" + filename,
                    writer=None,
                    step=0,
                    save_video=True,
                )

        return {
            "traj_e": traj_e,
            "vis_e": None if vis_e is None else vis_e > self.visibility_threshold,
            "vis_e_as_prob": vis_e,
        }
