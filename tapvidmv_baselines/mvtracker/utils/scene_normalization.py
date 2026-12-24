"""Scene normalization for reconstruction-conditioned MVTracker adapters."""

import torch


def compute_auto_scene_normalization(
        depths,
        extrs,
        intrs,
        target_radius=6.3,
        rescale_by_camera_radius=True,
):
    """Normalize a reconstruction from valid depth in each view's first frame."""
    V, T, _, H, W = depths.shape
    assert extrs.shape[:2] == intrs.shape[:2] == (V, T)
    device = depths.device

    extrs_square = torch.eye(4, device=device)[None].repeat(V, 1, 1)
    extrs_square[:, :3] = extrs[:, 0]
    extrs_inv = torch.inverse(extrs_square.float())
    intrs_inv = torch.inverse(intrs[:, 0].float())

    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    homog = torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(-1, 3).float()
    homog = homog[None].expand(V, -1, -1)

    points_world = []
    for v in range(V):
        depth = depths[v, 0, 0]
        mask = torch.isfinite(depth) & (depth > 0)
        if mask.sum() < 100:
            continue

        points_cam = (intrs_inv[v] @ homog[v].T).T * depth.flatten()[:, None]
        points_cam = points_cam[mask.flatten()]
        points_cam_h = torch.cat([points_cam, torch.ones_like(points_cam[:, :1])], dim=-1)
        points_world.append((extrs_inv[v] @ points_cam_h.T).T[:, :3])

    if not points_world:
        raise RuntimeError("No view has enough valid first-frame depth for normalization.")
    points_world = torch.cat(points_world, dim=0)

    centroid = points_world.mean(dim=0)
    points_centered = points_world - centroid
    floor_z = points_centered[:, 2].quantile(0.12)
    points_lifted = points_centered.clone()
    points_lifted[:, 2] -= floor_z

    if rescale_by_camera_radius:
        camera_centers = extrs_inv[:, :3, 3]
        camera_centers = camera_centers - centroid
        camera_centers[:, 2] -= floor_z
        scale = target_radius / camera_centers.norm(dim=1).median()
    else:
        scale = target_radius / points_lifted.norm(dim=1).quantile(0.95)

    assert torch.isfinite(scale) and scale > 0.0
    translation = -scale * centroid
    translation[2] -= scale * floor_z
    return scale, translation


def compute_gravity_direction(
        depths,
        extrs,
        intrs,
        ransac_iters=512,
        inlier_frac=0.02,
        max_tilt_deg=30.0,
        max_points=100_000,
        seed=72,
):
    """Unit vector pointing down in world coordinates, from the reconstruction alone.

    Cameras are usually held roughly upright, so the mean of their image-down
    axes is the prior. The floor is the dominant plane among the points in the
    lowest quarter of the scene along that prior; a RANSAC plane whose normal
    stays within ``max_tilt_deg`` of the prior refines it, otherwise the prior
    stands. Uses the same first-frame points as the scene normalization.
    """
    V, T, _, H, W = depths.shape
    assert extrs.shape[:2] == intrs.shape[:2] == (V, T)
    device = depths.device
    extrs_square = torch.eye(4, device=device)[None].repeat(V, 1, 1)
    extrs_square[:, :3] = extrs[:, 0]
    extrs_inv = torch.inverse(extrs_square.float())
    prior = extrs_inv[:, :3, 1].sum(dim=0)            # world direction of the cameras' image-down axes
    if prior.norm() < 1e-6:
        prior = extrs_inv[0, :3, 1]
    prior = prior / prior.norm()

    intrs_inv = torch.inverse(intrs[:, 0].float())
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    homog = torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(-1, 3).float()
    points_world = []
    for v in range(V):
        depth = depths[v, 0, 0]
        mask = torch.isfinite(depth) & (depth > 0)
        if mask.sum() < 100:
            continue
        points_cam = (intrs_inv[v] @ homog.T).T * depth.flatten()[:, None]
        points_cam = points_cam[mask.flatten()]
        points_cam_h = torch.cat([points_cam, torch.ones_like(points_cam[:, :1])], dim=-1)
        points_world.append((extrs_inv[v] @ points_cam_h.T).T[:, :3])
    if not points_world:
        return prior
    points = torch.cat(points_world, dim=0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if points.shape[0] > max_points:
        keep = torch.randperm(points.shape[0], generator=generator)[:max_points].to(device)
        points = points[keep]
    height = points @ prior                              # larger is lower
    candidates = points[height >= height.quantile(0.75)]
    if candidates.shape[0] < 100:
        return prior
    spread = (points - points.mean(dim=0)).norm(dim=1).quantile(0.95)
    threshold = inlier_frac * spread
    idx = torch.randint(0, candidates.shape[0], (ransac_iters, 3), generator=generator).to(device)
    p0, p1, p2 = candidates[idx[:, 0]], candidates[idx[:, 1]], candidates[idx[:, 2]]
    normals = torch.cross(p1 - p0, p2 - p0, dim=1)
    norms = normals.norm(dim=1, keepdim=True)
    ok = norms[:, 0] > 1e-9
    normals = normals / norms.clamp_min(1e-9)
    normals = torch.where((normals @ prior)[:, None] < 0, -normals, normals)
    ok &= (normals @ prior) >= float(torch.cos(torch.deg2rad(torch.tensor(max_tilt_deg))))
    distances = ((candidates[None, :, :] - p0[:, None, :]) * normals[:, None, :]).sum(dim=-1).abs()
    counts = (distances < threshold).sum(dim=1)
    counts[~ok] = 0
    best = int(counts.argmax())
    if counts[best] < 0.1 * candidates.shape[0]:
        return prior
    inliers = candidates[distances[best] < threshold]
    centered = inliers - inliers.mean(dim=0)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    if normal @ prior < 0:
        normal = -normal
    return normal / normal.norm()


def rotation_taking_to(source, target):
    """Smallest rotation R with R @ source = target, both unit vectors.

    Rodrigues divides by 1 + source.target, so a scene that is nearly upside
    down relative to the target loses most of its precision there. The work is
    done in double and the result is projected onto the nearest rotation, which
    keeps the matrix orthonormal for every input.
    """
    dtype, device = source.dtype, source.device
    source = (source.double() / source.double().norm())
    target = (target.double() / target.double().norm())
    v = torch.cross(source, target, dim=0)
    c = float(source @ target)
    eye = torch.eye(3, dtype=source.dtype, device=device)
    if c < -1.0 + 1e-9:
        # Opposite vectors: half turn about any axis orthogonal to source.
        axis = torch.cross(source, eye[0] if abs(float(source[0])) < 0.9 else eye[1], dim=0)
        axis = axis / axis.norm()
        rotation = 2.0 * axis[:, None] * axis[None, :] - eye
    else:
        skew = torch.tensor(
            [[0.0, -float(v[2]), float(v[1])], [float(v[2]), 0.0, -float(v[0])], [-float(v[1]), float(v[0]), 0.0]],
            dtype=source.dtype, device=device,
        )
        rotation = eye + skew + skew @ skew / (1.0 + c)
    u, _, vt = torch.linalg.svd(rotation)
    rotation = u @ torch.diag(torch.tensor([1.0, 1.0, float(torch.det(u @ vt))], dtype=source.dtype, device=device)) @ vt
    return rotation.to(dtype)
