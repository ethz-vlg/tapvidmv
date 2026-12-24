"""Dataset loading helpers for TAPVid-MV sequences."""

from __future__ import annotations

import concurrent.futures
import gzip
import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tapvidmv.utils import endpoint_nearest_indices, endpoint_resize_image, resolution_hw

MAX_TRACKING_DEPTH_M_BY_DATA_SOURCE = {
    "droid": 2.0,
}

@dataclass(frozen=True)
class ViewData:
    """Arrays for one TAPVid-MV view directory."""

    view_id: int
    images: np.ndarray
    intrinsics: np.ndarray
    extrinsics_w2c: np.ndarray
    visibility: np.ndarray
    depth: np.ndarray | None
    foreground_mask: np.ndarray | None

    @property
    def image_hw(self) -> tuple[int, int]:
        """Return the decoded image height and width."""
        return int(self.images.shape[1]), int(self.images.shape[2])


@dataclass(frozen=True)
class SequenceData:
    """In-memory view of a TAPVid-MV sequence."""

    root: Path
    tracks_xyz: np.ndarray
    queries_xytv: np.ndarray
    views: list[ViewData]

    @property
    def num_frames(self) -> int:
        """Return the number of synchronized frames."""
        return int(self.tracks_xyz.shape[0])

    @property
    def num_tracks(self) -> int:
        """Return the number of sequence-level point identities."""
        return int(self.tracks_xyz.shape[1])

    @property
    def num_views(self) -> int:
        """Return the number of camera views."""
        return len(self.views)


def parse_view_subset(spec: str | None) -> tuple[int, int] | None:
    """Parse ``"A:k"`` -> ``(query_view, num_views)``; ``None``/empty keeps all views."""
    if not spec:
        return None
    query_view, num_views = spec.split(":")
    return int(query_view), int(num_views)


def nearest_view_order(sequence: "SequenceData", query_view: int) -> list[int]:
    """Views sorted by mean camera-centre distance to ``query_view`` (itself first)."""
    centres = []
    for view in sequence.views:
        w2c = view.extrinsics_w2c.astype(np.float64)
        rot_t = np.swapaxes(w2c[:, :3, :3], -1, -2)
        centres.append(np.mean(-np.einsum("tij,tj->ti", rot_t, w2c[:, :3, 3]), axis=0))
    centres = np.stack(centres)
    distances = np.linalg.norm(centres - centres[query_view], axis=-1)
    order = sorted(range(len(sequence.views)), key=lambda v: (v != query_view, distances[v], v))
    assert order[0] == query_view
    return order


def restrict_sequence(sequence: "SequenceData", query_view: int, num_views: int) -> "SequenceData":
    """Keep ``num_views`` views (the query view plus its nearest cameras) and only
    the queries issued in ``query_view``, which becomes view 0.

    Used for the views-scaling study: the query set is fixed across ``num_views``
    so the query-view metric measures what an added view is worth. Tracks keep
    their sequence-level identity; those queried in dropped views are removed.
    """
    assert 1 <= num_views <= sequence.num_views and 0 <= query_view < sequence.num_views
    order = nearest_view_order(sequence, query_view)[:num_views]
    query_v = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    keep = np.flatnonzero(query_v == query_view)
    assert keep.size > 0, f"no queries in view {query_view} of {sequence.root}"
    queries = sequence.queries_xytv[keep].copy()
    queries[:, 3] = 0.0
    views = []
    for new_id, old_id in enumerate(order):
        view = sequence.views[old_id]
        views.append(ViewData(
            view_id=new_id,
            images=view.images,
            intrinsics=view.intrinsics,
            extrinsics_w2c=view.extrinsics_w2c,
            visibility=view.visibility[:, keep],
            depth=view.depth,
            foreground_mask=view.foreground_mask,
        ))
    return SequenceData(
        root=sequence.root,
        tracks_xyz=sequence.tracks_xyz[:, keep],
        queries_xytv=queries,
        views=views,
    )


def max_tracking_depth_m(sequence_dir: Path) -> float | None:
    """Return the dataset-specific tracker-input depth cap, if one exists."""
    return MAX_TRACKING_DEPTH_M_BY_DATA_SOURCE.get(Path(sequence_dir).parent.name)


def pixel_center_index(x: float, y: float, *, height: int, width: int) -> tuple[int, int]:
    """Map integer-center pixel coordinates to the nearest image-array index."""
    assert np.isfinite([x, y]).all()
    assert -0.5 <= float(x) < float(width) - 0.5
    assert -0.5 <= float(y) < float(height) - 0.5
    return int(np.floor(float(x) + 0.5)), int(np.floor(float(y) + 0.5))


def apply_tracking_depth_policy(depth: np.ndarray, sequence_dir: Path) -> np.ndarray:
    """Mask depth outside the dataset's supported tracking workspace."""
    max_depth_m = max_tracking_depth_m(sequence_dir)
    if max_depth_m is None:
        return depth
    capped = depth.astype(np.float32, copy=True)
    valid = np.isfinite(capped) & (capped > 0.0) & (capped <= max_depth_m)
    capped[~valid] = 0.0
    assert np.any(capped > 0.0)
    return capped


def _validate_queries_xytv(
        queries_xytv: np.ndarray,
        *,
        num_tracks: int,
        num_frames: int,
        num_views: int,
) -> np.ndarray:
    """Validate canonical query shape, dtype, and integer frame/view fields."""
    assert queries_xytv.dtype == np.float32
    assert queries_xytv.shape == (num_tracks, 4)
    assert np.isfinite(queries_xytv).all()

    t = np.rint(queries_xytv[:, 2]).astype(np.int64)
    v = np.rint(queries_xytv[:, 3]).astype(np.int64)
    assert np.allclose(queries_xytv[:, 2], t)
    assert np.allclose(queries_xytv[:, 3], v)
    assert not np.any(t < 0) and not np.any(v < 0)
    assert not np.any(t >= num_frames)
    assert not np.any(v >= num_views)
    return queries_xytv


def load_queries_xytv(
        sequence_dir: Path,
        *,
        num_tracks: int,
        num_frames: int,
        num_views: int,
) -> np.ndarray:
    """Load canonical sequence-level `(x, y, t, v)` query annotations."""
    sequence_dir = Path(sequence_dir)
    query_path = sequence_dir / "queries_xytv.npy"
    assert query_path.exists()
    return _validate_queries_xytv(
        np.load(query_path),
        num_tracks=num_tracks,
        num_frames=num_frames,
        num_views=num_views,
    )


def _center_square_crop_view(
        images: np.ndarray,
        depth: np.ndarray | None,
        foreground_mask: np.ndarray | None,
        intrinsics: np.ndarray,
        queries_xytv: np.ndarray,
        query_v: np.ndarray,
        view_id: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, int]:
    """Center-crop one landscape view to the square protocol.

    No padding, no aspect distortion. Intrinsics and this view's queries
    shift by the crop offset; the caller repairs visibility and out-of-crop
    queries against the returned offset.
    """
    height, width = images.shape[1:3]
    assert width > height, (height, width)
    left = (width - height) // 2
    images = images[:, :, left:left + height]
    if depth is not None:
        depth = depth[:, :, left:left + height]
    if foreground_mask is not None:
        foreground_mask = foreground_mask[:, :, left:left + height]
    intrinsics = intrinsics.astype(np.float32, copy=True)
    intrinsics[2] -= left
    owned = query_v == view_id
    queries_xytv[owned, 0] -= left
    return images, depth, foreground_mask, intrinsics, left


def _project_tracks_into_view(
        tracks_xyz: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world tracks with one view's cameras; returns (xy, depth)."""
    tracks_h = np.concatenate(
        [tracks_xyz, np.ones((*tracks_xyz.shape[:2], 1), dtype=np.float32)], axis=-1)
    points_cam = np.einsum("tij,tnj->tni", extrinsics_w2c, tracks_h)
    depth = points_cam[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = points_cam[..., :2] / depth[..., None]
    xy = xy * intrinsics[None, None, :2] + intrinsics[None, None, 2:]
    return xy.astype(np.float32), depth.astype(np.float32)


def _resize_view_to_resolution(
        images: np.ndarray,
        depth: np.ndarray | None,
        foreground_mask: np.ndarray | None,
        intrinsics: np.ndarray,
        queries_xytv: np.ndarray,
        query_v: np.ndarray,
        view_id: int,
        target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Bring one view onto the evaluation resolution.

    Images resize with the shared endpoint+antialias construction, depth and
    masks by exact nearest gather (every value is a genuine source sample),
    and intrinsics plus this view's queries by the endpoint scale factors.
    """
    source_hw = images.shape[1:3]
    if tuple(source_hw) == tuple(target_hw):
        return images, depth, foreground_mask, intrinsics
    target_h, target_w = target_hw
    images = np.stack([
        endpoint_resize_image(frame, (target_h, target_w)) for frame in images
    ]).astype(np.uint8, copy=False)
    row_index = endpoint_nearest_indices(source_hw[0], target_h)
    column_index = endpoint_nearest_indices(source_hw[1], target_w)
    if depth is not None:
        depth = depth[:, row_index[:, None], column_index[None, :]]
    if foreground_mask is not None:
        foreground_mask = foreground_mask[:, row_index[:, None], column_index[None, :]]
    scale_x = (target_w - 1) / (source_hw[1] - 1)
    scale_y = (target_h - 1) / (source_hw[0] - 1)
    intrinsics = intrinsics.astype(np.float32, copy=True)
    intrinsics *= np.array([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
    owned = query_v == view_id
    queries_xytv[owned, 0] *= scale_x
    queries_xytv[owned, 1] *= scale_y
    return images, depth, foreground_mask, intrinsics


def load_sequence(
        sequence_dir: Path,
        *,
        require_depth: bool = False,
        resolution: int | None = 512,
) -> SequenceData:
    """Load a TAPVid-MV sequence from disk at one evaluation resolution.

    ``resolution`` is the long side of the aspect-preserving pixel grid every
    view is resized to; ``None`` keeps native resolution. 512 is the reported
    benchmark protocol. The resize happens here, once, for every consumer, so
    no wrapper can silently run at another input scale.
    """
    sequence_dir = Path(sequence_dir)
    tracks_xyz = np.load(sequence_dir / "tracks_xyz.npy")
    assert tracks_xyz.dtype == np.float32
    assert tracks_xyz.ndim == 3 and tracks_xyz.shape[2] == 3
    num_frames, num_tracks, _ = tracks_xyz.shape

    view_dirs = sorted(
        (p for p in sequence_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    expected_view_ids = [str(i) for i in range(len(view_dirs))]
    actual_view_ids = [p.name for p in view_dirs]
    assert actual_view_ids == expected_view_ids
    queries_xytv = load_queries_xytv(
        sequence_dir,
        num_tracks=num_tracks,
        num_frames=num_frames,
        num_views=len(view_dirs),
    ).copy()
    query_v = np.rint(queries_xytv[:, 3]).astype(np.int64)
    dataset = sequence_dir.parent.name
    # Square-crop protocol: landscape exo views are center-cropped to square
    # at load. A query lost to the crop re-anchors onto another visible
    # observation of the same track; only a track with no visible
    # observation anywhere drops.
    square_protocol = dataset in ("harmony4d", "egoexo4d")

    raw_views: list[dict] = []
    for view_dir in view_dirs:
        # Exports store depth three ways: raw .npy, gzipped .npy.gz
        # (harmony4d), and compressed .npz with a single array (egoexo4d,
        # waymo). Exactly one is present per view.
        depth_path = next(
            (view_dir / name for name in ("depth.npy", "depth.npy.gz", "depth.npz")
             if (view_dir / name).exists()),
            view_dir / "depth.npy",
        )
        mask_path = view_dir / "foreground_mask.npy"
        assert dataset != "harmony4d" or depth_path.exists()
        assert not require_depth or depth_path.exists()

        depth = None
        if depth_path.exists():
            if depth_path.suffix == ".gz":
                with gzip.open(depth_path, "rb") as stream:
                    depth = np.load(stream)
            elif depth_path.suffix == ".npz":
                with np.load(depth_path) as archive:
                    assert len(archive.files) == 1, archive.files
                    depth = archive[archive.files[0]]
            else:
                depth = np.load(depth_path)
            assert depth.dtype == np.float32
            assert depth.ndim == 3 and depth.shape[0] == num_frames
            depth = apply_tracking_depth_policy(depth, sequence_dir)

        foreground_mask = None
        if mask_path.exists():
            foreground_mask = np.load(mask_path)
            assert foreground_mask.dtype == np.bool_
            if depth is not None:
                assert foreground_mask.shape == depth.shape
            else:
                assert foreground_mask.ndim == 3 and foreground_mask.shape[0] == num_frames

        images_jpeg_bytes = np.load(view_dir / "images_jpeg_bytes.npy", allow_pickle=True)
        assert images_jpeg_bytes.dtype == object and images_jpeg_bytes.shape == (num_frames,)
        intrinsics = np.load(view_dir / "intrinsics.npy")
        # Decode frame by frame into one array instead of stacking a list of
        # frames, which would hold the video twice.
        first = decode_jpeg(images_jpeg_bytes[0])
        images = np.empty((num_frames, *first.shape), dtype=np.uint8)
        images[0] = first
        for frame_idx in range(1, num_frames):
            images[frame_idx] = decode_jpeg(images_jpeg_bytes[frame_idx])
        extrinsics_w2c = np.load(view_dir / "extrinsics_w2c.npy")
        visibility = np.load(view_dir / "visibility.npy")

        view_id = int(view_dir.name)
        if square_protocol and images.shape[2] > images.shape[1]:
            images, depth, foreground_mask, intrinsics, _ = _center_square_crop_view(
                images, depth, foreground_mask, intrinsics, queries_xytv, query_v, view_id)

        # Resize inside the loop so each view's native arrays free before the
        # next view decodes; a 4K sequence otherwise peaks near 100 GiB.
        if resolution is not None:
            target_hw = resolution_hw(images.shape[1:3], resolution)
            images, depth, foreground_mask, intrinsics = _resize_view_to_resolution(
                images, depth, foreground_mask, intrinsics,
                queries_xytv, query_v, view_id, target_hw)

        if square_protocol:
            # Visibility requires a valid projection into the (cropped,
            # resized) view; judged on the final evaluation grid, the one
            # consumers sample.
            xy, z = _project_tracks_into_view(
                tracks_xyz, intrinsics.astype(np.float32, copy=False), extrinsics_w2c)
            height, width = images.shape[1:3]
            in_view = (
                np.isfinite(xy).all(axis=-1) & np.isfinite(z) & (z > 0.0)
                & (xy[..., 0] >= -0.5) & (xy[..., 0] < width - 0.5)
                & (xy[..., 1] >= -0.5) & (xy[..., 1] < height - 0.5)
            )
            visibility = visibility & in_view

        raw_views.append(dict(
            view_id=view_id,
            images=images,
            depth=depth,
            foreground_mask=foreground_mask,
            intrinsics=intrinsics.astype(np.float32, copy=False),
            extrinsics_w2c=extrinsics_w2c,
            visibility=visibility,
        ))

    # Queries invalidated by the crop protocol re-anchor onto another visible
    # observation of the same track; only a track with no visible observation
    # anywhere leaves the sequence. A query is valid when it lands inside the
    # final grid and its track is visible there.
    keep_tracks = np.ones(num_tracks, dtype=bool)
    if square_protocol:
        for track_id, (x, y, t_float, v_float) in enumerate(queries_xytv):
            view = raw_views[int(round(float(v_float)))]
            height, width = view["images"].shape[1:3]
            query_t = int(round(float(t_float)))
            valid = -0.5 <= float(x) < width - 0.5 and -0.5 <= float(y) < height - 0.5
            valid = valid and bool(view["visibility"][query_t, track_id])
            if valid:
                continue
            # Move the query to another visible observation of the same
            # track, drawn uniformly from the valid candidates: the exports
            # sample query frames uniformly over each track's visible frames,
            # and the re-anchor keeps that law.
            candidates = []
            for candidate in raw_views:
                xy, z = _project_tracks_into_view(
                    tracks_xyz[:, track_id:track_id + 1],
                    candidate["intrinsics"], candidate["extrinsics_w2c"])
                candidate_hw = candidate["images"].shape[1:3]
                valid = (
                    candidate["visibility"][:, track_id]
                    & np.isfinite(xy[:, 0]).all(axis=-1) & np.isfinite(z[:, 0]) & (z[:, 0] > 0)
                    & (xy[:, 0, 0] >= -0.5) & (xy[:, 0, 0] < candidate_hw[1] - 0.5)
                    & (xy[:, 0, 1] >= -0.5) & (xy[:, 0, 1] < candidate_hw[0] - 0.5)
                )
                for frame in np.flatnonzero(valid):
                    candidates.append((candidate["view_id"], int(frame),
                                       float(xy[frame, 0, 0]), float(xy[frame, 0, 1])))
            best = None
            if candidates:
                pick = np.random.default_rng([72, track_id]).integers(len(candidates))
                best = candidates[int(pick)]
            if best is None:
                # A query must anchor on a visible observation; a track whose
                # every observation falls outside the crops leaves the sequence.
                keep_tracks[track_id] = False
                continue
            queries_xytv[track_id] = [best[2], best[3], best[1], best[0]]
        query_v = np.rint(queries_xytv[:, 3]).astype(np.int64)

    if not np.all(keep_tracks):
        tracks_xyz = tracks_xyz[:, keep_tracks]
        queries_xytv = queries_xytv[keep_tracks]
        query_v = query_v[keep_tracks]
        for view in raw_views:
            view["visibility"] = view["visibility"][:, keep_tracks]
        num_tracks = int(tracks_xyz.shape[1])

    views: list[ViewData] = []
    for view in raw_views:
        images = view["images"]
        depth = view["depth"]
        foreground_mask = view["foreground_mask"]
        intrinsics = view["intrinsics"]
        extrinsics_w2c = view["extrinsics_w2c"]
        visibility = view["visibility"]

        assert images.ndim == 4 and images.shape[0] == num_frames and images.shape[-1] == 3
        assert intrinsics.dtype == np.float32 and intrinsics.shape == (4,)
        fx, fy, cx, cy = [float(value) for value in intrinsics]
        height, width = images.shape[1:3]
        assert np.isfinite(intrinsics).all()
        assert fx > 0.0 and fy > 0.0
        assert -0.5 <= cx < float(width) - 0.5
        assert -0.5 <= cy < float(height) - 0.5
        assert extrinsics_w2c.dtype == np.float32 and extrinsics_w2c.shape == (num_frames, 4, 4)
        assert visibility.dtype == np.bool_ and visibility.shape == (num_frames, num_tracks)

        views.append(
            ViewData(
                view_id=view["view_id"],
                images=images,
                intrinsics=intrinsics,
                extrinsics_w2c=extrinsics_w2c,
                visibility=visibility,
                depth=depth,
                foreground_mask=foreground_mask,
            )
        )

    assert views
    for x, y, _t_float, v_float in queries_xytv:
        v = int(round(float(v_float)))
        height, width = views[v].image_hw
        pixel_center_index(float(x), float(y), height=height, width=width)
    sequence = SequenceData(
        root=sequence_dir,
        tracks_xyz=tracks_xyz,
        queries_xytv=queries_xytv,
        views=views,
    )
    return sequence


def parse_resolution(value: str) -> int | None:
    """CLI resolution: an integer long side, or "native"."""
    if value == "native":
        return None
    resolution = int(value)
    assert resolution > 1 and resolution % 8 == 0, "resolution must be a multiple of 8"
    return resolution


def load_sequences_prefetched(
        sequence_dirs: list[Path],
        *,
        require_depth: bool = False,
        resolution: int | None = 512,
):
    """Yield loaded sequences while loading one sequence ahead on a background thread."""
    sequence_dirs = [Path(sequence_dir) for sequence_dir in sequence_dirs]
    if not sequence_dirs:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(load_sequence, sequence_dirs[0],
                               require_depth=require_depth, resolution=resolution)
        for idx in range(len(sequence_dirs)):
            next_future = None
            if idx + 1 < len(sequence_dirs):
                next_future = loader.submit(load_sequence, sequence_dirs[idx + 1],
                                            require_depth=require_depth, resolution=resolution)
            yield future.result()
            future = next_future


def decode_jpeg(raw: object) -> np.ndarray:
    """Decode one `images_jpeg_bytes.npy` element to RGB uint8."""
    blob = raw.tobytes() if isinstance(raw, np.ndarray) else bytes(raw)
    with io.BytesIO(blob) as buf:
        return np.asarray(Image.open(buf).convert("RGB"))


def jpeg_hw(raw: object) -> tuple[int, int]:
    """Return `(height, width)` for one `images_jpeg_bytes.npy` element."""
    return decode_jpeg(raw).shape[:2]
