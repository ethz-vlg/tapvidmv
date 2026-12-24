"""Loading, statistics, and drawing helpers for the ground-truth notebook.

The notebook inspects the *packaged* ground truth of all seven data sources,
so this module reads the export layout directly instead of going through
``dataloading.load_sequence``:

* ``load_sequence`` decodes every frame of every view up front. Harmony4D
  ships 601 frames of 3840x2160 -- tens of GiB per sequence. Everything here
  is lazy: JPEG frames decode one at a time, and depth is read frame by frame
  straight out of the ``.npy`` / ``.npy.gz`` / ``.npz`` container.
* The notebook wants to *see* the benchmark's own preprocessing (square crop,
  512-long-side resize, DROID's depth cap), so the raw
  arrays and the loader's output are both needed side by side.
  ``load_protocol_sequence`` is the thin wrapper for the latter.

Conventions follow the benchmark: world-space ``tracks_xyz.npy`` projects into
a view with that view's per-frame ``extrinsics_w2c`` and its ``(fx, fy, cx,
cy)`` ``intrinsics``, under the integer-center pixel convention.
"""

from __future__ import annotations

import functools
import gzip
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

from tapvidmv import dataloading
from tapvidmv.splits import tapvidmv_splits

ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "tapvidmv_dataset"

# Ordered the way the benchmark reports them: real multi-camera rigs first,
# then the driving and synthetic sources.
DATASETS = ["droid", "hi4d", "harmony4d", "egoexo4d", "pace", "waymo", "perpetua"]

DEPTH_FILENAMES = ("depth.npy", "depth.npy.gz", "depth.npz")


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def list_datasets() -> list[str]:
    """Return the data sources present under ``tapvidmv_dataset/``."""
    present = {p.name for p in DATASET_ROOT.iterdir() if p.is_dir()}
    return [dataset for dataset in DATASETS if dataset in present]


def list_sequences(dataset: str) -> list[str]:
    """Return every sequence directory on disk for one data source."""
    root = DATASET_ROOT / dataset
    assert root.is_dir(), f"no such data source: {root}"
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "tracks_xyz.npy").exists()
    )


def eval_sequences(dataset: str) -> list[str]:
    """Return the sequences the benchmark actually evaluates on."""
    return tapvidmv_splits.get_eval_sequences(dataset)


def held_out_sequences(dataset: str) -> list[str]:
    """Return sequences that ship on disk but sit outside the eval split."""
    split = set(eval_sequences(dataset))
    return [name for name in list_sequences(dataset) if name not in split]


# --------------------------------------------------------------------------
# Lazy readers
# --------------------------------------------------------------------------

def _npy_header(stream) -> tuple[tuple[int, ...], np.dtype, int]:
    """Read a ``.npy`` header from a stream; returns (shape, dtype, data offset)."""
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    else:
        assert version == (2, 0), version
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    assert not fortran, "Fortran-ordered depth exports are not supported"
    return shape, dtype, stream.tell()


def _open_depth_stream(path: Path):
    """Open a depth container as a seekable stream over its raw ``.npy`` bytes."""
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    if path.suffix == ".npz":
        archive = zipfile.ZipFile(path)
        names = archive.namelist()
        assert len(names) == 1, names
        return archive.open(names[0])
    return open(path, "rb")


def _read_depth_frames(path: Path, frames: np.ndarray) -> np.ndarray:
    """Read the given frames of a depth container without materializing it.

    A Harmony4D depth volume is 601 x 1408 x 1408 float32 -- 4.7 GiB
    decompressed. Frames are sliced out of the stream instead, which keeps the
    notebook's depth panels affordable on any of the seven data sources.
    """
    frames = np.atleast_1d(np.asarray(frames, dtype=np.int64))
    order = np.argsort(frames)  # gzip/zip streams only seek forward cheaply
    with _open_depth_stream(path) as stream:
        shape, dtype, offset = _npy_header(stream)
        assert len(shape) == 3, shape
        assert np.all(frames >= 0) and np.all(frames < shape[0])
        frame_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        out = np.empty((len(frames), *shape[1:]), dtype=dtype)
        for slot in order:
            stream.seek(offset + int(frames[slot]) * frame_bytes)
            buffer = stream.read(frame_bytes)
            assert len(buffer) == frame_bytes
            out[slot] = np.frombuffer(buffer, dtype=dtype).reshape(shape[1:])
    return out


def depth_shape(path: Path) -> tuple[int, ...]:
    """Return a depth container's ``(T, H, W)`` without decompressing it."""
    with _open_depth_stream(path) as stream:
        shape, _, _ = _npy_header(stream)
    return shape


def decode_jpeg(raw) -> np.ndarray:
    """Decode one ``images_jpeg_bytes.npy`` element to RGB uint8."""
    blob = raw.tobytes() if isinstance(raw, np.ndarray) else bytes(raw)
    with io.BytesIO(blob) as buffer:
        # np.array, not np.asarray: the decoded buffer must stay writable for
        # the cv2 drawing calls further down.
        return np.array(Image.open(buffer).convert("RGB"))


@dataclass(frozen=True)
class RawView:
    """One packaged view directory, read lazily."""

    view_id: int
    path: Path

    @functools.cached_property
    def _jpeg_bytes(self) -> np.ndarray:
        return np.load(self.path / "images_jpeg_bytes.npy", allow_pickle=True)

    @functools.cached_property
    def intrinsics(self) -> np.ndarray:
        """Return ``(fx, fy, cx, cy)`` as float32."""
        return np.load(self.path / "intrinsics.npy").astype(np.float32)

    @functools.cached_property
    def extrinsics_w2c(self) -> np.ndarray:
        """Return per-frame world-to-camera transforms, ``(T, 4, 4)`` float32."""
        return np.load(self.path / "extrinsics_w2c.npy").astype(np.float32)

    @functools.cached_property
    def visibility(self) -> np.ndarray:
        """Return per-frame, per-track visibility in this view, ``(T, N)`` bool."""
        return np.load(self.path / "visibility.npy")

    @functools.cached_property
    def image_hw(self) -> tuple[int, int]:
        """Return the native decoded frame size."""
        return tuple(int(v) for v in self.image(0).shape[:2])

    @property
    def num_frames(self) -> int:
        """Return the number of frames stored for this view."""
        return int(len(self._jpeg_bytes))

    def image(self, frame: int) -> np.ndarray:
        """Decode one RGB frame."""
        return decode_jpeg(self._jpeg_bytes[int(frame)])

    @property
    def depth_path(self) -> Path | None:
        """Return this view's depth container, whichever of the three forms it takes."""
        return next(
            (self.path / name for name in DEPTH_FILENAMES if (self.path / name).exists()),
            None,
        )

    @property
    def has_depth(self) -> bool:
        """Return whether this view ships ground-truth depth."""
        return self.depth_path is not None

    @property
    def has_foreground_mask(self) -> bool:
        """Return whether this view ships a foreground mask."""
        return (self.path / "foreground_mask.npy").exists()

    def depth(self, frame: int) -> np.ndarray | None:
        """Read one depth frame, or ``None`` when this view has no depth."""
        path = self.depth_path
        if path is None:
            return None
        return _read_depth_frames(path, np.array([frame]))[0].astype(np.float32)

    def foreground_mask(self, frame: int) -> np.ndarray | None:
        """Read one foreground-mask frame, or ``None`` when absent."""
        path = self.path / "foreground_mask.npy"
        if not path.exists():
            return None
        return np.asarray(np.load(path, mmap_mode="r")[int(frame)])

    @functools.cached_property
    def camera_centers(self) -> np.ndarray:
        """Return per-frame camera centers in world space, ``(T, 3)``."""
        return camera_centers(self.extrinsics_w2c)

    @property
    def camera_motion_m(self) -> float:
        """Return how far this camera travels from its first pose, in metres."""
        centers = self.camera_centers
        return float(np.linalg.norm(centers - centers[0], axis=1).max())

    @property
    def is_static(self) -> bool:
        """Return whether this camera is fixed (under 1 cm of travel)."""
        return self.camera_motion_m < 0.01


@dataclass(frozen=True)
class RawSequence:
    """One packaged sequence: world tracks, queries, and its lazy views."""

    dataset: str
    sequence: str
    path: Path
    tracks_xyz: np.ndarray
    queries_xytv: np.ndarray
    views: list[RawView]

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

    @functools.cached_property
    def visibility(self) -> np.ndarray:
        """Return visibility stacked over views, ``(T, N, V)`` bool."""
        return np.stack([view.visibility for view in self.views], axis=-1)

    @property
    def query_t(self) -> np.ndarray:
        """Return each track's query frame, ``(N,)`` int."""
        return np.rint(self.queries_xytv[:, 2]).astype(np.int64)

    @property
    def query_v(self) -> np.ndarray:
        """Return each track's query view, ``(N,)`` int."""
        return np.rint(self.queries_xytv[:, 3]).astype(np.int64)

    @functools.cached_property
    def extras(self) -> dict[str, np.ndarray]:
        """Return the per-data-source sidecar arrays this sequence ships."""
        names = ("multiview_confirmed", "static_track_index", "world_origin_offset")
        found = {}
        for name in names:
            path = self.path / f"{name}.npy"
            if path.exists():
                found[name] = np.load(path)
        return found

    @functools.cached_property
    def metadata(self) -> dict:
        """Return the export metadata json this sequence ships, if any."""
        for name in ("metadata.json", "tracking_manifest.json"):
            path = self.path / name
            if path.exists():
                with open(path) as stream:
                    return json.load(stream)
        return {}

    def project(self, view: int) -> tuple[np.ndarray, np.ndarray]:
        """Project the world tracks into one view; returns ``(T, N, 2)`` xy and ``(T, N)`` z."""
        view_data = self.views[view]
        return project_tracks(
            self.tracks_xyz, view_data.intrinsics, view_data.extrinsics_w2c)

    def in_frame(self, view: int) -> np.ndarray:
        """Return whether each projection lands inside this view's raster, ``(T, N)``."""
        xy, z = self.project(view)
        height, width = self.views[view].image_hw
        return (
            np.isfinite(xy).all(axis=-1) & np.isfinite(z) & (z > 0.0)
            & (xy[..., 0] >= -0.5) & (xy[..., 0] < width - 0.5)
            & (xy[..., 1] >= -0.5) & (xy[..., 1] < height - 0.5)
        )


@functools.lru_cache(maxsize=8)
def load_raw(dataset: str, sequence: str) -> RawSequence:
    """Open one packaged sequence lazily; nothing but tracks and queries is read."""
    path = DATASET_ROOT / dataset / sequence
    assert path.is_dir(), f"no such sequence: {path}"
    view_dirs = sorted(
        (p for p in path.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    assert [p.name for p in view_dirs] == [str(i) for i in range(len(view_dirs))]
    return RawSequence(
        dataset=dataset,
        sequence=sequence,
        path=path,
        # EgoExo4D ships float64 tracks and queries; the benchmark is float32.
        tracks_xyz=np.load(path / "tracks_xyz.npy").astype(np.float32),
        queries_xytv=np.load(path / "queries_xytv.npy").astype(np.float32),
        views=[RawView(view_id=int(p.name), path=p) for p in view_dirs],
    )


@functools.lru_cache(maxsize=2)
def load_protocol_sequence(dataset: str, sequence: str, resolution: int | None = 512):
    """Load a sequence through the benchmark loader, with its full preprocessing.

    Slow and memory-hungry (every frame of every view decodes); use it only to
    compare the raw export against what predictors are actually served.
    """
    return dataloading.load_sequence(
        DATASET_ROOT / dataset / sequence, resolution=resolution)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def project_tracks(
        tracks_xyz: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points through one view's cameras; returns ``(xy, z)``."""
    points_h = np.concatenate(
        [tracks_xyz, np.ones((*tracks_xyz.shape[:2], 1), dtype=np.float32)], axis=-1)
    points_cam = np.einsum("tij,tnj->tni", extrinsics_w2c, points_h)
    z = points_cam[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = points_cam[..., :2] / z[..., None]
    xy = xy * intrinsics[None, None, :2] + intrinsics[None, None, 2:]
    return xy.astype(np.float32), z.astype(np.float32)


def camera_centers(extrinsics_w2c: np.ndarray) -> np.ndarray:
    """Return world-space camera centers from world-to-camera transforms."""
    rotation = extrinsics_w2c[:, :3, :3]
    translation = extrinsics_w2c[:, :3, 3]
    return -np.einsum("tji,tj->ti", rotation, translation)


def unproject_depth(
        depth: np.ndarray,
        image: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
        *,
        stride: int = 8,
        max_depth_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift one depth frame to a world point cloud; returns ``(points, colors)``."""
    height, width = depth.shape
    rows, columns = np.mgrid[0:height:stride, 0:width:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0.0)
    if max_depth_m is not None:
        valid &= z <= max_depth_m
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    x = (columns - cx) / fx * z
    y = (rows - cy) / fy * z
    points_cam = np.stack([x, y, z], axis=-1)[valid]
    rotation = extrinsics_w2c[:3, :3]
    translation = extrinsics_w2c[:3, 3]
    points_world = (points_cam - translation) @ rotation
    scale_h, scale_w = image.shape[0] / height, image.shape[1] / width
    color_rows = np.clip((rows * scale_h).astype(np.int64), 0, image.shape[0] - 1)
    color_columns = np.clip((columns * scale_w).astype(np.int64), 0, image.shape[1] - 1)
    colors = image[color_rows, color_columns][valid]
    return points_world.astype(np.float32), colors


def sample_depth_at(depth: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Read the depth map at projected pixel coordinates, NaN outside the raster."""
    height, width = depth.shape
    columns = np.floor(xy[..., 0] + 0.5)
    rows = np.floor(xy[..., 1] + 0.5)
    inside = (
        np.isfinite(columns) & np.isfinite(rows)
        & (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    )
    out = np.full(xy.shape[:-1], np.nan, dtype=np.float32)
    out[inside] = depth[rows[inside].astype(np.int64), columns[inside].astype(np.int64)]
    return out


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def covisibility_matrix(visibility: np.ndarray) -> np.ndarray:
    """Return the ``(V, V)`` fraction of observations visible in both views.

    Diagonal entries are each view's own visibility rate; off-diagonal entry
    ``(i, j)`` is the fraction of frame/track pairs visible in view ``i`` and
    view ``j`` at once -- how much multi-view signal the rig actually carries.
    """
    flat = visibility.reshape(-1, visibility.shape[-1]).astype(np.float32)
    return (flat.T @ flat) / flat.shape[0]


def views_per_observation(visibility: np.ndarray) -> np.ndarray:
    """Return how many views see each frame/track observation, ``(T, N)``."""
    return visibility.sum(axis=-1)


def views_per_track(visibility: np.ndarray) -> np.ndarray:
    """Return how many views ever see each track, ``(N,)``."""
    return visibility.any(axis=0).sum(axis=-1)


def track_motion(tracks_xyz: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-track world-space displacement and path length, in metres."""
    steps = np.linalg.norm(np.diff(tracks_xyz, axis=0), axis=-1)
    return {
        "displacement_m": np.linalg.norm(tracks_xyz[-1] - tracks_xyz[0], axis=-1),
        "path_length_m": steps.sum(axis=0),
        "max_step_m": steps.max(axis=0),
    }


def static_track_mask(tracks_xyz: np.ndarray, threshold_m: float = 0.02) -> np.ndarray:
    """Return which tracks never move in world space, ``(N,)`` bool."""
    return track_motion(tracks_xyz)["path_length_m"] < threshold_m


def sequence_summary(dataset: str, sequence: str) -> dict:
    """Summarize one sequence without decoding more than one frame per view."""
    raw = load_raw(dataset, sequence)
    visibility = raw.visibility
    motion = track_motion(raw.tracks_xyz)
    depth_paths = [view.depth_path for view in raw.views]
    return {
        "dataset": dataset,
        "sequence": sequence,
        "frames": raw.num_frames,
        "tracks": raw.num_tracks,
        "views": raw.num_views,
        "image_hw": [view.image_hw for view in raw.views],
        "static_views": sum(view.is_static for view in raw.views),
        "camera_motion_m": [round(view.camera_motion_m, 2) for view in raw.views],
        "visible_rate": float(visibility.mean()),
        "covisible_2plus": float((views_per_observation(visibility) >= 2).mean()),
        "views_per_track": float(views_per_track(visibility).mean()),
        "all_view_tracks": float((views_per_track(visibility) == raw.num_views).mean()),
        "static_tracks": float(static_track_mask(raw.tracks_xyz).mean()),
        "median_path_m": float(np.median(motion["path_length_m"])),
        "depth": next((p.name for p in depth_paths if p is not None), None),
        "views_with_depth": sum(p is not None for p in depth_paths),
        "views_with_mask": sum(view.has_foreground_mask for view in raw.views),
        "extras": sorted(raw.extras),
    }


def dataset_overview(
        datasets: list[str] | None = None,
        *,
        max_sequences: int | None = 3,
) -> list[dict]:
    """Summarize the eval-split sequences of each data source.

    ``max_sequences`` caps how many sequences per source are opened; ``None``
    walks the whole split (a few minutes on PACE and DROID).
    """
    rows = []
    for dataset in (datasets or list_datasets()):
        names = [name for name in eval_sequences(dataset)
                 if (DATASET_ROOT / dataset / name).is_dir()]
        for sequence in names[:max_sequences]:
            rows.append(sequence_summary(dataset, sequence))
    return rows


def depth_stats(view: RawView, *, frames: int = 4) -> dict:
    """Sample a view's depth container and report validity and range."""
    path = view.depth_path
    if path is None:
        return {"valid_fraction": np.nan, "min_m": np.nan, "max_m": np.nan}
    shape = depth_shape(path)
    sampled = np.unique(np.linspace(0, shape[0] - 1, frames).astype(np.int64))
    depth = _read_depth_frames(path, sampled).astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    return {
        "shape": tuple(int(v) for v in shape),
        "valid_fraction": float(valid.mean()),
        "min_m": float(depth[valid].min()) if valid.any() else np.nan,
        "max_m": float(depth[valid].max()) if valid.any() else np.nan,
        "non_finite_fraction": float((~np.isfinite(depth)).mean()),
    }


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def pick_tracks(
        raw: RawSequence,
        count: int = 40,
        *,
        view: int | None = None,
        frame: int | None = None,
        require_views: int = 1,
        seed: int = 72,
) -> np.ndarray:
    """Sample track ids that are actually worth drawing.

    ``view``/``frame`` restrict to tracks visible there; ``require_views``
    keeps only tracks seen by at least that many cameras, which is how the
    cross-view panels get points that exist in more than one image.
    """
    visibility = raw.visibility
    eligible = views_per_track(visibility) >= require_views
    if view is not None:
        eligible &= visibility[:, :, view].any(axis=0)
        if frame is not None:
            eligible &= visibility[frame, :, view]
    elif frame is not None:
        eligible &= visibility[frame].any(axis=-1)
    candidates = np.flatnonzero(eligible)
    if len(candidates) <= count:
        return candidates
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, size=count, replace=False))


def track_colors(track_ids: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """Return one stable RGB colour per track id, ``(len(ids), 3)`` uint8."""
    track_ids = np.asarray(track_ids)
    fractions = np.linspace(0.05, 0.95, max(len(track_ids), 1))
    cmap = matplotlib.colormaps[colormap]
    return (np.array([cmap(f)[:3] for f in fractions]) * 255).astype(np.uint8)


def draw_points(
        image: np.ndarray,
        xy: np.ndarray,
        *,
        visible: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        radius: int = 4,
) -> np.ndarray:
    """Draw projected points: filled when visible, hollow when occluded."""
    canvas = np.ascontiguousarray(image.copy())
    height, width = canvas.shape[:2]
    if colors is None:
        colors = track_colors(np.arange(len(xy)))
    for index, point in enumerate(xy):
        if not np.isfinite(point).all():
            continue
        x, y = int(round(float(point[0]))), int(round(float(point[1])))
        if not (-radius <= x < width + radius and -radius <= y < height + radius):
            continue
        color = tuple(int(c) for c in colors[index % len(colors)])
        is_visible = True if visible is None else bool(visible[index])
        cv2.circle(canvas, (x, y), radius, color, -1 if is_visible else 1, cv2.LINE_AA)
        if is_visible:
            cv2.circle(canvas, (x, y), radius, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_trails(
        canvas: np.ndarray,
        trail_xy: np.ndarray,
        colors: np.ndarray,
        *,
        valid: np.ndarray | None = None,
) -> np.ndarray:
    """Draw per-track trails given ``(L, N, 2)`` positions in the current frame."""
    length = trail_xy.shape[0]
    for index in range(trail_xy.shape[1]):
        color = tuple(int(c) for c in colors[index % len(colors)])
        for step in range(1, length):
            start, end = trail_xy[step - 1, index], trail_xy[step, index]
            if not (np.isfinite(start).all() and np.isfinite(end).all()):
                continue
            if valid is not None and not (valid[step - 1, index] and valid[step, index]):
                continue
            thickness = max(1, int(round(2.0 * step / length)))
            cv2.line(canvas,
                     (int(round(float(start[0]))), int(round(float(start[1])))),
                     (int(round(float(end[0]))), int(round(float(end[1])))),
                     color, thickness, cv2.LINE_AA)
    return canvas


def label_panel(image: np.ndarray, text: str) -> np.ndarray:
    """Stamp a caption in the top-left corner of a panel."""
    canvas = np.ascontiguousarray(image)
    scale = max(0.5, canvas.shape[1] / 900.0)
    origin = (int(8 * scale), int(28 * scale))
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale,
                (0, 0, 0), int(4 * scale), cv2.LINE_AA)
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale,
                (255, 255, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)
    return canvas


def letterbox(image: np.ndarray, cell_hw: tuple[int, int],
              *, background: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Fit an image into a cell, preserving aspect ratio, padding the rest."""
    cell_h, cell_w = cell_hw
    height, width = image.shape[:2]
    scale = min(cell_w / width, cell_h / height)
    resized = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((cell_h, cell_w, 3), np.array(background, dtype=np.uint8),
                     dtype=np.uint8)
    top = (cell_h - resized.shape[0]) // 2
    left = (cell_w - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def montage(panels: list[np.ndarray], *, columns: int | None = None,
            cell_width: int = 480,
            background: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Tile panels of mixed sizes into one grid image."""
    assert panels
    columns = columns or min(len(panels), int(np.ceil(np.sqrt(len(panels)))))
    rows = int(np.ceil(len(panels) / columns))
    aspect = max(panel.shape[0] / panel.shape[1] for panel in panels)
    cell_hw = (int(cell_width * aspect), cell_width)
    cells = [letterbox(panel, cell_hw, background=background) for panel in panels]
    cells += [np.full((*cell_hw, 3), np.array(background, dtype=np.uint8), dtype=np.uint8)] \
        * (rows * columns - len(cells))
    return np.vstack([np.hstack(cells[r * columns:(r + 1) * columns]) for r in range(rows)])


def view_panel(
        raw: RawSequence,
        view: int,
        frame: int,
        track_ids: np.ndarray,
        *,
        colors: np.ndarray | None = None,
        trail_length: int = 0,
        label: bool = True,
) -> np.ndarray:
    """Render one view's frame with the ground-truth points drawn on it.

    Trails project *past* world positions through the *current* frame's
    camera, so a world-static point leaves no trail even when the camera moves.
    """
    view_data = raw.views[view]
    canvas = view_data.image(frame)
    colors = track_colors(track_ids) if colors is None else colors
    if trail_length > 1:
        start = max(0, frame - trail_length + 1)
        trail_xyz = raw.tracks_xyz[start:frame + 1, track_ids]
        extrinsics = np.repeat(view_data.extrinsics_w2c[frame][None], len(trail_xyz), axis=0)
        trail_xy, trail_z = project_tracks(trail_xyz, view_data.intrinsics, extrinsics)
        canvas = draw_trails(canvas, trail_xy, colors, valid=trail_z > 1e-3)
    xy, z = raw.project(view)
    visible = view_data.visibility[frame, track_ids] & (z[frame, track_ids] > 0)
    canvas = draw_points(canvas, xy[frame, track_ids], visible=visible, colors=colors,
                         radius=max(3, int(round(min(canvas.shape[:2]) / 160))))
    if label:
        kind = "static" if view_data.is_static else f"moving {view_data.camera_motion_m:.1f}m"
        canvas = label_panel(
            canvas,
            f"view {view} ({kind})  frame {frame}/{raw.num_frames - 1}  "
            f"vis {int(visible.sum())}/{len(track_ids)}")
    return canvas


def multiview_grid(
        raw: RawSequence,
        frame: int,
        track_ids: np.ndarray,
        *,
        trail_length: int = 0,
        cell_width: int = 480,
        columns: int | None = None,
) -> np.ndarray:
    """Render every view at one frame, with the same tracks in the same colours."""
    colors = track_colors(track_ids)
    panels = [
        view_panel(raw, view, frame, track_ids, colors=colors, trail_length=trail_length)
        for view in range(raw.num_views)
    ]
    return montage(panels, columns=columns, cell_width=cell_width)


def multiview_video_frames(
        raw: RawSequence,
        track_ids: np.ndarray,
        *,
        frames: np.ndarray | None = None,
        trail_length: int = 8,
        cell_width: int = 360,
) -> np.ndarray:
    """Render a multi-view grid per frame, ready for ``mediapy.show_video``."""
    if frames is None:
        frames = np.arange(raw.num_frames)
    return np.stack([
        multiview_grid(raw, int(frame), track_ids,
                       trail_length=trail_length, cell_width=cell_width)
        for frame in frames
    ])


def crossview_patches(
        raw: RawSequence,
        track: int,
        frame: int,
        *,
        patch: int = 96,
        out_size: int = 160,
) -> list[np.ndarray]:
    """Crop the same 3D point out of every view at one frame.

    The clearest picture of what multi-view ground truth means: one identity,
    one instant, one crop per camera, with the projected point at the centre
    of every crop that sees it.
    """
    panels = []
    for view in range(raw.num_views):
        view_data = raw.views[view]
        xy, z = raw.project(view)
        point = xy[frame, track]
        image = view_data.image(frame)
        height, width = image.shape[:2]
        half = patch // 2
        x = int(round(float(np.clip(point[0], half, width - half - 1))))
        y = int(round(float(np.clip(point[1], half, height - half - 1))))
        crop = image[y - half:y + half, x - half:x + half]
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        scale = out_size / patch
        center = (int(round((float(point[0]) - (x - half)) * scale)),
                  int(round((float(point[1]) - (y - half)) * scale)))
        visible = bool(view_data.visibility[frame, track]) and float(z[frame, track]) > 0
        color = (60, 220, 60) if visible else (220, 60, 60)
        cv2.drawMarker(crop, center, color, cv2.MARKER_CROSS, int(out_size * 0.25), 2,
                       cv2.LINE_AA)
        cv2.rectangle(crop, (0, 0), (out_size - 1, out_size - 1), color, 3)
        panels.append(label_panel(
            crop, f"v{view} {'vis' if visible else 'occl'} z={float(z[frame, track]):.2f}"))
    return panels


def colorize_depth(depth: np.ndarray, *, percentile: float = 99.0,
                   colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """Colour one depth frame over its own valid range; invalid pixels stay black."""
    valid = np.isfinite(depth) & (depth > 0.0)
    canvas = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not valid.any():
        return canvas
    low = float(np.percentile(depth[valid], 100.0 - percentile))
    high = float(np.percentile(depth[valid], percentile))
    high = high if high > low else low + 1e-3
    with np.errstate(invalid="ignore"):
        normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
    scaled = np.nan_to_num(normalized * 255.0, nan=0.0, posinf=255.0, neginf=0.0)
    colored = cv2.applyColorMap(scaled.astype(np.uint8), colormap)
    canvas[valid] = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)[valid]
    return canvas


def overlay_mask(image: np.ndarray, mask: np.ndarray, *, alpha: float = 0.45,
                 color: tuple[int, int, int] = (255, 64, 64)) -> np.ndarray:
    """Tint the masked pixels of an image."""
    canvas = image.astype(np.float32).copy()
    tint = np.array(color, dtype=np.float32)
    canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * tint
    return canvas.astype(np.uint8)


# --------------------------------------------------------------------------
# Plotly 3D
# --------------------------------------------------------------------------

def _rgb(color) -> str:
    """Format an RGB triple for plotly."""
    return f"rgb({int(color[0])},{int(color[1])},{int(color[2])})"


def _hex_colors(colors: np.ndarray) -> list[str]:
    """Vectorized ``#rrggbb`` strings for plotly, one per point."""
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    packed = (colors[:, 0].astype(np.uint32) << 16
              | colors[:, 1].astype(np.uint32) << 8 | colors[:, 2].astype(np.uint32))
    return ["#%06x" % value for value in packed]


def plot_scene_3d(
        raw: RawSequence,
        frame: int,
        track_ids: np.ndarray,
        *,
        trail_length: int = 20,
        cloud_views: list[int] | None = None,
        cloud_stride: int = 12,
        max_depth_m: float | None = None,
        max_cloud_points: int = 40_000,
        colors: np.ndarray | None = None,
        cloud_size: float = 1.5,
        point_size: float = 4.0,
        title: str | None = None,
        height: int = 700,
):
    """Show the world at one frame: depth cloud, cameras, and the 3D tracks.

    Cameras are drawn as their full trajectory plus a marker at ``frame``, so
    a rig of mixed static and moving cameras reads at a glance, and each one
    takes the same colour it has in the teaser figures and thumbnails.

    All trails go into a single NaN-separated trace and all track points into
    another: a few traces render (and serialize into the notebook) far faster
    than two per track. ``max_cloud_points`` caps what the browser has to draw.
    """
    import plotly.graph_objects as go

    figure = go.Figure()
    for view in (cloud_views if cloud_views is not None else []):
        view_data = raw.views[view]
        depth = view_data.depth(frame)
        if depth is None:
            continue
        points, point_colors = unproject_depth(
            depth, view_data.image(frame), view_data.intrinsics,
            view_data.extrinsics_w2c[frame], stride=cloud_stride, max_depth_m=max_depth_m)
        if not len(points):
            continue
        if len(points) > max_cloud_points:
            keep = np.random.default_rng(72).choice(len(points), max_cloud_points,
                                                    replace=False)
            points, point_colors = points[keep], point_colors[keep]
        figure.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
            marker=dict(size=cloud_size, color=_hex_colors(point_colors)),
            name=f"cloud view {view}", hoverinfo="skip"))

    for view, view_data in enumerate(raw.views):
        centers = view_data.camera_centers
        line_color = _rgb(view_color(view))
        figure.add_trace(go.Scatter3d(
            x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="lines",
            line=dict(width=3, color=line_color), name=f"camera {view} path",
            hoverinfo="skip"))
        figure.add_trace(go.Scatter3d(
            x=[centers[frame, 0]], y=[centers[frame, 1]], z=[centers[frame, 2]],
            mode="markers+text", marker=dict(size=5, symbol="diamond", color=line_color),
            text=[f"v{view}"], textposition="top center", name=f"camera {view}"))

    track_ids = np.asarray(track_ids)
    colors = track_colors(track_ids) if colors is None else np.asarray(colors)
    start = max(0, frame - trail_length + 1)
    trails = raw.tracks_xyz[start:frame + 1, track_ids]          # (L, N, 3)
    separator = np.full((1, len(track_ids), 3), np.nan, dtype=np.float32)
    joined = np.concatenate([trails, separator]).transpose(1, 0, 2).reshape(-1, 3)
    trail_colors = np.repeat(_hex_colors(colors), trails.shape[0] + 1)
    figure.add_trace(go.Scatter3d(
        x=joined[:, 0], y=joined[:, 1], z=joined[:, 2], mode="lines",
        line=dict(color=trail_colors.tolist(), width=4), name="trails",
        hoverinfo="skip"))
    heads = raw.tracks_xyz[frame, track_ids]
    figure.add_trace(go.Scatter3d(
        x=heads[:, 0], y=heads[:, 1], z=heads[:, 2], mode="markers",
        marker=dict(color=_hex_colors(colors), size=point_size),
        text=[f"track {int(track)}" for track in track_ids],
        hoverinfo="text", name="tracks"))

    figure.update_layout(
        height=height, margin=dict(l=0, r=0, t=30, b=0),
        title=title if title is not None else f"{raw.dataset}/{raw.sequence} — frame {frame}",
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"))
    return figure


# --------------------------------------------------------------------------
# Rerun
# --------------------------------------------------------------------------

def intrinsics_matrix(intrinsics: np.ndarray) -> np.ndarray:
    """Return the 3x3 pinhole matrix for ``(fx, fy, cx, cy)``."""
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def log_to_rerun(
        raw: RawSequence,
        track_ids: np.ndarray,
        *,
        frames: np.ndarray | None = None,
        trail_length: int = 12,
        cloud_views: list[int] | None = None,
        cloud_stride: int = 12,
        max_depth_m: float | None = None,
) -> None:
    """Log cameras, images, depth clouds, and 3D tracks on a rerun timeline.

    Call ``rr.init(...)`` before and ``rr.notebook_show()`` after. Logging is
    per frame and decodes images, so keep ``frames`` short.
    """
    import rerun as rr

    if frames is None:
        frames = np.arange(0, raw.num_frames, max(1, raw.num_frames // 30))
    colors = track_colors(track_ids)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
    for frame in np.asarray(frames, dtype=np.int64):
        rr.set_time("frame", sequence=int(frame))
        for view, view_data in enumerate(raw.views):
            extrinsics = view_data.extrinsics_w2c[frame]
            rotation = extrinsics[:3, :3]
            center = -rotation.T @ extrinsics[:3, 3]
            image = view_data.image(int(frame))
            rr.log(f"world/camera_{view}",
                   rr.Transform3D(translation=center, mat3x3=rotation.T))
            rr.log(f"world/camera_{view}/image",
                   rr.Pinhole(image_from_camera=intrinsics_matrix(view_data.intrinsics),
                              resolution=[image.shape[1], image.shape[0]]))
            rr.log(f"world/camera_{view}/image", rr.Image(image).compress(jpeg_quality=80))
            if cloud_views is not None and view in cloud_views:
                depth = view_data.depth(int(frame))
                if depth is not None:
                    points, point_colors = unproject_depth(
                        depth, image, view_data.intrinsics, extrinsics,
                        stride=cloud_stride, max_depth_m=max_depth_m)
                    rr.log(f"world/scene/view_{view}",
                           rr.Points3D(points, colors=point_colors, radii=0.01))
        positions = raw.tracks_xyz[frame, track_ids]
        rr.log("world/tracks", rr.Points3D(positions, colors=colors, radii=0.02))
        start = max(0, int(frame) - trail_length + 1)
        trails = raw.tracks_xyz[start:frame + 1, track_ids].transpose(1, 0, 2)
        rr.log("world/trails", rr.LineStrips3D(trails, colors=colors, radii=0.005))


# --------------------------------------------------------------------------
# Paper teaser rendering
# --------------------------------------------------------------------------

# One colour per view, for frustums and the matching thumbnail borders.
VIEW_COLORS = np.array([
    [150, 40, 200], [235, 120, 20], [40, 180, 70], [30, 120, 230],
    [220, 40, 110], [20, 180, 190], [180, 160, 20], [120, 90, 220],
], dtype=np.uint8)


def view_color(view: int) -> np.ndarray:
    """Return the stable colour assigned to one view."""
    return VIEW_COLORS[view % len(VIEW_COLORS)]


def track_rainbow_colors(tracks_xyz: np.ndarray, *, robust: bool = True) -> np.ndarray:
    """The house rainbow: ``gist_rainbow`` along the first principal axis.

    Same construction as ``scripts/build_gt_teaser_rrd.py``, so a notebook
    figure and the RRD previews colour the same scene the same way. ``robust``
    normalizes over the 2nd-98th percentile instead of the full range, so a
    couple of far-flung tracks cannot squeeze everything else into one hue.
    """
    final = tracks_xyz[-1].astype(np.float64)
    centred = final - final.mean(axis=0, keepdims=True)
    _, _, basis = np.linalg.svd(centred, full_matrices=False)
    values = centred @ basis[0]
    low, high = ((np.percentile(values, 2.0), np.percentile(values, 98.0)) if robust
                 else (values.min(), values.max()))
    values = np.clip((values - low) / (high - low + 1e-8), 0.0, 1.0)
    return (matplotlib.colormaps["gist_rainbow"](values)[:, :3] * 255.0).astype(np.uint8)


def farthest_point_tracks(
        raw: RawSequence,
        count: int,
        *,
        frame: int | None = None,
        min_motion_m: float | None = None,
        seed: int = 72,
) -> np.ndarray:
    """Pick tracks spread over the scene instead of piled where labels are dense.

    Farthest-point sampling on the positions at ``frame``; ``min_motion_m``
    keeps only tracks that travel at least that far, which is how the dynamic
    teaser variants drop the static background.
    """
    frame = raw.num_frames // 2 if frame is None else frame
    eligible = raw.visibility[frame].any(axis=-1)
    if min_motion_m is not None:
        eligible &= track_motion(raw.tracks_xyz)["path_length_m"] >= min_motion_m
    index = np.flatnonzero(eligible)
    assert index.size, "no track is visible in any view at this frame"
    if index.size <= count:
        return index
    points = raw.tracks_xyz[frame, index].astype(np.float64)
    start = int(np.random.default_rng(seed).integers(len(points)))
    picked = [start]
    distance = np.linalg.norm(points - points[start], axis=-1)
    for _ in range(count - 1):
        nxt = int(np.argmax(distance))
        picked.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(points - points[nxt], axis=-1))
    return index[np.sort(np.array(picked))]


def world_up(raw: RawSequence) -> np.ndarray:
    """Estimate the world up axis from the rig's cameras.

    Camera y points down in this convention, so ``-y`` averaged over the views
    is up, whatever axis convention the source dataset was exported in.
    """
    up = -np.mean([view.extrinsics_w2c[0][1, :3] for view in raw.views], axis=0)
    norm = np.linalg.norm(up)
    return (up / norm).astype(np.float64) if norm > 1e-6 else np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class VirtualCamera:
    """A look-at camera used to render the teaser."""

    extrinsics_w2c: np.ndarray
    intrinsics: np.ndarray
    size_hw: tuple[int, int]

    def project(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points; returns ``(xy, z)``."""
        xy, z = project_tracks(
            np.asarray(points_world, dtype=np.float32)[None],
            self.intrinsics, self.extrinsics_w2c[None])
        return xy[0], z[0]


def look_at_camera(
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray,
        *,
        size_hw: tuple[int, int],
        fov_deg: float = 45.0,
) -> VirtualCamera:
    """Build a right-down-forward camera looking from ``eye`` at ``target``."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, dtype=np.float64)
    if abs(float(forward @ up)) > 0.999:  # degenerate: looking straight up the axis
        up = np.roll(up, 1)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])          # world -> camera
    extrinsics = np.eye(4, dtype=np.float32)
    extrinsics[:3, :3] = rotation
    extrinsics[:3, 3] = -rotation @ np.asarray(eye, dtype=np.float64)
    height, width = size_hw
    focal = (width / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    intrinsics = np.array([focal, focal, width / 2.0 - 0.5, height / 2.0 - 0.5],
                          dtype=np.float32)
    return VirtualCamera(extrinsics, intrinsics, (int(height), int(width)))


def orbit_camera(
        raw: RawSequence,
        frame: int,
        *,
        size_hw: tuple[int, int],
        content: np.ndarray,
        azimuth_deg: float = 0.0,
        elevation_deg: float = 15.0,
        distance_scale: float = 1.0,
        fov_deg: float = 45.0,
        target: np.ndarray | None = None,
) -> VirtualCamera:
    """Orbit the scene starting from the direction the rig itself looks from.

    ``azimuth_deg = elevation_deg = 0`` sits on the average camera side of the
    scene, so every data source gets a sane default viewpoint; the knobs then
    swing around that. ``distance_scale`` zooms (smaller is closer).
    """
    content = np.asarray(content, dtype=np.float64).reshape(-1, 3)
    center = np.median(content, axis=0) if target is None else np.asarray(target, float)
    radius = float(np.percentile(np.linalg.norm(content - center, axis=-1), 92)) + 1e-6

    up = world_up(raw)
    centers = np.stack([view.camera_centers[frame] for view in raw.views]).astype(np.float64)
    direction = centers.mean(axis=0) - center
    direction -= up * float(direction @ up)              # keep the orbit horizontal
    if np.linalg.norm(direction) < 1e-6:
        direction = np.cross(up, np.roll(up, 1))
    direction /= np.linalg.norm(direction)

    angle = np.deg2rad(azimuth_deg)
    # Rodrigues rotation of the horizontal direction about the up axis.
    direction = (direction * np.cos(angle)
                 + np.cross(up, direction) * np.sin(angle)
                 + up * float(up @ direction) * (1.0 - np.cos(angle)))
    elevation = np.deg2rad(elevation_deg)
    direction = direction * np.cos(elevation) + up * np.sin(elevation)
    direction /= np.linalg.norm(direction)

    distance = radius / np.tan(np.deg2rad(fov_deg) / 2.0) * 1.15 * distance_scale
    return look_at_camera(center + direction * distance, center, up,
                          size_hw=size_hw, fov_deg=fov_deg)


def _splat_points(
        canvas: np.ndarray,
        zbuffer: np.ndarray,
        xy: np.ndarray,
        z: np.ndarray,
        colors: np.ndarray,
        radius: np.ndarray,
) -> None:
    """Z-buffered splat of a point cloud into an RGB canvas.

    ``radius`` is per point, so a surface close to the virtual camera fills in
    solid while distant surface stays fine -- the difference between a render
    that reads as geometry and one that reads as loose dots.
    """
    height, width = canvas.shape[:2]
    radius = np.broadcast_to(np.asarray(radius, dtype=np.int64), z.shape)
    margin = int(radius.max()) if len(radius) else 0
    inside = (
        np.isfinite(xy).all(axis=-1) & np.isfinite(z) & (z > 1e-3)
        & (xy[:, 0] > -margin) & (xy[:, 0] < width + margin)
        & (xy[:, 1] > -margin) & (xy[:, 1] < height + margin)
    )
    xy, z, colors, radius = xy[inside], z[inside], colors[inside], radius[inside]
    if not len(z):
        return
    order = np.argsort(-z)                      # painter's order: far first
    xy, z, colors, radius = xy[order], z[order], colors[order], radius[order]
    columns = np.rint(xy[:, 0]).astype(np.int64)
    rows = np.rint(xy[:, 1]).astype(np.int64)
    flat_canvas = canvas.reshape(-1, 3)
    flat_z = zbuffer.reshape(-1)
    for size in np.unique(radius):
        bucket = radius == size
        bucket_columns, bucket_rows = columns[bucket], rows[bucket]
        bucket_z, bucket_colors = z[bucket], colors[bucket]
        for offset_y in range(-int(size), int(size) + 1):
            for offset_x in range(-int(size), int(size) + 1):
                if offset_x ** 2 + offset_y ** 2 > size ** 2:
                    continue
                x = bucket_columns + offset_x
                y = bucket_rows + offset_y
                valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                index = y[valid] * width + x[valid]
                depth = bucket_z[valid]
                nearer = depth < flat_z[index]
                flat_canvas[index[nearer]] = bucket_colors[valid][nearer]
                flat_z[index[nearer]] = depth[nearer]


def _draw_frustum(
        canvas: np.ndarray,
        camera: VirtualCamera,
        view_data: RawView,
        frame: int,
        color: np.ndarray,
        *,
        scale: float,
        thickness: int,
) -> None:
    """Draw one view's camera frustum as a wireframe pyramid."""
    height, width = view_data.image_hw
    fx, fy, cx, cy = [float(v) for v in view_data.intrinsics]
    corners_pixel = np.array([[-0.5, -0.5], [width - 0.5, -0.5],
                              [width - 0.5, height - 0.5], [-0.5, height - 0.5]])
    rays = np.stack([(corners_pixel[:, 0] - cx) / fx,
                     (corners_pixel[:, 1] - cy) / fy,
                     np.ones(4)], axis=-1)
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True) * scale
    extrinsics = view_data.extrinsics_w2c[frame]
    rotation, translation = extrinsics[:3, :3], extrinsics[:3, 3]
    center = -rotation.T @ translation
    corners_world = (rays - translation) @ rotation
    xy, z = camera.project(np.concatenate([center[None], corners_world]))
    if not np.all(z > 1e-3):
        return
    points = [(int(round(float(p[0])), ), int(round(float(p[1])))) for p in xy]
    line_color = tuple(int(c) for c in color)
    for corner in range(1, 5):
        cv2.line(canvas, points[0], points[corner], line_color, thickness, cv2.LINE_AA)
        cv2.line(canvas, points[corner], points[1 + corner % 4], line_color,
                 thickness, cv2.LINE_AA)


def _autocrop(image: np.ndarray, background: tuple[int, int, int],
              *, margin: int = 12, tolerance: int = 8,
              min_fraction: float = 0.004) -> np.ndarray:
    """Trim the background border a fitted render leaves on one axis.

    Rows and columns count as content only once they carry more than
    ``min_fraction`` of filled pixels, so a handful of stray far points does
    not hold the whole crop open.
    """
    difference = np.abs(image.astype(np.int16) - np.array(background, dtype=np.int16))
    content = np.any(difference > tolerance, axis=-1)
    if not content.any():
        return image
    rows = np.flatnonzero(content.mean(axis=1) > min_fraction)
    columns = np.flatnonzero(content.mean(axis=0) > min_fraction)
    if not len(rows) or not len(columns):
        rows, columns = np.flatnonzero(content.any(axis=1)), np.flatnonzero(content.any(axis=0))
    top = max(0, int(rows[0]) - margin)
    bottom = min(image.shape[0], int(rows[-1]) + 1 + margin)
    left = max(0, int(columns[0]) - margin)
    right = min(image.shape[1], int(columns[-1]) + 1 + margin)
    return image[top:bottom, left:right]


def _fit_camera_to_content(
        camera: VirtualCamera,
        content: np.ndarray,
        *,
        margin: float = 1.06,
        percentile: float = 1.5,
) -> VirtualCamera:
    """Rescale a camera's intrinsics so the content fills the frame.

    Framing by intrinsics rather than by moving the eye keeps the viewpoint
    (and therefore the perspective) the user asked for, and avoids the wide
    white borders an orbit distance heuristic leaves behind. The bounds are
    taken at ``percentile``/``100 - percentile`` of the projected coordinates,
    so a few tracks stranded at the far end of the room get cropped instead of
    shrinking everything else to nothing.
    """
    xy, z = camera.project(content)
    usable = np.isfinite(xy).all(axis=-1) & (z > 1e-3)
    if usable.sum() < 2:
        return camera
    xy = xy[usable]
    low = np.percentile(xy, percentile, axis=0)
    high = np.percentile(xy, 100.0 - percentile, axis=0)
    height, width = camera.size_hw
    span = np.maximum(high - low, 1e-3)
    scale = float(min(width / (span[0] * margin), height / (span[1] * margin)))
    center = (low + high) / 2.0
    fx, fy, cx, cy = [float(value) for value in camera.intrinsics]
    intrinsics = np.array([
        fx * scale, fy * scale,
        (cx - center[0]) * scale + width / 2.0 - 0.5,
        (cy - center[1]) * scale + height / 2.0 - 0.5,
    ], dtype=np.float32)
    return VirtualCamera(camera.extrinsics_w2c, intrinsics, camera.size_hw)


def render_teaser_3d(
        raw: RawSequence,
        frame: int,
        *,
        track_ids: np.ndarray | None = None,
        num_tracks: int = 160,
        min_motion_m: float | None = None,
        trail_length: int = 24,
        cloud_views: list[int] | None = None,
        cloud_stride: int = 3,
        max_cloud_points: int = 900_000,
        max_depth_m: float | None = None,
        accumulate_cloud: int = 1,
        clip_radius_scale: float | None = 2.5,
        size_hw: tuple[int, int] = (900, 1400),
        supersample: int = 2,
        background: tuple[int, int, int] = (255, 255, 255),
        azimuth_deg: float = 0.0,
        elevation_deg: float = 15.0,
        distance_scale: float = 1.0,
        fov_deg: float = 45.0,
        target: np.ndarray | None = None,
        fit_margin: float = 1.06,
        zoom: float = 1.0,
        point_scale: float = 1.2,
        max_point_radius: int = 5,
        track_radius: int = 5,
        trail_thickness: int = 2,
        frustum_scale: float | None = None,
        frustum_screen_fraction: float = 0.09,
        frustum_thickness: int = 3,
        draw_frustums: bool = True,
        frame_cameras: bool = False,
        occlusion_test: bool = True,
        autocrop: bool = True,
        return_parts: bool = False,
):
    """Render the paper-teaser 3D panel: RGB cloud, frustums, rainbow tracks.

    A small painter's-algorithm renderer rather than a screenshot of a viewer,
    so the figure is reproducible from the notebook and every knob (viewpoint,
    zoom, cloud density, trail length) is a keyword. Returns the RGB image, or
    ``(image, camera, track_ids, colors)`` with ``return_parts``.

    ``frame_cameras`` decides whether the rig has to fit in shot. Off by
    default: the frame is given to the scene, and frustums that happen to sit
    near it still show. Turn it on for a tabletop rig whose cameras belong in
    the figure -- on a ring of cameras around a room it shrinks the subject to
    nothing.

    ``zoom`` tightens the fitted frame (2.0 shows half the width, cropping
    whatever falls outside); ``point_scale`` fattens the cloud splats, which a
    sparse LiDAR or ego-depth cloud needs to read as surface at all.

    Sizing notes: ``cloud_stride`` trades density for time (3 is a good paper
    setting, 6-8 for quick looks), ``clip_radius_scale`` drops surface far from
    the tracked action so the frame is not wasted on distant walls, and
    ``accumulate_cloud`` merges a few past frames for a fuller scene.
    """
    height, width = size_hw
    render_hw = (height * supersample, width * supersample)
    if track_ids is None:
        track_ids = farthest_point_tracks(raw, num_tracks, frame=frame,
                                          min_motion_m=min_motion_m)
    track_ids = np.asarray(track_ids)
    colors = track_rainbow_colors(raw.tracks_xyz[:, track_ids])
    if cloud_views is None:
        cloud_views = [v for v in range(raw.num_views) if raw.views[v].has_depth]

    visible_tracks = raw.tracks_xyz[frame, track_ids]
    track_center = np.median(visible_tracks, axis=0)
    track_span = float(np.percentile(
        np.linalg.norm(visible_tracks - track_center, axis=-1), 92)) + 1e-6

    cloud_points, cloud_colors, cloud_footprint = [], [], []
    cloud_frames = np.unique(np.clip(
        frame - np.arange(accumulate_cloud) * max(1, trail_length // 2),
        0, raw.num_frames - 1))
    for view in cloud_views:
        view_data = raw.views[view]
        focal = float(np.mean(view_data.intrinsics[:2]))
        for cloud_frame in cloud_frames:
            depth = view_data.depth(int(cloud_frame))
            if depth is None:
                continue
            points, point_colors = unproject_depth(
                depth, view_data.image(int(cloud_frame)), view_data.intrinsics,
                view_data.extrinsics_w2c[int(cloud_frame)],
                stride=cloud_stride, max_depth_m=max_depth_m)
            if not len(points):
                continue
            # World size of one (strided) depth pixel at this point's range:
            # the splat footprint that makes a surface render as a surface.
            source_range = np.linalg.norm(
                points - view_data.camera_centers[int(cloud_frame)], axis=-1)
            cloud_points.append(points)
            cloud_colors.append(point_colors)
            cloud_footprint.append(source_range * cloud_stride / focal)
    if cloud_points:
        cloud_points = np.concatenate(cloud_points)
        cloud_colors = np.concatenate(cloud_colors)
        cloud_footprint = np.concatenate(cloud_footprint)
        if clip_radius_scale is not None:
            near = (np.linalg.norm(cloud_points - track_center, axis=-1)
                    <= track_span * clip_radius_scale)
            cloud_points = cloud_points[near]
            cloud_colors = cloud_colors[near]
            cloud_footprint = cloud_footprint[near]
        if len(cloud_points) > max_cloud_points:
            keep = np.random.default_rng(72).choice(
                len(cloud_points), max_cloud_points, replace=False)
            cloud_points = cloud_points[keep]
            cloud_colors = cloud_colors[keep]
            cloud_footprint = cloud_footprint[keep]
    else:
        cloud_points = np.zeros((0, 3), dtype=np.float32)
        cloud_colors = np.zeros((0, 3), dtype=np.uint8)
        cloud_footprint = np.zeros((0,), dtype=np.float32)

    content = (np.concatenate([visible_tracks, cloud_points])
               if len(cloud_points) else visible_tracks)
    camera = orbit_camera(raw, frame, size_hw=render_hw, content=content,
                          azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
                          distance_scale=distance_scale, fov_deg=fov_deg, target=target)

    if frustum_scale is None:
        # Proportional to how far the rig stands from the action, so a close
        # tabletop rig and a ring of cameras around a room both look right.
        stand_off = float(np.median(np.linalg.norm(
            np.stack([view.camera_centers[frame] for view in raw.views]) - track_center,
            axis=-1)))
        frustum_scale = max(0.13 * stand_off, track_span * 0.12, 1e-3)
    frustum_apex = np.stack([view.camera_centers[frame] for view in raw.views])
    # Frame on the action: tracks and surface near them, not on whatever stray
    # point happens to sit at the far end of the room.
    near_tracks = (np.linalg.norm(visible_tracks - track_center, axis=-1)
                   <= track_span * (clip_radius_scale or 3.0))
    frame_content = [visible_tracks[near_tracks] if near_tracks.any() else visible_tracks]
    if len(cloud_points):
        frame_content.append(cloud_points[::max(1, len(cloud_points) // 20000)])
    if draw_frustums and frame_cameras:
        frame_content.append(frustum_apex)
    camera = _fit_camera_to_content(camera, np.concatenate(frame_content),
                                    margin=fit_margin / max(zoom, 1e-3))

    canvas = np.full((*render_hw, 3), np.array(background, dtype=np.uint8), dtype=np.uint8)
    zbuffer = np.full(render_hw, np.inf, dtype=np.float32)
    if len(cloud_points):
        xy, z = camera.project(cloud_points)
        with np.errstate(invalid="ignore", divide="ignore"):
            screen_radius = (0.5 * cloud_footprint * float(camera.intrinsics[0])
                             / np.maximum(z, 1e-3) * point_scale)
        screen_radius = np.clip(np.nan_to_num(np.rint(screen_radius), nan=1.0),
                                1, max_point_radius * supersample)
        _splat_points(canvas, zbuffer, xy, z, cloud_colors, screen_radius)

    if draw_frustums:
        for view in range(raw.num_views):
            # Size each frustum against the frame it is drawn in, clamped to
            # the world-space heuristic: a camera 30 cm from the subject and
            # one across the room both end up legible instead of filling or
            # vanishing from the figure.
            _, camera_z = camera.project(raw.views[view].camera_centers[frame][None])
            screen_scale = float(frustum_screen_fraction * render_hw[1] * camera_z[0]
                                 / float(camera.intrinsics[0]))
            scale = float(np.clip(screen_scale, 0.5 * frustum_scale, 2.0 * frustum_scale))
            _draw_frustum(canvas, camera, raw.views[view], frame, view_color(view),
                          scale=scale, thickness=frustum_thickness * supersample)

    start = max(0, frame - trail_length + 1)
    trails = raw.tracks_xyz[start:frame + 1, track_ids]
    trail_xy, trail_z = camera.project(trails.reshape(-1, 3))
    trail_xy = trail_xy.reshape(*trails.shape[:2], 2)
    trail_z = trail_z.reshape(trails.shape[:2])
    for slot in range(len(track_ids)):
        color = tuple(int(c) for c in colors[slot])
        for step in range(1, trail_xy.shape[0]):
            if not (trail_z[step - 1, slot] > 1e-3 and trail_z[step, slot] > 1e-3):
                continue
            thickness = max(1, int(round(trail_thickness * supersample * step
                                         / trail_xy.shape[0])))
            cv2.line(canvas,
                     (int(round(float(trail_xy[step - 1, slot, 0]))),
                      int(round(float(trail_xy[step - 1, slot, 1])))),
                     (int(round(float(trail_xy[step, slot, 0]))),
                      int(round(float(trail_xy[step, slot, 1])))),
                     color, thickness, cv2.LINE_AA)

    point_xy, point_z = camera.project(visible_tracks)
    radius = max(2, track_radius * supersample // 2)
    for slot in range(len(track_ids)):
        if not (np.isfinite(point_xy[slot]).all() and point_z[slot] > 1e-3):
            continue
        x, y = int(round(float(point_xy[slot, 0]))), int(round(float(point_xy[slot, 1])))
        if not (0 <= x < render_hw[1] and 0 <= y < render_hw[0]):
            continue
        if occlusion_test and point_z[slot] > zbuffer[y, x] * 1.02:
            continue
        cv2.circle(canvas, (x, y), radius + supersample, (35, 35, 35), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), radius, tuple(int(c) for c in colors[slot]), -1,
                   cv2.LINE_AA)

    image = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    if autocrop:
        image = _autocrop(image, background)
    if return_parts:
        return image, camera, track_ids, colors
    return image


def thumbnail_strip(
        raw: RawSequence,
        frame: int,
        *,
        views: list[int] | None = None,
        track_ids: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        height: int = 210,
        border: int = 5,
        gap: int = 10,
        background: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Build the row of per-view RGB thumbnails, framed in each view's colour.

    Passing ``track_ids``/``colors`` from ``render_teaser_3d`` draws the same
    points in 2D that the 3D panel shows, so the reader can match them up.
    """
    views = list(range(raw.num_views)) if views is None else views
    panels = []
    for view in views:
        view_data = raw.views[view]
        image = view_data.image(frame)
        if track_ids is not None:
            xy, z = raw.project(view)
            visible = view_data.visibility[frame, track_ids] & (z[frame, track_ids] > 0)
            image = draw_points(image, xy[frame, track_ids], visible=visible,
                                colors=colors,
                                radius=max(2, int(round(min(image.shape[:2]) / 150))))
        scale = height / image.shape[0]
        image = cv2.resize(image, (max(1, int(round(image.shape[1] * scale))), height),
                           interpolation=cv2.INTER_AREA)
        panels.append(cv2.copyMakeBorder(
            image, border, border, border, border, cv2.BORDER_CONSTANT,
            value=[int(c) for c in view_color(view)]))
    spacer = np.full((panels[0].shape[0], gap, 3), np.array(background, dtype=np.uint8),
                     dtype=np.uint8)
    row = [panels[0]]
    for panel in panels[1:]:
        row += [spacer, panel]
    return np.hstack(row)


def teaser_figure(
        raw: RawSequence,
        frame: int,
        *,
        thumbnail_views: list[int] | None = None,
        thumbnail_height: int = 210,
        thumbnail_tracks: bool = True,
        margin: int = 16,
        background: tuple[int, int, int] = (255, 255, 255),
        **render_kwargs,
) -> np.ndarray:
    """Compose the full teaser: per-view thumbnails on top, 3D panel below."""
    panel, _, track_ids, colors = render_teaser_3d(
        raw, frame, background=background, return_parts=True, **render_kwargs)
    strip = thumbnail_strip(
        raw, frame, views=thumbnail_views,
        track_ids=track_ids if thumbnail_tracks else None,
        colors=colors if thumbnail_tracks else None,
        height=thumbnail_height, background=background)
    if strip.shape[1] > panel.shape[1]:
        scale = panel.shape[1] / strip.shape[1]
        strip = cv2.resize(strip, (panel.shape[1], max(1, int(round(strip.shape[0] * scale)))),
                           interpolation=cv2.INTER_AREA)
    canvas = np.full((strip.shape[0] + margin + panel.shape[0], panel.shape[1], 3),
                     np.array(background, dtype=np.uint8), dtype=np.uint8)
    left = (panel.shape[1] - strip.shape[1]) // 2
    canvas[:strip.shape[0], left:left + strip.shape[1]] = strip
    canvas[strip.shape[0] + margin:] = panel
    return canvas


def viewpoint_contact_sheet(
        raw: RawSequence,
        frame: int,
        *,
        azimuths: tuple[float, ...] = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0),
        elevation_deg: float = 15.0,
        size_hw: tuple[int, int] = (300, 420),
        cloud_stride: int = 6,
        **render_kwargs,
) -> np.ndarray:
    """Render the same frame from several azimuths, to pick a viewpoint fast.

    Deliberately coarse (no supersampling, a thinner cloud): this is the pass
    where you choose ``azimuth_deg``, not the one you put in the paper.
    """
    panels = []
    for azimuth in azimuths:
        image = render_teaser_3d(raw, frame, azimuth_deg=azimuth,
                                 elevation_deg=elevation_deg, size_hw=size_hw,
                                 supersample=1, cloud_stride=cloud_stride, autocrop=False,
                                 **render_kwargs)
        panels.append(label_panel(image, f"azimuth {azimuth:.0f}"))
    return montage(panels, columns=min(3, len(panels)), cell_width=size_hw[1],
                   background=(255, 255, 255))
