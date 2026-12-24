"""Integrity tests for packaged TAPVid-MV dataset representations.

The suite checks the on-disk array contract, camera geometry, query metadata,
and the in-memory representation produced by ``load_sequence``. Set
``TAPVIDMV_FULL_DATASET_TESTS=1`` to inspect every sequence.
"""

import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tapvidmv import dataloading

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATASET_ROOT_ENV = os.environ.get("TAPVIDMV_DATASET_ROOT")
DEFAULT_DATASET_ROOT = (
    Path(_DATASET_ROOT_ENV).expanduser()
    if _DATASET_ROOT_ENV
    else PROJECT_ROOT.parent / "tapvidmv_dataset"
)

DATASET_SPECS = {
    "droid": {
        "expected_views": 3,
        "raw_depth_is_auxiliary": True,
        "root": DEFAULT_DATASET_ROOT / "droid",
    },
    "waymo": {
        "expected_views": 3,
        "root": DEFAULT_DATASET_ROOT / "waymo",
    },
    "harmony4d": {
        "expected_views": 4,
        "root": DEFAULT_DATASET_ROOT / "harmony4d",
    },
    "hi4d": {
        "expected_views": 8,
        "root": DEFAULT_DATASET_ROOT / "hi4d",
    },
    "perpetua": {
        "expected_views": 4,
        "root": DEFAULT_DATASET_ROOT / "perpetua",
    },
    "egoexo4d": {
        "expected_views": 3,
        "root": DEFAULT_DATASET_ROOT / "egoexo4d",
    },
    "pace": {
        "expected_views": 3,
        "root": DEFAULT_DATASET_ROOT / "pace",
    },
}
RUN_FULL_GEOMETRY = os.environ.get("TAPVIDMV_FULL_DATASET_TESTS") == "1"
SAMPLED_SEQUENCES_PER_DATASET = 3
QUERY_REPROJECTION_TOLERANCE_PX = 1e-2


def _available_dataset_roots():
    """Return configured dataset roots present on this machine."""
    roots = {}
    for dataset_name, spec in DATASET_SPECS.items():
        root = spec["root"]
        if root.exists() and root.is_dir():
            roots[dataset_name] = root
    return roots


def _expected_view_count(dataset_name: str) -> int:
    """Return the fixed camera count declared for one dataset."""
    return DATASET_SPECS[dataset_name]["expected_views"]


def _sequence_dirs(dataset_root: Path):
    """List valid sequence directories beneath one dataset root."""
    return sorted(
        path
        for path in dataset_root.iterdir()
        if path.is_dir() and (path / "tracks_xyz.npy").exists()
    )


def _view_dirs(sequence_dir: Path):
    """List numeric view directories and enforce contiguous IDs."""
    view_dirs = sorted(
        path
        for path in sequence_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    )
    expected_ids = [str(i) for i in range(len(view_dirs))]
    actual_ids = [path.name for path in view_dirs]
    assert actual_ids == expected_ids
    return view_dirs


def _representative_sequences():
    """Select all or a deterministic tail sample of available sequences."""
    roots = _available_dataset_roots()
    if not roots:
        raise unittest.SkipTest("No dataset roots available under tapvidmv/")

    sequences = []
    for dataset_name, root in roots.items():
        seqs = _sequence_dirs(root)
        if not seqs:
            raise unittest.SkipTest(f"No sequences found under {root}")
        if RUN_FULL_GEOMETRY:
            sequences.extend((dataset_name, seq) for seq in seqs)
        else:
            sequences.extend(
                (dataset_name, seq)
                for seq in seqs[-SAMPLED_SEQUENCES_PER_DATASET:]
            )
    return sequences


def _all_sequences():
    """Return every available dataset/sequence pair."""
    roots = _available_dataset_roots()
    if not roots:
        raise unittest.SkipTest("No dataset roots available under tapvidmv/")

    sequences = []
    for dataset_name, root in roots.items():
        seqs = _sequence_dirs(root)
        if not seqs:
            raise unittest.SkipTest(f"No sequences found under {root}")
        sequences.extend((dataset_name, seq) for seq in seqs)
    return sequences


def _load_jpeg_object_array(path: Path):
    """Load one JPEG byte-vector object array."""
    return np.load(path, allow_pickle=True)


def _frame_sample_indices(num_frames: int):
    """Select all frames or a boundary-focused deterministic sample."""
    if RUN_FULL_GEOMETRY or num_frames <= 4:
        return range(num_frames)
    return sorted({0, num_frames - 1, num_frames - 2, num_frames - 3})


def _project_points(pts_world, w2c, intrinsics):
    """Project world points with compact TAPVid-MV camera intrinsics."""
    pts_cam = (w2c[:3, :3] @ pts_world.T).T + w2c[:3, 3]
    depth = pts_cam[:, 2]
    fx, fy, cx, cy = intrinsics
    with np.errstate(divide="ignore", invalid="ignore"):
        x = fx * pts_cam[:, 0] / depth + cx
        y = fy * pts_cam[:, 1] / depth + cy
    return x, y, depth


def _load_queries_xytv(sequence_dir: Path, num_tracks: int, num_frames: int, num_views: int):
    """Load queries through the production validator."""
    return dataloading.load_queries_xytv(
        sequence_dir,
        num_tracks=num_tracks,
        num_frames=num_frames,
        num_views=num_views,
    )


class DatasetInvariantTests(unittest.TestCase):
    """Validate shape, query, visibility, depth, and camera invariants."""

    def test_loader_preserves_all_released_tracks(self):
        for count in (16, 1024, 1025):
            with self.subTest(tracks=count), tempfile.TemporaryDirectory() as tmp:
                sequence_dir = Path(tmp) / "perpetua" / "sequence"
                view_dir = sequence_dir / "0"
                view_dir.mkdir(parents=True)
                tracks = np.zeros((2, count, 3), dtype=np.float32)
                tracks[:, :, 2] = 2.0
                tracks[:, :, 0] = np.linspace(-0.5, 0.5, count)
                queries = np.zeros((count, 4), dtype=np.float32)
                queries[:, 0] = tracks[0, :, 0] + 2.0
                queries[:, 1] = 2.0
                visibility = np.ones((2, count), dtype=bool)
                visibility[1, ::2] = False
                np.save(sequence_dir / "tracks_xyz.npy", tracks)
                np.save(sequence_dir / "queries_xytv.npy", queries)
                np.save(view_dir / "visibility.npy", visibility)
                np.save(view_dir / "intrinsics.npy", np.array([2, 2, 2, 2], dtype=np.float32))
                np.save(view_dir / "extrinsics_w2c.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0))
                encoded = io.BytesIO()
                Image.fromarray(np.zeros((5, 5, 3), dtype=np.uint8)).save(encoded, format="JPEG")
                frames = np.empty(2, dtype=object)
                frames[:] = [encoded.getvalue()] * 2
                np.save(view_dir / "images_jpeg_bytes.npy", frames)

                sequence = dataloading.load_sequence(sequence_dir, resolution=None)
                self.assertEqual(sequence.num_tracks, count)
                np.testing.assert_array_equal(sequence.tracks_xyz, tracks)
                np.testing.assert_array_equal(sequence.queries_xytv, queries)
                np.testing.assert_array_equal(sequence.views[0].visibility, visibility)

    def test_dataset_view_count_matches_expectation(self):
        for dataset_name, sequence_dir in _all_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                expected_views = _expected_view_count(dataset_name)
                self.assertEqual(len(_view_dirs(sequence_dir)), expected_views)

    def test_per_view_shapes_match_sequence_shapes(self):
        for dataset_name, sequence_dir in _all_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                tracks_xyz = np.load(sequence_dir / "tracks_xyz.npy", mmap_mode="r")
                view_dirs = _view_dirs(sequence_dir)

                self.assertEqual(tracks_xyz.ndim, 3)
                self.assertEqual(tracks_xyz.shape[2], 3)
                self.assertEqual(tracks_xyz.dtype, np.float32)
                self.assertGreater(len(view_dirs), 0)

                num_frames, num_tracks, _ = tracks_xyz.shape
                queries_xytv = _load_queries_xytv(
                    sequence_dir,
                    num_tracks,
                    num_frames,
                    len(view_dirs),
                )
                self.assertEqual(queries_xytv.shape, (num_tracks, 4))
                self.assertEqual(queries_xytv.dtype, np.float32)

                for view_dir in view_dirs:
                    intrinsics = np.load(view_dir / "intrinsics.npy", mmap_mode="r")
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")
                    visibility = np.load(view_dir / "visibility.npy", mmap_mode="r")

                    self.assertEqual(intrinsics.shape, (4,))
                    self.assertEqual(intrinsics.dtype, np.float32)
                    self.assertEqual(extrinsics.shape, (num_frames, 4, 4))
                    self.assertEqual(extrinsics.dtype, np.float32)
                    self.assertEqual(visibility.shape, (num_frames, num_tracks))
                    self.assertEqual(visibility.dtype, np.bool_)

    def test_frame_counts_agree_across_views_and_view_files(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                num_frames = np.load(
                    sequence_dir / "tracks_xyz.npy",
                    mmap_mode="r",
                ).shape[0]
                image_counts = []

                for view_dir in _view_dirs(sequence_dir):
                    images = _load_jpeg_object_array(view_dir / "images_jpeg_bytes.npy")
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")
                    visibility = np.load(view_dir / "visibility.npy", mmap_mode="r")

                    self.assertEqual(images.shape[0], num_frames)
                    self.assertEqual(extrinsics.shape[0], num_frames)
                    self.assertEqual(visibility.shape[0], num_frames)
                    image_counts.append(images.shape[0])

                self.assertTrue(all(count == num_frames for count in image_counts))

    def test_images_array_matches_frame_count(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                num_frames = np.load(
                    sequence_dir / "tracks_xyz.npy",
                    mmap_mode="r",
                ).shape[0]

                for view_dir in _view_dirs(sequence_dir):
                    images = _load_jpeg_object_array(view_dir / "images_jpeg_bytes.npy")
                    self.assertEqual(images.shape, (num_frames,))
                    self.assertEqual(images.dtype, object)
                    self.assertIsInstance(images[0], np.ndarray)
                    self.assertEqual(images[0].dtype, np.uint8)
                    self.assertEqual(images[0].ndim, 1)

                    height, width = dataloading.jpeg_hw(images[0])
                    self.assertGreater(height, 0)
                    self.assertGreater(width, 0)

    def test_query_metadata_references_visible_observations(self):
        for dataset_name, sequence_dir in _all_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                num_tracks = np.load(
                    sequence_dir / "tracks_xyz.npy",
                    mmap_mode="r",
                ).shape[1]
                view_dirs = _view_dirs(sequence_dir)
                num_frames = np.load(
                    sequence_dir / "tracks_xyz.npy",
                    mmap_mode="r",
                ).shape[0]
                queries_xytv = _load_queries_xytv(
                    sequence_dir,
                    num_tracks,
                    num_frames,
                    len(view_dirs),
                )
                query_t = np.rint(queries_xytv[:, 2]).astype(np.int64)
                query_v = np.rint(queries_xytv[:, 3]).astype(np.int64)
                # Every track carries exactly one query; the loader validates
                # non-negative integer frame/view fields.
                self.assertTrue(np.all(query_t < num_frames))
                self.assertTrue(np.all(query_v < len(view_dirs)))
                for view_id in np.unique(query_v):
                    visibility = np.load(
                        view_dirs[int(view_id)] / "visibility.npy",
                        mmap_mode="r",
                    )
                    track_ids = np.flatnonzero(query_v == view_id)
                    self.assertTrue(np.all(visibility[query_t[track_ids], track_ids]))

    def test_every_saved_track_is_visible_somewhere(self):
        for dataset_name, sequence_dir in _all_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                num_tracks = np.load(
                    sequence_dir / "tracks_xyz.npy",
                    mmap_mode="r",
                ).shape[1]
                visible_somewhere = np.zeros(num_tracks, dtype=bool)
                for view_dir in _view_dirs(sequence_dir):
                    visibility = np.load(view_dir / "visibility.npy", mmap_mode="r")
                    visible_somewhere |= np.asarray(visibility.any(axis=0))
                self.assertTrue(np.all(visible_somewhere))

    def test_query_coordinates_land_in_queried_image(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                sequence = dataloading.load_sequence(sequence_dir)
                queries_xytv = sequence.queries_xytv
                query_v = np.rint(queries_xytv[:, 3]).astype(np.int64)
                for view_id in np.unique(query_v):
                    height, width = sequence.views[int(view_id)].image_hw
                    in_view = query_v == view_id
                    x = queries_xytv[in_view, 0]
                    y = queries_xytv[in_view, 1]
                    self.assertTrue(np.all(x >= -0.5))
                    self.assertTrue(np.all(x < width - 0.5))
                    self.assertTrue(np.all(y >= -0.5))
                    self.assertTrue(np.all(y < height - 0.5))

    def test_queries_reproject_to_saved_xy(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                sequence = dataloading.load_sequence(sequence_dir)
                queries_xytv = sequence.queries_xytv
                query_t = np.rint(queries_xytv[:, 2]).astype(np.int64)
                query_v = np.rint(queries_xytv[:, 3]).astype(np.int64)
                self.assertTrue(np.allclose(query_t, queries_xytv[:, 2]))
                self.assertTrue(np.allclose(query_v, queries_xytv[:, 3]))
                self.assertTrue(np.all(query_t < sequence.num_frames))
                self.assertTrue(np.all(query_v < sequence.num_views))

                errors = []
                for view_id, view in enumerate(sequence.views):
                    in_view = query_v == view_id
                    frame_ids = np.unique(query_t[in_view])

                    for frame_idx in frame_ids:
                        track_ids = np.flatnonzero(in_view & (query_t == frame_idx))
                        pts_world = np.asarray(
                            sequence.tracks_xyz[frame_idx, track_ids],
                            dtype=np.float32,
                        )
                        x, y, depth = _project_points(
                            pts_world,
                            np.asarray(view.extrinsics_w2c[frame_idx], dtype=np.float32),
                            np.asarray(view.intrinsics, dtype=np.float32),
                        )

                        self.assertTrue(np.all(view.visibility[frame_idx, track_ids]))
                        self.assertTrue(np.all(depth > 0))
                        query_xy = queries_xytv[track_ids, :2]
                        projected_xy = np.stack([x, y], axis=-1)
                        errors.extend(np.linalg.norm(projected_xy - query_xy, axis=-1).tolist())

                errors = np.asarray(errors)
                self.assertTrue(np.all(np.isfinite(errors)))
                self.assertLess(float(np.max(errors)), QUERY_REPROJECTION_TOLERANCE_PX)

    def test_depth_queries_unproject_to_saved_tracks(self):
        checked = False
        for dataset_name, sequence_dir in _representative_sequences():
            if DATASET_SPECS[dataset_name].get("raw_depth_is_auxiliary", False):
                continue
            view_dirs = _view_dirs(sequence_dir)
            depth_names = ("depth.npy", "depth.npy.gz", "depth.npz")
            if not all(any((view_dir / name).exists() for name in depth_names)
                       for view_dir in view_dirs):
                continue
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                dataloading.load_sequence(sequence_dir, require_depth=True)
                checked = True
        if not checked:
            raise unittest.SkipTest("No representative sequences with depth")

    def test_world_origin_is_local(self):
        # Float32 tracks need a local world origin to keep sub-millimeter
        # precision.
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                view_dir = _view_dirs(sequence_dir)[0]
                extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")
                camera_position = -np.asarray(extrinsics[0], np.float64)[:3, :3].T @ np.asarray(
                    extrinsics[0], np.float64)[:3, 3]
                self.assertLess(float(np.linalg.norm(camera_position)), 100.0)

    def test_intrinsics_are_sane(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                for view_dir in _view_dirs(sequence_dir):
                    images = _load_jpeg_object_array(view_dir / "images_jpeg_bytes.npy")
                    height, width = dataloading.jpeg_hw(images[0])
                    intrinsics = np.load(view_dir / "intrinsics.npy")
                    fx, fy, cx, cy = intrinsics

                    self.assertTrue(np.isfinite(intrinsics).all())
                    self.assertGreater(fx, 0.0)
                    self.assertGreater(fy, 0.0)
                    self.assertGreaterEqual(cx, -0.5)
                    self.assertGreaterEqual(cy, -0.5)
                    self.assertLess(cx, width - 0.5)
                    self.assertLess(cy, height - 0.5)

    def test_core_arrays_are_finite(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                tracks_xyz = np.load(sequence_dir / "tracks_xyz.npy")
                view_dirs = _view_dirs(sequence_dir)
                queries_xytv = _load_queries_xytv(
                    sequence_dir,
                    tracks_xyz.shape[1],
                    tracks_xyz.shape[0],
                    len(view_dirs),
                )
                self.assertTrue(np.isfinite(tracks_xyz).all())
                self.assertTrue(np.isfinite(queries_xytv).all())

                for view_dir in view_dirs:
                    intrinsics = np.load(view_dir / "intrinsics.npy")
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy")
                    self.assertTrue(np.isfinite(intrinsics).all())
                    self.assertTrue(np.isfinite(extrinsics).all())

    def test_extrinsics_are_valid_homogeneous_transforms(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                for view_dir in _view_dirs(sequence_dir):
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")

                    for frame_idx in _frame_sample_indices(extrinsics.shape[0]):
                        E = np.asarray(extrinsics[frame_idx], dtype=np.float32)
                        R = E[:3, :3]
                        bottom_row = E[3]

                        self.assertTrue(
                            np.allclose(
                                bottom_row,
                                np.array([0, 0, 0, 1], dtype=np.float32),
                            )
                        )
                        self.assertTrue(np.isfinite(E).all())
                        self.assertGreater(abs(np.linalg.det(R)), 1e-6)
                        self.assertLess(np.linalg.cond(R), 1e3)

    def test_out_of_frame_points_are_not_marked_visible(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                tracks_xyz = np.load(sequence_dir / "tracks_xyz.npy", mmap_mode="r")

                for view_dir in _view_dirs(sequence_dir):
                    images = _load_jpeg_object_array(view_dir / "images_jpeg_bytes.npy")
                    height, width = dataloading.jpeg_hw(images[0])
                    intrinsics = np.load(view_dir / "intrinsics.npy", mmap_mode="r")
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")
                    visibility = np.load(view_dir / "visibility.npy", mmap_mode="r")

                    for frame_idx in _frame_sample_indices(tracks_xyz.shape[0]):
                        x, y, depth = _project_points(
                            np.asarray(tracks_xyz[frame_idx], dtype=np.float32),
                            np.asarray(extrinsics[frame_idx], dtype=np.float32),
                            np.asarray(intrinsics, dtype=np.float32),
                        )
                        # The exports mark visibility on a pixel grid half
                        # a pixel wider than integer-center bounds.
                        in_frame = (
                                (depth > 0)
                                & (x >= -1.0)
                                & (x < width)
                                & (y >= -1.0)
                                & (y < height)
                        )
                        invalid_visible = np.asarray(visibility[frame_idx]) & ~in_frame
                        assert not np.any(invalid_visible)

    def test_visible_tracks_project_inside_image(self):
        for dataset_name, sequence_dir in _representative_sequences():
            with self.subTest(dataset=dataset_name, sequence=sequence_dir.name):
                tracks_xyz = np.load(sequence_dir / "tracks_xyz.npy", mmap_mode="r")

                for view_dir in _view_dirs(sequence_dir):
                    images = _load_jpeg_object_array(view_dir / "images_jpeg_bytes.npy")
                    height, width = dataloading.jpeg_hw(images[0])
                    intrinsics = np.load(view_dir / "intrinsics.npy", mmap_mode="r")
                    extrinsics = np.load(view_dir / "extrinsics_w2c.npy", mmap_mode="r")
                    visibility = np.load(view_dir / "visibility.npy", mmap_mode="r")

                    for frame_idx in _frame_sample_indices(tracks_xyz.shape[0]):
                        x, y, depth = _project_points(
                            np.asarray(tracks_xyz[frame_idx], dtype=np.float32),
                            np.asarray(extrinsics[frame_idx], dtype=np.float32),
                            np.asarray(intrinsics, dtype=np.float32),
                        )
                        visible = np.asarray(visibility[frame_idx])
                        # The exports mark visibility on a pixel grid half
                        # a pixel wider than integer-center bounds.
                        self.assertTrue(np.all(depth[visible] > 0.0))
                        self.assertTrue(np.all(x[visible] >= -1.0))
                        self.assertTrue(np.all(x[visible] < width))
                        self.assertTrue(np.all(y[visible] >= -1.0))
                        self.assertTrue(np.all(y[visible] < height))


if __name__ == "__main__":
    unittest.main()
