"""Scientific invariants for the reusable comparison-video exporter."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "comparison_videos"))
from _comparison_video_data import check_metrics, sampled_cloud, world_tracks
from export_comparison_videos import load_config, score_ranks, format_score


class ComparisonVideosTest(unittest.TestCase):
    def test_metric_direction_rounding_ties_and_missing_scores(self):
        methods = [
            dict(id="gt", scores=dict(Q=100, K=0, N=100)),
            dict(id="a", scores=dict(Q=29.04, K=.9231, N=7., Ec=40., W=float("nan"))),
            dict(id="b", scores=dict(Q=29.03, K=.9241, N=None, Ec=50., W=float("inf"))),
            dict(id="c", scores=dict(Q=25.7, K=1.59, N=None, Ec=50.)),
            dict(id="d", scores=dict(Q=9.9, K=2.26, N=None, Ec=0.)),
        ]
        ranks = score_ranks(methods)
        self.assertNotIn("gt", ranks)
        self.assertEqual([ranks[x].get("Q") for x in "abcd"], [1, 1, 2, None])
        self.assertEqual([ranks[x].get("K") for x in "abcd"], [1, 1, 2, None])
        self.assertEqual([ranks[x].get("Ec") for x in "abcd"], [2, 1, 1, None])
        self.assertTrue(all("N" not in r and "W" not in r for r in ranks.values()))
        self.assertEqual(format_score(.9241, "K"), "0.92")
        self.assertEqual(format_score(float("nan"), "Q"), "—")

    def test_zero_and_all_tied_scores(self):
        methods = [dict(id="a", scores=dict(Q=0., K=0.)), dict(id="b", scores=dict(Q=0., K=-0.))]
        self.assertEqual(score_ranks(methods), {"a": {"Q": 1, "K": 1}, "b": {"Q": 1, "K": 1}})
        self.assertEqual(format_score(-0., "K"), "0.00")

    def test_cloud_preserves_errors_and_gt_invalid_mask(self):
        depth = np.array([[[1., np.nan], [2., 3.]]], np.float32)
        k = np.array([[2., 0, 0], [0, 2., 0], [0, 0, 1.]])
        e = np.eye(4)[None]
        view = SimpleNamespace(depth=depth, images=np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3),
                               intrinsics=np.array([2., 2., 0., 0.]), extrinsics_w2c=e)
        sequence = SimpleNamespace(views=[view])
        predicted_depth = np.nan_to_num(depth, nan=9.)[None] * 2
        # After a scale-only geometric alignment the intentional 30cm model
        # translation remains 15cm. No GT snapping, even at invalid pixels.
        pointmap = np.array([[[[[.3, 0., 2.], [9., 9., 9.]],
                              [[.3, 2., 4.], [3.3, 3., 6.]]]]])
        geometry = SimpleNamespace(depths=predicted_depth, intrinsics=k[None, None],
                                   extrinsics=e[None], pointmaps=pointmap,
                                   view_sim3=[(.5, np.eye(3), np.zeros(3))])
        points, rgb, reference, views = sampled_cloud(sequence, 0, geometry, 1)
        np.testing.assert_allclose(reference, [[0, 0, 1], [0, 1, 2], [1.5, 1.5, 3]])
        np.testing.assert_allclose(points - reference, np.tile([.15, 0, 0], (3, 1)), atol=1e-6)
        np.testing.assert_array_equal(rgb, [[0, 1, 2], [6, 7, 8], [9, 10, 11]])
        np.testing.assert_array_equal(views, [0, 0, 0])

    def test_monocular_tracks_use_own_cameras_and_own_query_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            extr = np.tile(np.eye(4), (2, 2, 1, 1))
            extr[0, :, 0, 3] = -2
            extr[1, :, 1, 3] = -4
            tracks = np.full((2, 2, 2, 3), np.nan)
            tracks[:, 0, 0] = [0, 0, 2]
            tracks[:, 1, 1] = [0, 0, 4]
            np.save(path / "tracks_xyz_cameraspace.npy", tracks)
            geometry = SimpleNamespace(is_multiview=False, extrinsics=extr,
                                       view_sim3=[(.5, np.eye(3), np.zeros(3)), (.25, np.eye(3), np.zeros(3))])
            sequence = SimpleNamespace(num_frames=2, num_tracks=2, num_views=2,
                                       queries_xytv=np.array([[0, 0, 0, 0], [0, 0, 0, 1]]))
            result = world_tracks(sequence, path, geometry)
            np.testing.assert_allclose(result, np.tile([[[1, 0, 1], [0, 1, 1]]], (2, 1, 1)))

    def test_label_and_method_mismatches_are_rejected(self):
        labels = {"label_text": "new labels", "label_hash": "new hash"}
        check_metrics({"metadata": labels}, labels)
        for metadata in ({**labels, "label_text": "old labels"},
                         {**labels, "label_hash": "old hash"},
                         {"label_text": labels["label_text"]}):
            with self.assertRaisesRegex(ValueError, "different labels"):
                check_metrics({"metadata": metadata}, labels)
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "c.json"
            config.write_text(json.dumps({"sequence_path": "dataset/scene", "methods": [{"id": "gt"}, {"id": "gt"}]}))
            with self.assertRaisesRegex(ValueError, "unique IDs"):
                load_config(config)
            for count in (2, 6, 7, 8):
                methods = [{"id": "gt"}] + [dict(id=f"m{i}", prediction="pred", metrics="metrics.json")
                                            for i in range(1, count)]
                config.write_text(json.dumps({"sequence_path": "dataset/scene", "methods": methods}))
                if count <= 6:
                    self.assertEqual(len(load_config(config)["methods"]), count)
                else:
                    with self.assertRaisesRegex(ValueError, "at most six panels"):
                        load_config(config)


if __name__ == "__main__":
    unittest.main()
