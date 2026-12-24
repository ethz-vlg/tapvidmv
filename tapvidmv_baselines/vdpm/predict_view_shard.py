"""Run standalone V-DPM one view at a time so a scene's views fill a node.

The windowed V-DPM path costs hours per view but the views are independent:
``VdpmPredictor.predict_sequence`` runs them sequentially and only stacks the
results. This tool computes exactly that per-view step (``--view_id``) and
saves it as a shard; ``--combine`` assembles the shards into the same
``Prediction`` files the wrapper writes, so a sharded scene matches a
single-GPU run bit for bit while finishing in a quarter of the wall time.

    # one view per GPU
    python -m tapvidmv.tapvidmv_baselines.vdpm.predict_view_shard \
        --tapvidmv_dir tapvidmv_dataset --pred_root <...>/vdpm \
        --data_source harmony4d --sequence <seq> --view_id 0
    # then, once all views exist
    ... --data_source harmony4d --sequence <seq> --combine
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from tapvidmv import dataloading
from tapvidmv.predictors.base import Prediction, save_prediction
from tapvidmv.utils import seed_everything
from tapvidmv.tapvidmv_baselines.vdpm.runner import (
    SINGLE_PASS_MAX_FRAMES,
    load_config,
    load_model,
    predict_view,
    predict_view_windowed,
)
from tapvidmv.tapvidmv_baselines.vdpm.wrapper import VdpmPredictor, _project_camera_tracks


def shard_dir(pred_root: Path, data_source: str, sequence: str) -> Path:
    return pred_root / data_source / sequence / "_viewshards"


def run_view(cfg, model, device, sequence, view_id: int, out: Path) -> None:
    view = sequence.views[view_id]
    query_view = np.rint(sequence.queries_xytv[:, 3]).astype(np.int64)
    track_ids = np.flatnonzero(query_view == view_id)
    query_xyt = sequence.queries_xytv[track_ids][:, [0, 1, 2]].astype(np.float32)
    view_predict = predict_view if view.images.shape[0] <= SINGLE_PASS_MAX_FRAMES else predict_view_windowed
    view_tracks_cam, _, view_depth, view_intrinsics, view_extrinsics = view_predict(
        model, view.images, query_xyt, cfg, device
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"view{view_id}.npz",
        tracks_cam=view_tracks_cam,
        track_ids=track_ids,
        depth=view_depth,
        intrinsics=view_intrinsics,
        extrinsics=view_extrinsics,
    )
    print(f"shard done view {view_id}", flush=True)


def combine(sequence, pred_root: Path, data_source: str, name: str, tapvidmv_dir: Path) -> None:
    num_frames = sequence.num_frames
    num_tracks = sequence.num_tracks
    num_views = sequence.num_views
    shards = shard_dir(pred_root, data_source, name)
    tracks_cam = np.full((num_frames, num_tracks, num_views, 3), np.nan, dtype=np.float32)
    estimated_depths, estimated_intrinsics, estimated_extrinsics = [], [], []
    for view_id in range(num_views):
        data = np.load(shards / f"view{view_id}.npz")
        track_ids = data["track_ids"]
        if track_ids.size > 0:
            tracks_cam[:, track_ids, view_id] = data["tracks_cam"]
        estimated_depths.append(data["depth"])
        estimated_intrinsics.append(data["intrinsics"])
        estimated_extrinsics.append(data["extrinsics"])
    estimated_intrinsics = np.stack(estimated_intrinsics, axis=0)
    estimated_extrinsics = np.stack(estimated_extrinsics, axis=0)
    prediction = Prediction(
        tracks_xy_pixelspace=_project_camera_tracks(tracks_cam, estimated_intrinsics),
        tracks_xyz_cameraspace=tracks_cam,
        tracks_xyz_worldspace=None,
        supports_cross_view_tracking=False,
        visibility_perview=None,
        visibility_global=None,
        estimated_depth=np.stack(estimated_depths, axis=0),
        estimated_intrinsics=estimated_intrinsics,
        estimated_extrinsics_w2c=estimated_extrinsics,
    )
    output_dir = pred_root / data_source / name
    save_prediction(output_dir, prediction)
    # The same record run_predictor writes next to every prediction.
    (output_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(
            OmegaConf.create(
                {
                    "run": {
                        "predictor_arg": "vdpm",
                        "predictor_name": "vdpm",
                        "resolution": "512",
                        "view_subset": None,
                        "seed": 72,
                        "data_source": data_source,
                        "sequence_name": name,
                        "tapvidmv_dir": str(tapvidmv_dir),
                        "tapvidmv_predictions": str(pred_root),
                    },
                    "predictor": VdpmPredictor().config_dict(),
                }
            ),
            resolve=True,
        )
    )
    print(f"combined {data_source}/{name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapvidmv_dir", type=Path, required=True)
    parser.add_argument("--pred_root", type=Path, required=True)
    parser.add_argument("--data_source", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--view_id", type=int, default=None)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()

    seed_everything(72)   # run_predictor seeds before each sequence
    sequence = dataloading.load_sequence(
        args.tapvidmv_dir / args.data_source / args.sequence, resolution=512
    )
    if args.combine:
        combine(sequence, args.pred_root, args.data_source, args.sequence, args.tapvidmv_dir)
        return
    assert args.view_id is not None
    cfg = load_config()
    model = load_model(cfg, "cuda")
    run_view(cfg, model, "cuda", sequence, args.view_id,
             shard_dir(args.pred_root, args.data_source, args.sequence))


if __name__ == "__main__":
    main()
