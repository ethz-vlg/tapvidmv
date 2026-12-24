"""Run a TAPVid-MV predictor and save evaluator-ready outputs."""

from __future__ import annotations

import argparse
import shutil
import socket
import time
from pathlib import Path

import torch
import tqdm
from omegaconf import OmegaConf

from tapvidmv import dataloading
from tapvidmv.predictors import build_predictor
from tapvidmv.predictors.base import save_prediction
from tapvidmv.splits import tapvidmv_splits
from tapvidmv.utils import seed_everything


def _parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", default="static_query")
    parser.add_argument("--tapvidmv_dir", type=Path, default=Path("tapvidmv_dataset"))
    parser.add_argument("--tapvidmv_predictions", type=Path, default=Path("tapvidmv_predictions"))
    parser.add_argument("--data_sources_to_predict", default="waymo,harmony4d")
    parser.add_argument(
        "--resolution", default="512",
        help='Evaluation resolution: long side in pixels, or "native".')
    parser.add_argument(
        "--sequences",
        default="",
        help="Optional comma-separated subset of sequence names to predict; empty means the full split.",
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument(
        "--view_subset",
        default="",
        help="Views-scaling study: 'A:k' keeps only view A's queries and the k views nearest to A (A first). "
             "Give every subset its own --tapvidmv_predictions root: the reconstruction cache next to it is keyed "
             "by the restricted sequence.",
    )
    parser.add_argument(
        "--save_model_inner_debug_logs_for_first_sequence",
        action="store_true",
        help="Write slow per-method debug logs for the first sequence of each data source.",
    )
    parser.add_argument(
        "--overwrite_predictions",
        action="store_true",
        help="Delete and recompute sequence outputs when prediction directories already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    predictor = build_predictor(
        args.predictor,
        cache_root=args.tapvidmv_predictions.parent / "_reconstruction_cache",
    )
    data_sources = _parse_csv(args.data_sources_to_predict)
    assert data_sources

    total_sequences = 0
    print(f"Predictor: {predictor.name}", flush=True)
    print(f"Seed: {args.seed}", flush=True)
    print(f"Dataset root: {args.tapvidmv_dir}", flush=True)
    print(f"Prediction root: {args.tapvidmv_predictions}", flush=True)

    for data_source in data_sources:
        sequence_names = tapvidmv_splits.get_eval_sequences(data_source)
        assert sequence_names
        requested_sequences = _parse_csv(args.sequences)
        if requested_sequences:
            available = set(sequence_names)
            missing = [name for name in requested_sequences if name not in available]
            assert not missing, f"requested sequences not in {data_source} split: {missing}"
            sequence_names = [name for name in sequence_names if name in set(requested_sequences)]
        print(f"\nData source: {data_source} ({len(sequence_names)} sequences)", flush=True)

        sequence_jobs = []
        for sequence_idx, sequence_name in enumerate(sequence_names):
            sequence_dir = args.tapvidmv_dir / data_source / sequence_name
            output_dir = args.tapvidmv_predictions / data_source / sequence_name
            assert args.overwrite_predictions or not output_dir.exists(), (
                f"{output_dir} already exists; pass --overwrite_predictions to delete and recompute it"
            )
            sequence_jobs.append((sequence_idx, sequence_name, sequence_dir, output_dir))

        if not sequence_jobs:
            continue

        sequences = dataloading.load_sequences_prefetched(
            [sequence_dir for _sequence_idx, _sequence_name, sequence_dir, _output_dir in sequence_jobs],
            require_depth=predictor.requires_depth,
            resolution=dataloading.parse_resolution(args.resolution),
        )
        for (sequence_idx, sequence_name, _sequence_dir, output_dir), sequence in zip(
                tqdm.tqdm(sequence_jobs, desc=data_source, unit="seq"),
                sequences,
        ):
            if output_dir.exists():
                assert args.overwrite_predictions
                shutil.rmtree(output_dir)
            debug_logs_path = None
            if args.save_model_inner_debug_logs_for_first_sequence and sequence_idx == 0:
                debug_logs_path = output_dir / "debug_logs"
                tqdm.tqdm.write(f"debug logs: {debug_logs_path}")
            seed_everything(args.seed)
            view_subset = dataloading.parse_view_subset(args.view_subset)
            if view_subset is not None:
                sequence = dataloading.restrict_sequence(sequence, *view_subset)
            tqdm.tqdm.write(f"loaded {data_source}/{sequence_name}")
            tqdm.tqdm.write(
                f"predicting {data_source}/{sequence_name}: "
                f"T={sequence.num_frames}, N={sequence.num_tracks}, V={sequence.num_views}"
            )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            prediction = predictor.predict_sequence(sequence, debug_logs_path=debug_logs_path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            predict_seconds = time.perf_counter() - started
            # Wall time of predict_sequence for this process; the first sequence
            # also pays the model load.
            runtime = {
                "predict_seconds": round(predict_seconds, 3),
                "includes_model_load": total_sequences == 0,
                "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "host": socket.gethostname(),
                "num_frames": int(sequence.num_frames),
                "num_tracks": int(sequence.num_tracks),
                "num_views": int(sequence.num_views),
            }
            save_prediction(output_dir, prediction)
            predictor_config = predictor.config_dict() if hasattr(predictor, "config_dict") else {}
            (output_dir / "config.yaml").write_text(
                OmegaConf.to_yaml(
                    OmegaConf.create(
                        {
                            "run": {
                                "predictor_arg": args.predictor,
                                "predictor_name": predictor.name,
                                "resolution": args.resolution,
                                "view_subset": args.view_subset,
                                "seed": args.seed,
                                "data_source": data_source,
                                "sequence_name": sequence_name,
                                "tapvidmv_dir": str(args.tapvidmv_dir),
                                "tapvidmv_predictions": str(args.tapvidmv_predictions),
                            },
                            "predictor": predictor_config,
                            "runtime": runtime,
                        }
                    ),
                    resolve=True,
                )
            )
            total_sequences += 1
            tqdm.tqdm.write(f"wrote {output_dir}")

    print(f"\nComplete: wrote predictions for {total_sequences} sequences.", flush=True)


if __name__ == "__main__":
    main()
