"""Multi-GPU Parallel Runner for TAPVid-MV Benchmark.

Distributes sequence prediction jobs dynamically across all available GPUs
(e.g., 16x A100) using a worker pool. Includes resume/skip capability,
per-GPU isolation via CUDA_VISIBLE_DEVICES, and automatic failure handling.

Usage:
  python scripts/run_parallel_predictor.py \
    --predictors l4p,4rc,reconstruction__lapa \
    --datasets droid,hi4d,harmony4d,egoexo4d,pace,waymo,perpetua \
    --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

from tapvidmv.splits import tapvidmv_splits


def _parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def is_sequence_completed(seq_out_dir: Path, predictor: str) -> bool:
    """Check if sequence prediction has already completed successfully."""
    if not seq_out_dir.exists():
        return False
    config_file = seq_out_dir / "config.yaml"
    if not config_file.exists():
        return False

    # Check for at least one primary prediction file
    has_cam = (seq_out_dir / "tracks_xyz_cameraspace.npy").exists()
    has_world = (seq_out_dir / "tracks_xyz_worldspace.npy").exists()
    return has_cam or has_world


def gpu_worker(
    gpu_id: int,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    tapvidmv_dir: Path,
    predictions_root: Path,
    resolution: str,
    overwrite: bool,
) -> None:
    """Worker process dedicated to a single GPU."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = f"{tapvidmv_dir.parent}:{tapvidmv_dir}:{env.get('PYTHONPATH', '')}"

    while True:
        try:
            task = task_queue.get_nowait()
        except Exception:
            break

        if task is None:
            break

        predictor, dataset, seq_name = task
        seq_out_dir = predictions_root / predictor / dataset / seq_name

        if not overwrite and is_sequence_completed(seq_out_dir, predictor):
            result_queue.put(("SKIPPED", predictor, dataset, seq_name, 0.0, ""))
            continue

        start_time = time.time()
        print(f"[GPU {gpu_id:02d}] STARTING: {predictor} on {dataset}/{seq_name}", flush=True)

        cmd = [
            sys.executable,
            "-m",
            "tapvidmv.run_predictor",
            "--predictor",
            predictor,
            "--data_sources_to_predict",
            dataset,
            "--sequences",
            seq_name,
            "--tapvidmv_dir",
            str(tapvidmv_dir),
            "--tapvidmv_predictions",
            str(predictions_root / predictor),
            "--resolution",
            str(resolution),
        ]
        if overwrite:
            cmd.append("--overwrite_predictions")

        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.time() - start_time
            if proc.returncode == 0:
                print(f"[GPU {gpu_id:02d}] FINISHED: {predictor} on {dataset}/{seq_name} in {elapsed:.1f}s", flush=True)
                result_queue.put(("SUCCESS", predictor, dataset, seq_name, elapsed, ""))
            else:
                err_snippet = (proc.stderr or proc.stdout)[-500:]
                print(f"[GPU {gpu_id:02d}] FAILED:   {predictor} on {dataset}/{seq_name} (exit {proc.returncode})\n{err_snippet}", flush=True)
                result_queue.put(("FAILED", predictor, dataset, seq_name, elapsed, err_snippet))
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"[GPU {gpu_id:02d}] EXCEPTION: {predictor} on {dataset}/{seq_name}: {e}", flush=True)
            result_queue.put(("EXCEPTION", predictor, dataset, seq_name, elapsed, str(e)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictors",
        default="l4p,4rc,reconstruction__lapa",
        help="Comma-separated list of predictor names",
    )
    parser.add_argument(
        "--datasets",
        default="droid,hi4d,harmony4d,egoexo4d,pace,waymo,perpetua",
        help="Comma-separated list of datasets to evaluate",
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
        help="Comma-separated list of GPU IDs to use",
    )
    parser.add_argument(
        "--tapvidmv_dir",
        type=Path,
        default=Path("tapvidmv_dataset"),
        help="Path to tapvidmv_dataset folder",
    )
    parser.add_argument(
        "--predictions_root",
        type=Path,
        default=Path("tapvidmv_predictions"),
        help="Path to predictions root folder",
    )
    parser.add_argument(
        "--resolution",
        default="512",
        help="Evaluation resolution",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing sequence outputs",
    )
    parser.add_argument(
        "--evaluate_after",
        action="store_true",
        help="Run evaluate_model.py after inference finishes",
    )
    args = parser.parse_args()

    predictors = _parse_csv(args.predictors)
    datasets = _parse_csv(args.datasets)
    gpu_ids = [int(g) for g in _parse_csv(args.gpus)]

    # Collect all tasks
    tasks: list[tuple[str, str, str]] = []
    for predictor in predictors:
        for ds in datasets:
            try:
                sequences = tapvidmv_splits.get_eval_sequences(ds)
            except Exception as e:
                print(f"Warning: Could not get sequences for {ds}: {e}", file=sys.stderr)
                continue
            for seq in sequences:
                tasks.append((predictor, ds, seq))

    total_tasks = len(tasks)
    print("=" * 80)
    print(f"TAPVid-MV Multi-GPU Runner: {len(gpu_ids)} GPUs ({gpu_ids})")
    print(f"Predictors: {predictors}")
    print(f"Datasets:   {datasets}")
    print(f"Total Sequence Jobs: {total_tasks}")
    print("=" * 80, flush=True)

    if total_tasks == 0:
        print("No tasks to run.")
        return

    task_queue: mp.Queue = mp.Queue()
    result_queue: mp.Queue = mp.Queue()

    for task in tasks:
        task_queue.put(task)

    # Start GPU workers
    workers: list[mp.Process] = []
    for gpu_id in gpu_ids:
        p = mp.Process(
            target=gpu_worker,
            args=(
                gpu_id,
                task_queue,
                result_queue,
                args.tapvidmv_dir.resolve(),
                args.predictions_root.resolve(),
                args.resolution,
                args.overwrite,
            ),
        )
        p.start()
        workers.append(p)

    # Monitor progress
    completed = 0
    success = 0
    skipped = 0
    failed = 0

    while completed < total_tasks:
        try:
            status, predictor, ds, seq, elapsed, msg = result_queue.get(timeout=2.0)
            completed += 1
            if status == "SUCCESS":
                success += 1
            elif status == "SKIPPED":
                skipped += 1
            else:
                failed += 1

            pct = completed / total_tasks * 100.0
            print(f"[PROGRESS] {completed}/{total_tasks} ({pct:.1f}%) | Success: {success}, Skipped: {skipped}, Failed: {failed}", flush=True)
        except Exception:
            # Check if all workers died prematurely
            if not any(p.is_alive() for p in workers) and task_queue.empty():
                break

    for p in workers:
        p.join()

    print("\n" + "=" * 80)
    print("ALL SEQUENCE PREDICTIONS COMPLETED")
    print(f"Total: {total_tasks} | Success: {success} | Skipped: {skipped} | Failed: {failed}")
    print("=" * 80 + "\n", flush=True)

    # Run evaluation if requested
    if args.evaluate_after:
        print("Starting evaluation on all completed methods...", flush=True)
        preview_root = args.predictions_root / "previews"
        datasets_arg = ",".join(datasets)

        for predictor in predictors:
            pred_path = args.predictions_root / predictor
            if not pred_path.exists():
                continue
            print(f">>> Evaluating {predictor}...", flush=True)
            eval_cmd = [
                sys.executable,
                "-m",
                "tapvidmv.evaluation.evaluate_model",
                "--tapvidmv_dir",
                str(args.tapvidmv_dir),
                "--tapvidmv_predictions",
                str(pred_path),
                "--preview_root",
                str(preview_root),
                "--data_sources_to_evaluate",
                datasets_arg,
                "--depth_scalings",
                "median_on_queries,median",
                "--world_scalings",
                "median,median_on_queries",
            ]
            subprocess.run(eval_cmd, check=False)



if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
