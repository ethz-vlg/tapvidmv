"""Render synchronized Blender comparisons from saved TAPVid-MV predictions.

See README.md in this directory. This command never runs inference or publishes a site.
Run with the benchmark Python; Blender runs in separate, resumable processes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VARIANTS = {
    "orbit": "Closer orbit", "side_history": "Side view · error history",
    "context": "Full scene context", "follow": "Follow one trajectory",
}
SCORE_KEYS = ("Q", "N", "W", "K", "Ec", "Ew", "Dc", "Dw")


def format_score(value, key):
    """Use the displayed precision for both labels and ranking ties."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    digits = 2 if key == "K" else 1
    rounded = float(f"{float(value):.{digits}f}")
    return f"{rounded if rounded else 0.:.{digits}f}"


def score_ranks(methods):
    """Dense ranks of distinct displayed scores, excluding GT and missing data.

    Rank the complete sequence lineup, even in GT-versus-one-method videos.
    Equal displayed values share a rank. A lone supported score is unranked.
    """
    ranks = {m["id"]: {} for m in methods if m["id"] != "gt"}
    for key in SCORE_KEYS:
        values = {}
        for method in methods:
            if method["id"] == "gt":
                continue
            shown = format_score((method.get("scores") or {}).get(key), key)
            if shown != "—":
                values[method["id"]] = float(shown)
        if len(values) < 2:
            continue
        order = sorted(set(values.values()), reverse=key != "K")
        for method, value in values.items():
            rank = order.index(value) + 1
            if rank <= 2:
                ranks[method][key] = rank
    return ranks


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(os.path.expandvars(path.read_text()))
    def absolute(value):
        if "$" in value:
            raise ValueError(f"Unexpanded environment variable in path: {value}")
        p = Path(value).expanduser()
        return str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    config["sequence_path"] = absolute(config["sequence_path"])
    for key in ("font_regular", "font_bold"):
        if config.get("render", {}).get(key):
            config["render"][key] = absolute(config["render"][key])
    for method in config["methods"]:
        for key in ("prediction", "metrics", "cache_root"):
            if method.get(key):
                method[key] = absolute(method[key])
    ids = [m["id"] for m in config["methods"]]
    if ids[0] != "gt" or len(ids) != len(set(ids)):
        raise ValueError("Methods must have unique IDs, with gt first.")
    if not 2 <= len(ids) <= 6:
        raise ValueError("Choose ground truth and one to five methods, for at most six panels.")
    for m in config["methods"]:
        if not m["id"].replace("_", "").isalnum():
            raise ValueError(f"Unsafe method ID: {m['id']}")
        if m["id"] != "gt" and not all(m.get(k) for k in ("prediction", "metrics")):
            raise ValueError(f"{m['id']} needs prediction and official metrics paths.")
    return config


def fingerprint(config):
    """Invalidate resume after changing source files, options, or implementation."""
    inputs = []
    roots = [Path(config["sequence_path"])]
    for m in config["methods"]:
        for key in ("prediction", "metrics"):
            if m.get(key):
                roots.append(Path(m[key]))
        if m.get("cache_root"):
            seq = Path(config["sequence_path"])
            roots.append(Path(m["cache_root"]) / m.get("source", "vggt_omega") / seq.parent.name / (seq.name + ".npz"))
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        for p in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if p.is_file():
                s = p.stat()
                inputs.append((str(p), s.st_size, s.st_mtime_ns))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), HERE / "_comparison_video_data.py", HERE / "_comparison_video_blender.py"]}
    raw = json.dumps({"config": config, "files": inputs, "code": code}, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def render(args, scene):
    blender = shutil.which(args.blender)
    if not blender:
        raise FileNotFoundError(f"Blender not found: {args.blender}")
    # Each worker owns one GPU; chunks let a single method use several GPUs.
    devices = args.gpus.split(",") if args.gpus else [None] * args.jobs
    tasks = [(m["id"], v, scene["frame_indices"][i:i + args.chunk_frames])
             for m in scene["methods"] for v in args.variants
             for i in range(0, len(scene["frame_indices"]), args.chunk_frames)]
    import queue
    pending = queue.Queue()
    for task in tasks:
        pending.put(task)
    def worker(device):
        while True:
            try:
                method, variant, frames = pending.get_nowait()
            except queue.Empty:
                return
            log = args.output / "logs" / f"{variant}__{method}__{frames[0]:04d}.log"
            log.parent.mkdir(exist_ok=True)
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1")
            if device is not None:
                env["CUDA_VISIBLE_DEVICES"] = device
            cmd = [blender, "-b", "-t", str(args.threads), "--python-exit-code", "1", "-P",
                   str(HERE / "_comparison_video_blender.py"), "--", "--output", str(args.output),
                   "--method", method, "--variant", variant, "--frames", ",".join(map(str, frames)),
                   "--device", args.device if device is not None else "CPU"]
            with log.open("w") as f:
                result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Blender failed; see {log}")
            print(f"Rendered {method} / {variant} / {frames[0]}–{frames[-1]}", flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, devices))


def font_path(config, bold):
    key = "font_bold" if bold else "font_regular"
    if config.get(key):
        return config[key]
    candidates = [
        f"/usr/share/fonts/opentype/urw-base35/NimbusSans-{'Bold' if bold else 'Regular'}.otf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Set font_regular and font_bold in the JSON config.")


def compose(output, scene, variant, methods, video_frame):
    """The approved v4 layout, with a fixed common crop and overlaid type."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    config = scene["render_config"]
    width, height = config["output_size"]
    scale = width / 1920
    px = lambda x: round(x * scale)
    image = Image.new("RGB", (width, height), (246, 248, 251))
    draw = ImageDraw.Draw(image)
    fonts = {}
    def get_font(size, bold=False):
        key = (size, bold)
        if key not in fonts:
            fonts[key] = ImageFont.truetype(font_path(config, bold), px(size))
        return fonts[key]
    def text(x, y, value, maxwidth, size=28, bold=False, overlay=False):
        font = get_font(size, bold)
        if draw.textlength(value, font=font) > maxwidth:
            raise ValueError(f"Label does not fit at requested font size: {value!r}; shorten it.")
        draw.text((x, y), value, font=font, fill=(20, 27, 36),
                  stroke_width=px(2) if overlay else 0, stroke_fill="white")
    def rich_text(x, y, runs, maxwidth):
        # Only numbers receive rank styling; labels and units stay regular.
        widths = [draw.textlength(value, font=get_font(28, rank == 1)) for value, rank in runs]
        if sum(widths) > maxwidth:
            raise ValueError(f"Score line does not fit: {''.join(v for v, _ in runs)!r}")
        for (value, rank), length in zip(runs, widths):
            font = get_font(28, rank == 1)
            if rank == 2:
                bottom = font.getbbox(value)[3]
                line = [(x, y + bottom + px(2)), (x + length, y + bottom + px(2))]
                draw.line(line, fill="white", width=px(6))
                draw.line(line, fill=(20, 27, 36), width=px(2))
            draw.text((x, y), value, font=font, fill=(20, 27, 36), stroke_width=px(2), stroke_fill="white")
            x += length
    ranks = score_ranks(scene.get("methods", methods)) if config.get("highlight_scores", True) else {}
    has_ranks = any(ranks.values())
    def metric_runs(scores, method_ranks, keys, suffix=""):
        runs = []
        for i, key in enumerate(keys):
            if i:
                runs.append(("   ", 0))
            shown = format_score(scores.get(key), key)
            if key == "K" and shown != "—":
                shown += "°"
            runs.extend([(key + " ", 0), (shown, method_ranks.get(key, 0))])
        if suffix:
            runs.append((suffix, 0))
        return runs
    source_frame = scene["frame_indices"][video_frame // config["subframes"]]
    text(px(12), px(6), scene["title"], px(920), bold=True)
    status = f"{VARIANTS[variant]} · frame {source_frame:02d}/{scene['frames'] - 1}"
    text(px(1135), px(6), status, width - px(1147))
    columns = 2 if len(methods) <= 4 else 3 if len(methods) <= 6 else 4
    rows = math.ceil(len(methods) / columns)
    top, gap, footer = px(40), px(4), px(36)
    cellw = (width - (columns - 1) * gap) // columns
    cellh = (height - top - footer - (rows - 1) * gap) // rows
    for j, method in enumerate(methods):
        x, y = j % columns * (cellw + gap), top + j // columns * (cellh + gap)
        path = output / "renders" / variant / method["id"] / f"{video_frame:04d}.png"
        with Image.open(path) as source:
            cell = ImageOps.fit(source.convert("RGB"), (cellw, cellh), Image.Resampling.LANCZOS)
        image.paste(cell, (x, y))
        dagger = " †" if not method["multiview"] and method["id"] != "gt" else ""
        text(x + px(12), y + px(10), method["name"] + dagger, cellw - px(24), 36, True, True)
        scores = method.get("scores")
        if scores:
            method_ranks = ranks.get(method["id"], {})
            tracking = metric_runs(scores, method_ranks, ("Q", "N", "W"), "   APT %")
            keys = ["K", "Dc", "Dw"] if len(methods) > 2 else ["K", "Ec", "Ew", "Dc", "Dw"]
            geometry = metric_runs(scores, method_ranks, keys)
            rich_text(x + px(12), y + cellh - px(68), tracking, cellw - px(24))
            rich_text(x + px(12), y + cellh - px(36), geometry, cellw - px(24))
        elif method["id"] == "gt" and has_ranks:
            rich_text(x + px(12), y + cellh - px(68), [("Best", 1), ("    ", 0), ("Second best", 2)], cellw - px(24))
            text(x + px(12), y + cellh - px(36), "Within this sequence's lineup", cellw - px(24), overlay=True)
    legend = f"White: GT · rainbow: prediction · red: error · † per-camera fit; others shared · scores: all {scene['num_tracks']} queries"
    if variant == "follow":
        legend = f"Following GT query {scene['track_ids'][scene['follow_track_index']]} · white: GT · rainbow: prediction · red: error · † per-camera fit; others shared"
    text(px(12), height - px(30), legend, width - px(24))
    return image


def assemble(args, scene):
    from PIL import Image
    cfg = scene["render_config"]
    out = args.output / "videos"
    out.mkdir(exist_ok=True)
    jobs = [(v, "all") for v in args.variants]
    if args.pairs:
        jobs += [(v, m["id"]) for v in args.variants for m in scene["methods"][1:]]
    def encode(job):
        variant, key = job
        methods = scene["methods"] if key == "all" else [scene["methods"][0], next(m for m in scene["methods"] if m["id"] == key)]
        count = len(scene["frame_indices"]) * cfg["subframes"]
        path = out / f"{variant}__{key}.mp4"
        if not path.exists():
            tmp = path.with_suffix(".partial.mp4")
            cmd = [args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "x".join(map(str, cfg["output_size"])), "-r", str(cfg["fps"]), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-threads", str(args.threads), "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            try:
                for i in range(count):
                    p.stdin.write(compose(args.output, scene, variant, methods, i).tobytes())
                p.stdin.close()
                if p.wait():
                    raise RuntimeError(f"FFmpeg failed: {path}")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            tmp.replace(path)
        paths = {"mp4": str(path.relative_to(args.output))}
        if cfg["output_size"] == [3840, 2160]:
            small = out / f"{variant}__{key}__1080p.mp4"
            if not small.exists():
                tmp = small.with_suffix(".partial.mp4")
                subprocess.run([args.ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(path), "-vf", "scale=1920:1080:flags=lanczos",
                                "-c:v", "libx264", "-threads", str(args.threads), "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True)
                tmp.replace(small)
            paths["mp4_1080"] = str(small.relative_to(args.output))
        for video in paths.values():
            probe = json.loads(subprocess.check_output([args.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(args.output / video)]))["streams"][0]
            expected = [1920, 1080] if "1080p" in video else cfg["output_size"]
            if int(probe["nb_frames"]) != count or [probe["width"], probe["height"]] != expected:
                raise RuntimeError(f"Invalid video output: {video}: {probe}")
        poster = compose(args.output, scene, variant, methods, count // 2)
        poster.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
        jpg = out / f"{variant}__{key}.jpg"
        poster.save(jpg, quality=95)
        result = dict(scene=scene["id"], method=key, variant=variant, frames=count, dataset_frames=len(scene["frame_indices"]),
                      frame_indices=scene["frame_indices"], fps=cfg["fps"], seconds=count / cfg["fps"], size=cfg["output_size"],
                      method_order=[m["id"] for m in methods], poster=str(jpg.relative_to(args.output)), **paths)
        result["score_highlighting"] = {
            "enabled": cfg.get("highlight_scores", True), "best": "bold", "second": "underline",
            "comparison_methods": [m["id"] for m in scene["methods"] if m["id"] != "gt"],
            "lower_is_better": ["K"], "ties": "shared dense rank at displayed precision; K2dp, others1dp",
            "lone_supported_score": "unranked", "ranks": score_ranks(scene["methods"]) if cfg.get("highlight_scores", True) else {},
        }
        print(f"Encoded {variant} / {key}", flush=True)
        return result
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        films = list(pool.map(encode, jobs))
    atomic_json(args.output / "films.json", {"films": films, "label_hash": scene["label_hash"], "fingerprint": scene["fingerprint"]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["all", "prepare", "render", "assemble"], default="all")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--frames", default="all", help="Source frames, comma-separated; alignment and scores always use the full sequence")
    p.add_argument("--blender", default="blender")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--gpus", default="", help="Comma-separated GPU IDs; one worker per device. Omit for CPUs.")
    p.add_argument("--device", choices=["OPTIX", "CUDA", "HIP"], default="OPTIX")
    p.add_argument("--jobs", type=int, default=4, help="CPU render / video encoder concurrency")
    p.add_argument("--threads", type=int, default=8, help="CPU threads per worker")
    p.add_argument("--chunk-frames", type=int, default=10)
    p.add_argument("--pairs", action="store_true", help="Also export individual GT-versus-method videos")
    args = p.parse_args()
    if min(args.jobs, args.threads, args.chunk_frames) < 1:
        p.error("Worker, thread, and chunk counts must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    config["frames"] = args.frames
    stamp = fingerprint(config)
    previous = args.output / "run.json"
    if previous.exists() and json.loads(previous.read_text())["fingerprint"] != stamp:
        raise ValueError("Inputs or settings changed. Choose a new --output directory to avoid mixing renders.")
    atomic_json(previous, {"fingerprint": stamp, "config": config})
    if args.stage in ("all", "prepare"):
        from _comparison_video_data import prepare
        prepare(config, args.output, stamp)
    scene = json.loads((args.output / "scene.json").read_text())
    if scene["fingerprint"] != stamp:
        raise ValueError("Prepared data do not match this invocation")
    if args.stage in ("all", "render"):
        render(args, scene)
    if args.stage in ("all", "assemble"):
        assemble(args, scene)
    print(f"Complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
