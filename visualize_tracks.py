"""Visualize projected 3D tracks on camera images as a side-by-side MP4.

Trails are drawn by projecting past 3D positions through the CURRENT frame's
camera, so a static world-space point produces no trail even when the camera moves.

Usage:
    python visualize_tracks.py <sequence_dir>
    python visualize_tracks.py --all <root_dir>
"""

import argparse
import multiprocessing
import os
import shutil
import subprocess

import cv2
import math
import numpy as np

TRAIL_LEN = 8
MAX_TRACKS = 500
MAX_OUTPUT_DIM = 1920


def _ffmpeg_exe():
    """Return path to an ffmpeg binary, preferring system install."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def _decode_image(raw):
    """Decode a JPEG element from an images_jpeg_bytes object array."""
    buf = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _letterbox(frame, cell_h, cell_w):
    """Fit frame into (cell_h, cell_w) preserving aspect ratio, pad with black."""
    h, w = frame.shape[:2]
    scale = min(cell_w / w, cell_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    if new_w != w or new_h != h:
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    y_off = (cell_h - new_h) // 2
    x_off = (cell_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = frame
    return canvas


def project(pts_3d, w2c, intrinsics):
    """Project world points through a camera. Returns (u, v, depth).

    intrinsics: (4,) array [fx, fy, cx, cy]
    """
    pts_cam = (w2c[:3, :3] @ pts_3d.T).T + w2c[:3, 3]
    depth = pts_cam[:, 2]
    fx, fy, cx, cy = intrinsics
    u = fx * pts_cam[:, 0] / depth + cx
    v = fy * pts_cam[:, 1] / depth + cy
    return u, v, depth


def visualize_sequence(base):
    """Generate a tracks_multiview.mp4 for a single sequence directory."""
    tracks_xyz = np.load(os.path.join(base, "tracks_xyz.npy"))
    F, N, _ = tracks_xyz.shape

    rng = np.random.default_rng(72)
    if N > MAX_TRACKS:
        idx = rng.choice(N, MAX_TRACKS, replace=False)
        idx.sort()
    else:
        idx = np.arange(N)

    tracks_xyz = tracks_xyz[:, idx]
    n_tracks = len(idx)
    colors = rng.integers(50, 255, size=(n_tracks, 3)).tolist()

    cams = sorted(
        [d for d in os.listdir(base) if d.isdigit() and os.path.isdir(os.path.join(base, d))],
        key=int,
    )
    cam_data = {}
    for cam in cams:
        cam_dir = os.path.join(base, cam)
        images = np.load(os.path.join(cam_dir, "images_jpeg_bytes.npy"), allow_pickle=True)
        intrinsics = np.load(os.path.join(cam_dir, "intrinsics.npy"))
        extrinsics = np.load(os.path.join(cam_dir, "extrinsics_w2c.npy"))
        visibility = np.load(os.path.join(cam_dir, "visibility.npy"))[:, idx]
        first = _decode_image(images[0])
        H, W = first.shape[:2]
        cam_data[cam] = dict(images=images, intrinsics=intrinsics, extrinsics=extrinsics,
                             visibility=visibility, H=H, W=W)

    # Grid layout: roughly square arrangement
    n_cams = len(cams)
    n_cols = math.ceil(math.sqrt(n_cams))
    n_rows = math.ceil(n_cams / n_cols)

    # Cell size: start from the largest native dimensions, then scale down
    # so the full grid fits within MAX_OUTPUT_DIM on each axis.
    max_h = max(cam_data[c]["H"] for c in cams)
    max_w = max(cam_data[c]["W"] for c in cams)
    scale = min(1.0, MAX_OUTPUT_DIM / (max_w * n_cols), MAX_OUTPUT_DIM / (max_h * n_rows))
    cell_w = int(max_w * scale) // 2 * 2  # even for video codec
    cell_h = int(max_h * scale) // 2 * 2

    out_path = os.path.join(base, "visualize_tracks.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, 10, (cell_w * n_cols, cell_h * n_rows))

    for f in range(F):
        panels = []
        for cam in cams:
            d = cam_data[cam]
            frame = _decode_image(d["images"][f])
            H, W = d["H"], d["W"]
            w2c_now = d["extrinsics"][f]
            K = d["intrinsics"]

            u_now, v_now, depth_now = project(tracks_xyz[f], w2c_now, K)
            vis_now = d["visibility"][f] & (depth_now > 0.1)

            trail_start = max(0, f - TRAIL_LEN + 1)
            trail_u = []
            trail_v = []
            trail_valid = []
            for pf in range(trail_start, f + 1):
                u_pf, v_pf, depth_pf = project(tracks_xyz[pf], w2c_now, K)
                valid = (depth_pf > 0.1) & (u_pf >= 0) & (u_pf < W) & (v_pf >= 0) & (v_pf < H)
                trail_u.append(u_pf)
                trail_v.append(v_pf)
                trail_valid.append(valid)

            for i in range(n_tracks):
                if not vis_now[i]:
                    continue
                c = tuple(colors[i])
                pts = []
                for ti in range(len(trail_u)):
                    if trail_valid[ti][i]:
                        pts.append((int(round(trail_u[ti][i])), int(round(trail_v[ti][i]))))
                    else:
                        pts.append(None)
                for j in range(1, len(pts)):
                    if pts[j - 1] is not None and pts[j] is not None:
                        thick = max(1, int((j + 1) / len(pts) * 2))
                        cv2.line(frame, pts[j - 1], pts[j], c, thick, cv2.LINE_AA)
                cv2.circle(frame, (int(round(u_now[i])), int(round(v_now[i]))), 3, c, -1, cv2.LINE_AA)

            cv2.putText(frame, f"cam {cam}  frame {f}/{F - 1}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            panels.append(_letterbox(frame, cell_h, cell_w))

        while len(panels) < n_rows * n_cols:
            panels.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))
        rows = [np.hstack(panels[r * n_cols:(r + 1) * n_cols]) for r in range(n_rows)]
        writer.write(np.vstack(rows))

    writer.release()

    # Remux to move moov atom to the front for progressive playback in browsers.
    fast_path = out_path + ".faststart.mp4"
    subprocess.run([
        _ffmpeg_exe(), "-y", "-i", out_path,
        "-movflags", "+faststart",
        "-c", "copy",
        fast_path,
    ], check=True)
    os.replace(fast_path, out_path)

    print(f"Saved {out_path}")


def find_sequences(root):
    """Find all sequence directories (those containing tracks_xyz.npy)."""
    sequences = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "tracks_xyz.npy" in filenames:
            sequences.append(dirpath)
    return sorted(sequences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize 3D tracks projected onto camera images")
    parser.add_argument("path", help="Sequence directory, or root directory when used with --all")
    parser.add_argument("--all", action="store_true", help="Process all sequences under the given root directory")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers (only with --all)")
    args = parser.parse_args()

    if args.all:
        sequences = find_sequences(args.path)
        print(f"Found {len(sequences)} sequences")
        if args.workers > 1:
            with multiprocessing.Pool(args.workers) as pool:
                pool.map(visualize_sequence, sequences)
        else:
            for seq in sequences:
                print(f"Processing {seq}...")
                visualize_sequence(seq)
    else:
        visualize_sequence(args.path)
