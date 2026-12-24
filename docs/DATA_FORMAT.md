# Dataset Format & Prediction Contract

## Dataset Layout

Each sequence lives under `<tapvidmv_dataset>/<data_source>/<sequence>/`:

```text
<sequence>/
├── tracks_xyz.npy            (T, N, 3)   world-space 3D point tracks
├── queries_xytv.npy          (N, 4)      sequence-level queries (x, y, t, view)
└── <view_id>/                            0-indexed: "0", "1", ...
    ├── images_jpeg_bytes.npy (T,)        JPEG-encoded RGB frames
    ├── intrinsics.npy        (4,)        (fx, fy, cx, cy)
    ├── extrinsics_w2c.npy    (T, 4, 4)   world-to-camera transforms
    ├── visibility.npy        (T, N)      bool visibility per frame and track
    ├── depth.npy             (T, H, W)   optional metric depth
    └── foreground_mask.npy   (T, H, W)   optional foreground mask
```

Pixel coordinates follow the integer-center camera convention: `(0, 0)` is the center of the top-left pixel, so valid pixel coordinates satisfy `-0.5 <= x < W - 0.5` and `-0.5 <= y < H - 0.5`.

## Prediction Contract

Model predictions are stored under `<tapvidmv_predictions>/<method>/<data_source>/<sequence>/`.

The arrays form two families, and a method writes whichever it can predict (at least one):
- **Camera-only methods** (e.g., monocular trackers run per view with no shared world frame) omit the world-space family.
- **World-only methods** omit the camera-space family.

```text
<sequence>/
├── # Camera-space family (scored by per-view camera-space metrics)
├── tracks_xy_pixelspace.npy         (T, N, V, 2)     per-view predicted pixel tracks
├── tracks_xyz_cameraspace.npy       (T, N, V, 3)     per-view predicted camera-space tracks
├── supports_cross_view_tracking.npy ()               bool; whether All/NQV metrics are valid
├── visibility_perview.npy           (T, N, V)        per-view predicted visibility (optional)
│
├── # World-space family (scored by world-space metrics)
├── tracks_xyz_worldspace.npy        (T, N, 3)        predicted world-space tracks
├── visibility_global.npy            (T, N)           predicted global visibility
│
└── # Estimated geometry sidecars (optional, scored by reconstruction diagnostics)
    ├── estimated_depth.npy          (V, T, H, W)     estimated per-view depth
    ├── estimated_pointmap.npy       (V, T, H, W, 3)  optional world point map in the frame of
    │                                                 estimated_extrinsics_w2c (used directly by
    │                                                 reconstruction metrics when present)
    ├── estimated_intrinsics.npy     (V, T, 3, 3)     estimated intrinsics
    └── estimated_extrinsics_w2c.npy (V, T, 4, 4)     estimated world-to-camera poses
```
