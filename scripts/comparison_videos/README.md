# Blender comparison videos

`export_comparison_videos.py` turns one TAPVid-MV sequence and saved method
predictions into synchronized, presentation-ready 3D comparison videos. This is
the reusable version of the Hi4D furnished-studio overview renderer. It does not
run model inference, compute new benchmark scores, or publish a website.

Run it using the benchmark Python environment (NumPy, SciPy, Pillow, Matplotlib,
and the benchmark's existing loading/evaluation dependencies). Install Blender
4.2+ and FFmpeg separately; Blender uses its bundled Python and NumPy. No `bpy`
package is needed in the benchmark environment. The default font is Nimbus Sans,
falling back to DejaVu Sans; set `render.font_regular` / `render.font_bold` to font
file paths to use Helvetica Neue or another installed font.

## One command

Copy `example.json` from this directory, edit the sequence and prediction/metric
paths, and keep the desired method order in its `methods` list. Include ground
truth and one to five methods. Absolute paths,
paths relative to the JSON file, and environment variables are accepted.

```bash
export DATASET_ROOT=/path/to/tapvidmv_dataset
export PREDICTIONS_ROOT=/path/to/predictions
export METRICS_ROOT=/path/to/evaluation

python scripts/comparison_videos/export_comparison_videos.py \
  --config scripts/comparison_videos/example.json \
  --output /path/to/output/hi4d_pair14 \
  --blender /path/to/blender \
  --gpus 0,1,2,3 --pairs
```

The example orders GT, TAPIP3D + VGGT-Omega, MVTracker + VGGT-Omega, V-DPM,
4RC, and OmniX. Adapt the MVTracker directory to the actual checkpoint/run you
want to visualize: the earlier furnished-studio pilot used `mvtracker_cleandepth`;
the example uses the `mvtracker_finetuned` naming found in the later exports.
Likewise, use the exact served Omega variant (`vggt_omega`, or its per-frame
variant) in both directory names and `source`. It is never selected implicitly.

The default makes four overview videos. `--pairs` adds each GT-versus-method
comparison. At 4K it also writes 1080p copies. Both resolutions are 16:9 with
overlaid dark labels (36 px names and 28 px scores at 1080p), dense geometry,
rainbow tracks, and vivid red error connectors. No large label panels.

## Preview and parallel execution

```bash
# Three source timesteps; scores and geometric alignment still use all frames.
python scripts/comparison_videos/export_comparison_videos.py --config comparison.json \
  --output preview --frames 0,45,89 --variants orbit --gpus 0,1

# Stage independently, e.g. prepare on a CPU allocation, render on a GPU node.
python scripts/comparison_videos/export_comparison_videos.py --config comparison.json \
  --output final --stage prepare
python scripts/comparison_videos/export_comparison_videos.py --config comparison.json \
  --output final --stage render --blender /path/to/blender --gpus 0,1,2,3
python scripts/comparison_videos/export_comparison_videos.py --config comparison.json \
  --output final --stage assemble --pairs
```

All stages must use the same `--frames` selection. Blender tasks are split into
chunks of ten dataset frames (`--chunk-frames`), with one worker per selected
GPU. `--device CUDA` is an alternative to default OPTIX; `HIP` is also exposed.
Omit `--gpus` for CPU rendering; `--jobs` controls CPU/encoder concurrency and
`--threads` sets threads per worker. On a scheduler use IDs visible within the
allocated node/container. This command neither requests a Slurm allocation nor
coordinates multiple nodes. Separate sequences can run in independent jobs.

Repeat the same command to resume. Complete PNGs and MP4s are reused. Input paths,
file sizes/mtimes, configuration and exporter code are fingerprinted. A mismatch
requires a new output directory, avoiding a mix of old and new results. The
fingerprint is a resume guard, not a content checksum of all large source files.

## Views and scene settings

- `orbit`: a close orbit, with geometry selected by the GT region of interest.
- `side_history`: fixed side view, including errors along the past 12 timesteps.
- `context`: all prepared geometry, while keeping the tracked subject in focus.
- `follow`: the shared camera follows one GT trajectory; errors also show history.

The camera, crop, scale and timestep are identical across methods. By default the
ROI and camera distance come from GT moving tracks (all tracks if no static mask
exists). Set `roi: {"min": [x,y,z], "max": [x,y,z]}`, `target: [x,y,z]`, and
`render.camera_scale` for a deliberate scene composition. A scale of 1 reproduces
the pilot's distances (4.65 m orbit, 4.35 m side, 5.1 m context, 2.35 m follow).
`up` is the world up direction; set it appropriately for each dataset. Coordinates
are never rotated or otherwise modified for artistic framing. Optional `floor_z`
draws a reference plane at that signed distance along `up`.

`track_count` defaults to 20; sampling alternates moving/static families when
`track_is_static.npy` is present. `track_ids` can pin exact original query IDs,
and `follow_track_id` selects one of those IDs. The same IDs and house
`gist_rainbow` palette are used by every method. Scores always cover all benchmark
queries, even when the visualization shows a subset. GT-union visibility gates
markers/errors; model visibility does not hide poor predictions. Missing tracks
remain missing. Thin cloud points, large track markers, trails, and errors have
independent radii in `render` (metres).

`stride: 2` samples every second benchmark pixel along both axes (the approved
pilot density). Set 1 for every pixel. Geometry is restricted to GT-valid depth
pixels, including for `context`; sky/glass invalidation is respected. No meshing,
smoothing, hole filling, depth replacement, or artistic relighting occurs.
Cycles renders emission-coloured points, spheres and tubes without denoising;
Pillow lays out the labels and FFmpeg encodes H.264. The small samples setting is
appropriate for these emission-only scenes, not the original photoreal room.

Numbers are automatically **bold for best** and underlined for the second-best
distinct score. Ranking is per sequence and metric across the full configured
method lineup, excluding GT; paired videos retain the overview's rankings.
Higher is better for Q/N/W and all displayed AUCs; lower is better for K.
Values tied at the displayed precision (K: two decimals, others: one) share a
rank. Missing/nonfinite scores are excluded, and a metric supported by only one
method receives no emphasis. Original metric JSON values are unchanged. A small
legend is overlaid in the GT panel, with no extra image area reserved for it.
Set `render.highlight_scores` to `false` to disable the styling. The film manifest
records the comparison methods, ranking policy and assigned ranks.

## Inputs and correctness

Every method needs an official `metrics.json` evaluated on this exact sequence
and resolution. The exporter compares both GT `label_text` and `label_hash` before rendering.
Prediction files are read in the benchmark layout, using `estimated_pointmap.npy`
when available, otherwise predicted depth + intrinsics + extrinsics. Predictions
must include `supports_cross_view_tracking.npy` to distinguish independent
monocular reconstructions from a shared multiview frame.

Trackers using cached Omega geometry need `cache_root` and `source`; the official
cache signature must match, and the tracker's saved cameras must agree with the
cache. No new inference is substituted on a cache miss. Copying caches to another
machine can invalidate signatures containing absolute paths/mtimes: use the
existing benchmark cache-transfer workflow or valid local cache, never simply
delete the signature check.

Default `alignment: "pointmap"` calls the benchmark's sequence-wide pointmap
Sim(3) fit: one shared fit for multiview methods, one per source camera for
monocular methods. The exact same fit carries that method's tracks. It is separate
from the official query-median tracking normalization. Monocular methods display
Q and within-camera reconstruction scores; unsupported N/W fields show dashes.

An explicit `alignment: "camera"` option uses the existing camera-alignment
helper for sparse-depth datasets such as Harmony/EgoExo. Its static monocular
camera fallback uses query-median scale; this is disclosed in the manifest and
must be described when sharing those videos. It is not the pilot's pointmap fit.
GT depth and matching reconstruction rasters are required by this exporter.

Outputs: `scene.json` (tracks, scores, camera settings and provenance), `labels.json`,
unaltered official `metrics/`, numerical `payloads/`, resumable Blender `renders/`
with camera receipts, worker `logs/`, and `videos/` with a `films.json` manifest.
Keep the JSONs next to the videos for reproducibility. The interactive browser
viewer remains a separate export; this script focuses on presentation recordings.
