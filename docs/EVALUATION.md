# Evaluation & Metrics

## Running Evaluation

Given predictions saved under `tapvidmv_predictions/<method>/<data_source>/<sequence>/` (see [DATA_FORMAT.md](DATA_FORMAT.md)):

```bash
python -m tapvidmv.evaluation.evaluate_model \
  --tapvidmv_dir tapvidmv_dataset \
  --tapvidmv_predictions tapvidmv_predictions/<method> \
  --preview_root tapvidmv_predictions/previews \
  --data_sources_to_evaluate droid,egoexo4d,harmony4d,pace,hi4d,waymo,perpetua \
  --depth_scalings median_on_queries,median \
  --world_scalings median,median_on_queries
```

### Generating Previews & HTML Reports

```bash
# Per-sequence qualitative previews
python -m tapvidmv.scripts.build_prediction_preview \
  --method <method> \
  --data_source hi4d \
  --tapvidmv_dir tapvidmv_dataset \
  --tapvidmv_predictions tapvidmv_predictions \
  --preview_root tapvidmv_predictions/previews \
  --preview_depth_scaling median_on_queries \
  --report_href ../../../report/index.html

# Aggregate HTML report across all evaluated methods and datasets
python -m tapvidmv.scripts.build_evaluation_report \
  --preview_root tapvidmv_predictions/previews \
  --out_path tapvidmv_predictions/report/index.html
```

## Preprocessing & Resolution Policy

`dataloading.py` owns all benchmark preprocessing so every baseline receives identical inputs:

- **Evaluation resolution:** Aspect-preserving resize with 512 px on the longer side (`--resolution 512`, the reported protocol; `--resolution native` and other long sides are also supported).
- **Center cropping:** Harmony4D and EgoExo4D exo views are center-cropped to square at load. Any query invalidated by the crop is deterministically re-anchored onto another visible observation of its track (seeded, uniform over valid candidates); only tracks with no visible observation anywhere are dropped.
- **DROID workspace depth mask:** Ground-truth depth on DROID is masked beyond its 2 m tracking workspace; estimated depth sources are served uncapped.
- **Model-specific resolutions:** Baselines whose checkpoints require a specific input size keep that resizing inside their wrappers and map queries and tracks back cleanly (e.g., TAPIR/BootsTAPIR/TAPNext++ at `256x256`; SpatialTrackerV2, V-DPM, Any4D at 518 px; St4RTrack at 512 px; VGGT-Omega at ~`512^2`; VGGT at ~`518^2`; Pi3/Pi3X at 255k pixels; DUSt3R at 512 px rounded to 16 px patches in 24-image windows).

## Metrics Overview

- **Camera-space tracking (`evaluation/metrics.py`):** Follows the upstream [TAP-Vid3D evaluation](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d/evaluation) per view, separated into:
  - **Query-view ($\delta^{3\text{D}}_Q$):** Accuracy in the view where each track was queried.
  - **Non-query-view ($\delta^{3\text{D}}_N$):** Accuracy projected into all other synchronized views (tests cross-view correspondence and registration).
- **World-space tracking (`evaluation/world_metrics.py`):** Global 3D tracking accuracy ($\delta^{3\text{D}}_W$) and EPE in a shared world frame.
- **Pixel-space 2D tracking (`evaluation/tapvid2d_metrics.py`):** Official TAP-Vid 2D accuracy, occlusion accuracy, and average Jaccard.
- **Reconstruction diagnostics (`evaluation/reconstruction_metrics.py`, `pose_metrics.py`, `intrinsics_metrics.py`):** Per-frame scale-aligned depth accuracy, camera intrinsics error, relative camera pose accuracy ($E_C$), and Sim(3)-aligned point-map diagnostics.

### Depth-Scaling Notes

In single-view TAP-Vid3D, every query is evaluated in the view where it was annotated and is guaranteed visible at its query frame. In multi-view evaluation (`evaluate_model.py`), the same query is scored across *all* views, where the point may be occluded or behind the camera (negative depth) at its query frame in non-query views.

- **`median` and `mean`** mask occluded frames (via NaN) before aggregating and are unaffected by behind-camera query frames.
- **`median_on_queries`** (reported default) falls back to the view's all-visible median scale whenever a target view has no visible prediction at any track's query frame.
- Query-frame-dependent strategies (`per_trajectory`, `local_neighborhood`, `reproduce_2d`) are sensitive to occluded/behind-camera queries in non-query views.
- Target views with no visible ground-truth observations (or no assigned queries for query-view-only methods) do not contribute to camera-space averages.
