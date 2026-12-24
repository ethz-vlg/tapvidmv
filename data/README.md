# Downloading TAPVid-MV

TAPVid-MV comprises **228 sequences** across seven subsets (**964 calibrated camera streams**, **64,811 verified 3D point tracks**).

## 1. GCS-hosted subsets (6 of 7 splits)

DROID, EgoExo4D, Harmony4D, PACE, Waymo, and Perpetua are hosted in a public Google Cloud Storage bucket and can be downloaded with the resumable parallel script:

```bash
# Download all 6 GCS splits into ../tapvidmv_dataset
bash data/download_tapvidmv.sh

# Or select specific splits and destination directory
bash data/download_tapvidmv.sh --dest /path/to/tapvidmv_dataset --splits droid,perpetua --jobs 16
```

If you download PACE manually, run the float32 camera normalization once:

```bash
python data/fix_bucket_exports.py pace
```

## 2. Hi4D (and optional Hi4D-static) — *Coming soon*

The `hi4d` and `hi4d_static` subsets are derived from [Hi4D](https://hi4d.ait.ethz.ch) and will be distributed separately via **ETH Zurich AIT** under the Hi4D academic non-commercial license.

> **Status:** The ETH Zurich AIT download portal for TAPVid-MV Hi4D is coming soon. Please check the [project page](https://tapvidmv.github.io/) or this repository for the live link once available.

Once you receive your download link and `download_hi4d.sh` from the ETH Zurich AIT portal, point it at your dataset directory:

```bash
bash download_hi4d.sh '<your download link>' /path/to/tapvidmv_dataset   # hi4d (~393 GB)
```

For the optional `hi4d_static` companion split (the same sequences on the original static Hi4D captures), also run `download_hi4d_static.sh` (requires the original Hi4D captures from [hi4d.ait.ethz.ch](https://hi4d.ait.ethz.ch)):

```bash
bash download_hi4d_static.sh '<your download link>' /path/to/tapvidmv_dataset   # hi4d_static (~21 GB)
bash /path/to/tapvidmv_dataset/hi4d_static/pull_raw_hi4d_rgbs_and_calibration.sh --hi4d-link '<your Hi4D link>'
```

## 3. Procedural Data Generator (Perpetua)

To generate additional synthetic multi-view dynamic scenes with ground-truth 3D point tracks, camera poses, and depth, see the standalone **Perpetua** generator repository:

- **[github.com/J999UCL/perpetua](https://github.com/J999UCL/perpetua)**

## Dataset Format

For the exact on-disk directory layout and coordinate conventions, see [docs/DATA_FORMAT.md](../docs/DATA_FORMAT.md).
