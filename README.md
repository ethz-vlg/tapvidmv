# TAPVid-MV: A Benchmark for Tracking Any Point in 3D Across Multiple Views

<p align="center">
  <a href="https://arxiv.org/abs/2609.01899"><img src="https://img.shields.io/badge/arXiv-2609.01899-b31b1b.svg" alt="arXiv"></a>
  <a href="https://tapvidmv.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://github.com/J999UCL/perpetua"><img src="https://img.shields.io/badge/Generator-Perpetua-green.svg" alt="Perpetua Data Generator"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
</p>

**TAPVid-MV** is a benchmark for **long-term 3D point tracking across multiple synchronized camera views under camera motion and changing camera layouts**, extending [TAP-Vid3D](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d) to the multi-view setting.

It contains **228 human-verified sequences**, **964 calibrated camera streams**, and **64,811 3D point tracks** spanning seven diverse indoor, outdoor, and synthetic subsets. By evaluating both **tracking** ($\delta^{3\text{D}}_Q$, $\delta^{3\text{D}}_N$, $\delta^{3\text{D}}_W$) and **reconstruction quality** (depth, intrinsics, camera poses) on the same sequences, TAPVid-MV separates correspondence errors from geometry errors.

---

## Benchmark Overview

> **License:** TAPVid-MV is released for **non-commercial research use only** ([CC BY-NC 4.0](LICENSE)). Use of each subset is also subject to its underlying source dataset's license terms.

| Subset | Domain | Views | Sequences | Hosting |
|---|---|---:|---:|---|
| **DROID** | Robot manipulation | 3 | 50 | `data/download_tapvidmv.sh` |
| **EgoExo4D** | Sporting activities | 3 | 18 | `data/download_tapvidmv.sh` |
| **Harmony4D** | Close human interaction | 4 | 19 | `data/download_tapvidmv.sh` |
| **PACE** | Tabletop objects | 3 | 24 | `data/download_tapvidmv.sh` |
| **Hi4D** | Two-person interaction | 8 | 46 | ETH Zurich AIT *(coming soon · [details](data/README.md))* |
| **Waymo** | Autonomous driving | 3 | 50 | `data/download_tapvidmv.sh` |
| **Perpetua** | Synthetic procedural scenes | 4 | 21 | `data/download_tapvidmv.sh` · [Generator](https://github.com/J999UCL/perpetua) |

---

## Quick Start

### 1. Install

```bash
mkdir -p tapvidmv_workspace && cd tapvidmv_workspace
git clone https://github.com/ethz-vlg/tapvidmv.git
cd tapvidmv

conda create -y -n tapvidmv python=3.12.3
conda activate tapvidmv

python -m pip install --upgrade pip wheel setuptools
python -m pip install --index-url https://download.pytorch.org/whl/cu129 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
python -m pip install -r requirements.txt
```

### 2. Download the Dataset

```bash
# Download the 6 GCS-hosted splits into ../tapvidmv_dataset
bash data/download_tapvidmv.sh

# Or fetch a single split to try things out quickly (e.g. Perpetua)
bash data/download_tapvidmv.sh --splits perpetua
```

See **[data/README.md](data/README.md)** for Hi4D / Hi4D-static download instructions and the **[Perpetua procedural data generator](https://github.com/J999UCL/perpetua)**.

### 3. Run a Baseline Predictor

Run from the workspace parent directory (`tapvidmv_workspace/`):

```bash
python -m tapvidmv.run_predictor \
  --predictor reconstruction__cotracker3_online__vggt_omega \
  --tapvidmv_dir tapvidmv_dataset \
  --tapvidmv_predictions tapvidmv_predictions/reconstruction__cotracker3_online__vggt_omega \
  --data_sources_to_predict perpetua
```

See **[docs/BASELINES.md](docs/BASELINES.md)** for cloning upstream baseline repos, downloading checkpoints, and verifying `sha256` checksums for all 30+ baselines.

### 4. Evaluate & Visualize

```bash
python -m tapvidmv.evaluation.evaluate_model \
  --tapvidmv_dir tapvidmv_dataset \
  --tapvidmv_predictions tapvidmv_predictions/reconstruction__cotracker3_online__vggt_omega \
  --preview_root tapvidmv_predictions/previews \
  --data_sources_to_evaluate perpetua \
  --depth_scalings median_on_queries,median \
  --world_scalings median,median_on_queries
```

You can also inspect sequences interactively via [visualize_tracks.py](visualize_tracks.py) or the notebooks in [notebooks/](notebooks/).

---

## Repository Structure

```text
tapvidmv/
├── data/                         # Dataset download & export normalization scripts
│   ├── download_tapvidmv.sh      # Resumable parallel downloader for GCS splits
│   ├── fix_bucket_exports.py     # Float32 camera dtype normalizer (PACE)
│   └── README.md                 # Full download guide (GCS, Hi4D, Perpetua)
├── docs/                         # Detailed documentation
│   ├── BASELINES.md              # 30+ baseline setup, checkpoints & depth-source study
│   ├── DATA_FORMAT.md            # On-disk dataset layout & prediction contract
│   └── EVALUATION.md             # Evaluation protocol, metrics & report generation
├── evaluation/                   # Multi-view 3D/2D tracking & reconstruction metrics
│   ├── evaluate_model.py         # Main evaluation driver
│   ├── metrics.py                # Camera-space 3D metrics (Q, N)
│   ├── world_metrics.py          # World-space 3D metrics (W, EPE)
│   ├── reconstruction_metrics.py # Depth, pose, intrinsics & point-map diagnostics
│   └── tapvid2d_metrics.py       # Official TAP-Vid 2D metrics
├── predictors/                   # Predictor interface & reconstruction-conditioned wrappers
├── tapvidmv_baselines/           # Baseline adapters (MVTracker, MV-TAP, V-DPM, OmniX, 4RC, L4P, LAPA, ...)
├── splits/                       # Official evaluation sequence lists per subset
├── scripts/                      # Parallel runner, HTML report & comparison-video builders
├── notebooks/                    # Interactive ground-truth & prediction visualization notebooks
├── tests/                        # Unit tests for dataset invariants, metrics & wrappers
├── dataloading.py                # Unified sequence loader & benchmark preprocessing
├── run_predictor.py              # Predictor CLI entry point
└── visualize_tracks.py           # Rerun 3D track visualization helper
```

---

## Documentation & Related Resources

- **Paper:** [TAPVid-MV on arXiv (`2609.01899`)](https://arxiv.org/abs/2609.01899)
- **Project Page:** [tapvidmv.github.io](https://tapvidmv.github.io/)
- **Perpetua Synthetic Data Generator:** [github.com/J999UCL/perpetua](https://github.com/J999UCL/perpetua)
- **Guides:** [Data Download](data/README.md) · [Dataset & Prediction Format](docs/DATA_FORMAT.md) · [Evaluation & Metrics](docs/EVALUATION.md) · [Baseline Setup & Checkpoints](docs/BASELINES.md)

---

## Citation

If you find TAPVid-MV useful in your research, please cite:

```bibtex
@article{koppula2026tapvidmv,
  title   = {{TAPVid-MV}: A Benchmark for Tracking Any Point in 3D Across Multiple Views},
  author  = {Koppula, Skanda and Raji\v{c}, Frano and Rahman, Abdullah Faiz Ur and Yang, Yi and Rocco, Ignacio and Thakwani, Jeet and Kabra, Rishabh and Zisserman, Andrew and Carreira, Joao and Tang, Siyu and Doersch, Carl and Brostow, Gabriel},
  journal = {arXiv preprint arXiv:2609.01899},
  year    = {2026}
}
```

---

## License

This repository and original TAPVid-MV annotations are released for **non-commercial research use only** under [CC BY-NC 4.0](LICENSE). Use of each benchmark subset is additionally governed by the license terms of its underlying source dataset (DROID, EgoExo4D, Harmony4D, PACE, Hi4D, Waymo, and Perpetua); see [LICENSE](LICENSE) for details.
