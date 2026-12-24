# Baseline Setup & Checkpoints

All external baseline repositories are cloned as siblings of `tapvidmv/`, and checkpoints are stored in a sibling `checkpoints/` directory:

```text
workspace/
├── tapvidmv/            # this repository
├── tapvidmv_dataset/    # benchmark data (see data/README.md)
├── tapvidmv_predictions/
├── checkpoints/         # downloaded model weights
└── <baseline_repos>/    # sibling upstream repos below
```

## 1. Base Environment

```bash
mkdir -p /path/to/workspace && cd /path/to/workspace
git clone https://github.com/ethz-vlg/tapvidmv.git
cd tapvidmv

conda create -y -n tapvidmv python=3.12.3
conda activate tapvidmv

python -m pip install --upgrade pip wheel setuptools
python -m pip install --index-url https://download.pytorch.org/whl/cu129 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
python -m pip install -r requirements.txt
python -m pip install "huggingface_hub[hf_xet]"
cd ..
```

## 2. Clone Upstream Baselines & Download Checkpoints

Run from `/path/to/workspace` (the parent directory containing `tapvidmv/`):

```bash
mkdir -p checkpoints
git lfs install

# MV-TAP
git clone https://github.com/cvlab-kaist/MV-TAP.git MV-TAP
git -C MV-TAP checkout f5c2e70c3659a53f8afccb9502d3030124d5388d
gdown 1sCml0BL6VQGy-MGgpidz2-BdymAJhboU -O checkpoints/mvtap.ckpt

# VGGT-Omega (gated on Hugging Face: accept terms at https://huggingface.co/facebook/VGGT-Omega, then `hf auth login`)
git clone https://github.com/facebookresearch/vggt-omega.git vggt-omega
git -C vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt \
  --revision 05654241adc2f218dfb089c373a011f8a7040576 \
  --local-dir checkpoints

# VGGT (plain, for the depth-source study; uses the pinned vggt pip install from V-DPM below)
wget -O checkpoints/vggt_1b.pt \
  https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt

# Pi3 and Pi3X (depth-source study)
git clone https://github.com/yyfz/Pi3.git Pi3
git -C Pi3 checkout 9fa3ddb3f8d53041f8b2738df404f62223bbaa7b
wget -O checkpoints/pi3.safetensors \
  https://huggingface.co/yyfz233/Pi3/resolve/main/model.safetensors
wget -O checkpoints/pi3x.safetensors \
  https://huggingface.co/yyfz233/Pi3X/resolve/main/model.safetensors

# DUSt3R (depth-source study)
git clone --recursive https://github.com/naver/dust3r.git dust3r
git -C dust3r checkout 4c24a6ebf04809f2cfe59915e51779c8984aaa40
git -C dust3r submodule update --init --recursive
python -m pip install roma
mkdir -p checkpoints/dust3r_512_dpt
wget -O checkpoints/dust3r_512_dpt/model.safetensors \
  https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt/resolve/main/model.safetensors
wget -O checkpoints/dust3r_512_dpt/config.json \
  https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt/resolve/main/config.json

# V-DPM
git clone https://github.com/eldar/vdpm.git vdpm
git -C vdpm checkout 5e2a57cf6007dfb0511a8b396a0805089b9edcc4
git -C vdpm apply ../tapvidmv/tapvidmv_baselines/vdpm/upstream.patch
python -m pip install --no-deps \
  'git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce#egg=vggt'
wget -O checkpoints/vdpm_model.pt \
  https://huggingface.co/edgarsucar/vdpm/resolve/main/model.pt

# St4RTrack
git clone https://github.com/HavenFeng/St4RTrack.git St4RTrack
git -C St4RTrack checkout 0f9a3f44a7ebac76600cd31ec9eea5228ad7db91
python -m pip install evo==1.34.2 pyro-ppl
evo_config set plot_backend Agg
hf download yupengchengg147/St4RTrack config.json model.safetensors \
  --local-dir checkpoints/st4rtrack_seq

# MVTracker
wget -O checkpoints/mvtracker_200000_june2025.pth \
  https://huggingface.co/ethz-vlg/mvtracker/resolve/c8ca7b7e472ebd872f881dcf386a8099da4e2098/mvtracker_200000_june2025.pth
wget -O checkpoints/mvtracker_200000_june2025_cleandepth.pth \
  https://huggingface.co/ethz-vlg/mvtracker/resolve/c8ca7b7e472ebd872f881dcf386a8099da4e2098/mvtracker_200000_june2025_cleandepth.pth
wget -O checkpoints/spatracker_monocular_original-authors-ckpt.safetensors \
  https://huggingface.co/ethz-vlg/mvtracker/resolve/010d5d114e860aae6b2568104927b636cdca01bc/baselines/spatracker_monocular_original-authors-ckpt.safetensors

# LocoTrack
git clone https://github.com/cvlab-kaist/locotrack.git locotrack
git -C locotrack checkout 3385a233a270160b253a69050c6a3934527f7775
find locotrack/locotrack_pytorch -type f -name "*.py" \
  -exec sed -i 's/\bimport models\b/import locotrack_pytorch.models/g' {} \;
find locotrack/locotrack_pytorch -type f -name "*.py" \
  -exec sed -i 's/\bfrom models\b/from locotrack_pytorch.models/g' {} \;

# SceneTracker
git clone https://github.com/wwsource/SceneTracker.git scenetracker
git -C scenetracker checkout da3420a1597fe894a575d3b46b94862e73463d5d
wget -O checkpoints/scenetracker-odyssey-200k.pth \
  https://huggingface.co/wwcreator/SceneTracker/resolve/a55625022f202760aba691e1826f953f8ea0da18/scenetracker-odyssey-200k.pth

# DELTA / DenseTrack3D
git clone --recursive https://github.com/snap-research/DELTA_densetrack3d.git delta
git -C delta checkout 3367cda1c74d19e73296165f9826b213211678dd
git -C delta submodule update --init --recursive
gdown --fuzzy https://drive.google.com/file/d/18d5M3nl3AxbG4ZkT7wssvMXZXbmXrnjz/view?usp=sharing \
  -O checkpoints/densetrack3d.pth

# TAPIP3D
git clone https://github.com/zbw001/TAPIP3D.git tapip3d
git -C tapip3d checkout 9359ae236f16a58a103dc1c55ad1919360dc6f8b
git -C tapip3d submodule update --init --recursive
(
  cd tapip3d/third_party/pointops2
  LIBRARY_PATH="${CONDA_PREFIX}/lib:${LIBRARY_PATH:-}" python setup.py install
)
wget -O checkpoints/tapip3d_final.pth \
  https://huggingface.co/zbww/tapip3d/resolve/08730a588204f258f7a86530df15b2a6426e5f5b/tapip3d_final.pth

# SpatialTrackerV2
git clone https://github.com/henry123-boy/SpaTrackerV2.git spatialtrackerv2
git -C spatialtrackerv2 checkout 1673230
git -C spatialtrackerv2 submodule update --init --recursive
sed -i 's/(torch.det(R) - 1).abs().max() < 1e-3/(torch.det(R) - 1).abs().max() < 5e-3/' \
  spatialtrackerv2/models/SpaTrackV2/models/tracker3D/spatrack_modules/utils.py

# Any4D
git clone https://github.com/Any-4D/Any4D.git Any4D
git -C Any4D checkout aa9f1b0d7ecdf44a6ef8cef93387be0093bdd497
python -m pip install --no-deps \
  'git+https://github.com/JayKarhade/UniCeption.git@fc4b1f175c141500a2150e209dba286e6b82e2cf#egg=uniception'
wget -O checkpoints/any4d_4v_combined.pth \
  https://huggingface.co/airlabshare/any4d-checkpoint/resolve/43ea0fc95dc802c7b75a68ab7fc995762dfac700/any4d_4v_combined.pth

# AllTracker
git clone https://github.com/aharley/alltracker.git alltracker
git -C alltracker checkout e7553135e7b361590dbccd10e2b274b024f41cd6
wget -O checkpoints/alltracker_e755313.pth \
  https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth

# CoWTracker (needs xformers matching torch)
git clone https://github.com/facebookresearch/cowtracker.git cowtracker
git -C cowtracker checkout 1454f20045d3b514e5b8417907152677f3dba621
git -C cowtracker submodule update --init --recursive
wget -O checkpoints/cowtracker_model.pth \
  https://huggingface.co/facebook/cowtracker/resolve/main/cowtracker_model.pth

# TAPIR / BootsTAPIR / TAPNext++
git clone https://github.com/google-deepmind/tapnet.git tapnet
git -C tapnet checkout c2cbab81cc06092b5f05bfe2da7bfec54e2079c9
python -m pip install dm-tree
wget -O checkpoints/tapnet_tapir_checkpoint_panning.pt \
  https://storage.googleapis.com/dm-tapnet/tapir_checkpoint_panning.pt
wget -O checkpoints/tapnet_bootstapir_checkpoint_v2.pt \
  https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt
wget -O checkpoints/tapnet_tapnextpp_ckpt.pt \
  https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt

# TAPTRv3 (requires compiled deformable-attention extension)
git clone https://github.com/IDEA-Research/TAPTR.git taptr
git -C taptr checkout a05a084dcea757dc1b4236d07cfb4dee2af0cf3b
python -m pip install beartype
sed -i -E 's/([A-Za-z_]+)\.type\(\)\.is_cuda\(\)/\1.is_cuda()/g; s/(AT_DISPATCH_FLOATING_TYPES(_AND_HALF)?)\(value\.type\(\),/\1(value.scalar_type(),/g' \
  taptr/models/dino/ops/src/cuda/ms_deform_attn_cuda.cu
(
  cd taptr/models/dino/ops
  TORCH_CUDA_ARCH_LIST="9.0" python -m pip install --no-build-isolation .
)
gdown 1frPX9R_nKDG8FmL-vH6l_2HsJfhvEjtg -O checkpoints/taptrv3_resnet18_384x512.pth

# DOT
git clone https://github.com/16lemoing/dot.git dot
git -C dot checkout 8c6ef1e1521eff9df8c7030f10adc57a4cddee13
python -m pip install einshape
wget -O checkpoints/dot_cvo_raft_patch_8.pth \
  https://huggingface.co/16lemoing/dot/resolve/main/cvo_raft_patch_8.pth
wget -O checkpoints/dot_movi_f_cotracker2_patch_4_wind_8.pth \
  https://huggingface.co/16lemoing/dot/resolve/main/movi_f_cotracker2_patch_4_wind_8.pth
wget -O checkpoints/dot_movi_f_raft_patch_4_alpha.pth \
  https://huggingface.co/16lemoing/dot/resolve/main/movi_f_raft_patch_4_alpha.pth

# Track-On-R (dedicated env: gated DINOv3 backbone + mmcv with deformable-attn ops)
git clone https://github.com/gorkaydemir/track_on.git track_on
git -C track_on checkout 7e838e84ae6accf02294752da9e9fe25ec5835c4
wget -O checkpoints/track_on_r_dinov3.pt \
  "https://huggingface.co/gorkaydemir/track_on_r/resolve/main/track_on_r.pt"

# MegaFlow
git clone https://github.com/cvg/megaflow.git megaflow
git -C megaflow checkout ee5b61813db0a76ac0db9034899aade72a0d230c
wget -O checkpoints/megaflow-track.safetensors \
  https://huggingface.co/Kristen-Z/MegaFlow/resolve/main/megaflow-track.safetensors

# PIPs / PIPs++ (fetch reference models per each repo's get_reference_model.sh)
git clone https://github.com/aharley/pips.git pips
git -C pips checkout a05a120bd3896eeb1ab28346c00e78543ff83df5
git clone https://github.com/aharley/pips2.git pips2
git -C pips2 checkout 8b5bd9ecb27274f76f75fcaeff0dbdf13de0b977

# L4P
git clone https://github.com/NVlabs/L4P.git L4P
git -C L4P checkout 8701a4ba8f216ffd80a626b630d421d968afebc8
gdown 1jN3VHBeDoYWZHFMT7VXV2tVmfadR7WgI -O checkpoints/l4p_depth_flow_2d3dtrack_camray_dynseg_v1.ckpt

# OmniX (dedicated env: torch 2.4.0+cu124, python 3.10; see tapvidmv_baselines/omnix/wrapper.py)
git clone https://github.com/yanqinJiang/OmniX.git OmniX
git -C OmniX checkout 5c6c8928f85552d78bb80cd8b9bbc36f7b4987db
mkdir -p checkpoints/omnix
wget -O checkpoints/omnix/eccv_release.ckpt \
  https://huggingface.co/yanqinJiang/omnix/resolve/main/eccv_release.ckpt

# 4RC
git clone https://github.com/Luo-Yihang/4RC 4RC
git -C 4RC checkout a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a
hf download Luo-Yihang/4RC model.safetensors --local-dir checkpoints/4rc

# LAPA
python -m pip install transformers
git clone https://github.com/ostadabbas/Look-Around-and-Pay-Attention-LAPA- LAPA
git -C LAPA checkout 30012d6b1be7d658abdfe945f716e7619aff0a12
mkdir -p checkpoints/lapa
curl -L -o checkpoints/lapa/lapa_joint.pt \
  https://huggingface.co/bishoygaloaa/LAPA-Joint/resolve/0cce9285a629fb05a843edd690d38ca4107de177/lapa.pt
```

## 3. Checkpoint Verification (`sha256sum`)

```bash
sha256sum -c <<'EOF'
33d3eb652d8571a988807161b513f10c0d768bbb71cdfe51741ea63bf2cb4b05  checkpoints/4rc/model.safetensors
57ee94f1e76811a2145d3a6c715419d3e2ce12151de744820e955acf27e1b76a  checkpoints/lapa/lapa_joint.pt
871638d02bf8591ccb24de9da28bf862a0c1fa10a8640442e76cb58face343ed  checkpoints/omnix/eccv_release.ckpt
a9811f8815ebcc55b3f1676b529cd77d69ffdae9c8ce549427580c84f2fa6e1b  checkpoints/l4p_depth_flow_2d3dtrack_camray_dynseg_v1.ckpt
ffd9ebcfb6d206d594b646999a150540f92c049cf9b2bf940facf7123f62aa1d  checkpoints/alltracker_e755313.pth
5b46c6dac1d9f9f5944371176f5aedec13522db4ea86d998f3445b0fd37ab784  checkpoints/cowtracker_model.pth
628611c656b3bd65d4a70fbf5526b62afe82d1b085ce6044685287fb78509daa  checkpoints/tapnet_tapir_checkpoint_panning.pt
8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b  checkpoints/tapnet_bootstapir_checkpoint_v2.pt
cb96a43444ccb4fbdb25d800b88c7ba196179a526e78f01b021a16b1c1eff6da  checkpoints/tapnet_tapnextpp_ckpt.pt
6e78f80aff19b441aaa119b53933f54b7c7212640fd56bb19507627cc63f901a  checkpoints/taptrv3_resnet18_384x512.pth
c1422383b0e61f3c8543c4bedf6c64087675421cc37616a60faa580bbadddc51  checkpoints/dot_cvo_raft_patch_8.pth
89e7585d3e95d6e2bc4ff74ce072a98f70377047e669d44fa0b5c01311d4f54c  checkpoints/dot_movi_f_cotracker2_patch_4_wind_8.pth
ae2b478a99f1948384c237f0935eff2a61be4f7b36493c922b2fb5223117fb9  checkpoints/dot_movi_f_raft_patch_4_alpha.pth
8754dc92c12547f48874fcfb250a0cd914961d26ff561430f8e05d50945f7248  checkpoints/pips_reference_model-000200000.pth
74dd05ba7f85a34784851f50fede610a99f9acdeb20620b134596837021de3d1  checkpoints/pips2_reference_model-000200000.pth
a77165e6e84b8c4ffe735a6da5fb8554bcd616bb522a3a911fae22abe9f2e214  checkpoints/track_on_r_dinov3.pt
e6ee39b878add33b21cfd0556ac426583748e74c314641f24e5907456957bd72  checkpoints/megaflow-track.safetensors
1294f213611acbf0807b3395e5e72d78d72bf429c6dfbb7cb15b9bf0fc05a894  checkpoints/mvtap.ckpt
c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934  checkpoints/vggt_omega_1b_512.pt
d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0  checkpoints/vggt_1b.pt
33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d  checkpoints/pi3.safetensors
69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a  checkpoints/pi3x.safetensors
7c300a89534113436bde52732d3151212bcbd90f0aa3c8d1496f86d84bfe4b42  checkpoints/dust3r_512_dpt/model.safetensors
ccf72c8681e15b74817d67a0433221e32ff34569beb6f028f18849d3f19f66d3  checkpoints/mvtracker_200000_june2025.pth
fd926e008e9bb1be01a8d4c2fc3ed8695958cc82bf4749655fcac8e37fe7d531  checkpoints/mvtracker_200000_june2025_cleandepth.pth
5f978ba853b3f3461a7bf95a5a9923732f89962646135e1bfd9e05fa8b70db1c  checkpoints/spatracker_monocular_original-authors-ckpt.safetensors
7da306765904ec0b02e9cc8a33406250818680a1ad0b63384ae73cd58d4ef6cc  checkpoints/densetrack3d.pth
7dad8d8647b89daee835d81dc59b13331ded0729127f423875ca6ace06673351  checkpoints/scenetracker-odyssey-200k.pth
3a9514d526559838e6158360af2b857da596d064b06a94fae7fd3b85134b2b1e  checkpoints/tapip3d_final.pth
e78d2ef25f506d262b8b70383a142373940f8c65754e95c4bda6b87d4d06ed85  checkpoints/any4d_4v_combined.pth
63c0d33dddc44db66d1dd7df99546fc219f05fe13acce46d1849c60c0c4c72ca  checkpoints/st4rtrack_seq/config.json
ba6d8afc4b65789c12f30dceb66ef9c6076c3a72deeff22024380c7883f1a007  checkpoints/st4rtrack_seq/model.safetensors
EOF
```

## 4. Running Predictors & Depth-Source Study

Run any baseline with `run_predictor.py` (or across multiple GPUs with `scripts/run_parallel_predictor.py`):

```bash
python -m tapvidmv.run_predictor \
  --predictor reconstruction__cotracker3_online__vggt_omega \
  --tapvidmv_dir tapvidmv_dataset \
  --tapvidmv_predictions tapvidmv_predictions/reconstruction__cotracker3_online__vggt_omega \
  --data_sources_to_predict droid,egoexo4d,harmony4d,pace,hi4d,waymo,perpetua
```

### Depth-Source Study

Shared per-sequence reconstructions are cached under `_reconstruction_cache/<source>/`. Swap the reconstruction suffix (`vggt_omega`, `vggt`, `pi3`, `pi3x`, `dust3r`) for any reconstruction-conditioned tracker, e.g.:

- `reconstruction__cotracker3_online__<source>`
- `reconstruction__tapip3d__<source>`
- `reconstruction__mvtap_oracle_multitimestep_query__<source>`
- `reconstruction__mvtracker__<source>`

Note: `reconstruction__mvtap_oracle_multiview_query__<source>` is restricted to splits with at most 4 views (it does not run on 8-view Hi4D).
