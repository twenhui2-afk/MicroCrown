# MicroCrown

Official PyTorch implementation for:

> **Individualized 3D Dental Crown Reconstruction from Clinical CBCT Guided by Micro-CT**  
> Wenhui Tang, Xiaolong Guo, Ying Zhang, Yeyu Lin, Weitao Fu, Jiaxing Li, Qikui Zhu\*, Liuyan Meng\*  
> School and Hospital of Stomatology, Wuhan University (*Journal of Dental Research*, submitted 2026)

## Overview

**MicroCrown** is a dual-scale continuous implicit signed-distance network (`10.75M` parameters; exact `10,748,370`) that reconstructs individualized 3D dental crowns directly from **unsegmented clinical CBCT** across all permanent tooth types without *in vivo* training labels.

Key technical components implemented in this repository:
- **20 µm Micro-CT Supervision + Online Clinical CBCT Simulation** (`microcrown/physics_sim.py`): online physical synthesis across scanner attenuation regimes, anisotropic point-spread blur, noise, bias fields, metal-like streaks, tilted alveolar crests, coronal soft tissue, narrow FOV crops, adjacent teeth and occluding opposing crowns.
- **Four Realistic Clinical Coronal Defect Families** (`microcrown/clinical_defects.py`): Class I occlusal/lingual cavities, Class II proximal cavities (anterior Class III), occlusal cusp wear (anterior Class IV fractures) and extensive MOD deep caries (anterior incisal-third fractures).
- **Pure-CBCT Two-Anchor Framing & Sub-Coronal Normalization** (`eval_v52.py`, `microcrown/physics_sim.py`): blind native-millimeter root–cervical anchor estimation directly from post-defect CBCT foreground, paired with sub-coronal intensity normalization (*z* ≤ +1.2 mm) and a 1.5 mm Difference-of-Gaussians (DoG) filter sampled onto coarse (`64³`, 32 mm) and fine (`96³`, 24 mm) 5-channel grids.
- **Dual-Scale Residual Implicit Decoding & Equivariant Fairing** (`DualScaleDirectImplicitNetV2` in `microcrown/models.py`): coarse 3D ResUNet (`32³` *s*<sub>coarse</sub>) + fine multi-scale 3D ResEncoder + 3-block residual MLP with 4-band cylindrical Fourier positional encoding (`Δs_fine`), evaluated via 4-yaw grid-equivariant averaging (`0°, 90°, 180°, 270°`), isotropic Gaussian SDF fairing (`σ = 0.18 mm`), `160³` marching cubes and 15-iteration volume-preserving Taubin surface fairing (`2.85 s` decode / `3.16 s` end-to-end median single-GPU runtime).
- **Unified Three-Model Benchmark & Evaluation Suite** (`eval_v52.py`): benchmarks `PCA-SSM`, `DeepSDF` (both fitted via full 3D `SO(3)` alignment to CBCT-resolution single-tooth residual surfaces and decoded at `160³`) and `MicroCrown` across internal *ex vivo*, multicenter *in vivo* CBCT–Micro-CT (including pure rigid `SE(3)` sensitivity), five-fold ensembling, deduplicated full-arch public CBCT–IOS (`441` unique teeth, `93` patients) and `±0.5 / ±1.0 mm` native-millimeter root-anchor perturbation tests.

## Repository Structure

```text
MicroCrown/
├── microcrown/
│   ├── models.py            # DualScaleDirectImplicitNetV2 (10.75M), FoldPCASSMBaseline, DeepSDFAutoDecoder
│   ├── physics_sim.py       # Two-anchor normalization (z <= +1.2 mm), 1.5 mm DoG, online clinical CBCT simulator
│   ├── geometry.py          # 3D mesh utilities and removed crown patch D extraction
│   ├── defects.py           # Canonical defect specs and tooth-class helpers
│   ├── clinical_defects.py  # Four clinical coronal defect families (C1-C4)
│   └── metrics.py           # Missing-surface ASD, landmarks F1/shift, homologous sections, 2D Lateral P95
├── train.py                 # Train MicroCrown (arm4_direct_uct20) or per-class 20-mode PCA-SSM (arm1_ssm)
├── train_deepsdf.py         # Train auto-decoder DeepSDF comparator on identical Micro-CT query banks
├── eval_v52.py              # Unified evaluator: internal, multicenter in vivo, ensemble, public CBCT-IOS & anchor perturbation
├── infer_single_tooth.py    # Standalone single-tooth clinical CBCT inference demo (.nii.gz -> .obj)
├── requirements.txt
└── LICENSE
```

## Installation

```bash
conda create -n microcrown python=3.10 -y
conda activate microcrown
pip install -r requirements.txt
```

## Usage

### 1. Training (Default: 140 Epochs, 384 Scenes/Epoch, Batch Size 4)

```bash
# Train MicroCrown (20 um Micro-CT supervision + clinical CBCT simulation)
python train.py \
  --data_dir /path/to/paired_pack \
  --split_json /path/to/internal248_5fold_split.json \
  --out_dir runs/fold0 \
  --arm arm4_direct_uct20 \
  --fold 0 \
  --verify_two_phantom

# Fit fold-specific 20-mode PCA-SSM prior on the identical split:
python train.py \
  --data_dir /path/to/paired_pack \
  --split_json /path/to/internal248_5fold_split.json \
  --out_dir runs/fold0 \
  --arm arm1_ssm \
  --fold 0
```

### 2. DeepSDF Auto-Decoder Comparator

```bash
python train_deepsdf.py \
  --data_dir /path/to/paired_pack \
  --split_json /path/to/internal248_5fold_split.json \
  --out_dir runs/deepsdf_f0 \
  --fold 0 \
  --epochs 1200
```

### 3. Single-Tooth Clinical CBCT Inference

```bash
python infer_single_tooth.py \
  --cbct_nii /path/to/clinical_cbct.nii.gz \
  --p_mid 12.4,-8.2,-6.5 \
  --p_cerv 12.1,-8.0,0.0 \
  --ckpt /path/to/ckpt_arm4_direct_uct20_fold0.pt \
  --out_obj reconstructed_crown.obj
```

### 4. Unified Evaluation Across Internal, Multicenter *In Vivo*, Ensemble, Public Full-Arch and Perturbation Benchmarks

```bash
# Multicenter in vivo CBCT-Micro-CT evaluation (Fold 0; arm in {arm1_ssm, arm5_deepsdf, arm4_direct_uct20})
python eval_v52.py --cohort external80_invivo --arm arm4_direct_uct20 --fold 0 \
  --ckpt runs/fold0/ckpt_arm4_direct_uct20_fold0.pt \
  --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json \
  --native_meta_npz /path/to/external80_native_cbct_meta.npz --out_dir eval_out

# Five-fold continuous SDF ensemble on multicenter in vivo cohort
python eval_v52.py --cohort external80_invivo --arm arm4_direct_uct20 --ens5 \
  --runs_root runs --data_dir /path/to/paired_pack \
  --split_json /path/to/internal248_5fold_split.json \
  --native_meta_npz /path/to/external80_native_cbct_meta.npz --out_dir eval_ens5_out

# Deduplicated public full-arch CBCT-IOS evaluation (441 unique teeth, 93 patients)
python eval_v52.py --cohort figshare_clean --arm arm4_direct_uct20 --fold 0 \
  --ckpt runs/fold0/ckpt_arm4_direct_uct20_fold0.pt \
  --fig_dir /path/to/public_fullarch_npz --out_dir eval_figshare_out

# Native-millimeter root-anchor rigid perturbation sensitivity (+/-0.5 and +/-1.0 mm, 3 seeds)
python eval_v52.py --cohort anchor_perturb --arm arm4_direct_uct20 --fold 0 \
  --ckpt runs/fold0/ckpt_arm4_direct_uct20_fold0.pt \
  --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json \
  --native_meta_npz /path/to/external80_native_cbct_meta.npz --out_dir eval_perturb_out
```

## Data Availability

- **Public Full-Arch CBCT–IOS Cohort**: Openly available under CC BY 4.0 via Figshare (`doi:10.6084/m9.figshare.26965903.v3`; Li 2024).
- **Institutional Paired CBCT–Micro-CT Cohorts & Pretrained Weights**: Institutional *ex vivo* and multicenter *in vivo* scans are subject to hospital ethics governance and cannot be distributed publicly. Trained model weights, five-fold splits and summary source workbooks are available from the corresponding authors upon reasonable academic request.

## License

This codebase is released under the MIT License. See [LICENSE](LICENSE) for details.
