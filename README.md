# MicroCrown

Official PyTorch implementation for:

> **Individualized 3D Dental Crown Reconstruction from Clinical CBCT Guided by Micro-CT**  
> Wenhui Tang, Xiaolong Guo, Ying Zhang, Yeyu Lin, Weitao Fu, Jiaxing Li, Qikui Zhu\*, Liuyan Meng\*  
> School and Hospital of Stomatology, Wuhan University (*Journal of Dental Research*, submitted 2026)

## Overview

**MicroCrown** is a Micro-CT-guided dual-scale continuous implicit signed-distance network (`10.75M` parameters; exact `10,748,370`) that reconstructs individualized 3D dental crowns across all permanent tooth types directly from **clinical CBCT** without *in vivo* training labels.

Key technical components implemented in this repository:
- **Micro-CT Supervision + Online Clinical CBCT Simulation** (`microcrown/physics_sim.py`): online physical synthesis across scanner attenuation regimes, anisotropic point-spread blur, noise, bias fields, metal-like streaks, tilted alveolar crests, coronal soft tissue, narrow FOV crops, adjacent teeth and occluding opposing crowns.
- **Four Realistic Clinical Coronal Defect Families** (`microcrown/clinical_defects.py`): Class I occlusal/lingual cavities, Class II proximal cavities (anterior Class III), occlusal cusp wear (anterior Class IV fractures) and extensive MOD deep caries (anterior incisal-third fractures).
- **Blind Root-Axis Localization & Sub-Coronal Normalization** (`eval_v52.py`, `microcrown/physics_sim.py`): blind native-millimeter mid-root and cervical reference-point estimation directly from post-defect CBCT foreground, paired with sub-coronal intensity normalization (*z* ≤ +1.2 mm) and a 1.5 mm Difference-of-Gaussians (DoG) filter sampled onto coarse (`64³`, 32 mm) and fine (`96³`, 24 mm) 5-channel grids.
- **Dual-Scale Residual Implicit Decoding & Equivariant Fairing** (`DualScaleDirectImplicitNetV2` in `microcrown/models.py`): coarse 3D ResUNet (`32³` *s*<sub>coarse</sub>) + fine multi-scale 3D ResEncoder + 3-block residual MLP with 4-band cylindrical Fourier positional encoding (`Δs_fine`), evaluated via 4-yaw grid-equivariant averaging (`0°, 90°, 180°, 270°`), isotropic Gaussian SDF fairing (`σ = 0.18 mm`), `160³` marching cubes and 15-iteration volume-preserving Taubin surface fairing (`2.85 s` decode / `3.16 s` end-to-end median single-GPU runtime).
- **Unified Three-Model Benchmark & Evaluation Suite** (`eval_v52.py`): benchmarks `PCA-SSM`, `DeepSDF` (both fitted via full 3D `SO(3)` alignment to CBCT-resolution single-tooth residual surfaces and decoded at `160³`) and `MicroCrown` across internal *ex vivo*, multicenter *in vivo* CBCT–Micro-CT (including pure rigid `SE(3)` sensitivity), five-fold ensembling, public full-arch CBCT–IOS (`441` anterior, premolar and molar teeth, `93` patients) and `±0.5 / ±1.0 mm` simulated clinical root-localization error sensitivity tests.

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
├── eval_v52.py              # Unified evaluator: internal, multicenter in vivo, ensemble, public CBCT-IOS & root-localization error sensitivity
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
# Train MicroCrown (Micro-CT supervision + clinical CBCT simulation)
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
# Internal ex vivo evaluation (Fold 0; arm in {arm1_ssm, arm5_deepsdf, arm4_direct_uct20})
python eval_v52.py --cohort internal --arm arm4_direct_uct20 --fold 0 \
  --run_dir runs/fold0 \
  --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json \
  --out_dir eval_internal_out

# Multicenter in vivo CBCT-Micro-CT evaluation (Fold 0)
python eval_v52.py --cohort external80 --arm arm4_direct_uct20 --fold 0 \
  --run_dir runs/fold0 \
  --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json \
  --ext_fg_masks /path/to/external80_pure_cbct_fg_masks.npz \
  --ext_nat_transforms /path/to/external80_native_cbct_transforms.npz \
  --out_dir eval_invivo_out

# Five-fold continuous SDF ensemble on multicenter in vivo cohort
python eval_v52.py --cohort ensemble --arm arm4_direct_uct20 \
  --runs_root runs --data_dir /path/to/paired_pack \
  --ext_fg_masks /path/to/external80_pure_cbct_fg_masks.npz \
  --ext_nat_transforms /path/to/external80_native_cbct_transforms.npz \
  --out_dir eval_ens5_out

# Public full-arch CBCT-IOS evaluation (441 unique teeth, 93 patients)
python eval_v52.py --cohort figshare --arm arm4_direct_uct20 --fold 0 \
  --run_dir runs/fold0 --data_dir /path/to/paired_pack \
  --fig_dir /path/to/public_fullarch_npz --out_dir eval_figshare_out

# Native-millimeter clinical root-localization error sensitivity (per-axis uniform +/-0.5 and +/-1.0 mm, 3 seeds)
python eval_v52.py --cohort anchor_perturb --arm arm4_direct_uct20 --fold 0 \
  --run_dir runs/fold0 --data_dir /path/to/paired_pack \
  --ext_fg_masks /path/to/external80_pure_cbct_fg_masks.npz \
  --ext_nat_transforms /path/to/external80_native_cbct_transforms.npz \
  --out_dir eval_perturb_out
```

## Architecture & Hyperparameter Reference

Exact implementation constants referenced from the Online Supplemental Appendix:

- **Blind Pure-CBCT Framing (`eval_v52.py`)**: Foreground principal axis oriented by arch (`-Z_RAS` maxillary, `+Z_RAS` mandibular); 0.5 mm axial bins of 90th-percentile intensity smoothed with `[0.25, 0.5, 0.25]`, traced apically to the 30% peak-to-floor drop minus 0.5 mm and blended `80/20` with class crown-height priors (`7.6` mm anterior, `6.4` mm premolar, `6.2` mm molar) to estimate `z_cerv`; anchors `p_cerv` and `p_mid` taken as foreground centroids within `±1.0` mm of `z_cerv` and `±1.2` mm of the midpoint between the 5th-percentile root apex and `z_cerv`.
- **Dual-Scale Grids & Online Simulation (`microcrown/physics_sim.py`)**: Coarse `64³` (`32 mm` centered at `[0, 0, 0] mm`) and fine `96³` (`24 mm` centered at `[0, 0, 2.5] mm`); anisotropic PSF blur `0.18–0.65 mm`; `35%` box-shift jitter (`±2.0 mm` lateral, `±0.8 mm` axial); `±0.90 mm` training anchor jitter (`4%` real intact control).
- **MicroCrown Network & Losses (`microcrown/models.py`, `train.py`)**: `64³` 3D ResUNet (`32–64–128–192` GroupNorm–SiLU encoder; `112–64` decoder producing `32³` `s_coarse` and 112-dim pooled vector) + `96³` ResEncoder (`32–64–128–160`; 384 trilinear features) + 3-block residual MLP (width `320`, `584`-dim input combining 384 fine, 64 coarse local, 112 coarse global, 5 raw fine channels, `s_coarse` and 18 cylindrical Fourier features at `{1, 2, 4, 8}π`). AdamW (`lr = 4e-4` cosine-annealed to `1e-5`, weight decay `1e-4`), 140 epochs × 384 scenes, batch size 4; `L_SDF,w` over 8,192 queries (`w = 4.5` defect `|s_gt| ≤ 1.8 mm`, `2.5` cervical margin, `1.6` crown near-surface, `1.0` elsewhere); `L_norm` over 768 crown queries (`3.0×` inside defect, finite-difference `ε = 0.08 mm`); `L_cf` over 2,048 shuffled queries within `|s_gt| ≤ 2.5 mm` (`30%` pairing rate).
- **Shape-Prior Comparator Fitting (`eval_v52.py`)**: Single-tooth Otsu residual mask anchored at `p_cerv` with 1-voxel surface erosion (and 2-voxel interior core erosion for DeepSDF). PCA-SSM (`48³`, 20 modes): 8-yaw initialization + 90 Adam steps (`lr = 0.04` pose, `0.08` weights; asymmetric Huber `β = 0.4`, interior cavity-floor weight `0.25`). DeepSDF (width `512`, `1.84M` params, 128-dim latent, `±3.0 mm` clamp, 1,200 epochs): 12-yaw initialization + 150 Adam steps (`lr = 0.022` pose, `0.004` latent; asymmetric Huber `β = 0.25` + core hinge + Gaussian latent prior).
- **Root-Localization Error Sensitivity (`eval_v52.py`)**: Independent per-axis uniform `±0.5` and `±1.0 mm` displacements (`uniform(-σ, +σ)` per XYZ coordinate, 3 deterministic seeds) applied to `p_mid` and `p_cerv` in native CBCT millimeters.

## Data Availability

- **Public Full-Arch CBCT–IOS Cohort**: Openly available under CC BY 4.0 via Figshare (`doi:10.6084/m9.figshare.26965903.v3`; Li 2024).
- **Institutional Paired CBCT–Micro-CT Cohorts & Pretrained Weights**: Institutional *ex vivo* and multicenter *in vivo* scans cannot be shared publicly due to hospital ethics and patient privacy restrictions. Summary source tables are provided in the Online Supplemental Source Data, and trained model weights are available from the corresponding authors upon reasonable academic request.

## License

This codebase is released under the MIT License. See [LICENSE](LICENSE) for details.
