# MicroCrown

Official PyTorch implementation for:

> **Individualized 3D Dental Crown Reconstruction from Clinical CBCT Guided by Micro-CT**  
> Wenhui Tang, Xiaolong Guo, Ying Zhang, Yeyu Lin, Weitao Fu, Jiaxing Li, Qikui Zhu\*, Liuyan Meng\*  
> School and Hospital of Stomatology, Wuhan University (*Journal of Dental Research*, submitted 2026)

## Overview

**MicroCrown** is a dual-scale continuous implicit signed-distance network (`10.75M` parameters; exact `10,748,370`) that reconstructs individualized 3D dental crowns directly from **unsegmented clinical CBCT** across all permanent tooth types without *in vivo* training labels.

Key technical components implemented in this repository:
- **20 µm Micro-CT Cross-Modal Supervision + Clinical CBCT Simulation** (`microcrown/physics_sim.py`): online physical synthesis across scanner attenuation regimes, anisotropic point-spread blur, noise, bias fields, metal-like streaks, tilted alveolar crests, coronal soft tissue, narrow FOV crops, adjacent teeth and occluding opposing crowns.
- **Zero-Leakage Two-Anchor Root–Cervical Normalization** (`normalize_cbct_two_anchor` in `microcrown/physics_sim.py`): strictly computed at *z* ≤ +1.2 mm below the crown, paired with a 1.5 mm Difference-of-Gaussians (DoG) filter and sampled onto coarse (`64³`, 32 mm) and fine (`96³`, 24 mm) 5-channel grids.
- **Dual-Scale Residual Implicit Decoding** (`DualScaleDirectImplicitNetV2` in `microcrown/models.py`): coarse 3D ResUNet (`32³` *s*<sub>coarse</sub>) + fine multi-scale 3D ResEncoder + 3-block residual MLP with 4-band cylindrical Fourier positional encoding (`Δs_fine`), extracted at `160³` resolution via marching cubes (`0.66 s/tooth` median single-GPU runtime).
- **Five-Workflow Benchmarks & Evaluation Suite**: includes `PCA-SSM`, `DeepSDF`, `Seg-First`, `Direct CBCT-Sup (0.20 mm)`, and `MicroCrown (20 µm)`, plus missing-surface ASD<sub>D</sub>, named occlusal landmarks (F1 & 3D shift), 5 fixed homologous cross-sections, decoupled public full-arch CBCT–IOS evaluation (`Removed-IOS`, `Intact-wall`, `Lateral P95 overhang`), five-fold ensembling and `±0.5 / ±1.0 mm` root-anchor perturbation sensitivity.

## Repository Structure

```text
MicroCrown/
├── microcrown/
│   ├── models.py            # DualScaleDirectImplicitNetV2 (10.75M), ResidualToothSegUNet, FoldPCASSMBaseline
│   ├── physics_sim.py       # Two-anchor normalization (z <= +1.2 mm), 1.5 mm DoG, online clinical CBCT simulator
│   ├── geometry.py          # 3D mesh utilities and removed crown patch D extraction
│   ├── defects.py           # Four clinical defect families (occlusal, proximal, oblique, truncated)
│   └── metrics.py           # Missing-surface ASD, landmarks F1/shift, homologous sections, Scheme 3A public metrics
├── train.py                 # Train MicroCrown, Direct CBCT-Sup, Seg-First, PCA-SSM, or residual U-Net
├── train_deepsdf.py         # Train & evaluate auto-decoder DeepSDF comparator
├── eval_cohorts.py          # Evaluate internal and multicenter in vivo CBCT–Micro-CT cohorts
├── eval_figshare.py         # Evaluate unsegmented public full-arch CBCT–IOS cohort (decoupled metrics)
├── eval_anchor_perturb.py   # ±0.5 / ±1.0 mm root-anchor rigid perturbation sensitivity test
├── eval_ensemble.py         # Five-fold continuous SDF ensemble evaluation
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
python train.py   --data_dir /path/to/paired_pack   --split_json /path/to/internal248_5fold_split.json   --out_dir runs/fold0   --arm arm4_direct_uct20   --fold 0   --verify_two_phantom

# Train comparators on the identical split:
#   --arm arm3_direct_cbct020   (0.20 mm ex vivo CBCT Otsu supervision)
#   --arm seg_residual          (5-channel 3D residual U-Net frontend)
#   --arm arm2_seg_complete     (Seg-First two-stage comparator; pass --seg_ckpt)
#   --arm arm1_ssm              (per-class 20-mode PCA-SSM prior)
```

### 2. DeepSDF Comparator

```bash
python train_deepsdf.py --mode train --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json --out_dir runs/deepsdf_f0
python train_deepsdf.py --mode eval --cohort external80_invivo \
  --data_dir /path/to/paired_pack --split_json /path/to/internal248_5fold_split.json \
  --deepsdf_ckpt runs/deepsdf_f0/ckpt_arm5_deepsdf_fold0.pt \
  --seg_ckpt runs/fold0/ckpt_seg_residual_fold0.pt --out_dir runs/deepsdf_eval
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

### 4. Multicenter, Five-Fold Ensemble, Public Full-Arch and Anchor-Perturbation Evaluation

```bash
# Multicenter in vivo CBCT–Micro-CT evaluation (Fold 0)
python eval_cohorts.py --cohort external80_invivo --arm arm4_direct_uct20 --fold 0 \
  --ckpt runs/fold0/ckpt_arm4_direct_uct20_fold0.pt --data_dir /path/to/paired_pack \
  --split_json /path/to/internal248_5fold_split.json --out_dir eval_out

# Five-fold continuous SDF ensemble evaluation on multicenter in vivo cohort
python eval_ensemble.py --arm arm4_direct_uct20 \
  --runs_root runs --data_dir /path/to/paired_pack --out_dir eval_ens5_out

# Public full-arch CBCT–IOS decoupled evaluation (Scheme 3A; run per workflow arm)
python eval_figshare.py --arm arm4_direct_uct20 --fig_dir /path/to/public_fullarch_npz \
  --fold0_dir runs/fold0 --out_dir eval_figshare_out
# For DeepSDF, pass --arm arm5_deepsdf --deepsdf_ckpt runs/deepsdf_f0/ckpt_arm5_deepsdf_fold0.pt

# Root-anchor rigid perturbation sensitivity (±0.5 and ±1.0 mm, 3 seeds; run per workflow arm)
python eval_anchor_perturb.py --arm arm4_direct_uct20 --data_dir /path/to/paired_pack \
  --fold0_dir runs/fold0 --out_dir eval_perturb_out
```

### Expected `.npz` Data-Pack Schema

- **Paired CBCT–Micro-CT packs** (`<data_dir>/npz/<case_id>.npz`, with `manifest_v4_328.csv` in `<data_dir>`): `tooth_class_id` (`0` anterior, `1` premolar, `2` molar), `h_crown_mm`, `w_xy_mm`, `c_mid_root_canon`, `c_cerv_canon`, `mat_vol_016` (4-class material volume), `A_mat_to_canon`, `native_cbct_hu`, `A_cbct_to_canon`, `gt_verts`, `gt_faces`, plus supervision samples `pts_uct_mm` / `sdf_uct_mm` / `nrm_uct`, `pts_cbct020_mm` / `sdf_cbct020_mm` / `nrm_cbct020`, and `sdf_ssm_96`.
- **Public full-arch CBCT–IOS packs** (`<fig_dir>/npz/<case_id>.npz`): `case_id`, `patient_id`, `tooth_class`, `tooth_class_id`, `ios_crown_pts`, `h_crown_mm`, `w_xy_mm`, `c_mid_root_canon`, `c_cerv_canon`, `native_cbct_hu`, `A_cbct_to_canon`.

## Data Availability

- **Public Full-Arch CBCT–IOS Cohort**: Openly available under CC BY 4.0 via Figshare (`doi:10.6084/m9.figshare.26965903.v3`; Li 2024).
- **Institutional Paired CBCT–Micro-CT Cohorts & Pretrained Weights**: Institutional *ex vivo* and multicenter *in vivo* scans are subject to hospital ethics governance and cannot be distributed publicly. Trained model weights, five-fold splits and summary source workbooks are available from the corresponding authors upon reasonable academic request.

## License

This codebase is released under the MIT License. See [LICENSE](LICENSE) for details.
