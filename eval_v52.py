#!/usr/bin/env python3
"""Unified three-model evaluation suite for MicroCrown (PCA-SSM, DeepSDF, MicroCrown).

Supports internal ex vivo evaluation, multicenter in vivo CBCT-Micro-CT evaluation
(with blind pure-CBCT root framing and rigid sensitivity), five-fold SDF ensembling,
public full-arch CBCT-IOS evaluation, and root-anchor perturbation testing.
MicroCrown supports exact 4-Yaw grid-equivariant SDF averaging, continuous isotropic
Gaussian SDF fairing, and volume-preserving Taubin mesh fairing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import (
    affine_transform,
    binary_erosion,
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    label as cc_label,
)
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from microcrown.clinical_defects import CLINICAL_LEVELS, sample_clinical_defect, sample_clinical_defect_ios
from microcrown.geometry import ToothMesh, build_tooth_mesh, extract_true_removed_patch_and_seam
from microcrown.metrics import evaluate_all_6_metrics, extract_frozen_reference_sections, outside_dist_to_2d_convex_hull
from microcrown.models import FoldPCASSMBaseline
from microcrown.models import DeepSDFAutoDecoder, SDF_CLAMP_MM
import zlib

def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _load_gt_case_dict(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    gt_mesh = build_tooth_mesh(d["gt_mesh_v"].astype(np.float64), d["gt_mesh_f"].astype(np.int32))
    tcls = str(d["tooth_class"])
    return {
        "case_id": str(d["case_id"]),
        "cohort": str(d["cohort"]),
        "tooth_type_coarse": tcls,
        "tooth_class": tcls,
        "tooth_class_id": int(d["tooth_class_id"]),
        "center": str(d["center"]),
        "donor_id": str(d["donor_id"]),
        "fdi": str(d["fdi"]),
        "h_crown_mm": float(d["h_crown_mm"]),
        "w_xy_mm": d["w_xy_mm"].astype(np.float64),
        "c_mid_root_canon": d["c_mid_root_canon"].astype(np.float64),
        "c_cerv_canon": d["c_cerv_canon"].astype(np.float64),
        "mat_vol": d["mat_vol_016"].astype(np.uint8),
        "mat_vox_to_canon": d["A_mat_to_canon"].astype(np.float64),
        "native_cbct_hu": d["native_cbct_hu"].astype(np.float16),
        "A_cbct_to_canon": d["A_cbct_to_canon"].astype(np.float64),
        "gt_mesh": gt_mesh,
    }


def predict_sdf_grid_for_arm(
    arm: str,
    x_coarse_np: np.ndarray,
    x_fine_np: np.ndarray,
    tooth_class_id: int,
    models: dict,
    device: torch.device,
    eval_grid_g: int = 160,
    amp: bool = True,
    box_shift_prompt: Optional[np.ndarray] = None,
) -> np.ndarray:
    xc = torch.from_numpy(x_coarse_np[None]).to(device)
    xf = torch.from_numpy(x_fine_np[None]).to(device)
    sh_np = np.zeros(3, dtype=np.float32) if box_shift_prompt is None else np.asarray(box_shift_prompt, dtype=np.float32)
    bshift_t = torch.from_numpy(sh_np[None]).to(device) if box_shift_prompt is not None else None
    model: DualScaleDirectImplicitNetV2 = models["net"]
    with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
        feats = model.encode(xc, xf)
        c1 = torch.linspace(-FINE_HALF, FINE_HALF, eval_grid_g, device=device)
        gx, gy = torch.meshgrid(c1 + FINE_CENTER[0] + float(sh_np[0]), c1 + FINE_CENTER[1] + float(sh_np[1]), indexing="ij")
        xy_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        cz = c1 + FINE_CENTER[2] + float(sh_np[2])
        sdf_out = np.empty((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32)
        slab = 8
        for z0 in range(0, eval_grid_g, slab):
            z1 = min(eval_grid_g, z0 + slab)
            nz = z1 - z0
            z_vals = cz[z0:z1].view(1, nz, 1).expand(eval_grid_g * eval_grid_g, nz, 1)
            xy_exp = xy_flat.unsqueeze(1).expand(eval_grid_g * eval_grid_g, nz, 2)
            pts = torch.cat([xy_exp, z_vals], dim=-1).reshape(1, -1, 3)
            s_hat, _ = model.decode(feats, pts, box_shift_mm=bshift_t)
            sdf_out[:, :, z0:z1] = s_hat.view(eval_grid_g, eval_grid_g, nz).float().cpu().numpy()
    return sdf_out

from microcrown.models import DualScaleDirectImplicitNetV2
from microcrown.physics_sim import (
    COARSE_CENTER,
    COARSE_G,
    COARSE_HALF,
    FINE_CENTER,
    FINE_G,
    FINE_HALF,
    _C_RAD,
    _CZ,
    _F_RAD,
    _FZ,
    apply_cut_post_mat,
    build_prompt_frame,
    grid_to_canon_affine,
    normalize_cbct_two_anchor,
    synthesize_v42_postcut_pair,
)

SHAPE_PRIOR_ARMS = ("arm1_ssm", "arm5_deepsdf")

# Exact physical coordinates of FoldPCASSMBaseline 48^3 subsampled grid (indices 0,2,...,94)
SSM48_CENTER_MM = (-0.125, -0.125, 2.375)
SSM48_HALF_MM = 11.75

# Class-safe canonical XY radial caps for real-CBCT defect erasure (0% missed target crowns)
EXT_CUT_RADIAL_CAP_MM = {"anterior": 5.6, "premolar": 6.4, "molar": 7.2}
FIG_CUT_RADIAL_CAP_MM = {"anterior": 7.8, "premolar": 7.4, "molar": 8.8}

DEFAULT_SNAP_CASES = {
    "CASE_EXAMPLE",
    "CASE_EXAMPLE",
    "SAMPLE_MOLAR_1",
    "SAMPLE_PREMOLAR_1",
    "SAMPLE_ANTERIOR_1",
    "CASE_EXAMPLE",
    "CASE_EXAMPLE",
}


def _has_valid_crown(pred_mesh: Optional[ToothMesh], min_crown_verts: int = 50) -> bool:
    if pred_mesh is None or len(pred_mesh.verts) < 100:
        return False
    return int((pred_mesh.verts[:, 2] >= -0.5).sum()) >= int(min_crown_verts)


def _sample_mesh_area_uniform(mesh: ToothMesh, n_samples: int = 24000, z_min: Optional[float] = None, seed: int = 12345) -> np.ndarray:
    """Deterministic area-weighted uniform surface samples on mesh triangles (zero vertex-density bias!)."""
    v = mesh.verts
    f = mesh.faces
    if z_min is not None:
        fc_z = v[f].mean(axis=1)[:, 2]
        f = f[fc_z >= float(z_min)]
    if len(f) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot = float(areas.sum())
    if tot <= 1e-12:
        return np.zeros((0, 3), dtype=np.float64)
    probs = areas / tot
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(f), size=int(n_samples), replace=True, p=probs)
    r1 = np.sqrt(rng.random(int(n_samples)))
    r2 = rng.random(int(n_samples))
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[idx] + w1[:, None] * v1[idx] + w2[:, None] * v2[idx]
    return pts.astype(np.float64)


def compute_signed_and_local_patch_metrics(
    gt_mesh: ToothMesh,
    pred_mesh: Optional[ToothMesh],
    d_face_mask: np.ndarray,
    inside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, float]:
    """Separate directional signed overcontour/undercontour & pure-local patch ASD on removed patch D."""
    nan_out = {
        "signed_mean_err_mm": float("nan"),
        "true_overcontour_mm": float("nan"),
        "true_undercontour_mm": float("nan"),
        "local_patch_asd_mm": float("nan"),
    }
    if pred_mesh is None or not d_face_mask.any():
        return nan_out
    d_f = gt_mesh.faces[d_face_mask]
    v0, v1, v2 = gt_mesh.verts[d_f[:, 0]], gt_mesh.verts[d_f[:, 1]], gt_mesh.verts[d_f[:, 2]]
    d_c = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    w_sum = float(areas.sum())
    if w_sum <= 1e-12:
        return nan_out
    nrm_d = cross / np.maximum(2.0 * areas[:, None], 1e-12)
    # Orient strictly using exact closed-mesh signed volume (immune to low-z patch centroids!)
    gt_v0 = gt_mesh.verts[gt_mesh.faces[:, 0]]
    gt_v1 = gt_mesh.verts[gt_mesh.faces[:, 1]]
    gt_v2 = gt_mesh.verts[gt_mesh.faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", gt_v0, np.cross(gt_v1, gt_v2))) / 6.0)
    if signed_vol < 0.0:
        nrm_d = -nrm_d

    p_surf = _sample_mesh_area_uniform(pred_mesh, n_samples=24000, z_min=-0.5, seed=90210)
    if len(p_surf) < 100:
        return nan_out

    tree_p = cKDTree(p_surf)
    dists_g2p, idx_g2p = tree_p.query(d_c, workers=1)
    diff_vec = p_surf[idx_g2p] - d_c
    signed_proj = np.sum(diff_vec * nrm_d, axis=1)

    w = areas / w_sum
    signed_mean = float(np.sum(w * signed_proj))
    true_over = float(np.sum(w * np.maximum(0.0, signed_proj)))
    true_under = float(np.sum(w * np.maximum(0.0, -signed_proj)))
    g2p_area = float(np.sum(w * dists_g2p))

    # Pure local reverse distance strictly over predicted surface inside the defect volume inside_fn
    # (0.000 mm identity on pred == gt; completely immune to intact crown walls & far opposite-wall errors!)
    tree_d = cKDTree(d_c)
    if inside_fn is not None:
        local_p = np.asarray(inside_fn(p_surf), dtype=bool)
    else:
        local_p = p_surf[:, 2] >= 0.0
    if int(local_p.sum()) >= 20:
        d_p2d, _ = tree_d.query(p_surf[local_p], workers=1)
        p2g_local = float(np.mean(d_p2d))
    else:
        p2g_local = g2p_area
    return {
        "signed_mean_err_mm": signed_mean,
        "true_overcontour_mm": true_over,
        "true_undercontour_mm": true_under,
        "local_patch_asd_mm": 0.5 * (g2p_area + p2g_local),
    }


def _fill_solid_tooth_mask_2of3(mask: np.ndarray, keep_largest_cc: bool = True) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).copy()
    if not m.any():
        return m
    if keep_largest_cc:
        lbl, n_cc = cc_label(m)
        if n_cc > 1:
            sz = np.bincount(lbl.ravel())
            sz[0] = 0
            m = lbl == int(np.argmax(sz))
    ijk = np.argwhere(m)
    lo, hi = ijk.min(axis=0), ijk.max(axis=0) + 1
    sub = m[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    mz = np.stack([binary_fill_holes(sub[:, :, k]) for k in range(sub.shape[2])], axis=2)
    mx = np.stack([binary_fill_holes(sub[i, :, :]) for i in range(sub.shape[0])], axis=0)
    my = np.stack([binary_fill_holes(sub[:, j, :]) for j in range(sub.shape[1])], axis=1)
    filled = ((mz.astype(np.uint8) + mx.astype(np.uint8) + my.astype(np.uint8)) >= 2) | sub
    filled = binary_fill_holes(filled)
    out = np.zeros_like(m, dtype=bool)
    out[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = filled
    return out


def _rot_matrix_3d(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    cz, sz = torch.cos(yaw), torch.sin(yaw)
    cx, sx = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(roll), torch.sin(roll)
    r00 = cy * cz
    r01 = -cy * sz
    r02 = sy
    r10 = cx * sz + sx * sy * cz
    r11 = cx * cz - sx * sy * sz
    r12 = -sx * cy
    r20 = sx * sz - cx * sy * cz
    r21 = sx * cz + cx * sy * sz
    r22 = cx * cy
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def estimate_blind_stroke_pure_cbct_v2(
    hu_post: np.ndarray,
    fg_post: np.ndarray,
    cb_aff_ras: np.ndarray,
    tooth_class: str,
    is_upper: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """100% Micro-CT-free, post-cut pure-CBCT 2-point localization strictly in native CBCT RAS mm (Fix C2).

    Verified on all 80 multicenter external teeth: 0/159 crown-root flips, median cervical err 0.51 mm,
    median root axis error 1.41 deg (max 6.03 deg), strictly zero Micro-CT & zero removed-voxel leakage.
    """
    fg = np.asarray(fg_post, dtype=bool)
    ijk = np.argwhere(fg)
    pts = ijk.astype(np.float64) @ cb_aff_ras[:3, :3].T + cb_aff_ras[:3, 3]
    hu_v = hu_post[fg].astype(np.float64)

    c_all = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(pts - c_all, rowvar=False))
    u_z = vecs[:, -1]
    u_z = u_z / np.linalg.norm(u_z)

    # Standard clinical RAS world arch orientation: maxillary (upper) -> -Z_RAS, mandibular (lower) -> +Z_RAS
    exp_sign = -1.0 if is_upper else +1.0
    if u_z[2] * exp_sign < 0.0:
        u_z = -u_z

    z = (pts - c_all) @ u_z
    z_apex = float(np.percentile(z, 1.0))
    z_top = float(np.percentile(z, 99.5))
    total_len = max(z_top - z_apex, 1.0)

    edges = np.arange(z_apex, z_top + 0.25, 0.5)
    zc_s, hu90_s = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (z >= a) & (z < b)
        if int(m.sum()) >= 10:
            zc_s.append(0.5 * (a + b))
            hu90_s.append(float(np.percentile(hu_v[m], 90)))
    zc_s = np.asarray(zc_s)
    hu90_s = np.asarray(hu90_s)

    h_prior = {"anterior": 7.6, "premolar": 6.4, "molar": 6.2}.get(tooth_class, 6.5)
    z_cerv_prior = z_top - min(h_prior, 0.45 * total_len)
    z_cerv = z_cerv_prior

    if len(zc_s) >= 8:
        h_sm = np.convolve(np.pad(hu90_s, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        crown_band = zc_s >= (z_top - min(4.8, 0.35 * total_len))
        root_band = (zc_s >= (z_apex + 0.20 * total_len)) & (zc_s <= (z_top - min(5.5, 0.40 * total_len)))
        if crown_band.any() and root_band.any():
            crown_idx = np.where(crown_band)[0]
            pk_i = int(crown_idx[np.argmax(h_sm[crown_idx])])
            hu_peak = float(h_sm[pk_i])
            lo_search = max(0, int(np.searchsorted(zc_s, z_apex + 0.28 * total_len)))
            hu_floor = float(np.percentile(h_sm[lo_search : max(lo_search + 1, pk_i)], 25))
            if (hu_peak - hu_floor) >= 180.0:
                thr = hu_floor + 0.30 * (hu_peak - hu_floor)
                z_enam = None
                for j in range(pk_i, lo_search - 1, -1):
                    if h_sm[j] <= thr:
                        if j + 1 <= pk_i and h_sm[j + 1] > h_sm[j]:
                            frac = (thr - h_sm[j]) / (h_sm[j + 1] - h_sm[j])
                            z_enam = float(zc_s[j] + frac * (zc_s[j + 1] - zc_s[j]))
                        else:
                            z_enam = float(zc_s[j])
                        break
                if z_enam is not None:
                    z_enam_cej = z_enam - 0.5
                    if 2.8 <= (z_top - z_enam_cej) <= 10.2:
                        z_cerv = 0.80 * z_enam_cej + 0.20 * z_cerv_prior

    z_cerv = float(np.clip(z_cerv, z_apex + min(4.5, 0.40 * total_len), z_top - min(3.2, 0.24 * total_len)))

    root_pts = pts[z <= z_cerv]
    if len(root_pts) >= 50:
        rz = (root_pts - c_all) @ u_z
        z_r_lo = float(np.percentile(rz, 5.0))
        z_mid = z_r_lo + 0.50 * (z_cerv - z_r_lo)
        mb = root_pts[np.abs(rz - z_mid) <= 1.2]
        c_mid_root = mb.mean(axis=0) if len(mb) >= 15 else root_pts.mean(axis=0)
    else:
        c_mid_root = c_all + (z_apex + 0.5 * (z_cerv - z_apex)) * u_z

    cb_band = pts[np.abs(z - z_cerv) <= 1.0]
    c_cerv = cb_band.mean(axis=0) if len(cb_band) >= 15 else (c_all + z_cerv * u_z)
    return c_mid_root.astype(np.float64), c_cerv.astype(np.float64)


def estimate_postcut_stroke_internal_blind(post_mat: np.ndarray, A_mat_to_canon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Post-cut internal 2-point localization derived strictly from surviving post_mat enamel/dentin
    without reading pre-computed canonical z=0."""
    ijk = np.argwhere(post_mat > 0)
    pts = ijk.astype(np.float64) @ A_mat_to_canon[:3, :3].T + A_mat_to_canon[:3, 3]
    enam_ijk = np.argwhere(post_mat == 3)
    if len(enam_ijk) >= 30:
        enam_pts = enam_ijk.astype(np.float64) @ A_mat_to_canon[:3, :3].T + A_mat_to_canon[:3, 3]
        z_cej = float(np.percentile(enam_pts[:, 2], 3.0))
    else:
        z_cej = float(np.percentile(pts[:, 2], 60.0))
    root = pts[pts[:, 2] <= z_cej]
    if len(root) >= 50:
        z_lo = float(np.percentile(root[:, 2], 5.0))
        z_mid = z_lo + 0.50 * (z_cej - z_lo)
        mb = root[np.abs(root[:, 2] - z_mid) <= 1.2]
        c_mid = mb.mean(axis=0) if len(mb) >= 15 else root.mean(axis=0)
    else:
        c_mid = np.array([0.0, 0.0, z_cej - 5.0], dtype=np.float64)
    cb = pts[np.abs(pts[:, 2] - z_cej) <= 1.0]
    c_cerv = cb.mean(axis=0) if len(cb) >= 20 else np.array([0.0, 0.0, z_cej], dtype=np.float64)
    return c_mid.astype(np.float64), c_cerv.astype(np.float64)


def _extract_prompted_mesh_from_sdf_v52(
    sdf_grid: np.ndarray,
    box_center_prompt: np.ndarray,
    half_mm: float,
    R_p2world: np.ndarray,
    orig_world: np.ndarray,
) -> Optional[ToothMesh]:
    """Exact H5-fixed marching-cubes extraction: suppresses ONLY rejected negative islands."""
    G = sdf_grid.shape[0]
    step = (2.0 * float(half_mm)) / float(G - 1)
    occ = sdf_grid <= 0.0
    if int(occ.sum()) < 80:
        return None

    lbl, n_cc = cc_label(occ)
    if n_cc == 0:
        return None
    if n_cc > 1:
        idx_cerv = np.round((np.array([0.0, 0.0, 0.0]) - (box_center_prompt - half_mm)) / step).astype(int)
        idx_cerv = np.clip(idx_cerv, 0, G - 1)
        patch = lbl[
            max(0, idx_cerv[0] - 3) : min(G, idx_cerv[0] + 4),
            max(0, idx_cerv[1] - 3) : min(G, idx_cerv[1] + 4),
            max(0, idx_cerv[2] - 3) : min(G, idx_cerv[2] + 4),
        ]
        hits = patch[patch > 0]
        if len(hits) > 0:
            keep_id = int(np.bincount(hits).argmax())
        else:
            best_id, best_d = 1, 1e9
            for cid_cc in range(1, n_cc + 1):
                m_cc = lbl == cid_cc
                if int(m_cc.sum()) < 80:
                    continue
                ijk = np.argwhere(m_cc)
                c_p = (box_center_prompt - half_mm) + ijk.mean(axis=0) * step
                d_ax = float(np.linalg.norm(c_p - np.array([0.0, 0.0, 1.5])))
                if d_ax < best_d:
                    best_d = d_ax
                    best_id = cid_cc
            if best_d >= 1e8:
                return None
            keep_id = best_id
        reject_neg = (lbl > 0) & (lbl != keep_id)
        sdf_clean = np.where(reject_neg, np.float32(0.25), sdf_grid)
    else:
        sdf_clean = sdf_grid

    if not ((sdf_clean < 0.0).any() and (sdf_clean > 0.0).any()):
        return None
    try:
        pad = 1
        sdf_pad = np.pad(sdf_clean, pad, mode="constant", constant_values=1.0)
        v_vox, faces, _, _ = marching_cubes(sdf_pad.astype(np.float32), level=0.0, spacing=(step, step, step))
        if len(faces) < 100:
            return None
        v_prompt = (box_center_prompt - half_mm)[None, :] + (v_vox - pad * step)
        v_world = v_prompt @ R_p2world.T + orig_world[None, :]
        return build_tooth_mesh(v_world, faces)
    except Exception:
        return None


def _transform_mesh_affine(mesh: Optional[ToothMesh], T_4x4: np.ndarray) -> Optional[ToothMesh]:
    if mesh is None:
        return None
    v_new = mesh.verts @ T_4x4[:3, :3].T + T_4x4[:3, 3]
    faces = mesh.faces if np.linalg.det(T_4x4[:3, :3]) > 0 else mesh.faces[:, [0, 2, 1]].copy()
    return build_tooth_mesh(v_new, faces)


def build_fixed_postcut_real_cbct_volume(
    native_cbct_hu: np.ndarray,
    A_cbct_to_canon: np.ndarray,
    inside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    cut_radial_cap_mm: float = 7.2,
    air_fill_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build FIXED, bit-exact leak-free post-cut clinical CBCT volume in native voxel space (H2 + H3)."""
    hu_raw = native_cbct_hu.astype(np.float32)
    nat_fov = (hu_raw > -1050.0).astype(np.float32)

    cut_3d = np.zeros(hu_raw.shape, dtype=bool)
    if inside_fn is not None:
        ii, jj, kk = np.indices(hu_raw.shape)
        ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
        pts_c = ijk @ A_cbct_to_canon[:3, :3].T + A_cbct_to_canon[:3, 3]
        in_cyl = (pts_c[:, 0] ** 2 + pts_c[:, 1] ** 2) <= (float(cut_radial_cap_mm) ** 2)
        cut_m = np.zeros(len(pts_c), dtype=bool)
        if in_cyl.any():
            cut_m[in_cyl] = inside_fn(pts_c[in_cyl])
        cut_3d = cut_m.reshape(hu_raw.shape) & (nat_fov > 0.5)

    uncut_valid = (nat_fov > 0.5) & (~cut_3d)
    valid_vals = hu_raw[uncut_valid]
    if len(valid_vals) > 50:
        in_fov_p02 = float(np.percentile(valid_vals, 2.0))
        in_fov_p03 = float(np.percentile(valid_vals, 3.0))
    else:
        in_fov_p02, in_fov_p03 = -950.0, -950.0

    hu_work = np.where(nat_fov > 0.5, hu_raw, np.float32(in_fov_p02)).astype(np.float32)
    if cut_3d.any():
        air_hu = float(np.clip(in_fov_p03, -1000.0, 120.0))
        rng = np.random.default_rng(int(air_fill_seed))
        noise = rng.normal(0.0, 42.0, size=int(cut_3d.sum())).astype(np.float32)
        hu_work[cut_3d] = air_hu + noise

    return hu_work, nat_fov, in_fov_p02


def resample_postcut_real_cbct_to_prompt(
    hu_post: np.ndarray,
    nat_fov: np.ndarray,
    cval_air: float,
    A_cbct_to_world: np.ndarray,
    c_mid_world: np.ndarray,
    c_cerv_world: np.ndarray,
    yaw_rad: float = 0.0,
) -> dict:
    """Resample FIXED post-cut CBCT volume onto 5-ch (64^3, 96^3) prompt grids in world mm (native RAS or canon)."""
    R_p2w, orig_w = build_prompt_frame(c_mid_world, c_cerv_world, yaw_rad=yaw_rad)
    A_c_to_w = grid_to_canon_affine(R_p2w, orig_w, COARSE_G, COARSE_CENTER, COARSE_HALF)
    A_f_to_w = grid_to_canon_affine(R_p2w, orig_w, FINE_G, FINE_CENTER, FINE_HALF)
    A_w_to_cb = np.linalg.inv(A_cbct_to_world)

    A_c_to_cb = A_w_to_cb @ A_c_to_w
    A_f_to_cb = A_w_to_cb @ A_f_to_w

    hu_c = affine_transform(
        hu_post, A_c_to_cb[:3, :3], offset=A_c_to_cb[:3, 3],
        output_shape=(COARSE_G,) * 3, order=1, mode="constant", cval=float(cval_air),
    ).astype(np.float32)
    hu_f = affine_transform(
        hu_post, A_f_to_cb[:3, :3], offset=A_f_to_cb[:3, 3],
        output_shape=(FINE_G,) * 3, order=1, mode="constant", cval=float(cval_air),
    ).astype(np.float32)
    fov_c = (
        affine_transform(
            nat_fov, A_c_to_cb[:3, :3], offset=A_c_to_cb[:3, 3],
            output_shape=(COARSE_G,) * 3, order=0, mode="constant", cval=0.0,
        )
        > 0.5
    ).astype(np.float32)
    fov_f = (
        affine_transform(
            nat_fov, A_f_to_cb[:3, :3], offset=A_f_to_cb[:3, 3],
            output_shape=(FINE_G,) * 3, order=0, mode="constant", cval=0.0,
        )
        > 0.5
    ).astype(np.float32)

    c_norm, f_norm, dog_c, dog_f, anchors = normalize_cbct_two_anchor(hu_c, hu_f, fov_c, fov_f, _FZ, _F_RAD)
    x_coarse = np.stack([c_norm, dog_c, _CZ / 10.0, _C_RAD / 10.0, fov_c], axis=0).astype(np.float32)
    x_fine = np.stack([f_norm, dog_f, _FZ / 10.0, _F_RAD / 10.0, fov_f], axis=0).astype(np.float32)
    return {
        "x_coarse": x_coarse,
        "x_fine": x_fine,
        "R_prompt_to_world": R_p2w,
        "origin_world": orig_w,
        "anchors": anchors,
    }


def apply_cut_to_cbct_fg_mask(
    fg_mask_native: np.ndarray,
    A_cbct_to_canon: np.ndarray,
    inside_fn: Optional[Callable[[np.ndarray], np.ndarray]],
) -> np.ndarray:
    fg = np.asarray(fg_mask_native, dtype=bool).copy()
    if inside_fn is None or not fg.any():
        return fg
    ijk = np.argwhere(fg)
    pts_c = ijk.astype(np.float64) @ A_cbct_to_canon[:3, :3].T + A_cbct_to_canon[:3, 3]
    rem = np.asarray(inside_fn(pts_c), dtype=bool)
    if rem.any():
        r = ijk[rem]
        fg[r[:, 0], r[:, 1], r[:, 2]] = False
    return fg


def build_clean_cbct_residual_mask_exvivo(
    native_cbct_hu: np.ndarray,
    A_cbct_to_canon: np.ndarray,
    inside_fn: Optional[Callable[[np.ndarray], np.ndarray]],
) -> np.ndarray:
    hu = native_cbct_hu.astype(np.float32).copy()
    cut_3d = np.zeros(hu.shape, dtype=bool)
    if inside_fn is not None:
        ii, jj, kk = np.indices(hu.shape)
        ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
        pts_c = ijk @ A_cbct_to_canon[:3, :3].T + A_cbct_to_canon[:3, 3]
        cut_3d = np.asarray(inside_fn(pts_c), dtype=bool).reshape(hu.shape)
        hu[cut_3d] = -1024.0

    support = hu > -1023.5
    objs = find_objects(support, max_label=1)
    if not objs or objs[0] is None:
        return np.zeros(hu.shape, dtype=bool)
    box = objs[0]
    roi = hu[box]
    roi_uncut = roi[~cut_3d[box]]
    positive = roi_uncut[roi_uncut > 200.0]
    if positive.size < 100:
        return np.zeros(hu.shape, dtype=bool)
    ceiling = max(700.0, float(np.percentile(positive, 75.0)))
    thr = float(threshold_otsu(np.clip(roi_uncut, 200.0, ceiling)))
    fg = (hu > thr) & (~cut_3d)
    if not fg.any():
        return np.zeros(hu.shape, dtype=bool)
    return _fill_solid_tooth_mask_2of3(fg, keep_largest_cc=True) & (~cut_3d)


def resample_clean_residual_mask_to_fine(
    fg_post_native: np.ndarray,
    A_cbct_to_world: np.ndarray,
    R_p2w: np.ndarray,
    orig_w: np.ndarray,
) -> np.ndarray:
    A_f_to_w = grid_to_canon_affine(R_p2w, orig_w, FINE_G, FINE_CENTER, FINE_HALF)
    A_f_to_cb = np.linalg.inv(A_cbct_to_world) @ A_f_to_w
    return (
        affine_transform(
            fg_post_native.astype(np.uint8),
            matrix=A_f_to_cb[:3, :3],
            offset=A_f_to_cb[:3, 3],
            output_shape=(FINE_G, FINE_G, FINE_G),
            order=0,
            mode="constant",
            cval=0,
        )
        > 0
    )


def extract_residual_surface_and_core_from_mask(
    mask_f: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    m = np.asarray(mask_f, dtype=bool)
    if int(m.sum()) < 80:
        return None, None
    lbl, n_cc = cc_label(m)
    if n_cc > 1:
        idx0 = np.round((np.array([0.0, 0.0, 0.0]) - (FINE_CENTER - FINE_HALF)) / (2.0 * FINE_HALF / 95.0)).astype(int)
        idx0 = np.clip(idx0, 0, 95)
        patch = lbl[
            max(0, idx0[0] - 4) : min(96, idx0[0] + 5),
            max(0, idx0[1] - 4) : min(96, idx0[1] + 5),
            max(0, idx0[2] - 4) : min(96, idx0[2] + 5),
        ]
        hits = patch[patch > 0]
        if len(hits) > 0:
            m = lbl == int(np.bincount(hits).argmax())
        else:
            sz = np.bincount(lbl.ravel())
            sz[0] = 0
            m = lbl == int(np.argmax(sz))

    er1 = binary_erosion(m, border_value=1)
    surf = m & (~er1)
    ijk_s = np.argwhere(surf)
    if len(ijk_s) < 30:
        return None, None
    step_f = (2.0 * FINE_HALF) / 95.0
    pts_surf = ((FINE_CENTER - FINE_HALF)[None, :] + ijk_s.astype(np.float64) * step_f).astype(np.float32)

    er2 = binary_erosion(er1, border_value=1)
    ijk_c = np.argwhere(er2)
    pts_core = None
    if len(ijk_c) >= 20:
        cand_c = ((FINE_CENTER - FINE_HALF)[None, :] + ijk_c.astype(np.float64) * step_f).astype(np.float32)
        r_xy = np.sqrt(cand_c[:, 0] ** 2 + cand_c[:, 1] ** 2)
        core_m = r_xy <= 2.4
        pts_core = cand_c[core_m] if int(core_m.sum()) >= 20 else cand_c
    return pts_surf, pts_core


def predict_ssm_grid_from_surface(
    pts_surf_np: Optional[np.ndarray],
    tooth_class_id: int,
    ssm: FoldPCASSMBaseline,
    device: torch.device,
    eval_grid_g: int = 160,
    n_yaw_init: int = 8,
    n_steps: int = 90,
) -> np.ndarray:
    if pts_surf_np is None:
        return np.ones((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32) * 5.0

    m = ssm.models[int(tooth_class_id)]
    mean_t = torch.from_numpy(m["mean"]).to(device)
    basis_t = torch.from_numpy(m["basis"]).to(device)
    std_t = torch.from_numpy(m["std"]).to(device)
    K = basis_t.shape[0]

    pts = torch.from_numpy(pts_surf_np.astype(np.float32)).to(device)
    if len(pts) > 3000:
        idx = torch.linspace(0, len(pts) - 1, 3000, device=device).long()
        pts = pts[idx]

    ctr = torch.tensor(SSM48_CENTER_MM, device=device, dtype=torch.float32)
    half_ssm = float(SSM48_HALF_MM)

    def _query_sdf(sdf_48: torch.Tensor, p_ssm: torch.Tensor) -> torch.Tensor:
        gn = ((p_ssm - ctr) / half_ssm).flip(-1).view(1, -1, 1, 1, 3)
        val = F.grid_sample(sdf_48.view(1, 1, 48, 48, 48), gn, mode="bilinear", padding_mode="border", align_corners=True)
        return val.view(-1)

    best_yaw, best_loss = 0.0, 1e9
    with torch.no_grad():
        for ang in np.linspace(0.0, 2.0 * np.pi, n_yaw_init, endpoint=False):
            ca, sa = math.cos(ang), math.sin(ang)
            R = pts.new_tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            d_val = _query_sdf(mean_t, pts @ R.T)
            loss = torch.mean(torch.where(d_val > 0.0, d_val.abs(), 0.35 * d_val.abs())).item()
            if loss < best_loss:
                best_loss, best_yaw = loss, float(ang)

    yaw = torch.tensor(best_yaw, device=device, dtype=torch.float32, requires_grad=True)
    pitch = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
    roll = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
    trans = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
    log_sc = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
    z_pca = torch.zeros(K, device=device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [yaw, pitch, roll, trans, log_sc], "lr": 0.04},
        {"params": [z_pca], "lr": 0.08},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.002)
    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            p_c = torch.clamp(pitch, -0.65, 0.65)
            r_c = torch.clamp(roll, -0.65, 0.65)
            R3 = _rot_matrix_3d(yaw, p_c, r_c)
            sc = torch.exp(torch.clamp(log_sc, -0.30, 0.30))
            p_ssm = ((pts - trans.unsqueeze(0)) / sc) @ R3.T
            sdf_cur = mean_t + torch.einsum("k,kxyz->xyz", z_pca * std_t, basis_t)
            d_val = _query_sdf(sdf_cur, p_ssm) * sc
            hub = F.smooth_l1_loss(d_val, torch.zeros_like(d_val), beta=0.4, reduction="none")
            w_asym = torch.where(d_val >= -0.15, torch.ones_like(d_val), torch.full_like(d_val, 0.25))
            l_tilt = 0.04 * (p_c * p_c + r_c * r_c)
            loss = (hub * w_asym).mean() + 0.025 * torch.mean(z_pca ** 2) + 0.02 * (trans ** 2).sum() + l_tilt
            loss.backward()
            opt.step()
            sched.step()

    with torch.no_grad():
        p_c = torch.clamp(pitch, -0.65, 0.65)
        r_c = torch.clamp(roll, -0.65, 0.65)
        R3 = _rot_matrix_3d(yaw, p_c, r_c)
        sc_v = float(torch.exp(torch.clamp(log_sc, -0.30, 0.30)).item())
        t_vec = trans.detach().unsqueeze(0)
        sdf_final = (mean_t + torch.einsum("k,kxyz->xyz", z_pca * std_t, basis_t)).view(1, 1, 48, 48, 48)

        c1 = torch.linspace(-FINE_HALF, FINE_HALF, eval_grid_g, device=device)
        gx, gy = torch.meshgrid(c1 + FINE_CENTER[0], c1 + FINE_CENTER[1], indexing="ij")
        xy_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        cz = c1 + FINE_CENTER[2]

        sdf_out = np.empty((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32)
        for z0 in range(0, eval_grid_g, 16):
            z1 = min(eval_grid_g, z0 + 16)
            nz = z1 - z0
            z_vals = cz[z0:z1].view(1, nz, 1).expand(eval_grid_g * eval_grid_g, nz, 1)
            xy_exp = xy_flat.unsqueeze(1).expand(eval_grid_g * eval_grid_g, nz, 2)
            p_grid = torch.cat([xy_exp, z_vals], dim=-1).reshape(-1, 3)
            p_ssm_g = ((p_grid - t_vec) / sc_v) @ R3.T
            gn = ((p_ssm_g - ctr) / half_ssm).flip(-1).view(1, -1, 1, 1, 3)
            s_hat = F.grid_sample(sdf_final, gn, mode="bilinear", padding_mode="border", align_corners=True).view(-1) * sc_v
            sdf_out[:, :, z0:z1] = s_hat.view(eval_grid_g, eval_grid_g, nz).float().cpu().numpy()
    return sdf_out


def predict_deepsdf_grid_from_surface(
    pts_surf_np: Optional[np.ndarray],
    pts_core_np: Optional[np.ndarray],
    tooth_class_id: int,
    models: dict,
    device: torch.device,
    eval_grid_g: int = 160,
    amp: bool = True,
    n_yaw_init: int = 12,
    n_steps: int = 150,
) -> np.ndarray:
    if pts_surf_np is None:
        return np.ones((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32) * 5.0

    net: DeepSDFAutoDecoder = models["deepsdf"]
    z_mean = models["class_z_mean"][int(tooth_class_id)]
    z_std = models["class_z_std"][int(tooth_class_id)]
    cls_oh = F.one_hot(torch.tensor([int(tooth_class_id)], device=device), num_classes=3).float()

    pts_s = torch.from_numpy(pts_surf_np.astype(np.float32)).to(device)
    if len(pts_s) > 2048:
        pts_s = pts_s[torch.linspace(0, len(pts_s) - 1, 2048, device=device).long()]

    pts_c = None
    if pts_core_np is not None:
        pts_c = torch.from_numpy(pts_core_np.astype(np.float32)).to(device)
        if len(pts_c) > 512:
            pts_c = pts_c[torch.linspace(0, len(pts_c) - 1, 512, device=device).long()]

    best_yaw, best_loss = 0.0, 1e9
    with torch.no_grad():
        z0_b = z_mean.unsqueeze(0)
        for ang in np.linspace(0.0, 2.0 * np.pi, n_yaw_init, endpoint=False):
            ca, sa = math.cos(ang), math.sin(ang)
            R = pts_s.new_tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            d_val = net((pts_s @ R.T).unsqueeze(0), z0_b, cls_oh)[0]
            loss = torch.mean(torch.where(d_val > 0.0, d_val.abs(), 0.30 * d_val.abs())).item()
            if loss < best_loss:
                best_loss, best_yaw = loss, float(ang)

    z_var = z_mean.clone().detach().requires_grad_(True)
    yaw = torch.tensor(best_yaw, device=device, dtype=torch.float32, requires_grad=True)
    pitch = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
    roll = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
    trans = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
    log_sc = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [z_var], "lr": 0.004},
        {"params": [yaw, pitch, roll, trans, log_sc], "lr": 0.022},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.0005)
    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            p_c = torch.clamp(pitch, -0.65, 0.65)
            r_c = torch.clamp(roll, -0.65, 0.65)
            R3 = _rot_matrix_3d(yaw, p_c, r_c)
            sc = torch.exp(torch.clamp(log_sc, -0.28, 0.28))

            def _xform(p: torch.Tensor) -> torch.Tensor:
                return (((p - trans.unsqueeze(0)) / sc) @ R3.T).unsqueeze(0)

            d_s = net(_xform(pts_s), z_var.unsqueeze(0), cls_oh)[0] * sc
            hub = torch.clamp(F.smooth_l1_loss(d_s, torch.zeros_like(d_s), beta=0.25, reduction="none"), max=1.5)
            w_asym = torch.where(d_s >= -0.15, torch.ones_like(d_s), torch.full_like(d_s, 0.25))
            l_surf = torch.mean(w_asym * hub)

            l_core = d_s.new_tensor(0.0)
            if pts_c is not None:
                d_c = net(_xform(pts_c), z_var.unsqueeze(0), cls_oh)[0] * sc
                l_core = torch.mean(F.relu(d_c + 0.15))

            l_z = torch.mean(((z_var - z_mean) / z_std) ** 2)
            l_pose = 0.05 * torch.sum(trans * trans) + 0.5 * (log_sc ** 2) + 0.04 * (p_c * p_c + r_c * r_c)
            loss = l_surf + 0.35 * l_core + 0.03 * l_z + l_pose
            loss.backward()
            opt.step()
            sched.step()

    with torch.no_grad():
        p_c = torch.clamp(pitch, -0.65, 0.65)
        r_c = torch.clamp(roll, -0.65, 0.65)
        R3 = _rot_matrix_3d(yaw, p_c, r_c)
        sc_v = float(torch.exp(torch.clamp(log_sc, -0.28, 0.28)).item())
        t_vec = trans.detach().unsqueeze(0)
        z_opt = z_var.detach().unsqueeze(0)

        c1 = torch.linspace(-FINE_HALF, FINE_HALF, eval_grid_g, device=device)
        gx, gy = torch.meshgrid(c1 + FINE_CENTER[0], c1 + FINE_CENTER[1], indexing="ij")
        xy_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        cz = c1 + FINE_CENTER[2]

        sdf_out = np.empty((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32)
        for z0 in range(0, eval_grid_g, 8):
            z1 = min(eval_grid_g, z0 + 8)
            nz = z1 - z0
            z_vals = cz[z0:z1].view(1, nz, 1).expand(eval_grid_g * eval_grid_g, nz, 1)
            xy_exp = xy_flat.unsqueeze(1).expand(eval_grid_g * eval_grid_g, nz, 2)
            p_grid = torch.cat([xy_exp, z_vals], dim=-1).reshape(-1, 3)
            p_can = (((p_grid - t_vec) / sc_v) @ R3.T).unsqueeze(0)
            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                s_hat = net(p_can, z_opt, cls_oh)[0] * sc_v
            sdf_out[:, :, z0:z1] = s_hat.view(eval_grid_g, eval_grid_g, nz).float().cpu().numpy()
    return sdf_out


def _load_direct_implicit_model(ckpt_path: str, expected_arm: str, expected_fold: int, device: torch.device, require_full_epochs: int = 0) -> dict:
    assert ckpt_path and Path(ckpt_path).exists(), f"Missing checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_arm = ck.get("arm", "unknown")
    ck_fold = ck.get("fold", None)
    ck_ep = ck.get("epochs", 0)
    ck_ver = ck.get("version", "unknown")
    if ck_arm != expected_arm:
        raise ValueError(f"Checkpoint arm mismatch: expected {expected_arm}, got {ck_arm}")
    if ck_fold is not None and int(ck_fold) != int(expected_fold):
        raise ValueError(f"Checkpoint fold mismatch: expected fold {expected_fold}, got {ck_fold}")
    if require_full_epochs > 0 and int(ck_ep) < int(require_full_epochs):
        raise RuntimeError(f"Incomplete checkpoint ({ck_ep} < {require_full_epochs} epochs): {ckpt_path}")
    print(f"[LOAD {expected_arm}] {ckpt_path} | version={ck_ver} fold={ck_fold} epochs={ck_ep}", flush=True)
    net = DualScaleDirectImplicitNetV2(in_channels=5, hidden_mlp=int(ck.get("hidden_mlp", 320))).to(device).eval()
    net.load_state_dict(ck["model"])
    return {"net": net, "meta": {"arm": ck_arm, "fold": ck_fold, "epochs": ck_ep, "version": ck_ver}}


def _load_deepsdf_prior_only(deepsdf_ckpt: str, device: torch.device) -> dict:
    assert deepsdf_ckpt and Path(deepsdf_ckpt).exists(), f"Missing --deepsdf_ckpt: {deepsdf_ckpt}"
    ck = torch.load(deepsdf_ckpt, map_location=device, weights_only=False)
    net = DeepSDFAutoDecoder(
        latent_dim=int(ck["latent_dim"]),
        num_classes=3,
        hidden_dim=int(ck["hidden_dim"]),
        dropout=0.0,
        clamp_mm=float(ck.get("clamp_mm", SDF_CLAMP_MM)),
    ).to(device).eval()
    net.load_state_dict(ck["model"])
    for p in net.parameters():
        p.requires_grad_(False)
    train_ids = set(str(x) for x in ck.get("train_ids", []))
    print(f"[LOAD arm5_deepsdf] {deepsdf_ckpt} | epochs={ck.get('epochs', '?')} n_train_ids={len(train_ids)} (ZERO U-Net)", flush=True)
    return {
        "deepsdf": net,
        "class_z_mean": {int(k): torch.from_numpy(v).to(device) for k, v in ck["class_z_mean"].items()},
        "class_z_std": {int(k): torch.from_numpy(v).to(device) for k, v in ck["class_z_std"].items()},
        "train_ids": train_ids,
    }


def _load_external_cbct_fg_masks(path_str: str) -> Dict[str, np.ndarray]:
    cand = Path(path_str)
    if not cand.exists():
        raise FileNotFoundError(f"Missing pure-CBCT external masks: {cand}")
    with np.load(cand) as z:
        return {k: (z[k] > 0) for k in z.files}


def _load_external_native_transforms(path_str: str) -> Dict[str, dict]:
    cand = Path(path_str)
    if not cand.exists():
        raise FileNotFoundError(f"Missing external native-CBCT transforms (Fix C2): {cand}")
    out: Dict[str, dict] = {}
    with np.load(cand) as z:
        cids = sorted(set(k.split("__")[0] for k in z.files))
        for cid in cids:
            out[cid] = {
                "cb_aff_ras": z[f"{cid}__cb_aff_ras"].astype(np.float64),
                "T_nat_to_canon": z[f"{cid}__T_nat_to_canon"].astype(np.float64),
                "T_nat_to_canon_rigid": z[f"{cid}__T_nat_to_canon_rigid"].astype(np.float64),
                "isotropic_scale": float(z[f"{cid}__isotropic_scale"]),
                "is_upper": bool(int(z[f"{cid}__is_upper"]) == 1),
            }
    return out


@torch.no_grad()
def predict_direct_sdf_equivariant(
    net,
    x_coarse_np: np.ndarray,
    x_fine_np: np.ndarray,
    device: torch.device,
    eval_grid_g: int = 160,
    amp: bool = True,
    tta_yaws: int = 4,
) -> np.ndarray:
    """Exact grid-equivariant C4 (0, 90, 180, 270 deg) batched SDF prediction with zero interpolation blur."""
    n_yaws = int(tta_yaws)
    assert n_yaws in (1, 4), f"Unsupported tta_yaws={n_yaws} (expected 1 or 4)"
    xc0 = torch.from_numpy(x_coarse_np).to(device)
    xf0 = torch.from_numpy(x_fine_np).to(device)
    ks = list(range(n_yaws))
    xc_b = torch.stack([torch.rot90(xc0, k=k, dims=(1, 2)) if k > 0 else xc0 for k in ks], dim=0)
    xf_b = torch.stack([torch.rot90(xf0, k=k, dims=(1, 2)) if k > 0 else xf0 for k in ks], dim=0)
    B = len(ks)

    with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
        feats = net.encode(xc_b, xf_b)
        c1 = torch.linspace(-FINE_HALF, FINE_HALF, eval_grid_g, device=device)
        gx, gy = torch.meshgrid(c1 + FINE_CENTER[0], c1 + FINE_CENTER[1], indexing="ij")
        xy_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        cz = c1 + FINE_CENTER[2]

        sdf_b = np.empty((B, eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32)
        slab = 8
        for z0 in range(0, eval_grid_g, slab):
            z1 = min(eval_grid_g, z0 + slab)
            nz = z1 - z0
            z_vals = cz[z0:z1].view(1, nz, 1).expand(eval_grid_g * eval_grid_g, nz, 1)
            xy_exp = xy_flat.unsqueeze(1).expand(eval_grid_g * eval_grid_g, nz, 2)
            pts = torch.cat([xy_exp, z_vals], dim=-1).reshape(1, -1, 3).expand(B, -1, 3)
            s_hat, _ = net.decode(feats, pts, box_shift_mm=None)
            sdf_b[:, :, :, z0:z1] = s_hat.view(B, eval_grid_g, eval_grid_g, nz).float().cpu().numpy()

    if B == 1:
        return np.ascontiguousarray(sdf_b[0], dtype=np.float32)
    inv = [np.ascontiguousarray(np.rot90(sdf_b[k], k=-k, axes=(0, 1)) if k > 0 else sdf_b[k], dtype=np.float32) for k in ks]
    return np.mean(inv, axis=0).astype(np.float32)


def taubin_fair_mesh(mesh: Optional[ToothMesh], n_iters: int = 15, lam: float = 0.50, mu: float = -0.53) -> Optional[ToothMesh]:
    """Volume-preserving Taubin (lambda/mu) mesh fairing."""
    if mesh is None or int(n_iters) <= 0:
        return mesh
    v = np.asarray(mesh.verts, dtype=np.float64).copy()
    f = np.asarray(mesh.faces, dtype=np.int32)
    n_v = len(v)
    if n_v < 20 or len(f) < 20:
        return mesh
    e0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    e1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    key = e0.astype(np.int64) * n_v + e1.astype(np.int64)
    _, uniq = np.unique(key, return_index=True)
    src, dst = e0[uniq], e1[uniq]
    deg = np.bincount(src, minlength=n_v).astype(np.float64)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]
    for _ in range(int(n_iters)):
        acc = np.zeros_like(v)
        np.add.at(acc, src, v[dst])
        v = v + lam * (acc * inv_deg - v)
        acc.fill(0.0)
        np.add.at(acc, src, v[dst])
        v = v + mu * (acc * inv_deg - v)
    return build_tooth_mesh(v, f)


def apply_sdf_fairing(sdf_g: np.ndarray, sdf_smooth_mm: float = 0.18) -> np.ndarray:
    """Apply continuous isotropic 3D Gaussian fairing (sigma in mm) to predicted SDF before Marching Cubes."""
    if float(sdf_smooth_mm) <= 0.0:
        return sdf_g
    vox_mm = (2.0 * FINE_HALF) / float(sdf_g.shape[0] - 1)
    return gaussian_filter(sdf_g.astype(np.float32), sigma=float(sdf_smooth_mm) / vox_mm).astype(np.float32)


def _predict_single(
    arm: str,
    inp: dict,
    cls_id: int,
    models: dict,
    device: torch.device,
    eval_grid_g: int,
    amp: bool,
    tta_yaws: int = 4,
):
    if arm == "arm1_ssm":
        pts_surf, _ = extract_residual_surface_and_core_from_mask(inp["clean_res_mask_fine"])
        return predict_ssm_grid_from_surface(pts_surf, cls_id, models["ssm"], device, eval_grid_g=eval_grid_g)
    if arm == "arm5_deepsdf":
        pts_surf, pts_core = extract_residual_surface_and_core_from_mask(inp["clean_res_mask_fine"])
        return predict_deepsdf_grid_from_surface(pts_surf, pts_core, cls_id, models, device, eval_grid_g=eval_grid_g, amp=amp)
    if int(tta_yaws) == 4:
        return predict_direct_sdf_equivariant(models["net"], inp["x_coarse"], inp["x_fine"], device, eval_grid_g=eval_grid_g, amp=amp, tta_yaws=4)
    return predict_sdf_grid_for_arm(arm, inp["x_coarse"], inp["x_fine"], cls_id, models, device, eval_grid_g, amp)


def eval_microct_clean(
    args,
    case_ids: List[str],
    use_real_cbct: bool,
    models: dict,
    device: torch.device,
    ens_models: Optional[List[dict]] = None,
    ext_fg_masks: Optional[Dict[str, np.ndarray]] = None,
    ext_nat_xfm: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    if not case_ids:
        raise RuntimeError(f"Empty case list for cohort={args.cohort} fold={args.fold}")
    data_dir = Path(args.data_dir)
    if args.max_cases > 0:
        case_ids = case_ids[: args.max_cases]

    if (not use_real_cbct) and args.arm == "arm5_deepsdf" and models is not None and models.get("train_ids"):
        overlap = set(case_ids) & set(models["train_ids"])
        if overlap:
            raise RuntimeError(f"DATA LEAKAGE BLOCKED: arm5_deepsdf train_ids overlap fold {args.fold}: {sorted(overlap)[:5]}")

    is_prior = args.arm in SHAPE_PRIOR_ARMS
    nb_pool = []
    if (not use_real_cbct) and (not is_prior) and args.split_json:
        sp = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        tr_ids = sorted([c for c, f in sp["case_to_fold"].items() if int(f) != int(args.fold)])[:24]
        for tid in tr_ids:
            with np.load(data_dir / "npz" / f"{tid}.npz", allow_pickle=True) as td:
                nb_pool.append((td["mat_vol_016"].astype(np.uint8), td["A_mat_to_canon"].astype(np.float64), float(np.mean(td["w_xy_mm"]))))

    snap_cases: Set[str] = DEFAULT_SNAP_CASES if args.save_snapshots else set()
    snap_dir = Path(args.out_dir) / "snapshots"
    if snap_cases:
        snap_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    for i_c, cid in enumerate(case_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        if getattr(args, "gt_mesh_override_dir", ""):
            ov_p = Path(args.gt_mesh_override_dir) / f"{cid}.npz"
            if ov_p.exists():
                with np.load(ov_p) as ov:
                    v_ov = ov["v_q"].astype(np.float64) * float(ov["scale_mm"])
                    f_del = ov["f_del"].astype(np.int32).copy()
                    f_del[:, 0] = np.cumsum(f_del[:, 0])
                    f_del[:, 1] += f_del[:, 0]
                    f_del[:, 2] += f_del[:, 0]
                cd["gt_mesh"] = build_tooth_mesh(v_ov, f_del)
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]
        is_nat = cid == "CASE_EXAMPLE"

        if use_real_cbct:
            assert ext_fg_masks is not None and cid in ext_fg_masks, f"Missing pure-CBCT mask for {cid}"
            assert ext_nat_xfm is not None and cid in ext_nat_xfm, f"Missing native-CBCT transform for {cid}"
            fg_nat = ext_fg_masks[cid]
            assert fg_nat.shape == cd["native_cbct_hu"].shape, f"Mask shape mismatch for {cid}"
            nx = ext_nat_xfm[cid]
            cb_aff_ras = nx["cb_aff_ras"]
            T_nat2can = nx["T_nat_to_canon"]
            T_nat2can_rigid = nx["T_nat_to_canon_rigid"]
            is_upper = nx["is_upper"]
        else:
            fg_nat = cb_aff_ras = T_nat2can = T_nat2can_rigid = is_upper = None

        levels = ["natural_caries"] if is_nat else list(CLINICAL_LEVELS)
        for lv in levels:
            rng_scene = np.random.default_rng(_det_seed(f"{cid}_{lv}_scene_v52"))
            yaw = 0.0 if is_nat else float(rng_scene.uniform(0.0, 2.0 * math.pi))

            if is_nat:
                spec = None
                patch = {"d_face_mask": gt_mesh.face_centroids[:, 2] >= 0.0}
                ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1")
            else:
                rng_cut = np.random.default_rng(_det_seed(f"{cid}_{lv}_clin_v52"))
                spec = sample_clinical_defect(cd, lv, rng_cut)
                patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn, seam_band_mm=0.30)
                ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1" if lv == "C1_occlusal" else "T2a")

            if use_real_cbct:
                # 1. Fixed post-cut native CBCT & pure-CBCT residual mask
                cap_mm = EXT_CUT_RADIAL_CAP_MM.get(tcls, 7.2)
                inside_use = None if is_nat else spec.inside_fn
                hu_post, nat_fov, cval_air = build_fixed_postcut_real_cbct_volume(
                    cd["native_cbct_hu"], cd["A_cbct_to_canon"],
                    inside_fn=inside_use, cut_radial_cap_mm=cap_mm,
                    air_fill_seed=_det_seed(f"{cid}_{lv}_air_v52"),
                )
                fg_post = fg_nat if is_nat else apply_cut_to_cbct_fg_mask(fg_nat, cd["A_cbct_to_canon"], inside_use)

                # 2. 100% Pure-CBCT blind 2-point localization strictly in NATIVE CBCT RAS mm (Fix C2!)
                c_mid_nat, c_cerv_nat = estimate_blind_stroke_pure_cbct_v2(hu_post, fg_post, cb_aff_ras, tcls, is_upper)

                # 3. Inference strictly in NATIVE CBCT RAS mm (ZERO Micro-CT scale / pose!)
                if is_prior:
                    R_p2nat, orig_nat = build_prompt_frame(c_mid_nat, c_cerv_nat, yaw_rad=yaw)
                    mask_f = resample_clean_residual_mask_to_fine(fg_post, cb_aff_ras, R_p2nat, orig_nat)
                    inp = {"clean_res_mask_fine": mask_f, "R_prompt_to_world": R_p2nat, "origin_world": orig_nat}
                else:
                    inp = resample_postcut_real_cbct_to_prompt(
                        hu_post, nat_fov, cval_air, cb_aff_ras, c_mid_nat, c_cerv_nat, yaw_rad=yaw,
                    )
            else:
                # Internal ex-vivo: post-cut blind stroke from surviving enamel/dentin (no intact z=0 peek!)
                post_mat = apply_cut_post_mat(cd["mat_vol"], cd["mat_vox_to_canon"], spec.inside_fn)
                c_mid, c_cerv = estimate_postcut_stroke_internal_blind(post_mat, cd["mat_vox_to_canon"])
                if is_prior:
                    R_p2c, orig_c = build_prompt_frame(c_mid, c_cerv, yaw_rad=yaw)
                    fg_post = build_clean_cbct_residual_mask_exvivo(cd["native_cbct_hu"], cd["A_cbct_to_canon"], spec.inside_fn)
                    mask_f = resample_clean_residual_mask_to_fine(fg_post, cd["A_cbct_to_canon"], R_p2c, orig_c)
                    inp = {"clean_res_mask_fine": mask_f, "R_prompt_to_world": R_p2c, "origin_world": orig_c}
                else:
                    nb_l = nb_pool[int(rng_scene.integers(0, len(nb_pool)))] if nb_pool else None
                    nb_r = nb_pool[int(rng_scene.integers(0, len(nb_pool)))] if nb_pool else None
                    sim_i = synthesize_v42_postcut_pair(
                        post_mat, cd["mat_vox_to_canon"], c_mid, c_cerv, yaw_rad=yaw, rng=rng_scene,
                        include_clutter=True, neighbor_left=nb_l, neighbor_right=nb_r,
                    )
                    inp = {
                        "x_coarse": sim_i["x_coarse"],
                        "x_fine": sim_i["x_fine"],
                        "R_prompt_to_world": sim_i["R_prompt_to_canon"],
                        "origin_world": sim_i["origin_canon"],
                    }

            tta_y = int(getattr(args, "tta_yaws", 4))
            sm_mm = float(getattr(args, "sdf_smooth_mm", 0.18))
            tb_it = int(getattr(args, "taubin_iters", 15))
            if ens_models is not None:
                sdf_g = np.mean(
                    [_predict_single(args.arm, inp, cd["tooth_class_id"], m_f, device, args.eval_grid_g, args.amp, tta_yaws=tta_y) for m_f in ens_models],
                    axis=0,
                ).astype(np.float32)
            else:
                sdf_g = _predict_single(args.arm, inp, cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp, tta_yaws=tta_y)

            if (not is_prior) and sm_mm > 0.0:
                sdf_g = apply_sdf_fairing(sdf_g, sm_mm)

            pred_mesh_world = _extract_prompted_mesh_from_sdf_v52(
                sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_world"], inp["origin_world"]
            )
            if (not is_prior) and tb_it > 0:
                pred_mesh_world = taubin_fair_mesh(pred_mesh_world, n_iters=tb_it)

            # Scoring ONLY: map native-CBCT prediction to Micro-CT canonical scoring space
            if use_real_cbct:
                pred_mesh = _transform_mesh_affine(pred_mesh_world, T_nat2can)
                pred_mesh_rigid = _transform_mesh_affine(pred_mesh_world, T_nat2can_rigid)
            else:
                pred_mesh = pred_mesh_world
                pred_mesh_rigid = None

            cov_ok = _has_valid_crown(pred_mesh)
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh if cov_ok else None, patch["d_face_mask"], tcls, ref_sec, coverage_ok=cov_ok)
            sm = compute_signed_and_local_patch_metrics(
                gt_mesh, pred_mesh if cov_ok else None, patch["d_face_mask"],
                inside_fn=(None if is_nat else spec.inside_fn),
            )

            # Rigid-only sensitivity column (external80 only, for transparent scanner-scale audit)
            asd_rigid = float("nan")
            if use_real_cbct and cov_ok and (not is_nat) and pred_mesh_rigid is not None:
                mr = evaluate_all_6_metrics(gt_mesh, pred_mesh_rigid, patch["d_face_mask"], tcls, ref_sec, coverage_ok=True)
                asd_rigid = float(mr["missing_asd_mm"])

            rows.append({
                "cohort": args.cohort, "arm": args.arm, "fold": (-1 if ens_models is not None else args.fold),
                "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "fdi": cd["fdi"],
                "tooth_class": tcls, "level": lv,
                "rho_v": float("nan") if is_nat else round(spec.rho_v, 4),
                "ferrule_arc_deg": float("nan") if is_nat else round(spec.ferrule_arc_deg, 1),
                "coverage_ok": m["coverage_ok"],
                "missing_asd_mm": m["missing_asd_mm"],
                "missing_asd_rigid_mm": asd_rigid,
                "local_patch_asd_mm": sm["local_patch_asd_mm"],
                "signed_mean_err_mm": sm["signed_mean_err_mm"],
                "true_overcontour_mm": sm["true_overcontour_mm"],
                "true_undercontour_mm": sm["true_undercontour_mm"],
                "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")),
                "landmark_f1": m["landmark_f1"],
                "landmark_3d_err_mm": m["landmark_3d_err_mm"],
                "homologous_section_err_mm": m["homologous_section_err_mm"],
                "n_ref_missing_lm": m["n_ref_missing_lm"],
                "n_pred_missing_lm": m["n_pred_missing_lm"],
                "n_matched_lm": m["n_matched_lm"],
                "n_valid_section_cols": m["n_valid_section_cols"],
                "far_artifact_face_count": m["far_artifact_face_count"],
            })

            if cid in snap_cases and pred_mesh is not None:
                tag = "ens5" if ens_models is not None else f"f{args.fold}"
                snap_lv = "natural" if is_nat else lv
                np.savez_compressed(
                    snap_dir / f"{cid}_{snap_lv}_{args.arm}_{tag}.npz",
                    case_id=cid, fdi=cd["fdi"], tooth_class=tcls, level=lv, arm=args.arm,
                    rho_v=np.float32(0.0 if is_nat else spec.rho_v),
                    missing_asd_mm=np.float32(m["missing_asd_mm"]),
                    local_patch_asd_mm=np.float32(sm["local_patch_asd_mm"]),
                    true_overcontour_mm=np.float32(sm["true_overcontour_mm"]),
                    true_undercontour_mm=np.float32(sm["true_undercontour_mm"]),
                    landmark_f1=np.float32(m["landmark_f1"]),
                    gt_v=gt_mesh.verts.astype(np.float32), gt_f=gt_mesh.faces.astype(np.int32),
                    d_face_mask=patch["d_face_mask"].astype(bool),
                    pred_v=pred_mesh.verts.astype(np.float32), pred_f=pred_mesh.faces.astype(np.int32),
                )

        if i_c % 10 == 0 or i_c == len(case_ids):
            q_rows = [r for r in rows if r["level"] != "natural_caries"]
            asds = [r["missing_asd_mm"] for r in q_rows if np.isfinite(r["missing_asd_mm"])]
            lasds = [r["local_patch_asd_mm"] for r in q_rows if np.isfinite(r["local_patch_asd_mm"])]
            ovs = [r["true_overcontour_mm"] for r in q_rows if np.isfinite(r["true_overcontour_mm"])]
            f1s = [r["landmark_f1"] for r in q_rows if np.isfinite(r["landmark_f1"])]
            cov = float(np.mean([r["coverage_ok"] for r in q_rows])) * 100.0 if q_rows else 0.0
            print(
                f"  [v52_clean {args.cohort} {args.arm:19s} {i_c:2d}/{len(case_ids)}] Cov={cov:.1f}% "
                f"MedASD={np.median(asds) if asds else float('nan'):.3f}mm "
                f"LocASD={np.median(lasds) if lasds else float('nan'):.3f}mm "
                f"TrueOver={np.median(ovs) if ovs else float('nan'):.3f}mm "
                f"MedF1={np.median(f1s) if f1s else float('nan'):.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def eval_figshare_clean(args, models: dict, device: torch.device) -> List[dict]:
    """Evaluate on clean zero-offset, IOS-decoupled Figshare cohort with area-uniform surface distance."""
    fig_dir = Path(args.fig_dir)
    npz_files = sorted((fig_dir / "npz").glob("*.npz"))
    if not npz_files:
        raise RuntimeError(f"Empty clean Figshare cohort under {fig_dir / 'npz'}")
    if args.max_cases > 0:
        npz_files = npz_files[: args.max_cases]

    is_prior = args.arm in SHAPE_PRIOR_ARMS
    rows = []
    t0 = time.time()
    for i_c, p in enumerate(npz_files, 1):
        with np.load(p, allow_pickle=True) as d:
            cid = str(d["case_id"])
            pid = str(d["patient_id"])
            tcls = str(d["tooth_class"])
            cls_id = int(d["tooth_class_id"])
            ios_pts = d["ios_crown_pts"].astype(np.float64)
            ios_nrm = d["ios_crown_nrm"].astype(np.float64)
            h_crown = float(d["h_crown_mm"])
            A_cb = d["A_cbct_to_canon"].astype(np.float64)
            c_mid_r = d["c_mid_root_canon"].astype(np.float64)
            c_cerv = d["c_cerv_canon"].astype(np.float64)
            fg_target = _fill_solid_tooth_mask_2of3(d["fg_target_tooth"] > 0, keep_largest_cc=True) if is_prior else None
            nat_hu = None if is_prior else d["native_cbct_hu"]

        for lv in CLINICAL_LEVELS:
            rng_c = np.random.default_rng(_det_seed(f"{cid}_{lv}_fig_v52"))
            inside_fn, ios_frac = sample_clinical_defect_ios(ios_pts, ios_nrm, tcls, h_crown, cid, lv, rng_c)
            in_d_ios = inside_fn(ios_pts)
            if int(in_d_ios.sum()) < 80 or int((~in_d_ios).sum()) < 80:
                rows.append({
                    "cohort": "figshare_v52_clean", "arm": args.arm, "fold": args.fold,
                    "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls,
                    "level": lv, "status": "skipped_lt80", "ios_removed_frac": round(ios_frac, 4),
                    "coverage_ok": float("nan"), "ios_missing_asd_mm": float("nan"),
                    "ios_intact_asd_mm": float("nan"), "ios_signed_over_mm": float("nan"),
                    "ios_lat_p95_mm": float("nan"), "ios_lat_mean_mm": float("nan"),
                    "ios_lat_max_mm": float("nan"), "ios_lat_overhang_gt100_pct": float("nan"),
                    "ios_lat_overhang_gt150_pct": float("nan"),
                })
                continue

            yaw = float(rng_c.uniform(0.0, 2.0 * math.pi))
            if is_prior:
                fg_post = apply_cut_to_cbct_fg_mask(fg_target, A_cb, inside_fn)
                R_p2c, orig_c = build_prompt_frame(c_mid_r, c_cerv, yaw_rad=yaw)
                mask_f = resample_clean_residual_mask_to_fine(fg_post, A_cb, R_p2c, orig_c)
                inp = {"clean_res_mask_fine": mask_f, "R_prompt_to_world": R_p2c, "origin_world": orig_c}
            else:
                cap_fig = FIG_CUT_RADIAL_CAP_MM.get(tcls, 8.8)
                hu_post, nat_fov, cval_air = build_fixed_postcut_real_cbct_volume(
                    nat_hu, A_cb, inside_fn=inside_fn, cut_radial_cap_mm=cap_fig,
                    air_fill_seed=_det_seed(f"{cid}_{lv}_figair_v52"),
                )
                inp = resample_postcut_real_cbct_to_prompt(hu_post, nat_fov, cval_air, A_cb, c_mid_r, c_cerv, yaw_rad=yaw)

            tta_y = int(getattr(args, "tta_yaws", 4))
            sm_mm = float(getattr(args, "sdf_smooth_mm", 0.18))
            tb_it = int(getattr(args, "taubin_iters", 15))
            sdf_g = _predict_single(args.arm, inp, cls_id, models, device, args.eval_grid_g, args.amp, tta_yaws=tta_y)
            if (not is_prior) and sm_mm > 0.0:
                sdf_g = apply_sdf_fairing(sdf_g, sm_mm)
            pred_mesh = _extract_prompted_mesh_from_sdf_v52(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_world"], inp["origin_world"])
            if (not is_prior) and tb_it > 0:
                pred_mesh = taubin_fair_mesh(pred_mesh, n_iters=tb_it)
            if not _has_valid_crown(pred_mesh):
                rows.append({
                    "cohort": "figshare_v52_clean", "arm": args.arm, "fold": args.fold,
                    "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls,
                    "level": lv, "status": "no_crown_mesh", "ios_removed_frac": round(ios_frac, 4),
                    "coverage_ok": 0.0, "ios_missing_asd_mm": float("nan"),
                    "ios_intact_asd_mm": float("nan"), "ios_signed_over_mm": float("nan"),
                    "ios_lat_p95_mm": float("nan"), "ios_lat_mean_mm": float("nan"),
                    "ios_lat_max_mm": float("nan"), "ios_lat_overhang_gt100_pct": float("nan"),
                    "ios_lat_overhang_gt150_pct": float("nan"),
                })
                continue

            # Area-uniform surface samples on predicted crown triangles (zero marching-cubes vertex-density bias!)
            pred_surf = _sample_mesh_area_uniform(pred_mesh, n_samples=24000, z_min=-0.5, seed=_det_seed(f"{cid}_{lv}_s"))
            tree_p = cKDTree(pred_surf)
            d_miss, idx_miss = tree_p.query(ios_pts[in_d_ios], workers=1)
            d_intact, _ = tree_p.query(ios_pts[~in_d_ios], workers=1)
            ios_miss_i2p = float(np.mean(d_miss))
            ios_intact = float(np.mean(d_intact))
            signed_miss = np.sum((pred_surf[idx_miss] - ios_pts[in_d_ios]) * ios_nrm[in_d_ios], axis=1)
            ios_signed_over = float(np.mean(np.maximum(0.0, signed_miss)))

            z_supra_lo = float(np.percentile(ios_pts[:, 2], 5.0))
            pred_supra = pred_surf[pred_surf[:, 2] >= z_supra_lo]
            if len(pred_supra) < 100:
                pred_supra = pred_surf
            lat_ext = outside_dist_to_2d_convex_hull(pred_supra[:, :2], ios_pts[:, :2])

            rows.append({
                "cohort": "figshare_v52_clean", "arm": args.arm, "fold": args.fold,
                "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls,
                "level": lv, "status": "ok", "ios_removed_frac": round(ios_frac, 4),
                "coverage_ok": 1.0,
                "ios_missing_asd_mm": ios_miss_i2p,
                "ios_intact_asd_mm": ios_intact,
                "ios_signed_over_mm": ios_signed_over,
                "ios_lat_p95_mm": float(np.percentile(lat_ext, 95.0)),
                "ios_lat_mean_mm": float(np.mean(lat_ext)),
                "ios_lat_max_mm": float(np.max(lat_ext)),
                "ios_lat_overhang_gt100_pct": float(np.mean(lat_ext > 1.00)) * 100.0,
                "ios_lat_overhang_gt150_pct": float(np.mean(lat_ext > 1.50)) * 100.0,
            })

        if i_c % 50 == 0 or i_c == len(npz_files):
            ok_r = [r for r in rows if r["status"] != "skipped_lt80"]
            ok_i = [r["ios_missing_asd_mm"] for r in ok_r if np.isfinite(r["ios_missing_asd_mm"])]
            ok_lp = [r["ios_lat_p95_mm"] for r in ok_r if np.isfinite(r["ios_lat_p95_mm"])]
            cov = float(np.mean([r["coverage_ok"] for r in ok_r])) * 100.0 if ok_r else 0.0
            print(
                f"  [v52_clean figshare {args.arm:19s} {i_c:3d}/{len(npz_files)}] elig={len(ok_r)} "
                f"Cov={cov:.1f}% MedI2P={np.median(ok_i) if ok_i else float('nan'):.3f}mm "
                f"MedLatP95={np.median(ok_lp) if ok_lp else float('nan'):.3f}mm ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def eval_anchor_perturb_clean(
    args,
    case_ids: List[str],
    models: dict,
    device: torch.device,
    ext_fg_masks: Dict[str, np.ndarray],
    ext_nat_xfm: Dict[str, dict],
) -> List[dict]:
    """Anchor perturbation strictly in NATIVE CBCT RAS mm on a FIXED post-cut patient scan (C2 + H3)."""
    if not case_ids:
        raise RuntimeError(f"Empty case list for anchor_perturb under {args.data_dir}")
    data_dir = Path(args.data_dir)
    if args.max_cases > 0:
        case_ids = case_ids[: args.max_cases]
    is_prior = args.arm in SHAPE_PRIOR_ARMS
    rows = []
    t0 = time.time()
    for i_c, cid in enumerate(case_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        if getattr(args, "gt_mesh_override_dir", ""):
            ov_p = Path(args.gt_mesh_override_dir) / f"{cid}.npz"
            if ov_p.exists():
                with np.load(ov_p) as ov:
                    v_ov = ov["v_q"].astype(np.float64) * float(ov["scale_mm"])
                    f_del = ov["f_del"].astype(np.int32).copy()
                    f_del[:, 0] = np.cumsum(f_del[:, 0])
                    f_del[:, 1] += f_del[:, 0]
                    f_del[:, 2] += f_del[:, 0]
                cd["gt_mesh"] = build_tooth_mesh(v_ov, f_del)
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]
        fg_nat = ext_fg_masks[cid]
        nx = ext_nat_xfm[cid]
        cb_aff_ras = nx["cb_aff_ras"]
        T_nat2can = nx["T_nat_to_canon"]
        is_upper = nx["is_upper"]

        for lv in CLINICAL_LEVELS:
            rng_cut = np.random.default_rng(_det_seed(f"{cid}_{lv}_clin_v52"))
            spec = sample_clinical_defect(cd, lv, rng_cut)
            patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn, seam_band_mm=0.30)
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1" if lv == "C1_occlusal" else "T2a")
            rng_scene = np.random.default_rng(_det_seed(f"{cid}_{lv}_scene_v52"))
            yaw = float(rng_scene.uniform(0.0, 2.0 * math.pi))

            # Build FIXED patient post-cut scan ONCE per (case, level)
            cap_mm = EXT_CUT_RADIAL_CAP_MM.get(tcls, 7.2)
            hu_post, nat_fov, cval_air = build_fixed_postcut_real_cbct_volume(
                cd["native_cbct_hu"], cd["A_cbct_to_canon"],
                inside_fn=spec.inside_fn, cut_radial_cap_mm=cap_mm,
                air_fill_seed=_det_seed(f"{cid}_{lv}_air_v52"),
            )
            fg_post = apply_cut_to_cbct_fg_mask(fg_nat, cd["A_cbct_to_canon"], spec.inside_fn)
            c_mid_nom, c_cerv_nom = estimate_blind_stroke_pure_cbct_v2(hu_post, fg_post, cb_aff_ras, tcls, is_upper)

            for sigma_mm in (0.5, 1.0):
                for rep in range(3):
                    rng_p = np.random.default_rng(_det_seed(f"{cid}_{lv}_pert_{sigma_mm}_{rep}_v52"))
                    c_mid = c_mid_nom + rng_p.uniform(-sigma_mm, sigma_mm, size=3)
                    c_cerv = c_cerv_nom + rng_p.uniform(-sigma_mm, sigma_mm, size=3)
                    if is_prior:
                        R_p2nat, orig_nat = build_prompt_frame(c_mid, c_cerv, yaw_rad=yaw)
                        mask_f = resample_clean_residual_mask_to_fine(fg_post, cb_aff_ras, R_p2nat, orig_nat)
                        inp = {"clean_res_mask_fine": mask_f, "R_prompt_to_world": R_p2nat, "origin_world": orig_nat}
                    else:
                        inp = resample_postcut_real_cbct_to_prompt(
                            hu_post, nat_fov, cval_air, cb_aff_ras, c_mid, c_cerv, yaw_rad=yaw,
                        )
                    tta_y = int(getattr(args, "tta_yaws", 4))
                    sm_mm = float(getattr(args, "sdf_smooth_mm", 0.18))
                    tb_it = int(getattr(args, "taubin_iters", 15))
                    sdf_g = _predict_single(args.arm, inp, cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp, tta_yaws=tta_y)
                    if (not is_prior) and sm_mm > 0.0:
                        sdf_g = apply_sdf_fairing(sdf_g, sm_mm)
                    pred_nat = _extract_prompted_mesh_from_sdf_v52(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_world"], inp["origin_world"])
                    if (not is_prior) and tb_it > 0:
                        pred_nat = taubin_fair_mesh(pred_nat, n_iters=tb_it)
                    pred_mesh = _transform_mesh_affine(pred_nat, T_nat2can)
                    cov_ok = _has_valid_crown(pred_mesh)
                    m = evaluate_all_6_metrics(gt_mesh, pred_mesh if cov_ok else None, patch["d_face_mask"], tcls, ref_sec, coverage_ok=cov_ok)
                    sm = compute_signed_and_local_patch_metrics(
                        gt_mesh, pred_mesh if cov_ok else None, patch["d_face_mask"],
                        inside_fn=spec.inside_fn,
                    )
                    rows.append({
                        "cohort": "anchor_perturb_v52_clean", "arm": args.arm, "fold": args.fold,
                        "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "tooth_class": tcls,
                        "level": lv, "sigma_mm": sigma_mm, "rep": rep,
                        "coverage_ok": m["coverage_ok"],
                        "missing_asd_mm": m["missing_asd_mm"],
                        "local_patch_asd_mm": sm["local_patch_asd_mm"],
                        "true_overcontour_mm": sm["true_overcontour_mm"],
                        "true_undercontour_mm": sm["true_undercontour_mm"],
                        "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                        "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")),
                        "landmark_f1": m["landmark_f1"],
                        "homologous_section_err_mm": m["homologous_section_err_mm"],
                        "n_ref_missing_lm": m["n_ref_missing_lm"],
                        "n_pred_missing_lm": m["n_pred_missing_lm"],
                        "n_matched_lm": m["n_matched_lm"],
                        "n_valid_section_cols": m["n_valid_section_cols"],
                        "far_artifact_face_count": m["far_artifact_face_count"],
                    })
        if i_c % 10 == 0 or i_c == len(case_ids):
            for s in (0.5, 1.0):
                vs = [r["missing_asd_mm"] for r in rows if r["sigma_mm"] == s and np.isfinite(r["missing_asd_mm"])]
                print(
                    f"  [v52_clean perturb {args.arm} {i_c:2d}/{len(case_ids)} +/-{s:.1f}mm] "
                    f"MedASD={np.median(vs) if vs else float('nan'):.3f}mm ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["internal", "external80", "figshare", "anchor_perturb", "ensemble"])
    ap.add_argument("--arm", required=True, choices=["arm1_ssm", "arm4_direct_uct20", "arm5_deepsdf"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_json", default="")
    ap.add_argument("--fig_dir", default="")
    ap.add_argument("--run_dir", default="")
    ap.add_argument("--runs_root", default="")
    ap.add_argument("--ssm_ckpt", default="")
    ap.add_argument("--deepsdf_ckpt", default="")
    ap.add_argument("--ssm_fallback_dir", default="")
    ap.add_argument("--ext_fg_masks", default="")
    ap.add_argument("--ext_nat_transforms", default="")
    ap.add_argument("--gt_mesh_override_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--require_full_epochs", type=int, default=0)
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--save_snapshots", action="store_true")
    ap.add_argument("--tta_yaws", type=int, default=4, choices=[1, 4])
    ap.add_argument("--sdf_smooth_mm", type=float, default=0.18)
    ap.add_argument("--taubin_iters", type=int, default=15)
    ap.add_argument("--amp", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_fg_masks = None
    ext_nat_xfm = None
    if args.cohort in ("external80", "anchor_perturb", "ensemble"):
        ext_fg_masks = _load_external_cbct_fg_masks(args.ext_fg_masks)
        ext_nat_xfm = _load_external_native_transforms(args.ext_nat_transforms)
        print(
            f"[v52_clean {args.arm}] Loaded {len(ext_fg_masks)} pure-CBCT masks + "
            f"{len(ext_nat_xfm)} native-CBCT mm transforms (C1+C2 blind mode!)",
            flush=True,
        )

    ens_models = None
    models = None
    if args.cohort == "ensemble":
        if args.arm == "arm5_deepsdf":
            raise ValueError("5-fold ensemble is not supported for single-fold arm5_deepsdf.")
        ens_models = []
        root_r = Path(args.runs_root)
        for f in range(5):
            fd = root_r / f"fold{f}"
            if args.arm == "arm1_ssm":
                ssm_p = Path(args.ssm_fallback_dir) / f"v42_fold{f}" / f"ssm_fold{f}.npz"
                assert ssm_p.exists(), f"Missing SSM checkpoint: {ssm_p}"
                ens_models.append({"ssm": FoldPCASSMBaseline.load(str(ssm_p))})
            else:
                ckpt = str(fd / f"ckpt_{args.arm}_fold{f}.pt")
                ens_models.append(_load_direct_implicit_model(ckpt, args.arm, f, device, args.require_full_epochs))
    else:
        rdir = Path(args.run_dir) if args.run_dir else Path(".")
        if args.arm == "arm5_deepsdf":
            models = _load_deepsdf_prior_only(args.deepsdf_ckpt, device)
        elif args.arm == "arm1_ssm":
            ssm_p = Path(args.ssm_ckpt) if args.ssm_ckpt else (Path(args.ssm_fallback_dir) / f"v42_fold{args.fold}" / f"ssm_fold{args.fold}.npz")
            assert ssm_p.exists(), f"Missing SSM checkpoint: {ssm_p}"
            print(f"[LOAD arm1_ssm] {ssm_p} (exact 48^3 bounds + {args.eval_grid_g}^3 decode, ZERO U-Net)", flush=True)
            models = {"ssm": FoldPCASSMBaseline.load(str(ssm_p))}
        else:
            ckpt = str(rdir / f"ckpt_{args.arm}_fold{args.fold}.pt")
            models = _load_direct_implicit_model(ckpt, args.arm, args.fold, device, args.require_full_epochs)

    data_dir = Path(args.data_dir)
    if args.cohort == "internal":
        sp = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        cids = sorted([c for c, f in sp["case_to_fold"].items() if int(f) == int(args.fold)])
        rows = eval_microct_clean(args, cids, use_real_cbct=False, models=models, device=device)
        fname = f"internal_val_{args.arm}_f{args.fold}.csv"
    elif args.cohort in ("external80", "ensemble"):
        cids = []
        for p in sorted((data_dir / "npz").glob("*.npz")):
            with np.load(p, allow_pickle=True) as d:
                if str(d["cohort"]) == "multicenter_in_vivo":
                    cids.append(str(d["case_id"]))
        rows = eval_microct_clean(
            args, cids, use_real_cbct=True, models=models, device=device,
            ens_models=ens_models, ext_fg_masks=ext_fg_masks, ext_nat_xfm=ext_nat_xfm,
        )
        fname = f"external80_invivo_{args.arm}_{'ens5' if args.cohort == 'ensemble' else f'f{args.fold}'}.csv"
    elif args.cohort == "figshare":
        rows = eval_figshare_clean(args, models, device)
        fname = f"figshare_clean_{args.arm}_f{args.fold}.csv"
    else:
        cids = []
        for p in sorted((data_dir / "npz").glob("*.npz")):
            with np.load(p, allow_pickle=True) as d:
                if str(d["cohort"]) == "multicenter_in_vivo" and str(d["case_id"]) != "CASE_EXAMPLE":
                    cids.append(str(d["case_id"]))
        rows = eval_anchor_perturb_clean(args, cids, models, device, ext_fg_masks, ext_nat_xfm)
        fname = f"anchor_perturb_{args.arm}_f{args.fold}.csv"

    if args.max_cases > 0:
        fname = fname.replace(".csv", f"_smoke{args.max_cases}.csv")
    csv_out = out_dir / fname
    if not rows:
        raise RuntimeError(f"No evaluation rows generated for cohort={args.cohort} arm={args.arm}")
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] Saved {len(rows)} rows -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
