#!/usr/bin/env python3
"""Objective Individualized Crown Geometry Evaluation Suite.

Implements the primary quantitative metrics:
  1. End-to-end coverage (all eligible cases in denominator)
  2. Area-weighted bidirectional missing-surface D ASD (mm), WITH far-spike inclusion
     (NO far clipping window!)
  3. Named missing-landmark detection F1 (detected symmetrically on COMPLETE meshes
     first, then assigned to D; Hungarian matching maximizing m then minimizing distance)
  4. Conditional 3D Euclidean error (mm) on matched landmarks (never imputed)
  5. Fixed homologous section groove / incisal-edge / lingual-fossa profile error (mm)
     (ZERO lateral shifting, ZERO re-registration, ZERO recentering on predicted groove!)
  6. Paired individualization gain = SSM_ASD_D - Model_ASD_D (mm)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .geometry import ToothMesh, exact_point_to_mesh_distance, ray_mesh_max_h


def compute_missing_surface_asd(
    gt_mesh: ToothMesh,
    pred_mesh: Optional[ToothMesh],
    d_face_mask: np.ndarray,
    tau_reg_mm: float = 0.50,
    crown_z_min_mm: float = -0.50,
) -> Dict[str, float]:
    """Metric #2: Area-weighted bidirectional point-to-triangle ASD on true removed patch D.

    Evaluated strictly on predicted CROWN faces (z >= crown_z_min_mm = -0.50 mm, excluding
    subgingival root and any box-boundary root-apex cut cap at z = -9.5 mm).
    Zero far clipping window on the crown: ANY predicted crown face whose nearest reference
    face lies in D OR whose distance to the entire GT surface exceeds tau_reg_mm (hallucinated
    outward spike, fused adjacent crown, or fused opposing crown!) is included in D_hat and
    strictly penalized.
    """
    if pred_mesh is None or len(pred_mesh.faces) < 100 or not np.any(d_face_mask):
        return {
            "missing_asd_mm": float("nan"),
            "gt_to_pred_mm": float("nan"),
            "pred_to_gt_mm": float("nan"),
            "d_hat_area_mm2": 0.0,
            "far_artifact_face_count": 0,
        }

    # Restrict predicted faces strictly to crown domain (z >= crown_z_min_mm)
    pred_crown_mask = pred_mesh.face_centroids[:, 2] >= float(crown_z_min_mm)
    if not np.any(pred_crown_mask):
        return {
            "missing_asd_mm": float("nan"),
            "gt_to_pred_mm": float("nan"),
            "pred_to_gt_mm": float("nan"),
            "d_hat_area_mm2": 0.0,
            "far_artifact_face_count": 0,
        }

    # Classify predicted CROWN faces into D_hat:
    # nearest reference face in D OR distance to entire GT surface > tau_reg_mm (NO far clip!)
    crown_idx = np.flatnonzero(pred_crown_mask)
    dist_pred_to_full_gt, nearest_gt_face = exact_point_to_mesh_distance(
        pred_mesh.face_centroids[crown_idx], gt_mesh, face_subset_mask=None, k_candidates=16
    )
    in_d_nearest = d_face_mask[nearest_gt_face]
    far_artifact = dist_pred_to_full_gt > float(tau_reg_mm)
    d_hat_mask = np.zeros(len(pred_mesh.faces), dtype=bool)
    d_hat_mask[crown_idx[in_d_nearest | far_artifact]] = True

    if not np.any(d_hat_mask):
        # Model failed to generate any surface corresponding to D -> evaluate D against full pred
        dist_gt_to_pred, _ = exact_point_to_mesh_distance(
            gt_mesh.face_centroids[d_face_mask], pred_mesh, face_subset_mask=None, k_candidates=16
        )
        gt_areas = gt_mesh.face_areas[d_face_mask]
        gt2p = float(np.sum(dist_gt_to_pred * gt_areas) / max(float(gt_areas.sum()), 1e-12))
        return {
            "missing_asd_mm": gt2p,
            "gt_to_pred_mm": gt2p,
            "pred_to_gt_mm": float("nan"),
            "d_hat_area_mm2": 0.0,
            "far_artifact_face_count": int(far_artifact.sum()),
        }

    # Direction 1: GT D -> Pred D_hat (area-weighted by GT D faces)
    dist_gt_to_dhat, _ = exact_point_to_mesh_distance(
        gt_mesh.face_centroids[d_face_mask], pred_mesh, face_subset_mask=d_hat_mask, k_candidates=16
    )
    gt_areas = gt_mesh.face_areas[d_face_mask]
    gt_to_pred = float(np.sum(dist_gt_to_dhat * gt_areas) / max(float(gt_areas.sum()), 1e-12))

    # Direction 2: Pred D_hat -> GT D (area-weighted by Pred D_hat faces)
    dist_dhat_to_gt, _ = exact_point_to_mesh_distance(
        pred_mesh.face_centroids[d_hat_mask], gt_mesh, face_subset_mask=d_face_mask, k_candidates=16
    )
    pred_areas = pred_mesh.face_areas[d_hat_mask]
    pred_to_gt = float(np.sum(dist_dhat_to_gt * pred_areas) / max(float(pred_areas.sum()), 1e-12))

    asd = 0.5 * (gt_to_pred + pred_to_gt)
    return {
        "missing_asd_mm": asd,
        "gt_to_pred_mm": gt_to_pred,
        "pred_to_gt_mm": pred_to_gt,
        "d_hat_area_mm2": float(pred_areas.sum()),
        "far_artifact_face_count": int(far_artifact.sum()),
    }


def _snap_to_mesh_verts(pts: np.ndarray, verts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    tree = cKDTree(verts)
    _, idx = tree.query(pts, k=1)
    return verts[idx].astype(np.float64)


def detect_named_landmarks_complete(
    mesh: ToothMesh,
    tooth_class: str,
    grid_step_mm: float = 0.10,
) -> Dict[str, np.ndarray]:
    """Symmetric named anatomical landmark detector executed identically on COMPLETE meshes
    (both reference S_GT and predicted S_hat BEFORE assignment to missing patch D).

    - Posterior ('premolar', 'molar'):
        * 'cusp_tip': local height maxima on upper occlusal surface (adaptive NMS 1.5 / 2.0 mm)
        * 'fossa_nadir': local height minima strictly inside eroded occlusal table interior
    - Anterior ('anterior'):
        * 'incisal_corner': mesial/distal incisal endpoints + incisal midpoint / canine tip
        * 'lingual_fossa_nadir': deepest local concavity on lingual middle-crown surface
    """
    verts = mesh.verts
    normals = mesh.normals
    crown_mask = verts[:, 2] >= 0.0
    cv = verts[crown_mask]
    cn = normals[crown_mask]
    if len(cv) < 80:
        return {}
    h_c = float(np.percentile(cv[:, 2], 99.5))

    if tooth_class == "anterior":
        # 1. Incisal ridge landmarks: vertices in top 15% of crown height with upward normal
        inc_mask = (cv[:, 2] >= 0.85 * h_c) & (cn[:, 2] > 0.05)
        inc_v = cv[inc_mask]
        if len(inc_v) < 10:
            inc_v = cv[cv[:, 2] >= np.percentile(cv[:, 2], 92.0)]
        # Order along principal horizontal axis (XY major axis of incisal ridge)
        xy = inc_v[:, :2] - inc_v[:, :2].mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        u_md = vt[0]
        proj = (inc_v[:, :2] - inc_v[:, :2].mean(axis=0)) @ u_md
        p_lo, p_hi = np.percentile(proj, [5.0, 95.0])
        inc_pts = []
        for q_val in (p_lo, 0.5 * (p_lo + p_hi), p_hi):
            band = np.abs(proj - q_val) <= max(0.35, 0.08 * (p_hi - p_lo))
            if band.any():
                sub = inc_v[band]
                inc_pts.append(sub[int(np.argmax(sub[:, 2]))])
        inc_arr = _snap_to_mesh_verts(np.array(inc_pts, dtype=np.float64), verts) if inc_pts else np.zeros((0, 3))

        # 2. Lingual fossa nadir: deepest inward concavity on lingual middle-crown surface
        #    measured relative to mesial/distal marginal ridges at the SAME height z (immune to vertical taper!)
        u_bl = np.array([-u_md[1], u_md[0]], dtype=np.float64)
        mid_mask = (cv[:, 2] >= 0.28 * h_c) & (cv[:, 2] <= 0.72 * h_c)
        mv = cv[mid_mask]
        mn = cn[mid_mask]
        best_nadir = np.zeros((0, 3), dtype=np.float64)
        if len(mv) >= 30:
            c_xy = mv[:, :2].mean(axis=0)
            best_concavity = -1e9
            for sign in (1.0, -1.0):
                d_bl = sign * u_bl
                face_m = (mn[:, 0] * d_bl[0] + mn[:, 1] * d_bl[1]) > 0.35
                if face_m.sum() < 20:
                    continue
                fv = mv[face_m]
                s_md = (fv[:, :2] - c_xy) @ u_md
                r_bl = (fv[:, :2] - c_xy) @ d_bl
                lo_m, hi_m = np.percentile(s_md, [25.0, 75.0])
                center_m = (s_md >= lo_m) & (s_md <= hi_m)
                margin_m = ~center_m
                if center_m.sum() >= 5 and margin_m.sum() >= 5:
                    # Detrend linear vertical crown taper r_bl(z) ~ a*z + b on this face before scoring concavity
                    coef = np.polyfit(fv[:, 2], r_bl, deg=1)
                    r_detrend = r_bl - (coef[0] * fv[:, 2] + coef[1])
                    concavity = float(np.median(r_detrend[margin_m]) - np.percentile(r_detrend[center_m], 15.0))
                    if concavity > best_concavity:
                        best_concavity = concavity
                        cand_idx = np.flatnonzero(center_m)
                        # Prefer true interior lingual fossa concavity (away from artificial z cutoffs)
                        z_norm = (fv[cand_idx, 2] - 0.50 * h_c) / max(0.22 * h_c, 0.5)
                        score = r_detrend[cand_idx] + 0.12 * (z_norm ** 2)
                        best_i = int(cand_idx[int(np.argmin(score))])
                        best_nadir = fv[best_i : best_i + 1].copy()
        return {
            "incisal_landmark": inc_arr,
            "lingual_fossa_nadir": best_nadir,
        }

    # Posterior tooth ('premolar' or 'molar')
    occ_mask = (cv[:, 2] >= 0.42 * h_c) & (cn[:, 2] > 0.12)
    ov = cv[occ_mask]
    if len(ov) < 50:
        return {"cusp_tip": np.zeros((0, 3)), "fossa_nadir": np.zeros((0, 3))}

    x0, y0 = float(ov[:, 0].min()) - 0.5, float(ov[:, 1].min()) - 0.5
    nx = max(10, int(np.ceil((float(ov[:, 0].max()) + 0.5 - x0) / grid_step_mm)) + 1)
    ny = max(10, int(np.ceil((float(ov[:, 1].max()) + 0.5 - y0) / grid_step_mm)) + 1)

    H = np.full((nx, ny), -1e6, dtype=np.float64)
    ix = np.clip(np.round((ov[:, 0] - x0) / grid_step_mm).astype(int), 0, nx - 1)
    iy = np.clip(np.round((ov[:, 1] - y0) / grid_step_mm).astype(int), 0, ny - 1)
    np.maximum.at(H, (ix, iy), ov[:, 2])
    valid = H > -1e5
    if valid.sum() < 30:
        return {"cusp_tip": np.zeros((0, 3)), "fossa_nadir": np.zeros((0, 3))}

    # Fill tiny holes inside valid occlusal height map via nearest valid pixel before smoothing
    from scipy.ndimage import binary_fill_holes as bfh

    valid_filled = bfh(valid)
    v_coords = np.argwhere(valid)
    tree_px = cKDTree(v_coords)
    missing_in = valid_filled & (~valid)
    if missing_in.any():
        m_coords = np.argwhere(missing_in)
        _, nn = tree_px.query(m_coords, k=1)
        H[m_coords[:, 0], m_coords[:, 1]] = H[v_coords[nn, 0], v_coords[nn, 1]]
        valid = valid_filled

    z_med = float(np.median(H[valid]))
    H_pad = np.where(valid, H, z_med - 2.0)
    Hs = gaussian_filter(H_pad, sigma=0.16 / grid_step_mm)

    # Adaptive parameters by tooth class
    is_molar = (tooth_class == "molar")
    nms_cusp = 2.0 if is_molar else 1.5
    max_cusps = 5 if is_molar else 2
    erode_px = max(3, int(round((1.15 if is_molar else 0.90) / grid_step_mm)))

    # 1. Cusp tips: local maxima on occlusal surface
    win_c = max(5, int(round(1.4 / grid_step_mm))) | 1
    loc_max = (Hs == maximum_filter(Hs, size=win_c)) & valid & (Hs >= float(np.percentile(H[valid], 50.0)))
    cand_c = np.argwhere(loc_max)
    cusps = []
    if len(cand_c) > 0:
        order = np.argsort(Hs[cand_c[:, 0], cand_c[:, 1]])[::-1]
        for k in order:
            px = x0 + cand_c[k, 0] * grid_step_mm
            py = y0 + cand_c[k, 1] * grid_step_mm
            pz = float(H[cand_c[k, 0], cand_c[k, 1]])
            if all(np.hypot(px - p[0], py - p[1]) >= nms_cusp for p in cusps):
                cusps.append([px, py, pz])
                if len(cusps) >= max_cusps:
                    break
    cusp_arr = _snap_to_mesh_verts(np.array(cusps, dtype=np.float64), ov) if cusps else np.zeros((0, 3))

    # 2. Fossa nadirs: local height minima strictly inside eroded occlusal table interior
    interior = binary_erosion(valid, iterations=erode_px)
    fossae = []
    if interior.sum() >= 10:
        H_high = np.where(valid, H, float(H[valid].max()) + 3.0)
        Hs_min = gaussian_filter(H_high, sigma=0.18 / grid_step_mm)
        win_f = max(5, int(round(1.2 / grid_step_mm))) | 1
        loc_min = (Hs_min == minimum_filter(Hs_min, size=win_f)) & interior
        # Require actual depression below occlusal rim (at least 0.20 mm below 85th percentile)
        rim_z = float(np.percentile(H[valid], 85.0))
        loc_min &= (Hs_min <= rim_z - 0.20)
        cand_f = np.argwhere(loc_min)
        if len(cand_f) == 0:
            # Fallback to single deepest point inside eroded occlusal interior
            int_coords = np.argwhere(interior)
            best_i = int(np.argmin(Hs_min[int_coords[:, 0], int_coords[:, 1]]))
            cand_f = int_coords[best_i : best_i + 1]
        order_f = np.argsort(Hs_min[cand_f[:, 0], cand_f[:, 1]])
        nms_fossa = 1.8 if is_molar else 1.4
        max_fossae = 3 if is_molar else 2
        for k in order_f:
            px = x0 + cand_f[k, 0] * grid_step_mm
            py = y0 + cand_f[k, 1] * grid_step_mm
            pz = float(H[cand_f[k, 0], cand_f[k, 1]])
            if all(np.hypot(px - p[0], py - p[1]) >= nms_fossa for p in fossae):
                fossae.append([px, py, pz])
                if len(fossae) >= max_fossae:
                    break
    fossa_arr = _snap_to_mesh_verts(np.array(fossae, dtype=np.float64), ov) if fossae else np.zeros((0, 3))
    return {"cusp_tip": cusp_arr, "fossa_nadir": fossa_arr}


def compute_missing_landmark_metrics(
    gt_mesh: ToothMesh,
    pred_mesh: Optional[ToothMesh],
    d_face_mask: np.ndarray,
    tooth_class: str,
    match_tol_mm: float = 1.50,
    tau_reg_mm: float = 0.50,
) -> Dict[str, float]:
    """Metrics #3 (Named Missing-Landmark F1) & #4 (Conditional 3D Euclidean Error, mm).

    Detects landmarks symmetrically on COMPLETE gt_mesh and pred_mesh first, then assigns
    both GT and Pred landmarks to missing domain D using the EXACT same symmetric rule
    aligned with Metric #2 (nearest face on complete reference mesh S_GT lies in D, OR
    for Pred, distance to entire S_GT exceeds tau_reg_mm to penalize hallucinated spikes).
    Guarantees ideal (pred == GT) yields identical assignments and F1 == 1.0000.
    Hungarian matching maximizes matched count m first, then minimizes total 3D distance
    within match_tol_mm. Never imputes unmatched landmarks.
    """
    gt_lm = detect_named_landmarks_complete(gt_mesh, tooth_class)
    if pred_mesh is None or len(pred_mesh.faces) < 100:
        # Count GT missing landmarks using the exact same symmetric rule
        n_ref_total = 0
        for pts in gt_lm.values():
            if len(pts) > 0:
                _, nearest_f = exact_point_to_mesh_distance(pts, gt_mesh, face_subset_mask=None)
                n_ref_total += int(d_face_mask[nearest_f].sum())
        return {
            "landmark_f1": 0.0 if n_ref_total > 0 else float("nan"),
            "landmark_3d_err_mm": float("nan"),
            "n_ref_missing_lm": n_ref_total,
            "n_pred_missing_lm": 0,
            "n_matched_lm": 0,
        }

    pred_lm = detect_named_landmarks_complete(pred_mesh, tooth_class)

    n_ref_total = 0
    n_pred_total = 0
    matched_dists: List[float] = []

    for cls_name, gt_pts in gt_lm.items():
        pred_pts = pred_lm.get(cls_name, np.zeros((0, 3)))

        # Symmetric assignment to missing domain D via nearest face on COMPLETE reference S_GT
        if len(gt_pts) > 0:
            _, nearest_f_gt = exact_point_to_mesh_distance(gt_pts, gt_mesh, face_subset_mask=None)
            gt_in_d = gt_pts[d_face_mask[nearest_f_gt]]
        else:
            gt_in_d = np.zeros((0, 3))

        # Pred assignment: nearest face on S_GT is in D, OR hallucinated peak protruding > tau_reg_mm
        if len(pred_pts) > 0:
            dist_p_full, nearest_f_p = exact_point_to_mesh_distance(pred_pts, gt_mesh, face_subset_mask=None)
            in_d_pred = d_face_mask[nearest_f_p] | (dist_p_full > float(tau_reg_mm))
            pred_in_d = pred_pts[in_d_pred]
        else:
            pred_in_d = np.zeros((0, 3))

        nr, np_ = len(gt_in_d), len(pred_in_d)
        n_ref_total += nr
        n_pred_total += np_
        if nr == 0 or np_ == 0:
            continue

        # Pairwise distance matrix + exact maximum-cardinality minimum-weight matching <= match_tol_mm
        dist_mat = np.linalg.norm(gt_in_d[:, None, :] - pred_in_d[None, :, :], axis=-1)
        BIG = 1e4
        # Pad with dummy columns so unmatched rows cost 0, matched pairs within tol cost (-1000 + d)
        cost = np.zeros((nr, np_ + nr), dtype=np.float64)
        valid_pairs = dist_mat <= float(match_tol_mm)
        cost[:, :np_] = np.where(valid_pairs, -1000.0 + dist_mat, BIG)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if c < np_ and dist_mat[r, c] <= float(match_tol_mm):
                matched_dists.append(float(dist_mat[r, c]))

    m = len(matched_dists)
    if n_ref_total == 0 and n_pred_total == 0:
        f1 = float("nan")
    elif n_ref_total > 0 and m == 0:
        f1 = 0.0
    else:
        f1 = float(2.0 * m / max(n_ref_total + n_pred_total, 1))
    cond_err = float(np.mean(matched_dists)) if m > 0 else float("nan")

    return {
        "landmark_f1": f1,
        "landmark_3d_err_mm": cond_err,
        "n_ref_missing_lm": int(n_ref_total),
        "n_pred_missing_lm": int(n_pred_total),
        "n_matched_lm": int(m),
    }


def _resample_polyline(pts: np.ndarray, n_samples: int = 101) -> np.ndarray:
    """Uniform arc-length resampling of a 3D polyline gamma(t), t in [0, 1]."""
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)
    t_grid = np.linspace(0.0, total, n_samples)
    out = np.empty((n_samples, 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.interp(t_grid, cum, pts[:, d])
    return out


def extract_frozen_reference_sections(
    gt_mesh: ToothMesh,
    tooth_class: str,
    defect_level: str,
    grid_step_mm: float = 0.12,
) -> dict:
    """Extract scoring-only frozen homologous reference polyline / station on intact S_GT.

    Implements the evaluation protocol
      - Posterior: primary developmental groove floor polyline gamma(t) connecting mesial and
        distal fossae along the occlusal valley; 5 stations t in {0.1, 0.3, 0.5, 0.7, 0.9},
        v = [0, 0, 1], u = unit(z x (gamma(t+0.05) - gamma(t-0.05))).
      - Anterior proximal/incisal defects (C2_proximal, C3_wear, C4_extensive): incisal edge / canine mesiodistal
        ridge polyline gamma(t); 5 stations t in {0.1, 0.3, 0.5, 0.7, 0.9}, v = [0, 0, 1].
      - Anterior lingual-fossa cavity (C1_occlusal): single named lingual fossa nadir q,
        v = unit((I - z z^T)(q - c_CEJ)), u = z (NEVER substituting incisal edge!).
    """
    verts = gt_mesh.verts
    normals = gt_mesh.normals
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c_cej = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    cv = verts[verts[:, 2] >= 0.0]
    cn = normals[verts[:, 2] >= 0.0]
    h_c = float(np.percentile(cv[:, 2], 99.5))

    # Case 1: Anterior lingual-fossa cavity -> radial outward viewing vector v from mid-crown axis through q, u = z
    if tooth_class == "anterior" and defect_level == "C1_occlusal":
        lms = detect_named_landmarks_complete(gt_mesh, "anterior")
        nf = lms.get("lingual_fossa_nadir", np.zeros((0, 3)))
        if len(nf) == 0:
            return {"mode": "anterior_lingual_fossa", "stations": [], "polyline": np.zeros((0, 3))}
        q = nf[0].astype(np.float64)
        # Anchor radial origin at mid-crown slice centroid near q_z (immune to labial crown-root inclination!)
        slice_m = np.abs(cv[:, 2] - q[2]) <= max(0.8, 0.12 * h_c)
        c_slice = cv[slice_m].mean(axis=0) if slice_m.sum() >= 15 else c_cej
        v_rad = q - c_slice
        v_rad = v_rad - np.dot(v_rad, z_axis) * z_axis
        v_norm = float(np.linalg.norm(v_rad))
        if v_norm < 1e-4:
            return {"mode": "anterior_lingual_fossa", "stations": [], "polyline": np.zeros((0, 3))}
        v = v_rad / v_norm
        u = z_axis.copy()
        return {
            "mode": "anterior_lingual_fossa",
            "stations": [{"t": 0.5, "q": q, "u": u, "v": v}],
            "polyline": q[None, :],
        }

    # Case 2: Anterior incisal/canine ridge polyline
    if tooth_class == "anterior":
        inc_mask = (cv[:, 2] >= 0.80 * h_c) & (cn[:, 2] > 0.05)
        iv = cv[inc_mask]
        if len(iv) < 15:
            iv = cv[cv[:, 2] >= np.percentile(cv[:, 2], 90.0)]
        xy = iv[:, :2] - iv[:, :2].mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        u_md = vt[0]
        proj = (iv[:, :2] - iv[:, :2].mean(axis=0)) @ u_md
        p_lo, p_hi = np.percentile(proj, [4.0, 96.0])
        bins = np.linspace(p_lo, p_hi, 25)
        raw_pts = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (proj >= b0) & (proj <= b1)
            if m.any():
                sub = iv[m]
                raw_pts.append(sub[int(np.argmax(sub[:, 2]))])
        if len(raw_pts) < 4:
            return {"mode": "anterior_incisal", "stations": [], "polyline": np.zeros((0, 3))}
        poly = _resample_polyline(np.array(raw_pts, dtype=np.float64), n_samples=101)
        mode = "anterior_incisal"
    else:
        # Case 3: Posterior main developmental groove floor polyline strictly inside occlusal table basin
        is_molar = (tooth_class == "molar")
        occ_mask = (cv[:, 2] >= 0.52 * h_c) & (cn[:, 2] > 0.30)
        if occ_mask.sum() < 150:
            occ_mask = (cv[:, 2] >= 0.45 * h_c) & (cn[:, 2] > 0.18)
        ov = cv[occ_mask]
        x0, y0 = float(ov[:, 0].min()) - 0.5, float(ov[:, 1].min()) - 0.5
        nx = max(12, int(np.ceil((float(ov[:, 0].max()) + 0.5 - x0) / grid_step_mm)) + 1)
        ny = max(12, int(np.ceil((float(ov[:, 1].max()) + 0.5 - y0) / grid_step_mm)) + 1)
        H = np.full((nx, ny), -1e6, dtype=np.float64)
        ix = np.clip(np.round((ov[:, 0] - x0) / grid_step_mm).astype(int), 0, nx - 1)
        iy = np.clip(np.round((ov[:, 1] - y0) / grid_step_mm).astype(int), 0, ny - 1)
        np.maximum.at(H, (ix, iy), ov[:, 2])
        valid = H > -1e5
        from scipy.ndimage import binary_fill_holes as bfh

        valid = bfh(valid)
        edt_mm = distance_transform_edt(valid) * grid_step_mm
        max_edt = float(edt_mm.max())
        r_erode = min(1.35 if is_molar else 0.95, 0.50 * max_edt)
        interior = edt_mm >= r_erode
        if interior.sum() < 25:
            interior = edt_mm >= (0.35 * max_edt)
        int_ij = np.argwhere(interior)
        if len(int_ij) < 6:
            return {"mode": "posterior_groove", "stations": [], "polyline": np.zeros((0, 3))}

        # Fill interior holes cleanly before smoothing
        v_ij = np.argwhere(H > -1e5)
        tree_v = cKDTree(v_ij)
        miss = valid & (H <= -1e5)
        if miss.any():
            m_ij = np.argwhere(miss)
            _, nn = tree_v.query(m_ij, k=1)
            H[m_ij[:, 0], m_ij[:, 1]] = H[v_ij[nn, 0], v_ij[nn, 1]]
        H_pad = np.where(valid, H, float(np.median(H[valid])))
        Hs = gaussian_filter(H_pad, sigma=0.20 / grid_step_mm)

        # Find mesial & distal valley endpoints strictly inside the deep occlusal basin (never on outer wall!)
        int_xy = np.stack([x0 + int_ij[:, 0] * grid_step_mm, y0 + int_ij[:, 1] * grid_step_mm], axis=1)
        xy_c = int_xy - int_xy.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xy_c, full_matrices=False)
        u_major = vt[0]
        proj = xy_c @ u_major
        p_lo, p_hi = np.percentile(proj, [18.0, 82.0])
        end_a_cand = np.flatnonzero(proj <= p_lo)
        end_b_cand = np.flatnonzero(proj >= p_hi)
        z_int = Hs[int_ij[:, 0], int_ij[:, 1]]
        e_int = edt_mm[int_ij[:, 0], int_ij[:, 1]]
        r_rim = min(2.3 if is_molar else 1.5, 0.85 * max_edt)
        # Score combines groove depth + strong repulsion from outer rim
        end_score = z_int + 0.9 * np.maximum(0.0, r_rim - e_int) ** 2
        start_idx = int(end_a_cand[int(np.argmin(end_score[end_a_cand]))])
        goal_idx = int(end_b_cand[int(np.argmin(end_score[end_b_cand]))])

        # Shortest valley path on 8-connected interior grid: deep groove floor + rim repulsion
        z_floor = float(np.percentile(z_int, 5.0))
        idx_map = -np.ones((nx, ny), dtype=np.int32)
        idx_map[int_ij[:, 0], int_ij[:, 1]] = np.arange(len(int_ij), dtype=np.int32)
        rows, cols, wts = [], [], []
        for k, (i, j) in enumerate(int_ij):
            zk = max(0.0, float(Hs[i, j] - z_floor))
            ek = float(edt_mm[i, j])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        nk = int(idx_map[ni, nj])
                        if nk >= 0:
                            zn = max(0.0, float(Hs[ni, nj] - z_floor))
                            en = float(edt_mm[ni, nj])
                            step_d = grid_step_mm * (1.41421356 if (di != 0 and dj != 0) else 1.0)
                            rim_pen = max(0.0, r_rim - 0.5 * (ek + en)) ** 2
                            w = step_d * (0.12 + (0.5 * (zk + zn)) ** 2 + 1.4 * rim_pen)
                            rows.append(k)
                            cols.append(nk)
                            wts.append(w)
        g_mat = csr_matrix((wts, (rows, cols)), shape=(len(int_ij), len(int_ij)))
        _, pred = dijkstra(g_mat, directed=False, indices=start_idx, return_predecessors=True)
        path_nodes = []
        cur = goal_idx
        guard = 0
        while cur >= 0 and guard < len(int_ij) + 5:
            path_nodes.append(cur)
            if cur == start_idx:
                break
            cur = int(pred[cur])
            guard += 1
        if len(path_nodes) < 4:
            return {"mode": "posterior_groove", "stations": [], "polyline": np.zeros((0, 3))}
        path_nodes = path_nodes[::-1]
        raw_pts = np.stack(
            [
                x0 + int_ij[path_nodes, 0] * grid_step_mm,
                y0 + int_ij[path_nodes, 1] * grid_step_mm,
                H[int_ij[path_nodes, 0], int_ij[path_nodes, 1]],
            ],
            axis=1,
        )
        # Lightly smooth XY path (keeping Z anchored on mesh) and resample uniformly
        if len(raw_pts) >= 5:
            raw_pts[:, 0] = gaussian_filter(raw_pts[:, 0], sigma=1.2)
            raw_pts[:, 1] = gaussian_filter(raw_pts[:, 1], sigma=1.2)
        poly = _resample_polyline(raw_pts, n_samples=101)
        mode = "posterior_groove"

    # Build 5 fixed arc-length stations t in {0.1, 0.3, 0.5, 0.7, 0.9}
    stations = []
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        idx_c = int(round(t * 100))
        idx_m = max(0, int(round((t - 0.05) * 100)))
        idx_p = min(100, int(round((t + 0.05) * 100)))
        tang = poly[idx_p] - poly[idx_m]
        u_raw = np.cross(z_axis, tang)
        u_norm = float(np.linalg.norm(u_raw))
        if u_norm < 1e-6:
            continue
        u = u_raw / u_norm
        stations.append({"t": t, "q": poly[idx_c].copy(), "u": u, "v": z_axis.copy()})

    return {"mode": mode, "stations": stations, "polyline": poly}


def compute_homologous_section_profile_error(
    gt_mesh: ToothMesh,
    pred_mesh: Optional[ToothMesh],
    d_face_mask: np.ndarray,
    ref_sections: dict,
    s_step_mm: float = 0.08,
    j_half: int = 20,
    cap_mm: float = 3.0,
) -> Dict[str, float]:
    """Metric #5: Fixed homologous section groove / incisal-edge / lingual-fossa profile error (mm).

    Strict anti-cheating rules:
      - Uses ONLY the frozen reference stations (q, u, v) from intact S_GT.
      - Casts rays q + s*u + h*v for s = 0.08*j mm, j = -20..+20.
      - Retains ONLY columns whose GT intersection hit_face lies strictly inside removed patch D.
      - ZERO lateral shifting, ZERO re-registration, ZERO recentering on predicted groove!
      - Missing prediction hit is penalized at cap_mm = 3.0 mm.
    """
    stations = ref_sections.get("stations", [])
    if len(stations) == 0:
        return {
            "homologous_section_err_mm": float("nan"),
            "n_valid_cols": 0,
            "n_stations_hit": 0,
            "section_mode": ref_sections.get("mode", "unknown"),
        }

    s_vals = np.arange(-j_half, j_half + 1, dtype=np.float64) * float(s_step_mm)
    all_col_errs: List[float] = []
    stations_hit = 0
    debug_profiles = []

    for st in stations:
        q, u, v = st["q"], st["u"], st["v"]
        origins = q[None, :] + s_vals[:, None] * u[None, :]
        h_ref, hit_face_gt, _ = ray_mesh_max_h(origins, v, gt_mesh)
        valid_col = (hit_face_gt >= 0) & np.isfinite(h_ref)
        if valid_col.any():
            valid_col &= d_face_mask[np.maximum(hit_face_gt, 0)]
        n_v = int(valid_col.sum())
        if n_v == 0:
            continue
        stations_hit += 1
        if pred_mesh is None or len(pred_mesh.faces) < 100:
            col_errs = np.full(n_v, float(cap_mm), dtype=np.float64)
            h_pred_valid = np.full(n_v, np.nan, dtype=np.float64)
        else:
            h_pred, hit_face_p, _ = ray_mesh_max_h(origins[valid_col], v, pred_mesh)
            miss_p = (hit_face_p < 0) | (~np.isfinite(h_pred))
            col_errs = np.where(miss_p, float(cap_mm), np.minimum(np.abs(h_pred - h_ref[valid_col]), float(cap_mm)))
            h_pred_valid = h_pred
        all_col_errs.extend(col_errs.tolist())
        debug_profiles.append({
            "t": st["t"],
            "s_valid": s_vals[valid_col],
            "h_ref_valid": h_ref[valid_col],
            "h_pred_valid": h_pred_valid,
            "col_errs": col_errs,
        })

    if len(all_col_errs) == 0:
        return {
            "homologous_section_err_mm": float("nan"),
            "n_valid_cols": 0,
            "n_stations_hit": 0,
            "section_mode": ref_sections.get("mode", "unknown"),
            "profiles": debug_profiles,
        }

    return {
        "homologous_section_err_mm": float(np.mean(all_col_errs)),
        "n_valid_cols": int(len(all_col_errs)),
        "n_stations_hit": int(stations_hit),
        "section_mode": ref_sections.get("mode", "unknown"),
        "profiles": debug_profiles,
    }


def evaluate_all_6_metrics(
    gt_mesh: ToothMesh,
    pred_mesh: Optional[ToothMesh],
    d_face_mask: np.ndarray,
    tooth_class: str,
    ref_sections: dict,
    ssm_asd_mm: Optional[float] = None,
    coverage_ok: bool = True,
) -> Dict[str, float]:
    """Unified entry returning all 6 Main Table metrics cleanly."""
    if not coverage_ok or pred_mesh is None:
        lm = compute_missing_landmark_metrics(gt_mesh, None, d_face_mask, tooth_class)
        return {
            "coverage_ok": 0.0,
            "missing_asd_mm": float("nan"),
            "landmark_f1": lm["landmark_f1"],
            "landmark_3d_err_mm": float("nan"),
            "homologous_section_err_mm": float("nan"),
            "ssm_indiv_gain_mm": float("nan"),
            "n_ref_missing_lm": lm["n_ref_missing_lm"],
            "n_pred_missing_lm": 0,
            "n_matched_lm": 0,
            "n_valid_section_cols": 0,
            "far_artifact_face_count": 0,
        }

    m2 = compute_missing_surface_asd(gt_mesh, pred_mesh, d_face_mask)
    m34 = compute_missing_landmark_metrics(gt_mesh, pred_mesh, d_face_mask, tooth_class)
    m5 = compute_homologous_section_profile_error(gt_mesh, pred_mesh, d_face_mask, ref_sections)
    m6 = (
        float(ssm_asd_mm - m2["missing_asd_mm"])
        if (ssm_asd_mm is not None and np.isfinite(ssm_asd_mm) and np.isfinite(m2["missing_asd_mm"]))
        else float("nan")
    )

    return {
        "coverage_ok": 1.0,
        "missing_asd_mm": m2["missing_asd_mm"],
        "gt_to_pred_mm": m2["gt_to_pred_mm"],
        "pred_to_gt_mm": m2["pred_to_gt_mm"],
        "far_artifact_face_count": m2["far_artifact_face_count"],
        "landmark_f1": m34["landmark_f1"],
        "landmark_3d_err_mm": m34["landmark_3d_err_mm"],
        "n_ref_missing_lm": m34["n_ref_missing_lm"],
        "n_pred_missing_lm": m34["n_pred_missing_lm"],
        "n_matched_lm": m34["n_matched_lm"],
        "homologous_section_err_mm": m5["homologous_section_err_mm"],
        "n_valid_section_cols": m5["n_valid_cols"],
        "section_mode": m5["section_mode"],
        "ssm_indiv_gain_mm": m6,
        "_section_profiles": m5.get("profiles", []),
    }


def outside_dist_to_2d_convex_hull(pts_xy: np.ndarray, hull_xy: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean extrusion outside the convex hull of hull_xy (0 inside/on hull)."""
    from scipy.spatial import ConvexHull

    if len(hull_xy) < 4 or len(pts_xy) == 0:
        return np.zeros(len(pts_xy), dtype=np.float64)
    hull = ConvexHull(hull_xy)
    eq = hull.equations
    verts = hull_xy[hull.vertices]
    vals = pts_xy @ eq[:, :2].T + eq[:, 2][None, :]
    inside = np.all(vals <= 1e-9, axis=1)
    out_dist = np.zeros(len(pts_xy), dtype=np.float64)
    out_idx = np.flatnonzero(~inside)
    if len(out_idx) == 0:
        return out_dist
    p = pts_xy[out_idx]
    a = verts
    b = np.roll(verts, -1, axis=0)
    ab = b - a
    ab_len2 = np.sum(ab * ab, axis=1) + 1e-12
    chunk = 4096
    for s0 in range(0, len(p), chunk):
        pc = p[s0 : s0 + chunk]
        ap = pc[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((pc[:, None, :] - proj) ** 2, axis=2)
        out_dist[out_idx[s0 : s0 + chunk]] = np.sqrt(np.min(d2, axis=1))
    return out_dist
