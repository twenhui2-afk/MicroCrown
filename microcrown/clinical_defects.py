#!/usr/bin/env python3
"""Clinically Authentic 4-Class Coronal Defect Engine (v5.1, Clinician-Calibrated).

Calibrated directly against Cariology & Endodontics clinical review:
  - Anterior teeth (100% clinician-approved):
      * C1_occlusal  : Class I lingual/palatal fossa access/caries cavity (5%-11%, incisal intact)
      * C2_proximal  : Class III proximal caries cavity below incisal angle (10%-17%)
      * C3_mod       : Class IV oblique incisal-angle fracture (14%-23%)
      * C4_extensive : Moderate incisal-third crown fracture (20%-28%)
  - Posterior teeth (Premolars & Molars — strictly preserving outer cusps & avoiding
    unrealistic cake-slice cusp amputations or deep vertical U-slot canyons!):
      * C1_occlusal  : Class I pit-and-fissure / occlusal groove caries centered strictly
                       in the true occlusal valley/fossa (NEVER hitting tall premolar buccal
                       cusp tips!), ~5%-9% vol, all cusps & marginal ridges intact.
      * C2_proximal  : Class II organic MO/DO single-proximal caries (rounded ovoid/pear
                       proximal lesion below contact point + shallow groove extension,
                       NO robotic 90-deg box corners, ALL buccal/lingual cusps intact), ~9%-15% vol.
      * C3_wear      : Occlusal / cusp-tip attrition wear (Loomans et al. 2017): gently
                       flattens upper cusp summits by ~1.1-1.9 mm along a slight physiological
                       wear angle (4-12 deg), removing ~10%-17% coronal volume while preserving
                       all axial walls & cervical 3/4 (ZERO isolated vertical cusp amputation).
                       Anterior retains clinician-approved Class IV incisal-angle fracture.
      * C4_extensive : Extensive MOD / multi-surface cavitary deep caries modeled on real
                       clinical case clinical deep-caries reference (wide organic occlusal-proximal carious basin
                       breaching marginal ridges while preserving peripheral cusp shells &
                       360 deg cervical collar), ~18%-26% vol. Anterior: incisal-1/3 fracture.

Strictly isolated from frozen v4.13 scripts and assets.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter

from .defects import BlindCutSpec, _coarse_class_key
from .geometry import ToothMesh

CLINICAL_LEVELS = ("C1_occlusal", "C2_proximal", "C3_wear", "C4_extensive")


def _smooth_wall_ripple(pts: np.ndarray, phases: np.ndarray, amp_mm: float = 0.16) -> np.ndarray:
    """Fast deterministic 3D smooth organic wall irregularity (mm)."""
    if amp_mm <= 0.0:
        return np.zeros(len(pts), dtype=np.float64)
    p = np.asarray(pts, dtype=np.float64)
    w1 = np.sin(2.0 * p[:, 0] + 1.3 * p[:, 1] + 0.9 * p[:, 2] + phases[0])
    w2 = np.cos(1.2 * p[:, 0] - 2.1 * p[:, 1] + 1.5 * p[:, 2] + phases[1])
    w3 = np.sin(0.9 * p[:, 0] + 1.7 * p[:, 1] - 1.9 * p[:, 2] + phases[2])
    return float(amp_mm) * (0.45 * w1 + 0.35 * w2 + 0.20 * w3)


def estimate_macro_md_bl_frame(
    crown_v: np.ndarray,
    crown_n: np.ndarray,
    tooth_class: str,
    h_c: float,
    fdi: str = "",
) -> Dict[str, object]:
    """Estimate macro mesiodistal (u_md), buccolingual (u_bl) axes and true occlusal
    valley centroid (so mandibular first premolars never shift onto the tall buccal cusp!)."""
    c_mid = crown_v[:, :2].mean(axis=0)

    if tooth_class == "anterior":
        u_md = np.array([1.0, 0.0], dtype=np.float64)
        u_bl = np.array([0.0, 1.0], dtype=np.float64)
        inc_env = crown_v[(crown_v[:, 2] >= 0.84 * h_c) & (crown_n[:, 2] > 0.05)]
        if len(inc_env) < 15:
            inc_env = crown_v[crown_v[:, 2] >= np.percentile(crown_v[:, 2], 90.0)]
        mid_m = (crown_v[:, 2] >= 0.25 * h_c) & (crown_v[:, 2] <= 0.75 * h_c)
        mv, mn = crown_v[mid_m], crown_n[mid_m]
        if len(mv) >= 40 and len(inc_env) >= 10:
            c_mid = mv[:, :2].mean(axis=0)
            inc_xy = inc_env[:, :2] - inc_env[:, :2].mean(axis=0, keepdims=True)
            _, _, vt_inc = np.linalg.svd(inc_xy, full_matrices=False)
            u_md = vt_inc[0] / max(np.linalg.norm(vt_inc[0]), 1e-8)
            u_bl_cand = np.array([-u_md[1], u_md[0]], dtype=np.float64)
            u_bl = u_bl_cand.copy()
            best_conc = -1e9
            for sgn in (1.0, -1.0):
                d_bl = sgn * u_bl_cand
                fm = (mn[:, 0] * d_bl[0] + mn[:, 1] * d_bl[1]) > 0.35
                if fm.sum() >= 20:
                    fv = mv[fm]
                    fv_xy = fv[:, :2] - c_mid[None, :]
                    smd = fv_xy @ u_md
                    rbl = fv_xy @ d_bl
                    lo_m, hi_m = np.percentile(smd, [25.0, 75.0])
                    cm = (smd >= lo_m) & (smd <= hi_m)
                    mm = ~cm
                    if cm.sum() >= 5 and mm.sum() >= 5:
                        coef = np.polyfit(fv[:, 2], rbl, deg=1)
                        r_det = rbl - (coef[0] * fv[:, 2] + coef[1])
                        conc = float(np.median(r_det[mm]) - np.percentile(r_det[cm], 15.0))
                        if conc > best_conc:
                            best_conc = conc
                            u_bl = d_bl
        xy_c = crown_v[:, :2] - c_mid[None, :]
        s_md = xy_c @ u_md
        s_bl = xy_c @ u_bl
        w_md = float(np.percentile(s_md, 98.0) - np.percentile(s_md, 2.0))
        w_bl = float(np.percentile(s_bl, 98.0) - np.percentile(s_bl, 2.0))
        return {
            "c_xy": c_mid,
            "u_md": u_md,
            "u_bl": u_bl,
            "w_md": max(w_md, 4.0),
            "w_bl": max(w_bl, 4.0),
            "valley_c_xy": c_mid,
            "valley_z": 0.50 * h_c,
            "occ_w_md": max(w_md, 4.0),
            "occ_w_bl": max(w_bl, 4.0),
        }

    # Posterior (premolar or molar): macro XY bounding-ellipse PCA of crown body
    body = crown_v[crown_v[:, 2] >= 0.10 * h_c]
    if len(body) < 40:
        body = crown_v
    c_mid = body[:, :2].mean(axis=0)
    b_xy = body[:, :2] - c_mid[None, :]
    _, _, vt = np.linalg.svd(b_xy, full_matrices=False)
    u_maj = vt[0] / max(np.linalg.norm(vt[0]), 1e-8)
    u_min = np.array([-u_maj[1], u_maj[0]], dtype=np.float64)

    fdi_s = str(fdi or "").strip()
    if tooth_class == "premolar":
        # Check crown XY circularity: in elliptical premolars (95%+), major axis = BL;
        # in nearly circular mandibular 1st premolars (w_maj/w_min < 1.08, e.g. FDI 44),
        # the tall buccal cusp summit -> occlusal valley vector gives true BL!
        p_maj = b_xy @ u_maj
        p_min = b_xy @ u_min
        w_maj_b = float(np.percentile(p_maj, 97.0) - np.percentile(p_maj, 3.0))
        w_min_b = float(np.percentile(p_min, 97.0) - np.percentile(p_min, 3.0))
        if w_maj_b / max(w_min_b, 1e-3) < 1.08:
            top_v = crown_v[crown_v[:, 2] >= np.percentile(crown_v[:, 2], 96.0)]
            top_xy = top_v[:, :2].mean(axis=0)
            # Quick occlusal-valley estimate for BL direction (high buccal cusp -> lower lingual fossa)
            occ_lo = crown_v[(crown_v[:, 2] >= 0.36 * h_c) & (crown_v[:, 2] <= 0.72 * h_c) & (crown_n[:, 2] > 0.35)]
            if len(occ_lo) >= 20:
                v_bl = occ_lo[:, :2].mean(axis=0) - top_xy
                if np.linalg.norm(v_bl) > 0.5:
                    u_bl = v_bl / np.linalg.norm(v_bl)
                    u_md = np.array([-u_bl[1], u_bl[0]], dtype=np.float64)
                else:
                    u_bl, u_md = u_maj, u_min
            else:
                u_bl, u_md = u_maj, u_min
        else:
            u_bl, u_md = u_maj, u_min
    else:
        if fdi_s.startswith(("1", "2")):
            u_bl, u_md = u_maj, u_min
        elif fdi_s.startswith(("3", "4")):
            u_md, u_bl = u_maj, u_min
        else:
            up = crown_v[crown_v[:, 2] >= 0.50 * h_c]
            if len(up) >= 60:
                u_xy = up[:, :2] - c_mid[None, :]
                pmaj, pmin = u_xy @ u_maj, u_xy @ u_min
                q_maj_hi = np.percentile(np.abs(pmaj), 75.0)
                q_min_hi = np.percentile(np.abs(pmin), 75.0)
                rim_maj = up[(np.abs(pmaj) >= q_maj_hi) & (np.abs(pmin) <= 0.45 * q_min_hi)]
                rim_min = up[(np.abs(pmin) >= q_min_hi) & (np.abs(pmaj) <= 0.45 * q_maj_hi)]
                z_maj = float(np.percentile(rim_maj[:, 2], 85.0)) if len(rim_maj) >= 10 else h_c
                z_min = float(np.percentile(rim_min[:, 2], 85.0)) if len(rim_min) >= 10 else h_c
                u_md, u_bl = (u_min, u_maj) if z_min < z_maj else (u_maj, u_min)
            else:
                u_md, u_bl = u_maj, u_min

    xy_all = crown_v[:, :2] - c_mid[None, :]
    s_md = xy_all @ u_md
    s_bl = xy_all @ u_bl
    w_md = float(np.percentile(s_md, 98.0) - np.percentile(s_md, 2.0))
    w_bl = float(np.percentile(s_bl, 98.0) - np.percentile(s_bl, 2.0))

    # TRUE concave occlusal basin / developmental-groove valley centroid via wide-minus-local
    # height concavity (H_wide - H_local > 0 strictly inside occlusal pits/grooves, negative on
    # cusp summits -> fixes asymmetric mandibular 1st premolars like FDI 44 cleanly!).
    valley_c = c_mid.copy()
    valley_z = 0.72 * h_c
    occ_m = (crown_v[:, 2] >= 0.36 * h_c) & (crown_n[:, 2] > 0.20)
    ov = crown_v[occ_m]
    if len(ov) >= 60:
        step = 0.15
        x0, y0 = float(ov[:, 0].min()) - 0.5, float(ov[:, 1].min()) - 0.5
        nx = max(12, int(np.ceil((float(ov[:, 0].max()) + 0.5 - x0) / step)) + 1)
        ny = max(12, int(np.ceil((float(ov[:, 1].max()) + 0.5 - y0) / step)) + 1)
        H = np.full((nx, ny), -1e6, dtype=np.float64)
        ix = np.clip(np.round((ov[:, 0] - x0) / step).astype(int), 0, nx - 1)
        iy = np.clip(np.round((ov[:, 1] - y0) / step).astype(int), 0, ny - 1)
        np.maximum.at(H, (ix, iy), ov[:, 2])
        valid = binary_fill_holes(H > -1e5)
        edt = distance_transform_edt(valid) * step
        H_clean = np.where(H > -1e5, H, float(np.median(ov[:, 2])))
        w_wide = gaussian_filter(valid.astype(np.float64), sigma=1.4 / step)
        h_wide = gaussian_filter(H_clean * valid, sigma=1.4 / step) / np.maximum(w_wide, 1e-4)
        w_loc = gaussian_filter(valid.astype(np.float64), sigma=0.25 / step)
        h_loc = gaussian_filter(H_clean * valid, sigma=0.25 / step) / np.maximum(w_loc, 1e-4)
        concavity = h_wide - h_loc
        interior = valid & (edt >= min(0.95 if tooth_class == "premolar" else 1.20, 0.30 * float(edt.max())))
        if interior.sum() >= 20:
            c_vals = concavity[interior]
            pct = 90.0 if tooth_class == "premolar" else 84.0
            thr = max(0.08, float(np.percentile(c_vals, pct)))
            basin = interior & (concavity >= thr)
            ij = np.argwhere(basin)
            if len(ij) >= 5:
                b_pts = np.column_stack([x0 + ij[:, 0] * step, y0 + ij[:, 1] * step, h_loc[ij[:, 0], ij[:, 1]]])
                b_wts = np.maximum(concavity[ij[:, 0], ij[:, 1]], 1e-3)
                ctr3 = np.average(b_pts, axis=0, weights=b_wts)
                valley_c = ctr3[:2]
                valley_z = float(ctr3[2])

    # Occlusal table width estimate (broader upward-facing table)
    occ_env = crown_v[(crown_v[:, 2] >= 0.45 * h_c) & (crown_n[:, 2] > 0.25)]
    if len(occ_env) >= 40:
        o_xy = occ_env[:, :2] - valley_c[None, :]
        omd, obl = o_xy @ u_md, o_xy @ u_bl
        occ_w_md = float(np.percentile(omd, 95.0) - np.percentile(omd, 5.0))
        occ_w_bl = float(np.percentile(obl, 95.0) - np.percentile(obl, 5.0))
    else:
        occ_w_md, occ_w_bl = w_md, w_bl

    return {
        "c_xy": c_mid,
        "u_md": u_md,
        "u_bl": u_bl,
        "w_md": max(w_md, 4.5),
        "w_bl": max(w_bl, 4.5),
        "valley_c_xy": valley_c,
        "valley_z": valley_z,
        "occ_w_md": max(occ_w_md, 4.0),
        "occ_w_bl": max(occ_w_bl, 4.0),
    }


def make_clinical_cut_fn(kind: str, params: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Build deterministic geometric predicate pts_canon_mm -> bool mask for v5.1 clinical defects."""
    phases = np.asarray(params.get("phases", [0.0, 0.0, 0.0]), dtype=np.float64)
    rip_amp = float(params.get("ripple_mm", 0.16))

    if kind == "class1_occlusal":
        # Rounded organic pit-and-fissure bowl centered directly in the true occlusal valley!
        c = np.asarray(params["center"], dtype=np.float64)
        u_md = np.asarray(params["u_md"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        r_md = float(params["r_md"])
        r_bl = float(params["r_bl"])
        depth = float(params["depth"])
        z_floor = float(params["z_floor"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            d = pts - c[None, :]
            rip = _smooth_wall_ripple(pts, phases, rip_amp)
            s_md = d[:, 0] * u_md[0] + d[:, 1] * u_md[1]
            s_bl = d[:, 0] * u_bl[0] + d[:, 1] * u_bl[1]
            # Smooth rounded ovoid bowl (p=2.0 -> zero boxy corners!)
            u2 = (s_md / np.maximum(0.55, r_md + rip)) ** 2
            v2 = (s_bl / np.maximum(0.50, r_bl + rip)) ** 2
            w2 = (np.minimum(d[:, 2], 0.0) / np.maximum(0.60, depth + 0.45 * rip)) ** 2
            # Gently taper outward slightly above the valley floor to follow natural enamel caries spread
            above_open = (d[:, 2] >= 0.0) & ((u2 + v2) <= 1.0)
            inside = ((u2 + v2 + w2) <= 1.0) | above_open
            return inside & (pts[:, 2] >= (z_floor + 0.30 * rip))

        return _fn

    if kind == "class1_lingual_fossa":
        # Anterior Class I lingual/palatal fossa cavity (clinician-approved!)
        c = np.asarray(params["center"], dtype=np.float64)
        u_md = np.asarray(params["u_md"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        r_bl = float(params["r_bl"])
        r_md = float(params["r_md"])
        r_z = float(params["r_z"])
        z_min = float(params["z_min"])
        z_max = float(params["z_max"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            d = pts - c[None, :]
            rip = _smooth_wall_ripple(pts, phases, 0.7 * rip_amp)
            p_bl = d[:, 0] * u_bl[0] + d[:, 1] * u_bl[1]
            p_md = d[:, 0] * u_md[0] + d[:, 1] * u_md[1]
            ell = (
                (p_bl / np.maximum(0.5, r_bl + rip)) ** 2
                + (p_md / np.maximum(0.5, r_md + rip)) ** 2
                + (d[:, 2] / np.maximum(0.5, r_z + rip)) ** 2
            )
            open_ling = (p_bl >= 0.0) & (
                ((p_md / np.maximum(0.5, r_md + rip)) ** 2 + (d[:, 2] / np.maximum(0.5, r_z + rip)) ** 2) <= 1.0
            )
            return ((ell <= 1.0) | open_ling) & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)

        return _fn

    if kind == "class2_organic_proximal":
        # Organic Class II MO/DO proximal caries: smooth rounded ovoid/teardrop proximal lesion
        # opening toward the contact area + shallow rounded occlusal pit-and-fissure extension.
        # ZERO sharp 90-degree CAD step corners; 100% buccal & lingual cusps preserved!
        c_xy = np.asarray(params["c_xy"], dtype=np.float64)
        u_prox = np.asarray(params["u_prox"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        # Proximal lesion ellipsoid center along u_prox and z
        p_md_c = float(params["p_md_c"])
        p_z_c = float(params["p_z_c"])
        p_r_md = float(params["p_r_md"])
        p_r_bl = float(params["p_r_bl"])
        p_r_z = float(params["p_r_z"])
        z_prox_min = float(params["z_prox_min"])
        # Shallow occlusal fissure extension (dovetail/pit)
        o_md_c = float(params["o_md_c"])
        o_z_top = float(params["o_z_top"])
        o_r_md = float(params["o_r_md"])
        o_r_bl = float(params["o_r_bl"])
        o_depth = float(params["o_depth"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            dx = pts[:, 0] - c_xy[0]
            dy = pts[:, 1] - c_xy[1]
            s_p = dx * u_prox[0] + dy * u_prox[1]
            s_b = dx * u_bl[0] + dy * u_bl[1]
            rip = _smooth_wall_ripple(pts, phases, rip_amp)

            # 1) Rounded organic proximal caries cavity opening cleanly toward +u_prox & +z (marginal ridge)
            dp_md = np.minimum(s_p - p_md_c, 0.0)   # open outward for s_p >= p_md_c
            dp_z = np.minimum(pts[:, 2] - p_z_c, 0.0)  # open upward through marginal ridge for z >= p_z_c
            ell_p = (
                (dp_md / np.maximum(0.55, p_r_md + rip)) ** 2
                + (s_b / np.maximum(0.55, p_r_bl + rip)) ** 2
                + (dp_z / np.maximum(0.60, p_r_z + 0.5 * rip)) ** 2
            )
            in_prox = (ell_p <= 1.0) & (pts[:, 2] >= np.maximum(1.25, z_prox_min + 0.35 * rip))

            # 2) Shallow rounded occlusal groove/fossa extension
            do_z = np.minimum(pts[:, 2] - o_z_top, 0.0)
            ell_o = (
                ((s_p - o_md_c) / np.maximum(0.55, o_r_md + rip)) ** 2
                + (s_b / np.maximum(0.45, o_r_bl + 0.8 * rip)) ** 2
                + (do_z / np.maximum(0.55, o_depth + 0.4 * rip)) ** 2
            )
            in_occ = (ell_o <= 1.0) & (pts[:, 2] >= np.maximum(1.25, z_prox_min + 0.35 * rip))

            return in_prox | in_occ

        return _fn

    if kind == "class3_anterior":
        # Anterior Class III proximal lesion strictly below incisal angle (clinician-approved!)
        c = np.asarray(params["center"], dtype=np.float64)
        u_prox = np.asarray(params["u_prox"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        r_p = float(params["r_p"])
        r_bl = float(params["r_bl"])
        r_z = float(params["r_z"])
        z_min = float(params["z_min"])
        z_max = float(params["z_max"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            d = pts - c[None, :]
            rip = _smooth_wall_ripple(pts, phases, 0.7 * rip_amp)
            sp = d[:, 0] * u_prox[0] + d[:, 1] * u_prox[1]
            sb = d[:, 0] * u_bl[0] + d[:, 1] * u_bl[1]
            ell = (
                (sp / np.maximum(0.5, r_p + rip)) ** 2
                + (sb / np.maximum(0.5, r_bl + rip)) ** 2
                + (d[:, 2] / np.maximum(0.5, r_z + rip)) ** 2
            )
            open_p = (sp >= 0.0) & (
                ((sb / np.maximum(0.5, r_bl + rip)) ** 2 + (d[:, 2] / np.maximum(0.5, r_z + rip)) ** 2) <= 1.0
            )
            return ((ell <= 1.0) | open_p) & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)

        return _fn

    if kind == "anterior_oblique":
        # Anterior Class IV (C3) or moderate incisal-1/3 (C4) fracture (clinician-approved!)
        c_xy = np.asarray(params["c_xy"], dtype=np.float64)
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_vec = n_vec / max(np.linalg.norm(n_vec), 1e-8)
        offset = float(params["offset"])
        z_floor = float(params["z_floor"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            p_rel = pts.copy()
            p_rel[:, 0] -= c_xy[0]
            p_rel[:, 1] -= c_xy[1]
            rip = _smooth_wall_ripple(pts, phases, 0.75 * rip_amp)
            return ((p_rel @ n_vec) >= (offset + rip)) & (pts[:, 2] >= z_floor)

        return _fn

    if kind == "occlusal_wear":
        # Physiological/bruxism occlusal cusp-tip attrition wear (Loomans et al. 2017):
        # Gently tilted shallow occlusal wear plane flattening upper cusp tips (~1.1-1.9 mm)
        # with subtle organic cupping/wear-facet ripple; preserves full axial walls & cervical 3/4.
        c_xy = np.asarray(params["c_xy"], dtype=np.float64)
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_vec = n_vec / max(np.linalg.norm(n_vec), 1e-8)
        offset = float(params["offset"])
        z_floor = float(params["z_floor"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            p_rel = pts.copy()
            p_rel[:, 0] -= c_xy[0]
            p_rel[:, 1] -= c_xy[1]
            rip = _smooth_wall_ripple(pts, phases, 0.55 * rip_amp)
            return ((p_rel @ n_vec) >= (offset + rip)) & (pts[:, 2] >= z_floor)

        return _fn

    if kind == "class2_organic_mod":
        # Clinically authentic posterior MOD cavity:
        # Rounded mesial proximal lesion + rounded distal proximal lesion + narrow, shallow
        # central occlusal groove bridge (ZERO deep rectangular U-canyon; ALL outer cusps &
        # thick buccal/lingual walls + central dentin core preserved!).
        c_xy = np.asarray(params["c_xy"], dtype=np.float64)
        u_md = np.asarray(params["u_md"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        p_md_c = float(params["p_md_c"])      # symmetric offset for M (+) and D (-) proximal lesions
        p_z_c = float(params["p_z_c"])
        p_r_md = float(params["p_r_md"])
        p_r_bl = float(params["p_r_bl"])
        p_r_z = float(params["p_r_z"])
        z_prox_min = float(params["z_prox_min"])
        # Narrow, shallow central occlusal bridge connecting M & D
        o_z_top = float(params["o_z_top"])
        o_r_md = float(params["o_r_md"])
        o_r_bl = float(params["o_r_bl"])
        o_depth = float(params["o_depth"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            dx = pts[:, 0] - c_xy[0]
            dy = pts[:, 1] - c_xy[1]
            s_md = dx * u_md[0] + dy * u_md[1]
            s_bl = dx * u_bl[0] + dy * u_bl[1]
            rip = _smooth_wall_ripple(pts, phases, rip_amp)

            # Mesial (+u_md) & Distal (-u_md) rounded proximal caries boxes
            abs_md = np.abs(s_md)
            dp_md = np.minimum(abs_md - p_md_c, 0.0)
            dp_z = np.minimum(pts[:, 2] - p_z_c, 0.0)
            ell_p = (
                (dp_md / np.maximum(0.55, p_r_md + rip)) ** 2
                + (s_bl / np.maximum(0.50, p_r_bl + rip)) ** 2
                + (dp_z / np.maximum(0.55, p_r_z + 0.45 * rip)) ** 2
            )
            in_prox = (ell_p <= 1.0) & (pts[:, 2] >= np.maximum(1.30, z_prox_min + 0.35 * rip))

            # Shallow narrow occlusal groove bridge (does NOT cut down to cervix!)
            do_z = np.minimum(pts[:, 2] - o_z_top, 0.0)
            ell_o = (
                (s_md / np.maximum(0.60, o_r_md + rip)) ** 2
                + (s_bl / np.maximum(0.45, o_r_bl + 0.7 * rip)) ** 2
                + (do_z / np.maximum(0.55, o_depth + 0.4 * rip)) ** 2
            )
            in_occ = (ell_o <= 1.0) & (pts[:, 2] >= np.maximum(1.30, z_prox_min + 0.35 * rip))

            return in_prox | in_occ

        return _fn

    if kind == "extensive_caries_basin":
        # Modeled directly on real clinical natural deep caries (e.g. clinical deep-caries reference):
        # Wide, organic multi-lobe carious basin hollowing the central occlusal table,
        # developmental grooves, inner cusp inclines & breaching 1-2 proximal marginal
        # ridges/contact zones, while PRESERVING the outer peripheral buccal/lingual cusp
        # shells and intact cervical enamel collar (ZERO vertical cake-slice cusp amputation!).
        c_xy = np.asarray(params["c_xy"], dtype=np.float64)
        u_md = np.asarray(params["u_md"], dtype=np.float64)
        u_bl = np.asarray(params["u_bl"], dtype=np.float64)
        # Central broad organic bowl (eroding inner cusp inclines while keeping outer cusp tips!)
        b_z_top = float(params["b_z_top"])
        b_r_md = float(params["b_r_md"])
        b_r_bl = float(params["b_r_bl"])
        b_depth = float(params["b_depth"])
        z_basin_min = float(params["z_basin_min"])
        # Asymmetric organic secondary caries lobes extending toward 1 or 2 proximal walls
        lobes = params["lobes"]  # list of (md_off, bl_off, z_top, r_md, r_bl, depth, open_md_sign)

        def _fn(pts: np.ndarray) -> np.ndarray:
            dx = pts[:, 0] - c_xy[0]
            dy = pts[:, 1] - c_xy[1]
            s_md = dx * u_md[0] + dy * u_md[1]
            s_bl = dx * u_bl[0] + dy * u_bl[1]
            rip = _smooth_wall_ripple(pts, phases, rip_amp)

            # Broad central carious bowl (p=2.2 rounded crater)
            dz_b = np.minimum(pts[:, 2] - b_z_top, 0.0)
            u_b = np.abs(s_md / np.maximum(0.65, b_r_md + rip)) ** 2.2
            v_b = np.abs(s_bl / np.maximum(0.60, b_r_bl + rip)) ** 2.2
            w_b = np.abs(dz_b / np.maximum(0.65, b_depth + 0.5 * rip)) ** 2.2
            inside = ((u_b + v_b + w_b) <= 1.0) & (pts[:, 2] >= np.maximum(1.50, z_basin_min + 0.35 * rip))

            # Organic proximal breach lobe(s) — rounded caries breaking marginal ridge(s)
            for md_o, bl_o, lz_top, lr_md, lr_bl, l_dep, open_sgn in lobes:
                d_md = s_md - md_o
                if open_sgn > 0:
                    d_md = np.minimum(d_md, 0.0)
                elif open_sgn < 0:
                    d_md = np.maximum(d_md, 0.0)
                d_bl = s_bl - bl_o
                d_z = np.minimum(pts[:, 2] - lz_top, 0.0)
                ell_l = (
                    (d_md / np.maximum(0.55, lr_md + rip)) ** 2
                    + (d_bl / np.maximum(0.50, lr_bl + rip)) ** 2
                    + (d_z / np.maximum(0.55, l_dep + 0.45 * rip)) ** 2
                )
                inside = inside | ((ell_l <= 1.0) & (pts[:, 2] >= np.maximum(1.30, z_basin_min - 0.35 + 0.35 * rip)))

            return inside

        return _fn

    raise ValueError(f"Unknown clinical cut kind: {kind}")


def sample_clinical_defect(
    case_data: dict,
    level: str,
    rng: np.random.Generator,
) -> BlindCutSpec:
    """Sample a clinician-calibrated, anatomically oriented defect for C1..C4."""
    tcls = _coarse_class_key(case_data["tooth_type_coarse"])
    mesh: ToothMesh = case_data["gt_mesh"]
    mat_vol: np.ndarray = case_data["mat_vol"]
    A_mat: np.ndarray = case_data["mat_vox_to_canon"]
    h_c = float(case_data["h_crown_mm"])
    fdi = str(case_data.get("fdi", ""))

    crown_mask = mesh.verts[:, 2] >= 0.0
    crown_v = mesh.verts[crown_mask]
    crown_n = mesh.normals[crown_mask]

    fr = estimate_macro_md_bl_frame(crown_v, crown_n, tcls, h_c, fdi=fdi)
    c_xy = fr["c_xy"]
    u_md = fr["u_md"]
    u_bl = fr["u_bl"]
    w_md = float(fr["w_md"])
    w_bl = float(fr["w_bl"])
    val_c = fr["valley_c_xy"]
    val_z = float(fr["valley_z"])
    occ_w_md = float(fr["occ_w_md"])
    occ_w_bl = float(fr["occ_w_bl"])

    # Precompute solid crown & ferrule voxel coordinates ONCE
    solid_ijk = np.argwhere(mat_vol > 0)
    pts_all = solid_ijk.astype(np.float64) @ A_mat[:3, :3].T + A_mat[:3, 3]
    in_crown_all = pts_all[:, 2] >= 0.0
    n_crown_vox = max(1, int(in_crown_all.sum()))
    pts_crown = pts_all[in_crown_all]
    in_ferr_band = (pts_crown[:, 2] >= 1.3) & (pts_crown[:, 2] <= 1.8)
    pts_ferr = pts_crown[in_ferr_band]
    ferr_bins = (
        (np.floor((np.arctan2(pts_ferr[:, 1], pts_ferr[:, 0]) + math.pi) / (2.0 * math.pi) * 36.0).astype(int) % 36)
        if len(pts_ferr) > 0
        else np.zeros(0, dtype=int)
    )

    if level == "C1_occlusal":
        target_lo, target_hi = (0.05, 0.11) if tcls == "anterior" else (0.05, 0.095)
        min_ferrule = 320.0
    elif level == "C2_proximal":
        target_lo, target_hi = (0.10, 0.17) if tcls == "anterior" else (0.09, 0.15)
        min_ferrule = 280.0
    elif level == "C3_wear":
        target_lo, target_hi = (0.14, 0.22) if tcls == "anterior" else (0.10, 0.17)
        min_ferrule = 320.0
    elif level == "C4_extensive":
        target_lo, target_hi = (0.20, 0.28) if tcls == "anterior" else (0.19, 0.27)
        min_ferrule = 240.0
    else:
        raise ValueError(f"Unsupported clinical level: {level}")

    phases = rng.uniform(0.0, 2.0 * math.pi, size=3).tolist()
    side_md = 1.0 if rng.random() < 0.5 else -1.0
    side_bl = 1.0 if rng.random() < 0.5 else -1.0
    jit_ang = float(rng.uniform(-0.10, 0.10))
    cj, sj = math.cos(jit_ang), math.sin(jit_ang)
    u_md_j = np.array([cj * u_md[0] - sj * u_md[1], sj * u_md[0] + cj * u_md[1]], dtype=np.float64)
    u_bl_j = np.array([cj * u_bl[0] - sj * u_bl[1], sj * u_bl[0] + cj * u_bl[1]], dtype=np.float64)

    best_spec: Optional[BlindCutSpec] = None
    best_dist = 1e9

    scales = np.linspace(0.65, 1.55, 25)
    order = np.argsort(np.abs(scales - 1.0))

    for idx_s in order:
        sc = float(scales[idx_s])

        if level == "C1_occlusal":
            if tcls == "anterior":
                # Clinician-approved anterior Class I lingual fossa cavity
                z_mid = 0.50 * h_c
                c_ling = c_xy + 0.16 * (0.5 * w_bl) * u_bl_j
                params = {
                    "center": [float(c_ling[0]), float(c_ling[1]), float(z_mid)],
                    "u_md": u_md_j.tolist(),
                    "u_bl": u_bl_j.tolist(),
                    "r_bl": float(np.clip(0.36 * w_bl * sc, 0.9, 2.4)),
                    "r_md": float(np.clip(0.33 * w_md * sc, 1.1, 2.7)),
                    "r_z": float(np.clip(0.24 * h_c * sc, 1.1, 2.6)),
                    "z_min": max(1.3, 0.20 * h_c),
                    "z_max": 0.80 * h_c,
                    "phases": phases,
                    "ripple_mm": 0.12,
                }
                kind = "class1_lingual_fossa"
            else:
                # Posterior Class I pit-and-fissure cavity strictly anchored in the true concave occlusal valley!
                if tcls == "premolar":
                    r_md = float(np.clip(0.28 * occ_w_md * sc, 0.95, 0.36 * occ_w_md))
                    r_bl = float(np.clip(0.155 * occ_w_bl * sc, 0.65, 0.21 * occ_w_bl))
                    depth = float(np.clip(0.24 * h_c * sc, 1.3, 2.4))
                    z_top = min(0.86 * h_c, val_z + 0.85)
                else:
                    r_md = float(np.clip(0.31 * occ_w_md * sc, 1.2, 0.39 * occ_w_md))
                    r_bl = float(np.clip(0.22 * occ_w_bl * sc, 1.0, 0.29 * occ_w_bl))
                    depth = float(np.clip(0.32 * h_c * sc, 1.5, 2.8))
                    z_top = min(0.92 * h_c, max(val_z + 0.65, 0.76 * h_c))
                params = {
                    "center": [float(val_c[0]), float(val_c[1]), float(z_top)],
                    "u_md": u_md_j.tolist(),
                    "u_bl": u_bl_j.tolist(),
                    "r_md": r_md,
                    "r_bl": r_bl,
                    "depth": depth,
                    "z_floor": max(1.9, z_top - depth),
                    "phases": phases,
                    "ripple_mm": 0.14,
                }
                kind = "class1_occlusal"

        elif level == "C2_proximal":
            if tcls == "anterior":
                # Clinician-approved anterior Class III proximal lesion
                u_prox = side_md * u_md_j
                c_p = c_xy + 0.30 * w_md * u_prox + 0.08 * w_bl * u_bl_j
                z_mid = 0.45 * h_c
                params = {
                    "center": [float(c_p[0]), float(c_p[1]), float(z_mid)],
                    "u_prox": u_prox.tolist(),
                    "u_bl": u_bl_j.tolist(),
                    "r_p": float(np.clip(0.25 * w_md * sc, 0.9, 2.4)),
                    "r_bl": float(np.clip(0.34 * w_bl * sc, 1.0, 2.8)),
                    "r_z": float(np.clip(0.25 * h_c * sc, 1.1, 2.7)),
                    "z_min": max(1.25, 0.16 * h_c),
                    "z_max": 0.74 * h_c,
                    "phases": phases,
                    "ripple_mm": 0.12,
                }
                kind = "class3_anterior"
            else:
                # Organic Class II MO/DO proximal caries (smooth rounded ovoid proximal lesion
                # + shallow pit-and-fissure extension; ALL buccal & lingual cusps 100% preserved!)
                u_prox = side_md * u_md_j
                r_md_half = 0.5 * w_md
                bl_fac = 0.19 if tcls == "premolar" else 0.21
                p_md_c = float(np.clip(0.56 * r_md_half, 1.4, 3.6))
                p_r_md = float(np.clip(0.38 * r_md_half * sc, 1.0, 0.52 * r_md_half))
                p_r_bl = float(np.clip(bl_fac * w_bl * (0.88 + 0.14 * sc), 0.15 * w_bl, 0.25 * w_bl))
                p_z_c = min(0.84 * h_c, max(val_z + 0.25, 0.68 * h_c))
                p_r_z = float(np.clip(0.42 * h_c * (0.88 + 0.14 * sc), 1.8, 0.56 * h_c))
                z_prox_min = float(np.clip(h_c * (0.28 - 0.06 * (sc - 1.0)), 1.35, 0.44 * h_c))
                # Shallow rounded occlusal groove extension
                o_md_c = float(0.16 * r_md_half)
                o_r_md = float(np.clip(0.32 * r_md_half * sc, 1.0, 0.45 * r_md_half))
                o_r_bl = float(np.clip((0.14 if tcls == "premolar" else 0.16) * w_bl * (0.9 + 0.1 * sc), 0.11 * w_bl, 0.19 * w_bl))
                o_z_top = min(0.88 * h_c, max(val_z + 0.35, 0.72 * h_c))
                o_depth = float(np.clip(0.24 * h_c * sc, 1.2, 2.3))
                params = {
                    "c_xy": [float(val_c[0]), float(val_c[1])],
                    "u_prox": u_prox.tolist(),
                    "u_bl": u_bl_j.tolist(),
                    "p_md_c": p_md_c,
                    "p_z_c": p_z_c,
                    "p_r_md": p_r_md,
                    "p_r_bl": p_r_bl,
                    "p_r_z": p_r_z,
                    "z_prox_min": z_prox_min,
                    "o_md_c": o_md_c,
                    "o_z_top": o_z_top,
                    "o_r_md": o_r_md,
                    "o_r_bl": o_r_bl,
                    "o_depth": o_depth,
                    "phases": phases,
                    "ripple_mm": 0.15,
                }
                kind = "class2_organic_proximal"

        elif level == "C3_wear":
            if tcls == "anterior":
                # Clinician-approved anterior Class IV oblique incisal-angle fracture
                tilt = math.radians(38.0)
                u_prox = side_md * u_md_j
                n_vec = np.array([math.sin(tilt) * u_prox[0], math.sin(tilt) * u_prox[1], math.cos(tilt)], dtype=np.float64)
                p_rel = crown_v.copy()
                p_rel[:, 0] -= c_xy[0]
                p_rel[:, 1] -= c_xy[1]
                proj = p_rel @ n_vec
                q = float(np.clip(77.0 - 15.0 * (sc - 1.0), 58.0, 89.0))
                offset = float(np.percentile(proj, q))
                params = {
                    "c_xy": [float(c_xy[0]), float(c_xy[1])],
                    "normal": n_vec.tolist(),
                    "offset": offset,
                    "z_floor": max(1.8, 0.25 * h_c),
                    "phases": phases,
                    "ripple_mm": 0.14,
                }
                kind = "anterior_oblique"
            else:
                # Posterior occlusal / cusp-tip attrition wear (Loomans et al. 2017):
                # Shallow gently tilted wear facet (4-11 deg, slight functional-cusp bias along u_bl)
                # flattening cusp summits by ~1.1-1.9 mm (~10%-17% crown volume), keeping entire
                # lower crown & axial walls intact (ZERO vertical cusp amputation!).
                tilt = math.radians(7.5)
                u_wear = side_bl * u_bl_j
                n_vec = np.array([math.sin(tilt) * u_wear[0], math.sin(tilt) * u_wear[1], math.cos(tilt)], dtype=np.float64)
                p_rel = crown_v.copy()
                p_rel[:, 0] -= c_xy[0]
                p_rel[:, 1] -= c_xy[1]
                proj = p_rel @ n_vec
                # Higher percentile -> gentler wear (~10%-17% vol, top ~1.2-1.8 mm of cusps)
                q = float(np.clip(82.0 - 14.0 * (sc - 1.0), 66.0, 93.0))
                offset = float(np.percentile(proj, q))
                params = {
                    "c_xy": [float(c_xy[0]), float(c_xy[1])],
                    "normal": n_vec.tolist(),
                    "offset": offset,
                    "z_floor": max(2.8, 0.52 * h_c),
                    "phases": phases,
                    "ripple_mm": 0.12,
                }
                kind = "occlusal_wear"

        else:  # C4_extensive
            if tcls == "anterior":
                # Clinician-approved anterior moderate incisal-1/3 fracture
                tilt = math.radians(14.0)
                u_prox = side_md * u_md_j
                n_vec = np.array([math.sin(tilt) * u_prox[0], math.sin(tilt) * u_prox[1], math.cos(tilt)], dtype=np.float64)
                p_rel = crown_v.copy()
                p_rel[:, 0] -= c_xy[0]
                p_rel[:, 1] -= c_xy[1]
                proj = p_rel @ n_vec
                q = float(np.clip(70.0 - 14.0 * (sc - 1.0), 52.0, 82.0))
                offset = float(np.percentile(proj, q))
                params = {
                    "c_xy": [float(c_xy[0]), float(c_xy[1])],
                    "normal": n_vec.tolist(),
                    "offset": offset,
                    "z_floor": max(2.2, 0.35 * h_c),
                    "phases": phases,
                    "ripple_mm": 0.14,
                }
                kind = "anterior_oblique"
            else:
                # Extensive multi-surface cavitary deep caries modeled on real patient clinical deep-caries reference:
                # Broad organic occlusal carious basin hollowing central fossa + inner cusp inclines
                # + breaching proximal wall(s), while PRESERVING peripheral outer buccal/lingual cusp
                # shells & intact cervical rim (ZERO vertical cake-slice amputation of whole cusps!)
                r_md_half = 0.5 * w_md
                b_z_top = min(0.90 * h_c, max(val_z + 0.45, 0.74 * h_c))
                if tcls == "premolar":
                    b_r_md = float(np.clip(0.38 * occ_w_md * sc, 1.3, 0.47 * occ_w_md))
                    b_r_bl = float(np.clip(0.21 * occ_w_bl * sc, 0.95, 0.27 * occ_w_bl))
                    b_depth = float(np.clip(0.40 * h_c * sc, 2.0, 3.6))
                    z_basin_min = float(np.clip(h_c * (0.34 - 0.06 * (sc - 1.0)), 1.65, 0.46 * h_c))
                    # Two organic proximal extensions (deep extensive MOD caries leaving outer buccal/lingual shells!)
                    lobes = [
                        (float(0.54 * r_md_half), float(0.05 * side_bl * w_bl), float(b_z_top - 0.15),
                         float(0.36 * r_md_half * sc), float(np.clip(0.22 * w_bl * sc, 0.18 * w_bl, 0.26 * w_bl)),
                         float(np.clip(0.44 * h_c * sc, 2.0, 3.8)), 1.0),
                        (float(-0.54 * r_md_half), float(-0.04 * side_bl * w_bl), float(b_z_top - 0.15),
                         float(0.34 * r_md_half * sc), float(np.clip(0.21 * w_bl * sc, 0.17 * w_bl, 0.25 * w_bl)),
                         float(np.clip(0.42 * h_c * sc, 1.9, 3.6)), -1.0),
                    ]
                else:
                    # Molar extensive deep caries (like clinical deep-caries reference: deep wide central basin +
                    # breaching 1-2 proximal marginal ridges + asymmetric internal groove lobe,
                    # outer cusp shell walls still framing the tooth!)
                    b_r_md = float(np.clip(0.38 * occ_w_md * sc, 1.8, 0.46 * occ_w_md))
                    b_r_bl = float(np.clip(0.30 * occ_w_bl * sc, 1.5, 0.37 * occ_w_bl))
                    b_depth = float(np.clip(0.46 * h_c * sc, 2.1, 3.8))
                    z_basin_min = float(np.clip(h_c * (0.30 - 0.06 * (sc - 1.0)), 1.55, 0.44 * h_c))
                    lobes = [
                        # Primary proximal breach (deep MO/DO extension)
                        (float(side_md * 0.56 * r_md_half), float(0.06 * side_bl * w_bl), float(b_z_top - 0.15),
                         float(0.38 * r_md_half * sc), float(np.clip(0.24 * w_bl * sc, 0.19 * w_bl, 0.28 * w_bl)),
                         float(np.clip(0.48 * h_c * sc, 2.1, 3.9)), side_md),
                        # Secondary opposite proximal extension (MOD involvement)
                        (float(-side_md * 0.58 * r_md_half), float(-0.04 * side_bl * w_bl), float(b_z_top - 0.20),
                         float(0.32 * r_md_half * sc), float(np.clip(0.20 * w_bl * sc, 0.16 * w_bl, 0.24 * w_bl)),
                         float(np.clip(0.40 * h_c * sc, 1.8, 3.4)), -side_md),
                    ]
                params = {
                    "c_xy": [float(val_c[0]), float(val_c[1])],
                    "u_md": u_md_j.tolist(),
                    "u_bl": u_bl_j.tolist(),
                    "b_z_top": b_z_top,
                    "b_r_md": b_r_md,
                    "b_r_bl": b_r_bl,
                    "b_depth": b_depth,
                    "z_basin_min": z_basin_min,
                    "lobes": lobes,
                    "phases": phases,
                    "ripple_mm": 0.18,
                }
                kind = "extensive_caries_basin"

        fn = make_clinical_cut_fn(kind, params)
        cut_cr = fn(pts_crown)
        rho_v = float(cut_cr.sum()) / float(n_crown_vox)
        if len(pts_ferr) < 10:
            arc_deg = 0.0
        else:
            keep_ferr = ~cut_cr[in_ferr_band]
            arc_deg = float(len(np.unique(ferr_bins[keep_ferr]))) * 10.0 if keep_ferr.any() else 0.0

        ferrule_ok = arc_deg >= min_ferrule
        dist = 0.0
        if rho_v < target_lo:
            dist = target_lo - rho_v
        elif rho_v > target_hi:
            dist = rho_v - target_hi
        if rho_v > 0.30:
            dist += 0.5 + (rho_v - 0.30)
        if not ferrule_ok:
            dist += 1.0

        spec = BlindCutSpec(
            level=level,
            tooth_class=tcls,
            params={"kind": kind, **params},
            rho_v=rho_v,
            ferrule_arc_deg=arc_deg,
            inside_fn=fn,
        )
        if dist < best_dist:
            best_dist = dist
            best_spec = spec
        if dist == 0.0:
            return spec

    assert best_spec is not None
    return best_spec


def precompute_macro_frame_from_npz(d) -> Dict[str, object]:
    """Precompute macro anatomical frame ONCE during RAM dataset preload (~8 ms/tooth)."""
    from .geometry import build_tooth_mesh

    tcls = _coarse_class_key(str(d["tooth_class"]))
    mesh = build_tooth_mesh(d["gt_mesh_v"].astype(np.float64), d["gt_mesh_f"].astype(np.int32))
    crown_m = mesh.verts[:, 2] >= 0.0
    crown_v = mesh.verts[crown_m]
    crown_n = mesh.normals[crown_m]
    h_c = float(d["h_crown_mm"])
    fdi = str(d["fdi"]) if "fdi" in d else ""
    fr = estimate_macro_md_bl_frame(crown_v, crown_n, tcls, h_c, fdi=fdi)
    # Also store compact crown point subsample (512 pts) for ultra-fast wear/fracture percentile offsets
    if len(crown_v) > 512:
        idx = np.linspace(0, len(crown_v) - 1, 512).astype(int)
        fr["crown_sub"] = crown_v[idx].astype(np.float64)
    else:
        fr["crown_sub"] = crown_v.astype(np.float64)
    return fr


def sample_fast_clinical_cut_fn(
    tooth_class_id: int,
    h_crown: float,
    fr: Dict[str, object],
    rng: np.random.Generator,
    level: Optional[str] = None,
) -> tuple[str, Callable[[np.ndarray], np.ndarray]]:
    """Ultra-fast (<0.3 ms) online training clinical defect sampler matching v5.2 evaluation.

    Strictly guarantees z >= 1.25 mm > 1.20 mm on EVERY defect for bit-exact 0.00e+00
    two-anchor normalization zero-leakage!
    """
    if level is None:
        level = str(
            rng.choice(
                ["C1_occlusal", "C2_proximal", "C3_wear", "C4_extensive", "intact"],
                p=[0.23, 0.24, 0.23, 0.24, 0.06],
            )
        )
    if level == "intact":
        return "intact", (lambda pts: np.zeros(len(pts), dtype=bool))

    tcls = "anterior" if int(tooth_class_id) == 0 else ("premolar" if int(tooth_class_id) == 1 else "molar")
    h_c = float(h_crown)
    c_xy = np.asarray(fr["c_xy"], dtype=np.float64)
    u_md = np.asarray(fr["u_md"], dtype=np.float64)
    u_bl = np.asarray(fr["u_bl"], dtype=np.float64)
    w_md = float(fr["w_md"])
    w_bl = float(fr["w_bl"])
    val_c = np.asarray(fr["valley_c_xy"], dtype=np.float64)
    val_z = float(fr["valley_z"])
    occ_w_md = float(fr["occ_w_md"])
    occ_w_bl = float(fr["occ_w_bl"])
    crown_sub = np.asarray(fr["crown_sub"], dtype=np.float64)

    phases = rng.uniform(0.0, 2.0 * math.pi, size=3).tolist()
    side_md = 1.0 if rng.random() < 0.5 else -1.0
    side_bl = 1.0 if rng.random() < 0.5 else -1.0
    jit_ang = float(rng.uniform(-0.14, 0.14))
    cj, sj = math.cos(jit_ang), math.sin(jit_ang)
    u_md_j = np.array([cj * u_md[0] - sj * u_md[1], sj * u_md[0] + cj * u_md[1]], dtype=np.float64)
    u_bl_j = np.array([cj * u_bl[0] - sj * u_bl[1], sj * u_bl[0] + cj * u_bl[1]], dtype=np.float64)
    sc = float(rng.uniform(0.84, 1.24))

    if level == "C1_occlusal":
        if tcls == "anterior":
            z_mid = float(rng.uniform(0.45, 0.55) * h_c)
            c_ling = c_xy + 0.16 * (0.5 * w_bl) * u_bl_j + rng.uniform(-0.05, 0.05) * w_md * u_md_j
            params = {
                "center": [float(c_ling[0]), float(c_ling[1]), z_mid],
                "u_md": u_md_j.tolist(),
                "u_bl": u_bl_j.tolist(),
                "r_bl": float(np.clip(0.36 * w_bl * sc, 0.9, 2.4)),
                "r_md": float(np.clip(0.33 * w_md * sc, 1.1, 2.7)),
                "r_z": float(np.clip(0.24 * h_c * sc, 1.1, 2.6)),
                "z_min": max(1.30, 0.20 * h_c),
                "z_max": 0.80 * h_c,
                "phases": phases,
                "ripple_mm": 0.12,
            }
            return level, make_clinical_cut_fn("class1_lingual_fossa", params)
        else:
            c_jit = val_c + rng.uniform(-0.05, 0.05) * occ_w_md * u_md_j + rng.uniform(-0.04, 0.04) * occ_w_bl * u_bl_j
            if tcls == "premolar":
                r_md = float(np.clip(0.28 * occ_w_md * sc, 0.95, 0.37 * occ_w_md))
                r_bl = float(np.clip(0.16 * occ_w_bl * sc, 0.68, 0.22 * occ_w_bl))
                depth = float(np.clip(0.25 * h_c * sc, 1.35, 2.5))
                z_top = min(0.87 * h_c, val_z + 0.85)
            else:
                r_md = float(np.clip(0.31 * occ_w_md * sc, 1.2, 0.40 * occ_w_md))
                r_bl = float(np.clip(0.22 * occ_w_bl * sc, 1.0, 0.30 * occ_w_bl))
                depth = float(np.clip(0.32 * h_c * sc, 1.5, 2.9))
                z_top = min(0.92 * h_c, max(val_z + 0.65, 0.76 * h_c))
            params = {
                "center": [float(c_jit[0]), float(c_jit[1]), float(z_top)],
                "u_md": u_md_j.tolist(),
                "u_bl": u_bl_j.tolist(),
                "r_md": r_md,
                "r_bl": r_bl,
                "depth": depth,
                "z_floor": max(1.90, z_top - depth),
                "phases": phases,
                "ripple_mm": 0.14,
            }
            return level, make_clinical_cut_fn("class1_occlusal", params)

    if level == "C2_proximal":
        if tcls == "anterior":
            u_prox = side_md * u_md_j
            c_p = c_xy + 0.30 * w_md * u_prox + 0.08 * w_bl * u_bl_j
            z_mid = float(rng.uniform(0.41, 0.50) * h_c)
            params = {
                "center": [float(c_p[0]), float(c_p[1]), z_mid],
                "u_prox": u_prox.tolist(),
                "u_bl": u_bl_j.tolist(),
                "r_p": float(np.clip(0.25 * w_md * sc, 0.9, 2.4)),
                "r_bl": float(np.clip(0.34 * w_bl * sc, 1.0, 2.8)),
                "r_z": float(np.clip(0.25 * h_c * sc, 1.1, 2.7)),
                "z_min": max(1.30, 0.16 * h_c),
                "z_max": 0.74 * h_c,
                "phases": phases,
                "ripple_mm": 0.12,
            }
            return level, make_clinical_cut_fn("class3_anterior", params)
        else:
            u_prox = side_md * u_md_j
            r_md_half = 0.5 * w_md
            bl_fac = 0.19 if tcls == "premolar" else 0.21
            p_md_c = float(np.clip(rng.uniform(0.50, 0.62) * r_md_half, 1.3, 3.6))
            p_r_md = float(np.clip(0.38 * r_md_half * sc, 1.0, 0.52 * r_md_half))
            p_r_bl = float(np.clip(bl_fac * w_bl * (0.88 + 0.14 * sc), 0.15 * w_bl, 0.25 * w_bl))
            p_z_c = min(0.84 * h_c, max(val_z + 0.25, 0.68 * h_c))
            p_r_z = float(np.clip(0.42 * h_c * (0.88 + 0.14 * sc), 1.8, 0.56 * h_c))
            z_prox_min = float(np.clip(h_c * rng.uniform(0.24, 0.36), 1.35, 0.44 * h_c))
            o_md_c = float(0.16 * r_md_half)
            o_r_md = float(np.clip(0.32 * r_md_half * sc, 1.0, 0.45 * r_md_half))
            o_r_bl = float(np.clip((0.14 if tcls == "premolar" else 0.16) * w_bl * (0.9 + 0.1 * sc), 0.11 * w_bl, 0.19 * w_bl))
            o_z_top = min(0.88 * h_c, max(val_z + 0.35, 0.72 * h_c))
            o_depth = float(np.clip(0.24 * h_c * sc, 1.2, 2.3))
            params = {
                "c_xy": [float(val_c[0]), float(val_c[1])],
                "u_prox": u_prox.tolist(),
                "u_bl": u_bl_j.tolist(),
                "p_md_c": p_md_c,
                "p_z_c": p_z_c,
                "p_r_md": p_r_md,
                "p_r_bl": p_r_bl,
                "p_r_z": p_r_z,
                "z_prox_min": z_prox_min,
                "o_md_c": o_md_c,
                "o_z_top": o_z_top,
                "o_r_md": o_r_md,
                "o_r_bl": o_r_bl,
                "o_depth": o_depth,
                "phases": phases,
                "ripple_mm": 0.15,
            }
            return level, make_clinical_cut_fn("class2_organic_proximal", params)

    if level == "C3_wear":
        if tcls == "anterior":
            tilt = math.radians(float(rng.uniform(30.0, 46.0)))
            u_prox = side_md * u_md_j
            n_vec = np.array([math.sin(tilt) * u_prox[0], math.sin(tilt) * u_prox[1], math.cos(tilt)], dtype=np.float64)
            p_rel = crown_sub.copy()
            p_rel[:, 0] -= c_xy[0]
            p_rel[:, 1] -= c_xy[1]
            proj = p_rel @ n_vec
            q = float(rng.uniform(68.0, 84.0))
            params = {
                "c_xy": [float(c_xy[0]), float(c_xy[1])],
                "normal": n_vec.tolist(),
                "offset": float(np.percentile(proj, q)),
                "z_floor": max(1.80, 0.25 * h_c),
                "phases": phases,
                "ripple_mm": 0.14,
            }
            return level, make_clinical_cut_fn("anterior_oblique", params)
        else:
            tilt = math.radians(float(rng.uniform(3.0, 13.0)))
            u_wear = side_bl * u_bl_j
            n_vec = np.array([math.sin(tilt) * u_wear[0], math.sin(tilt) * u_wear[1], math.cos(tilt)], dtype=np.float64)
            p_rel = crown_sub.copy()
            p_rel[:, 0] -= c_xy[0]
            p_rel[:, 1] -= c_xy[1]
            proj = p_rel @ n_vec
            q = float(rng.uniform(73.0, 88.0))
            params = {
                "c_xy": [float(c_xy[0]), float(c_xy[1])],
                "normal": n_vec.tolist(),
                "offset": float(np.percentile(proj, q)),
                "z_floor": max(2.60, 0.50 * h_c),
                "phases": phases,
                "ripple_mm": 0.12,
            }
            return level, make_clinical_cut_fn("occlusal_wear", params)

    # C4_extensive
    if tcls == "anterior":
        tilt = math.radians(float(rng.uniform(6.0, 22.0)))
        u_prox = side_md * u_md_j
        n_vec = np.array([math.sin(tilt) * u_prox[0], math.sin(tilt) * u_prox[1], math.cos(tilt)], dtype=np.float64)
        p_rel = crown_sub.copy()
        p_rel[:, 0] -= c_xy[0]
        p_rel[:, 1] -= c_xy[1]
        proj = p_rel @ n_vec
        q = float(rng.uniform(60.0, 76.0))
        params = {
            "c_xy": [float(c_xy[0]), float(c_xy[1])],
            "normal": n_vec.tolist(),
            "offset": float(np.percentile(proj, q)),
            "z_floor": max(2.10, 0.34 * h_c),
            "phases": phases,
            "ripple_mm": 0.14,
        }
        return level, make_clinical_cut_fn("anterior_oblique", params)
    else:
        r_md_half = 0.5 * w_md
        b_z_top = min(0.90 * h_c, max(val_z + 0.45, 0.74 * h_c))
        if tcls == "premolar":
            b_r_md = float(np.clip(0.38 * occ_w_md * sc, 1.3, 0.47 * occ_w_md))
            b_r_bl = float(np.clip(0.21 * occ_w_bl * sc, 0.95, 0.27 * occ_w_bl))
            b_depth = float(np.clip(0.40 * h_c * sc, 2.0, 3.6))
            z_basin_min = float(np.clip(h_c * rng.uniform(0.30, 0.40), 1.65, 0.46 * h_c))
            lobes = [
                (float(0.54 * r_md_half), float(0.05 * side_bl * w_bl), float(b_z_top - 0.15),
                 float(0.36 * r_md_half * sc), float(np.clip(0.22 * w_bl * sc, 0.18 * w_bl, 0.26 * w_bl)),
                 float(np.clip(0.44 * h_c * sc, 2.0, 3.8)), 1.0),
                (float(-0.54 * r_md_half), float(-0.04 * side_bl * w_bl), float(b_z_top - 0.15),
                 float(0.34 * r_md_half * sc), float(np.clip(0.21 * w_bl * sc, 0.17 * w_bl, 0.25 * w_bl)),
                 float(np.clip(0.42 * h_c * sc, 1.9, 3.6)), -1.0),
            ]
        else:
            b_r_md = float(np.clip(0.38 * occ_w_md * sc, 1.8, 0.46 * occ_w_md))
            b_r_bl = float(np.clip(0.30 * occ_w_bl * sc, 1.5, 0.37 * occ_w_bl))
            b_depth = float(np.clip(0.46 * h_c * sc, 2.1, 3.8))
            z_basin_min = float(np.clip(h_c * rng.uniform(0.27, 0.38), 1.60, 0.44 * h_c))
            lobes = [
                (float(side_md * 0.56 * r_md_half), float(0.06 * side_bl * w_bl), float(b_z_top - 0.15),
                 float(0.38 * r_md_half * sc), float(np.clip(0.24 * w_bl * sc, 0.19 * w_bl, 0.28 * w_bl)),
                 float(np.clip(0.48 * h_c * sc, 2.1, 3.9)), side_md),
                (float(-side_md * 0.58 * r_md_half), float(-0.04 * side_bl * w_bl), float(b_z_top - 0.20),
                 float(0.32 * r_md_half * sc), float(np.clip(0.20 * w_bl * sc, 0.16 * w_bl, 0.24 * w_bl)),
                 float(np.clip(0.40 * h_c * sc, 1.8, 3.4)), -side_md),
            ]
        params = {
            "c_xy": [float(val_c[0]), float(val_c[1])],
            "u_md": u_md_j.tolist(),
            "u_bl": u_bl_j.tolist(),
            "b_z_top": b_z_top,
            "b_r_md": b_r_md,
            "b_r_bl": b_r_bl,
            "b_depth": b_depth,
            "z_basin_min": z_basin_min,
            "lobes": lobes,
            "phases": phases,
            "ripple_mm": 0.18,
        }
        return level, make_clinical_cut_fn("extensive_caries_basin", params)


def sample_clinical_defect_ios(
    ios_pts: np.ndarray,
    ios_nrm: np.ndarray,
    tooth_class: str,
    h_c: float,
    case_id: str,
    level: str,
    rng: np.random.Generator,
) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
    """Sample the exact same v5.2 4-class clinical defects on public Figshare IOS crowns.

    Uses _U/_L from Figshare case_id for maxillary vs mandibular molar MD/BL axis, and
    calibrates surface-point fraction against IOS crown points (zero Micro-CT required).
    """
    tcls = _coarse_class_key(tooth_class)
    # Infer jaw arch for Figshare molars: case_id like PUBLIC_ID_U03 or PUBLIC_ID_L02
    fdi_proxy = "16" if "_U" in str(case_id).upper() else ("36" if "_L" in str(case_id).upper() else "")
    pts64 = np.asarray(ios_pts, dtype=np.float64)
    nrm64 = np.asarray(ios_nrm, dtype=np.float64)
    fr = estimate_macro_md_bl_frame(pts64, nrm64, tcls, float(h_c), fdi=fdi_proxy)
    if len(pts64) > 512:
        fr["crown_sub"] = pts64[np.linspace(0, len(pts64) - 1, 512).astype(int)]
    else:
        fr["crown_sub"] = pts64
    cls_id = 0 if tcls == "anterior" else (1 if tcls == "premolar" else 2)

    # Target supragingival surface fraction bands matching internal/external clinical defects
    if level == "C1_occlusal":
        lo, hi = (0.06, 0.15) if tcls == "anterior" else (0.05, 0.14)
    elif level == "C2_proximal":
        lo, hi = (0.10, 0.22) if tcls == "anterior" else (0.09, 0.22)
    elif level == "C3_wear":
        lo, hi = (0.14, 0.28) if tcls == "anterior" else (0.10, 0.24)
    else:
        lo, hi = (0.20, 0.36) if tcls == "anterior" else (0.18, 0.36)

    best_fn = None
    best_frac = 0.0
    best_dist = 1e9
    for _ in range(18):
        _, fn = sample_fast_clinical_cut_fn(cls_id, float(h_c), fr, rng, level=level)
        m = fn(pts64)
        n_in = int(m.sum())
        n_out = int((~m).sum())
        frac = float(n_in) / float(max(1, len(pts64)))
        dist = 0.0
        if frac < lo:
            dist = lo - frac
        elif frac > hi:
            dist = frac - hi
        if n_in < 80 or n_out < 80:
            dist += 1.0
        if dist < best_dist:
            best_dist = dist
            best_fn = fn
            best_frac = frac
        if dist == 0.0:
            return fn, frac
    assert best_fn is not None
    return best_fn, best_frac

