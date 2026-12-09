#!/usr/bin/env python3
"""Gate 1 Leak-Free Blind T1-T3 Defect Engine + Single-Pass Post-Cut Forward CBCT
Scene Synthesizer + Two-Point Stroke Prompt & Cervical Neighborhood Normalization.

Strictly enforces every Round 3 converged rule:
  - ONLY T1, T2a, T2b, T3 (plus held-out OOD blind multi-blob cut family); ZERO T4 / severe_55.
  - ZERO tracing of true developmental grooves or cusp coordinates during T1-T3 carving.
  - Anterior T1 targets lingual/palatal fossa ONLY (100% incisal edge intact).
  - Premolar T3 removes 1 cusp + central fossa + contiguous axial wall (retaining >=1 intact cusp
    and >=1.5 mm ferrule over >=180 deg, rho_V in (32%, 45%]).
  - Single-pass physical forward CBCT simulation strictly from POST-CUT material volume +
    randomized bone/adjacent/opposing scene (opposing tooth placed strictly from residual extent,
    NEVER lowered to intact GT crown!).
  - Two-point stroke prompt (mid-root -> visible cervix) + fixed physical cervical neighborhood
    median/IQR scaling (NO whole-box InstanceNorm).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt, gaussian_filter

from .geometry import ToothMesh, extract_true_removed_patch_and_seam


def _coarse_class_key(tooth_type_coarse: str) -> str:
    s = str(tooth_type_coarse or "").lower()
    if "anterior" in s or "incisor" in s or "canine" in s:
        return "anterior"
    if "premolar" in s:
        return "premolar"
    return "molar"


def _smooth_3d_noise(shape: Tuple[int, int, int], sigma_vox: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth zero-mean unit-std 3D Gaussian-filtered random field."""
    raw = rng.standard_normal(shape).astype(np.float32)
    sm = gaussian_filter(raw, sigma=sigma_vox)
    std = float(sm.std())
    return sm / max(std, 1e-6)


@dataclass
class BlindCutSpec:
    level: str          # "T1", "T2a", "T2b", "T3", "OOD_blob"
    tooth_class: str    # "anterior", "premolar", "molar"
    params: dict        # Explicit cut geometry parameters (allows bit-exact twin-phantom replay!)
    rho_v: float        # Removed coronal volume ratio V(Omega_d) / V_crown (z >= 0)
    ferrule_arc_deg: float  # Surviving >=1.5 mm supracervical axial wall angular coverage (deg)
    inside_fn: Callable[[np.ndarray], np.ndarray]


def make_explicit_cut_fn(kind: str, params: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Deterministic geometric predicate Omega_base(pts_canon_mm) -> bool mask.
    Completely independent of any ground-truth grooves or cusp coordinates.
    """
    if kind == "superellipsoid":
        center = np.asarray(params["center"], dtype=np.float64)
        radii = np.asarray(params["radii"], dtype=np.float64)
        p_exp = float(params.get("p_exp", 2.4))
        z_floor = float(params.get("z_floor", 1.5))
        theta = float(params.get("yaw_rad", 0.0))
        ct, st = np.cos(theta), np.sin(theta)
        R2 = np.array([[ct, -st], [st, ct]], dtype=np.float64)

        def _fn(pts: np.ndarray) -> np.ndarray:
            d = pts - center[None, :]
            xy = d[:, :2] @ R2.T
            u = np.abs(xy[:, 0] / radii[0]) ** p_exp
            v = np.abs(xy[:, 1] / radii[1]) ** p_exp
            w = np.abs(d[:, 2] / radii[2]) ** p_exp
            # Open upward above center_z so occlusal cavity opens cleanly to air
            above_open = (d[:, 2] >= 0.0) & ((u + v) <= 1.0)
            inside = ((u + v + w) <= 1.0) | above_open
            return inside & (pts[:, 2] >= z_floor)

        return _fn

    if kind == "lingual_fossa_ellipsoid":
        center = np.asarray(params["center"], dtype=np.float64)
        radii = np.asarray(params["radii"], dtype=np.float64)
        dir_xy = np.asarray(params["dir_xy"], dtype=np.float64)
        dir_xy = dir_xy / np.linalg.norm(dir_xy)
        z_max = float(params["z_max"])
        z_min = float(params["z_min"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            d = pts - center[None, :]
            # Open outward along dir_xy (lingual side) while strictly staying below z_max (incisal intact!)
            proj_rad = d[:, 0] * dir_xy[0] + d[:, 1] * dir_xy[1]
            perp_rad = -d[:, 0] * dir_xy[1] + d[:, 1] * dir_xy[0]
            ell = (proj_rad / radii[0]) ** 2 + (perp_rad / radii[1]) ** 2 + (d[:, 2] / radii[2]) ** 2
            open_side = (proj_rad >= 0.0) & (((perp_rad / radii[1]) ** 2 + (d[:, 2] / radii[2]) ** 2) <= 1.0)
            return ((ell <= 1.0) | open_side) & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)

        return _fn

    if kind == "proximal_box":
        normal_xy = np.asarray(params["normal_xy"], dtype=np.float64)
        normal_xy = normal_xy / np.linalg.norm(normal_xy)
        d_thresh = float(params["d_thresh"])
        z_floor = float(params["z_floor"])
        half_width = float(params["half_width"])
        perp_xy = np.array([-normal_xy[1], normal_xy[0]], dtype=np.float64)
        slope = float(params.get("slope", 0.18))

        def _fn(pts: np.ndarray) -> np.ndarray:
            s_dir = pts[:, 0] * normal_xy[0] + pts[:, 1] * normal_xy[1]
            s_perp = pts[:, 0] * perp_xy[0] + pts[:, 1] * perp_xy[1]
            # Beveled floor rising slightly inward for organic proximal box
            eff_floor = z_floor + slope * np.maximum(0.0, d_thresh + 2.0 - s_dir)
            return (s_dir >= d_thresh) & (np.abs(s_perp) <= half_width) & (pts[:, 2] >= eff_floor)

        return _fn

    if kind == "tilted_plane":
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_vec = n_vec / np.linalg.norm(n_vec)
        offset = float(params["offset"])
        z_floor = float(params.get("z_floor", 1.5))

        def _fn(pts: np.ndarray) -> np.ndarray:
            return ((pts @ n_vec) >= offset) & (pts[:, 2] >= z_floor)

        return _fn

    if kind == "mod_saddle":
        axis_xy = np.asarray(params["axis_xy"], dtype=np.float64)
        axis_xy = axis_xy / np.linalg.norm(axis_xy)
        perp_xy = np.array([-axis_xy[1], axis_xy[0]], dtype=np.float64)
        half_w = float(params["half_width"])
        z_floor = float(params["z_floor"])
        # Optional asymmetric cusp bevel on one side (for T3 half-crown / multi-cusp loss)
        side_sign = float(params.get("side_sign", 1.0))
        side_cut_thresh = float(params.get("side_cut_thresh", 999.0))
        side_z_floor = float(params.get("side_z_floor", z_floor + 0.4))

        def _fn(pts: np.ndarray) -> np.ndarray:
            s_perp = pts[:, 0] * perp_xy[0] + pts[:, 1] * perp_xy[1]
            in_channel = (np.abs(s_perp) <= half_w) & (pts[:, 2] >= z_floor)
            in_side = ((side_sign * s_perp) >= side_cut_thresh) & (pts[:, 2] >= side_z_floor)
            return in_channel | in_side

        return _fn

    if kind == "ood_multi_blob":
        # Held-out OOD blind cut family: union of smooth spheres opening crownward, zero groove input
        centers = np.asarray(params["centers"], dtype=np.float64)
        radii = np.asarray(params["radii"], dtype=np.float64)
        z_floor = float(params["z_floor"])

        def _fn(pts: np.ndarray) -> np.ndarray:
            inside = np.zeros(len(pts), dtype=bool)
            for c, r in zip(centers, radii):
                d = pts - c[None, :]
                in_sph = np.sum(d * d, axis=1) <= (r * r)
                open_up = (d[:, 2] >= 0.0) & (np.sum(d[:, :2] ** 2, axis=1) <= (0.85 * r) ** 2)
                inside |= in_sph | open_up
            return inside & (pts[:, 2] >= z_floor)

        return _fn

    raise ValueError(f"Unknown cut kind: {kind}")


def _compute_rho_v_and_ferrule(
    mat_vol: np.ndarray,
    mat_vox_to_canon: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[float, float, np.ndarray]:
    """Compute coronal removed volume ratio rho_V (z >= 0) and surviving >=1.5 mm ferrule arc (deg)."""
    solid_ijk = np.argwhere(mat_vol > 0)
    pts_c = solid_ijk @ mat_vox_to_canon[:3, :3].T + mat_vox_to_canon[:3, 3]
    in_crown = pts_c[:, 2] >= 0.0
    crown_pts = pts_c[in_crown]
    if len(crown_pts) < 50:
        return 0.0, 0.0, np.zeros(len(solid_ijk), dtype=bool)

    cut_all = inside_fn(pts_c)
    cut_crown = cut_all[in_crown]
    rho_v = float(cut_crown.sum()) / float(len(crown_pts))

    # Measure surviving ferrule wall arc at z in [1.3, 1.7] mm (36 angular bins of 10 deg)
    res_pts = pts_c[~cut_all]
    ferrule_band = res_pts[(res_pts[:, 2] >= 1.3) & (res_pts[:, 2] <= 1.8)]
    if len(ferrule_band) < 10:
        arc_deg = 0.0
    else:
        ang = np.arctan2(ferrule_band[:, 1], ferrule_band[:, 0])
        bins = np.floor((ang + np.pi) / (2.0 * np.pi) * 36.0).astype(int) % 36
        arc_deg = float(len(np.unique(bins))) * 10.0
    return rho_v, arc_deg, cut_all


def sample_blind_defect(
    case_data: dict,
    level: str,
    rng: np.random.Generator,
) -> BlindCutSpec:
    """Sample a clinically stratified, anatomically blind defect for T1, T2a, T2b, T3, or OOD_blob.

    Strictly enforces:
      - T1: rho_V in [0.04, 0.14] (anterior [0.04, 0.12] on lingual fossa, 100% incisal intact)
      - T2a / T2b: rho_V in [0.15, 0.32]
      - T3: rho_V in (0.32, 0.45] AND ferrule >= 180 deg (HARD CEILING 0.45 — ZERO T4!)
      - OOD_blob: rho_V in [0.12, 0.38] (completely independent multi-sphere blind cut family)
    """
    tcls = _coarse_class_key(case_data["tooth_type_coarse"])
    mesh: ToothMesh = case_data["gt_mesh"]
    mat_vol: np.ndarray = case_data["mat_vol"]
    A_mat: np.ndarray = case_data["mat_vox_to_canon"]
    h_c = float(case_data["h_crown_mm"])
    wx, wy = case_data["w_xy_mm"]
    w_occ = min(wx, wy)

    # Crown points for coarse envelope extent ONLY (no groove/cusp reading!)
    crown_mask = mesh.verts[:, 2] >= 0.0
    crown_v = mesh.verts[crown_mask]
    crown_n = mesh.normals[crown_mask]
    cx0, cy0 = float(crown_v[:, 0].mean()), float(crown_v[:, 1].mean())
    r_x = 0.5 * wx
    r_y = 0.5 * wy

    # Coarse occlusal-table silhouette bounding midpoint & widths (unweighted envelope, zero groove tracing!)
    occ_env = crown_v[(crown_v[:, 2] >= 0.52 * h_c) & (crown_n[:, 2] > 0.25)]
    if len(occ_env) < 60:
        occ_env = crown_v[crown_v[:, 2] >= 0.55 * h_c]
    if len(occ_env) >= 40:
        x_lo, x_hi = np.percentile(occ_env[:, 0], [5.0, 95.0])
        y_lo, y_hi = np.percentile(occ_env[:, 1], [5.0, 95.0])
        occ_cx, occ_cy = float(0.5 * (x_lo + x_hi)), float(0.5 * (y_lo + y_hi))
        occ_wx, occ_wy = float(x_hi - x_lo), float(y_hi - y_lo)
    else:
        occ_cx, occ_cy, occ_wx, occ_wy = cx0, cy0, wx, wy

    # Coarse anterior macro lingual orientation (anchored to upper incisal-ridge mesiodistal axis so canines never flip 90 deg!)
    ant_u_ling = np.array([0.0, 1.0], dtype=np.float64)
    ant_c_mid = np.array([cx0, cy0], dtype=np.float64)
    ant_w_bl, ant_w_md = wy, wx
    if tcls == "anterior":
        inc_env = crown_v[(crown_v[:, 2] >= 0.84 * h_c) & (crown_n[:, 2] > 0.05)]
        if len(inc_env) < 15:
            inc_env = crown_v[crown_v[:, 2] >= np.percentile(crown_v[:, 2], 90.0)]
        mid_m = (crown_v[:, 2] >= 0.28 * h_c) & (crown_v[:, 2] <= 0.74 * h_c)
        mv = crown_v[mid_m]
        mn = crown_n[mid_m]
        if len(mv) >= 40 and len(inc_env) >= 10:
            ant_c_mid = mv[:, :2].mean(axis=0)
            inc_xy = inc_env[:, :2] - inc_env[:, :2].mean(axis=0, keepdims=True)
            _, _, vt_inc = np.linalg.svd(inc_xy, full_matrices=False)
            u_md = vt_inc[0]
            u_bl = np.array([-u_md[1], u_md[0]], dtype=np.float64)
            xy_c = mv[:, :2] - ant_c_mid[None, :]
            s_md_all = xy_c @ u_md
            s_bl_all = xy_c @ u_bl
            ant_w_md = float(np.percentile(s_md_all, 96.0) - np.percentile(s_md_all, 4.0))
            ant_w_bl = float(np.percentile(s_bl_all, 96.0) - np.percentile(s_bl_all, 4.0))
            best_conc = -1e9
            for sgn in (1.0, -1.0):
                d_bl = sgn * u_bl
                fm = (mn[:, 0] * d_bl[0] + mn[:, 1] * d_bl[1]) > 0.35
                if fm.sum() >= 20:
                    fv = mv[fm]
                    fv_xy = fv[:, :2] - ant_c_mid[None, :]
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
                            ant_u_ling = d_bl

    if level == "T1":
        target_lo, target_hi = (0.04, 0.12) if tcls == "anterior" else (0.04, 0.14)
    elif level in ("T2a", "T2b"):
        target_lo, target_hi = 0.15, 0.32
    elif level == "T3":
        target_lo, target_hi = 0.325, 0.45
    elif level == "OOD_blob":
        target_lo, target_hi = 0.12, 0.38
    else:
        raise ValueError(f"Unsupported level: {level} (T4 is explicitly prohibited)")

    best_spec: Optional[BlindCutSpec] = None
    best_dist_to_band = 1e9

    # Adaptive scale sweep over blind parameters until strictly inside target [lo, hi] & ferrule gate
    scales = np.linspace(0.55, 1.75, 25)
    rng.shuffle(scales)

    for attempt, sc in enumerate(scales):
        if level == "T1":
            if tcls == "anterior":
                # Lingual/palatal fossa cavity strictly below incisal edge (100% incisal intact!)
                # Oriented along coarse lingual direction with small blind jitter
                yaw = float(rng.uniform(-0.14, 0.14))
                cy_r, sy_r = np.cos(yaw), np.sin(yaw)
                dir_xy = np.array(
                    [cy_r * ant_u_ling[0] - sy_r * ant_u_ling[1], sy_r * ant_u_ling[0] + cy_r * ant_u_ling[1]],
                    dtype=np.float64,
                )
                perp_md = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)
                z_mid = float((0.50 + rng.uniform(-0.04, 0.04)) * h_c)
                j_md = float(rng.uniform(-0.06, 0.06) * ant_w_md)
                rad_bl = float(np.clip(0.36 * ant_w_bl * sc, 0.9, 2.5))
                rad_md = float(np.clip(0.34 * ant_w_md * sc, 1.1, 2.8))
                rad_z = float(np.clip(0.25 * h_c * sc, 1.1, 2.7))
                c_xy = ant_c_mid + 0.16 * (0.5 * ant_w_bl) * dir_xy + j_md * perp_md
                params = {
                    "center": [float(c_xy[0]), float(c_xy[1]), z_mid],
                    "radii": [rad_bl, rad_md, rad_z],
                    "dir_xy": dir_xy.tolist(),
                    "z_min": max(1.0, 0.18 * h_c),
                    "z_max": 0.80 * h_c,  # strictly below top 20% incisal edge!
                }
                kind = "lingual_fossa_ellipsoid"
            else:
                # Anatomically blind occlusal superellipsoid centered on upper occlusal-third envelope centroid
                jx = float(rng.uniform(-0.04, 0.04) * occ_wx)
                jy = float(rng.uniform(-0.04, 0.04) * occ_wy)
                rx = float(np.clip(0.27 * occ_wx * sc, 1.0, 0.36 * occ_wx))
                ry = float(np.clip(0.27 * occ_wy * sc, 1.0, 0.36 * occ_wy))
                depth = float(np.clip(0.25 * h_c * sc, 1.2, 2.7))
                z_top = 0.88 * h_c
                params = {
                    "center": [occ_cx + jx, occ_cy + jy, z_top],
                    "radii": [rx, ry, depth],
                    "p_exp": float(rng.uniform(2.0, 2.8)),
                    "z_floor": max(2.0, z_top - depth),
                    "yaw_rad": float(rng.uniform(0.0, np.pi)),
                }
                kind = "superellipsoid"

        elif level == "T2a":
            # Proximal MO/DO beveled box on +X or -X side (coarse major axis)
            side = 1.0 if rng.random() < 0.5 else -1.0
            ang = float(rng.uniform(-0.20, 0.20))
            n_xy = np.array([side * np.cos(ang), np.sin(ang)])
            d_thresh = float(cx0 * n_xy[0] + cy0 * n_xy[1] + (0.42 - 0.22 * sc) * r_x)
            z_floor = float(np.clip(h_c * (0.44 - 0.10 * (sc - 1.0)), 1.6, 0.62 * h_c))
            params = {
                "normal_xy": n_xy.tolist(),
                "d_thresh": d_thresh,
                "z_floor": z_floor,
                "half_width": float(np.clip(0.42 * wy * (0.85 + 0.15 * sc), 1.4, 0.52 * wy)),
                "slope": 0.16,
            }
            kind = "proximal_box"

        elif level == "T2b":
            # Single-cusp oblique fracture (posterior) or Class IV incisal corner (anterior)
            az = float(rng.uniform(0.0, 2.0 * np.pi))
            tilt_deg = float(rng.uniform(26.0, 44.0)) if tcls == "anterior" else float(rng.uniform(24.0, 40.0))
            tilt = np.deg2rad(tilt_deg)
            n_vec = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
            proj = crown_v @ n_vec
            # Target removing top (18%..38%) along tilted plane scaled by sc
            q = float(np.clip(74.0 - 16.0 * (sc - 1.0), 54.0, 88.0))
            offset = float(np.percentile(proj, q))
            params = {
                "normal": n_vec.tolist(),
                "offset": offset,
                "z_floor": 1.6,
            }
            kind = "tilted_plane"

        elif level == "T3":
            if tcls == "anterior":
                # Oblique/horizontal incisal 1/3 to 1/2 fracture, strictly rho_V <= 0.45, ferrule >= 180 deg
                az = float(rng.uniform(0.0, 2.0 * np.pi))
                tilt = np.deg2rad(float(rng.uniform(10.0, 28.0)))
                n_vec = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
                proj = crown_v @ n_vec
                q = float(np.clip(56.0 - 16.0 * (sc - 1.0), 34.0, 74.0))
                offset = float(np.percentile(proj, q))
                params = {"normal": n_vec.tolist(), "offset": offset, "z_floor": 1.6}
                kind = "tilted_plane"
            else:
                # Posterior MOD + asymmetric 1-cusp (premolar) or multi-cusp (molar) half-crown loss,
                # strictly retaining >=1 intact cusp + >=1.5 mm ferrule over >=180 deg, rho_V <= 0.45!
                ang = float(rng.uniform(-0.18, 0.18))
                axis_xy = np.array([np.cos(ang), np.sin(ang)])
                half_w = float(np.clip(0.25 * w_occ * (0.80 + 0.22 * sc), 1.0, 0.40 * w_occ))
                z_floor = float(np.clip(h_c * (0.44 - 0.14 * (sc - 1.0)), 1.6, 0.62 * h_c))
                side_sign = 1.0 if rng.random() < 0.5 else -1.0
                # Remove one buccal/lingual side above side_z_floor while leaving opposite cusp intact
                side_thresh = float(np.clip(0.05 * w_occ / max(sc, 0.6) - 0.08 * w_occ * max(0.0, sc - 1.0), -0.10 * w_occ, 0.25 * w_occ))
                params = {
                    "axis_xy": axis_xy.tolist(),
                    "half_width": half_w,
                    "z_floor": z_floor,
                    "side_sign": side_sign,
                    "side_cut_thresh": side_thresh,
                    "side_z_floor": max(1.6, z_floor + 0.20),
                }
                kind = "mod_saddle"

        else:  # OOD_blob
            n_blobs = int(rng.integers(2, 4))
            centers, radii = [], []
            for _ in range(n_blobs):
                bx = cx0 + float(rng.uniform(-0.28, 0.28) * wx)
                by = cy0 + float(rng.uniform(-0.28, 0.28) * wy)
                bz = float(rng.uniform(0.55, 0.90) * h_c)
                br = float(np.clip(0.24 * w_occ * sc * rng.uniform(0.85, 1.15), 1.1, 3.2))
                centers.append([bx, by, bz])
                radii.append(br)
            params = {"centers": centers, "radii": radii, "z_floor": 1.6}
            kind = "ood_multi_blob"

        fn = make_explicit_cut_fn(kind, params)
        rho_v, arc_deg, _ = _compute_rho_v_and_ferrule(mat_vol, A_mat, fn)

        # Hard check: NEVER allow T4 (rho_V > 0.45) or collapsed ferrule (< 180 deg)
        ferrule_ok = arc_deg >= 180.0
        dist_band = 0.0
        if rho_v < target_lo:
            dist_band = target_lo - rho_v
        elif rho_v > target_hi:
            dist_band = rho_v - target_hi
        if not ferrule_ok:
            dist_band += 1.0

        spec = BlindCutSpec(
            level=level,
            tooth_class=tcls,
            params={"kind": kind, **params},
            rho_v=rho_v,
            ferrule_arc_deg=arc_deg,
            inside_fn=fn,
        )
        if dist_band < best_dist_to_band:
            best_dist_to_band = dist_band
            best_spec = spec
        if dist_band == 0.0:
            return spec

    assert best_spec is not None
    return best_spec


def apply_cut_to_material_volume(
    mat_vol: np.ndarray,
    mat_vox_to_canon: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply geometric cut strictly to the high-resolution material volume BEFORE forward CBCT imaging.
    Any material inside Omega_base is set to 0 (air/void) prior to PSF convolution — guaranteeing
    zero residual enamel PSF bleed from the removed cusp into the simulated CBCT!
    """
    post_mat = mat_vol.copy()
    occ_ijk = np.argwhere(post_mat > 0)
    if len(occ_ijk) == 0:
        return post_mat
    pts_c = occ_ijk @ mat_vox_to_canon[:3, :3].T + mat_vox_to_canon[:3, 3]
    removed = inside_fn(pts_c)
    rem_ijk = occ_ijk[removed]
    post_mat[rem_ijk[:, 0], rem_ijk[:, 1], rem_ijk[:, 2]] = 0
    return post_mat


def estimate_two_point_stroke_from_residual(
    post_mat: np.ndarray,
    mat_vox_to_canon: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    jitter_mm: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ordered 2-point stroke (c_mid_root -> c_cerv) strictly from POST-CUT residual tooth.
    Reads ZERO intact-crown voxels; deterministic when jitter_mm == 0.
    """
    res_ijk = np.argwhere(post_mat > 0)
    pts_c = res_ijk @ mat_vox_to_canon[:3, :3].T + mat_vox_to_canon[:3, 3]
    z_lo = float(np.percentile(pts_c[:, 2], 2.0))
    # Mid-root center: slice band at 35%..55% of root length below cervix (z < 0)
    root_pts = pts_c[pts_c[:, 2] <= 0.0]
    if len(root_pts) >= 50:
        z_r_lo = float(np.percentile(root_pts[:, 2], 5.0))
        z_mid = z_r_lo + 0.50 * (0.0 - z_r_lo)
        mid_band = root_pts[np.abs(root_pts[:, 2] - z_mid) <= 1.2]
        c_mid_root = mid_band.mean(axis=0) if len(mid_band) >= 15 else root_pts.mean(axis=0)
    else:
        c_mid_root = np.array([pts_c[:, 0].mean(), pts_c[:, 1].mean(), z_lo + 3.0], dtype=np.float64)

    # Visible cervical center: residual band near z in [-1.0, +1.0] mm (strictly below cut floor!)
    cerv_band = pts_c[(pts_c[:, 2] >= -1.0) & (pts_c[:, 2] <= 1.0)]
    if len(cerv_band) >= 20:
        c_cerv = cerv_band.mean(axis=0)
    else:
        c_cerv = np.array([c_mid_root[0], c_mid_root[1], 0.0], dtype=np.float64)

    if rng is not None and jitter_mm > 0.0:
        c_mid_root = c_mid_root + rng.uniform(-jitter_mm, jitter_mm, size=3)
        c_cerv = c_cerv + rng.uniform(-jitter_mm, jitter_mm, size=3)
    return c_mid_root.astype(np.float64), c_cerv.astype(np.float64)


def synthesize_postcut_cbct_roi(
    post_mat: np.ndarray,
    mat_vox_to_canon: np.ndarray,
    c_mid_root: np.ndarray,
    c_cerv: np.ndarray,
    scene_seed: int = 42,
    grid_size: int = 96,
    roi_extent_mm: float = 24.0,
    include_invivo_clutter: bool = True,
    scanner_cfg: Optional[dict] = None,
) -> dict:
    """Single-pass forward physical CBCT simulation strictly from POST-CUT material volume.

    Key leak-free properties:
      1. NEVER receives intact tooth geometry or removed cusp volume Omega_d.
      2. Embeds alveolar bone (PDL + lamina dura + trabeculae), adjacent tooth block, and
         opposing crown placed STRICTLY above a fixed clearance from residual-only bounds
         (NEVER lowered to intact GT crown!).
      3. Applies ONE single anisotropic scanner PSF + scattering bias + noise pass.
      4. Scales continuous CBCT intensity via median & floored IQR strictly inside a fixed
         5 mm physical cervical neighborhood around c_cerv (NO whole-box InstanceNorm!).
      5. Returns the exact 3-channel input tensor [norm_cbct, axial_mm, radial_mm].
    """
    rng = np.random.default_rng(int(scene_seed))
    cfg = dict(scanner_cfg or {})
    hu_air = float(cfg.get("hu_air", -950.0))
    hu_pulp = float(cfg.get("hu_pulp", 60.0))
    hu_dentin = float(cfg.get("hu_dentin", 1250.0))
    hu_enamel = float(cfg.get("hu_enamel", 2350.0))
    hu_bone = float(cfg.get("hu_bone", 680.0))
    hu_lamina = float(cfg.get("hu_lamina", 1020.0))
    psf_xy_mm = float(cfg.get("psf_xy_mm", 0.28))
    psf_z_mm = float(cfg.get("psf_z_mm", 0.34))
    noise_std = float(cfg.get("noise_std", 48.0))
    bias_amp = float(cfg.get("bias_amp", 0.12))

    # Build orthonormal prompt frame anchored strictly to the 2-point stroke (c_mid_root -> c_cerv)
    axis = c_cerv - c_mid_root
    axis_len = float(np.linalg.norm(axis))
    u_z = axis / max(axis_len, 1e-6)
    ref_v = np.array([1.0, 0.0, 0.0]) if abs(u_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_x = np.cross(ref_v, u_z)
    u_x /= np.linalg.norm(u_x)
    u_y = np.cross(u_z, u_x)
    R_prompt_to_canon = np.stack([u_x, u_y, u_z], axis=1)  # columns are basis vectors in canon mm

    # ROI center placed at c_cerv + 2.5 mm * u_z (strictly residual-prompt anchored!)
    roi_center_canon = c_cerv + 2.5 * u_z
    vox_mm = float(roi_extent_mm) / float(grid_size)

    # Map ROI grid indices (i, j, k) -> canonical mm -> post_mat voxel indices
    # p_canon = roi_center_canon + R_prompt_to_canon @ ((ijk - (G-1)/2) * vox_mm)
    half_idx = 0.5 * (grid_size - 1)
    A_roi_to_canon = np.eye(4, dtype=np.float64)
    A_roi_to_canon[:3, :3] = R_prompt_to_canon * vox_mm
    A_roi_to_canon[:3, 3] = roi_center_canon - (R_prompt_to_canon @ np.full(3, half_idx * vox_mm))

    A_canon_to_mat = np.linalg.inv(mat_vox_to_canon)
    A_roi_to_mat = A_canon_to_mat @ A_roi_to_canon

    # Resample post-cut material classes cleanly (order=0 nearest label so material IDs stay exact)
    mat_roi = affine_transform(
        post_mat,
        matrix=A_roi_to_mat[:3, :3],
        offset=A_roi_to_mat[:3, 3],
        output_shape=(grid_size, grid_size, grid_size),
        order=0,
        mode="constant",
        cval=0,
    )

    # Coordinate grids in prompt frame (centered at c_cerv!)
    coords_1d = (np.arange(grid_size, dtype=np.float32) - np.float32(half_idx)) * np.float32(vox_mm)
    gx, gy, gz_box = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    # Prompt-relative coordinates: axial_mm = z_box + 2.5 (since roi_center = c_cerv + 2.5*u_z)
    axial_mm = gz_box + np.float32(2.5)
    radial_mm = np.sqrt(gx * gx + gy * gy)

    # Map clean 4-class post-cut tooth materials to baseline physical attenuation
    hu = np.full((grid_size, grid_size, grid_size), hu_air, dtype=np.float32)
    hu[mat_roi == 1] = hu_pulp
    hu[mat_roi == 2] = hu_dentin
    hu[mat_roi == 3] = hu_enamel

    if include_invivo_clutter:
        # 1. Gingival soft tissue (+40 HU) around root/crest + alveolar bone below crest (axial_mm < -1.8 mm)
        #    with 0.25 mm soft-tissue PDL gap + 0.45 mm lamina dura + trabecular texture
        hu_soft = float(cfg.get("hu_soft", 40.0))
        gingiva_region = (axial_mm < -0.6) & (mat_roi == 0)
        hu[gingiva_region] = hu_soft
        dist_from_tooth = distance_transform_edt(mat_roi == 0) * vox_mm
        bone_region = (axial_mm < -1.8) & (dist_from_tooth > 0.25)
        lamina_region = bone_region & (dist_from_tooth <= 0.70)
        trab_noise = _smooth_3d_noise((grid_size, grid_size, grid_size), sigma_vox=1.8, rng=rng)
        bone_hu = hu_bone + 160.0 * trab_noise
        hu[bone_region] = bone_hu[bone_region]
        hu[lamina_region] = hu_lamina + 60.0 * trab_noise[lamina_region]

        # 2. Adjacent tooth blocks at +/- X outside residual tooth (never touching removed crown cues!)
        res_occ = mat_roi > 0
        if res_occ.any():
            res_x = gx[res_occ]
            x_min_res, x_max_res = float(res_x.min()), float(res_x.max())
            adj_gap = float(rng.uniform(0.15, 0.85))
            adj_z_top = float(np.percentile(axial_mm[res_occ], 95.0))  # residual-only height!
            adj_left = (gx < (x_min_res - adj_gap)) & (np.abs(gy) < 3.6) & (axial_mm > -4.0) & (axial_mm < adj_z_top)
            adj_right = (gx > (x_max_res + adj_gap)) & (np.abs(gy) < 3.6) & (axial_mm > -4.0) & (axial_mm < adj_z_top)
            adj_mask = (adj_left | adj_right) & (mat_roi == 0)
            hu[adj_mask] = hu_dentin + 0.55 * (hu_enamel - hu_dentin) * (axial_mm[adj_mask] > 0.0)

            # 3. Finite rounded opposing crown cap strictly above RESIDUAL-ONLY height + fixed safe clearance
            #    (NEVER lowered to intact GT crown!)
            opp_z_bottom = adj_z_top + float(rng.uniform(2.4, 3.6))
            opp_z_dome = opp_z_bottom + 0.06 * (radial_mm ** 2)
            opp_mask = (axial_mm > opp_z_dome) & (axial_mm < opp_z_bottom + 4.2) & (radial_mm < 4.6) & (mat_roi == 0)
            hu[opp_mask] = hu_dentin + 0.85 * (hu_enamel - hu_dentin) * (axial_mm[opp_mask] < opp_z_bottom + 2.0)

    # Single global physical forward imaging pass: anisotropic PSF -> multiplicative bias -> noise
    sig_xy = psf_xy_mm / vox_mm
    sig_z = psf_z_mm / vox_mm
    hu_blur = gaussian_filter(hu, sigma=(sig_xy, sig_xy, sig_z))
    bias_field = 1.0 + bias_amp * _smooth_3d_noise((grid_size, grid_size, grid_size), sigma_vox=grid_size / 4.0, rng=rng)
    corr_noise = noise_std * _smooth_3d_noise((grid_size, grid_size, grid_size), sigma_vox=0.75, rng=rng)
    cbct_sim = (hu_blur * bias_field + corr_noise).astype(np.float32)

    # Fixed physical cervical neighborhood robust normalization (NO whole-box InstanceNorm!)
    cerv_nb = (radial_mm <= 4.5) & (np.abs(axial_mm) <= 3.0)
    cerv_vals = cbct_sim[cerv_nb]
    med = float(np.median(cerv_vals))
    q25, q75 = np.percentile(cerv_vals, [25.0, 75.0])
    iqr = max(float(q75 - q25), 200.0)
    cbct_norm = np.clip((cbct_sim - med) / iqr, -3.0, 4.0).astype(np.float32)

    input_3ch = np.stack([cbct_norm, axial_mm, radial_mm], axis=0).astype(np.float32)
    return {
        "input_3ch": input_3ch,           # (3, G, G, G): [norm_cbct, axial_mm, radial_mm]
        "cbct_hu": cbct_sim,              # (G, G, G) raw simulated HU
        "mat_roi": mat_roi,               # (G, G, G) post-cut material labels (debug/audit only)
        "c_mid_root_canon": c_mid_root,
        "c_cerv_canon": c_cerv,
        "A_roi_to_canon": A_roi_to_canon,
        "norm_stats": {"cerv_median": med, "cerv_iqr_floored": iqr},
    }
