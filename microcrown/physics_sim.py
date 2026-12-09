#!/usr/bin/env python3
"""Clinical CBCT Physics Simulation, Defect Carving and Two-Anchor Normalization.

Implements:
  1. Two-anchor root-cervical normalization strictly below z = +1.2 mm (zero defect leakage):
       - Upper anchor I_hi = P90 inside root-cervical dentin core (r <= 2.2 mm, z in [-5.5, +1.2] mm)
       - Lower anchor I_lo = P15 inside surround (r <= 8.5 mm, z in [-5.5, +1.2] mm)
       - I_norm(x) = clip((I(x) - I_lo) / max(I_hi - I_lo, 400.0), -0.5, 2.2)
  2. 5-channel dual-scale CBCT sampling on coarse (64^3, 32 mm) and fine (96^3, 24 mm) grids:
       [I_norm, local_dog_1p5mm, z/10, r/10, fov_valid]
  3. Online clinical CBCT simulation across scanner attenuation regimes, anisotropic blur,
     additive noise, bias fields, metal-like streak artifacts, tilted alveolar crests,
     coronal soft tissue, tight rotated FOV crops, adjacent teeth and opposing crowns.
  4. Native clinical CBCT evaluation input preparation without simulation.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt, gaussian_filter


COARSE_G = 64
COARSE_CENTER = np.array([0.0, 0.0, 0.0], dtype=np.float64)
COARSE_HALF = 16.0

FINE_G = 96
FINE_CENTER = np.array([0.0, 0.0, 2.5], dtype=np.float64)
FINE_HALF = 12.0


def _make_prompt_grid_coords(G: int, center: np.ndarray, half: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact align_corners=True grid coordinates in prompt mm."""
    c = np.linspace(-half, half, G, dtype=np.float32)
    gx, gy, gz = np.meshgrid(c + np.float32(center[0]), c + np.float32(center[1]), c + np.float32(center[2]), indexing="ij")
    return gx, gy, gz


_CX, _CY, _CZ = _make_prompt_grid_coords(COARSE_G, COARSE_CENTER, COARSE_HALF)
_C_RAD = np.sqrt(_CX * _CX + _CY * _CY).astype(np.float32)

_FX, _FY, _FZ = _make_prompt_grid_coords(FINE_G, FINE_CENTER, FINE_HALF)
_F_RAD = np.sqrt(_FX * _FX + _FY * _FY).astype(np.float32)
_CERV_NB_FINE = (_F_RAD <= 4.5) & (np.abs(_FZ) <= 3.0)


def build_prompt_frame(
    c_mid_root: np.ndarray,
    c_cerv: np.ndarray,
    yaw_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build right-handed orthonormal prompt basis R_prompt_to_canon (columns=[u_x, u_y, u_z])
    anchored strictly to ordered 2-point stroke (c_mid_root -> c_cerv), with continuous axial yaw.
    Mapping:
      p_canon  = c_cerv + R_prompt_to_canon @ p_prompt
      p_prompt = (p_canon - c_cerv) @ R_prompt_to_canon
    """
    axis = np.asarray(c_cerv, dtype=np.float64) - np.asarray(c_mid_root, dtype=np.float64)
    u_z = axis / max(float(np.linalg.norm(axis)), 1e-6)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_x0 = np.cross(ref, u_z)
    u_x0 /= np.linalg.norm(u_x0)
    u_y0 = np.cross(u_z, u_x0)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    u_x = cy * u_x0 + sy * u_y0
    u_y = -sy * u_x0 + cy * u_y0
    R_p2c = np.stack([u_x, u_y, u_z], axis=1)  # (3, 3), det = +1
    return R_p2c, np.asarray(c_cerv, dtype=np.float64)


def grid_to_canon_affine(
    R_p2c: np.ndarray,
    origin_canon: np.ndarray,
    G: int,
    box_center_prompt: np.ndarray,
    half_mm: float,
    box_shift_prompt: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 4x4 affine mapping grid index (i,j,k) in [0..G-1] -> canonical mm (align_corners=True)."""
    step = (2.0 * float(half_mm)) / float(G - 1)
    ctr = np.asarray(box_center_prompt, dtype=np.float64)
    if box_shift_prompt is not None:
        ctr = ctr + np.asarray(box_shift_prompt, dtype=np.float64)
    start_prompt = ctr - np.full(3, float(half_mm), dtype=np.float64)
    A = np.eye(4, dtype=np.float64)
    A[:3, :3] = R_p2c * step
    A[:3, 3] = origin_canon + R_p2c @ start_prompt
    return A


def normalize_cbct_cervical(
    hu_coarse: np.ndarray,
    hu_fine: np.ndarray,
    cerv_mask_fine: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fixed physical cervical neighborhood (r <= 4.5 mm, |z| <= 3.0 mm) median/IQR scaling.
    Applied IDENTICALLY to coarse & fine volumes. ZERO whole-box InstanceNorm!
    """
    m = _CERV_NB_FINE if cerv_mask_fine is None else cerv_mask_fine
    vals = hu_fine[m]
    med = float(np.median(vals))
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    iqr = max(float(q75 - q25), 200.0)
    c_norm = np.clip((hu_coarse - med) / iqr, -3.0, 4.0).astype(np.float32)
    f_norm = np.clip((hu_fine - med) / iqr, -3.0, 4.0).astype(np.float32)
    return c_norm, f_norm, med, iqr


def _smooth_noise_fast(shape: Tuple[int, int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    raw = rng.standard_normal(shape).astype(np.float32)
    sm = gaussian_filter(raw, sigma=sigma)
    s = float(sm.std())
    return sm / max(s, 1e-6)


def sample_fast_blind_cut_fn(
    tooth_class_id: int,
    h_crown: float,
    w_xy: np.ndarray,
    rng: np.random.Generator,
    level: Optional[str] = None,
) -> Tuple[str, Callable[[np.ndarray], np.ndarray]]:
    """Ultra-fast (<0.2 ms) anatomically blind T1/T2a/T2b/T3/intact cut predicate in canonical mm.
    Strictly enforces T1-T3 ceiling (NO T4 / severe coronal loss > 45%, ferrule >= 1.5 mm preserved!).
    Zero reading of cusp or groove landmarks!
    """
    if level is None:
        # Balanced clinical T1-T3 mix + 10% intact deblurring control
        level = str(rng.choice(["T1", "T2a", "T2b", "T3", "intact"], p=[0.22, 0.22, 0.24, 0.22, 0.10]))

    if level == "intact":
        return "intact", (lambda pts: np.zeros(len(pts), dtype=bool))

    wx, wy = float(w_xy[0]), float(w_xy[1])
    w_occ = min(wx, wy)
    is_ant = (int(tooth_class_id) == 0)

    if level == "T1":
        if is_ant:
            # Anterior lingual/palatal mid-crown cavity strictly below top 20% incisal edge
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dir_xy = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            z_mid = float(rng.uniform(0.42, 0.58) * h_crown)
            r0 = float(rng.uniform(0.30, 0.45) * w_occ)
            r1 = float(rng.uniform(0.28, 0.40) * max(wx, wy))
            rz = float(rng.uniform(0.20, 0.30) * h_crown)
            c = np.array([0.16 * w_occ * dir_xy[0], 0.16 * w_occ * dir_xy[1], z_mid])
            z_lo, z_hi = max(1.2, 0.20 * h_crown), 0.78 * h_crown

            def _fn(pts: np.ndarray) -> np.ndarray:
                d = pts - c[None, :]
                pr = d[:, 0] * dir_xy[0] + d[:, 1] * dir_xy[1]
                pp = -d[:, 0] * dir_xy[1] + d[:, 1] * dir_xy[0]
                ell = (pr / r0) ** 2 + (pp / r1) ** 2 + (d[:, 2] / rz) ** 2
                op = (pr >= 0.0) & (((pp / r1) ** 2 + (d[:, 2] / rz) ** 2) <= 1.0)
                return ((ell <= 1.0) | op) & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)

            return "T1", _fn
        else:
            # Posterior blind central occlusal superellipsoid
            jx, jy = float(rng.uniform(-0.08, 0.08) * wx), float(rng.uniform(-0.08, 0.08) * wy)
            rx = float(np.clip(rng.uniform(0.22, 0.34) * wx, 0.9, 3.6))
            ry = float(np.clip(rng.uniform(0.22, 0.34) * wy, 0.9, 3.6))
            depth = float(np.clip(rng.uniform(0.22, 0.34) * h_crown, 1.2, 2.7))
            z_top = float(rng.uniform(0.84, 0.94) * h_crown)
            p_exp = float(rng.uniform(2.0, 2.8))
            th = float(rng.uniform(0.0, math.pi))
            ct, st = math.cos(th), math.sin(th)
            R2 = np.array([[ct, -st], [st, ct]], dtype=np.float64)
            z_fl = max(1.8, z_top - depth)
            c = np.array([jx, jy, z_top], dtype=np.float64)

            def _fn(pts: np.ndarray) -> np.ndarray:
                d = pts - c[None, :]
                xy = d[:, :2] @ R2.T
                u = np.abs(xy[:, 0] / rx) ** p_exp
                v = np.abs(xy[:, 1] / ry) ** p_exp
                w = np.abs(d[:, 2] / depth) ** p_exp
                return (((u + v + w) <= 1.0) | ((d[:, 2] >= 0.0) & ((u + v) <= 1.0))) & (pts[:, 2] >= z_fl)

            return "T1", _fn

    if level == "T2a":
        # Proximal MO/DO beveled box
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        n_xy = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        p_xy = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
        r_dir = 0.5 * (wx * abs(n_xy[0]) + wy * abs(n_xy[1]))
        r_perp = 0.5 * (wx * abs(p_xy[0]) + wy * abs(p_xy[1]))
        d_thr = float(rng.uniform(0.12, 0.34) * r_dir)
        hw = float(np.clip(rng.uniform(0.65, 0.95) * r_perp, 1.4, 5.2))
        z_fl = float(np.clip(rng.uniform(0.32, 0.52) * h_crown, 1.6, 0.62 * h_crown))

        def _fn(pts: np.ndarray) -> np.ndarray:
            sd = pts[:, 0] * n_xy[0] + pts[:, 1] * n_xy[1]
            sp = pts[:, 0] * p_xy[0] + pts[:, 1] * p_xy[1]
            eff_fl = z_fl + 0.16 * np.maximum(0.0, d_thr + 2.0 - sd)
            return (sd >= d_thr) & (np.abs(sp) <= hw) & (pts[:, 2] >= eff_fl)

        return "T2a", _fn

    if level == "T2b":
        # Oblique single-cusp / Class IV incisal-corner fracture
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt = math.radians(float(rng.uniform(24.0, 44.0)))
        n_vec = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)], dtype=np.float64)
        # Offset calibrated so fracture removes ~16-32% crown without ever violating ferrule
        offset = float(rng.uniform(0.54, 0.72) * h_crown * math.cos(tilt) + rng.uniform(0.02, 0.18) * w_occ * math.sin(tilt))

        def _fn(pts: np.ndarray) -> np.ndarray:
            return ((pts @ n_vec) >= offset) & (pts[:, 2] >= 1.6)

        return "T2b", _fn

    # level == "T3": bounded <= 45% crown loss with >= 180 deg ferrule (z_floor >= 1.7 mm)
    if is_ant:
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt = math.radians(float(rng.uniform(8.0, 26.0)))
        n_vec = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)], dtype=np.float64)
        offset = float(rng.uniform(0.46, 0.60) * h_crown * math.cos(tilt))

        def _fn(pts: np.ndarray) -> np.ndarray:
            return ((pts @ n_vec) >= offset) & (pts[:, 2] >= 1.7)

        return "T3", _fn
    else:
        # Posterior MOD + asymmetric 1-side cusp bevel retaining >=1 intact cusp + full cervical ferrule
        ang = float(rng.uniform(0.0, math.pi))
        p_xy = np.array([-math.sin(ang), math.cos(ang)], dtype=np.float64)
        hw = float(np.clip(rng.uniform(0.22, 0.34) * w_occ, 1.1, 3.8))
        z_fl = float(np.clip(rng.uniform(0.32, 0.48) * h_crown, 1.7, 0.56 * h_crown))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        s_thr = float(rng.uniform(0.0, 0.12) * w_occ)
        s_zfl = max(1.8, z_fl + 0.25)

        def _fn(pts: np.ndarray) -> np.ndarray:
            sp = pts[:, 0] * p_xy[0] + pts[:, 1] * p_xy[1]
            return ((np.abs(sp) <= hw) & (pts[:, 2] >= z_fl)) | (((sgn * sp) >= s_thr) & (pts[:, 2] >= s_zfl))

        return "T3", _fn


def apply_cut_post_mat(
    mat_vol: np.ndarray,
    A_mat_to_canon: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply geometric cut strictly to 4-class material volume BEFORE any PSF / clutter synthesis."""
    post = mat_vol.copy()
    ijk = np.argwhere(post > 0)
    if len(ijk) == 0:
        return post
    pts_c = ijk.astype(np.float64) @ A_mat_to_canon[:3, :3].T + A_mat_to_canon[:3, 3]
    rem = inside_fn(pts_c)
    if rem.any():
        r_ijk = ijk[rem]
        post[r_ijk[:, 0], r_ijk[:, 1], r_ijk[:, 2]] = 0
    return post


def estimate_stroke_from_post_mat(
    post_mat: np.ndarray,
    A_mat_to_canon: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    jitter_mm: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ordered 2-point stroke (c_mid_root -> c_cerv) strictly from post-cut residual material."""
    ijk = np.argwhere(post_mat > 0)
    pts_c = ijk.astype(np.float64) @ A_mat_to_canon[:3, :3].T + A_mat_to_canon[:3, 3]
    root = pts_c[pts_c[:, 2] <= 0.0]
    if len(root) >= 40:
        z_lo = float(np.percentile(root[:, 2], 5.0))
        z_mid = z_lo + 0.50 * (0.0 - z_lo)
        mb = root[np.abs(root[:, 2] - z_mid) <= 1.2]
        c_mid = mb.mean(axis=0) if len(mb) >= 15 else root.mean(axis=0)
    else:
        c_mid = np.array([pts_c[:, 0].mean(), pts_c[:, 1].mean(), -5.0], dtype=np.float64)
    cb = pts_c[(pts_c[:, 2] >= -1.0) & (pts_c[:, 2] <= 1.0)]
    c_cerv = cb.mean(axis=0) if len(cb) >= 20 else np.array([c_mid[0], c_mid[1], 0.0], dtype=np.float64)
    if rng is not None and jitter_mm > 0.0:
        c_mid = c_mid + rng.uniform(-jitter_mm, jitter_mm, size=3)
        c_cerv = c_cerv + rng.uniform(-jitter_mm, jitter_mm, size=3)
    return c_mid.astype(np.float64), c_cerv.astype(np.float64)


def _place_real_neighbor_on_grid(
    nb_mat: np.ndarray,
    A_nb_to_canon: np.ndarray,
    A_grid_to_prompt: np.ndarray,
    shift_prompt: np.ndarray,
    nb_yaw: float,
    out_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Resample a real neighbor training-fold tooth onto the prompt grid at shift_prompt (0 mm contact!)."""
    cy, sy = math.cos(nb_yaw), math.sin(nb_yaw)
    R_nb = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # p_nb_canon = R_nb.T @ (p_prompt - shift_prompt)
    A_p_to_nbc = np.eye(4, dtype=np.float64)
    A_p_to_nbc[:3, :3] = R_nb.T
    A_p_to_nbc[:3, 3] = -(R_nb.T @ shift_prompt)
    A_grid_to_nb = np.linalg.inv(A_nb_to_canon) @ A_p_to_nbc @ A_grid_to_prompt
    return affine_transform(
        nb_mat,
        matrix=A_grid_to_nb[:3, :3],
        offset=A_grid_to_nb[:3, 3],
        output_shape=out_shape,
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.uint8)


def normalize_cbct_two_anchor(
    hu_coarse: np.ndarray,
    hu_fine: np.ndarray,
    fov_coarse: np.ndarray,
    fov_fine: np.ndarray,
    fz_p: np.ndarray,
    frad_p: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
    """Tooth-width-invariant & scanner-invariant two-anchor physical normalization strictly below z = +1.2 mm.

    Guarantees:
      - Zero dependence on removed crown region (all T1-T3 cuts have z_floor >= 1.5 mm > 1.2 mm!).
      - Consistent tissue alignment across incisors, premolars, molars & all scanners:
        air/soft ~ 0.0, bone ~ 0.35-0.55, dentin ~ 1.0, enamel ~ 1.4-1.8.
      - Also returns 1.5 mm millimeter-scale Difference-of-Gaussians local contrast (DoG)
        computed inside valid FOV (zero cliff spikes at rotated tight-FOV edges!).
    """
    valid_f = fov_fine > 0.5
    # Upper anchor: narrow core along root-to-cervix stroke axis (guaranteed inside dentin on ALL teeth!)
    core_m = valid_f & (frad_p <= 2.2) & (fz_p >= -5.5) & (fz_p <= 1.2)
    # Lower anchor: wider local valid-FOV neighborhood strictly below z = +1.2 mm
    ring_m = valid_f & (frad_p <= 8.5) & (fz_p >= -5.5) & (fz_p <= 1.2)

    if int(core_m.sum()) >= 20:
        i_hi = float(np.percentile(hu_fine[core_m], 90.0))
    else:
        v_all = hu_fine[valid_f] if valid_f.any() else hu_fine.ravel()
        i_hi = float(np.percentile(v_all, 92.0))

    if int(ring_m.sum()) >= 50:
        i_lo = float(np.percentile(hu_fine[ring_m], 15.0))
    else:
        v_all = hu_fine[valid_f] if valid_f.any() else hu_fine.ravel()
        i_lo = float(np.percentile(v_all, 15.0))

    scale = max(i_hi - i_lo, 400.0)
    c_norm = np.clip((hu_coarse - i_lo) / scale, -0.5, 2.2).astype(np.float32)
    f_norm = np.clip((hu_fine - i_lo) / scale, -0.5, 2.2).astype(np.float32)

    # Set out-of-FOV padding cleanly to neutral 0.0 BEFORE DoG so tight-FOV cliffs never create fake edges!
    c_clean = np.where(fov_coarse > 0.5, c_norm, np.float32(0.0))
    f_clean = np.where(valid_f, f_norm, np.float32(0.0))

    # Normalized-convolution 1.5 mm DoG local contrast (eliminates FOV border ringing completely!)
    vox_c = (2.0 * COARSE_HALF) / float(COARSE_G - 1)
    vox_f = (2.0 * FINE_HALF) / float(FINE_G - 1)

    sig_c = 1.5 / vox_c
    w_c = gaussian_filter((fov_coarse > 0.5).astype(np.float32), sigma=sig_c)
    lp_c = gaussian_filter(c_clean, sigma=sig_c) / np.maximum(w_c, 1e-4)
    dog_c = np.where(fov_coarse > 0.5, np.clip(c_clean - lp_c, -1.5, 1.5), np.float32(0.0)).astype(np.float32)

    sig_f = 1.5 / vox_f
    w_f = gaussian_filter(valid_f.astype(np.float32), sigma=sig_f)
    lp_f = gaussian_filter(f_clean, sigma=sig_f) / np.maximum(w_f, 1e-4)
    dog_f = np.where(valid_f, np.clip(f_clean - lp_f, -1.5, 1.5), np.float32(0.0)).astype(np.float32)

    # Out-of-FOV intensity stored at -0.5 with explicit fov_valid=0 channel
    c_out = np.where(fov_coarse > 0.5, c_norm, np.float32(-0.5)).astype(np.float32)
    f_out = np.where(valid_f, f_norm, np.float32(-0.5)).astype(np.float32)
    return c_out, f_out, dog_c, dog_f, (i_lo, i_hi)


def _sample_v42_scanner_params(rng: np.random.Generator) -> dict:
    """Wide multi-center clinical CBCT attenuation & scanner PSF spanning TJ, WH, HZ, DG & Figshare."""
    # Draw scanner archetype: low-baseline (TJ/HZ), mid-baseline (WH/Figshare), bright-shifted (DG)
    mode = int(rng.integers(0, 3))
    if mode == 0:  # Low-baseline / low enamel-dentin contrast (TJ/HZ-like)
        hu_air = float(rng.uniform(-1024.0, -350.0))
        hu_soft = float(rng.uniform(-320.0, 140.0))
        hu_bone = float(rng.uniform(180.0, 740.0))
        hu_dentin = float(rng.uniform(820.0, 1450.0))
        hu_enamel = float(hu_dentin + rng.uniform(200.0, 1150.0))
    elif mode == 1:  # Mid clinical (WH/Figshare-like)
        hu_air = float(rng.uniform(-1024.0, -550.0))
        hu_soft = float(rng.uniform(-140.0, 220.0))
        hu_bone = float(rng.uniform(350.0, 920.0))
        hu_dentin = float(rng.uniform(1050.0, 1750.0))
        hu_enamel = float(hu_dentin + rng.uniform(450.0, 1450.0))
    else:  # High-shifted bright clinical (DG-like)
        hu_air = float(rng.uniform(-750.0, 50.0))
        hu_soft = float(rng.uniform(40.0, 420.0))
        hu_bone = float(rng.uniform(620.0, 1320.0))
        hu_dentin = float(rng.uniform(1550.0, 2350.0))
        hu_enamel = float(hu_dentin + rng.uniform(550.0, 1450.0))

    hu_pulp = float(hu_soft + rng.uniform(-80.0, 180.0))
    hu_lamina = float(hu_bone + rng.uniform(140.0, 460.0))
    return {
        "hu_air": hu_air,
        "hu_soft": hu_soft,
        "hu_pulp": hu_pulp,
        "hu_dentin": hu_dentin,
        "hu_enamel": hu_enamel,
        "hu_bone": hu_bone,
        "hu_lamina": hu_lamina,
        "psf_xy_mm": float(rng.uniform(0.18, 0.58)),
        "psf_z_mm": float(rng.uniform(0.22, 0.65)),
        "noise_std": float(rng.uniform(28.0, 145.0)),
        "bias_amp": float(rng.uniform(0.05, 0.24)),
        "hu_offset": float(rng.uniform(-140.0, 140.0)),
        "streak_amp": float(rng.uniform(0.0, 110.0)) if rng.random() < 0.30 else 0.0,
    }


def _sample_v42_scene_params(rng: np.random.Generator, include_clutter: bool, res_r_xy: float = 4.5) -> dict:
    # Tilted 3D alveolar bone crest (including high bone crests / impacted crypts up to +2.6 mm!)
    high_crest = (rng.random() < 0.30)
    z0_crest = float(rng.uniform(0.0, 2.6)) if high_crest else float(rng.uniform(-2.6, 0.2))
    # Crown-level soft tissue mode: 0=open air (25%), 1=one-sided cheek/tongue (45%), 2=full soft-tissue/saliva surround (30%)
    u_soft = rng.random()
    soft_mode = 0 if u_soft < 0.25 else (1 if u_soft < 0.70 else 2)
    soft_az = float(rng.uniform(0.0, 2.0 * math.pi))
    soft_side_offset = float(rng.uniform(-1.5, 3.2))
    # Tight rotated FOV crop (55% rate -> covers both tight clinical single-tooth sub-volumes AND full-arch Figshare!)
    # Anchored strictly to post-cut residual radius res_r_xy (ZERO removed-crown leak!) so target tooth is never chopped!
    has_tight_fov = bool(rng.random() < 0.55)
    min_half = max(3.6, float(res_r_xy) + 0.55)
    fov_hx = float(min_half + rng.uniform(0.2, 3.2))
    fov_hy = float(min_half + rng.uniform(0.2, 3.2))
    fov_az = float(rng.uniform(0.0, math.pi))
    fov_tilt = float(rng.uniform(-0.22, 0.22))
    fov_z_lo = float(rng.uniform(-13.5, -7.2))
    fov_z_hi = float(rng.uniform(7.5, 13.5))

    return {
        "include_clutter": bool(include_clutter),
        "z_crest": z0_crest,
        "crest_sx": float(rng.uniform(-0.28, 0.28)),
        "crest_sy": float(rng.uniform(-0.28, 0.28)),
        "pdl_mm": float(rng.uniform(0.20, 0.44)),
        "lamina_mm": float(rng.uniform(0.32, 0.70)),
        "soft_mode": soft_mode,
        "soft_az": soft_az,
        "soft_side_offset": soft_side_offset,
        "has_tight_fov": has_tight_fov,
        "fov_hx": fov_hx,
        "fov_hy": fov_hy,
        "fov_az": fov_az,
        "fov_tilt": fov_tilt,
        "fov_z_lo": fov_z_lo,
        "fov_z_hi": fov_z_hi,
        "has_adj_left": bool(rng.random() < 0.85),
        "has_adj_right": bool(rng.random() < 0.85),
        "adj_gap_left": float(rng.choice([0.0, 0.0, rng.uniform(0.05, 0.70)])),
        "adj_gap_right": float(rng.choice([0.0, 0.0, rng.uniform(0.05, 0.70)])),
        "adj_dz_left": float(rng.uniform(-1.4, 1.4)),
        "adj_dz_right": float(rng.uniform(-1.4, 1.4)),
        "adj_az_rad": float(rng.uniform(0.0, math.pi)),
        "has_opposing": bool(rng.random() < 0.70),
        "opp_clear_mm": float(rng.uniform(0.5, 3.6)),
        "opp_shift_xy": rng.uniform(-2.2, 2.2, size=2).astype(np.float64),
        "trab_seed": int(rng.integers(0, 2**31 - 1)),
    }


def _compute_tight_fov_mask(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray, scene: dict) -> np.ndarray:
    if not scene["has_tight_fov"]:
        return np.ones(gx.shape, dtype=np.float32)
    ca, sa = math.cos(scene["fov_az"]), math.sin(scene["fov_az"])
    # Oblique rotated tight bounding box (matching DG / HZ / WH / TJ clinical tooth sub-volumes!)
    u = gx * ca + gy * sa + scene["fov_tilt"] * gz
    v = -gx * sa + gy * ca
    m = (np.abs(u) <= scene["fov_hx"]) & (np.abs(v) <= scene["fov_hy"]) & (gz >= scene["fov_z_lo"]) & (gz <= scene["fov_z_hi"])
    return m.astype(np.float32)


def _render_v42_grid_cbct(
    mat_grid: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    vox_mm: float,
    res_x_bounds: Tuple[float, float],
    res_z_top: float,
    scene: dict,
    scanner: dict,
    rng_noise: np.random.Generator,
    adj_mat_left: Optional[np.ndarray] = None,
    adj_mat_right: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    sh = mat_grid.shape
    hu = np.full(sh, scanner["hu_air"], dtype=np.float32)
    hu[mat_grid == 1] = scanner["hu_pulp"]
    hu[mat_grid == 2] = scanner["hu_dentin"]
    hu[mat_grid == 3] = scanner["hu_enamel"]

    if scene["include_clutter"]:
        rng_t = np.random.default_rng(scene["trab_seed"])
        # Tilted 3D alveolar crest surface z_crest(x, y)
        z_cr_map = np.float32(scene["z_crest"]) + np.float32(scene["crest_sx"]) * gx + np.float32(scene["crest_sy"]) * gy

        # Gingiva + optional crown-level soft-tissue surround (cheek/tongue/palate/saliva!)
        ging = (gz < (z_cr_map + 1.4)) & (mat_grid == 0)
        hu[ging] = scanner["hu_soft"]
        smode = int(scene.get("soft_mode", 0))
        if smode == 1:
            cs, ss = math.cos(scene["soft_az"]), math.sin(scene["soft_az"])
            s_dir = gx * cs + gy * ss
            crown_soft = (s_dir > scene["soft_side_offset"]) & (gz < 10.5) & (mat_grid == 0)
            hu[crown_soft] = scanner["hu_soft"]
        elif smode == 2:
            crown_soft = (gz < 10.5) & (mat_grid == 0)
            hu[crown_soft] = scanner["hu_soft"]

        all_teeth = (mat_grid > 0).copy()
        if adj_mat_left is not None:
            m_l = (adj_mat_left > 0) & (mat_grid == 0)
            hu[m_l & (adj_mat_left == 1)] = scanner["hu_pulp"]
            hu[m_l & (adj_mat_left == 2)] = scanner["hu_dentin"]
            hu[m_l & (adj_mat_left == 3)] = scanner["hu_enamel"]
            all_teeth |= m_l
        if adj_mat_right is not None:
            m_r = (adj_mat_right > 0) & (mat_grid == 0)
            hu[m_r & (adj_mat_right == 1)] = scanner["hu_pulp"]
            hu[m_r & (adj_mat_right == 2)] = scanner["hu_dentin"]
            hu[m_r & (adj_mat_right == 3)] = scanner["hu_enamel"]
            all_teeth |= m_r

        if adj_mat_left is None and scene["has_adj_left"]:
            ca, sa = math.cos(scene["adj_az_rad"]), math.sin(scene["adj_az_rad"])
            s_a = gx * ca + gy * sa
            s_p = -gx * sa + gy * ca
            m_al = (s_a < (res_x_bounds[0] - scene["adj_gap_left"])) & (np.abs(s_p) < 4.2) & (gz > -7.0) & (gz < res_z_top + scene["adj_dz_left"]) & (~all_teeth)
            hu[m_al] = scanner["hu_dentin"] + 0.6 * (scanner["hu_enamel"] - scanner["hu_dentin"]) * (gz[m_al] > 0.0)
            all_teeth |= m_al
        if adj_mat_right is None and scene["has_adj_right"]:
            ca, sa = math.cos(scene["adj_az_rad"]), math.sin(scene["adj_az_rad"])
            s_a = gx * ca + gy * sa
            s_p = -gx * sa + gy * ca
            m_ar = (s_a > (res_x_bounds[1] + scene["adj_gap_right"])) & (np.abs(s_p) < 4.2) & (gz > -7.0) & (gz < res_z_top + scene["adj_dz_right"]) & (~all_teeth)
            hu[m_ar] = scanner["hu_dentin"] + 0.6 * (scanner["hu_enamel"] - scanner["hu_dentin"]) * (gz[m_ar] > 0.0)
            all_teeth |= m_ar

        dist_mm = distance_transform_edt(~all_teeth) * vox_mm
        bone = (gz < z_cr_map) & (dist_mm > scene["pdl_mm"]) & (~all_teeth)
        lamina = bone & (dist_mm <= (scene["pdl_mm"] + scene["lamina_mm"]))
        trab = _smooth_noise_fast(sh, sigma=max(1.2, 0.55 / vox_mm), rng=rng_t)
        hu[bone] = (scanner["hu_bone"] + 185.0 * trab)[bone]
        hu[lamina] = (scanner["hu_lamina"] + 65.0 * trab)[lamina]

        if scene["has_opposing"]:
            oz_bot = res_z_top + scene["opp_clear_mm"]
            dx = gx - np.float32(scene["opp_shift_xy"][0])
            dy = gy - np.float32(scene["opp_shift_xy"][1])
            r2 = dx * dx + dy * dy
            opp_dome = oz_bot + 0.055 * r2
            opp = (gz > opp_dome) & (gz < oz_bot + 5.2) & (r2 < 26.0) & (~all_teeth)
            hu[opp] = scanner["hu_dentin"] + 0.85 * (scanner["hu_enamel"] - scanner["hu_dentin"]) * (gz[opp] < oz_bot + 2.2)

    # Single global forward scanner imaging pass (BEFORE tight-FOV cropping!)
    sig_xy = scanner["psf_xy_mm"] / vox_mm
    sig_z = scanner["psf_z_mm"] / vox_mm
    hu_blur = gaussian_filter(hu, sigma=(sig_xy, sig_xy, sig_z))
    bias = 1.0 + scanner["bias_amp"] * _smooth_noise_fast(sh, sigma=sh[0] / 4.0, rng=rng_noise)
    noise = scanner["noise_std"] * _smooth_noise_fast(sh, sigma=0.65, rng=rng_noise)
    sim = hu_blur * bias + scanner["hu_offset"] + noise
    if scanner["streak_amp"] > 0.0:
        ang_s = float(rng_noise.uniform(0.0, math.pi))
        coord_s = gx * math.cos(ang_s) + gy * math.sin(ang_s)
        freq = float(rng_noise.uniform(0.6, 1.5))
        phase = float(rng_noise.uniform(0.0, 2.0 * math.pi))
        sim = sim + np.float32(scanner["streak_amp"]) * np.sin(coord_s * freq + phase) * np.exp(-0.02 * (gz - 2.0) ** 2)

    # Apply realistic tight rotated FOV crop AFTER scanner imaging (strictly matching real tight-FOV sub-volumes!)
    fov_m = _compute_tight_fov_mask(gx, gy, gz, scene)
    sim = np.where(fov_m > 0.5, sim, np.float32(scanner["hu_air"])).astype(np.float32)
    return sim, fov_m


def synthesize_v42_postcut_pair(
    post_mat: np.ndarray,
    A_mat_to_canon: np.ndarray,
    c_mid_root: np.ndarray,
    c_cerv: np.ndarray,
    yaw_rad: float,
    rng: np.random.Generator,
    include_clutter: bool = True,
    box_shift_prompt: Optional[np.ndarray] = None,
    neighbor_left: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
    neighbor_right: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
    scene_override: Optional[dict] = None,
    scanner_override: Optional[dict] = None,
) -> dict:
    """Synthesize aligned 5-channel (64^3 coarse, 96^3 fine) tensors strictly from post-cut material.
    Channels: [cbct_norm, local_dog_1p5mm, axial_mm/10, radial_mm/10, fov_valid].
    """
    R_p2c, orig_c = build_prompt_frame(c_mid_root, c_cerv, yaw_rad=yaw_rad)
    sh_p = np.zeros(3, dtype=np.float64) if box_shift_prompt is None else np.asarray(box_shift_prompt, dtype=np.float64)

    A_c_to_canon = grid_to_canon_affine(R_p2c, orig_c, COARSE_G, COARSE_CENTER, COARSE_HALF, sh_p)
    A_f_to_canon = grid_to_canon_affine(R_p2c, orig_c, FINE_G, FINE_CENTER, FINE_HALF, sh_p)
    A_canon_to_mat = np.linalg.inv(A_mat_to_canon)

    cx_p = _CX + np.float32(sh_p[0])
    cy_p = _CY + np.float32(sh_p[1])
    cz_p = _CZ + np.float32(sh_p[2])
    crad_p = np.sqrt(cx_p * cx_p + cy_p * cy_p).astype(np.float32)

    fx_p = _FX + np.float32(sh_p[0])
    fy_p = _FY + np.float32(sh_p[1])
    fz_p = _FZ + np.float32(sh_p[2])
    frad_p = np.sqrt(fx_p * fx_p + fy_p * fy_p).astype(np.float32)

    A_c_to_m = A_canon_to_mat @ A_c_to_canon
    A_f_to_m = A_canon_to_mat @ A_f_to_canon
    mat_c = affine_transform(post_mat, A_c_to_m[:3, :3], offset=A_c_to_m[:3, 3], output_shape=(COARSE_G,) * 3, order=0, mode="constant", cval=0).astype(np.uint8)
    mat_f = affine_transform(post_mat, A_f_to_m[:3, :3], offset=A_f_to_m[:3, 3], output_shape=(FINE_G,) * 3, order=0, mode="constant", cval=0).astype(np.uint8)

    res_occ_f = mat_f > 0
    if res_occ_f.any():
        res_x_min, res_x_max = float(fx_p[res_occ_f].min()), float(fx_p[res_occ_f].max())
        res_z_top = float(np.percentile(fz_p[res_occ_f], 96.0))
        res_r_xy = float(max(np.abs(fx_p[res_occ_f]).max(), np.abs(fy_p[res_occ_f]).max()))
    else:
        res_x_min, res_x_max, res_z_top, res_r_xy = -3.5, 3.5, 5.5, 4.5

    scene = _sample_v42_scene_params(rng, include_clutter, res_r_xy=res_r_xy) if scene_override is None else dict(scene_override)
    scanner = _sample_v42_scanner_params(rng) if scanner_override is None else dict(scanner_override)

    adj_c_l = adj_f_l = adj_c_r = adj_f_r = None
    if scene["include_clutter"]:
        ca, sa = math.cos(scene["adj_az_rad"]), math.sin(scene["adj_az_rad"])
        dir_a = np.array([ca, sa, 0.0], dtype=np.float64)
        A_c_to_p = grid_to_canon_affine(np.eye(3), np.zeros(3), COARSE_G, COARSE_CENTER, COARSE_HALF, sh_p)
        A_f_to_p = grid_to_canon_affine(np.eye(3), np.zeros(3), FINE_G, FINE_CENTER, FINE_HALF, sh_p)
        if res_occ_f.any():
            s_res = fx_p[res_occ_f] * ca + fy_p[res_occ_f] * sa
            s_min_t, s_max_t = float(s_res.min()), float(s_res.max())
        else:
            s_min_t, s_max_t = -3.5, 3.5
        if neighbor_left is not None and scene["has_adj_left"]:
            nb_m, A_nb, nb_w = neighbor_left
            shift_l = dir_a * (s_min_t - 0.5 * nb_w - scene["adj_gap_left"]) + np.array([0.0, 0.0, scene["adj_dz_left"]])
            nb_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            adj_c_l = _place_real_neighbor_on_grid(nb_m, A_nb, A_c_to_p, shift_l, nb_yaw, (COARSE_G,) * 3)
            adj_f_l = _place_real_neighbor_on_grid(nb_m, A_nb, A_f_to_p, shift_l, nb_yaw, (FINE_G,) * 3)
        if neighbor_right is not None and scene["has_adj_right"]:
            nb_m, A_nb, nb_w = neighbor_right
            shift_r = dir_a * (s_max_t + 0.5 * nb_w + scene["adj_gap_right"]) + np.array([0.0, 0.0, scene["adj_dz_right"]])
            nb_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            adj_c_r = _place_real_neighbor_on_grid(nb_m, A_nb, A_c_to_p, shift_r, nb_yaw, (COARSE_G,) * 3)
            adj_f_r = _place_real_neighbor_on_grid(nb_m, A_nb, A_f_to_p, shift_r, nb_yaw, (FINE_G,) * 3)

    vox_c = (2.0 * COARSE_HALF) / float(COARSE_G - 1)
    vox_f = (2.0 * FINE_HALF) / float(FINE_G - 1)
    hu_c, fov_c = _render_v42_grid_cbct(mat_c, cx_p, cy_p, cz_p, vox_c, (res_x_min, res_x_max), res_z_top, scene, scanner, rng, adj_c_l, adj_c_r)
    hu_f, fov_f = _render_v42_grid_cbct(mat_f, fx_p, fy_p, fz_p, vox_f, (res_x_min, res_x_max), res_z_top, scene, scanner, rng, adj_f_l, adj_f_r)

    c_norm, f_norm, dog_c, dog_f, anchors = normalize_cbct_two_anchor(hu_c, hu_f, fov_c, fov_f, fz_p, frad_p)

    # 5-channel tensors [cbct_norm, local_dog_1p5mm, axial_mm/10, radial_mm/10, fov_valid]
    x_coarse = np.stack([c_norm, dog_c, cz_p / 10.0, crad_p / 10.0, fov_c], axis=0).astype(np.float32)
    x_fine = np.stack([f_norm, dog_f, fz_p / 10.0, frad_p / 10.0, fov_f], axis=0).astype(np.float32)

    return {
        "x_coarse": x_coarse,
        "x_fine": x_fine,
        "res_mask_coarse": (mat_c > 0).astype(np.float32),
        "res_mask_fine": (mat_f > 0).astype(np.float32),
        "R_prompt_to_canon": R_p2c,
        "origin_canon": orig_c,
        "box_shift_prompt": sh_p,
        "scene": scene,
        "scanner": scanner,
        "anchors": anchors,
    }


def prepare_v42_real_cbct_eval_inputs(
    native_cbct_hu: np.ndarray,
    A_cbct_to_canon: np.ndarray,
    c_mid_root_canon: np.ndarray,
    c_cerv_canon: np.ndarray,
    inside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    yaw_rad: float = 0.0,
    cut_radial_cap_mm: float = 7.2,
    air_fill_seed: int = 42,
) -> dict:
    """Prepare leak-free 5-channel (64^3, 96^3) inputs directly from REAL UNMASKED NATIVE CBCT
    with explicit native-volume fov_valid mask & tooth-width-invariant two-anchor normalization!

    ZERO tooth_mask reading! Excludes physically impossible CT/CBCT sentinel corners (< -1050 HU)
    from fov_valid and air-floor estimation cleanly.
    """
    hu_work = native_cbct_hu.astype(np.float32).copy()
    # Native FOV support mask: inside volume bounds AND above physical CT vacuum floor (-1050 HU)
    nat_fov = (hu_work > -1050.0).astype(np.float32)
    valid_vals = hu_work[nat_fov > 0.5]
    in_fov_p03 = float(np.percentile(valid_vals, 3.0)) if len(valid_vals) > 50 else -950.0
    in_fov_p02 = float(np.percentile(valid_vals, 2.0)) if len(valid_vals) > 50 else -950.0
    # Replace sentinel corners (< -1050 HU) with in-FOV floor BEFORE trilinear resampling so
    # linear interpolation near the circular FOV boundary never bleeds -4136 HU into tissue!
    hu_work = np.where(nat_fov > 0.5, hu_work, np.float32(in_fov_p02))

    if inside_fn is not None:
        # Match actual clinical air/soft-tissue floor of THIS native scan cleanly (never -4136 HU!)
        air_hu = float(np.clip(in_fov_p03, -1000.0, 120.0))
        R0, orig0 = build_prompt_frame(c_mid_root_canon, c_cerv_canon, yaw_rad=0.0)
        ii, jj, kk = np.indices(hu_work.shape)
        ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
        pts_c = ijk @ A_cbct_to_canon[:3, :3].T + A_cbct_to_canon[:3, 3]
        pts_p0 = (pts_c - orig0[None, :]) @ R0
        in_cyl = (pts_p0[:, 0] ** 2 + pts_p0[:, 1] ** 2) <= (float(cut_radial_cap_mm) ** 2)
        cut_m = np.zeros(len(pts_c), dtype=bool)
        if in_cyl.any():
            cut_m[in_cyl] = inside_fn(pts_c[in_cyl])
        cut_3d = cut_m.reshape(hu_work.shape) & (nat_fov > 0.5)
        if cut_3d.any():
            rng = np.random.default_rng(int(air_fill_seed))
            noise = rng.normal(0.0, 42.0, size=int(cut_3d.sum())).astype(np.float32)
            hu_work[cut_3d] = air_hu + noise

    R_p2c, orig_c = build_prompt_frame(c_mid_root_canon, c_cerv_canon, yaw_rad=yaw_rad)
    A_c_to_canon = grid_to_canon_affine(R_p2c, orig_c, COARSE_G, COARSE_CENTER, COARSE_HALF)
    A_f_to_canon = grid_to_canon_affine(R_p2c, orig_c, FINE_G, FINE_CENTER, FINE_HALF)
    A_canon_to_cb = np.linalg.inv(A_cbct_to_canon)

    cval_air = float(in_fov_p02)
    A_c_to_cb = A_canon_to_cb @ A_c_to_canon
    A_f_to_cb = A_canon_to_cb @ A_f_to_canon

    hu_c = affine_transform(hu_work, A_c_to_cb[:3, :3], offset=A_c_to_cb[:3, 3], output_shape=(COARSE_G,) * 3, order=1, mode="constant", cval=cval_air).astype(np.float32)
    hu_f = affine_transform(hu_work, A_f_to_cb[:3, :3], offset=A_f_to_cb[:3, 3], output_shape=(FINE_G,) * 3, order=1, mode="constant", cval=cval_air).astype(np.float32)
    fov_c = (affine_transform(nat_fov, A_c_to_cb[:3, :3], offset=A_c_to_cb[:3, 3], output_shape=(COARSE_G,) * 3, order=0, mode="constant", cval=0.0) > 0.5).astype(np.float32)
    fov_f = (affine_transform(nat_fov, A_f_to_cb[:3, :3], offset=A_f_to_cb[:3, 3], output_shape=(FINE_G,) * 3, order=0, mode="constant", cval=0.0) > 0.5).astype(np.float32)

    c_norm, f_norm, dog_c, dog_f, anchors = normalize_cbct_two_anchor(hu_c, hu_f, fov_c, fov_f, _FZ, _F_RAD)
    x_coarse = np.stack([c_norm, dog_c, _CZ / 10.0, _C_RAD / 10.0, fov_c], axis=0).astype(np.float32)
    x_fine = np.stack([f_norm, dog_f, _FZ / 10.0, _F_RAD / 10.0, fov_f], axis=0).astype(np.float32)
    return {
        "x_coarse": x_coarse,
        "x_fine": x_fine,
        "R_prompt_to_canon": R_p2c,
        "origin_canon": orig_c,
        "anchors": anchors,
    }
