#!/usr/bin/env python3
"""v4.2 Direct-CBCT Unified 6-Metric Pure-Objective Evaluator across ALL 3 Cohorts + Gate 3 Diagnostics.

Uses the EXACT SAME deterministic blind cuts (_det_seed("{cid}_{lv}_cut_v4"), "{cid}_{lv}_fig_v4")
and verified Gate 1 scoring library as v4.1 for 100% paired tooth-for-tooth comparison against v4.1!
Uses v4.2 5-channel physics inputs (two-anchor norm + 1.5 mm DoG + fov_valid) and DualScaleDirectImplicitNetV2.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import List, Optional
import zlib

import numpy as np
from scipy.ndimage import binary_erosion, label as cc_label
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch

THIS_DIR = Path(__file__).resolve().parent
for cand in (
    THIS_DIR.parent / "v4_gate1",
    THIS_DIR,
):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.append(str(cand))

from microcrown.geometry import ToothMesh, build_tooth_mesh, extract_true_removed_patch_and_seam
from microcrown.defects import sample_blind_defect
from microcrown.metrics import (
    detect_named_landmarks_complete,
    evaluate_all_6_metrics,
    extract_frozen_reference_sections,
)
from microcrown.models import FoldPCASSMBaseline, ResidualToothSegUNet
from microcrown.models import DualScaleDirectImplicitNetV2
from microcrown.physics_sim import (
    FINE_CENTER,
    FINE_HALF,
    apply_cut_post_mat,
    estimate_stroke_from_post_mat,
    prepare_v42_real_cbct_eval_inputs,
    sample_fast_blind_cut_fn,
    synthesize_v42_postcut_pair,
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _extract_prompted_mesh_from_sdf(
    sdf_grid: np.ndarray,
    box_center_prompt: np.ndarray,
    half_mm: float,
    R_p2c: np.ndarray,
    orig_c: np.ndarray,
) -> Optional[ToothMesh]:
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
            max(0, idx_cerv[0] - 3):min(G, idx_cerv[0] + 4),
            max(0, idx_cerv[1] - 3):min(G, idx_cerv[1] + 4),
            max(0, idx_cerv[2] - 3):min(G, idx_cerv[2] + 4),
        ]
        hits = patch[patch > 0]
        if len(hits) > 0:
            keep_id = int(np.bincount(hits).argmax())
        else:
            best_id, best_d = 1, 1e9
            for cid_cc in range(1, n_cc + 1):
                m_cc = (lbl == cid_cc)
                if int(m_cc.sum()) < 80:
                    continue
                ijk = np.argwhere(m_cc)
                c_p = (box_center_prompt - half_mm) + ijk.mean(axis=0) * step
                d_ax = float(np.linalg.norm(c_p - np.array([0.0, 0.0, 1.5])))
                if d_ax < best_d:
                    best_d = d_ax
                    best_id = cid_cc
            keep_id = best_id
        sdf_clean = np.where(lbl == keep_id, sdf_grid, np.maximum(sdf_grid, 0.25))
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
        v_canon = v_prompt @ R_p2c.T + orig_c[None, :]
        return build_tooth_mesh(v_canon, faces)
    except Exception:
        return None


@torch.no_grad()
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

    if arm == "arm1_ssm":
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            prob_f = torch.sigmoid(models["seg_f"](xf))[0, 0].cpu().numpy()
        mask_f = prob_f >= 0.5
        if int(mask_f.sum()) < 80:
            return np.ones((96, 96, 96), dtype=np.float32) * 5.0
        lbl, n_cc = cc_label(mask_f)
        if n_cc > 1:
            idx0 = np.round((np.array([0.0, 0.0, 0.0]) - (FINE_CENTER - FINE_HALF)) / (2.0 * FINE_HALF / 95.0)).astype(int)
            idx0 = np.clip(idx0, 0, 95)
            patch = lbl[max(0, idx0[0] - 4):min(96, idx0[0] + 5), max(0, idx0[1] - 4):min(96, idx0[1] + 5), max(0, idx0[2] - 4):min(96, idx0[2] + 5)]
            hits = patch[patch > 0]
            if len(hits) > 0:
                mask_f = (lbl == int(np.bincount(hits).argmax()))
        surf = mask_f & (~binary_erosion(mask_f))
        ijk = np.argwhere(surf)
        if len(ijk) < 30:
            return np.ones((96, 96, 96), dtype=np.float32) * 5.0
        step_f = (2.0 * FINE_HALF) / 95.0
        pts_p = (FINE_CENTER - FINE_HALF)[None, :] + ijk.astype(np.float32) * step_f
        with torch.enable_grad():
            sdf_96, _ = models["ssm"].fit_residual_points(pts_p, tooth_class_id, device)
        return sdf_96

    if arm == "arm2_seg_complete":
        # Replace BOTH ch0 & ch1 strictly with binary mask + zeros -> ZERO CBCT grayscale/DoG!
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            pc = (torch.sigmoid(models["seg_c"](xc)) >= 0.5).to(xc.dtype)
            pf = (torch.sigmoid(models["seg_f"](xf)) >= 0.5).to(xf.dtype)
        xc = torch.cat([pc, torch.zeros_like(pc), xc[:, 2:]], dim=1)
        xf = torch.cat([pf, torch.zeros_like(pf), xf[:, 2:]], dim=1)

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


def load_arm_models(arm: str, ckpt_path: str, seg_ckpt: str, device: torch.device) -> dict:
    models = {}
    if arm in ("arm1_ssm", "arm2_seg_complete"):
        assert seg_ckpt and Path(seg_ckpt).exists(), f"{arm} requires --seg_ckpt"
        sc = torch.load(seg_ckpt, map_location=device, weights_only=False)
        seg_c = ResidualToothSegUNet(in_channels=5).to(device).eval()
        seg_f = ResidualToothSegUNet(in_channels=5).to(device).eval()
        seg_c.load_state_dict(sc["seg_coarse"])
        seg_f.load_state_dict(sc["seg_fine"])
        models["seg_c"] = seg_c
        models["seg_f"] = seg_f

    if arm == "arm1_ssm":
        models["ssm"] = FoldPCASSMBaseline.load(ckpt_path)
    else:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        net = DualScaleDirectImplicitNetV2(in_channels=5, hidden_mlp=int(ck.get("hidden_mlp", 320))).to(device).eval()
        net.load_state_dict(ck["model"])
        models["net"] = net
    return models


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


def eval_microct_cohort(args, case_ids: List[str], levels: List[str], use_real_cbct: bool, models: dict, device: torch.device) -> List[dict]:
    data_dir = Path(args.data_dir)
    if args.max_cases > 0:
        case_ids = case_ids[: args.max_cases]
    rows = []
    t0 = time.time()

    nb_pool = []
    if not use_real_cbct and args.split_json:
        sp = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        tr_ids = sorted([c for c, f in sp["case_to_fold"].items() if int(f) != int(args.fold)])[:24]
        for tid in tr_ids:
            td = np.load(data_dir / "npz" / f"{tid}.npz", allow_pickle=True)
            nb_pool.append((td["mat_vol_016"].astype(np.uint8), td["A_mat_to_canon"].astype(np.float64), float(np.mean(td["w_xy_mm"]))))

    for i_c, cid in enumerate(case_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]
        is_natural_caries = (cid in exclude_ids)

        if is_natural_caries:
            inp = prepare_v42_real_cbct_eval_inputs(
                cd["native_cbct_hu"], cd["A_cbct_to_canon"], cd["c_mid_root_canon"], cd["c_cerv_canon"], inside_fn=None, yaw_rad=0.0
            )
            sdf_g = predict_sdf_grid_for_arm(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            c_mask = gt_mesh.face_centroids[:, 2] >= 0.0
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1")
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, c_mask, tcls, ref_sec, coverage_ok=(pred_mesh is not None))
            rows.append({
                "cohort": args.cohort,
                "arm": args.arm,
                "fold": args.fold,
                "case_id": cid,
                "donor_id": cd["donor_id"],
                "center": cd["center"],
                "tooth_class": tcls,
                "level": "natural_caries",
                "rho_v": 0.0,
                "coverage_ok": m["coverage_ok"],
                "missing_asd_mm": m["missing_asd_mm"],
                "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")),
                "landmark_f1": m["landmark_f1"],
                "landmark_3d_err_mm": m["landmark_3d_err_mm"],
                "homologous_section_err_mm": m["homologous_section_err_mm"],
                "n_ref_missing_lm": m["n_ref_missing_lm"],
                "n_valid_section_cols": m["n_valid_section_cols"],
                "far_artifact_face_count": m["far_artifact_face_count"],
            })
            continue

        for lv in levels:
            rng_cut = np.random.default_rng(_det_seed(f"{cid}_{lv}_cut_v4"))
            spec = sample_blind_defect(cd, lv, rng_cut)
            patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn, seam_band_mm=0.30)
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, lv)

            rng_scene = np.random.default_rng(_det_seed(f"{cid}_{lv}_scene_v4"))
            yaw = float(rng_scene.uniform(0.0, 2.0 * math.pi))

            if use_real_cbct:
                inp = prepare_v42_real_cbct_eval_inputs(
                    cd["native_cbct_hu"],
                    cd["A_cbct_to_canon"],
                    cd["c_mid_root_canon"],
                    cd["c_cerv_canon"],
                    inside_fn=spec.inside_fn,
                    yaw_rad=yaw,
                    air_fill_seed=_det_seed(f"{cid}_{lv}_air_v4"),
                )
            else:
                post_mat = apply_cut_post_mat(cd["mat_vol"], cd["mat_vox_to_canon"], spec.inside_fn)
                c_mid, c_cerv = estimate_stroke_from_post_mat(post_mat, cd["mat_vox_to_canon"], rng=None, jitter_mm=0.0)
                nb_l = nb_pool[int(rng_scene.integers(0, len(nb_pool)))] if nb_pool else None
                nb_r = nb_pool[int(rng_scene.integers(0, len(nb_pool)))] if nb_pool else None
                inp = synthesize_v42_postcut_pair(
                    post_mat,
                    cd["mat_vox_to_canon"],
                    c_mid,
                    c_cerv,
                    yaw_rad=yaw,
                    rng=rng_scene,
                    include_clutter=True,
                    neighbor_left=nb_l,
                    neighbor_right=nb_r,
                )

            sdf_g = predict_sdf_grid_for_arm(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, patch["d_face_mask"], tcls, ref_sec, coverage_ok=(pred_mesh is not None))

            rows.append({
                "cohort": args.cohort,
                "arm": args.arm,
                "fold": args.fold,
                "case_id": cid,
                "donor_id": cd["donor_id"],
                "center": cd["center"],
                "tooth_class": tcls,
                "level": lv,
                "rho_v": round(spec.rho_v, 4),
                "coverage_ok": m["coverage_ok"],
                "missing_asd_mm": m["missing_asd_mm"],
                "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")),
                "landmark_f1": m["landmark_f1"],
                "landmark_3d_err_mm": m["landmark_3d_err_mm"],
                "homologous_section_err_mm": m["homologous_section_err_mm"],
                "n_ref_missing_lm": m["n_ref_missing_lm"],
                "n_valid_section_cols": m["n_valid_section_cols"],
                "far_artifact_face_count": m["far_artifact_face_count"],
            })

        if i_c % 10 == 0 or i_c == len(case_ids):
            asds = [r["missing_asd_mm"] for r in rows if np.isfinite(r["missing_asd_mm"])]
            f1s = [r["landmark_f1"] for r in rows if np.isfinite(r["landmark_f1"])]
            secs = [r["homologous_section_err_mm"] for r in rows if np.isfinite(r["homologous_section_err_mm"])]
            cov = float(np.mean([r["coverage_ok"] for r in rows])) * 100.0
            print(
                f"  [v42 {args.cohort} {args.arm} {i_c:2d}/{len(case_ids)}] Cov={cov:.1f}% "
                f"MedASD={np.median(asds):.3f}mm MedF1={np.median(f1s):.3f} MedSec={np.median(secs):.3f}mm ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def eval_figshare_unmasked(args, models: dict, device: torch.device) -> List[dict]:
    fig_dir = Path(args.fig_dir)
    npz_files = sorted((fig_dir / "npz").glob("*.npz"))
    if args.max_fig > 0:
        npz_files = npz_files[: args.max_fig]
    print(f"[v42 figshare_unmasked {args.arm}] total teeth={len(npz_files)}", flush=True)

    rows = []
    t0 = time.time()
    for i_c, p in enumerate(npz_files, 1):
        d = np.load(p, allow_pickle=True)
        cid = str(d["case_id"])
        pid = str(d["patient_id"])
        tcls = str(d["tooth_class"])
        cls_id = int(d["tooth_class_id"])
        ios_pts = d["ios_crown_pts"].astype(np.float64)
        h_crown = float(d["h_crown_mm"])
        w_xy = d["w_xy_mm"].astype(np.float64)

        for lv in ("T2b", "T3"):
            rng_c = np.random.default_rng(_det_seed(f"{cid}_{lv}_fig_v4"))
            _, inside_fn = sample_fast_blind_cut_fn(cls_id, h_crown, w_xy, rng_c, level=lv)
            in_d_ios = inside_fn(ios_pts)
            if int(in_d_ios.sum()) < 80 or int((~in_d_ios).sum()) < 80:
                continue

            yaw = float(rng_c.uniform(0.0, 2.0 * math.pi))
            inp = prepare_v42_real_cbct_eval_inputs(
                d["native_cbct_hu"],
                d["A_cbct_to_canon"],
                d["c_mid_root_canon"],
                d["c_cerv_canon"],
                inside_fn=inside_fn,
                yaw_rad=yaw,
                cut_radial_cap_mm=6.6,
                air_fill_seed=_det_seed(f"{cid}_{lv}_figair"),
            )
            sdf_g = predict_sdf_grid_for_arm(args.arm, inp["x_coarse"], inp["x_fine"], cls_id, models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])

            if pred_mesh is None or len(pred_mesh.verts) < 100:
                rows.append({
                    "cohort": "figshare_unmasked",
                    "arm": args.arm,
                    "fold": args.fold,
                    "case_id": cid,
                    "donor_id": pid,
                    "center": "figshare",
                    "tooth_class": tcls,
                    "level": lv,
                    "coverage_ok": 0.0,
                    "ios_missing_asd_mm": float("nan"),
                    "ios_bidir_missing_asd_mm": float("nan"),
                    "ios_intact_asd_mm": float("nan"),
                    "pred_crown_span_mm": float("nan"),
                })
                continue

            pred_crown_v = pred_mesh.verts[pred_mesh.verts[:, 2] >= -0.5]
            if len(pred_crown_v) < 50:
                pred_crown_v = pred_mesh.verts
            tree_p = cKDTree(pred_crown_v)
            d_ios_to_p, _ = tree_p.query(ios_pts[in_d_ios])
            ios_miss_i2p = float(np.mean(d_ios_to_p))
            d_intact_i2p, _ = tree_p.query(ios_pts[~in_d_ios])
            ios_intact = float(np.mean(d_intact_i2p))

            z_supra_lo = float(np.percentile(ios_pts[:, 2], 5.0))
            pred_supra = pred_crown_v[pred_crown_v[:, 2] >= z_supra_lo]
            if len(pred_supra) < 30:
                pred_supra = pred_crown_v
            tree_ios_all = cKDTree(ios_pts)
            d_p_to_all, idx_nn = tree_ios_all.query(pred_supra)
            in_d_pred = in_d_ios[idx_nn] | (d_p_to_all > 0.65)
            if in_d_pred.any():
                d_p_to_d, _ = cKDTree(ios_pts[in_d_ios]).query(pred_supra[in_d_pred])
                p2i = float(np.mean(d_p_to_d))
            else:
                p2i = ios_miss_i2p
            bidir_asd = 0.5 * (ios_miss_i2p + p2i)
            span_xy = float(max(np.ptp(pred_crown_v[:, 0]), np.ptp(pred_crown_v[:, 1])))

            rows.append({
                "cohort": "figshare_unmasked",
                "arm": args.arm,
                "fold": args.fold,
                "case_id": cid,
                "donor_id": pid,
                "center": "figshare",
                "tooth_class": tcls,
                "level": lv,
                "coverage_ok": 1.0,
                "ios_missing_asd_mm": ios_miss_i2p,
                "ios_bidir_missing_asd_mm": bidir_asd,
                "ios_intact_asd_mm": ios_intact,
                "pred_crown_span_mm": span_xy,
            })

        if i_c % 50 == 0 or i_c == len(npz_files):
            ok_b = [r["ios_bidir_missing_asd_mm"] for r in rows if np.isfinite(r["ios_bidir_missing_asd_mm"])]
            ok_i = [r["ios_missing_asd_mm"] for r in rows if np.isfinite(r["ios_missing_asd_mm"])]
            cov = float(np.mean([r["coverage_ok"] for r in rows])) * 100.0
            print(
                f"  [v42 figshare {args.arm} {i_c:3d}/{len(npz_files)}] Cov={cov:.1f}% "
                f"MedBidirASD={np.median(ok_b):.3f}mm MedI2P={np.median(ok_i):.3f}mm ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def run_gate3_diagnostics(args, val_ids: List[str], models: dict, device: torch.device) -> dict:
    data_dir = Path(args.data_dir)
    by_c = {0: [], 1: [], 2: []}
    for cid in val_ids:
        d = np.load(data_dir / "npz" / f"{cid}.npz", allow_pickle=True)
        c = int(d["tooth_class_id"])
        if len(by_c[c]) < 4:
            by_c[c].append(cid)
    diag_ids = by_c[0] + by_c[1] + by_c[2]
    if args.max_cases > 0:
        diag_ids = diag_ids[: args.max_cases]

    rot_drifts, cf_drifts, cf_abs_errs, cf_miss_rates = [], [], [], []
    antiswap_ok = 0
    antiswap_total = 0

    for idx_d, cid in enumerate(diag_ids):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]
        spec = sample_blind_defect(cd, "T2b", np.random.default_rng(_det_seed(f"{cid}_diag_cut")))
        post_mat = apply_cut_post_mat(cd["mat_vol"], cd["mat_vox_to_canon"], spec.inside_fn)
        c_mid, c_cerv = estimate_stroke_from_post_mat(post_mat, cd["mat_vox_to_canon"])
        patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn)
        ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T2b")

        lms_rot = []
        for ang_deg in (0.0, 90.0, 180.0, 270.0):
            inp = synthesize_v42_postcut_pair(
                post_mat, cd["mat_vox_to_canon"], c_mid, c_cerv, yaw_rad=math.radians(ang_deg),
                rng=np.random.default_rng(1000 + idx_d), include_clutter=True,
            )
            sdf_g = predict_sdf_grid_for_arm(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], models, device, 128, args.amp)
            pm = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            if pm is not None:
                lm_dict = detect_named_landmarks_complete(pm, tcls)
                pts_all = np.vstack([v for v in lm_dict.values() if len(v) > 0]) if any(len(v) > 0 for v in lm_dict.values()) else np.zeros((0, 3))
                lms_rot.append(pts_all)
        if len(lms_rot) >= 2 and len(lms_rot[0]) > 0:
            base_lm = lms_rot[0]
            for other in lms_rot[1:]:
                if len(other) > 0:
                    d_nn, _ = cKDTree(other).query(base_lm)
                    rot_drifts.append(float(np.median(d_nn)))

        pms_cf = []
        for sc_seed in (2000 + idx_d, 3000 + idx_d):
            inp = synthesize_v42_postcut_pair(
                post_mat, cd["mat_vox_to_canon"], c_mid, c_cerv, yaw_rad=0.4,
                rng=np.random.default_rng(sc_seed), include_clutter=True,
            )
            sdf_g = predict_sdf_grid_for_arm(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], models, device, 128, args.amp)
            pm = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            pms_cf.append(pm)
            m = evaluate_all_6_metrics(gt_mesh, pm, patch["d_face_mask"], tcls, ref_sec, coverage_ok=(pm is not None))
            if np.isfinite(m["landmark_3d_err_mm"]):
                cf_abs_errs.append(m["landmark_3d_err_mm"])
            if m["n_ref_missing_lm"] > 0:
                cf_miss_rates.append(1.0 - float(m["n_matched_lm"]) / float(m["n_ref_missing_lm"]))
        if pms_cf[0] is not None and pms_cf[1] is not None:
            l0 = detect_named_landmarks_complete(pms_cf[0], tcls)
            l1 = detect_named_landmarks_complete(pms_cf[1], tcls)
            p0 = np.vstack([v for v in l0.values() if len(v) > 0]) if any(len(v) > 0 for v in l0.values()) else np.zeros((0, 3))
            p1 = np.vstack([v for v in l1.values() if len(v) > 0]) if any(len(v) > 0 for v in l1.values()) else np.zeros((0, 3))
            if len(p0) > 0 and len(p1) > 0:
                d_nn, _ = cKDTree(p1).query(p0)
                cf_drifts.append(float(np.median(d_nn)))

        nb_cd = _load_gt_case_dict(data_dir / "npz" / f"{diag_ids[(idx_d + 1) % len(diag_ids)]}.npz")
        nb_tuple = (nb_cd["mat_vol"], nb_cd["mat_vox_to_canon"], float(np.mean(nb_cd["w_xy_mm"])))
        inp_sw = synthesize_v42_postcut_pair(
            post_mat, cd["mat_vox_to_canon"], c_mid, c_cerv, yaw_rad=0.0,
            rng=np.random.default_rng(4000 + idx_d), include_clutter=True,
            box_shift_prompt=np.array([2.2, 0.0, 0.0]),
            neighbor_right=nb_tuple,
            scene_override={
                "include_clutter": True, "z_crest": -1.5, "crest_sx": 0.0, "crest_sy": 0.0,
                "pdl_mm": 0.28, "lamina_mm": 0.45,
                "soft_mode": 1, "soft_az": 1.57, "soft_side_offset": 1.5,
                "has_tight_fov": False, "fov_hx": 12.0, "fov_hy": 12.0, "fov_az": 0.0, "fov_tilt": 0.0, "fov_z_lo": -15.0, "fov_z_hi": 15.0,
                "has_adj_left": False, "has_adj_right": True, "adj_gap_left": 0.0, "adj_gap_right": 0.0,
                "adj_dz_left": 0.0, "adj_dz_right": 0.0, "adj_az_rad": 0.0,
                "has_opposing": True, "opp_clear_mm": 1.6, "opp_shift_xy": np.array([0.0, 0.0]), "trab_seed": 77 + idx_d,
            },
        )
        sdf_sw = predict_sdf_grid_for_arm(
            args.arm, inp_sw["x_coarse"], inp_sw["x_fine"], cd["tooth_class_id"], models, device, 128, args.amp,
            box_shift_prompt=np.array([2.2, 0.0, 0.0]),
        )
        pm_sw = _extract_prompted_mesh_from_sdf(sdf_sw, FINE_CENTER + np.array([2.2, 0.0, 0.0]), FINE_HALF, inp_sw["R_prompt_to_canon"], inp_sw["origin_canon"])
        antiswap_total += 1
        if pm_sw is not None:
            c_pred = pm_sw.verts[pm_sw.verts[:, 2] >= 0.0].mean(axis=0) if (pm_sw.verts[:, 2] >= 0.0).any() else pm_sw.verts.mean(axis=0)
            c_gt = gt_mesh.verts[gt_mesh.verts[:, 2] >= 0.0].mean(axis=0)
            if float(np.linalg.norm(c_pred[:2] - c_gt[:2])) <= 2.0 and float(np.ptp(pm_sw.verts[:, 0])) <= float(np.ptp(gt_mesh.verts[:, 0])) + 3.5:
                antiswap_ok += 1

    res = {
        "version": "v4.2",
        "arm": args.arm,
        "fold": args.fold,
        "n_teeth": len(diag_ids),
        "rotation_90deg_median_lm_drift_mm": round(float(np.median(rot_drifts)), 4) if rot_drifts else None,
        "cf_bone_swap_median_lm_drift_mm": round(float(np.median(cf_drifts)), 4) if cf_drifts else None,
        "cf_bone_swap_median_abs_lm_err_mm": round(float(np.median(cf_abs_errs)), 4) if cf_abs_errs else None,
        "cf_bone_swap_mean_lm_miss_rate": round(float(np.mean(cf_miss_rates)), 4) if cf_miss_rates else None,
        "antiswap_0mm_pass_rate": round(float(antiswap_ok) / max(antiswap_total, 1), 4),
        "antiswap_0mm_pass_count": f"{antiswap_ok}/{antiswap_total}",
    }
    print(f"[V42_GATE3_DIAGNOSTICS] {json.dumps(res)}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["internal_val", "external80_invivo", "figshare_unmasked", "diagnostics"])
    ap.add_argument("--arm", required=True, choices=["arm1_ssm", "arm2_seg_complete", "arm3_direct_cbct020", "arm4_direct_uct20"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seg_ckpt", default="")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_json", default="")
    ap.add_argument("--fig_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--exclude_ids", default="", help="Comma-separated case IDs treated as non-intact/natural-defect cases")
    ap.add_argument("--max_fig", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_arm_models(args.arm, args.ckpt, args.seg_ckpt, device)

    if args.cohort == "diagnostics":
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        val_ids = sorted([c for c, f in split["case_to_fold"].items() if int(f) == int(args.fold)])
        res = run_gate3_diagnostics(args, val_ids, models, device)
        (out_dir / f"diagnostics_{args.arm}_f{args.fold}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    if args.cohort == "internal_val":
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        val_ids = sorted([c for c, f in split["case_to_fold"].items() if int(f) == int(args.fold)])
        rows = eval_microct_cohort(args, val_ids, ["T1", "T2a", "T2b", "T3", "OOD_blob"], use_real_cbct=False, models=models, device=device)
    elif args.cohort == "external80_invivo":
        manifest_csv = Path(args.data_dir) / "manifest_v4_328.csv"
        ext_ids = []
        with manifest_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["cohort"] == "multicenter_in_vivo" and r["status"] in ("ok", "cached"):
                    ext_ids.append(r["case_id"])
        ext_ids = sorted(ext_ids)
        rows = eval_microct_cohort(args, ext_ids, ["T1", "T2a", "T2b", "T3"], use_real_cbct=True, models=models, device=device)
    else:
        rows = eval_figshare_unmasked(args, models, device)

    csv_out = out_dir / f"{args.cohort}_{args.arm}_f{args.fold}.csv"
    if rows:
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[DONE v42 {args.cohort} {args.arm} f{args.fold}] rows={len(rows)} -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
