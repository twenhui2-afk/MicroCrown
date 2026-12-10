#!/usr/bin/env python3
"""Five-Fold Continuous SDF Ensemble Evaluator on External Clinical Cohorts.

Evaluates the exact 5-fold SDF average S_ens(x) = (1/5) sum_{f=0..4} S_f(x) across
PCA-SSM, Seg-First, Direct CBCT-Sup and MicroCrown on:
  1. external80_invivo (79 multicenter in vivo teeth x 4 clinical defects)
  2. figshare_unmasked (474 unsegmented full-arch clinical CBCT-IOS teeth / 97 patients)
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time
from typing import List

import numpy as np
from scipy.spatial import cKDTree
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from microcrown.defects import sample_blind_defect
from microcrown.geometry import extract_true_removed_patch_and_seam
from microcrown.metrics import evaluate_all_6_metrics, extract_frozen_reference_sections
from eval_cohorts import (
    _det_seed,
    _extract_prompted_mesh_from_sdf,
    _load_gt_case_dict,
    load_arm_models,
    predict_sdf_grid_for_arm,
)
from microcrown.physics_sim import (
    FINE_CENTER,
    FINE_HALF,
    prepare_v42_real_cbct_eval_inputs,
    sample_fast_blind_cut_fn,
)


def load_5fold_models(runs_root: Path, arm: str, device: torch.device) -> List[dict]:
    fold_models = []
    for f in range(5):
        rdir = runs_root / f"v42_fold{f}"
        seg_ckpt = str(rdir / f"ckpt_seg_residual_fold{f}.pt")
        ckpt = str(rdir / (f"ssm_fold{f}.npz" if arm == "arm1_ssm" else f"ckpt_{arm}_fold{f}.pt"))
        assert Path(ckpt).exists(), f"Missing fold {f} ckpt: {ckpt}"
        fold_models.append(load_arm_models(arm, ckpt, seg_ckpt, device))
    print(f"[ENS5] Loaded all 5 fold models for {arm} from {runs_root}", flush=True)
    return fold_models


def predict_sdf_ens5(
    arm: str,
    x_coarse: np.ndarray,
    x_fine: np.ndarray,
    tooth_class_id: int,
    fold_models: List[dict],
    device: torch.device,
    eval_grid_g: int = 160,
    amp: bool = True,
) -> np.ndarray:
    sdf_sum = None
    for fm in fold_models:
        s_f = predict_sdf_grid_for_arm(arm, x_coarse, x_fine, tooth_class_id, fm, device, eval_grid_g=eval_grid_g, amp=amp)
        sdf_sum = s_f.astype(np.float32) if sdf_sum is None else (sdf_sum + s_f.astype(np.float32))
    return sdf_sum / float(len(fold_models))


def eval_external80_ens5(args, fold_models: List[dict], device: torch.device) -> List[dict]:
    data_dir = Path(args.data_dir)
    exclude_ids = {s.strip() for s in getattr(args, "exclude_ids", "").split(",") if s.strip()}
    manifest_csv = data_dir / "manifest_v4_328.csv"
    ext_ids = []
    with manifest_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cohort"] == "multicenter_in_vivo" and r["status"] in ("ok", "cached"):
                ext_ids.append(r["case_id"])
    ext_ids = sorted(ext_ids)

    rows = []
    t0 = time.time()
    for i_c, cid in enumerate(ext_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]

        if cid in exclude_ids:
            inp = prepare_v42_real_cbct_eval_inputs(
                cd["native_cbct_hu"], cd["A_cbct_to_canon"], cd["c_mid_root_canon"], cd["c_cerv_canon"], inside_fn=None, yaw_rad=0.0
            )
            sdf_g = predict_sdf_ens5(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], fold_models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            c_mask = gt_mesh.face_centroids[:, 2] >= 0.0
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1")
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, c_mask, tcls, ref_sec, coverage_ok=(pred_mesh is not None))
            rows.append({
                "cohort": "external80_invivo", "arm": args.arm, "fold": "ens5",
                "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "tooth_class": tcls,
                "level": "natural_caries", "rho_v": 0.0, "coverage_ok": m["coverage_ok"],
                "missing_asd_mm": m["missing_asd_mm"], "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")), "landmark_f1": m["landmark_f1"],
                "landmark_3d_err_mm": m["landmark_3d_err_mm"], "homologous_section_err_mm": m["homologous_section_err_mm"],
                "n_ref_missing_lm": m["n_ref_missing_lm"], "n_valid_section_cols": m["n_valid_section_cols"],
                "far_artifact_face_count": m["far_artifact_face_count"],
            })
            continue

        for lv in ("T1", "T2a", "T2b", "T3"):
            rng_cut = np.random.default_rng(_det_seed(f"{cid}_{lv}_cut_v4"))
            spec = sample_blind_defect(cd, lv, rng_cut)
            patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn, seam_band_mm=0.30)
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, lv)
            rng_scene = np.random.default_rng(_det_seed(f"{cid}_{lv}_scene_v4"))
            yaw = float(rng_scene.uniform(0.0, 2.0 * math.pi))

            inp = prepare_v42_real_cbct_eval_inputs(
                cd["native_cbct_hu"], cd["A_cbct_to_canon"], cd["c_mid_root_canon"], cd["c_cerv_canon"],
                inside_fn=spec.inside_fn, yaw_rad=yaw, air_fill_seed=_det_seed(f"{cid}_{lv}_air_v4"),
            )
            sdf_g = predict_sdf_ens5(args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], fold_models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, patch["d_face_mask"], tcls, ref_sec, coverage_ok=(pred_mesh is not None))
            rows.append({
                "cohort": "external80_invivo", "arm": args.arm, "fold": "ens5",
                "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "tooth_class": tcls,
                "level": lv, "rho_v": round(spec.rho_v, 4), "coverage_ok": m["coverage_ok"],
                "missing_asd_mm": m["missing_asd_mm"], "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")), "landmark_f1": m["landmark_f1"],
                "landmark_3d_err_mm": m["landmark_3d_err_mm"], "homologous_section_err_mm": m["homologous_section_err_mm"],
                "n_ref_missing_lm": m["n_ref_missing_lm"], "n_valid_section_cols": m["n_valid_section_cols"],
                "far_artifact_face_count": m["far_artifact_face_count"],
            })

        if i_c % 10 == 0 or i_c == len(ext_ids):
            asds = [r["missing_asd_mm"] for r in rows if np.isfinite(r["missing_asd_mm"])]
            f1s = [r["landmark_f1"] for r in rows if np.isfinite(r["landmark_f1"])]
            secs = [r["homologous_section_err_mm"] for r in rows if np.isfinite(r["homologous_section_err_mm"])]
            print(f"  [ens5 external80 {args.arm} {i_c:2d}/{len(ext_ids)}] MedASD={np.median(asds):.3f}mm MedF1={np.median(f1s):.3f} MedSec={np.median(secs):.3f}mm ({time.time()-t0:.1f}s)", flush=True)
    return rows


def eval_figshare_ens5(args, fold_models: List[dict], device: torch.device) -> List[dict]:
    fig_dir = Path(args.fig_dir)
    npz_files = sorted((fig_dir / "npz").glob("*.npz"))
    rows = []
    t0 = time.time()
    for i_c, p in enumerate(npz_files, 1):
        d = np.load(p, allow_pickle=True)
        cid, pid, tcls, cls_id = str(d["case_id"]), str(d["patient_id"]), str(d["tooth_class"]), int(d["tooth_class_id"])
        ios_pts = d["ios_crown_pts"].astype(np.float64)
        h_crown, w_xy = float(d["h_crown_mm"]), d["w_xy_mm"].astype(np.float64)

        for lv in ("T2b", "T3"):
            rng_c = np.random.default_rng(_det_seed(f"{cid}_{lv}_fig_v4"))
            _, inside_fn = sample_fast_blind_cut_fn(cls_id, h_crown, w_xy, rng_c, level=lv)
            in_d_ios = inside_fn(ios_pts)
            if int(in_d_ios.sum()) < 80 or int((~in_d_ios).sum()) < 80:
                continue
            yaw = float(rng_c.uniform(0.0, 2.0 * math.pi))
            inp = prepare_v42_real_cbct_eval_inputs(
                d["native_cbct_hu"], d["A_cbct_to_canon"], d["c_mid_root_canon"], d["c_cerv_canon"],
                inside_fn=inside_fn, yaw_rad=yaw, cut_radial_cap_mm=6.6, air_fill_seed=_det_seed(f"{cid}_{lv}_figair"),
            )
            sdf_g = predict_sdf_ens5(args.arm, inp["x_coarse"], inp["x_fine"], cls_id, fold_models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            if pred_mesh is None or len(pred_mesh.verts) < 100:
                rows.append({
                    "cohort": "figshare_unmasked", "arm": args.arm, "fold": "ens5",
                    "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls, "level": lv,
                    "coverage_ok": 0.0, "ios_missing_asd_mm": float("nan"), "ios_bidir_missing_asd_mm": float("nan"),
                    "ios_intact_asd_mm": float("nan"), "pred_crown_span_mm": float("nan"),
                })
                continue
            pred_crown_v = pred_mesh.verts[pred_mesh.verts[:, 2] >= -0.5]
            if len(pred_crown_v) < 50:
                pred_crown_v = pred_mesh.verts
            tree_p = cKDTree(pred_crown_v)
            ios_miss_i2p = float(np.mean(tree_p.query(ios_pts[in_d_ios])[0]))
            ios_intact = float(np.mean(tree_p.query(ios_pts[~in_d_ios])[0]))
            z_supra_lo = float(np.percentile(ios_pts[:, 2], 5.0))
            pred_supra = pred_crown_v[pred_crown_v[:, 2] >= z_supra_lo]
            if len(pred_supra) < 30:
                pred_supra = pred_crown_v
            d_p_to_all, idx_nn = cKDTree(ios_pts).query(pred_supra)
            in_d_pred = in_d_ios[idx_nn] | (d_p_to_all > 0.65)
            p2i = float(np.mean(cKDTree(ios_pts[in_d_ios]).query(pred_supra[in_d_pred])[0])) if in_d_pred.any() else ios_miss_i2p
            bidir_asd = 0.5 * (ios_miss_i2p + p2i)
            span_xy = float(max(np.ptp(pred_crown_v[:, 0]), np.ptp(pred_crown_v[:, 1])))
            rows.append({
                "cohort": "figshare_unmasked", "arm": args.arm, "fold": "ens5",
                "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls, "level": lv,
                "coverage_ok": 1.0, "ios_missing_asd_mm": ios_miss_i2p, "ios_bidir_missing_asd_mm": bidir_asd,
                "ios_intact_asd_mm": ios_intact, "pred_crown_span_mm": span_xy,
            })

        if i_c % 50 == 0 or i_c == len(npz_files):
            ok_b = [r["ios_bidir_missing_asd_mm"] for r in rows if np.isfinite(r["ios_bidir_missing_asd_mm"])]
            ok_i = [r["ios_missing_asd_mm"] for r in rows if np.isfinite(r["ios_missing_asd_mm"])]
            print(f"  [ens5 figshare {args.arm} {i_c:3d}/{len(npz_files)}] MedBidirASD={np.median(ok_b):.3f}mm MedI2P={np.median(ok_i):.3f}mm ({time.time()-t0:.1f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["external80_invivo", "figshare_unmasked"])
    ap.add_argument("--arm", required=True, choices=["arm1_ssm", "arm2_seg_complete", "arm3_direct_cbct020", "arm4_direct_uct20"])
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--fig_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--exclude_ids", default="", help="Comma-separated case IDs treated as non-intact/natural-defect cases")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no_amp", action="store_false", dest="amp")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_models = load_5fold_models(Path(args.runs_root), args.arm, device)
    rows = eval_external80_ens5(args, fold_models, device) if args.cohort == "external80_invivo" else eval_figshare_ens5(args, fold_models, device)

    csv_out = out_dir / f"{args.cohort}_{args.arm}_ens5.csv"
    if rows:
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[DONE ens5 {args.cohort} {args.arm}] rows={len(rows)} -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
