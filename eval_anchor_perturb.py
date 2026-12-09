#!/usr/bin/env python3
"""Lightweight Root-Anchor Rigid Perturbation Sensitivity Analysis on Multicenter In Vivo CBCT (79 teeth).

Strictly uses frozen Fold-0 weights across all 5 models (no retraining).
Crucially preserves the EXACT SAME native CBCT defect geometry (cut defined by original
root axis), while applying independent isotropic 3D displacement of exact magnitude
r_mm in {0.5, 1.0} mm (3 deterministic seeds) to BOTH test-time root anchors
(p_mid, p_cerv) used to construct the inference frame. Predicted meshes are mapped back
to canonical space via the perturbed frame's inverse transform and scored against 20 um Micro-CT.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time
from typing import Callable, List, Optional

import numpy as np
from scipy.ndimage import affine_transform
import torch

THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR.parent / "v4_gate1", THIS_DIR):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.append(str(cand))

from microcrown.defects import sample_blind_defect
from microcrown.geometry import extract_true_removed_patch_and_seam
from microcrown.metrics import evaluate_all_6_metrics, extract_frozen_reference_sections
from train_deepsdf import load_deepsdf_models, predict_deepsdf_grid
from eval_cohorts import (
    _det_seed,
    _extract_prompted_mesh_from_sdf,
    _load_gt_case_dict,
    load_arm_models,
    predict_sdf_grid_for_arm,
)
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
    build_prompt_frame,
    grid_to_canon_affine,
    normalize_cbct_two_anchor,
)


def _rand_unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=3)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def prepare_perturbed_cbct_inputs(
    native_cbct_hu: np.ndarray,
    A_cbct_to_canon: np.ndarray,
    cut_mid_canon: np.ndarray,
    cut_cerv_canon: np.ndarray,
    frame_mid_canon: np.ndarray,
    frame_cerv_canon: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
    yaw_rad: float,
    cut_radial_cap_mm: float = 7.2,
    air_fill_seed: int = 42,
) -> dict:
    """Identical defect carving using true root axis; inference framing uses perturbed anchors."""
    hu_work = native_cbct_hu.astype(np.float32).copy()
    nat_fov = (hu_work > -1050.0).astype(np.float32)
    valid_vals = hu_work[nat_fov > 0.5]
    in_fov_p03 = float(np.percentile(valid_vals, 3.0)) if len(valid_vals) > 50 else -950.0
    in_fov_p02 = float(np.percentile(valid_vals, 2.0)) if len(valid_vals) > 50 else -950.0
    hu_work = np.where(nat_fov > 0.5, hu_work, np.float32(in_fov_p02))

    # Carve defect strictly using original unperturbed root axis (same ground-truth defect!)
    air_hu = float(np.clip(in_fov_p03, -1000.0, 120.0))
    R0, orig0 = build_prompt_frame(cut_mid_canon, cut_cerv_canon, yaw_rad=0.0)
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
        hu_work[cut_3d] = air_hu + rng.normal(0.0, 42.0, size=int(cut_3d.sum())).astype(np.float32)

    # Inference framing uses PERTURBED root anchors
    R_p2c, orig_c = build_prompt_frame(frame_mid_canon, frame_cerv_canon, yaw_rad=yaw_rad)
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

    c_norm, f_norm, dog_c, dog_f, _ = normalize_cbct_two_anchor(hu_c, hu_f, fov_c, fov_f, _FZ, _F_RAD)
    x_coarse = np.stack([c_norm, dog_c, _CZ / 10.0, _C_RAD / 10.0, fov_c], axis=0).astype(np.float32)
    x_fine = np.stack([f_norm, dog_f, _FZ / 10.0, _F_RAD / 10.0, fov_f], axis=0).astype(np.float32)
    return {
        "x_coarse": x_coarse,
        "x_fine": x_fine,
        "R_prompt_to_canon": R_p2c,
        "origin_canon": orig_c,
    }


def run_anchor_perturbation(args, models: dict, device: torch.device) -> List[dict]:
    data_dir = Path(args.data_dir)
    ext_ids = []
    with (data_dir / "manifest_v4_328.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cohort"] == "multicenter_in_vivo" and r["status"] in ("ok", "cached") and r["case_id"] not in exclude_ids:
                ext_ids.append(r["case_id"])
    ext_ids = sorted(ext_ids)
    if args.max_cases > 0:
        ext_ids = ext_ids[: args.max_cases]

    radii = [float(x) for x in args.radii.split(",")]
    seeds = list(range(int(args.n_seeds)))
    exclude_ids = {s.strip() for s in getattr(args, "exclude_ids", "").split(",") if s.strip()}
    rows = []
    t0 = time.time()

    for i_c, cid in enumerate(ext_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]

        for lv in ("T1", "T2a", "T2b", "T3"):
            rng_cut = np.random.default_rng(_det_seed(f"{cid}_{lv}_cut_v4"))
            spec = sample_blind_defect(cd, lv, rng_cut)
            patch = extract_true_removed_patch_and_seam(gt_mesh, spec.inside_fn, seam_band_mm=0.30)
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, lv)
            rng_scene = np.random.default_rng(_det_seed(f"{cid}_{lv}_scene_v4"))
            yaw = float(rng_scene.uniform(0.0, 2.0 * math.pi))

            for r_mm in radii:
                for s_idx in seeds:
                    rng_p = np.random.default_rng(_det_seed(f"anchor_pert_{cid}_{lv}_r{r_mm:.2f}_s{s_idx}"))
                    d_mid = _rand_unit_vec(rng_p) * r_mm
                    d_cerv = _rand_unit_vec(rng_p) * r_mm
                    inp = prepare_perturbed_cbct_inputs(
                        cd["native_cbct_hu"],
                        cd["A_cbct_to_canon"],
                        cd["c_mid_root_canon"],
                        cd["c_cerv_canon"],
                        cd["c_mid_root_canon"] + d_mid,
                        cd["c_cerv_canon"] + d_cerv,
                        inside_fn=spec.inside_fn,
                        yaw_rad=yaw,
                        air_fill_seed=_det_seed(f"{cid}_{lv}_air_v4"),
                    )
                    if args.arm == "arm5_deepsdf":
                        sdf_g = predict_deepsdf_grid(
                            inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp
                        )
                    else:
                        sdf_g = predict_sdf_grid_for_arm(
                            args.arm, inp["x_coarse"], inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp
                        )
                    pred_mesh = _extract_prompted_mesh_from_sdf(
                        sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"]
                    )
                    m = evaluate_all_6_metrics(gt_mesh, pred_mesh, patch["d_face_mask"], tcls, ref_sec, coverage_ok=(pred_mesh is not None))
                    rows.append(
                        {
                            "arm": args.arm, "fold": 0, "pert_mm": r_mm, "seed_idx": s_idx,
                            "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"],
                            "tooth_class": tcls, "level": lv, "coverage_ok": m["coverage_ok"],
                            "missing_asd_mm": m["missing_asd_mm"],
                            "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                            "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")),
                            "landmark_f1": m["landmark_f1"],
                            "landmark_3d_err_mm": m["landmark_3d_err_mm"],
                            "homologous_section_err_mm": m["homologous_section_err_mm"],
                        }
                    )

        if i_c % 10 == 0 or i_c == len(ext_ids):
            msg = []
            for r_mm in radii:
                vals = [r["missing_asd_mm"] for r in rows if r["pert_mm"] == r_mm and np.isfinite(r["missing_asd_mm"])]
                msg.append(f"r{r_mm:.1f}={np.median(vals):.3f}mm")
            print(f"  [anchor_pert {args.arm} {i_c:2d}/{len(ext_ids)}] " + " ".join(msg) + f" ({time.time()-t0:.1f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=["arm1_ssm", "arm2_seg_complete", "arm3_direct_cbct020", "arm4_direct_uct20", "arm5_deepsdf"],
    )
    ap.add_argument("--fold0_dir", required=True)
    ap.add_argument("--deepsdf_ckpt", default="")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--radii", default="0.5,1.0")
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--exclude_ids", default="", help="Comma-separated case IDs to exclude")
    ap.add_argument("--amp", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f0 = Path(args.fold0_dir)
    seg_ckpt = str(f0 / "ckpt_seg_residual_fold0.pt")
    if args.arm == "arm5_deepsdf":
        models = load_deepsdf_models(args.deepsdf_ckpt, seg_ckpt, device)
    else:
        ckpt = str(f0 / ("ssm_fold0.npz" if args.arm == "arm1_ssm" else f"ckpt_{args.arm}_fold0.pt"))
        models = load_arm_models(args.arm, ckpt, seg_ckpt, device)

    rows = run_anchor_perturbation(args, models, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / f"anchor_perturb_{args.arm}_f0.csv"
    if rows:
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[DONE anchor_pert {args.arm}] rows={len(rows)} -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
