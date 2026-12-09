#!/usr/bin/env python3
"""v4.2 Frozen Fold-0 5-Arm Evaluator on Unsegmented Public Full-Arch CBCT-IOS (Scheme 3A).

Evaluates all 5 models (arm1_ssm, arm2_seg_complete, arm3_direct_cbct020,
arm4_direct_uct20, arm5_deepsdf) using strictly frozen Fold-0 weights on all
474 unsegmented public CBCT-IOS teeth (947 T2b/T3 defects) with Scheme 3A:
  1. ios_missing_asd_mm      : One-way Removed-IOS -> Pred distance (mm)
  2. ios_intact_asd_mm       : One-way Intact-Wall IOS -> Pred distance (mm)
  3. ios_lat_p95_mm          : 95th-percentile 2D horizontal extrusion beyond the
                               reference tooth's occlusal-plane IOS convex hull (mm)
                               (immune to uneven gingival margins & concealed proximal contacts)
  + ios_lat_overhang_gt100_pct / gt150_pct / ios_lat_max_mm (neighbor-fusion audit)
  + Scheme 2 cross-tooth-bug-free bidirectional ASD (fix15 / fix65), 3D overhang,
    and legacy ios_bidir_missing_asd_mm for exact reproducibility audit.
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
from scipy.spatial import ConvexHull, cKDTree
import torch

THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR.parent / "v4_gate1", THIS_DIR):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.append(str(cand))

from train_deepsdf import load_deepsdf_models, predict_deepsdf_grid
from eval_cohorts import (
    _det_seed,
    _extract_prompted_mesh_from_sdf,
    load_arm_models,
    predict_sdf_grid_for_arm,
)
from microcrown.physics_sim import (
    FINE_CENTER,
    FINE_HALF,
    prepare_v42_real_cbct_eval_inputs,
    sample_fast_blind_cut_fn,
)


def outside_dist_to_2d_convex_hull(pts_xy: np.ndarray, hull_xy: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean extrusion outside the convex hull of hull_xy (0 inside/on hull)."""
    if len(hull_xy) < 4 or len(pts_xy) == 0:
        return np.zeros(len(pts_xy), dtype=np.float64)
    hull = ConvexHull(hull_xy)
    eq = hull.equations  # (M, 3): a*x + b*y + c <= 0 inside
    verts = hull_xy[hull.vertices]  # ordered CCW (V, 2)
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
    # Chunked for low memory if pred mesh is dense
    chunk = 4096
    for s0 in range(0, len(p), chunk):
        pc = p[s0 : s0 + chunk]
        ap = pc[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((pc[:, None, :] - proj) ** 2, axis=2)
        out_dist[out_idx[s0 : s0 + chunk]] = np.sqrt(np.min(d2, axis=1))
    return out_dist


def eval_figshare_5arm_fold0(args, models: dict, device: torch.device) -> List[dict]:
    fig_dir = Path(args.fig_dir)
    npz_files = sorted((fig_dir / "npz").glob("*.npz"))
    if args.max_cases > 0:
        npz_files = npz_files[: args.max_cases]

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
            if args.arm == "arm5_deepsdf":
                sdf_g = predict_deepsdf_grid(
                    inp["x_fine"], cls_id, models, device, eval_grid_g=args.eval_grid_g, amp=args.amp
                )
            else:
                sdf_g = predict_sdf_grid_for_arm(
                    args.arm, inp["x_coarse"], inp["x_fine"], cls_id, models, device, args.eval_grid_g, args.amp
                )
            pred_mesh = _extract_prompted_mesh_from_sdf(
                sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"]
            )
            if pred_mesh is None or len(pred_mesh.verts) < 100:
                rows.append(
                    {
                        "cohort": "figshare_unmasked", "arm": args.arm, "fold": 0,
                        "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls, "level": lv,
                        "coverage_ok": 0.0,
                        "ios_missing_asd_mm": float("nan"), "ios_intact_asd_mm": float("nan"),
                        "ios_lat_p95_mm": float("nan"), "ios_lat_mean_mm": float("nan"),
                        "ios_lat_max_mm": float("nan"), "ios_lat_overhang_gt100_pct": float("nan"),
                        "ios_lat_overhang_gt150_pct": float("nan"),
                        "ios_bidir_fix15_asd_mm": float("nan"), "ios_bidir_fix65_asd_mm": float("nan"),
                        "ios_supra_p95_mm": float("nan"), "ios_overhang_gt150_pct": float("nan"),
                        "ios_bidir_missing_asd_mm": float("nan"), "pred_crown_span_mm": float("nan"),
                    }
                )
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

            # Scheme 3A: 2D occlusal-plane horizontal extrusion outside reference IOS convex hull
            lat_ext = outside_dist_to_2d_convex_hull(pred_supra[:, :2], ios_pts[:, :2])
            lat_p95 = float(np.percentile(lat_ext, 95.0))
            lat_mean = float(np.mean(lat_ext))
            lat_max = float(np.max(lat_ext))
            lat_gt100 = float(np.mean(lat_ext > 1.00)) * 100.0
            lat_gt150 = float(np.mean(lat_ext > 1.50)) * 100.0

            # 3D reference + Scheme 2 cross-tooth-bug-free bidirectional ASD + legacy audit
            d_p_to_all, idx_nn = cKDTree(ios_pts).query(pred_supra)
            is_d_nn = in_d_ios[idx_nn]
            d_p_to_d, _ = cKDTree(ios_pts[in_d_ios]).query(pred_supra)

            in_d_legacy = is_d_nn | (d_p_to_all > 0.65)
            p2i_legacy = float(np.mean(d_p_to_d[in_d_legacy])) if in_d_legacy.any() else ios_miss_i2p
            bidir_legacy = 0.5 * (ios_miss_i2p + p2i_legacy)

            d_hybrid = np.where(is_d_nn, d_p_to_d, d_p_to_all)
            mask_f65 = is_d_nn | (d_p_to_all > 0.65)
            bidir_fix65 = 0.5 * (ios_miss_i2p + (float(np.mean(d_hybrid[mask_f65])) if mask_f65.any() else ios_miss_i2p))
            mask_f15 = is_d_nn | (d_p_to_all > 1.50)
            bidir_fix15 = 0.5 * (ios_miss_i2p + (float(np.mean(d_hybrid[mask_f15])) if mask_f15.any() else ios_miss_i2p))

            supra_p95 = float(np.percentile(d_p_to_all, 95.0))
            ov150 = float(np.mean(d_p_to_all > 1.50)) * 100.0
            span_xy = float(max(np.ptp(pred_crown_v[:, 0]), np.ptp(pred_crown_v[:, 1])))

            rows.append(
                {
                    "cohort": "figshare_unmasked", "arm": args.arm, "fold": 0,
                    "case_id": cid, "donor_id": pid, "center": "figshare", "tooth_class": tcls, "level": lv,
                    "coverage_ok": 1.0,
                    "ios_missing_asd_mm": ios_miss_i2p,
                    "ios_intact_asd_mm": ios_intact,
                    "ios_lat_p95_mm": lat_p95,
                    "ios_lat_mean_mm": lat_mean,
                    "ios_lat_max_mm": lat_max,
                    "ios_lat_overhang_gt100_pct": lat_gt100,
                    "ios_lat_overhang_gt150_pct": lat_gt150,
                    "ios_bidir_fix15_asd_mm": bidir_fix15,
                    "ios_bidir_fix65_asd_mm": bidir_fix65,
                    "ios_supra_p95_mm": supra_p95,
                    "ios_overhang_gt150_pct": ov150,
                    "ios_bidir_missing_asd_mm": bidir_legacy,
                    "pred_crown_span_mm": span_xy,
                }
            )

        if i_c % 50 == 0 or i_c == len(npz_files):
            ok_i = [r["ios_missing_asd_mm"] for r in rows if np.isfinite(r["ios_missing_asd_mm"])]
            ok_lp = [r["ios_lat_p95_mm"] for r in rows if np.isfinite(r["ios_lat_p95_mm"])]
            ok_lm = [r["ios_lat_max_mm"] for r in rows if np.isfinite(r["ios_lat_max_mm"])]
            print(
                f"  [figshare 3A {args.arm} {i_c:3d}/{len(npz_files)}] "
                f"MedI2P={np.median(ok_i):.3f}mm MedLatP95={np.median(ok_lp):.3f}mm "
                f"MedLatMax={np.median(ok_lm):.3f}mm ({time.time()-t0:.1f}s)",
                flush=True,
            )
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
    ap.add_argument("--fig_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--max_cases", type=int, default=0)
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

    rows = eval_figshare_5arm_fold0(args, models, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = f"_smoke{args.max_cases}" if args.max_cases > 0 else "_f0"
    csv_out = out_dir / f"figshare_scheme3a_{args.arm}{suf}.csv"
    if rows:
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[DONE figshare 3A {args.arm}] rows={len(rows)} -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
