#!/usr/bin/env python3
"""Standalone Single-Tooth Clinical CBCT Inference for MicroCrown.

Given an unsegmented clinical CBCT volume (.nii/.nii.gz) and two anatomical
root anchors (p_mid: mid-root centroid in mm; p_cerv: cervical centroid in mm, in
the CBCT world coordinate frame), reconstructs an individualized 3D crown mesh at
160^3 marching-cubes resolution and writes an OBJ surface mesh.

Example:
  python infer_single_tooth.py \
      --cbct_nii /path/to/clinical_cbct.nii.gz \
      --p_mid 12.4,-8.2,-6.5 \
      --p_cerv 12.1,-8.0,0.0 \
      --ckpt /path/to/ckpt_arm4_direct_uct20_fold0.pt \
      --out_obj /path/to/reconstructed_crown.obj
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label
from skimage.measure import marching_cubes
import torch

from microcrown.geometry import build_tooth_mesh
from microcrown.models import DualScaleDirectImplicitNetV2
from microcrown.physics_sim import FINE_CENTER, FINE_HALF, prepare_v42_real_cbct_eval_inputs


def parse_vec3(s: str) -> np.ndarray:
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 comma-separated floats, got: {s}")
    return np.array(vals, dtype=np.float64)


def save_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def taubin_fair_vertices(verts: np.ndarray, faces: np.ndarray, n_iters: int = 15, lam: float = 0.50, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving Taubin surface fairing."""
    if int(n_iters) <= 0 or len(verts) < 20 or len(faces) < 20:
        return verts
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int32)
    n_v = len(v)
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
    return v


@torch.no_grad()
def predict_crown_mesh(
    cbct_vol: np.ndarray,
    affine_vox_to_mm: np.ndarray,
    p_mid_mm: np.ndarray,
    p_cerv_mm: np.ndarray,
    model: DualScaleDirectImplicitNetV2,
    device: torch.device,
    grid_res: int = 160,
    chunk_pts: int = 65536,
    tta_yaws: int = 4,
    sdf_smooth_mm: float = 0.18,
    taubin_iters: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run MicroCrown dual-scale implicit reconstruction with 4-Yaw equivariant SDF averaging and fairing."""
    inp = prepare_v42_real_cbct_eval_inputs(
        cbct_vol.astype(np.float32),
        affine_vox_to_mm.astype(np.float64),
        p_mid_mm,
        p_cerv_mm,
        inside_fn=None,
        yaw_rad=0.0,
    )
    n_yaws = int(tta_yaws)
    assert n_yaws in (1, 4), f"Unsupported tta_yaws={n_yaws} (expected 1 or 4)"
    xc0 = torch.from_numpy(inp["x_coarse"]).to(device)
    xf0 = torch.from_numpy(inp["x_fine"]).to(device)
    ks = list(range(n_yaws))
    xc = torch.stack([torch.rot90(xc0, k=k, dims=(1, 2)) if k > 0 else xc0 for k in ks], dim=0)
    xf = torch.stack([torch.rot90(xf0, k=k, dims=(1, 2)) if k > 0 else xf0 for k in ks], dim=0)
    feats = model.encode(xc, xf)

    c = np.linspace(-FINE_HALF, FINE_HALF, grid_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(c + FINE_CENTER[0], c + FINE_CENTER[1], c + FINE_CENTER[2], indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    sdf_b = np.empty((n_yaws, len(pts)), dtype=np.float32)
    for s0 in range(0, len(pts), chunk_pts):
        pt_t = torch.from_numpy(pts[s0:s0 + chunk_pts]).to(device).unsqueeze(0).expand(n_yaws, -1, -1)
        s_hat, _ = model.decode(feats, pt_t)
        sdf_b[:, s0:s0 + chunk_pts] = s_hat.cpu().numpy()

    sdf_b = sdf_b.reshape(n_yaws, grid_res, grid_res, grid_res)
    inv = [np.ascontiguousarray(np.rot90(sdf_b[k], k=-k, axes=(0, 1)) if k > 0 else sdf_b[k], dtype=np.float32) for k in ks]
    sdf_grid = np.mean(inv, axis=0).astype(np.float32)
    spacing = (2.0 * FINE_HALF) / float(grid_res - 1)
    if float(sdf_smooth_mm) > 0.0:
        sdf_grid = gaussian_filter(sdf_grid, sigma=float(sdf_smooth_mm) / spacing).astype(np.float32)
    occ = sdf_grid <= 0.0
    if int(occ.sum()) < 80:
        raise RuntimeError("No valid tooth iso-surface (sdf <= 0) detected inside the inference box.")

    lbl, n_cc = cc_label(occ)
    if n_cc > 1:
        idx_cerv = np.round((np.array([0.0, 0.0, 0.0]) - (FINE_CENTER - FINE_HALF)) / spacing).astype(int)
        idx_cerv = np.clip(idx_cerv, 0, grid_res - 1)
        patch = lbl[
            max(0, idx_cerv[0] - 3):min(grid_res, idx_cerv[0] + 4),
            max(0, idx_cerv[1] - 3):min(grid_res, idx_cerv[1] + 4),
            max(0, idx_cerv[2] - 3):min(grid_res, idx_cerv[2] + 4),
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
                c_p = (FINE_CENTER - FINE_HALF) + np.argwhere(m_cc).mean(axis=0) * spacing
                d_ax = float(np.linalg.norm(c_p - np.array([0.0, 0.0, 1.5])))
                if d_ax < best_d:
                    best_d = d_ax
                    best_id = cid_cc
            keep_id = best_id
        sdf_clean = np.where(lbl == keep_id, sdf_grid, np.maximum(sdf_grid, 0.25))
    else:
        sdf_clean = sdf_grid

    pad = 1
    sdf_pad = np.pad(sdf_clean, pad, mode="constant", constant_values=1.0)
    verts_vox, faces, _, _ = marching_cubes(sdf_pad.astype(np.float32), level=0.0, spacing=(spacing, spacing, spacing))
    verts_prompt = (FINE_CENTER - FINE_HALF)[None, :] + (verts_vox - pad * spacing)
    # Transform back from root-anchored prompt coordinates to input CBCT world coordinates
    R_p2c = inp["R_prompt_to_canon"]
    orig_c = inp["origin_canon"]
    verts_world = (verts_prompt @ R_p2c.T) + orig_c[None, :]
    if int(taubin_iters) > 0:
        verts_world = taubin_fair_vertices(verts_world, faces, n_iters=int(taubin_iters))
    mesh = build_tooth_mesh(verts_world, faces)
    return mesh.verts.astype(np.float32), mesh.faces.astype(np.int32)


def main():
    ap = argparse.ArgumentParser(description="MicroCrown single-tooth unsegmented CBCT inference")
    ap.add_argument("--cbct_nii", required=True, help="Path to unsegmented clinical CBCT NIfTI (.nii / .nii.gz)")
    ap.add_argument("--p_mid", required=True, help="Mid-root anchor x,y,z in CBCT world mm")
    ap.add_argument("--p_cerv", required=True, help="Cervical anchor x,y,z in CBCT world mm")
    ap.add_argument("--ckpt", required=True, help="Path to trained MicroCrown checkpoint (.pt)")
    ap.add_argument("--out_obj", required=True, help="Output reconstructed 3D crown mesh (.obj)")
    ap.add_argument("--grid_res", type=int, default=160, help="Marching cubes resolution (default: 160)")
    ap.add_argument("--tta_yaws", type=int, default=4, choices=[1, 4], help="Grid-equivariant yaw passes (1 or 4)")
    ap.add_argument("--sdf_smooth_mm", type=float, default=0.18, help="Continuous SDF Gaussian fairing sigma in mm")
    ap.add_argument("--taubin_iters", type=int, default=15, help="Volume-preserving Taubin fairing iterations")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    img = nib.load(args.cbct_nii)
    vol = img.get_fdata(dtype=np.float32)
    affine = img.affine.astype(np.float64)

    device = torch.device(args.device)
    model = DualScaleDirectImplicitNetV2(in_channels=5, hidden_mlp=320).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()

    verts, faces = predict_crown_mesh(
        vol, affine, parse_vec3(args.p_mid), parse_vec3(args.p_cerv),
        model=model, device=device, grid_res=args.grid_res,
        tta_yaws=args.tta_yaws, sdf_smooth_mm=args.sdf_smooth_mm, taubin_iters=args.taubin_iters,
    )
    save_obj(Path(args.out_obj), verts, faces)
    print(f"Saved reconstructed 3D crown mesh ({len(verts)} vertices, {len(faces)} faces) -> {args.out_obj}")


if __name__ == "__main__":
    main()
