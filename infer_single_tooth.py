#!/usr/bin/env python3
"""Standalone Single-Tooth Clinical CBCT Inference for MicroCrown.

Given an unsegmented clinical CBCT volume (.nii/.nii.gz or .npz) and two anatomical
root anchors (p_mid: mid-root centroid in mm; p_cerv: cervical centroid in mm, in
the CBCT world coordinate frame), reconstructs an individualized 3D crown mesh at
160^3 marching-cubes resolution and writes an OBJ or STL/PLY surface mesh.

Example:
  python infer_single_tooth.py \
      --cbct_nii /path/to/clinical_cbct.nii.gz \
      --p_mid 12.4,-8.2,-6.5 \
      --p_cerv 12.1,-8.0,0.0 \
      --ckpt /path/to/ckpt_microcrown.pt \
      --out_obj /path/to/reconstructed_crown.obj
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes
import torch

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
) -> Tuple[np.ndarray, np.ndarray]:
    """Run MicroCrown dual-scale implicit reconstruction and extract zero-level surface mesh."""
    inp = prepare_v42_real_cbct_eval_inputs(
        cbct_vol.astype(np.float32),
        affine_vox_to_mm.astype(np.float64),
        p_mid_mm,
        p_cerv_mm,
        inside_fn=None,
        yaw_rad=0.0,
    )
    xc = torch.from_numpy(inp["x_coarse"][None]).to(device)
    xf = torch.from_numpy(inp["x_fine"][None]).to(device)
    feats = model.encode(xc, xf)

    c = np.linspace(-FINE_HALF, FINE_HALF, grid_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(c + FINE_CENTER[0], c + FINE_CENTER[1], c + FINE_CENTER[2], indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    sdf_out = np.empty(len(pts), dtype=np.float32)
    for s0 in range(0, len(pts), chunk_pts):
        pt_t = torch.from_numpy(pts[s0:s0 + chunk_pts][None]).to(device)
        s_hat, _ = model.decode(feats, pt_t)
        sdf_out[s0:s0 + chunk_pts] = s_hat[0].cpu().numpy()

    sdf_grid = sdf_out.reshape(grid_res, grid_res, grid_res)
    spacing = (2.0 * FINE_HALF) / float(grid_res - 1)
    verts_vox, faces, _, _ = marching_cubes(sdf_grid, level=0.0, spacing=(spacing, spacing, spacing))
    verts_prompt = verts_vox + (FINE_CENTER - FINE_HALF)
    # Transform back from root-anchored prompt coordinates to input CBCT world coordinates
    R_p2c = inp["R_prompt_to_canon"]
    t_p2c = inp["t_prompt_to_canon"]
    verts_world = (verts_prompt @ R_p2c.T) + t_p2c[None, :]
    return verts_world.astype(np.float32), faces.astype(np.int32)


def main():
    ap = argparse.ArgumentParser(description="MicroCrown single-tooth unsegmented CBCT inference")
    ap.add_argument("--cbct_nii", required=True, help="Path to unsegmented clinical CBCT NIfTI (.nii / .nii.gz)")
    ap.add_argument("--p_mid", required=True, help="Mid-root anchor x,y,z in CBCT world mm")
    ap.add_argument("--p_cerv", required=True, help="Cervical anchor x,y,z in CBCT world mm")
    ap.add_argument("--ckpt", required=True, help="Path to trained MicroCrown checkpoint (.pt)")
    ap.add_argument("--out_obj", required=True, help="Output reconstructed 3D crown mesh (.obj)")
    ap.add_argument("--grid_res", type=int, default=160, help="Marching cubes resolution (default: 160)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    img = nib.load(args.cbct_nii)
    vol = img.get_fdata(dtype=np.float32)
    affine = img.affine.astype(np.float64)

    device = torch.device(args.device)
    model = DualScaleDirectImplicitNetV2(in_channels=5, hidden_mlp=320).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()

    verts, faces = predict_crown_mesh(
        vol, affine, parse_vec3(args.p_mid), parse_vec3(args.p_cerv),
        model=model, device=device, grid_res=args.grid_res,
    )
    save_obj(Path(args.out_obj), verts, faces)
    print(f"Saved reconstructed 3D crown mesh ({len(verts)} vertices, {len(faces)} faces) -> {args.out_obj}")


if __name__ == "__main__":
    main()
