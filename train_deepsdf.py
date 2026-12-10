#!/usr/bin/env python3
"""Auto-Decoder DeepSDF Baseline (Park et al. 2019 / Binvignat et al. JDR 2025)
aligned to the Fold-0 split (198 training teeth / 50 internal test teeth).

Zero leakage & single-variable fairness:
  - Training: strictly uses the 198 Fold-0 training teeth's 20 um Micro-CT SDF banks
    (pts_uct_mm, sdf_uct_mm) in canonical space.
  - Architecture: 8-layer WeightNorm-ReLU MLP (hidden=512, skip at layer 4, dropout=0.1,
    1.84M params), latent_dim=128 + 3-class tooth-type one-hot conditioning,
    clamped tanh output in [-3.0, +3.0] mm.
  - Test-time completion: takes the exact same frozen residual tooth mask/surface points
    produced by ckpt_seg_residual_fold0.pt as PCA-SSM, performs 12-start yaw coarse
    alignment using class-mean latent code, then runs 150-step Adam joint optimization
    over (z, yaw, trans, log_scale) with asymmetric residual-wall fitting, interior
    sign consistency on eroded residual core, and empirical Mahalanobis latent prior.
  - Mesh extraction & evaluation: identical 160^3 marching cubes & objective metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, label as cc_label
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from microcrown.defects import sample_blind_defect
from microcrown.geometry import extract_true_removed_patch_and_seam
from microcrown.metrics import evaluate_all_6_metrics, extract_frozen_reference_sections
from microcrown.models import ResidualToothSegUNet
from eval_cohorts import (
    _det_seed,
    _extract_prompted_mesh_from_sdf,
    _load_gt_case_dict,
)
from microcrown.physics_sim import (
    FINE_CENTER,
    FINE_HALF,
    apply_cut_post_mat,
    estimate_stroke_from_post_mat,
    prepare_v42_real_cbct_eval_inputs,
    synthesize_v42_postcut_pair,
)

SDF_CLAMP_MM = 3.0


class DeepSDFAutoDecoder(nn.Module):
    """Standard 8-layer Park et al. (2019) DeepSDF auto-decoder with class conditioning."""

    def __init__(
        self,
        latent_dim: int = 128,
        num_classes: int = 3,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        clamp_mm: float = SDF_CLAMP_MM,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.clamp_mm = float(clamp_mm)
        in_dim = 3 + self.latent_dim + self.num_classes

        self.fc0 = nn.utils.weight_norm(nn.Linear(in_dim, hidden_dim))
        self.fc1 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc2 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim - in_dim))
        self.fc4 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc5 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc6 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc7 = nn.utils.weight_norm(nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, pts_mm: torch.Tensor, z: torch.Tensor, cls_oh: torch.Tensor) -> torch.Tensor:
        """pts_mm: (B, Q, 3) in canonical mm; z: (B, D); cls_oh: (B, C) -> sdf_mm: (B, Q)."""
        ctr = pts_mm.new_tensor(FINE_CENTER, dtype=torch.float32)
        p_norm = (pts_mm.float() - ctr) / float(FINE_HALF)
        zc = torch.cat([z.float(), cls_oh.float()], dim=-1).unsqueeze(1).expand(-1, pts_mm.shape[1], -1)
        x0 = torch.cat([p_norm, zc], dim=-1)

        h = self.drop(F.relu(self.fc0(x0)))
        h = self.drop(F.relu(self.fc1(h)))
        h = self.drop(F.relu(self.fc2(h)))
        h = self.drop(F.relu(self.fc3(h)))
        h = torch.cat([h, x0], dim=-1)
        h = self.drop(F.relu(self.fc4(h)))
        h = self.drop(F.relu(self.fc5(h)))
        h = self.drop(F.relu(self.fc6(h)))
        h = self.drop(F.relu(self.fc7(h)))
        return torch.tanh(self.out(h).squeeze(-1)) * self.clamp_mm


def train_deepsdf_fold0(args, device: torch.device):
    data_dir = Path(args.data_dir)
    split = json.load((data_dir / "internal248_5fold_split.json").open(encoding="utf-8"))
    train_ids = list(split["folds"]["fold_0"]["train_ids"])
    assert len(train_ids) == 198, f"Expected 198 Fold-0 train teeth, got {len(train_ids)}"

    pts_list, sdf_list, cls_list = [], [], []
    for cid in train_ids:
        d = np.load(data_dir / "npz" / f"{cid}.npz", allow_pickle=True)
        pts = d["pts_uct_mm"].astype(np.float32)
        sdf = np.clip(d["sdf_uct_mm"].astype(np.float32), -SDF_CLAMP_MM, SDF_CLAMP_MM)
        # Keep points inside extended crown-root box covering the fine grid + margin
        m = (
            (np.abs(pts[:, 0]) <= 13.0)
            & (np.abs(pts[:, 1]) <= 13.0)
            & (pts[:, 2] >= -13.0)
            & (pts[:, 2] <= 15.0)
        )
        pts_list.append(pts[m])
        sdf_list.append(sdf[m])
        cls_list.append(int(d["tooth_class_id"]))

    n_shapes = len(train_ids)
    cls_arr = np.array(cls_list, dtype=np.int64)
    print(
        f"[DeepSDF Fold0] Loaded {n_shapes} training teeth "
        f"(cls counts: { {c: int((cls_arr == c).sum()) for c in (0, 1, 2)} })",
        flush=True,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net = DeepSDFAutoDecoder(
        latent_dim=args.latent_dim,
        num_classes=3,
        hidden_dim=args.hidden_dim,
        dropout=0.1,
        clamp_mm=SDF_CLAMP_MM,
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6

    latents = nn.Embedding(n_shapes, args.latent_dim).to(device)
    nn.init.normal_(latents.weight.data, mean=0.0, std=0.01)

    opt = torch.optim.Adam(
        [
            {"params": net.parameters(), "lr": args.lr_net},
            {"params": latents.parameters(), "lr": args.lr_lat},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Pre-move per-shape arrays to pinned CPU / GPU memory for fast training (198 teeth * ~85k pts * 16B ~ 260MB!)
    pts_gpu = [torch.from_numpy(p).to(device) for p in pts_list]
    sdf_gpu = [torch.from_numpy(s).to(device) for s in sdf_list]
    cls_oh_all = F.one_hot(torch.from_numpy(cls_arr).to(device), num_classes=3).float()

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    print(f"[DeepSDF Fold0] Training {n_params:.2f}M params for {args.epochs} epochs on {device}...", flush=True)

    for ep in range(1, args.epochs + 1):
        net.train()
        order = rng.permutation(n_shapes)
        ep_sdf, ep_reg, n_b = 0.0, 0.0, 0
        reg_w = float(args.reg_weight) * min(1.0, ep / 100.0)

        for i0 in range(0, n_shapes, args.batch_size):
            b_idx = order[i0 : i0 + args.batch_size]
            if len(b_idx) < 2:
                continue
            B = len(b_idx)
            pts_b = torch.empty((B, args.n_samples, 3), device=device, dtype=torch.float32)
            sdf_b = torch.empty((B, args.n_samples), device=device, dtype=torch.float32)
            for bi, si in enumerate(b_idx):
                n_p = pts_gpu[si].shape[0]
                sel = torch.randint(0, n_p, (args.n_samples,), device=device)
                pts_b[bi] = pts_gpu[si][sel]
                sdf_b[bi] = sdf_gpu[si][sel]

            idx_t = torch.from_numpy(b_idx).to(device)
            z_b = latents(idx_t)
            c_b = cls_oh_all[idx_t]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = net(pts_b, z_b, c_b)
                # Slightly emphasize crown region (z >= -1.0 mm) & near-surface points (|sdf| <= 1.2 mm)
                w_surf = torch.where(sdf_b.abs() <= 1.2, 2.0, 1.0)
                w_crown = torch.where(pts_b[..., 2] >= -1.0, 1.5, 1.0)
                l_sdf = torch.mean(w_surf * w_crown * torch.abs(pred - sdf_b))
                l_reg = torch.mean(torch.sum(z_b * z_b, dim=-1))
                loss = l_sdf + reg_w * l_reg

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_sdf += float(l_sdf.item())
            ep_reg += float(l_reg.item())
            n_b += 1

        sched.step()
        if ep == 1 or ep % 100 == 0 or ep == args.epochs:
            z_norm = float(latents.weight.data.norm(dim=-1).mean().item())
            print(
                f"  [ep {ep:4d}/{args.epochs}] l_sdf={ep_sdf/max(n_b,1):.4f} "
                f"l_reg={ep_reg/max(n_b,1):.4f} mean||z||={z_norm:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Compute per-class latent mean & std for clean test-time initialization and prior regularization
    z_all = latents.weight.detach().cpu().numpy()
    class_z_mean = {}
    class_z_std = {}
    for c in (0, 1, 2):
        zc = z_all[cls_arr == c]
        class_z_mean[c] = zc.mean(axis=0).astype(np.float32)
        class_z_std[c] = np.clip(zc.std(axis=0), 0.02, 2.0).astype(np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt_arm5_deepsdf_fold0.pt"
    torch.save(
        {
            "model": net.state_dict(),
            "latents": z_all.astype(np.float32),
            "train_ids": train_ids,
            "train_classes": cls_arr,
            "class_z_mean": class_z_mean,
            "class_z_std": class_z_std,
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "clamp_mm": SDF_CLAMP_MM,
            "epochs": args.epochs,
            "n_params": sum(p.numel() for p in net.parameters()),
        },
        ckpt_path,
    )
    print(f"[DONE DeepSDF Fold0 train] saved -> {ckpt_path} ({time.time()-t0:.1f}s)", flush=True)


def load_deepsdf_models(deepsdf_ckpt: str, seg_ckpt: str, device: torch.device) -> dict:
    sc = torch.load(seg_ckpt, map_location=device, weights_only=False)
    seg_f = ResidualToothSegUNet(in_channels=5).to(device).eval()
    seg_f.load_state_dict(sc["seg_fine"])

    ck = torch.load(deepsdf_ckpt, map_location=device, weights_only=False)
    net = DeepSDFAutoDecoder(
        latent_dim=int(ck["latent_dim"]),
        num_classes=3,
        hidden_dim=int(ck["hidden_dim"]),
        dropout=0.0,
        clamp_mm=float(ck.get("clamp_mm", SDF_CLAMP_MM)),
    ).to(device).eval()
    net.load_state_dict(ck["model"])
    for p in net.parameters():
        p.requires_grad_(False)
    return {
        "seg_f": seg_f,
        "deepsdf": net,
        "class_z_mean": {int(k): torch.from_numpy(v).to(device) for k, v in ck["class_z_mean"].items()},
        "class_z_std": {int(k): torch.from_numpy(v).to(device) for k, v in ck["class_z_std"].items()},
    }


def _extract_residual_surface_and_core(
    x_fine_np: np.ndarray,
    seg_f: nn.Module,
    device: torch.device,
    amp: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """EXACT same frozen fine segmenter + largest-CC target selection as Arm 1 (PCA-SSM)."""
    xf = torch.from_numpy(x_fine_np[None]).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
        prob_f = torch.sigmoid(seg_f(xf))[0, 0].cpu().numpy()
    mask_f = prob_f >= 0.5
    if int(mask_f.sum()) < 80:
        return None, None
    lbl, n_cc = cc_label(mask_f)
    if n_cc > 1:
        idx0 = np.round((np.array([0.0, 0.0, 0.0]) - (FINE_CENTER - FINE_HALF)) / (2.0 * FINE_HALF / 95.0)).astype(int)
        idx0 = np.clip(idx0, 0, 95)
        patch = lbl[
            max(0, idx0[0] - 4) : min(96, idx0[0] + 5),
            max(0, idx0[1] - 4) : min(96, idx0[1] + 5),
            max(0, idx0[2] - 4) : min(96, idx0[2] + 5),
        ]
        hits = patch[patch > 0]
        if len(hits) > 0:
            mask_f = lbl == int(np.bincount(hits).argmax())

    er1 = binary_erosion(mask_f)
    surf = mask_f & (~er1)
    ijk_s = np.argwhere(surf)
    if len(ijk_s) < 30:
        return None, None
    step_f = (2.0 * FINE_HALF) / 95.0
    pts_surf = ((FINE_CENTER - FINE_HALF)[None, :] + ijk_s.astype(np.float64) * step_f).astype(np.float32)

    er2 = binary_erosion(er1)
    ijk_c = np.argwhere(er2)
    pts_core = None
    if len(ijk_c) >= 20:
        cand_c = ((FINE_CENTER - FINE_HALF)[None, :] + ijk_c.astype(np.float64) * step_f).astype(np.float32)
        # Restrict interior sign anchor to central tooth core (r <= 2.4 mm) so bone leakage never inflates the latent shape
        r_xy = np.sqrt(cand_c[:, 0] ** 2 + cand_c[:, 1] ** 2)
        core_m = r_xy <= 2.4
        if int(core_m.sum()) >= 20:
            pts_core = cand_c[core_m]
    return pts_surf, pts_core


def predict_deepsdf_grid(
    x_fine_np: np.ndarray,
    tooth_class_id: int,
    models: dict,
    device: torch.device,
    eval_grid_g: int = 160,
    amp: bool = True,
    n_yaw_init: int = 12,
    n_steps: int = 150,
) -> np.ndarray:
    """Test-time latent + pose optimization (Park 2019) from observed residual surface points."""
    pts_surf_np, pts_core_np = _extract_residual_surface_and_core(x_fine_np, models["seg_f"], device, amp=amp)
    if pts_surf_np is None:
        return np.ones((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32) * 5.0

    net: DeepSDFAutoDecoder = models["deepsdf"]
    z_mean = models["class_z_mean"][int(tooth_class_id)]
    z_std = models["class_z_std"][int(tooth_class_id)]
    cls_oh = F.one_hot(torch.tensor([int(tooth_class_id)], device=device), num_classes=3).float()

    # Subsample deterministically to <= 2048 surface points & <= 512 interior core points
    pts_s = torch.from_numpy(pts_surf_np.astype(np.float32)).to(device)
    if len(pts_s) > 2048:
        idx = torch.linspace(0, len(pts_s) - 1, 2048, device=device).long()
        pts_s = pts_s[idx]

    pts_c = None
    if pts_core_np is not None:
        pts_c = torch.from_numpy(pts_core_np.astype(np.float32)).to(device)
        if len(pts_c) > 512:
            idx_c = torch.linspace(0, len(pts_c) - 1, 512, device=device).long()
            pts_c = pts_c[idx_c]

    # 1. Multi-start coarse yaw search with class-mean latent code
    best_yaw = 0.0
    best_loss = 1e9
    with torch.no_grad():
        z0_b = z_mean.unsqueeze(0)
        for ang in np.linspace(0.0, 2.0 * np.pi, n_yaw_init, endpoint=False):
            ca, sa = math.cos(ang), math.sin(ang)
            R = pts_s.new_tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            p_rot = (pts_s @ R.T).unsqueeze(0)
            d_val = net(p_rot, z0_b, cls_oh)[0]
            loss = torch.mean(torch.where(d_val > 0.0, d_val.abs(), 0.30 * d_val.abs())).item()
            if loss < best_loss:
                best_loss = loss
                best_yaw = float(ang)

    # 2. Joint Adam optimization over (z, yaw, trans, log_scale)
    z_var = z_mean.clone().detach().requires_grad_(True)
    yaw = torch.tensor(best_yaw, device=device, dtype=torch.float32, requires_grad=True)
    trans = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
    log_sc = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [z_var], "lr": 0.004},
            {"params": [yaw, trans, log_sc], "lr": 0.018},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.0005)

    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            ca, sa = torch.cos(yaw), torch.sin(yaw)
            sc = torch.exp(torch.clamp(log_sc, -0.28, 0.28))

            def _xform(p: torch.Tensor) -> torch.Tensor:
                px = (p[:, 0] - trans[0]) / sc
                py = (p[:, 1] - trans[1]) / sc
                pz = (p[:, 2] - trans[2]) / sc
                return torch.stack([ca * px - sa * py, sa * px + ca * py, pz], dim=-1).unsqueeze(0)

            d_s = net(_xform(pts_s), z_var.unsqueeze(0), cls_oh)[0] * sc
            # Tight Huber (beta=0.25, clamped at 1.5mm) resists outlier pull from bone/neighbor leakage
            hub = F.smooth_l1_loss(d_s, torch.zeros_like(d_s), beta=0.25, reduction="none")
            hub = torch.clamp(hub, max=1.5)
            # Asymmetric interior tolerance (cavity floor sits inside complete tooth: sdf < 0)
            w_asym = torch.where(d_s >= -0.15, torch.ones_like(d_s), torch.full_like(d_s, 0.25))
            l_surf = torch.mean(w_asym * hub)

            l_core = d_s.new_tensor(0.0)
            if pts_c is not None:
                d_c = net(_xform(pts_c), z_var.unsqueeze(0), cls_oh)[0] * sc
                l_core = torch.mean(F.relu(d_c + 0.15))

            # Mahalanobis Gaussian prior calibrated to empirical per-dimension z_std (~0.036)
            l_z = torch.mean(((z_var - z_mean) / z_std) ** 2)
            l_pose = 0.05 * torch.sum(trans * trans) + 0.5 * (log_sc ** 2)
            loss = l_surf + 0.35 * l_core + 0.03 * l_z + l_pose
            loss.backward()
            opt.step()
            sched.step()

    # 3. Decode full 160^3 SDF grid in prompt fine box
    with torch.no_grad():
        ca, sa = torch.cos(yaw).item(), torch.sin(yaw).item()
        sc_v = float(torch.exp(torch.clamp(log_sc, -0.28, 0.28)).item())
        tx, ty, tz = trans[0].item(), trans[1].item(), trans[2].item()
        z_opt = z_var.detach().unsqueeze(0)

        c1 = torch.linspace(-FINE_HALF, FINE_HALF, eval_grid_g, device=device)
        gx, gy = torch.meshgrid(c1 + FINE_CENTER[0], c1 + FINE_CENTER[1], indexing="ij")
        xy_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        cz = c1 + FINE_CENTER[2]

        sdf_out = np.empty((eval_grid_g, eval_grid_g, eval_grid_g), dtype=np.float32)
        slab = 8
        for z0 in range(0, eval_grid_g, slab):
            z1 = min(eval_grid_g, z0 + slab)
            nz = z1 - z0
            z_vals = cz[z0:z1].view(1, nz, 1).expand(eval_grid_g * eval_grid_g, nz, 1)
            xy_exp = xy_flat.unsqueeze(1).expand(eval_grid_g * eval_grid_g, nz, 2)
            p_grid = torch.cat([xy_exp, z_vals], dim=-1).reshape(-1, 3)
            px = (p_grid[:, 0] - tx) / sc_v
            py = (p_grid[:, 1] - ty) / sc_v
            pz = (p_grid[:, 2] - tz) / sc_v
            p_can = torch.stack([ca * px - sa * py, sa * px + ca * py, pz], dim=-1).unsqueeze(0)
            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                s_hat = net(p_can, z_opt, cls_oh)[0] * sc_v
            sdf_out[:, :, z0:z1] = s_hat.view(eval_grid_g, eval_grid_g, nz).float().cpu().numpy()
    return sdf_out


def eval_microct_cohort(args, models: dict, device: torch.device) -> List[dict]:
    data_dir = Path(args.data_dir)
    exclude_ids = {s.strip() for s in getattr(args, "exclude_ids", "").split(",") if s.strip()}
    if args.cohort == "internal_val":
        split = json.load((data_dir / "internal248_5fold_split.json").open(encoding="utf-8"))
        eval_ids = sorted(split["folds"]["fold_0"]["val_ids"])
        tr_ids = sorted([c for c, f in split["case_to_fold"].items() if int(f) != 0])[:24]
        levels = ("T1", "T2a", "T2b", "T3")
        use_real_cbct = False
        neighbor_pool = []
        for tid in tr_ids:
            td = np.load(data_dir / "npz" / f"{tid}.npz", allow_pickle=True)
            neighbor_pool.append(
                (
                    td["mat_vol_016"].astype(np.uint8),
                    td["A_mat_to_canon"].astype(np.float64),
                    float(np.mean(td["w_xy_mm"])),
                )
            )
    else:
        eval_ids = []
        with (data_dir / "manifest_v4_328.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["cohort"] == "multicenter_in_vivo" and r["status"] in ("ok", "cached"):
                    eval_ids.append(r["case_id"])
        eval_ids = sorted(eval_ids)
        levels = ("T1", "T2a", "T2b", "T3")
        use_real_cbct = True
        neighbor_pool = []

    if args.max_cases > 0:
        eval_ids = eval_ids[: args.max_cases]

    rows = []
    t0 = time.time()
    for i_c, cid in enumerate(eval_ids, 1):
        cd = _load_gt_case_dict(data_dir / "npz" / f"{cid}.npz")
        gt_mesh = cd["gt_mesh"]
        tcls = cd["tooth_class"]

        if cid in exclude_ids:
            inp = prepare_v42_real_cbct_eval_inputs(
                cd["native_cbct_hu"],
                cd["A_cbct_to_canon"],
                cd["c_mid_root_canon"],
                cd["c_cerv_canon"],
                inside_fn=None,
                yaw_rad=0.0,
            )
            sdf_g = predict_deepsdf_grid(inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            c_mask = gt_mesh.face_centroids[:, 2] >= 0.0
            ref_sec = extract_frozen_reference_sections(gt_mesh, tcls, "T1")
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, c_mask, tcls, ref_sec, coverage_ok=(pred_mesh is not None))
            rows.append(
                {
                    "cohort": args.cohort, "arm": "arm5_deepsdf", "fold": 0,
                    "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "tooth_class": tcls,
                    "level": "natural_caries", "rho_v": 0.0, "coverage_ok": m["coverage_ok"],
                    "missing_asd_mm": m["missing_asd_mm"], "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                    "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")), "landmark_f1": m["landmark_f1"],
                    "landmark_3d_err_mm": m["landmark_3d_err_mm"], "homologous_section_err_mm": m["homologous_section_err_mm"],
                    "n_ref_missing_lm": m["n_ref_missing_lm"], "n_valid_section_cols": m["n_valid_section_cols"],
                    "far_artifact_face_count": m["far_artifact_face_count"],
                }
            )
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
                nb_l = neighbor_pool[int(rng_scene.integers(0, len(neighbor_pool)))] if neighbor_pool else None
                nb_r = neighbor_pool[int(rng_scene.integers(0, len(neighbor_pool)))] if neighbor_pool else None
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

            sdf_g = predict_deepsdf_grid(inp["x_fine"], cd["tooth_class_id"], models, device, args.eval_grid_g, args.amp)
            pred_mesh = _extract_prompted_mesh_from_sdf(sdf_g, FINE_CENTER, FINE_HALF, inp["R_prompt_to_canon"], inp["origin_canon"])
            m = evaluate_all_6_metrics(gt_mesh, pred_mesh, patch["d_face_mask"], tcls, ref_sec, coverage_ok=(pred_mesh is not None))
            rows.append(
                {
                    "cohort": args.cohort, "arm": "arm5_deepsdf", "fold": 0,
                    "case_id": cid, "donor_id": cd["donor_id"], "center": cd["center"], "tooth_class": tcls,
                    "level": lv, "rho_v": round(spec.rho_v, 4), "coverage_ok": m["coverage_ok"],
                    "missing_asd_mm": m["missing_asd_mm"], "gt_to_pred_mm": m.get("gt_to_pred_mm", float("nan")),
                    "pred_to_gt_mm": m.get("pred_to_gt_mm", float("nan")), "landmark_f1": m["landmark_f1"],
                    "landmark_3d_err_mm": m["landmark_3d_err_mm"], "homologous_section_err_mm": m["homologous_section_err_mm"],
                    "n_ref_missing_lm": m["n_ref_missing_lm"], "n_valid_section_cols": m["n_valid_section_cols"],
                    "far_artifact_face_count": m["far_artifact_face_count"],
                }
            )

        if i_c % 10 == 0 or i_c == len(eval_ids):
            asds = [r["missing_asd_mm"] for r in rows if np.isfinite(r["missing_asd_mm"])]
            f1s = [r["landmark_f1"] for r in rows if np.isfinite(r["landmark_f1"])]
            secs = [r["homologous_section_err_mm"] for r in rows if np.isfinite(r["homologous_section_err_mm"])]
            print(
                f"  [DeepSDF {args.cohort} {i_c:2d}/{len(eval_ids)}] "
                f"MedASD={np.median(asds):.3f}mm MedF1={np.median(f1s):.3f} MedSec={np.median(secs):.3f}mm ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "eval"])
    ap.add_argument("--cohort", default="external80_invivo", choices=["internal_val", "external80_invivo"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--deepsdf_ckpt", default="")
    ap.add_argument("--seg_ckpt", default="")
    ap.add_argument("--latent_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_samples", type=int, default=4096)
    ap.add_argument("--lr_net", type=float, default=5e-4)
    ap.add_argument("--lr_lat", type=float, default=1e-3)
    ap.add_argument("--reg_weight", type=float, default=1e-4)
    ap.add_argument("--eval_grid_g", type=int, default=160)
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--exclude_ids", default="", help="Comma-separated case IDs to exclude from quantitative simulated-defect evaluation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no_amp", action="store_false", dest="amp")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "train":
        train_deepsdf_fold0(args, device)
    else:
        models = load_deepsdf_models(args.deepsdf_ckpt, args.seg_ckpt, device)
        rows = eval_microct_cohort(args, models, device)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        suf = f"_smoke{args.max_cases}" if args.max_cases > 0 else "_f0"
        csv_out = out_dir / f"{args.cohort}_arm5_deepsdf{suf}.csv"
        if rows:
            with csv_out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print(f"[DONE DeepSDF eval {args.cohort}] rows={len(rows)} -> {csv_out}", flush=True)


if __name__ == "__main__":
    main()
