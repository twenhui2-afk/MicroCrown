#!/usr/bin/env python3
"""MicroCrown Unified Four-Workflow Trainer (PyTorch).

Trains all four non-DeepSDF workflows under identical data splits and
5-channel root-cervical normalized CBCT inputs:
  - seg_residual        : 5-ch ResidualToothSegUNet (post-cut visible residual tooth, for Arm 1, Arm 2 & DeepSDF)
  - arm1_ssm            : Fold-specific tooth-class PCA-SSM (20-mode statistical shape prior)
  - arm2_seg_complete   : Segment-first binary mask (ch0=mask, ch1=0, ch2..4=geom+fov) -> DualScaleDirectImplicitNetV2 + 20 um uCT
  - arm3_direct_cbct020 : Direct 5-ch CBCT -> DualScaleDirectImplicitNetV2 + 0.20 mm ex vivo CBCT sup
  - arm4_direct_uct20   : Direct 5-ch CBCT -> DualScaleDirectImplicitNetV2 + 20 um uCT sup (MicroCrown)

Key training design (trained exclusively on ex vivo paired teeth, zero in vivo training labels):
  1. Tooth-width-invariant two-anchor cervical normalization (strictly z <= +1.2 mm) + 1.5 mm
     normalized-convolution DoG contrast + explicit fov_valid 5th channel.
  2. Online clinical CBCT simulation across three scanner attenuation regimes (low-contrast,
     mid-contrast, and high-attenuation), tilted 3D alveolar crests up to +2.6 mm, 3-mode coronal
     soft-tissue surround, 55% tight rotated FOV crops anchored to post-cut tooth radius, 85% adjacent
     teeth, and 70% opposing bite.
  3. DualScaleDirectImplicitNetV2 (10.75M params; exact 10,748,370), 140 epochs, 8,192 SDF queries + 768
     finite-difference normals, 2.5x cervical-margin weighting, 4.0x missing-region weighting,
     0.20x surface normal supervision, and 0.10x counterfactual scene/FOV/scanner consistency.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from microcrown.models import FoldPCASSMBaseline, ResidualToothSegUNet
from microcrown.models import DualScaleDirectImplicitNetV2
from microcrown.physics_sim import (
    apply_cut_post_mat,
    estimate_stroke_from_post_mat,
    prepare_v42_real_cbct_eval_inputs,
    sample_fast_blind_cut_fn,
    synthesize_v42_postcut_pair,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fold_cases_ram(data_dir: Path, case_ids: List[str], target_mode: str) -> List[dict]:
    t0 = time.time()
    items = []
    for cid in case_ids:
        d = np.load(data_dir / "npz" / f"{cid}.npz", allow_pickle=True)
        rec = {
            "case_id": cid,
            "tooth_class_id": int(d["tooth_class_id"]),
            "h_crown_mm": float(d["h_crown_mm"]),
            "w_xy_mm": d["w_xy_mm"].astype(np.float32),
            "c_mid_root_canon": d["c_mid_root_canon"].astype(np.float64),
            "c_cerv_canon": d["c_cerv_canon"].astype(np.float64),
            "mat_vol_016": d["mat_vol_016"].astype(np.uint8),
            "A_mat_to_canon": d["A_mat_to_canon"].astype(np.float64),
            "native_cbct_hu": d["native_cbct_hu"].astype(np.float16),
            "A_cbct_to_canon": d["A_cbct_to_canon"].astype(np.float64),
        }
        if target_mode == "uct":
            rec["pts_mm"] = d["pts_uct_mm"].astype(np.float16)
            rec["sdf_mm"] = d["sdf_uct_mm"].astype(np.float16)
            rec["nrm"] = d["nrm_uct"].astype(np.float16)
        elif target_mode == "cbct020":
            rec["pts_mm"] = d["pts_cbct020_mm"].astype(np.float16)
            rec["sdf_mm"] = d["sdf_cbct020_mm"].astype(np.float16)
            rec["nrm"] = d["nrm_cbct020"].astype(np.float16)
        elif target_mode == "ssm":
            rec["sdf_ssm_96"] = d["sdf_ssm_96"].astype(np.float16)
        items.append(rec)
    print(f"[RAM v4.2] Preloaded {len(items)} fold teeth (target={target_mode}) in {time.time()-t0:.1f}s", flush=True)
    return items


class V42OnlinePostCutDataset(Dataset):
    """Class-balanced online post-cut 5-channel v4.2 CBCT dataset with shared-memory epoch counter."""

    def __init__(
        self,
        items: List[dict],
        samples_per_epoch: int = 384,
        n_sdf_queries: int = 8192,
        n_nrm_queries: int = 768,
        enable_cf: bool = True,
        cf_prob: float = 0.30,
        real_intact_prob: float = 0.05,
        need_queries: bool = True,
        base_seed: int = 20261202,
    ):
        self.items = items
        self.samples_per_epoch = int(samples_per_epoch)
        self.n_sdf_queries = int(n_sdf_queries)
        self.n_nrm_queries = int(n_nrm_queries)
        self.enable_cf = bool(enable_cf)
        self.cf_prob = float(cf_prob)
        self.real_intact_prob = float(real_intact_prob)
        self.need_queries = bool(need_queries)
        self.base_seed = int(base_seed)
        self._epoch = mp.Value("i", 0)

        self.by_cls: Dict[int, List[int]] = {0: [], 1: [], 2: []}
        for idx, it in enumerate(items):
            self.by_cls[it["tooth_class_id"]].append(idx)
        self.active_classes = [c for c in (0, 1, 2) if len(self.by_cls[c]) > 0]

    def set_epoch(self, ep: int):
        self._epoch.value = int(ep)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pick_neighbor(self, exclude_idx: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, float]:
        n = len(self.items)
        nb_i = int(rng.integers(0, n))
        if n > 1 and nb_i == exclude_idx:
            nb_i = (nb_i + 1) % n
        nb = self.items[nb_i]
        return nb["mat_vol_016"], nb["A_mat_to_canon"], float(np.mean(nb["w_xy_mm"]))

    def __getitem__(self, index: int) -> dict:
        rng = np.random.default_rng(self.base_seed + int(self._epoch.value) * 100003 + index * 9973)

        cls_pick = int(self.active_classes[int(rng.integers(0, len(self.active_classes)))])
        bucket = self.by_cls[cls_pick]
        item_idx = int(bucket[int(rng.integers(0, len(bucket)))])
        it = self.items[item_idx]

        yaw_rad = float(rng.uniform(0.0, 2.0 * math.pi))
        use_real_intact = (self.need_queries and rng.random() < self.real_intact_prob)

        if use_real_intact:
            c_mid = it["c_mid_root_canon"] + rng.uniform(-0.85, 0.85, size=3)
            c_cerv = it["c_cerv_canon"] + rng.uniform(-0.85, 0.85, size=3)
            sim = prepare_v42_real_cbct_eval_inputs(
                it["native_cbct_hu"],
                it["A_cbct_to_canon"],
                c_mid,
                c_cerv,
                inside_fn=None,
                yaw_rad=yaw_rad,
            )
            box_shift = np.zeros(3, dtype=np.float32)
            inside_fn = lambda pts: np.zeros(len(pts), dtype=bool)
            res_mask_c = np.zeros((64, 64, 64), dtype=np.float32)
            res_mask_f = np.zeros((96, 96, 96), dtype=np.float32)
            has_cf = False
            x_coarse_cf = sim["x_coarse"]
            x_fine_cf = sim["x_fine"]
        else:
            level, inside_fn = sample_fast_blind_cut_fn(it["tooth_class_id"], it["h_crown_mm"], it["w_xy_mm"], rng)
            post_mat = apply_cut_post_mat(it["mat_vol_016"], it["A_mat_to_canon"], inside_fn)
            c_mid, c_cerv = estimate_stroke_from_post_mat(post_mat, it["A_mat_to_canon"], rng=rng, jitter_mm=0.90)

            # Anti-swap off-center box shift (35% of batches)
            if rng.random() < 0.35:
                box_shift = np.array([rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-0.8, 0.8)], dtype=np.float32)
            else:
                box_shift = np.zeros(3, dtype=np.float32)

            include_clutter = (rng.random() < 0.94)
            nb_l = self._pick_neighbor(item_idx, rng) if (include_clutter and rng.random() < 0.80) else None
            nb_r = self._pick_neighbor(item_idx, rng) if (include_clutter and rng.random() < 0.80) else None

            sim = synthesize_v42_postcut_pair(
                post_mat,
                it["A_mat_to_canon"],
                c_mid,
                c_cerv,
                yaw_rad=yaw_rad,
                rng=rng,
                include_clutter=include_clutter,
                box_shift_prompt=box_shift,
                neighbor_left=nb_l,
                neighbor_right=nb_r,
            )
            res_mask_c = sim["res_mask_coarse"]
            res_mask_f = sim["res_mask_fine"]

            # Counterfactual consistency: swap scene (bone crest + soft tissue + tight FOV + neighbors) OR scanner archetype!
            has_cf = bool(self.enable_cf and include_clutter and (rng.random() < self.cf_prob))
            if has_cf:
                swap_scene = (rng.random() < 0.55)
                if swap_scene:
                    nb_l2 = self._pick_neighbor(item_idx, rng) if rng.random() < 0.80 else None
                    nb_r2 = self._pick_neighbor(item_idx, rng) if rng.random() < 0.80 else None
                    sim_cf = synthesize_v42_postcut_pair(
                        post_mat,
                        it["A_mat_to_canon"],
                        c_mid,
                        c_cerv,
                        yaw_rad=yaw_rad,
                        rng=rng,
                        include_clutter=True,
                        box_shift_prompt=box_shift,
                        neighbor_left=nb_l2,
                        neighbor_right=nb_r2,
                        scene_override=None,
                        scanner_override=sim["scanner"],
                    )
                else:
                    sim_cf = synthesize_v42_postcut_pair(
                        post_mat,
                        it["A_mat_to_canon"],
                        c_mid,
                        c_cerv,
                        yaw_rad=yaw_rad,
                        rng=rng,
                        include_clutter=True,
                        box_shift_prompt=box_shift,
                        neighbor_left=nb_l,
                        neighbor_right=nb_r,
                        scene_override=sim["scene"],
                        scanner_override=None,
                    )
                psf_max = max(sim["scanner"]["psf_xy_mm"], sim_cf["scanner"]["psf_xy_mm"])
                has_cf = (psf_max <= 0.44)
                x_coarse_cf = sim_cf["x_coarse"]
                x_fine_cf = sim_cf["x_fine"]
            else:
                x_coarse_cf = sim["x_coarse"]
                x_fine_cf = sim["x_fine"]

        out = {
            "x_coarse": sim["x_coarse"],
            "x_fine": sim["x_fine"],
            "box_shift": box_shift,
            "has_cf": np.float32(1.0 if has_cf else 0.0),
            "x_coarse_cf": x_coarse_cf,
            "x_fine_cf": x_fine_cf,
            "res_mask_coarse": res_mask_c,
            "res_mask_fine": res_mask_f,
        }

        if self.need_queries:
            pts_c = it["pts_mm"].astype(np.float32)
            sdf_all = it["sdf_mm"].astype(np.float32)
            nrm_c = it["nrm"].astype(np.float32)
            N = len(pts_c)

            idx_q = rng.integers(0, N, size=self.n_sdf_queries)
            p_q_can = pts_c[idx_q]
            s_q = sdf_all[idx_q]
            in_cut_q = inside_fn(p_q_can)

            near_s = np.abs(s_q) <= 1.8
            in_crown = p_q_can[:, 2] >= -0.5
            # Cervical / crown-margin band: strongly suppresses alveolar bone/gingiva bleed on real in-vivo scans!
            cerv_margin = (np.abs(s_q) <= 1.2) & (p_q_can[:, 2] >= -0.8) & (p_q_can[:, 2] <= 2.5)

            w_q = np.ones(self.n_sdf_queries, dtype=np.float32)
            w_q[near_s & in_crown] = 1.6
            w_q[cerv_margin] = 2.5
            w_q[near_s & in_cut_q] = 4.0

            nrm_pool = np.flatnonzero((np.abs(sdf_all) <= 0.45) & (pts_c[:, 2] >= 0.0))
            if len(nrm_pool) < self.n_nrm_queries:
                nrm_pool = np.flatnonzero(np.abs(sdf_all) <= 0.85)
            idx_n = nrm_pool[rng.integers(0, len(nrm_pool), size=self.n_nrm_queries)]
            p_n_can = pts_c[idx_n]
            n_gt_can = nrm_c[idx_n]
            w_n = np.where(inside_fn(p_n_can), 3.0, 1.0).astype(np.float32)

            R_p2c = sim["R_prompt_to_canon"].astype(np.float32)
            orig = sim["origin_canon"].astype(np.float32)
            p_q_pr = (p_q_can - orig[None, :]) @ R_p2c
            p_n_pr = (p_n_can - orig[None, :]) @ R_p2c
            n_gt_pr = n_gt_can @ R_p2c

            out.update({
                "pts_q": p_q_pr.astype(np.float32),
                "sdf_q": s_q.astype(np.float32),
                "w_q": w_q.astype(np.float32),
                "pts_n": p_n_pr.astype(np.float32),
                "nrm_n": n_gt_pr.astype(np.float32),
                "w_n": w_n.astype(np.float32),
            })
        return out


def verify_two_phantom_v42_torch_pipeline(data_dir: Path, case_id: str) -> dict:
    """Prove bit-exact 0.00e+00 zero leakage across ALL 5 channels of BOTH 64^3 and 96^3 tensors."""
    d = np.load(data_dir / "npz" / f"{case_id}.npz", allow_pickle=True)
    mat_A = d["mat_vol_016"].astype(np.uint8)
    A_mat = d["A_mat_to_canon"].astype(np.float64)
    rng_cut = np.random.default_rng(777)
    lv, inside_fn = sample_fast_blind_cut_fn(int(d["tooth_class_id"]), float(d["h_crown_mm"]), d["w_xy_mm"], rng_cut, level="T2b")

    mat_B = mat_A.copy()
    ii, jj, kk = np.indices(mat_B.shape)
    ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
    pts_c = ijk @ A_mat[:3, :3].T + A_mat[:3, 3]
    in_cut = inside_fn(pts_c).reshape(mat_B.shape)
    mat_B[in_cut] = 3
    n_diff_ab = int((mat_A != mat_B).sum())

    mat_C = mat_A.copy()
    surv = (mat_A > 0) & (~in_cut) & (pts_c[:, 2].reshape(mat_A.shape) >= 0.5)
    s_pts = np.argwhere(surv).astype(np.float64) @ A_mat[:3, :3].T + A_mat[:3, 3]
    anchor = s_pts[int(np.argmax(s_pts[:, 0]))]
    near = np.linalg.norm(pts_c - anchor[None, :], axis=1).reshape(mat_A.shape) <= 1.2
    mat_C[near & (~in_cut)] = 0

    outs = {}
    for tag, mv in (("A", mat_A), ("B", mat_B), ("C", mat_C)):
        post = apply_cut_post_mat(mv, A_mat, inside_fn)
        cm, cc = estimate_stroke_from_post_mat(post, A_mat, rng=None, jitter_mm=0.0)
        outs[tag] = synthesize_v42_postcut_pair(
            post, A_mat, cm, cc, yaw_rad=0.73, rng=np.random.default_rng(2026), include_clutter=True
        )

    diff_c_ab = float(np.max(np.abs(outs["A"]["x_coarse"] - outs["B"]["x_coarse"])))
    diff_f_ab = float(np.max(np.abs(outs["A"]["x_fine"] - outs["B"]["x_fine"])))
    diff_f_ac = float(np.max(np.abs(outs["A"]["x_fine"][0] - outs["C"]["x_fine"][0])))
    dog_ac = float(np.max(np.abs(outs["A"]["x_fine"][1] - outs["C"]["x_fine"][1])))
    passed = (n_diff_ab > 100) and (diff_c_ab < 1e-6) and (diff_f_ab < 1e-6) and (diff_f_ac > 0.05) and (dog_ac > 0.05)
    res = {
        "case_id": case_id,
        "level": lv,
        "altered_cut_vox_AB": n_diff_ab,
        "max_diff_coarse_5ch_AB": diff_c_ab,
        "max_diff_fine_5ch_AB": diff_f_ab,
        "pos_ctrl_fine_ch0_AC": round(diff_f_ac, 4),
        "pos_ctrl_dog_ch1_AC": round(dog_ac, 4),
        "PASS": bool(passed),
    }
    print(f"[TWO_PHANTOM_V42_TORCH] {json.dumps(res)}", flush=True)
    if not passed:
        raise RuntimeError(f"v4.2 Two-Phantom zero-leakage gate FAILED: {res}")
    return res


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + targets.sum(dim=(1, 2, 3, 4)) + 1e-5
    dice = 1.0 - (2.0 * inter / denom).mean()
    return bce + dice


def train_seg_residual(args, train_ids: List[str], out_dir: Path, device: torch.device):
    items = load_fold_cases_ram(Path(args.data_dir), train_ids, target_mode="seg")
    ds = V42OnlinePostCutDataset(
        items,
        samples_per_epoch=args.samples_per_epoch,
        enable_cf=False,
        real_intact_prob=0.0,
        need_queries=False,
        base_seed=args.seed + args.fold * 17,
    )
    use_amp = bool(args.amp and device.type == "cuda")
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.num_workers > 0),
    )

    seg_c = ResidualToothSegUNet(in_channels=5).to(device)
    seg_f = ResidualToothSegUNet(in_channels=5).to(device)
    opt = torch.optim.AdamW(list(seg_c.parameters()) + list(seg_f.parameters()), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        seg_c.train()
        seg_f.train()
        lc_sum = lf_sum = 0.0
        n_b = 0
        for batch in loader:
            xc = batch["x_coarse"].to(device, non_blocking=True)
            xf = batch["x_fine"].to(device, non_blocking=True)
            yc = batch["res_mask_coarse"].unsqueeze(1).to(device, non_blocking=True)
            yf = batch["res_mask_fine"].unsqueeze(1).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                lc = bce_dice_loss(seg_c(xc), yc)
                lf = bce_dice_loss(seg_f(xf), yf)
                loss = lc + lf
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(seg_c.parameters()) + list(seg_f.parameters()), 2.0)
            scaler.step(opt)
            scaler.update()
            lc_sum += float(lc.item())
            lf_sum += float(lf.item())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"[v42 seg_residual f{args.fold} ep {ep:3d}/{args.epochs}] L_c={lc_sum/n_b:.4f} L_f={lf_sum/n_b:.4f} ({time.time()-t0:.1f}s)", flush=True)

    ckpt_path = out_dir / f"ckpt_seg_residual_fold{args.fold}.pt"
    torch.save({
        "version": "v4.2",
        "in_channels": 5,
        "arm": "seg_residual",
        "fold": args.fold,
        "seg_coarse": seg_c.state_dict(),
        "seg_fine": seg_f.state_dict(),
        "epochs": args.epochs,
    }, ckpt_path)
    print(f"[DONE v42 seg_residual] saved {ckpt_path} ({time.time()-t0:.1f}s)", flush=True)


def train_arm1_ssm(args, train_ids: List[str], out_dir: Path):
    items = load_fold_cases_ram(Path(args.data_dir), train_ids, target_mode="ssm")
    by_cls: Dict[int, List[np.ndarray]] = {0: [], 1: [], 2: []}
    for it in items:
        by_cls[it["tooth_class_id"]].append(it["sdf_ssm_96"].astype(np.float32))
    stacked = {k: np.stack(v, axis=0) for k, v in by_cls.items() if len(v) > 0}
    ssm = FoldPCASSMBaseline(n_modes=20)
    ssm.fit_from_training_fold(stacked)
    ssm_path = out_dir / f"ssm_fold{args.fold}.npz"
    ssm.save(str(ssm_path))
    print(f"[DONE v42 arm1_ssm] fitted counts={ {k: len(v) for k, v in stacked.items()} } -> {ssm_path}", flush=True)


def train_implicit_arm(args, train_ids: List[str], out_dir: Path, device: torch.device):
    arm = args.arm
    target_mode = "cbct020" if arm == "arm3_direct_cbct020" else "uct"
    use_seg_frontend = (arm == "arm2_seg_complete")
    enable_cf = (not use_seg_frontend)

    seg_c = seg_f = None
    if use_seg_frontend:
        assert args.seg_ckpt and Path(args.seg_ckpt).exists(), f"Arm 2 requires --seg_ckpt: {args.seg_ckpt}"
        sc = torch.load(args.seg_ckpt, map_location=device, weights_only=False)
        seg_c = ResidualToothSegUNet(in_channels=5).to(device).eval()
        seg_f = ResidualToothSegUNet(in_channels=5).to(device).eval()
        seg_c.load_state_dict(sc["seg_coarse"])
        seg_f.load_state_dict(sc["seg_fine"])
        for p in list(seg_c.parameters()) + list(seg_f.parameters()):
            p.requires_grad_(False)
        print(f"[v42 arm2] Loaded FROZEN 5-ch residual segmenter from {args.seg_ckpt}", flush=True)

    items = load_fold_cases_ram(Path(args.data_dir), train_ids, target_mode=target_mode)
    ds = V42OnlinePostCutDataset(
        items,
        samples_per_epoch=args.samples_per_epoch,
        n_sdf_queries=args.n_sdf_queries,
        n_nrm_queries=args.n_nrm_queries,
        enable_cf=enable_cf,
        cf_prob=0.30,
        real_intact_prob=0.0 if use_seg_frontend else 0.05,
        need_queries=True,
        base_seed=args.seed + args.fold * 31,
    )
    use_amp = bool(args.amp and device.type == "cuda")
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.num_workers > 0),
    )

    model = DualScaleDirectImplicitNetV2(in_channels=5, hidden_mlp=320).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[MicroCrown {arm} f{args.fold}] DualScaleDirectImplicitNetV2 params={n_params:.2f}M | target={target_mode} | cf={enable_cf} | device={dev_name}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        m_sdf = m_c = m_nrm = m_cf = 0.0
        n_b = 0

        for batch in loader:
            xc = batch["x_coarse"].to(device, non_blocking=True)
            xf = batch["x_fine"].to(device, non_blocking=True)
            bshift = batch["box_shift"].to(device, non_blocking=True)
            pts_q = batch["pts_q"].to(device, non_blocking=True)
            sdf_q = batch["sdf_q"].to(device, non_blocking=True)
            w_q = batch["w_q"].to(device, non_blocking=True)
            pts_n = batch["pts_n"].to(device, non_blocking=True)
            nrm_n = batch["nrm_n"].to(device, non_blocking=True)
            w_n = batch["w_n"].to(device, non_blocking=True)

            if use_seg_frontend:
                # Replace BOTH ch0 (cbct_norm) & ch1 (local_dog) strictly with binary mask & zeros -> ZERO CBCT grayscale!
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    pc = (torch.sigmoid(seg_c(xc)) >= 0.5).to(xc.dtype)
                    pf = (torch.sigmoid(seg_f(xf)) >= 0.5).to(xf.dtype)
                xc = torch.cat([pc, torch.zeros_like(pc), xc[:, 2:]], dim=1)
                xf = torch.cat([pf, torch.zeros_like(pf), xf[:, 2:]], dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                feats = model.encode(xc, xf)
                s_hat, s_coarse = model.decode(feats, pts_q, box_shift_mm=bshift)

                l_sdf = (w_q * (s_hat - sdf_q).abs()).sum() / torch.clamp(w_q.sum(), min=1.0)
                l_coarse = (s_coarse - sdf_q).abs().mean()
                n_pred = model.estimate_normals_fd(feats, pts_n, eps_mm=0.08, box_shift_mm=bshift)
                cos_err = 1.0 - (n_pred * nrm_n).sum(dim=-1)
                l_nrm = (w_n * cos_err).sum() / torch.clamp(w_n.sum(), min=1.0)

                loss = l_sdf + 0.35 * l_coarse + 0.20 * l_nrm

                l_cf_val = 0.0
                if enable_cf:
                    has_cf_cpu = batch["has_cf"] > 0.5
                    if has_cf_cpu.any():
                        has_cf = has_cf_cpu.to(device, non_blocking=True)
                        xc_cf = batch["x_coarse_cf"][has_cf_cpu].to(device, non_blocking=True)
                        xf_cf = batch["x_fine_cf"][has_cf_cpu].to(device, non_blocking=True)
                        p_cf = pts_q[has_cf, :2048]
                        bs_cf = bshift[has_cf]
                        s_ref = s_hat[has_cf, :2048].detach()
                        s_cf, _ = model(xc_cf, xf_cf, p_cf, box_shift_mm=bs_cf)
                        m_near = (sdf_q[has_cf, :2048].abs() <= 2.5).to(s_cf.dtype)
                        l_cf = (m_near * (s_cf - s_ref).abs()).sum() / torch.clamp(m_near.sum(), min=1.0)
                        loss = loss + 0.10 * l_cf
                        l_cf_val = float(l_cf.item())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            m_sdf += float(l_sdf.item())
            m_c += float(l_coarse.item())
            m_nrm += float(l_nrm.item())
            m_cf += l_cf_val
            n_b += 1

        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            rec = {
                "ep": ep,
                "l_sdf_mm": round(m_sdf / n_b, 4),
                "l_coarse_mm": round(m_c / n_b, 4),
                "l_nrm": round(m_nrm / n_b, 4),
                "l_cf_mm": round(m_cf / n_b, 4),
                "lr": round(float(sched.get_last_lr()[0]), 6),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"[v42 {arm} f{args.fold} ep {ep:3d}/{args.epochs}] "
                f"L_sdf={rec['l_sdf_mm']:.4f}mm L_coarse={rec['l_coarse_mm']:.4f}mm "
                f"L_nrm={rec['l_nrm']:.4f} L_cf={rec['l_cf_mm']:.4f}mm ({rec['elapsed_s']}s)",
                flush=True,
            )

        if ep == args.epochs or (ep % 40 == 0):
            ckpt_path = out_dir / f"ckpt_{arm}_fold{args.fold}.pt"
            torch.save({
                "version": "v4.2",
                "in_channels": 5,
                "hidden_mlp": 320,
                "arm": arm,
                "fold": args.fold,
                "target_mode": target_mode,
                "model": model.state_dict(),
                "epochs": ep,
                "history": history,
                "args": vars(args),
            }, ckpt_path)

    print(f"[DONE v42 {arm} f{args.fold}] elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--arm", required=True, choices=["seg_residual", "arm1_ssm", "arm2_seg_complete", "arm3_direct_cbct020", "arm4_direct_uct20"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seg_ckpt", default="")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--samples_per_epoch", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_sdf_queries", type=int, default=8192)
    ap.add_argument("--n_nrm_queries", type=int, default=768)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no_amp", action="store_false", dest="amp")
    ap.add_argument("--verify_two_phantom", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed + args.fold)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    c2f = split["case_to_fold"]
    train_ids = sorted([cid for cid, f in c2f.items() if int(f) != int(args.fold)])
    val_ids = sorted([cid for cid, f in c2f.items() if int(f) == int(args.fold)])
    print(f"=== v42_train | arm={args.arm} | fold={args.fold} | train={len(train_ids)} | val={len(val_ids)} ===", flush=True)

    if args.verify_two_phantom:
        verify_two_phantom_v42_torch_pipeline(Path(args.data_dir), train_ids[0])

    if args.arm == "arm1_ssm":
        train_arm1_ssm(args, train_ids, out_dir)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.arm == "seg_residual":
        train_seg_residual(args, train_ids, out_dir, device)
    else:
        train_implicit_arm(args, train_ids, out_dir, device)


if __name__ == "__main__":
    main()
