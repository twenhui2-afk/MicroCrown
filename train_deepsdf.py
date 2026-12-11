#!/usr/bin/env python3
"""Train auto-decoder DeepSDF comparator on identical Micro-CT query banks (1,200 epochs).

Evaluation across all cohorts (internal, multicenter in vivo, deduplicated public
CBCT-IOS and root-anchor perturbations) is performed by the unified evaluator `eval_v52.py`
using full 3D SO(3) pose + 160^3 marching-cubes extraction without auxiliary U-Net segmentation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from microcrown.models import DeepSDFAutoDecoder, SDF_CLAMP_MM


def train_deepsdf(args, device: torch.device) -> None:
    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    fold_key = f"fold_{args.fold}"
    train_ids = sorted(split["folds"][fold_key]["train"]) if "folds" in split else sorted(split[fold_key]["train"])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pts_list, sdf_list, cls_list = [], [], []
    for cid in train_ids:
        npz = np.load(data_dir / "npz" / f"{cid}.npz", allow_pickle=True)
        pts_list.append(npz["pts_uct_mm"].astype(np.float32))
        sdf_list.append(np.clip(npz["sdf_uct_mm"].astype(np.float32), -SDF_CLAMP_MM, SDF_CLAMP_MM))
        cls_list.append(int(npz["tooth_class_id"]))

    n_shapes = len(train_ids)
    cls_t = torch.tensor(cls_list, dtype=torch.long, device=device)
    model = DeepSDFAutoDecoder(latent_dim=args.latent_dim, hidden_dim=512, num_layers=8, num_classes=3).to(device)
    latents = nn.Embedding(n_shapes, args.latent_dim).to(device)
    nn.init.normal_(latents.weight, mean=0.0, std=0.01)

    opt = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": args.lr_net},
            {"params": latents.parameters(), "lr": args.lr_lat},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_shapes)
        ep_loss = 0.0
        n_steps = 0
        for s0 in range(0, n_shapes, args.batch_size):
            idx = order[s0 : s0 + args.batch_size]
            b = len(idx)
            q_pts = np.empty((b, args.n_queries, 3), dtype=np.float32)
            q_sdf = np.empty((b, args.n_queries), dtype=np.float32)
            for bi, si in enumerate(idx):
                n_all = len(pts_list[si])
                sel = rng.choice(n_all, size=args.n_queries, replace=(n_all < args.n_queries))
                q_pts[bi] = pts_list[si][sel]
                q_sdf[bi] = sdf_list[si][sel]
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            z = latents(idx_t)
            pts_t = torch.from_numpy(q_pts).to(device)
            gt_t = torch.from_numpy(q_sdf).to(device)
            pred = model(z, cls_t[idx_t], pts_t)
            l_sdf = torch.mean(torch.abs(pred - gt_t))
            l_reg = args.reg_weight * torch.mean(torch.sum(z * z, dim=-1))
            loss = l_sdf + l_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if ep == 1 or ep % 100 == 0 or ep == args.epochs:
            print(f"[DeepSDF ep {ep:4d}/{args.epochs}] loss={ep_loss / max(n_steps, 1):.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    z_np = latents.weight.detach().cpu().numpy()
    ckpt = {
        "model": model.state_dict(),
        "latents": z_np,
        "train_ids": train_ids,
        "class_ids": cls_list,
        "latent_dim": args.latent_dim,
        "epochs": args.epochs,
        "fold": args.fold,
    }
    ckpt_path = out_dir / f"ckpt_arm5_deepsdf_fold{args.fold}.pt"
    torch.save(ckpt, ckpt_path)
    print(f"[SAVED] {ckpt_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DeepSDF auto-decoder comparator on Micro-CT query banks.")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_queries", type=int, default=4096)
    ap.add_argument("--latent_dim", type=int, default=128)
    ap.add_argument("--lr_net", type=float, default=5e-4)
    ap.add_argument("--lr_lat", type=float, default=1e-3)
    ap.add_argument("--reg_weight", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_deepsdf(args, device)


if __name__ == "__main__":
    main()
