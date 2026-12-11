#!/usr/bin/env python3
"""MicroCrown and Comparator Network Architectures.

Implements:
  - DualScaleDirectImplicitNetV2 (MicroCrown / CBCT-supervised / two-stage segmentation backbone):
      * 5-channel dual-scale input: [cbct_norm, local_dog_1p5mm, z/10, r/10, fov_valid]
      * Coarse branch (64^3, 32 mm FOV): 3D ResUNet predicting global context and 32^3 s_coarse(x)
      * Fine branch (96^3, 24 mm FOV, centered at z=+2.5 mm): multi-scale 3D ResEncoder
      * Residual implicit decoder: 3-block residual MLP (width 320) + 4-band cylindrical Fourier PE
      * Exact parameter count: 10,748,370 (10.75M)
  - auxiliary segmentation: 3D residual U-Net frontend used by two-stage segmentation, PCA-SSM and DeepSDF
  - FoldPCASSMBaseline: per-tooth-class 20-mode Micro-CT SDF statistical shape prior baseline
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if (c % 8 == 0) else (4 if (c % 4 == 0) else 1)
    return nn.GroupNorm(g, c)


class ResBlock3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(out_c)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_c, out_c, kernel_size=1, stride=stride, bias=False), _gn(out_c))
            if (in_c != out_c or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


def sample_3d_trilinear(vol: torch.Tensor, pts_norm_xyz: torch.Tensor) -> torch.Tensor:
    """Sample (B, C, X, Y, Z) at normalized coords pts_norm_xyz in [-1, 1]^3 -> (B, Q, C).

    CRITICAL PyTorch grid_sample convention:
      For 5D input (B, C, D, H, W) where our tensors store axes as (X, Y, Z):
      grid[..., 0] indexes W (= Z), grid[..., 1] indexes H (= Y), grid[..., 2] indexes D (= X).
      Therefore grid = pts_norm_xyz.flip(-1).
    """
    B, Q, _ = pts_norm_xyz.shape
    grid = pts_norm_xyz.flip(-1).view(B, Q, 1, 1, 3)
    out = F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.view(B, vol.shape[1], Q).transpose(1, 2).contiguous()


class DualScaleDirectImplicitNetV2(nn.Module):
    COARSE_CENTER = (0.0, 0.0, 0.0)
    COARSE_HALF = 16.0
    FINE_CENTER = (0.0, 0.0, 2.5)
    FINE_HALF = 12.0

    def __init__(self, in_channels: int = 5, hidden_mlp: int = 320):
        super().__init__()
        # Coarse branch (64^3 -> 32^3 -> 16^3 -> 8^3 -> 16^3 -> 32^3)
        self.c_e0 = ResBlock3D(in_channels, 32, stride=1)
        self.c_e1 = ResBlock3D(32, 64, stride=2)
        self.c_e2 = ResBlock3D(64, 128, stride=2)
        self.c_e3 = ResBlock3D(128, 192, stride=2)
        self.c_bot = ResBlock3D(192, 192, stride=1)
        self.c_d2 = ResBlock3D(192 + 128, 112, stride=1)
        self.c_d1 = ResBlock3D(112 + 64, 64, stride=1)
        self.c_sdf_head = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv3d(32, 1, kernel_size=1),
        )
        self.c_glob_proj = nn.Sequential(
            nn.Linear(192, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 112),
            nn.SiLU(inplace=True),
        )

        # Fine multi-scale branch (96^3 -> 48^3 -> 24^3 -> 12^3)
        self.f_e0 = ResBlock3D(in_channels, 32, stride=1)
        self.f_e1 = ResBlock3D(32, 64, stride=2)
        self.f_e2 = ResBlock3D(64, 128, stride=2)
        self.f_e3 = ResBlock3D(128, 160, stride=2)
        self.f_e3b = ResBlock3D(160, 160, stride=1)

        # Shared continuous residual implicit decoder
        # fine (32+64+128+160=384) + coarse (64+112=176) + raw (in_channels) + s_coarse (1) + cyl_pe (18)
        dec_in = 384 + 176 + in_channels + 1 + 18
        self.dec_in = nn.Sequential(nn.Linear(dec_in, hidden_mlp), nn.SiLU(inplace=True))
        self.dec_b1 = nn.Sequential(nn.Linear(hidden_mlp, hidden_mlp), nn.SiLU(inplace=True), nn.Linear(hidden_mlp, hidden_mlp))
        self.dec_b2 = nn.Sequential(nn.Linear(hidden_mlp, hidden_mlp), nn.SiLU(inplace=True), nn.Linear(hidden_mlp, hidden_mlp))
        self.dec_b3 = nn.Sequential(nn.Linear(hidden_mlp, hidden_mlp), nn.SiLU(inplace=True), nn.Linear(hidden_mlp, hidden_mlp))
        self.dec_act = nn.SiLU(inplace=True)
        self.dec_out = nn.Linear(hidden_mlp, 1)
        nn.init.zeros_(self.dec_out.bias)
        nn.init.normal_(self.dec_out.weight, mean=0.0, std=0.01)

    def encode(self, x_coarse: torch.Tensor, x_fine: torch.Tensor) -> dict:
        c0 = self.c_e0(x_coarse)
        c1 = self.c_e1(c0)
        c2 = self.c_e2(c1)
        c3 = self.c_bot(self.c_e3(c2))
        c_glob = self.c_glob_proj(c3.mean(dim=(2, 3, 4)))

        u2 = F.interpolate(c3, size=c2.shape[2:], mode="trilinear", align_corners=True)
        d2 = self.c_d2(torch.cat([u2, c2], dim=1))
        u1 = F.interpolate(d2, size=c1.shape[2:], mode="trilinear", align_corners=True)
        d1 = self.c_d1(torch.cat([u1, c1], dim=1))
        s_coarse_grid = self.c_sdf_head(d1)

        f0 = self.f_e0(x_fine)
        f1 = self.f_e1(f0)
        f2 = self.f_e2(f1)
        f3 = self.f_e3b(self.f_e3(f2))

        return {
            "x_fine": x_fine,
            "s_coarse_grid": s_coarse_grid,
            "c_feat": d1,
            "c_glob": c_glob,
            "f0": f0,
            "f1": f1,
            "f2": f2,
            "f3": f3,
        }

    def decode(
        self,
        feats: dict,
        pts_prompt_mm: torch.Tensor,
        box_shift_mm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Q, _ = pts_prompt_mm.shape
        device = pts_prompt_mm.device

        pts_box = pts_prompt_mm if box_shift_mm is None else (pts_prompt_mm - box_shift_mm.unsqueeze(1))
        c_ctr = torch.tensor(self.COARSE_CENTER, device=device, dtype=pts_prompt_mm.dtype).view(1, 1, 3)
        f_ctr = torch.tensor(self.FINE_CENTER, device=device, dtype=pts_prompt_mm.dtype).view(1, 1, 3)
        pts_c_norm = (pts_box - c_ctr) / float(self.COARSE_HALF)
        pts_f_norm = (pts_box - f_ctr) / float(self.FINE_HALF)

        s_c = sample_3d_trilinear(feats["s_coarse_grid"], pts_c_norm).squeeze(-1)
        fc = sample_3d_trilinear(feats["c_feat"], pts_c_norm)
        ff0 = sample_3d_trilinear(feats["f0"], pts_f_norm)
        ff1 = sample_3d_trilinear(feats["f1"], pts_f_norm)
        ff2 = sample_3d_trilinear(feats["f2"], pts_f_norm)
        ff3 = sample_3d_trilinear(feats["f3"], pts_f_norm)
        x_raw = sample_3d_trilinear(feats["x_fine"], pts_f_norm)

        axial = pts_prompt_mm[..., 2:3] / 10.0
        radial = torch.sqrt(pts_prompt_mm[..., 0:1] ** 2 + pts_prompt_mm[..., 1:2] ** 2 + 1e-8) / 10.0
        cyl = torch.cat([axial, radial], dim=-1)
        pe_list = [cyl]
        for freq in (1.0, 2.0, 4.0, 8.0):
            ang = cyl * (freq * math.pi)
            pe_list.append(torch.sin(ang))
            pe_list.append(torch.cos(ang))
        cyl_pe = torch.cat(pe_list, dim=-1)

        c_glob_exp = feats["c_glob"].unsqueeze(1).expand(B, Q, -1)
        h_in = torch.cat([ff0, ff1, ff2, ff3, fc, c_glob_exp, x_raw, s_c.unsqueeze(-1), cyl_pe], dim=-1)
        h = self.dec_in(h_in)
        h = self.dec_act(h + self.dec_b1(h))
        h = self.dec_act(h + self.dec_b2(h))
        h = self.dec_act(h + self.dec_b3(h))
        r = self.dec_out(h).squeeze(-1)
        return s_c + r, s_c

    def forward(
        self,
        x_coarse: torch.Tensor,
        x_fine: torch.Tensor,
        pts_prompt_mm: torch.Tensor,
        box_shift_mm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.encode(x_coarse, x_fine)
        return self.decode(feats, pts_prompt_mm, box_shift_mm=box_shift_mm)

    def estimate_normals_fd(
        self,
        feats: dict,
        pts_prompt_mm: torch.Tensor,
        eps_mm: float = 0.08,
        box_shift_mm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Q, _ = pts_prompt_mm.shape
        device, dtype = pts_prompt_mm.device, pts_prompt_mm.dtype
        offsets = torch.tensor(
            [
                [eps_mm, 0.0, 0.0], [-eps_mm, 0.0, 0.0],
                [0.0, eps_mm, 0.0], [0.0, -eps_mm, 0.0],
                [0.0, 0.0, eps_mm], [0.0, 0.0, -eps_mm],
            ],
            device=device,
            dtype=dtype,
        )
        pts_shift = (pts_prompt_mm.unsqueeze(2) + offsets.view(1, 1, 6, 3)).view(B, Q * 6, 3)
        s_shift, _ = self.decode(feats, pts_shift, box_shift_mm=box_shift_mm)
        s_shift = s_shift.view(B, Q, 6)
        gx = (s_shift[..., 0] - s_shift[..., 1]) / (2.0 * eps_mm)
        gy = (s_shift[..., 2] - s_shift[..., 3]) / (2.0 * eps_mm)
        gz = (s_shift[..., 4] - s_shift[..., 5]) / (2.0 * eps_mm)
        grad = torch.stack([gx, gy, gz], dim=-1)
        return grad / torch.clamp(torch.linalg.norm(grad, dim=-1, keepdim=True), min=1e-6)




class FoldPCASSMBaseline:
    """PCA-SSM statistical shape model baseline.

    Fits a fold-specific tooth-class PCA model over canonical 96^3 20 um uCT SDFs strictly from
    the current training fold. At test time, optimizes (yaw angle, 3D translation, isotropic scale,
    and K=20 PCA coefficients) strictly against the observed residual surface points (no GT defect mask!).
    """

    def __init__(self, n_modes: int = 20):
        self.n_modes = int(n_modes)
        self.models: Dict[int, dict] = {}

    def fit_from_training_fold(self, train_sdfs_by_class: Dict[int, np.ndarray]):
        """train_sdfs_by_class[cls_id]: (N_c, 96, 96, 96) float32 canonical SDFs."""
        for cls_id, arr in train_sdfs_by_class.items():
            # Downsample 96^3 -> 48^3 (0.50 mm) for crisp, fast GPU PCA fitting & full-resolution trilinear upsampling
            arr48 = arr[:, ::2, ::2, ::2].reshape(len(arr), -1).astype(np.float32)
            mean = arr48.mean(axis=0)
            centered = arr48 - mean[None, :]
            # Thin SVD on (N_c, 48^3)
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            k = min(self.n_modes, len(s))
            std_k = s[:k] / math.sqrt(max(len(arr) - 1, 1))
            basis = vt[:k].reshape(k, 48, 48, 48).astype(np.float32)
            self.models[int(cls_id)] = {
                "mean": mean.reshape(48, 48, 48).astype(np.float32),
                "basis": basis,
                "std": std_k.astype(np.float32),
            }

    def save(self, path: str):
        payload = {}
        for cls_id, d in self.models.items():
            payload[f"c{cls_id}_mean"] = d["mean"]
            payload[f"c{cls_id}_basis"] = d["basis"]
            payload[f"c{cls_id}_std"] = d["std"]
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str) -> "FoldPCASSMBaseline":
        obj = cls()
        d = np.load(path)
        for cls_id in (0, 1, 2):
            if f"c{cls_id}_mean" in d:
                obj.models[cls_id] = {
                    "mean": d[f"c{cls_id}_mean"].astype(np.float32),
                    "basis": d[f"c{cls_id}_basis"].astype(np.float32),
                    "std": d[f"c{cls_id}_std"].astype(np.float32),
                }
        return obj

    def fit_residual_points(
        self,
        res_surf_pts_prompt_mm: np.ndarray,
        tooth_class_id: int,
        device: torch.device,
        n_yaw_init: int = 8,
        n_steps: int = 90,
    ) -> Tuple[np.ndarray, dict]:
        """Fit class-specific PCA-SSM to observed residual surface points (in prompt frame mm).
        Returns predicted 96^3 SDF grid in prompt fine box (center=[0,0,2.5], half=12.0 mm).
        """
        m = self.models[int(tooth_class_id)]
        mean_t = torch.from_numpy(m["mean"]).to(device)         # (48, 48, 48)
        basis_t = torch.from_numpy(m["basis"]).to(device)       # (K, 48, 48, 48)
        std_t = torch.from_numpy(m["std"]).to(device)           # (K,)
        K = basis_t.shape[0]

        pts = torch.from_numpy(res_surf_pts_prompt_mm.astype(np.float32)).to(device)  # (P, 3)
        if len(pts) > 3000:
            idx = torch.linspace(0, len(pts) - 1, 3000, device=device).long()
            pts = pts[idx]

        # Canonical SSM grid spans [-12, +12] mm centered at [0, 0, 2.5] mm
        ctr = torch.tensor([0.0, 0.0, 2.5], device=device)

        def _query_sdf(sdf_48: torch.Tensor, p_ssm: torch.Tensor) -> torch.Tensor:
            gn = ((p_ssm - ctr) / 12.0).flip(-1).view(1, -1, 1, 1, 3)
            val = F.grid_sample(sdf_48.view(1, 1, 48, 48, 48), gn, mode="bilinear", padding_mode="border", align_corners=True)
            return val.view(-1)

        # 1. Coarse multi-start yaw + scale search on mean shape (handles arbitrary 0-360 deg axial rotation!)
        best_yaw = 0.0
        best_loss = 1e9
        for ang in np.linspace(0.0, 2.0 * np.pi, n_yaw_init, endpoint=False):
            ca, sa = math.cos(ang), math.sin(ang)
            R = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], device=device)
            p_rot = pts @ R.T
            with torch.no_grad():
                d_val = _query_sdf(mean_t, p_rot)
                # Huber-like robust residual fit (tolerates residual cavity floor points inside tooth!)
                # Points on surviving outer wall have sdf ~ 0; cavity floor points sit INSIDE intact tooth (sdf < 0).
                # Asymmetric penalty: penalize exterior outliers strongly, tolerate interior floor gently!
                loss = torch.mean(torch.where(d_val > 0.0, d_val.abs(), 0.35 * d_val.abs())).item()
            if loss < best_loss:
                best_loss = loss
                best_yaw = float(ang)

        # 2. Continuous Adam refinement of (yaw, trans, log_scale, z_pca)
        yaw = torch.tensor(best_yaw, device=device, requires_grad=True)
        trans = torch.zeros(3, device=device, requires_grad=True)
        log_sc = torch.tensor(0.0, device=device, requires_grad=True)
        z_pca = torch.zeros(K, device=device, requires_grad=True)

        opt = torch.optim.Adam([
            {"params": [yaw, trans, log_sc], "lr": 0.04},
            {"params": [z_pca], "lr": 0.08},
        ])
        for _ in range(n_steps):
            opt.zero_grad()
            ca, sa = torch.cos(yaw), torch.sin(yaw)
            sc = torch.exp(torch.clamp(log_sc, -0.30, 0.30))
            px = (pts[:, 0] - trans[0]) / sc
            py = (pts[:, 1] - trans[1]) / sc
            pz = (pts[:, 2] - trans[2]) / sc
            p_ssm = torch.stack([ca * px - sa * py, sa * px + ca * py, pz], dim=-1)
            sdf_cur = mean_t + torch.einsum("k,kxyz->xyz", z_pca * std_t, basis_t)
            d_val = _query_sdf(sdf_cur, p_ssm) * sc
            # Robust Huber + asymmetric interior tolerance (cavity floor sits inside intact shape)
            hub = F.smooth_l1_loss(d_val, torch.zeros_like(d_val), beta=0.4, reduction="none")
            w_asym = torch.where(d_val >= -0.15, torch.ones_like(d_val), torch.full_like(d_val, 0.25))
            loss = (hub * w_asym).mean() + 0.025 * torch.mean(z_pca ** 2) + 0.02 * (trans ** 2).sum()
            loss.backward()
            opt.step()

        # 3. Render fitted SSM SDF onto the prompt 96^3 fine grid (center=[0,0,2.5], half=12.0)
        with torch.no_grad():
            ca, sa = torch.cos(yaw), torch.sin(yaw)
            sc = torch.exp(torch.clamp(log_sc, -0.30, 0.30))
            sdf_final = mean_t + torch.einsum("k,kxyz->xyz", z_pca * std_t, basis_t)
            c1 = torch.linspace(-12.0, 12.0, 96, device=device)
            gx, gy, gz = torch.meshgrid(c1, c1, c1 + 2.5, indexing="ij")
            px = (gx - trans[0]) / sc
            py = (gy - trans[1]) / sc
            pz = (gz - trans[2]) / sc
            p_ssm_g = torch.stack([ca * px - sa * py, sa * px + ca * py, pz], dim=-1)
            gn = ((p_ssm_g - ctr) / 12.0).flip(-1).unsqueeze(0)  # (1, 96, 96, 96, 3)
            sdf_96 = F.grid_sample(
                sdf_final.view(1, 1, 48, 48, 48), gn, mode="bilinear", padding_mode="border", align_corners=True
            ).view(96, 96, 96) * sc
        return sdf_96.cpu().numpy().astype(np.float32), {
            "yaw": float(yaw.item()),
            "scale": float(sc.item()),
            "trans": trans.detach().cpu().numpy().tolist(),
        }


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
