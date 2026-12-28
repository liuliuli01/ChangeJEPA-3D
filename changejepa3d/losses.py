"""Core Losses and QR-Orthonormal RO-HOS Head for ChangeJEPA-3D (Sections III-C & III-D).

Includes:
  - `DualSIGRegLoss`: Joint characteristic-function Gaussian matching (M=128 projections, Q=17 nodes).
  - `ProtocolDeadZoneLoss`: Shear-weighted dead-zone invariance on uninjected blocks (eps_dz=0.05).
  - `VolumeMonotoneLesionShiftLoss`: Inverse-square-root micro-lesion margin loss (omega in [1, 6]).
  - `CollarNeutralROHOSHead`: QR-orthonormal hyperspherical partial-label supervision preserving
    chronic-to-emerging logit ratios across 2 mm ambiguous collars (Proposition 2).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualSIGRegLoss(nn.Module):
    """Joint Epps-Pulley Sketched Isotropic Gaussian Regularization on [z_path; z_acq] (Eq. 8)."""

    def __init__(
        self,
        num_projections: int = 128,
        num_quadrature_nodes: int = 17,
        t_max: float = 3.0,
        weight_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_projections = num_projections
        t_grid = torch.linspace(-t_max, t_max, steps=num_quadrature_nodes, dtype=torch.float32)
        dt = float(t_grid[1] - t_grid[0])
        weights = (
            torch.exp(-0.5 * (t_grid / weight_sigma) ** 2)
            / (math.sqrt(2.0 * math.pi) * weight_sigma)
            * dt
        )
        target_cf = torch.exp(-0.5 * t_grid**2)
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("quad_weights", weights)
        self.register_buffer("target_cf", target_cf)

    def forward(self, z_path: torch.Tensor, z_acq: torch.Tensor) -> torch.Tensor:
        z_joint = torch.cat([z_path.float(), z_acq.float()], dim=-1)
        bsz, dim = z_joint.shape
        if bsz < 4:
            return z_joint.new_zeros(())

        dirs = F.normalize(
            torch.randn(dim, self.num_projections, device=z_joint.device, dtype=torch.float32),
            p=2,
            dim=0,
        )
        phases = (z_joint @ dirs).unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        emp_real = torch.cos(phases).mean(dim=0)
        emp_imag = torch.sin(phases).mean(dim=0)

        diff_sq = (emp_real - self.target_cf.view(1, -1)) ** 2 + emp_imag**2
        ep_per_proj = (diff_sq * self.quad_weights.view(1, -1)).sum(dim=-1)

        mean_pen = z_joint.mean(dim=0).pow(2).mean()
        std_pen = (torch.sqrt(z_joint.var(dim=0, unbiased=False) + 1e-4) - 1.0).pow(2).mean()
        return ep_per_proj.mean() + 0.25 * (mean_pen + std_pen)


class ProtocolDeadZoneLoss(nn.Module):
    """Shear-weighted dead-zone invariance on uninjected blocks c_u in {0, 2} (Eq. 5)."""

    def __init__(self, eps_dz: float = 0.05) -> None:
        super().__init__()
        self.eps_dz = eps_dz

    def forward(
        self,
        delta_z_path: torch.Tensor,
        is_deadzone_mask: torch.Tensor,
        w_reg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not torch.any(is_deadzone_mask):
            return delta_z_path.new_zeros(())
        dz = delta_z_path.float()[is_deadzone_mask]
        norms = torch.linalg.vector_norm(dz, ord=2, dim=-1)
        hinge = F.relu(norms - self.eps_dz).pow(2)
        if w_reg is not None:
            weights = w_reg.float()[is_deadzone_mask]
            return (weights * hinge).sum() / (weights.sum() + 1e-6)
        return hinge.mean()


class VolumeMonotoneLesionShiftLoss(nn.Module):
    """Inverse-square-root volume-weighted directional plaque margin loss on S^{d_p-1} (Eq. 6)."""

    def __init__(
        self,
        gamma_min: float = 0.25,
        kappa_v: float = 0.50,
        max_weight: float = 6.0,
    ) -> None:
        super().__init__()
        self.gamma_min = gamma_min
        self.kappa_v = kappa_v
        self.max_weight = max_weight

    def compute_weights(self, nu_lesion: torch.Tensor) -> torch.Tensor:
        nu = nu_lesion.float().clamp(min=1e-4, max=1.0)
        return torch.clamp(nu.pow(-0.5), min=1.0, max=self.max_weight)

    def compute_margins(self, nu_lesion: torch.Tensor) -> torch.Tensor:
        nu = nu_lesion.float().clamp(min=1e-4, max=1.0)
        return self.gamma_min + self.kappa_v * nu.pow(1.0 / 3.0)

    def forward(
        self,
        delta_z_path: torch.Tensor,
        nu_lesion: torch.Tensor,
        is_lesion_mask: torch.Tensor,
        canonical_lesion_dir: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.any(is_lesion_mask):
            return delta_z_path.new_zeros(())

        dz = delta_z_path.float()[is_lesion_mask]
        nu = nu_lesion.float()[is_lesion_mask].clamp(min=1e-4, max=1.0)
        u_les = F.normalize(canonical_lesion_dir.float(), p=2, dim=0)

        omega = self.compute_weights(nu)
        gamma = self.compute_margins(nu)
        proj = dz @ u_les
        dir_hinge = F.relu(gamma - proj).pow(2)

        norms = torch.linalg.vector_norm(dz, ord=2, dim=-1)
        cos_align = 1.0 - (proj / (norms + 1e-6))
        weighted = omega * (dir_hinge + 0.15 * cos_align)
        return weighted.sum() / (omega.sum() + 1e-6)


class CollarNeutralROHOSHead(nn.Module):
    """QR-Orthonormal Multi-Scale Hyperspherical Partial-Label Head (RO-HOS, Section III-D & Prop. 2).

    Supervises voxel-scale encoder features (via a discardable 3x3x3 GroupNorm-SiLU neck) and
    block-scale z_path features against independent reduced-QR orthonormal prototype triads
    {w_0 (healthy), w_1 (chronic), w_2 (emerging)}. Ambiguous 2 mm L2 collars {1, 2} minimize
    softplus(ell_0), whose ambient gradient is orthogonal to w_2 - w_1 and whose spherical tangent
    step scales ell_1 and ell_2 by the same positive scalar.
    """

    def __init__(self, dec_dim: int = 24, d_path: int = 128, tau: float = 0.22, omega_max: float = 6.0) -> None:
        super().__init__()
        self.tau = tau
        self.omega_max = omega_max
        self.enc_neck = nn.Sequential(
            nn.Conv3d(dec_dim + 48, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.proto_vox = nn.Parameter(torch.randn(3, 32))
        self.proto_lat = nn.Parameter(torch.randn(3, d_path))
        self.reorthogonalize_()

    @torch.no_grad()
    def reorthogonalize_(self) -> None:
        for p in (self.proto_vox, self.proto_lat):
            q, _ = torch.linalg.qr(p.data.float().T, mode="reduced")
            p.data.copy_(q.T.to(p.dtype))

    def _compute_set_loss(
        self,
        feat_norm: torch.Tensor,
        proto_orth: torch.Tensor,
        state_code: torch.Tensor,
        pos_w: float = 4.5,
        vox_omega: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid = state_code >= 0
        if not valid.any():
            return feat_norm.sum() * 0.0

        g = feat_norm[valid]
        sc = state_code[valid]
        cos3 = (g @ proto_orth.T) / self.tau

        losses = torch.zeros(g.shape[0], device=g.device, dtype=torch.float32)
        weights = torch.ones(g.shape[0], device=g.device, dtype=torch.float32)

        for k_cls, w_val in ((0, 1.0), (1, 2.0), (2, pos_w)):
            m_k = sc == k_cls
            if m_k.any():
                losses[m_k] = F.cross_entropy(
                    cos3[m_k], torch.full((int(m_k.sum()),), k_cls, device=g.device), reduction="none"
                )
                weights[m_k] = vox_omega[valid][m_k] if (k_cls == 2 and vox_omega is not None) else w_val

        # Collar {1, 2}: healthy-repulsion barrier softplus(ell_0) -> preserves ell_1 : ell_2 ratio
        m_col = sc == 3
        if m_col.any():
            losses[m_col] = F.softplus(cos3[m_col, 0])
            weights[m_col] = 2.0

        # Non-emerging {0, 1} (WMH class-2 / uninjected L0): emerging-logit repulsion softplus(ell_2)
        m_c2 = sc == 4
        if m_c2.any():
            losses[m_c2] = F.softplus(cos3[m_c2, 2])
            weights[m_c2] = 1.5

        return (losses * weights).sum() / (weights.sum() + 1e-6)

    def forward(
        self,
        e_fine: torch.Tensor,
        tok_s4: torch.Tensor,
        zp_grid: torch.Tensor,
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        bsz, _, dz, hy, wx = e_fine.shape
        s4_up = F.interpolate(tok_s4[:, :48].float(), size=(dz, hy, wx), mode="trilinear", align_corners=False)
        neck_f = F.normalize(self.enc_neck(torch.cat([e_fine.float(), s4_up], dim=1)), p=2, dim=1, eps=1e-6)
        zp_n = F.normalize(zp_grid.float(), p=2, dim=-1, eps=1e-6)

        w_vox = torch.linalg.qr(self.proto_vox.float().T, mode="reduced")[0].T
        w_lat = torch.linalg.qr(self.proto_lat.float().T, mode="reduced")[0].T

        loss_total = neck_f.new_zeros(())
        for bi, ont in enumerate(batch["ont_types"]):
            bm_v = batch["bm"][bi] > 0.5
            y1_v = batch["y1"][bi]
            y2_v = batch["y2"][bi]
            inj_v = batch["inj_mask"][bi, 0] > 0.5

            sc_vox = torch.full((dz, hy, wx), -1, dtype=torch.long, device=e_fine.device)
            if ont == "L1":
                is_new = inj_v & bm_v
                is_chr = (y2_v == 1) & (~is_new) & bm_v
                is_c2 = (y2_v == 2) & (~is_new) & (~is_chr) & bm_v
                is_bg = (~is_new) & (~is_chr) & (~is_c2) & bm_v
                sc_vox[is_bg] = 0
                sc_vox[is_chr] = 1
                sc_vox[is_c2] = 4
                sc_vox[is_new] = 2
            elif ont == "L2":
                dil2_y1 = F.max_pool3d((y1_v == 1)[None, None].float(), kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
                delta_clean = batch["f2_clean"][bi] - batch["f1_clean"][bi]
                iso_new = (y2_v == 1) & (~dil2_y1) & (delta_clean > 0.22) & bm_v
                is_new = (inj_v | iso_new) & bm_v

                ero1_y1 = 1.0 - F.max_pool3d(1.0 - (y1_v == 1)[None, None].float(), kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
                ero1_y2 = 1.0 - F.max_pool3d(1.0 - (y2_v == 1)[None, None].float(), kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
                is_chr = ((ero1_y1 & ero1_y2) | ((y1_v == 1) & (y2_v == 0))) & (~is_new) & bm_v
                is_col = (y2_v == 1) & (~is_new) & (~is_chr) & bm_v
                is_bg = (~is_new) & (~is_chr) & (~is_col) & bm_v
                sc_vox[is_bg] = 0
                sc_vox[is_chr] = 1
                sc_vox[is_col] = 3
                sc_vox[is_new] = 2
            else:
                is_new = inj_v & bm_v
                sc_vox[(~is_new) & bm_v] = 4
                sc_vox[is_new] = 2

            n_new_vox = float((sc_vox == 2).sum().item())
            w_micro = min(self.omega_max, max(1.0, (max(n_new_vox, 1.0) / 64.0) ** -0.5)) * 3.0
            vox_w = torch.full_like(sc_vox, w_micro, dtype=torch.float32)

            has_2 = F.max_pool3d((sc_vox == 2)[None, None].float(), 4, 4)[0, 0] > 0.5
            has_3 = F.max_pool3d((sc_vox == 3)[None, None].float(), 4, 4)[0, 0] > 0.5
            has_1 = F.max_pool3d((sc_vox == 1)[None, None].float(), 4, 4)[0, 0] > 0.5
            has_0 = F.max_pool3d((sc_vox == 0)[None, None].float(), 4, 4)[0, 0] > 0.5
            bm_b = F.max_pool3d(bm_v[None, None].float(), 4, 4)[0, 0] > 0.5

            sc_blk = torch.full((dz // 4, hy // 4, wx // 4), -1, dtype=torch.long, device=e_fine.device)
            sc_blk[bm_b & has_0 & (~has_1) & (~has_3) & (~has_2)] = 0
            sc_blk[bm_b & has_1 & (~has_3) & (~has_2)] = 1
            sc_blk[bm_b & has_3 & (~has_2)] = 3
            sc_blk[bm_b & has_2] = 2

            g_vox = neck_f[bi].permute(1, 2, 3, 0).reshape(-1, 32)
            lv = self._compute_set_loss(g_vox, w_vox, sc_vox.reshape(-1), pos_w=4.0, vox_omega=vox_w.reshape(-1))
            lb = self._compute_set_loss(zp_n[bi], w_lat, sc_blk.reshape(-1), pos_w=4.5)
            loss_total = loss_total + (0.55 * lv + 0.45 * lb)

        return loss_total / float(bsz)
