"""ChangeJEPA-3D Unified Dual-Subspace Pre-Training Module, Predictor, OOD Sensor & Exporter.

Synchronized 1-to-1 with Section III of the IEEE TMI manuscript:
  - Supports `segres` (InstanceNorm3d), `attn` (GroupNorm), and `swin` (LayerNorm) in 5-ch or 3-ch mode.
  - `AcquisitionConditionedFiLMPredictor`: 4-register self-attention on visible context tokens only,
    conditioned on mean context acquisition shift (exact 0.0 masked-target information leakage).
  - Detached online shift observer `z_acq = psi_a(sg(h(u)))` + 3-way shift classifier & 4-D shift regressor.
  - 6-term total objective `L_total = L_pred + 0.35 L_dead + 0.45 L_les + 0.30 L_acq + 0.05 L_sig + 0.40 L_ont`.
  - `export_backbone_state_dict`: Discards EMA teacher, predictor, projectors, and RO-HOS neck (+0 extra params).
  - `AcquisitionOODSensor`: Empirical NAWM Mahalanobis protocol-shift detector under Ledoit-Wolf shrinkage.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_longitudinal_backbone, verify_and_export_state_dict
from .losses import (
    CollarNeutralROHOSHead,
    DualSIGRegLoss,
    ProtocolDeadZoneLoss,
    VolumeMonotoneLesionShiftLoss,
)


class FourierPositionalEncoding3D(nn.Module):
    """Continuous 3D Fourier Sincos Positional Encoding on [-1, 1]^3 -> 2-layer SiLU MLP."""

    def __init__(self, embed_dim: int = 192, num_bands: int = 4) -> None:
        super().__init__()
        self.num_bands = num_bands
        in_dim = 3 * (1 + 2 * num_bands)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * torch.pi
        self.register_buffer("freqs", freqs)

    def forward(
        self,
        grid_shape: Tuple[int, int, int],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        dp, hp, wp = grid_shape
        zz = torch.linspace(-1.0, 1.0, dp, device=device)
        yy = torch.linspace(-1.0, 1.0, hp, device=device)
        xx = torch.linspace(-1.0, 1.0, wp, device=device)
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        xyz = torch.stack([gz, gy, gx], dim=-1).view(1, dp * hp * wp, 3).expand(batch_size, -1, -1)

        angles = xyz.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
        feat = torch.cat([xyz, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)
        return self.proj(feat)


class AcquisitionConditionedFiLMPredictor(nn.Module):
    """Context-Only 4-Register FiLM Predictor (Eq. 4, exact 0.0 sensitivity to masked target voxels)."""

    def __init__(
        self,
        enc_dim: int = 336,
        pred_dim: int = 192,
        d_path: int = 128,
        d_acq: int = 64,
        num_heads: int = 6,
        num_registers: int = 4,
        use_film: bool = True,
    ) -> None:
        super().__init__()
        self.num_registers = num_registers
        self.use_film = use_film
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.pos_enc = FourierPositionalEncoding3D(embed_dim=pred_dim)
        if num_registers > 0:
            self.registers = nn.Parameter(torch.randn(1, num_registers, pred_dim) * 0.02)
        else:
            self.register_parameter("registers", None)
        self.mask_query_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)

        self.ctx_self_attn = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=num_heads,
            dim_feedforward=pred_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.target_cross_attn = nn.MultiheadAttention(
            embed_dim=pred_dim, num_heads=num_heads, batch_first=True
        )
        self.norm_q = nn.LayerNorm(pred_dim)
        self.norm_kv = nn.LayerNorm(pred_dim)

        self.film_gamma = nn.Linear(d_acq, pred_dim)
        self.film_beta = nn.Linear(d_acq, pred_dim)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(pred_dim),
            nn.Linear(pred_dim, pred_dim),
            nn.GELU(),
            nn.Linear(pred_dim, d_path),
        )

    def forward(
        self,
        h_tokens_masked: torch.Tensor,
        ctx_indices: torch.Tensor,
        tgt_indices: torch.Tensor,
        context_delta_z_acq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, d_enc, dp, hp, wp = h_tokens_masked.shape
        flat_h = h_tokens_masked.flatten(2).transpose(1, 2)
        pos_all = self.pos_enc((dp, hp, wp), bsz, h_tokens_masked.device)

        idx_ctx_h = ctx_indices.unsqueeze(-1).expand(-1, -1, d_enc)
        idx_ctx_p = ctx_indices.unsqueeze(-1).expand(-1, -1, pos_all.shape[-1])
        h_ctx = self.in_proj(torch.gather(flat_h, 1, idx_ctx_h)) + torch.gather(pos_all, 1, idx_ctx_p)

        if self.num_registers > 0 and self.registers is not None:
            regs = self.registers.expand(bsz, -1, -1)
            ctx_encoded = self.ctx_self_attn(torch.cat([regs, h_ctx], dim=1))[:, self.num_registers :, :]
        else:
            ctx_encoded = self.ctx_self_attn(h_ctx)

        idx_tgt_p = tgt_indices.unsqueeze(-1).expand(-1, -1, pos_all.shape[-1])
        q_tgt = self.mask_query_token.expand(bsz, tgt_indices.shape[1], -1) + torch.gather(pos_all, 1, idx_tgt_p)

        if self.use_film and context_delta_z_acq is not None:
            dza = context_delta_z_acq.unsqueeze(1) if context_delta_z_acq.dim() == 2 else context_delta_z_acq
            q_mod = (1.0 + self.film_gamma(dza)) * q_tgt + self.film_beta(dza)
        else:
            q_mod = q_tgt

        attn_out, _ = self.target_cross_attn(
            self.norm_q(q_mod), self.norm_kv(ctx_encoded), self.norm_kv(ctx_encoded), need_weights=False
        )
        return self.out_proj(q_mod + attn_out)


class AcquisitionOODSensor(nn.Module):
    """Empirical Acquisition-Subspace Mahalanobis OOD Indicator under Ledoit-Wolf Shrinkage (Corollary 1)."""

    def __init__(self, d_acq: int = 64, shrinkage: float = 0.05) -> None:
        super().__init__()
        self.d_acq = d_acq
        self.shrinkage = shrinkage
        self.register_buffer("mean", torch.zeros(d_acq, dtype=torch.float32))
        self.register_buffer("precision", torch.eye(d_acq, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, nawm_z_acq: torch.Tensor) -> None:
        x = nawm_z_acq.detach().float().reshape(-1, self.d_acq)
        mu = x.mean(dim=0)
        xc = x - mu
        cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
        trace_mean = torch.trace(cov) / self.d_acq
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * trace_mean * torch.eye(
            self.d_acq, device=x.device, dtype=torch.float32
        )
        prec = torch.linalg.inv(cov_reg + 1e-5 * torch.eye(self.d_acq, device=x.device))
        self.mean.copy_(mu)
        self.precision.copy_(prec)
        self.fitted.fill_(True)

    @torch.no_grad()
    def score_volume(self, nawm_z_acq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean_block_maha_sq, q90_token_maha_sq)` in explicit FP32."""
        if nawm_z_acq.dim() == 2:
            nawm_z_acq = nawm_z_acq.unsqueeze(0)
        z_f = nawm_z_acq.float()
        mu_f = self.mean.float()
        prec_f = self.precision.float()

        bar_z = z_f.mean(dim=1) - mu_f.unsqueeze(0)
        scan_maha = torch.einsum("bd,dk,bk->b", bar_z, prec_f, bar_z).clamp(min=0.0)

        tok_diff = z_f - mu_f.view(1, 1, -1)
        tok_sq = torch.einsum("bnd,dk,bnk->bn", tok_diff, prec_f, tok_diff).clamp(min=0.0)
        return scan_maha, torch.quantile(tok_sq, 0.90, dim=-1)


class ChangeJEPA3D(nn.Module):
    """Unified Stage-0 ChangeJEPA-3D Framework."""

    def __init__(
        self,
        arch: str = "segres",
        in_ch: int = 5,
        base_channels: int = 24,
        d_path: int = 128,
        d_acq: int = 64,
        eps_dz: float = 0.05,
        omega_max: float = 6.0,
        num_registers: int = 4,
        use_film: bool = True,
        lambda_dead: float = 0.35,
        lambda_les: float = 0.45,
        lambda_acq: float = 0.30,
        lambda_sig: float = 0.05,
        lambda_ont: float = 0.40,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.in_ch = in_ch
        self.d_path = d_path
        self.d_acq = d_acq
        self.lambda_dead = lambda_dead
        self.lambda_les = lambda_les
        self.lambda_acq = lambda_acq
        self.lambda_sig = lambda_sig
        self.lambda_ont = lambda_ont

        self.online_net = build_longitudinal_backbone(arch, in_ch=in_ch, base=base_channels)
        self.target_net = copy.deepcopy(self.online_net)
        for p in self.target_net.parameters():
            p.requires_grad = False

        enc_dim = self.online_net.token_dim
        dec_dim = self.online_net.dec_dim

        self.proj_path = nn.Sequential(
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.SiLU(),
            nn.Linear(enc_dim, d_path),
        )
        self.proj_acq = nn.Sequential(
            nn.Linear(enc_dim, enc_dim // 2),
            nn.LayerNorm(enc_dim // 2),
            nn.SiLU(),
            nn.Linear(enc_dim // 2, d_acq),
        )
        self.t_proj_path = copy.deepcopy(self.proj_path)
        self.t_proj_acq = copy.deepcopy(self.proj_acq)
        for p in list(self.t_proj_path.parameters()) + list(self.t_proj_acq.parameters()):
            p.requires_grad = False

        self.predictor = AcquisitionConditionedFiLMPredictor(
            enc_dim=enc_dim,
            pred_dim=192,
            d_path=d_path,
            d_acq=d_acq,
            num_heads=6,
            num_registers=num_registers,
            use_film=use_film,
        )
        self.acq_event_head = nn.Linear(d_acq, 3)
        self.acq_param_head = nn.Linear(d_acq, 4)

        self.sigreg = DualSIGRegLoss(num_projections=128, num_quadrature_nodes=17)
        self.dead_loss = ProtocolDeadZoneLoss(eps_dz=eps_dz)
        self.les_loss = VolumeMonotoneLesionShiftLoss(gamma_min=0.25, kappa_v=0.50, max_weight=omega_max)
        self.rohos_head = CollarNeutralROHOSHead(dec_dim=dec_dim, d_path=d_path, tau=0.22, omega_max=omega_max)
        self.ood_sensor = AcquisitionOODSensor(d_acq=d_acq)
        self.register_buffer("canonical_dir", F.normalize(torch.ones(d_path), dim=0))

    def project_tokens(
        self, tok: torch.Tensor, pp: nn.Module, pa: nn.Module, detach_acq: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, c, _, _, _ = tok.shape
        flat = tok.flatten(2).transpose(1, 2).reshape(-1, c)
        zp = pp(flat).view(bsz, -1, self.d_path)
        za = pa(flat.detach() if detach_acq else flat).view(bsz, -1, self.d_acq)
        return zp, za

    @torch.no_grad()
    def update_ema(self, beta: float) -> None:
        for po, pt in zip(self.online_net.parameters(), self.target_net.parameters()):
            pt.data.mul_(beta).add_(po.data, alpha=1.0 - beta)
        for po, pt in zip(self.proj_path.parameters(), self.t_proj_path.parameters()):
            pt.data.mul_(beta).add_(po.data, alpha=1.0 - beta)
        for po, pt in zip(self.proj_acq.parameters(), self.t_proj_acq.parameters()):
            pt.data.mul_(beta).add_(po.data, alpha=1.0 - beta)

    def forward_pretrain_step(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the 6-term ChangeJEPA-3D pre-training objective (Eq. 12) on a paired 48^3 batch."""
        x1 = batch["x_v1"]
        x2_m = batch["x_v2_masked"]
        x2_f = batch["x_v2_full"]

        with torch.no_grad():
            t_tok = self.target_net.forward_encoder_tokens(x1)
            zb_p1, zb_a1 = self.project_tokens(t_tok, self.t_proj_path, self.t_proj_acq, detach_acq=True)

        s_tok_m = self.online_net.forward_encoder_tokens(x2_m)
        s_tok_f, e_fine = self.online_net.forward_encoder_multiscale(x2_f)

        bsz, c_tok = s_tok_f.shape[0], s_tok_f.shape[1]
        flat_f = s_tok_f.flatten(2).transpose(1, 2).reshape(-1, c_tok)
        flat_m = s_tok_m.flatten(2).transpose(1, 2).reshape(-1, c_tok)
        zp2 = self.proj_path(flat_f).view(bsz, -1, self.d_path)
        za2 = self.proj_acq(flat_f.detach()).view(bsz, -1, self.d_acq)
        za_m = self.proj_acq(flat_m.detach()).view(bsz, -1, self.d_acq)

        # Strict context-only FiLM query modulation (exact 0.0 sensitivity to masked target cuboids)
        ctx_idx = batch["ctx_idx"]
        tgt_idx = batch["tgt_idx"]
        idx_ctx_a = ctx_idx.unsqueeze(-1).expand(-1, -1, self.d_acq)
        dza_ctx_mean = (
            torch.gather(za_m, 1, idx_ctx_a) - torch.gather(zb_a1.detach(), 1, idx_ctx_a)
        ).mean(dim=1)

        phat_tgt = self.predictor(s_tok_m, ctx_idx, tgt_idx, dza_ctx_mean)
        idx_tgt_p = tgt_idx.unsqueeze(-1).expand(-1, -1, self.d_path)
        zbar_tgt = torch.gather(zb_p1.detach(), 1, idx_tgt_p)
        p_diff = (F.normalize(phat_tgt.float(), dim=-1) - F.normalize(zbar_tgt.float(), dim=-1)).pow(2).sum(dim=-1)
        w_t = torch.gather(batch["w_reg"].float(), 1, tgt_idx)
        loss_pred = (w_t * p_diff).sum() / (w_t.sum() + 1e-6)

        dz_p = F.normalize(zp2.float(), dim=-1, eps=1e-6) - F.normalize(zb_p1.detach().float(), dim=-1, eps=1e-6)
        dz_a = za2.float() - zb_a1.detach().float()

        flat_codes = batch["codes"].reshape(-1)
        flat_acq_codes = batch["acq_codes"].reshape(-1)
        flat_nu = batch["nu_grid"].reshape(-1)
        flat_zp = zp2.reshape(-1, self.d_path)
        flat_za = za2.reshape(-1, self.d_acq)
        flat_dzp = dz_p.reshape(-1, self.d_path)
        flat_dza = dz_a.reshape(-1, self.d_acq)

        clean_nl = (flat_acq_codes == 0) & (flat_codes != 3)
        non_les = flat_codes != 3
        pool_mask = clean_nl if clean_nl.sum() >= 64 else non_les
        perm = torch.randperm(int(pool_mask.sum().item()), device=x1.device)[: min(1024, int(pool_mask.sum().item()))]
        loss_sig = self.sigreg(flat_zp[pool_mask][perm], flat_za[pool_mask][perm])

        loss_dead = self.dead_loss(flat_dzp, (flat_codes == 0) | (flat_codes == 2), w_reg=batch["w_reg"].reshape(-1))

        loss_acq_ce = F.cross_entropy(self.acq_event_head(flat_za).float(), flat_acq_codes.long())
        unm_m = flat_acq_codes != 1
        flat_xi_obs = batch["xi_obs"].reshape(-1, 4).float()
        loss_acq_xi = (
            F.mse_loss(self.acq_param_head(flat_dza)[unm_m], flat_xi_obs[unm_m])
            if unm_m.any()
            else loss_pred.new_zeros(())
        )
        clean_les = (flat_acq_codes == 0) & (flat_nu > 0.005)
        loss_za_inv = flat_dza[clean_les].pow(2).sum(dim=-1).mean() if clean_les.any() else loss_pred.new_zeros(())
        loss_acq = loss_acq_ce + 1.5 * loss_acq_xi + 0.80 * loss_za_inv

        c3_mask = (flat_codes == 3) & (flat_nu > 0)
        if c3_mask.any():
            with torch.no_grad():
                mean_d = flat_dzp[c3_mask].detach().float().mean(dim=0)
                if torch.linalg.vector_norm(mean_d) > 1e-5:
                    self.canonical_dir.copy_(
                        F.normalize(0.96 * self.canonical_dir + 0.04 * F.normalize(mean_d, dim=0), dim=0)
                    )
        loss_les = self.les_loss(flat_dzp, flat_nu, c3_mask, self.canonical_dir)
        loss_ont = self.rohos_head(e_fine, s_tok_f, zp2, batch)

        total = (
            loss_pred
            + self.lambda_dead * loss_dead
            + self.lambda_les * loss_les
            + self.lambda_acq * loss_acq
            + self.lambda_sig * loss_sig
            + self.lambda_ont * loss_ont
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_dead": float(loss_dead.detach().item()),
            "loss_les": float(loss_les.detach().item()),
            "loss_acq": float(loss_acq.detach().item()),
            "loss_sig": float(loss_sig.detach().item()),
            "loss_ont": float(loss_ont.detach().item()),
        }
        return total, metrics

    @torch.no_grad()
    def export_backbone_state_dict(self, consolidate_ema: bool = True) -> Dict[str, torch.Tensor]:
        """Discard all auxiliary heads and export pure 3D segmentation backbone weights (+0 extra params)."""
        export_net = copy.deepcopy(self.online_net)
        if consolidate_ema:
            for po, pt in zip(export_net.parameters(), self.target_net.parameters()):
                if not any(po is dp for dp in self._decoder_params(export_net)):
                    po.data.mul_(0.5).add_(pt.data, alpha=0.5)
        return verify_and_export_state_dict(export_net, self.arch, in_ch=self.in_ch)

    @staticmethod
    def _decoder_params(net: nn.Module):
        out = []
        for n, p in net.named_parameters():
            if any(k in n for k in ("dec", "up", "u1", "u2", "u3", "ag", "head")):
                out.append(p)
        return out
