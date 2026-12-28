"""Stage-1 Longitudinal Fine-Tuning (LP-FT + L2-SP + Cosine-Tail SWA, Section IV-B)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_longitudinal_backbone


def build_case_input_np(
    f1: np.ndarray,
    f2: np.ndarray,
    u1: Optional[np.ndarray],
    u2: Optional[np.ndarray],
    bm: np.ndarray,
    in_ch: int = 5,
    drop_prior: bool = False,
) -> np.ndarray:
    """Construct intracranial-standardized 5-channel [I1, I2, I2-I1, p1, p2] or 3-channel [I1, I2, I2-I1]."""
    m = bm.astype(bool)
    b = m.astype(np.float32)
    f1_32 = f1.astype(np.float32, copy=False)
    f2_32 = f2.astype(np.float32, copy=False)
    if m.any():
        f1_m, f1_s = float(f1_32[m].mean(dtype=np.float64)), max(float(f1_32[m].std(dtype=np.float64)), 1e-4)
        f2_m, f2_s = float(f2_32[m].mean(dtype=np.float64)), max(float(f2_32[m].std(dtype=np.float64)), 1e-4)
        f1_n = ((f1_32 - f1_m) / f1_s) * b
        f2_n = ((f2_32 - f2_m) / f2_s) * b
    else:
        f1_n, f2_n = f1_32 * b, f2_32 * b

    ch_f = [f1_n, f2_n, (f2_n - f1_n) * b]
    if in_ch == 3:
        return np.stack(ch_f, axis=0).astype(np.float32)
    if drop_prior or u1 is None or u2 is None:
        z0 = np.zeros_like(b, dtype=np.float32)
        return np.stack(ch_f + [z0, z0], axis=0).astype(np.float32)
    p1 = (1.0 / (1.0 + np.exp(-np.clip(u1.astype(np.float32), -25.0, 25.0)))) * b
    p2 = (1.0 / (1.0 + np.exp(-np.clip(u2.astype(np.float32), -25.0, 25.0)))) * b
    return np.stack(ch_f + [p1, p2], axis=0).astype(np.float32)


def balanced_tversky_focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """0.55 Soft-Tversky(0.40, 0.60) + 0.45 OHEM-Focal-BCE + 1e-4 ||z_out||_2^2 (Section IV-B)."""
    lg = logits.float()
    tg = targets.float()
    probs = torch.sigmoid(lg)

    tp = (probs * tg).sum(dim=(1, 2, 3, 4))
    fp = (probs * (1.0 - tg)).sum(dim=(1, 2, 3, 4))
    fn = ((1.0 - probs) * tg).sum(dim=(1, 2, 3, 4))
    has_pos = tg.sum(dim=(1, 2, 3, 4)) > 0.5
    tversky = (tp + 1e-4) / (tp + 0.40 * fp + 0.60 * fn + 1e-4)
    tv_loss = (1.0 - tversky[has_pos]).mean() if has_pos.any() else probs.mean() * 4.0

    bce_raw = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
    pt = torch.where(tg > 0.5, probs, 1.0 - probs)
    focal_bce = (1.0 - pt).pow(1.5) * bce_raw

    pos_mask = tg > 0.5
    neg_vals = focal_bce[~pos_mask]
    pos_term = focal_bce[pos_mask].mean() if pos_mask.any() else lg.new_zeros(())
    if neg_vals.numel() > 0:
        k_hard = max(64, int(0.025 * neg_vals.numel()))
        hard_neg = torch.topk(neg_vals, k=min(k_hard, neg_vals.numel())).values.mean()
    else:
        hard_neg = lg.new_zeros(())

    logit_reg = 1.0e-4 * lg.pow(2).mean()
    return 0.55 * tv_loss + 0.25 * pos_term + 0.20 * hard_neg + logit_reg


class FrozenEncoderFPNProbe(nn.Module):
    """Lightweight 2-layer Conv3D readout on frozen stride-4 multi-scale encoder tokens (Fig. 3a)."""

    def __init__(self, frozen_backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = frozen_backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.readout = nn.Sequential(
            nn.Conv3d(frozen_backbone.token_dim, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv3d(48, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tok = self.backbone.forward_encoder_tokens(x)
        up = F.interpolate(tok, size=x.shape[2:], mode="trilinear", align_corners=False)
        return self.readout(up)


def finetune_longitudinal_backbone(
    arch: str,
    train_patches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    pretrained_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    in_ch: int = 5,
    epochs: int = 64,
    l2_sp_weight: float = 2.5e-4,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Fine-tune an exported 3D backbone with LP-FT warmup, L2-SP anchoring, and cosine-tail SWA."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_longitudinal_backbone(arch, in_ch=in_ch, base=24).to(dev)
    is_pretrained = pretrained_state_dict is not None
    if is_pretrained:
        model.load_state_dict(pretrained_state_dict, strict=True)
    else:
        nn.init.constant_(model.head.bias, -1.60)

    lp_warmup_ep = (4 if arch == "swin" else min(14, max(1, epochs // 4))) if is_pretrained else 0
    enc_p: List[nn.Parameter] = []
    dec_p: List[nn.Parameter] = []
    enc_anchor: List[Tuple[nn.Parameter, torch.Tensor]] = []

    if is_pretrained:
        for n, p in model.named_parameters():
            if any(k in n for k in ("dec", "up", "u1", "u2", "u3", "ag", "head")):
                dec_p.append(p)
            else:
                enc_p.append(p)
                enc_anchor.append((p, p.detach().clone()))
                p.requires_grad = False
        opt = torch.optim.AdamW(dec_p, lr=1.25e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, lp_warmup_ep), eta_min=6.5e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=8e-5)

    swa_accum: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0
    swa_start = max(1, int(0.75 * epochs))

    for ep in range(1, epochs + 1):
        if is_pretrained and ep == lp_warmup_ep + 1:
            for p in enc_p:
                p.requires_grad = True
            enc_lr = 7.0e-4 if arch == "swin" else 1.8e-4
            dec_lr = 1.4e-3 if arch == "swin" else 7.2e-4
            opt = torch.optim.AdamW(
                [{"params": enc_p, "lr": enc_lr}, {"params": dec_p, "lr": dec_lr}],
                weight_decay=1e-4,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, epochs - lp_warmup_ep), eta_min=4.5e-5
            )

        model.train()
        for b0 in range(0, len(train_patches), batch_size):
            chunk = train_patches[b0 : b0 + batch_size]
            xb = torch.stack([c[0] for c in chunk], dim=0).to(dev)
            yb = torch.stack([c[1] for c in chunk], dim=0).to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = balanced_tversky_focal_bce_loss(logits, yb)
            if is_pretrained and ep > lp_warmup_ep and l2_sp_weight > 0.0:
                l2_sp = sum((p - p0).pow(2).sum() for p, p0 in enc_anchor)
                loss = loss + 0.5 * l2_sp_weight * l2_sp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep >= swa_start:
            if swa_accum is None:
                swa_accum = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_accum[k].add_(v.detach().float())
            swa_count += 1

    if swa_accum is not None and swa_count > 0:
        avg_sd = {k: (v / float(swa_count)).to(model.state_dict()[k].dtype) for k, v in swa_accum.items()}
        model.load_state_dict(avg_sd, strict=True)
    return model
