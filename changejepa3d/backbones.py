#!/usr/bin/env python3
"""Unified Standalone 3D Longitudinal Backbones (+0 Deployment Parameter Overhead).

Supports three distinct normalization & architectural families:
  1. `segres`: `LongitudinalChange3DNet` (3D Residual U-Net + InstanceNorm3d, base=24)
  2. `attn`:   `LongitudinalAttnUNet3D`  (3D Attention-Gated U-Net + GroupNorm, base=24)
  3. `swin`:   `LongitudinalSwinUNet3D`  (3D Shifted-Window ViT U-Net + LayerNorm, base=24)
plus 1-channel static lesion prior `PriorSegResUNet3D`.

Key engineering guarantees:
  - `forward(x)` executes ONLY the segmentation encoder-decoder path without calling `_fuse_multiscale_s4`,
    ensuring exact zero deployment overhead (`+0.0 ms`, `+0` parameters).
  - Parameter-free intracranial spatial standardization on paired FLAIR channels `[I_1, I_2]` prevents
    trivial scanner DC/scale offsets from dominating GroupNorm / LayerNorm activations (applied identically
    across Scratch, all baselines, and ChangeJEPA-3D with zero extra parameters).
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _standardize_paired_flair_input(x: torch.Tensor) -> torch.Tensor:
    """Whole-volume intracranial standardization helper (applied only on full volumes >=96^3 so
    patch-based training never suffers patch-vs-volume contrast scale shift).
    """
    if x.shape[2] < 96:
        return x
    f1 = x[:, 0:1]
    f2 = x[:, 1:2]
    fg = (f1.abs() > 1e-5) | (f2.abs() > 1e-5)
    cnt = fg.float().sum(dim=(2, 3, 4), keepdim=True).clamp(min=16.0)

    m1 = (f1 * fg).sum(dim=(2, 3, 4), keepdim=True) / cnt
    v1 = (((f1 - m1) * fg).pow(2).sum(dim=(2, 3, 4), keepdim=True) / cnt + 1e-4).sqrt()
    f1_n = ((f1 - m1) / v1) * fg.float()

    m2 = (f2 * fg).sum(dim=(2, 3, 4), keepdim=True) / cnt
    v2 = (((f2 - m2) * fg).pow(2).sum(dim=(2, 3, 4), keepdim=True) / cnt + 1e-4).sqrt()
    f2_n = ((f2 - m2) / v2) * fg.float()

    df_n = (f2_n - f1_n) * fg.float()
    if x.shape[1] == 3:
        return torch.cat([f1_n, f2_n, df_n], dim=1)
    return torch.cat([f1_n, f2_n, df_n, x[:, 3:]], dim=1)


class ResBlockIN3D(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(c, c, 3, padding=1, bias=False)
        self.in1 = nn.InstanceNorm3d(c, affine=True)
        self.conv2 = nn.Conv3d(c, c, 3, padding=1, bias=False)
        self.in2 = nn.InstanceNorm3d(c, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.in1(self.conv1(x)), 0.01, inplace=True)
        h = self.in2(self.conv2(h))
        return F.leaky_relu(x + h, 0.01, inplace=True)


class PriorSegResUNet3D(nn.Module):
    """1-channel upstream static whole-lesion segmentation network."""

    def __init__(self, in_ch: int = 1, base: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, base, 3, padding=1, bias=False),
            nn.InstanceNorm3d(base, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.e1 = ResBlockIN3D(base)
        self.d1 = nn.Conv3d(base, base * 2, 2, stride=2)
        self.e2 = ResBlockIN3D(base * 2)
        self.d2 = nn.Conv3d(base * 2, base * 4, 2, stride=2)
        self.e3 = ResBlockIN3D(base * 4)
        self.d3 = nn.Conv3d(base * 4, base * 8, 2, stride=2)
        self.b = ResBlockIN3D(base * 8)

        self.u3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ResBlockIN3D(base * 4)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ResBlockIN3D(base * 2)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec1 = ResBlockIN3D(base)
        self.head = nn.Conv3d(base, 1, 1)

    def forward_with_bottleneck(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.e1(self.stem(x))
        e2 = self.e2(self.d1(e1))
        e3 = self.e3(self.d2(e2))
        b = self.b(self.d3(e3))
        d3 = self.dec3(self.u3(b) + e3)
        d2 = self.dec2(self.u2(d3) + e2)
        d1 = self.dec1(self.u1(d2) + e1)
        return b, self.head(d1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, out = self.forward_with_bottleneck(x)
        return out


def _fuse_multiscale_s4(
    s2: torch.Tensor, s3: torch.Tensor, s4: torch.Tensor, single_scale_s8: bool = False
) -> torch.Tensor:
    """Fuse stride-2 (48ch), stride-4 (96ch), and stride-8 (192ch) onto stride-4 grid (336ch)."""
    target_sz = s3.shape[2:]
    s4_up = F.interpolate(s4, size=target_sz, mode="trilinear", align_corners=False)
    if single_scale_s8:
        # Counterfactual ablation: repeat/pad single-scale stride-8 bottleneck without fine s2/s3 features
        pad_c = s2.shape[1] + s3.shape[1]
        return torch.cat([torch.zeros((s4.shape[0], pad_c, *target_sz), device=s4.device, dtype=s4.dtype), s4_up], dim=1)
    s2_down = F.adaptive_avg_pool3d(s2, target_sz)
    return torch.cat([s2_down, s3, s4_up], dim=1)


class LongitudinalChange3DNet(nn.Module):
    """Backbone A: 3D SegResUNet (InstanceNorm3d, base=24)."""

    token_dim: int = 336
    dec_dim: int = 24

    def __init__(self, in_ch: int = 5, base: int = 24) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, base, 3, padding=1, bias=False),
            nn.InstanceNorm3d(base, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.e1 = ResBlockIN3D(base)
        self.d1 = nn.Conv3d(base, base * 2, 2, stride=2)
        self.e2 = ResBlockIN3D(base * 2)
        self.d2 = nn.Conv3d(base * 2, base * 4, 2, stride=2)
        self.e3 = ResBlockIN3D(base * 4)
        self.d3 = nn.Conv3d(base * 4, base * 8, 2, stride=2)
        self.b = ResBlockIN3D(base * 8)

        self.u3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ResBlockIN3D(base * 4)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ResBlockIN3D(base * 2)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec1 = ResBlockIN3D(base)
        self.head = nn.Conv3d(base, 1, 1)

    def _encode_decode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e1 = self.e1(self.stem(xn))
        e2 = self.e2(self.d1(e1))
        e3 = self.e3(self.d2(e2))
        b = self.b(self.d3(e3))
        d3 = self.dec3(self.u3(b) + e3)
        d2 = self.dec2(self.u2(d3) + e2)
        feat = self.dec1(self.u1(d2) + e1)
        logits = self.head(feat)
        return e2, e3, b, feat, logits

    def forward_jepa_internals(
        self, x: torch.Tensor, single_scale_s8: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e2, e3, b, feat, logits = self._encode_decode(x)
        tokens_s4 = _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8)
        return tokens_s4, feat, logits

    def forward_encoder_tokens(self, x: torch.Tensor, single_scale_s8: bool = False) -> torch.Tensor:
        xn = _standardize_paired_flair_input(x)
        e1 = self.e1(self.stem(xn))
        e2 = self.e2(self.d1(e1))
        e3 = self.e3(self.d2(e2))
        b = self.b(self.d3(e3))
        return _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8)

    def forward_encoder_multiscale(self, x: torch.Tensor, single_scale_s8: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e1 = self.e1(self.stem(xn))
        e2 = self.e2(self.d1(e1))
        e3 = self.e3(self.d2(e2))
        b = self.b(self.d3(e3))
        return _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8), e1

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, _, feat, logits = self._encode_decode(x)
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_decode(x)[4]

    def early_parameters(self):
        return list(self.stem.parameters()) + list(self.e1.parameters()) + list(self.d1.parameters())


class DoubleConvGN3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, groups: int = 8) -> None:
        super().__init__()
        g = max(1, min(groups, out_c))
        while out_c % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_c, affine=True),
            nn.GELU(),
            nn.Conv3d(out_c, out_c, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_c, affine=True),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate3D(nn.Module):
    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv3d(f_g, f_int, kernel_size=1, bias=False),
            nn.GroupNorm(max(1, min(4, f_int)), f_int, affine=True),
        )
        self.w_x = nn.Sequential(
            nn.Conv3d(f_l, f_int, kernel_size=1, bias=False),
            nn.GroupNorm(max(1, min(4, f_int)), f_int, affine=True),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(f_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(F.relu(self.w_g(g) + self.w_x(x), inplace=True))
        return x * alpha


class LongitudinalAttnUNet3D(nn.Module):
    """Backbone B: 3D Attention-Gated U-Net (GroupNorm, base=24)."""

    token_dim: int = 336
    dec_dim: int = 24

    def __init__(self, in_ch: int = 5, base: int = 24) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.enc1 = DoubleConvGN3D(in_ch, base)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = DoubleConvGN3D(base, base * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = DoubleConvGN3D(base * 2, base * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.bottleneck = DoubleConvGN3D(base * 4, base * 8)

        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, kernel_size=2, stride=2)
        self.ag3 = AttentionGate3D(f_g=base * 4, f_l=base * 4, f_int=base * 2)
        self.dec3 = DoubleConvGN3D(base * 8, base * 4)

        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=2, stride=2)
        self.ag2 = AttentionGate3D(f_g=base * 2, f_l=base * 2, f_int=base)
        self.dec2 = DoubleConvGN3D(base * 4, base * 2)

        self.up1 = nn.ConvTranspose3d(base * 2, base, kernel_size=2, stride=2)
        self.ag1 = AttentionGate3D(f_g=base, f_l=base, f_int=max(8, base // 2))
        self.dec1 = DoubleConvGN3D(base * 2, base)
        self.head = nn.Conv3d(base, 1, kernel_size=1)

    def _encode_decode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e1 = self.enc1(xn)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        g3 = self.up3(b)
        d3 = self.dec3(torch.cat([g3, self.ag3(g3, e3)], dim=1))
        g2 = self.up2(d3)
        d2 = self.dec2(torch.cat([g2, self.ag2(g2, e2)], dim=1))
        g1 = self.up1(d2)
        feat = self.dec1(torch.cat([g1, self.ag1(g1, e1)], dim=1))
        logits = self.head(feat)
        return e2, e3, b, feat, logits

    def forward_jepa_internals(
        self, x: torch.Tensor, single_scale_s8: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e2, e3, b, feat, logits = self._encode_decode(x)
        tokens_s4 = _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8)
        return tokens_s4, feat, logits

    def forward_encoder_tokens(self, x: torch.Tensor, single_scale_s8: bool = False) -> torch.Tensor:
        xn = _standardize_paired_flair_input(x)
        e1 = self.enc1(xn)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        return _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8)

    def forward_encoder_multiscale(self, x: torch.Tensor, single_scale_s8: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e1 = self.enc1(xn)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        return _fuse_multiscale_s4(e2, e3, b, single_scale_s8=single_scale_s8), e1

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, _, feat, logits = self._encode_decode(x)
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_decode(x)[4]

    def early_parameters(self):
        return list(self.enc1.parameters())


class ChannelLayerNorm3D(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3).contiguous()


class WindowAttention3D(nn.Module):
    def __init__(self, dim: int, window_size: int = 4, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        span = 2 * window_size - 1
        self.rel_pos_bias_table = nn.Parameter(torch.zeros(span * span * span, num_heads))
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        coords = torch.arange(window_size)
        grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"))
        flat = grid.flatten(1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel += window_size - 1
        rel[:, :, 0] *= span * span
        rel[:, :, 1] *= span
        self.register_buffer("rel_pos_index", rel.sum(-1), persistent=False)

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        bw, n, c = x_win.shape
        qkv = self.qkv(x_win).reshape(bw, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(n, n, -1).permute(2, 0, 1).contiguous()
        attn = F.softmax(attn + bias.unsqueeze(0), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bw, n, c)
        return self.proj(out)


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim: int, window_size: int = 4, num_heads: int = 4, shift: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.shift_size = window_size // 2 if shift else 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        ws = self.ws
        pd = (ws - d % ws) % ws
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws
        x_pad = F.pad(x, (0, pw, 0, ph, 0, pd)) if (pd > 0 or ph > 0 or pw > 0) else x
        _, _, dp, hp, wp = x_pad.shape
        xt = x_pad.permute(0, 2, 3, 4, 1).contiguous()
        shortcut = xt
        xt = self.norm1(xt)
        if self.shift_size > 0:
            xt = torch.roll(xt, shifts=(-self.shift_size, -self.shift_size, -self.shift_size), dims=(1, 2, 3))
        nd, nh, nw = dp // ws, hp // ws, wp // ws
        xw = xt.view(b, nd, ws, nh, ws, nw, ws, c).permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        aw = self.attn(xw.view(b * nd * nh * nw, ws**3, c))
        xt = aw.view(b, nd, nh, nw, ws, ws, ws, c).permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, dp, hp, wp, c)
        if self.shift_size > 0:
            xt = torch.roll(xt, shifts=(self.shift_size, self.shift_size, self.shift_size), dims=(1, 2, 3))
        xt = shortcut + xt
        xt = xt + self.mlp(self.norm2(xt))
        out = xt.permute(0, 4, 1, 2, 3).contiguous()
        return out[:, :, :d, :h, :w].contiguous() if (pd > 0 or ph > 0 or pw > 0) else out


class SwinStage3D(nn.Module):
    def __init__(self, dim: int, window_size: int = 4, num_heads: int = 4) -> None:
        super().__init__()
        self.blk1 = SwinTransformerBlock3D(dim, window_size=window_size, num_heads=num_heads, shift=False)
        self.blk2 = SwinTransformerBlock3D(dim, window_size=window_size, num_heads=num_heads, shift=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blk2(self.blk1(x))


class ConvLNBlock3D(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1, bias=False)
        self.ln1 = ChannelLayerNorm3D(out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
        self.ln2 = ChannelLayerNorm3D(out_c)
        self.proj = nn.Conv3d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.conv1(x)))
        h = self.ln2(self.conv2(h))
        return F.gelu(h + self.proj(x))


class LongitudinalSwinUNet3D(nn.Module):
    """Backbone C: 3D Swin-UNETR Longitudinal Detector (LayerNorm, base=24)."""

    token_dim: int = 336
    dec_dim: int = 24

    def __init__(self, in_ch: int = 5, base: int = 24) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.stem = ConvLNBlock3D(in_ch, base)
        self.down1 = nn.Sequential(
            nn.Conv3d(base, base * 2, kernel_size=2, stride=2, bias=False),
            ChannelLayerNorm3D(base * 2),
        )
        self.swin1 = SwinStage3D(base * 2, window_size=4, num_heads=4)
        self.down2 = nn.Sequential(
            nn.Conv3d(base * 2, base * 4, kernel_size=2, stride=2, bias=False),
            ChannelLayerNorm3D(base * 4),
        )
        self.swin2 = SwinStage3D(base * 4, window_size=4, num_heads=4)
        self.down3 = nn.Sequential(
            nn.Conv3d(base * 4, base * 8, kernel_size=2, stride=2, bias=False),
            ChannelLayerNorm3D(base * 8),
        )
        self.bottleneck = SwinStage3D(base * 8, window_size=4, num_heads=8)

        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvLNBlock3D(base * 8, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvLNBlock3D(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvLNBlock3D(base * 2, base)
        self.head = nn.Conv3d(base, 1, kernel_size=1)

    def _encode_decode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e0 = self.stem(xn)
        e1 = self.swin1(self.down1(e0))
        e2 = self.swin2(self.down2(e1))
        b = self.bottleneck(self.down3(e2))

        d3 = self.dec3(torch.cat([self.up3(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        feat = self.dec1(torch.cat([self.up1(d2), e0], dim=1))
        logits = self.head(feat)
        return e1, e2, b, feat, logits

    def forward_jepa_internals(
        self, x: torch.Tensor, single_scale_s8: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1, e2, b, feat, logits = self._encode_decode(x)
        tokens_s4 = _fuse_multiscale_s4(e1, e2, b, single_scale_s8=single_scale_s8)
        return tokens_s4, feat, logits

    def forward_encoder_tokens(self, x: torch.Tensor, single_scale_s8: bool = False) -> torch.Tensor:
        xn = _standardize_paired_flair_input(x)
        e0 = self.stem(xn)
        e1 = self.swin1(self.down1(e0))
        e2 = self.swin2(self.down2(e1))
        b = self.bottleneck(self.down3(e2))
        return _fuse_multiscale_s4(e1, e2, b, single_scale_s8=single_scale_s8)

    def forward_encoder_multiscale(self, x: torch.Tensor, single_scale_s8: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = _standardize_paired_flair_input(x)
        e0 = self.stem(xn)
        e1 = self.swin1(self.down1(e0))
        e2 = self.swin2(self.down2(e1))
        b = self.bottleneck(self.down3(e2))
        return _fuse_multiscale_s4(e1, e2, b, single_scale_s8=single_scale_s8), e0

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, _, feat, logits = self._encode_decode(x)
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_decode(x)[4]

    def early_parameters(self):
        return list(self.stem.parameters())


def build_longitudinal_backbone(name: str, in_ch: int = 5, base: int = 24) -> nn.Module:
    key = name.lower()
    if key in ("segres", "segresunet3d", "longitudinalchange3dnet"):
        return LongitudinalChange3DNet(in_ch=in_ch, base=base)
    if key in ("attn", "attnunet3d", "longitudinalattnunet3d"):
        return LongitudinalAttnUNet3D(in_ch=in_ch, base=base)
    if key in ("swin", "swinunet3d", "swinunetr", "longitudinalswinunet3d"):
        return LongitudinalSwinUNet3D(in_ch=in_ch, base=base)
    raise ValueError(f"Unknown backbone: {name}")


def verify_and_export_state_dict(
    trained_backbone: nn.Module, arch_name: str, in_ch: int = 5
) -> Dict[str, torch.Tensor]:
    """Export pure deployment state_dict and assert 0 parameter/shape divergence."""
    ref = build_longitudinal_backbone(arch_name, in_ch=in_ch)
    sd = {k: v.detach().cpu().clone() for k, v in trained_backbone.state_dict().items()}
    ref_sd = ref.state_dict()
    assert set(sd.keys()) == set(ref_sd.keys()), f"Key mismatch for {arch_name}!"
    for k, v in sd.items():
        assert v.shape == ref_sd[k].shape, f"Shape mismatch on {k}: {v.shape} vs {ref_sd[k].shape}"
    return sd
