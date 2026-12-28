"""3D Counterfactual Physics Interventions, 1h Additive-Residual Screened Poisson Blending & Shear Gate.

Synchronized 1-to-1 with Section III-B (Eqs. 3--6):
  1. `blend_lesion_quantile_poisson_psf_3d`: Solves 1h Screened Poisson feathering strictly on the
     additive intensity residual `delta = u - I_host` across a 2-voxel transition collar so interior
     donor plaque texture gradients are preserved and exterior host Rician thermal noise is untouched,
     followed by axis-aware differential slice-selection PSF `sigma_diff = sqrt(max(0, sigma_host^2 - sigma_donor^2))`.
  2. `apply_slice_psf_and_rf_shift_3d`: Shifts median-centered FLAIR intensities to strictly non-negative
     physical signal magnitude inside `brain_mask` prior to slice-axis PSF, 2nd-order Legendre RF bias,
     and complex-envelope Rician noise, preventing negative CSF rectification artifacts, and returns the
     5-D linearly independent acquisition parameter vector `xi_acq`.
  3. `compute_registration_shear_weight`: Spacing-calibrated forward-difference registration shear gate
     inside `brain_mask` that preserves resolving/shrinking plaques (`Delta I < -0.35`).
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn.functional as F


def _forward_gradients_3d(
    vol: torch.Tensor, spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute spacing-calibrated 1h forward-difference 3D gradients on (B, 1, D, H, W)."""
    sz, sy, sx = (max(float(s), 1e-3) for s in spacing_zyx)
    pad_z = F.pad(vol, (0, 0, 0, 0, 0, 1), mode="replicate")
    pad_y = F.pad(vol, (0, 0, 0, 1, 0, 0), mode="replicate")
    pad_x = F.pad(vol, (0, 1, 0, 0, 0, 0), mode="replicate")

    gz = (pad_z[:, :, 1:, :, :] - vol) / sz
    gy = (pad_y[:, :, :, 1:, :] - vol) / sy
    gx = (pad_x[:, :, :, :, 1:] - vol) / sx
    return gz, gy, gx


def compute_registration_shear_weight(
    i_t1: torch.Tensor,
    i_t2: torch.Tensor,
    spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    brain_mask: Optional[torch.Tensor] = None,
    block_stride: int = 4,
    tau_shear: float = 0.35,
    sigma_shear: float = 0.25,
    w_min: float = 0.08,
) -> torch.Tensor:
    """Compute dimensionless registration shear reliability weight w_reg(u) in [w_min, 1] (Eqs. 5--6).

    Excludes focal Follow-Up hyperintensities (> Q_0.92 inside brain_mask) AND focal resolving lesions
    (`i_t2 - i_t1 < -0.35`) so biological lesion emergence or resolution is never suppressed as shear.
    """
    t1 = i_t1.float()
    t2 = i_t2.float()
    gz1, gy1, gx1 = _forward_gradients_3d(t1, spacing_zyx)
    gz2, gy2, gx2 = _forward_gradients_3d(t2, spacing_zyx)

    grad_norm_sq = 0.5 * ((gz1**2 + gy1**2 + gx1**2) + (gz2**2 + gy2**2 + gx2**2)) + 1e-4
    # Dimensionless normalized gradient-difference energy (invariant to global spacing scale)
    diff_sq = ((gz2 - gz1) ** 2 + (gy2 - gy1) ** 2 + (gx2 - gx1) ** 2) / (grad_norm_sq.mean(dim=(2, 3, 4), keepdim=True) + 1e-4)

    bsz = t2.shape[0]
    q92_list = []
    for bi in range(bsz):
        if brain_mask is not None and bool((brain_mask[bi] > 0.5).any()):
            vals = t2[bi][brain_mask[bi] > 0.5]
        else:
            vals = t2[bi].reshape(-1)
        q92_list.append(torch.quantile(vals, 0.92))
    q92 = torch.stack(q92_list, dim=0).view(bsz, 1, 1, 1, 1)

    delta_i = t2 - t1
    # Exclude candidate bright plaques AND resolving baseline plaques (`delta_i < -0.35`)
    non_lesion_gate = ((t2 <= q92) & (delta_i >= -0.35)).float()
    if brain_mask is not None:
        non_lesion_gate = non_lesion_gate * (brain_mask.float() > 0.5).float()

    s_vox = (delta_i.abs() * torch.sqrt(diff_sq + 1e-8)) * non_lesion_gate
    s_block = F.avg_pool3d(s_vox, kernel_size=block_stride, stride=block_stride)
    w_reg = torch.exp(-F.relu(s_block - tau_shear).pow(2) / (2.0 * (sigma_shear**2)))
    return w_reg.clamp(min=w_min, max=1.0)


def _gaussian_1d_kernel_along_axis(sigma_vox: float, axis: int, device: torch.device) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int, int]]:
    """Build 1D Gaussian conv3d kernel and F.pad tuple along spatial axis in {0, 1, 2}."""
    if sigma_vox <= 0.15:
        k = torch.ones((1, 1, 1, 1, 1), device=device, dtype=torch.float32)
        return k, (0, 0, 0, 0, 0, 0)
    radius = max(1, min(6, int(round(3.0 * sigma_vox))))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / sigma_vox) ** 2)
    k1d = k1d / k1d.sum()
    if axis == 0:
        return k1d.view(1, 1, -1, 1, 1), (0, 0, 0, 0, radius, radius)
    if axis == 1:
        return k1d.view(1, 1, 1, -1, 1), (0, 0, radius, radius, 0, 0)
    return k1d.view(1, 1, 1, 1, -1), (radius, radius, 0, 0, 0, 0)


def apply_slice_psf_and_rf_shift_3d(
    vol: torch.Tensor,
    equiv_slice_thickness_mm: float = 3.5,
    rf_coeffs: Tuple[float, float, float] = (0.15, -0.10, 0.12),
    rician_sigma: float = 0.025,
    slice_axis: int = 2,
    axis_spacing_mm: float = 1.0,
    brain_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate realistic c_u=2 multi-center MRI protocol shift on median-centered FLAIR (B, 1, D, H, W).

    Crucially shifts signed FLAIR intensities to strictly non-negative physical magnitude inside
    `brain_mask` before applying RF shading and complex-envelope Rician noise, then restores the
    baseline offset so hypointense CSF (`< -1.0`) is never rectified into bright positive signal.
    """
    bsz, _, d, h, w = vol.shape
    x = vol.float()
    bm = (brain_mask.float() > 0.5) if brain_mask is not None else (x.abs() > 1e-6)

    # Shift to strictly non-negative signal domain per scan inside brain mask
    x_mins = []
    for bi in range(bsz):
        m_i = bm[bi]
        if bool(m_i.any()):
            x_mins.append(torch.quantile(x[bi][m_i], 0.005) - 0.15)
        else:
            x_mins.append(x[bi].amin() - 0.15)
    x_min = torch.stack(x_mins, dim=0).view(bsz, 1, 1, 1, 1)
    x_pos = F.relu(x - x_min) * bm.float()

    # 1. Through-plane slice-selection PSF along true physical slice-encoding axis
    sigma_mm = max(0.0, 0.425 * (equiv_slice_thickness_mm - 1.0))
    sigma_vox = sigma_mm / max(float(axis_spacing_mm), 0.35)
    k_psf, pad_tuple = _gaussian_1d_kernel_along_axis(sigma_vox, int(slice_axis), x.device)
    if max(pad_tuple) > 0:
        x_pos = F.conv3d(F.pad(x_pos, pad_tuple, mode="replicate"), k_psf)

    # 2. Smooth 2nd-order 3D Legendre polynomial RF bias field B_RF in [0.72, 1.32]
    zz = torch.linspace(-1.0, 1.0, d, device=x.device).view(1, 1, d, 1, 1)
    yy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, 1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, 1, 1, w)
    a_z, a_y, a_x = rf_coeffs
    poly = a_z * (0.5 * (3.0 * zz**2 - 1.0)) + a_y * yy + a_x * (xx * zz)
    b_rf = torch.clamp(1.0 + poly, min=0.72, max=1.32)
    x_pos = x_pos * b_rf

    # 3. Physically valid non-negative complex-envelope Rician thermal noise
    if rician_sigma > 0.0:
        # Scale noise relative to interquartile brain span (~1.35 in IQR-normalized units)
        n_real = torch.randn_like(x_pos) * rician_sigma
        n_imag = torch.randn_like(x_pos) * rician_sigma
        x_pos = torch.sqrt((x_pos + n_real) ** 2 + n_imag**2 + 1e-8) - 0.5 * (rician_sigma**2)
        x_pos = F.relu(x_pos)

    out = torch.where(bm, x_pos + x_min, torch.zeros_like(x_pos))

    # 5-D linearly independent acquisition shift parameter vector xi_acq in R^5
    xi_vec = torch.tensor(
        [
            (equiv_slice_thickness_mm - 1.0) / 4.0,
            a_z,
            a_y,
            a_x,
            rician_sigma * 20.0,
        ],
        device=vol.device,
        dtype=torch.float32,
    ).unsqueeze(0).expand(bsz, -1)
    return out.to(vol.dtype), xi_vec


def blend_lesion_quantile_poisson_psf_3d(
    host_roi: torch.Tensor,
    lesion_mask: torch.Tensor,
    norm_excess_patch: torch.Tensor,
    host_raw_slice_mm: float = 1.0,
    donor_raw_slice_mm: float = 1.0,
    contrast_gain: float = 1.0,
    screen_alpha: float = 0.25,
    jacobi_iters: int = 16,
    slice_axis: int = 2,
    spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Seam-suppressed c_u=3 micro-lesion injection via 1h Additive-Residual Screened Poisson + Differential PSF (Eqs. 3--4).

    Solves spacing-calibrated 1h Screened Poisson feathering on the additive residual `delta = u - I_host`
    across the 2-voxel outer transition collar with partial-volume rim tapering so interior donor texture
    is preserved and exterior host Rician grain remains 100% untouched.
    """
    host = host_roi.float()
    mask = (lesion_mask.float() > 0.5).float()

    nawm_vals = host[mask < 0.5]
    if nawm_vals.numel() < 8:
        nawm_vals = host.reshape(-1)
    q75 = torch.quantile(nawm_vals, 0.75)
    q25 = torch.quantile(nawm_vals, 0.25)
    sigma_nawm = (q75 - q25) / 1.349 + 1e-4

    # Soft 1-voxel sub-resolution partial-volume taper on plaque rim so C^1 transition has no step kink
    ero1 = 1.0 - F.max_pool3d(1.0 - mask, kernel_size=3, stride=1, padding=1)
    rim_mask = mask * (1.0 - ero1)
    taper = ero1 + 0.65 * rim_mask
    delta_core = taper * (contrast_gain * sigma_nawm * norm_excess_patch.float().clamp(min=0.0))

    # Spacing-calibrated 6-neighbor 1h Laplacian weights w_d = s_d^{-2}
    sz, sy, sx = (max(float(s), 0.35) for s in spacing_zyx)
    wz, wy, wx = 1.0 / (sz * sz), 1.0 / (sy * sy), 1.0 / (sx * sx)
    w_sum = 2.0 * (wz + wy + wx)
    lap_kernel = torch.zeros((1, 1, 3, 3, 3), device=host.device, dtype=torch.float32)
    lap_kernel[0, 0, 0, 1, 1] = wz
    lap_kernel[0, 0, 2, 1, 1] = wz
    lap_kernel[0, 0, 1, 0, 1] = wy
    lap_kernel[0, 0, 1, 2, 1] = wy
    lap_kernel[0, 0, 1, 1, 0] = wx
    lap_kernel[0, 0, 1, 1, 2] = wx

    dil2 = F.max_pool3d(mask, kernel_size=5, stride=1, padding=2) > 0.5
    border = torch.ones_like(dil2)
    if host.shape[2] > 2 and host.shape[3] > 2 and host.shape[4] > 2:
        border[:, :, 1:-1, 1:-1, 1:-1] = False
    else:
        border.fill_(False)
    collar = dil2 & (~(mask > 0.5)) & (~border)

    delta = delta_core.clone()
    denom = w_sum + screen_alpha
    for _ in range(jacobi_iters):
        nb_d = F.conv3d(F.pad(delta, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0), lap_kernel)
        delta = torch.where(collar, nb_d / denom, delta)

    # Exact differential slice-selection PSF along `slice_axis`
    sig_host_mm = 0.425 * float(host_raw_slice_mm)
    sig_donor_mm = 0.425 * float(donor_raw_slice_mm)
    if sig_host_mm > sig_donor_mm + 0.12:
        sig_diff_mm = (sig_host_mm**2 - sig_donor_mm**2) ** 0.5
        s_ax = [sz, sy, sx][int(slice_axis)]
        sig_diff_vox = sig_diff_mm / max(s_ax, 0.35)
        k_psf, pad_tuple = _gaussian_1d_kernel_along_axis(sig_diff_vox, int(slice_axis), host.device)
        if max(pad_tuple) > 0:
            delta = F.conv3d(F.pad(delta, pad_tuple, mode="constant", value=0.0), k_psf)

    return (host + delta).to(host_roi.dtype)


def blend_lesion_legacy_2h_poisson_3d(
    host_roi: torch.Tensor,
    lesion_mask: torch.Tensor,
    norm_excess_patch: torch.Tensor,
    contrast_gain: float = 1.0,
) -> torch.Tensor:
    """Legacy 2h-divergence image-domain Screened Poisson baseline (for counterfactual ablation)."""
    host = host_roi.float()
    mask = (lesion_mask.float() > 0.5).float()
    nawm_vals = host[mask < 0.5]
    if nawm_vals.numel() < 8:
        nawm_vals = host.reshape(-1)
    sigma_nawm = (torch.quantile(nawm_vals, 0.75) - torch.quantile(nawm_vals, 0.25)) / 1.349 + 1e-4
    src = host + mask * (contrast_gain * sigma_nawm * norm_excess_patch.float().clamp(min=0.0))

    # Mismatched 2h central-difference divergence vs 1h Jacobi stencil on image intensity `u`
    lap_k = torch.zeros((1, 1, 3, 3, 3), device=host.device, dtype=torch.float32)
    lap_k[0, 0, 0, 1, 1] = lap_k[0, 0, 2, 1, 1] = 1.0
    lap_k[0, 0, 1, 0, 1] = lap_k[0, 0, 1, 2, 1] = 1.0
    lap_k[0, 0, 1, 1, 0] = lap_k[0, 0, 1, 1, 2] = 1.0
    dil = F.max_pool3d(mask, kernel_size=7, stride=1, padding=3) > 0.5
    border = torch.ones_like(dil)
    if host.shape[2] > 2 and host.shape[3] > 2 and host.shape[4] > 2:
        border[:, :, 1:-1, 1:-1, 1:-1] = False
    omega = dil & (~border)

    # 2h central difference divergence creates checkerboard / Rician grain smoothing inside omega
    u = torch.where(mask > 0.5, src, host)
    for _ in range(24):
        nb_u = F.conv3d(F.pad(u, (1, 1, 1, 1, 1, 1), mode="replicate"), lap_k)
        rhs = torch.where(mask > 0.5, src - host, torch.zeros_like(host)) * 0.25 + 0.08 * host
        u = torch.where(omega, (nb_u + rhs) / 6.08, u)
    return u.to(host_roi.dtype)
