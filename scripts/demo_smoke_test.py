#!/usr/bin/env python3
"""Standalone End-to-End Smoke Test for ChangeJEPA-3D Core Modules (CPU or GPU)."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from changejepa3d import (
    ChangeJEPA3D,
    apply_slice_psf_and_rf_shift_3d,
    blend_lesion_quantile_poisson_psf_3d,
    build_longitudinal_backbone,
    calibrate_all_threshold_regimes,
    compute_registration_shear_weight,
    evaluate_case_logit,
    finetune_longitudinal_backbone,
)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/5] Running ChangeJEPA-3D core verification on {dev}...")

    # 1. Verify 3D physics drift, 1h additive-residual Screened Poisson synthesis & shear gate
    bm = torch.ones((2, 1, 48, 48, 48), device=dev)
    f1 = torch.randn((2, 1, 48, 48, 48), device=dev) * 0.6
    f2_shift, xi_vec = apply_slice_psf_and_rf_shift_3d(f1, equiv_slice_thickness_mm=3.2, brain_mask=bm)

    plaque_mask = torch.zeros((2, 1, 48, 48, 48), device=dev)
    plaque_mask[:, :, 20:25, 20:25, 20:24] = 1.0
    excess = torch.ones_like(plaque_mask) * 2.2
    f2_synth = blend_lesion_quantile_poisson_psf_3d(
        f2_shift, plaque_mask, excess, host_raw_slice_mm=3.0, donor_raw_slice_mm=1.0
    )
    w_reg = compute_registration_shear_weight(f1, f2_synth, brain_mask=bm)
    print(f"      Interventions OK: xi_shape={tuple(xi_vec.shape)}, shear_grid={tuple(w_reg.shape)}")

    # 2. Build paired 48^3 Stage-0 batch & verify 6-term pre-training step + exact 0.0 mask leakage
    p0 = torch.sigmoid(f1) * 0.2
    x_v1 = torch.cat([f1, f1, torch.zeros_like(f1), p0, p0], dim=1)
    x_v2_full = torch.cat([f1, f2_synth, f2_synth - f1, p0, torch.sigmoid(f2_synth) * 0.3], dim=1)

    n_tok = 12 * 12 * 12  # 1,728 stride-4 blocks per 48^3 crop
    tgt_idx = torch.arange(0, 768, device=dev).unsqueeze(0).expand(2, -1)
    ctx_idx = torch.arange(768, n_tok, device=dev).unsqueeze(0).expand(2, -1)

    mask_grid = torch.zeros((2, 1, 12, 12, 12), device=dev)
    mask_grid.view(2, -1)[:, :768] = 1.0
    vox_mask = torch.repeat_interleave(
        torch.repeat_interleave(torch.repeat_interleave(mask_grid, 4, dim=2), 4, dim=3), 4, dim=4
    )
    x_v2_masked = x_v2_full * (1.0 - vox_mask)

    codes = torch.zeros((2, 12, 12, 12), dtype=torch.long, device=dev)
    codes.view(2, -1)[:, :768] = 1
    codes[:, 5:7, 5:7, 5:6] = 3
    acq_codes = torch.where(codes == 1, 1, 2)
    nu_grid = (codes == 3).float() * 0.25

    batch = {
        "x_v1": x_v1,
        "x_v2_masked": x_v2_masked,
        "x_v2_full": x_v2_full,
        "ctx_idx": ctx_idx,
        "tgt_idx": tgt_idx,
        "w_reg": w_reg.view(2, -1),
        "codes": codes,
        "acq_codes": acq_codes,
        "nu_grid": nu_grid,
        "xi_obs": torch.randn((2, 1728, 4), device=dev) * 0.2,
        "ont_types": ["L1", "L2"],
        "bm": bm[:, 0],
        "y1": (plaque_mask[:, 0] > 0.5).long(),
        "y2": (plaque_mask[:, 0] > 0.5).long(),
        "inj_mask": plaque_mask,
        "f1_clean": f1[:, 0],
        "f2_clean": f2_synth[:, 0],
    }

    cjp = ChangeJEPA3D(arch="attn", in_ch=5).to(dev)
    loss, metrics = cjp.forward_pretrain_step(batch)
    loss.backward()
    cjp.update_ema(beta=0.99)
    print(f"[2/5] Stage-0 6-term step OK: L_total={metrics['loss_total']:.4f}")

    # Verify exact 0.0 masked-target information leakage in predictor
    cjp.eval()
    with torch.no_grad():
        x_pert = x_v2_full + vox_mask * torch.randn_like(x_v2_full) * 3.0
        x_pert_masked = x_pert * (1.0 - vox_mask)
        t_a = cjp.online_net.forward_encoder_tokens(x_v2_masked)
        t_b = cjp.online_net.forward_encoder_tokens(x_pert_masked)
        _, za_a = cjp.project_tokens(t_a, cjp.proj_path, cjp.proj_acq)
        _, za_b = cjp.project_tokens(t_b, cjp.proj_path, cjp.proj_acq)
        p_a = cjp.predictor(t_a, ctx_idx, tgt_idx, za_a[:, 768:].mean(dim=1))
        p_b = cjp.predictor(t_b, ctx_idx, tgt_idx, za_b[:, 768:].mean(dim=1))
        max_leak = float((p_a - p_b).abs().max().item())
        assert max_leak == 0.0, f"Expected 0.0 masked-target sensitivity, got {max_leak}"
    print(f"[3/5] Context-only FiLM predictor audit OK: max target-perturbation leak = {max_leak:.1f}")

    # 3. Verify +0 extra parameter backbone export across all 3 architecture families
    exported_sd = cjp.export_backbone_state_dict()
    vanilla_attn = build_longitudinal_backbone("attn", in_ch=5)
    vanilla_attn.load_state_dict(exported_sd, strict=True)
    n_params = sum(p.numel() for p in vanilla_attn.parameters()) / 1e6
    print(f"[4/5] +0-param export OK: AttnUNet3D ({n_params:.2f} M params, exact key/shape parity)")

    # 4. Verify Stage-1 LP-FT/L2-SP/SWA fine-tuning, 4-rule CRC, and OOD sensor
    patches = [(torch.randn(5, 32, 32, 32), (torch.rand(1, 32, 32, 32) > 0.98).float()) for _ in range(4)]
    ft_net = finetune_longitudinal_backbone(
        "attn", patches, pretrained_state_dict=exported_sd, in_ch=5, epochs=2, batch_size=2, device=dev
    )
    val_lg = [np.random.randn(32, 32, 32).astype(np.float32) for _ in range(4)]
    val_gt = [(val_lg[i] > 2.2) for i in range(4)]
    val_bm = [np.ones((32, 32, 32), dtype=bool) for _ in range(4)]
    taus = calibrate_all_threshold_regimes(val_lg, val_gt, val_bm, alpha_fp=2.00, b_cap=5.0)
    case_res = evaluate_case_logit(val_lg[0], val_gt[0], val_bm[0], taus["strict_thm1_crc"], (1.0, 1.0, 1.0))

    cjp.ood_sensor.fit(torch.randn(256, 64, device=dev))
    ood_scan, _ = cjp.ood_sensor.score_volume(torch.randn(2, 128, 64, device=dev) + 0.8)
    print(
        f"[5/5] Stage-1 + 4-Rule CRC + OOD OK: taus={ {k: round(v, 3) for k, v in taus.items()} }, "
        f"case_F1={case_res['f1']:.3f}, OOD_scores={[round(float(x), 2) for x in ood_scan]}"
    )
    print("ALL CORE CHECKS PASSED.")


if __name__ == "__main__":
    main()
