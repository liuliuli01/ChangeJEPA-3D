# ChangeJEPA-3D

Core reference implementation and dataset split manifests.

## Highlights

- **Dual-Subspace 3D-JEPA (`+0` Extra Inference Parameters)**: Extracts stride-4 multi-scale encoder tokens (`336`-D) across `SegResUNet3D` (InstanceNorm), `AttnUNet3D` (GroupNorm), and `SwinUNet3D` (LayerNorm), coupling four-event physical/plaque interventions with a context-only 4-register FiLM predictor, dead-zone drift invariance, inverse-square-root micro-lesion margins, and joint characteristic-function Gaussian matching (**Dual-SIGReg**).
- **Residual-Domain Synthesis & Orthonormal Collar Supervision**: Solves a spacing-calibrated $1h$ additive-residual screened Poisson equation on 2-voxel outer collars with differential slice-PSF matching and forward-difference shear gating, paired with QR-orthonormal hyperspherical partial-label supervision (**RO-HOS**) preserving chronic-to-emerging logit ratios across ambiguous $2\,\text{mm}$ collars.
- **Conformal Threshold Calibration & Optional OOD Alerting**: Exports standard 5-channel (`[I_1, I_2, I_2-I_1, p_1, p_2]`) or prior-free 3-channel (`[I_1, I_2, I_2-I_1]`) 3D backbones with zero added deployment parameters, evaluated under empirical regularized monotone thresholding (`+rCRC`) and distribution-free Theorem-1 Conformal Risk Control (`Thm-1 CRC`), plus an optional Ledoit--Wolf Mahalanobis protocol-shift indicator ($D_{\mathrm{OOD}}$).

## Directory Structure

```text
ChangeJEPA-3D-Core/
├── changejepa3d/
│   ├── backbones.py       # SegResUNet3D, AttnUNet3D, SwinUNet3D, PriorSegResUNet3D & +0-param exporter
│   ├── interventions.py   # 1h additive-residual Screened Poisson + diff-PSF, Legendre RF/Rician & shear gate
│   ├── lesion_bank.py     # Subject-disjoint 3-strata (<25, 25-100, >100 mm^3) verified donor plaque bank
│   ├── losses.py          # Dual-SIGReg, dead-zone, inverse-sqrt plaque margin & QR-orthonormal RO-HOS
│   ├── model.py           # ChangeJEPA3D (6-term Stage-0 objective, context-only FiLM & OOD sensor)
│   ├── finetune.py        # Stage-1 longitudinal fine-tuning (LP-FT + L2-SP + cosine-tail SWA)
│   └── evaluation.py      # MSSEG-2 3D lesion F1, DSC, HD95 (mm), NSD, +rCRC / Thm-1 CRC & paired stats
├── configs/
│   └── pretrain_change_jepa3d.yaml   # Canonical Stage-0 & Stage-1 hyperparameters
├── manifests/                        # Anonymized cohort & patient-disjoint fold manifests (N = 460 scans)
│   ├── upstream_manifest.json        # 318 upstream scans (L0/L1/L2, D_pre vs. D_dev, Zero-Ljubljana tags)
│   ├── downstream_manifest.json      # Held-out MSSEG-2 (40 pairs) & OpenMSData (20 pairs) metadata
│   └── splits_manifest.json          # 5-fold MSSEG-2 CV & Philips-to-Siemens unseen-vendor holdout splits
├── scripts/
│   └── demo_smoke_test.py            # Standalone end-to-end verification (CPU or GPU)
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/demo_smoke_test.py
```

### Minimal Python Usage

```python
from changejepa3d import ChangeJEPA3D, build_longitudinal_backbone

# 1. Stage-0 pre-training (supports arch="segres" | "attn" | "swin", in_ch=5 or 3)
pretrainer = ChangeJEPA3D(arch="attn", in_ch=5)
# loss, metrics = pretrainer.forward_pretrain_step(batch)

# 2. Discard all auxiliary heads and export pure 3D segmentation weights (+0 extra params)
clean_state_dict = pretrainer.export_backbone_state_dict()
seg_net = build_longitudinal_backbone("attn", in_ch=5)
seg_net.load_state_dict(clean_state_dict, strict=True)
```

## Public Datasets

All experiments use seven publicly available, de-identified brain FLAIR MRI benchmarks under their respective open research licenses: **ISBI-2015**, **MSSEG-2016**, **Ljubljana 3T**, **MICCAI WMH-2017**, **MSLesSeg**, **MICCAI MSSEG-2**, and **OpenMSData**. Exact subject-disjoint splits and provenance flags (`Zero-Ljubljana`) are provided in `manifests/`.
