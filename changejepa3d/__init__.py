"""ChangeJEPA-3D Core Public Package."""

from .backbones import (
    LongitudinalAttnUNet3D,
    LongitudinalChange3DNet,
    LongitudinalSwinUNet3D,
    PriorSegResUNet3D,
    build_longitudinal_backbone,
    verify_and_export_state_dict,
)
from .evaluation import (
    aggregate_cohort_metrics_tmi,
    calibrate_all_threshold_regimes,
    calibrate_logit_crc_threshold,
    compute_connected_lesion_metrics,
    compute_hd95_and_nsd_anisotropic,
    compute_samplewise_monotone_fp,
    evaluate_case_logit,
    holm_bonferroni_adjust,
    paired_wilcoxon_and_bootstrap,
)
from .finetune import (
    FrozenEncoderFPNProbe,
    balanced_tversky_focal_bce_loss,
    build_case_input_np,
    finetune_longitudinal_backbone,
)
from .interventions import (
    apply_slice_psf_and_rf_shift_3d,
    blend_lesion_quantile_poisson_psf_3d,
    compute_registration_shear_weight,
)
from .lesion_bank import VerifiedLesionInstance, VerifiedMicroLesionBank
from .losses import (
    CollarNeutralROHOSHead,
    DualSIGRegLoss,
    ProtocolDeadZoneLoss,
    VolumeMonotoneLesionShiftLoss,
)
from .model import (
    AcquisitionConditionedFiLMPredictor,
    AcquisitionOODSensor,
    ChangeJEPA3D,
    FourierPositionalEncoding3D,
)

__all__ = [
    "AcquisitionConditionedFiLMPredictor",
    "AcquisitionOODSensor",
    "ChangeJEPA3D",
    "CollarNeutralROHOSHead",
    "DualSIGRegLoss",
    "FourierPositionalEncoding3D",
    "FrozenEncoderFPNProbe",
    "LongitudinalAttnUNet3D",
    "LongitudinalChange3DNet",
    "LongitudinalSwinUNet3D",
    "PriorSegResUNet3D",
    "ProtocolDeadZoneLoss",
    "VerifiedLesionInstance",
    "VerifiedMicroLesionBank",
    "VolumeMonotoneLesionShiftLoss",
    "aggregate_cohort_metrics_tmi",
    "apply_slice_psf_and_rf_shift_3d",
    "balanced_tversky_focal_bce_loss",
    "blend_lesion_quantile_poisson_psf_3d",
    "build_case_input_np",
    "build_longitudinal_backbone",
    "calibrate_all_threshold_regimes",
    "calibrate_logit_crc_threshold",
    "compute_connected_lesion_metrics",
    "compute_hd95_and_nsd_anisotropic",
    "compute_registration_shear_weight",
    "compute_samplewise_monotone_fp",
    "evaluate_case_logit",
    "finetune_longitudinal_backbone",
    "holm_bonferroni_adjust",
    "paired_wilcoxon_and_bootstrap",
    "verify_and_export_state_dict",
]
