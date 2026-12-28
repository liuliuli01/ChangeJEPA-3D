"""Zero-Contamination Stratified 3D Micro-Lesion Momentum Bank (B_les)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional
import torch
import torch.nn.functional as F


@dataclass
class VerifiedLesionInstance:
    """Single ground-truth verified 3D lesion patch and its normalized contrast profile."""

    source_scan_id: str
    ontology_tier: str  # Strictly "L1" or "L2"
    volume_mm3: float
    anatomical_zone: str  # "PV" (periventricular), "JC" (juxtacortical), or "DWM" (deep WM)
    mask_patch: torch.Tensor  # (d, h, w) bool tensor
    norm_excess_patch: torch.Tensor  # (d, h, w) float32 standardized excess over local NAWM


class VerifiedMicroLesionBank:
    """Maintains stratified FIFO queues (<25, 25-100, >100 mm^3) strictly from L1/L2 GT masks.

    Hard Guardrail (inherited from Topo-SAGA & pre-registered Gate-0):
      - Any attempt to insert model-predicted pseudo-labels (`is_verified_gt=False`),
        downstream L3 scans, or WMH class-2 non-WMH pathology immediately raises ValueError!
    """

    VALID_TIERS = {"L1", "L2"}
    VALID_ZONES = {"PV", "JC", "DWM"}

    def __init__(self, latent_dim: int = 128, capacity_per_stratum: int = 256, ema_mu: float = 0.98) -> None:
        self.latent_dim = latent_dim
        self.capacity = capacity_per_stratum
        self.ema_mu = ema_mu

        self.queues: Dict[str, Deque[VerifiedLesionInstance]] = {
            "lt25": deque(maxlen=capacity_per_stratum),
            "25_100": deque(maxlen=capacity_per_stratum),
            "gt100": deque(maxlen=capacity_per_stratum),
        }
        # Canonical unit direction d_bar_les: NAWM -> demyelinating lesion in z_path
        init_dir = torch.zeros(latent_dim, dtype=torch.float32)
        init_dir[0] = 1.0
        self.canonical_dir = init_dir
        self._dir_initialized = False

    @staticmethod
    def stratum_for_volume(volume_mm3: float) -> str:
        if volume_mm3 < 25.0:
            return "lt25"
        if volume_mm3 <= 100.0:
            return "25_100"
        return "gt100"

    def push_verified_instance(
        self,
        instance: VerifiedLesionInstance,
        *,
        is_verified_gt: bool,
        is_wmh_class2: bool = False,
    ) -> None:
        if not is_verified_gt:
            raise ValueError(
                "SECURITY VIOLATION: Pseudo-labels are strictly forbidden in VerifiedMicroLesionBank!"
            )
        if instance.ontology_tier not in self.VALID_TIERS:
            raise ValueError(
                f"SECURITY VIOLATION: Tier '{instance.ontology_tier}' prohibited in B_les (allowed: L1, L2)!"
            )
        if is_wmh_class2:
            raise ValueError("WMH class-2 (lacunar/other pathology) must not enter B_les!")
        if instance.volume_mm3 < 3.0:
            return
        stratum = self.stratum_for_volume(instance.volume_mm3)
        self.queues[stratum].append(instance)

    @torch.no_grad()
    def update_canonical_direction(self, gt_lesion_shifts: torch.Tensor) -> torch.Tensor:
        """Update canonical lesion shift direction d_bar_les from verified GT shifts (N, d_p)."""
        if gt_lesion_shifts.numel() == 0:
            return self.canonical_dir
        mean_vec = gt_lesion_shifts.detach().float().mean(dim=0).cpu()
        norm = torch.linalg.vector_norm(mean_vec)
        if norm < 1e-6:
            return self.canonical_dir
        unit_vec = mean_vec / norm
        if not self._dir_initialized:
            self.canonical_dir = unit_vec
            self._dir_initialized = True
        else:
            updated = self.ema_mu * self.canonical_dir + (1.0 - self.ema_mu) * unit_vec
            self.canonical_dir = F.normalize(updated, p=2, dim=0)
        return self.canonical_dir

    def sample(
        self,
        prefer_stratum: str = "lt25",
        target_zone: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Optional[VerifiedLesionInstance]:
        """Sample a verified lesion template, prioritizing <25 mm^3 micro-lesions & matching DIS zone."""
        pool: List[VerifiedLesionInstance] = list(self.queues.get(prefer_stratum, []))
        if not pool:
            for q in self.queues.values():
                pool.extend(q)
        if not pool:
            return None

        if target_zone in self.VALID_ZONES:
            zone_matched = [item for item in pool if item.anatomical_zone == target_zone]
            if zone_matched:
                pool = zone_matched

        idx = int(torch.randint(0, len(pool), (1,), generator=generator).item())
        return pool[idx]

    def summary_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.queues.items()}
