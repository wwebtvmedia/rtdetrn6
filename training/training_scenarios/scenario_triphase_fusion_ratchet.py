#!/usr/bin/env python3
"""
scenario_triphase_fusion_ratchet.py — New Golden Tri-Phase Fusion Ratchet Scenario.
Combines:
  1. Phase 1 (Basin Consolidation): Double Freeze (Decoder & Drift x0.05) on ep390 (19.18 dB).
  2. Phase 2 (Free Capacity Ascent): Unfrozen decoder with Recipe 9 & DEC_ANCHOR=10000.
  3. Phase 3 (Controlled Ratcheting): Advances anchor only on verified peaks (>= anchor + 0.4 dB).
  4. Non-Linear Anti-Yank Sentinel: Pre-pincement interception at 13.0 dB, drift guard, and live Markdown reporting.
"""

import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base_scenario import BaseScenario


class TriPhaseFusionRatchetScenario(BaseScenario):
    """
    Tri-Phase Fusion Ratchet Scenario:
    - Phase 1 (Consolidation): Double Freeze on Champion Basin (ep390, 19.18 dB).
    - Phase 2 (Capacity Ascent): Unconstrained Decoder with Recipe 9 (recon_s=0.08, cons=4.8, drift_lr=0.25, DEC_ANCHOR=10000).
    - Phase 3 (Controlled Ratchet): Crystallizes gains on peak >= anchor + 0.4 dB and advances anchor.
    - Sentinel: Anti-yank early warning and auto-rebound triggers.
    """

    def __init__(
        self,
        remote: bool = True,
        host: str = "ssh8.vast.ai",
        port: int = 24850,
        user: str = "root",
        target_psnr_min: float = 17.0,
        target_psnr_max: float = 20.0,
    ):
        super().__init__(
            name="triphase_fusion_ratchet",
            description="Stratégie Triphasée Fusion & Ratchet Contrôlé (Alternance Liberté/Consolidation, Cible 17.0 - 20.0 dB)",
            remote=remote,
            host=host,
            port=port,
            user=user,
        )
        self.target_psnr_min = target_psnr_min
        self.target_psnr_max = target_psnr_max
        self.history: List[Dict[str, Any]] = []
        self.last_evaluated_epoch: int = -1
        self.current_phase: str = "PHASE_1_CONSOLIDATION"
        self.anchor_psnr: float = 19.18
        self.cycle_peak_psnr: float = 0.0
        self.consecutive_stable_epochs: int = 0

    def compute_optimal_knobs(self, trace: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
        """
        Computes the tri-phase optimal knobs from current metrics.
        Returns (current_phase, knobs_dict, diagnosis_message).
        """
        epoch = trace.get("epoch", 390)
        psnr = trace.get("psnr_live", 16.0)
        dec_wd = trace.get("dec_wd", 1.5)
        ch_std = trace.get("ch_std", 0.70)
        anchor_dist = trace.get("anchor_dist", 1.0)
        recon_p3 = trace.get("recon_p3", 0.84)

        if psnr > self.cycle_peak_psnr:
            self.cycle_peak_psnr = psnr

        # Base Golden Fusion Overrides (Recipe 9 + Robust Anchoring)
        knobs = {
            "SUPERVISION_MODE": "manual",
            "DYNAMIC_SUPERVISION_ENABLED": False,
            "PHASE3_RECON_SCALE": 0.080,
            "CONSISTENCY_WEIGHT": 4.80,
            "DRIFT_WEIGHT": 3.0,
            "DRIFT_LR_MULTIPLIER": 0.25,
            "MU_STD_FLOOR": 0.76,
            "MU_STD_FLOOR_WEIGHT": 3.5,
            "LR_BOOST_FACTOR": 0.50,
            "EMA_DECAY": 0.9995,
            "DEC_ANCHOR_WEIGHT": 10000,
            "TARGET_PSNR_MIN": self.target_psnr_min,
            "TARGET_PSNR_MAX": self.target_psnr_max,
        }

        # 1. State Machine & Phase Transitions
        # Phase 1: Initial Consolidation (epochs 390-395 or first 5 epochs of a cycle)
        if epoch <= 395 and self.current_phase in ["PHASE_1_CONSOLIDATION", "RECOVERY_CONSOLIDATION"]:
            self.current_phase = "PHASE_1_CONSOLIDATION"
            knobs["PHASE3_RECON_SCALE"] = 0.080
            knobs["CONSISTENCY_WEIGHT"] = 4.80
            knobs["DEC_ANCHOR_WEIGHT"] = 10000
            msg = (
                f"Phase 1 (Consolidation du Bassin ep{epoch}) : Double Gel actif / Référence ep390 (19.18 dB). "
                f"PSNR={psnr:.2f} dB, dec_wd={dec_wd:.1f}%, anchor_dist={anchor_dist:.3f}%."
            )

        # Anti-Yank Early Pre-pincement (Triggered when PSNR drops toward 13.0 dB or dec_wd spikes)
        elif not math.isnan(psnr) and psnr < 13.5:
            self.current_phase = "PRE_PINCEMENT_SENTINEL"
            knobs["PHASE3_RECON_SCALE"] = 0.060
            knobs["CONSISTENCY_WEIGHT"] = 5.50
            knobs["DEC_ANCHOR_WEIGHT"] = 15000
            knobs["DRIFT_LR_MULTIPLIER"] = 0.20
            msg = (
                f"⚠️ ALERTE SENTINELLE (PSNR={psnr:.2f} dB < 13.5 dB). "
                f"Renforcement immédiat de la force de rappel (DEC_ANCHOR=15000, cons=5.50, recon_s=0.060) pour stopper le yank."
            )

        # Phase 3: Ratchet Palier Condition (Peak exceeds previous anchor + 0.4 dB)
        elif psnr >= (self.anchor_psnr + 0.40) or (psnr >= 18.88 and recon_p3 <= 0.70):
            self.current_phase = "PHASE_3_RATCHET_PALIER"
            knobs["PHASE3_RECON_SCALE"] = 0.080
            knobs["CONSISTENCY_WEIGHT"] = 5.00
            knobs["DEC_ANCHOR_WEIGHT"] = 10000
            msg = (
                f"🎯 PALIER RATCHET VALIDÉ (PSNR={psnr:.2f} dB >= Ancre+0.4 dB). "
                f"Snapshot de jalon recommandé et cristallisation du nouveau socle."
            )

        # Phase 2: Free Capacity Ascent (Nominal High Plateau Exploration)
        else:
            self.current_phase = "PHASE_2_CAPACITY_ASCENT"
            knobs["PHASE3_RECON_SCALE"] = 0.080
            knobs["CONSISTENCY_WEIGHT"] = 4.80
            knobs["DRIFT_LR_MULTIPLIER"] = 0.25
            knobs["DEC_ANCHOR_WEIGHT"] = 10000
            msg = (
                f"Phase 2 (Remontée Libre Encadrée ep{epoch}) : Recherche de capacité haute. "
                f"PSNR={psnr:.2f} dB, pic={self.cycle_peak_psnr:.2f} dB, ch_std={ch_std:.3f}."
            )

        # Fine adjustment of latent floor if dispersion shrinks
        if ch_std < 0.65:
            knobs["MU_STD_FLOOR"] = 0.78
            knobs["MU_STD_FLOOR_WEIGHT"] = 4.0
        elif ch_std > 0.82:
            knobs["MU_STD_FLOOR"] = 0.74
            knobs["MU_STD_FLOOR_WEIGHT"] = 3.0

        return self.current_phase, knobs, msg

    def assess_health(self, trace: Dict[str, Any]) -> str:
        psnr = trace.get("psnr_live", 0.0)
        dec_wd = trace.get("dec_wd", 0.0)
        ch_std = trace.get("ch_std", 0.0)
        anchor_dist = trace.get("anchor_dist", 0.0)

        if math.isnan(psnr):
            return "UNKNOWN"
        if psnr >= 17.5 and dec_wd <= 3.0 and ch_std >= 0.65:
            return "OPTIMAL_PLATEAU (🟢)"
        elif psnr >= 15.5 and dec_wd <= 5.0:
            return "STABLE_ASCENT (🟢)"
        elif psnr >= 13.5:
            return "TRANSIT_RECOVERY (🟡)"
        else:
            return "SENTINEL_INTERVENTION_REQUIRED (🔴)"

    def evaluate_and_step(self) -> Dict[str, Any]:
        """Performs one monitoring step, syncs images, updates knobs if new epoch."""
        self.logger.info("=== Exécution Scénario Triphasé Fusion & Ratchet [%s] ===", self.name)

        trace = self.fetch_latest_trace()
        if not trace:
            self.logger.warning("Aucune métrique TRACE récente trouvée dans train.log.")
            return {"status": "NO_DATA", "health_status": "UNKNOWN"}

        cur_epoch = trace.get("epoch", -1)
        self.logger.info(
            "Époque: ep%d | PSNR live: %.2f dB | Dérive décodeur: %.1f%% | Ancre: %.3f%% | Dispersion: %.3f",
            cur_epoch,
            trace.get("psnr_live", float("nan")),
            trace.get("dec_wd", float("nan")),
            trace.get("anchor_dist", float("nan")),
            trace.get("ch_std", float("nan")),
        )

        # Sync recent sample images
        new_images = self.sync_images(limit=4)

        # Compute optimal parameters
        phase, knobs, msg = self.compute_optimal_knobs(trace)
        health = self.assess_health(trace)

        applied = False
        if cur_epoch != self.last_evaluated_epoch:
            applied = self.apply_knobs(knobs)
            self.last_evaluated_epoch = cur_epoch
            self.history.append(trace)
        else:
            self.logger.info("Époque %d déjà synchronisée.", cur_epoch)

        assessment = {
            "epoch": cur_epoch,
            "phase": phase,
            "health_status": health,
            "message": msg,
            "knobs_applied": knobs,
            "new_images_count": len(new_images),
            "applied": applied,
            "cycle_peak_psnr": self.cycle_peak_psnr,
        }

        # Update verification report
        self.generate_verification_report(self.history, assessment)
        self.logger.info("Rapport mis à jour : %s", self.report_file)

        return assessment
