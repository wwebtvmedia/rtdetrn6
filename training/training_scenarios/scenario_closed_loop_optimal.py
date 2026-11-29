#!/usr/bin/env python3
"""
scenario_closed_loop_optimal.py — Closed-Loop Stabilized Controller (Best Optimal Scenario).
Remotely manages Phase 3 joint training by preventing decoder weight drift (dec_wd)
and dynamically targeting PSNR >= 17.0 dB with stable latent dispersion (mu_std >= 0.70).
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from .base_scenario import BaseScenario


class ClosedLoopOptimalScenario(BaseScenario):
    """
    Best Optimal Scenario:
    - Actively bounds decoder drift (dec_wd) to protect PSNR.
    - Uses non-linear anti-windup regulation: relaxes recon_scale when decoder drifts.
    - Dynamically syncs sample images and maintains a live Markdown health report.
    """

    def __init__(
        self,
        remote: bool = True,
        host: str = "ssh8.vast.ai",
        port: int = 24850,
        user: str = "root",
        target_psnr_min: float = 16.5,
        target_psnr_max: float = 19.5,
    ):
        super().__init__(
            name="closed_loop_optimal",
            description="Contrôleur en boucle fermée stabilisé anti-dérive décodeur (Cible PSNR 16.5 - 19.5 dB)",
            remote=remote,
            host=host,
            port=port,
            user=user,
        )
        self.target_psnr_min = target_psnr_min
        self.target_psnr_max = target_psnr_max
        self.history: List[Dict[str, Any]] = []
        self.last_evaluated_epoch: int = -1

    def compute_optimal_knobs(self, trace: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
        """
        Computes optimal knobs from current state.
        Returns (regime_name, knobs_dict, diagnosis_message).
        """
        psnr = trace.get("psnr_live", 12.0)
        dec_wd = trace.get("dec_wd", 150.0)
        ch_std = trace.get("ch_std", 0.60)
        recon_p3 = trace.get("recon_p3", 1.0)

        # Base robust defaults
        knobs = {
            "SUPERVISION_MODE": "manual",
            "DYNAMIC_SUPERVISION_ENABLED": False,
            "DRIFT_WEIGHT": 3.0,
            "DRIFT_LR_MULTIPLIER": 0.35,
            "LR_BOOST_FACTOR": 1.0,
            "EMA_DECAY": 0.9995,
            "PHASE2_CONTRASTIVE_FACTOR": 0.0,
            "TARGET_PSNR_MIN": self.target_psnr_min,
            "TARGET_PSNR_MAX": self.target_psnr_max,
            "TARGET_MU_STD_MIN": 0.70,
            "TARGET_MU_STD_MAX": 0.85,
        }

        # 1. Floor weight regulation based on latent dispersion
        if ch_std < 0.65:
            knobs["MU_STD_FLOOR"] = 0.72
            knobs["MU_STD_FLOOR_WEIGHT"] = 2.5
        elif ch_std > 0.80:
            knobs["MU_STD_FLOOR"] = 0.70
            knobs["MU_STD_FLOOR_WEIGHT"] = 1.5
        else:
            knobs["MU_STD_FLOOR"] = 0.72
            knobs["MU_STD_FLOOR_WEIGHT"] = 2.0

        # 2. Regime Selection & Anti-Windup Clamping
        if (not math.isnan(dec_wd) and dec_wd > 148.0) or (not math.isnan(psnr) and psnr < 15.0):
            regime = "STABILIZATION_DETENSION"
            knobs["PHASE3_RECON_SCALE"] = 0.045
            knobs["CONSISTENCY_WEIGHT"] = 4.0
            msg = (
                f"Dérive décodeur élevée ({dec_wd:.1f}%) ou PSNR faible ({psnr:.2f} dB). "
                f"Régime de dé-tension activé (recon_scale=0.045, cons=4.0) pour stopper l'érosion."
            )
        elif not math.isnan(psnr) and psnr >= 18.0:
            regime = "HIGH_FIDELITY_PLATEAU"
            knobs["PHASE3_RECON_SCALE"] = 0.065
            knobs["CONSISTENCY_WEIGHT"] = 4.2
            knobs["DRIFT_WEIGHT"] = 3.2
            msg = (
                f"Haute fidélité atteinte ({psnr:.2f} dB). "
                f"Maintien de l'équilibre optimal (recon_scale=0.065, drift_weight=3.2)."
            )
        else:
            regime = "PURE_EQUILIBRIUM"
            knobs["PHASE3_RECON_SCALE"] = 0.055
            knobs["CONSISTENCY_WEIGHT"] = 4.2
            msg = (
                f"Régime d'équilibre nominal (PSNR={psnr:.2f} dB, dec_wd={dec_wd:.1f}%). "
                f"Recon_scale=0.055, cons=4.2."
            )

        return regime, knobs, msg

    def assess_health(self, trace: Dict[str, Any]) -> str:
        psnr = trace.get("psnr_live", 0.0)
        dec_wd = trace.get("dec_wd", 0.0)
        ch_std = trace.get("ch_std", 0.0)

        if math.isnan(psnr):
            return "UNKNOWN"
        if psnr >= 16.5 and dec_wd <= 147.0 and ch_std >= 0.68:
            return "HEALTHY_OPTIMAL (🟢)"
        elif psnr >= 13.0 and dec_wd <= 152.0:
            return "STABLE_RECOVERING (🟡)"
        else:
            return "NEEDS_DETENSION (🟠)"

    def evaluate_and_step(self) -> Dict[str, Any]:
        """Performs one monitoring step, syncs images, updates knobs if new epoch."""
        self.logger.info("--- Exécution de l'étape de contrôle pour [%s] ---", self.name)

        trace = self.fetch_latest_trace()
        if not trace:
            self.logger.warning("Impossible de lire les métriques TRACE récentes.")
            return {"status": "NO_DATA", "health_status": "UNKNOWN"}

        cur_epoch = trace.get("epoch", -1)
        self.logger.info(
            "Époque observée : ep%d | PSNR live: %.2f dB | Dérive décodeur: %.1f%% | ch_std: %.3f",
            cur_epoch,
            trace.get("psnr_live", float("nan")),
            trace.get("dec_wd", float("nan")),
            trace.get("ch_std", float("nan")),
        )

        # Sync recent sample images
        new_images = self.sync_images(limit=3)

        # Compute optimal parameters
        regime, knobs, msg = self.compute_optimal_knobs(trace)
        health = self.assess_health(trace)

        # Apply knobs only if not already applied or epoch progressed
        applied = False
        if cur_epoch != self.last_evaluated_epoch:
            applied = self.apply_knobs(knobs)
            self.last_evaluated_epoch = cur_epoch
            self.history.append(trace)
        else:
            self.logger.info("Époque %d déjà synchronisée. Pas de réécriture nécessaire.", cur_epoch)

        assessment = {
            "epoch": cur_epoch,
            "regime": regime,
            "health_status": health,
            "message": msg,
            "knobs_applied": knobs,
            "new_images_count": len(new_images),
            "applied": applied,
        }

        # Update verification report
        self.generate_verification_report(self.history, assessment)
        self.logger.info("Rapport mis à jour : %s", self.report_file)

        return assessment
