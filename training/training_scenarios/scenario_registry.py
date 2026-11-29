#!/usr/bin/env python3
"""
scenario_registry.py — Registry of available training scenarios.
"""

from typing import Dict, Type
from .base_scenario import BaseScenario
from .scenario_closed_loop_optimal import ClosedLoopOptimalScenario
from .scenario_triphase_fusion_ratchet import TriPhaseFusionRatchetScenario


class PureEquilibriumScenario(BaseScenario):
    """Scenario E: Pure Equilibrium Baseline (cons=4.2, recon=0.06, drift=3.0)."""

    def __init__(self, **kwargs):
        super().__init__(
            name="pure_equilibrium",
            description="Scénario Équilibre Pur Statique (cons=4.2, recon_s=0.06, floor=0.72x2.0)",
            **kwargs,
        )
        self.history = []

    def evaluate_and_step(self) -> Dict:
        trace = self.fetch_latest_trace()
        if not trace:
            return {"status": "NO_DATA"}
        knobs = {
            "SUPERVISION_MODE": "manual",
            "DYNAMIC_SUPERVISION_ENABLED": False,
            "PHASE3_RECON_SCALE": 0.060,
            "CONSISTENCY_WEIGHT": 4.2,
            "DRIFT_WEIGHT": 3.0,
            "MU_STD_FLOOR": 0.72,
            "MU_STD_FLOOR_WEIGHT": 2.0,
            "LR_BOOST_FACTOR": 1.0,
            "EMA_DECAY": 0.9995,
        }
        self.apply_knobs(knobs)
        self.sync_images(limit=2)
        if trace not in self.history:
            self.history.append(trace)
        assessment = {
            "epoch": trace.get("epoch"),
            "regime": "STATIC_EQUILIBRIUM",
            "health_status": "MONITORED",
            "message": "Application du profil équilibre pur statique.",
            "knobs_applied": knobs,
        }
        self.generate_verification_report(self.history, assessment)
        return assessment


SCENARIOS: Dict[str, Type[BaseScenario]] = {
    "triphase_fusion_ratchet": TriPhaseFusionRatchetScenario,
    "closed_loop_optimal": ClosedLoopOptimalScenario,
    "pure_equilibrium": PureEquilibriumScenario,
}


def get_scenario(name: str = "triphase_fusion_ratchet", **kwargs) -> BaseScenario:
    if name not in SCENARIOS:
        raise ValueError(f"Scenario '{name}' non reconnu. Disponibles: {list(SCENARIOS.keys())}")
    return SCENARIOS[name](**kwargs)


def list_scenarios() -> Dict[str, str]:
    return {k: v.__doc__.strip().split("\n")[0] for k, v in SCENARIOS.items()}
