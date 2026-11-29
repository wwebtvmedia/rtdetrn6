"""
training_scenarios — Modular scenarios for training management, dynamic supervision,
and multi-metric verification across local and remote instances.
"""

from .base_scenario import BaseScenario
from .scenario_closed_loop_optimal import ClosedLoopOptimalScenario
from .scenario_registry import get_scenario, list_scenarios

__all__ = ["BaseScenario", "ClosedLoopOptimalScenario", "get_scenario", "list_scenarios"]
