# 🎛️ Training Scenarios & Remote Strategy Controller

Modular scenarios to supervise, monitor, and dynamically regulate training loops running locally or on remote GPU instances (Vast.ai) **without altering any core training code**.

---

## 🚀 Quick Start

### 1. Execute a Single Evaluation Step (Remote Vast.ai)
Inspects the latest epoch metrics, synchronizes newly generated sample images, computes the optimal control parameters, and updates `config_overrides.json`:

```bash
python3 training_scenarios/run_scenario.py --remote --once
```

### 2. Run Continuous Autonomous Controller Daemon
Runs in the background, inspecting every 5 minutes ($300\text{ s}$), adjusting knobs dynamically, and logging progression:

```bash
# In terminal
python3 training_scenarios/run_scenario.py --remote --interval 300

# Or in background with persistent logging
nohup python3 -u training_scenarios/run_scenario.py --remote --interval 300 >> logs/scenario_closed_loop_optimal.log 2>&1 &
```

### 3. List Available Scenarios
```bash
python3 training_scenarios/run_scenario.py --list
```

Available Scenarios:
* `triphase_fusion_ratchet` (Default / Golden Strategy) : Stratégie Triphasée Fusion & Ratchet Contrôlé (Alternance Liberté/Consolidation, double gel, ancre fixée, Recipe 9, anti-yank sentinel, Cible PSNR $17.0\text{--}20.0\text{ dB}$).
* `closed_loop_optimal` : Contrôleur adaptatif anti-dérive décodeur (Cible PSNR $16.5\text{--}19.5\text{ dB}$).
* `pure_equilibrium` : Baseline statique d'équilibre pur (`cons=4.2`, `recon_s=0.06`, `floor=0.72x2.0`).

---

## 📁 Artifacts & Verification Logs

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **Execution Log** | [`logs/scenario_triphase_fusion_ratchet.log`](file:///home/pc/sby/enhancedoptimaltransport/logs/scenario_triphase_fusion_ratchet.log) | Detailed timestamps, metrics, and applied overrides per step. |
| **Verification Report** | [`stats/scenario_triphase_fusion_ratchet_report.md`](file:///home/pc/sby/enhancedoptimaltransport/stats/scenario_triphase_fusion_ratchet_report.md) | Live Markdown health report with 10-epoch progression table and diagnostics. |
| **Sample Images** | `samples_recus/scenario_triphase_fusion_ratchet/` | Dynamically downloaded PNG reconstructions and generation grids. |
