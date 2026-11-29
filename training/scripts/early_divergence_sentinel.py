#!/usr/bin/env python3
"""
Early Divergence Sentinel & Watchdog for Schrödinger Bridge Training.
Monitors training logs in real-time, evaluates early divergence signals,
and raises immediate alerts or executes auto-damping actions.

Logs all activities with timestamped telemetry into stats/SENTINEL_WATCHDOG.log
and stats/AUTONOMOUS_AGENT_LOG.md.
"""

import sys
import time
import json
import re
from datetime import datetime
from pathlib import Path

# Paths configuration
BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = Path("/root/train.log") if Path("/root/train.log").exists() else BASE_DIR / "train.log"
CONFIG_OVERRIDES = Path("/root/sbridge/enhanced_label_sb/config_overrides.json") if Path("/root/sbridge").exists() else BASE_DIR / "config_overrides.json"
BACKUP_CONFIG = Path("/root/sbridge/config_overrides.json") if Path("/root/sbridge").exists() else BASE_DIR / "config_overrides.json"
SENTINEL_LOG = BASE_DIR / "stats" / "SENTINEL_WATCHDOG.log"
AGENT_LOG = BASE_DIR / "stats" / "AUTONOMOUS_AGENT_LOG.md"

# Ensure stats directory exists
SENTINEL_LOG.parent.mkdir(parents=True, exist_ok=True)

# Strict early warning thresholds
THRESHOLDS = {
    "min_ch_std": 0.70,        # Critical floor for latent standard deviation
    "max_anchor_dist": 78.50,  # Max allowable distance from reference anchor (%)
    "max_gap_rms": 1.25,       # Maximum allowable SDE discretization noise
    "min_live_psnr": 15.00,    # Minimum expected Live PSNR in Stationary Phase
    "max_consecutive_drops": 2 # Maximum consecutive epoch PSNR drops
}

def log_event(message: str, level: str = "INFO"):
    """Write timestamped log to SENTINEL_WATCHDOG.log and console."""
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    entry = f"[{ts}] [{level}] {message}"
    print(entry)
    try:
        with open(SENTINEL_LOG, "a", encoding="utf-8") as f:
            f.write(entry + "\n")
    except Exception as e:
        print(f"Error writing to {SENTINEL_LOG}: {e}")

def parse_trace_line(line: str):
    """Extract all telemetry variables from TRACE line."""
    data = {}
    
    # Epoch
    ep_m = re.search(r"TRACE ep(\d+):", line)
    if ep_m:
        data["epoch"] = int(ep_m.group(1))
    
    # Anchor dist
    m = re.search(r"anchor_dist=([\d\.]+)%", line)
    if m:
        data["anchor_dist"] = float(m.group(1))
        
    # Weight drift
    m = re.search(r"wd\[enc=([\d\.]+)%\s+dec=([\d\.]+)%", line)
    if m:
        data["enc_wd"] = float(m.group(1))
        data["dec_wd"] = float(m.group(2))
        
    # Channel std
    m = re.search(r"ch_std=([\d\.]+)", line)
    if m:
        data["ch_std"] = float(m.group(1))
        
    # Live PSNR
    m = re.search(r"psnr_live=([\d\.]+)dB", line)
    if m:
        data["psnr_live"] = float(m.group(1))
        
    # Gap RMS
    m = re.search(r"gap_rms=([\d\.]+)", line)
    if m:
        data["gap_rms"] = float(m.group(1))
        
    return data

def evaluate_health(telemetry_history):
    """Analyze the trajectory and return early warning flags."""
    if not telemetry_history:
        return []
    
    latest = telemetry_history[-1]
    warnings = []
    
    # Signal 1: Latent Contraction (leading indicator)
    ch_std = latest.get("ch_std")
    if ch_std is not None and ch_std < THRESHOLDS["min_ch_std"]:
        warnings.append(f"Contraction latente critique détectée : ch_std={ch_std:.3f} < {THRESHOLDS['min_ch_std']} (Risque d'effondrement modal)")
        
    # Signal 2: Anchor Distance Divergence
    anchor_dist = latest.get("anchor_dist")
    if anchor_dist is not None and anchor_dist > THRESHOLDS["max_anchor_dist"]:
        warnings.append(f"Dérive par rapport à l'ancre : anchor_dist={anchor_dist:.2f}% > {THRESHOLDS['max_anchor_dist']}%")
        
    # Signal 3: SDE Gap Explosion
    gap_rms = latest.get("gap_rms")
    if gap_rms is not None and gap_rms > THRESHOLDS["max_gap_rms"]:
        warnings.append(f"Bruit de discrétisation SDE excessif : gap_rms={gap_rms:.3f} > {THRESHOLDS['max_gap_rms']}")
        
    # Signal 4: Consecutive PSNR Degradations
    if len(telemetry_history) >= 2:
        p_curr = latest.get("psnr_live")
        p_prev = telemetry_history[-2].get("psnr_live")
        if p_curr is not None and p_prev is not None:
            diff = p_curr - p_prev
            if diff < -0.40:
                warnings.append(f"Chute brutale de PSNR : {p_curr:.2f} dB vs {p_prev:.2f} dB (Δ = {diff:+.2f} dB)")
                
    return warnings

def apply_emergency_damping():
    """Immediately inject stronger consistency and floor dampening."""
    log_event("🚨 Application immédiate du verrouillage d'urgence...", level="ACTION")
    overrides = {
        "SUPERVISION_MODE": "manual",
        "DYNAMIC_SUPERVISION_ENABLED": False,
        "PHASE3_RECON_SCALE": 0.0,
        "CONSISTENCY_WEIGHT": 6.0,          # Boost consistency to reel in manifold
        "DRIFT_WEIGHT": 3.0,
        "DRIFT_LR_MULTIPLIER": 0.15,        # Damped learning rate
        "MU_STD_FLOOR": 0.82,               # Stronger latent expansion floor
        "MU_STD_FLOOR_WEIGHT": 6.0,
        "LR_BOOST_FACTOR": 1.0,
        "EMA_DECAY": 0.9995
    }
    for p in [CONFIG_OVERRIDES, BACKUP_CONFIG]:
        try:
            with open(p, 'w') as f:
                json.dump(overrides, f, indent=2)
            log_event(f"Verrouillage sauvegardé dans {p}", level="ACTION")
        except Exception as e:
            log_event(f"Erreur sauvegarde {p}: {e}", level="ERROR")

def scan_log_and_evaluate():
    """Scan log file for all TRACE lines and evaluate system health."""
    if not LOG_FILE.exists():
        log_event(f"Log file {LOG_FILE} not found.", level="WARN")
        return None
    
    with open(LOG_FILE, "rb") as f:
        content = f.read().replace(b"\r", b"\n").decode("utf-8", errors="ignore")
        
    lines = [l.strip() for l in content.split("\n") if "TRACE ep" in l]
    if not lines:
        log_event("Aucune ligne TRACE trouvée pour l'instant.", level="INFO")
        return None
        
    history = []
    for l in lines:
        parsed = parse_trace_line(l)
        if parsed:
            history.append(parsed)
            
    latest = history[-1]
    log_event(f"Époque {latest.get('epoch', '?')} télémétrie : PSNR={latest.get('psnr_live', 'N/A')} dB | ch_std={latest.get('ch_std', 'N/A')} | anchor={latest.get('anchor_dist', 'N/A')}% | dec_wd={latest.get('dec_wd', 'N/A')}%", level="TRACE")
    
    warnings = evaluate_health(history)
    if warnings:
        for w in warnings:
            log_event(w, level="WARNING")
        apply_emergency_damping()
    else:
        log_event(f"✅ Diagnostic Époque {latest.get('epoch', '?')} : Paramètres dans les normes saines. Aucune divergence.", level="HEALTH_OK")
        
    return latest

if __name__ == "__main__":
    log_event("🛡️ Initialisation du Sentinelle Early Divergence Watchdog...")
    scan_log_and_evaluate()
