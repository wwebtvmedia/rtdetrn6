#!/usr/bin/env python3
"""
vast_training_manager.py — Local autonomous watchdog and manager for Vast.ai training & VHDL cosim.

Capabilities:
1. Periodically queries remote health (GPU, epochs, losses, TRACE, SONDES, probe_psnr).
2. Automatically relaunches training and archive_best.sh on Vast.ai if process died.
3. Synchronizes training logs, updates the local log base (stats/stats_history.jsonl
   + stats/errors_log.jsonl, no SQL) and regenerates stats/convergence_report.md.
4. Downloads newly generated probe & reconstruction images to samples_recus/phase3/.
5. Monitors local VHDL cosimulation driver & DSP workers.
6. Can run in daemon mode (continuous loop) or single-check mode (--once).

Usage:
    python3 scripts/vast_training_manager.py --once
    python3 scripts/vast_training_manager.py --interval 600
    nohup python3 -u scripts/vast_training_manager.py >> logs/vast_manager.log 2>&1 &
"""

import argparse
import datetime
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Paths
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATS_DIR = ROOT / "stats"
SAMPLES_DIR = ROOT / "samples_recus" / "phase3"
LOG_EXTRACTS = STATS_DIR / "train_log_extracts.txt"
STATS_HISTORY = STATS_DIR / "stats_history.jsonl"
COLLECT_STATS_SCRIPT = HERE / "collect_stats.py"
REPORT_SCRIPT = HERE / "training_report.py"
REPORT_FILE = STATS_DIR / "convergence_report.md"
LOCAL_RUN_DIR = Path("/home/pc/e2e_run")
LOCAL_VHDL_DIR = ROOT / "openvhdl"

# Default SSH Configuration
DEFAULT_SSH_HOST = "ssh8.vast.ai"
DEFAULT_SSH_PORT = 24850
DEFAULT_SSH_USER = "root"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("VastManager")


def run_ssh(host: str, port: int, user: str, cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    ssh_cmd = [
        "ssh", "-p", str(port),
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "StrictHostKeyChecking=no",
        f"{user}@{host}",
        cmd
    ]
    return subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)


class VastTrainingManager:
    def __init__(self, host=DEFAULT_SSH_HOST, port=DEFAULT_SSH_PORT, user=DEFAULT_SSH_USER):
        self.host = host
        self.port = port
        self.user = user
        STATS_DIR.mkdir(parents=True, exist_ok=True)
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    def check_remote_health(self):
        """Query remote status, extract metrics, and check process health."""
        remote_script = r"""
        date -u +"%Y-%m-%d %H:%M:%S UTC"
        echo "=== PROCESSES ==="
        pgrep -c -f "[r]un_headless_training|[l]aunch_training.sh" || echo "0"
        pgrep -c -f "[a]rchive_best.sh" || echo "0"
        echo "=== GPU ==="
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader || echo "GPU_ERR"
        echo "=== BEST_PSNR ==="
        BEST=$(cat /root/sbridge/ckpt_archive/best.txt 2>/dev/null || echo "N/A")
        echo "RECORD_BEST_PSNR: ${BEST} dB"
        echo "=== LATEST_LOGS ==="
        L=$(grep -an "Loaded checkpoint from epoch" ~/train.log 2>/dev/null | tail -1 | cut -d: -f1)
        if [ -n "$L" ]; then
            tail -n +$L ~/train.log | tr "\r" "\n" | grep -a "Epoch .* complete" | tail -1
            tail -n +$L ~/train.log | grep -a "TRACE ep" | tail -1
            tail -n +$L ~/train.log | grep -a "SONDES ep" | tail -1
        else
            grep -a "Epoch .* complete" ~/train.log 2>/dev/null | tail -1
            grep -a "TRACE ep" ~/train.log 2>/dev/null | tail -1
            grep -a "SONDES ep" ~/train.log 2>/dev/null | tail -1
        fi
        """
        try:
            res = run_ssh(self.host, self.port, self.user, remote_script, timeout=30)
            if res.returncode != 0:
                logger.error("SSH command failed: %s", res.stderr.strip())
                return None
            return res.stdout
        except Exception as e:
            logger.error("SSH connection error: %s", e)
            return None

    def ensure_remote_processes(self, health_output: str):
        """Auto-restart training or archive daemon if down."""
        if not health_output:
            return

        lines = health_output.strip().split("\n")
        training_count = 0
        archive_count = 0
        
        try:
            p_idx = next(i for i, l in enumerate(lines) if "=== PROCESSES ===" in l)
            training_count = int(lines[p_idx + 1].strip())
            archive_count = int(lines[p_idx + 2].strip())
        except Exception as e:
            logger.warning("Could not parse process count: %s", e)

        # 1. Training process check
        if training_count == 0:
            logger.warning("⚠️ Training process is DEAD on remote! Attempting autonomous restart...")
            restart_cmd = """
            cd /root/sbridge
            if [ -f launch_training.sh ]; then
                setsid nohup /root/sbridge/launch_training.sh >> /root/train.log 2>&1 < /dev/null &
            else
                setsid nohup python -u -c "import sys; sys.path.insert(0,\"src\"); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
            fi
            """
            res = run_ssh(self.host, self.port, self.user, restart_cmd)
            if res.returncode == 0:
                logger.info("✅ Training process restarted on remote.")
            else:
                logger.error("❌ Failed to restart training: %s", res.stderr)
        else:
            logger.info("✅ Remote training running (%d worker processes).", training_count)

        # 2. Archive daemon check
        if archive_count == 0:
            logger.warning("⚠️ archive_best.sh is DEAD on remote! Restarting...")
            res = run_ssh(self.host, self.port, self.user, "setsid nohup /bin/bash /root/archive_best.sh > /root/archive_best.log 2>&1 < /dev/null &")
            if res.returncode == 0:
                logger.info("✅ archive_best.sh restarted on remote.")

    def sync_stats_and_samples(self):
        """Extract remote log lines, update log base (stats + errors), report, rsync probe images."""
        # 1. Log extract (incl. error lines -> stats/errors_log.jsonl log base)
        extract_cmd = ("grep -a -E 'TRACE ep|SONDES ep|Epoch [0-9]+ complete|Total Loss:|config_overrides applied"
                       "|AUTO-GUARD|AUTO-HEAL|AUTO-ARCHIVE|AUTO-PHASE3|Loaded checkpoint from epoch"
                       "| - ERROR - |Traceback|RuntimeError|CUDA (error|out of memory)|NaN detected"
                       "| - WARNING - ' ~/train.log")
        try:
            res = run_ssh(self.host, self.port, self.user, extract_cmd, timeout=40)
            if res.returncode == 0 and res.stdout.strip():
                LOG_EXTRACTS.write_text(res.stdout)
                # Run local collect_stats.py then rebuild the convergence report
                if COLLECT_STATS_SCRIPT.exists():
                    subprocess.run([sys.executable, str(COLLECT_STATS_SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    logger.info("✅ Stats history updated.")
                self.generate_report()
        except Exception as e:
            logger.warning("Failed to extract remote log stats: %s", e)

        # 2. Rsync samples
        rsync_cmd = [
            "rsync", "-avz", "--quiet",
            "-e", f"ssh -p {self.port} -o StrictHostKeyChecking=no",
            f"{self.user}@{self.host}:/root/sbridge/enhanced_label_sb/samples/*.png",
            str(SAMPLES_DIR) + "/"
        ]
        try:
            subprocess.run(rsync_cmd, timeout=60)
            logger.info("✅ Remote samples synced to %s.", SAMPLES_DIR)
        except Exception as e:
            logger.warning("Sample rsync failed: %s", e)

    def generate_report(self):
        """Rebuild convergence report from the local log base (no SQL)."""
        if not REPORT_SCRIPT.exists():
            logger.warning("Report script missing: %s", REPORT_SCRIPT)
            return
        res = subprocess.run([sys.executable, str(REPORT_SCRIPT)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            logger.info("✅ Convergence report written to %s", REPORT_FILE)
        else:
            logger.warning("Report generation failed: %s", res.stderr.strip()[-300:])

    def check_local_vhdl(self):
        """Monitor local VHDL cosimulation processes."""
        try:
            res = subprocess.run(["pgrep", "-af", "cosim_e2e_ode.py driver"], stdout=subprocess.PIPE, text=True)
            dsp_res = subprocess.run(["pgrep", "-c", "-f", "dsp_cosim_tb"], stdout=subprocess.PIPE, text=True)
            dsp_count = int(dsp_res.stdout.strip()) if dsp_res.stdout.strip().isdigit() else 0
            
            if res.stdout.strip():
                logger.info("✅ Local VHDL driver active (DSP workers: %d).", dsp_count)
            else:
                logger.warning("⚠️ Local VHDL driver is NOT running.")
                # If driver dead, auto-restart
                if LOCAL_RUN_DIR.exists() and (LOCAL_VHDL_DIR / "cosim_e2e_ode.py").exists():
                    logger.info("Attempting auto-restart of local VHDL cosim driver...")
                    drv_cmd = f"cd {LOCAL_VHDL_DIR} && setsid nohup {sys.executable} -u cosim_e2e_ode.py driver --run-dir {LOCAL_RUN_DIR} >> {LOCAL_RUN_DIR}/driver.log 2>&1 < /dev/null &"
                    subprocess.run(drv_cmd, shell=True)
        except Exception as e:
            logger.warning("Local VHDL check error: %s", e)

    def adapt_vae_coefficient(self, health: str):
        """External controller: Bypasses internal supervision and actively controls hyperparameters."""
        m_psnr = re.search(r"(?:psnr_live|probe_psnr)=([\d.]+)dB", health)
        m_trend = re.search(r"trend=([A-Za-z0-9_+\-().]+)", health)
        m_attr = re.search(r"attr\[encback=([\d.]+) decback=([\d.]+)\]", health)
        m_mu = re.search(r"mu_std_batch\[.*?moy=([\d.]+)\]", health) or re.search(r"ch_std=([\d.]+)", health) or re.search(r"mu_std: ([\d.]+)", health)

        psnr = float(m_psnr.group(1)) if m_psnr else None
        trend = m_trend.group(1) if m_trend else "UNKNOWN"
        encback = float(m_attr.group(1)) if m_attr else None
        decback = float(m_attr.group(2)) if m_attr else None
        mu_std = float(m_mu.group(1)) if m_mu else None

        recon_scale = 0.35
        cons_weight = 3.0
        div_weight = 0.35
        floor_weight = 1.2
        drift_weight = 3.0
        drift_lr_mult = 0.35

        # Adjust floor weight based on latent dispersion
        if mu_std is not None and mu_std < 0.70:
            floor_weight = 1.6
        elif mu_std is not None and mu_std >= 0.75:
            floor_weight = 1.0

        if psnr is not None:
            if psnr < 16.0:
                recon_scale = 0.40
                cons_weight = 3.0
                reason = f"PSNR ({psnr:.2f}dB < 16.0dB) -> renfort reconstruction multi-objectifs recon_scale=0.40, cons=3.0"
            elif psnr < 18.0:
                recon_scale = 0.35
                cons_weight = 3.0
                reason = f"PSNR ({psnr:.2f}dB < 18.0dB) -> régime standard stabilisé recon_scale=0.35, cons=3.0"
            elif psnr > 19.5:
                recon_scale = 0.30
                cons_weight = 2.8
                reason = f"PSNR élevé ({psnr:.2f}dB > 19.5dB) -> équilibrage léger recon_scale=0.30"
            else:
                reason = f"Régime nominal (PSNR {psnr:.2f}dB, {trend}) -> maintien recon_scale={recon_scale}"
        else:
            reason = "Option 1 baseline joint training (recon_scale=0.35)"

        overrides = {
            "SUPERVISION_MODE": "manual",
            "TARGET_PSNR_MIN": 17.5,
            "TARGET_PSNR_MAX": 21.0,
            "TARGET_MU_STD_MIN": 0.72,
            "TARGET_MU_STD_MAX": 0.85,
            "DYNAMIC_SUPERVISION_ENABLED": False,
            "CONSISTENCY_WEIGHT": cons_weight,
            "DIVERSITY_WEIGHT": div_weight,
            "DRIFT_WEIGHT": drift_weight,
            "DRIFT_LR_MULTIPLIER": drift_lr_mult,
            "PHASE2_CONTRASTIVE_FACTOR": 0.0,
            "PHASE3_RECON_SCALE": recon_scale,
            "MU_STD_FLOOR": 0.72,
            "MU_STD_FLOOR_WEIGHT": floor_weight
        }
        cmd = f"cat << 'EOF' > /root/sbridge/enhanced_label_sb/config_overrides.json\n{json.dumps(overrides, indent=2)}\nEOF\n"
        res = run_ssh(self.host, self.port, self.user, cmd, timeout=10)
        if res.returncode == 0:
            logger.info("  🎯 [External Controller] %s (recon_s=%.3f, cons=%.1f, div_w=%.2f, floor_w=%.1f, drift_lr_m=%.2f)",
                        reason, recon_scale, cons_weight, div_weight, floor_weight, drift_lr_mult)

    def run_iteration(self):
        logger.info("--- Starting Watchdog Inspection ---")
        health = self.check_remote_health()
        if health:
            self.ensure_remote_processes(health)
            self.sync_stats_and_samples()
            best_psnr = "N/A"
            for line in health.strip().split("\n"):
                if "RECORD_BEST_PSNR:" in line:
                    best_psnr = line.split("RECORD_BEST_PSNR:")[1].strip()
                if any(k in line for k in ["TRACE ep", "SONDES ep", "Epoch", "GPU", "RECORD_BEST_PSNR"]):
                    logger.info("  [Remote] %s", line.strip())
            # Parse latest probe_psnr from TRACE if present, or from stats history
            m_psnr = re.search(r"probe_psnr=([\d.]+)dB", health)
            if m_psnr:
                logger.info("  🏆 [PSNR Summary] Record: %s | Latest Probe: %s dB", best_psnr, m_psnr.group(1))
            elif STATS_HISTORY.exists():
                try:
                    for l in reversed(STATS_HISTORY.read_text().splitlines()):
                        if l.strip():
                            r = json.loads(l)
                            if r.get("probe_psnr"):
                                logger.info("  🏆 [PSNR Summary] Record: %s | Latest Probe: %.2f dB (Ep %d)",
                                            best_psnr, r["probe_psnr"], r["epoch"])
                                break
                except Exception:
                    pass
            # Run adaptive controller
            self.adapt_vae_coefficient(health)
        self.check_local_vhdl()
        logger.info("--- Inspection Finished ---")


def main():
    parser = argparse.ArgumentParser(description="Vast.ai Autonomous Training & VHDL Manager")
    parser.add_argument("--host", default=DEFAULT_SSH_HOST, help="SSH Host")
    parser.add_argument("--port", type=int, default=DEFAULT_SSH_PORT, help="SSH Port")
    parser.add_argument("--user", default=DEFAULT_SSH_USER, help="SSH User")
    parser.add_argument("--interval", type=int, default=600, help="Check interval in seconds (default: 600s)")
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    parser.add_argument("--report-only", action="store_true", help="Only rebuild the convergence report from the local log base (no SSH)")
    args = parser.parse_args()

    manager = VastTrainingManager(host=args.host, port=args.port, user=args.user)

    if args.report_only:
        manager.generate_report()
        return

    if args.once:
        manager.run_iteration()
        return

    logger.info("Starting autonomous manager daemon (interval = %d seconds)...", args.interval)
    while True:
        try:
            manager.run_iteration()
        except KeyboardInterrupt:
            logger.info("Manager stopped by user.")
            break
        except Exception as e:
            logger.error("Unexpected error in manager loop: %s", e)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
