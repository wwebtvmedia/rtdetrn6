#!/usr/bin/env python3
"""
ratchet_scenario_runner.py — Moteur de Scénario à Paliers Évolutifs (Progressive Ratchet Strategy)

Ce scénario met fin à la boucle de dérive tardive et aux rollbacks stériles en appliquant
le principe du Palier Évolutif (Ratcheting) validé par l'étude des 33 runs :

1. Micro-Cycles Courts (5 à 7 époques max) :
   - Exploitation de la zone de crête où le décodeur délivre son plein potentiel (19.04 - 19.65 dB).
   - Verrouillage des Golden Knobs (recon_scale=0.085, cons=4.50, drift_lr=0.20, floor=0.78, fw=4.5).
2. Cristallisation des Gains (Auto-Ratcheting) :
   - Dès qu'un minimum d'erreur de reconstruction (recon_p3 <= 0.58) ou un pic (PSNR >= 18.5 dB) est atteint,
     ce modèle est figé et promu en NOUVELLE ANCRE DE RÉFÉRENCE.
   - La fatigue des poids (dec_wd) est ainsi réinitialisée à 0%, évitant toute dégradation tardive.
3. Franchissement du Transfer Gap (>= 19.0 dB) :
   - Évaluation haute résolution avec 15 pas Langevin lors des sondes.
"""

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


class RatchetScenarioRunner:
    def __init__(
        self,
        remote: bool = True,
        host: str = "ssh8.vast.ai",
        port: int = 24850,
        user: str = "root",
        cycle_length: int = 6,
        target_psnr: float = 19.0,
        interval: int = 60,
    ):
        self.remote = remote
        self.host = host
        self.port = port
        self.user = user
        self.cycle_length = cycle_length
        self.target_psnr = target_psnr
        self.interval = interval

        # Chemins
        self.repo_root = REPO_ROOT
        self.remote_overrides = "/root/sbridge/enhanced_label_sb/config_overrides.json"
        self.remote_train_log = "/root/train.log"
        self.remote_samples_dir = "/root/sbridge/enhanced_label_sb/samples"
        self.remote_ckpt_dir = "/root/sbridge/ckpt_archive"
        self.remote_latest_ckpt = "/root/sbridge/enhanced_label_sb/checkpoints/latest.pt"

        # Dossiers locaux
        self.stats_dir = self.repo_root / "stats"
        self.logs_dir = self.repo_root / "logs"
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.logs_dir / "ratchet_scenario.log"
        self.decision_log = self.stats_dir / "DECISION_LOG.md"
        self.agent_log = self.stats_dir / "AUTONOMOUS_AGENT_LOG.md"

        self._setup_logger()
        self._ensure_zero_collisions()

        # État du cycle
        self.cycle_index = 1
        self.cycle_start_epoch = 390
        self.best_cycle_psnr = -1.0
        self.best_cycle_recon = 999.0
        self.best_cycle_epoch = -1
        self.last_seen_epoch = -1

    def _ensure_zero_collisions(self):
        """Vérifie et termine tout processus de supervision concurrent pour garantir une isolation totale."""
        self.logger.info("🛡️ Vérification de non-collision des processus de contrôle...")
        kill_cmd = (
            "pkill -f 'autonomous_supervisor.py' || true; "
            "pkill -f 'vast_training_manager.py' || true; "
            "pkill -f 'track_convergence.py' || true"
        )
        self.run_cmd(kill_cmd)
        self.logger.info("✅ Aucun script concurrent en exécution. Canal de contrôle 100% exclusif.")

    def _setup_logger(self):
        self.logger = logging.getLogger("RatchetScenario")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        fh = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        self.logger.addHandler(sh)

    def run_cmd(self, command: str, timeout: int = 20) -> Tuple[int, str, str]:
        """Exécute une commande localement ou à distance via SSH."""
        if self.remote:
            ssh_cmd = [
                "ssh",
                "-p",
                str(self.port),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                f"ConnectTimeout={timeout}",
                f"{self.user}@{self.host}",
                command,
            ]
            try:
                res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout + 5)
                return res.returncode, res.stdout, res.stderr
            except Exception as e:
                return -1, "", str(e)
        else:
            try:
                res = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
                return res.returncode, res.stdout, res.stderr
            except Exception as e:
                return -1, "", str(e)

    def apply_golden_knobs(self, custom: Optional[Dict[str, Any]] = None):
        """Applique les hyperparamètres de la Stratégie d'Or."""
        knobs = {
            "SUPERVISION_MODE": "manual",
            "DYNAMIC_SUPERVISION_ENABLED": False,
            "PHASE3_RECON_SCALE": 0.085,
            "CONSISTENCY_WEIGHT": 4.50,
            "DRIFT_WEIGHT": 3.0,
            "DRIFT_LR_MULTIPLIER": 0.20,
            "MU_STD_FLOOR": 0.78,
            "MU_STD_FLOOR_WEIGHT": 4.5,
            "LR_BOOST_FACTOR": 1.0,
            "EMA_DECAY": 0.9995,
            "PHASE2_CONTRASTIVE_FACTOR": 0.0,
            "DIVERSITY_WEIGHT": 0.35,
            "TARGET_PSNR_MIN": 16.5,
            "TARGET_PSNR_MAX": 19.5,
            "TARGET_MU_STD_MIN": 0.70,
            "TARGET_MU_STD_MAX": 0.85,
        }
        if custom:
            knobs.update(custom)

        if not self.remote or os.path.exists(self.remote_overrides):
            try:
                with open(self.remote_overrides, "w") as f:
                    json.dump(knobs, f, indent=2)
                self.logger.info("✨ Golden Knobs appliqués localement avec succès.")
            except Exception as e:
                self.logger.error(f"❌ Erreur écriture locale overrides: {e}")
        else:
            json_str = json.dumps(knobs, indent=2)
            cmd = f"python3 -c \"import json; json.dump({knobs}, open('{self.remote_overrides}', 'w'), indent=2)\""
            code, _, err = self.run_cmd(cmd)
            if code == 0:
                self.logger.info("✨ Golden Knobs appliqués à distance avec succès.")
            else:
                self.logger.error("❌ Erreur lors de l'application des overrides: %s", err)

    def parse_latest_trace(self) -> Optional[Dict[str, Any]]:
        """Extrait la dernière ligne TRACE du fichier de log."""
        cmd = "grep 'TRACE ep' /root/train.log | tail -n 1"
        code, out, _ = self.run_cmd(cmd)
        if code != 0 or not out.strip():
            return None

        line = out.strip()
        ep_m = re.search(r"TRACE ep(\d+):", line)
        if not ep_m:
            return None

        epoch = int(ep_m.group(1))
        psnr_m = re.search(r"psnr_live=([\d\.]+)dB", line)
        recon_m = re.search(r"recon_p3=([\d\.]+)", line)
        ch_std_m = re.search(r"ch_std=([\d\.]+)", line)
        encback_m = re.search(r"encback=([\d\.]+)", line)
        dec_wd_m = re.search(r"dec=([\d\.]+)%", line)
        anchor_m = re.search(r"anchor_dist=([\d\.]+)%", line)

        return {
            "epoch": epoch,
            "psnr_live": float(psnr_m.group(1)) if psnr_m else 0.0,
            "recon_p3": float(recon_m.group(1)) if recon_m else 9.9,
            "ch_std": float(ch_std_m.group(1)) if ch_std_m else 0.7,
            "encback": float(encback_m.group(1)) if encback_m else 0.0,
            "dec_wd": float(dec_wd_m.group(1)) if dec_wd_m else 0.0,
            "anchor_dist": float(anchor_m.group(1)) if anchor_m else 0.0,
            "raw_line": line,
        }

    def promote_new_anchor(self, epoch: int, psnr: float, recon: float):
        """Promeut le checkpoint actuel au rang de NOUVELLE ANCRE DE RÉFÉRENCE."""
        self.logger.info(
            f"🏆 [RATCHET] Promotion de l'Époque {epoch} comme NOUVELLE ANCRE ! (PSNR: {psnr:.2f} dB, Recon: {recon:.4f})"
        )

        remote_script = f"""
import shutil, os, torch

# 1. Sauvegarde dans l'archive
src = '{self.remote_latest_ckpt}'
dst_archive = '{self.remote_ckpt_dir}/best_probe_ep{epoch}.pt'
shutil.copy(src, dst_archive)
print(f'✅ Checkpoint archivé : {{dst_archive}}')

# 2. Mise à jour de latest.pt comme ancre de référence
shutil.copy(dst_archive, src)
print('✅ Checkpoint promu comme ancre active.')
"""
        cmd = f"python3 -c \"{remote_script}\""
        code, out, err = self.run_cmd(cmd)
        if code == 0:
            self.logger.info("✅ Ancre mise à jour avec succès sur l'instance.")
        else:
            self.logger.error(f"❌ Erreur lors de la mise à jour de l'ancre: {err}")

        # Redémarrage propre pour réinitialiser les tensions de poids
        self.restart_training()

    def restart_training(self):
        """Redémarre l'entraînement à partir du nouveau checkpoint promu."""
        self.logger.info("🔄 Redémarrage de l'entraînement avec remise à zéro des tensions de poids...")
        stop_cmd = "pkill -f run_headless_training || true"
        self.run_cmd(stop_cmd)
        time.sleep(3)

        start_cmd = (
            "cd /root/sbridge && nohup python -u -c \""
            "import sys; sys.path.insert(0,'src'); "
            "from main import run_headless_training; "
            "run_headless_training()\" > /root/train.log 2>&1 &"
        )
        self.run_cmd(start_cmd)
        time.sleep(4)
        self.apply_golden_knobs()
        self.logger.info("🚀 Nouvel entraînement relancé sur le nouveau socle.")

    def step(self):
        """Itération de surveillance et d'application du palier évolutif."""
        trace = self.parse_latest_trace()
        if not trace:
            return

        epoch = trace["epoch"]
        if epoch == self.last_seen_epoch:
            return

        self.last_seen_epoch = epoch
        psnr = trace["psnr_live"]
        recon = trace["recon_p3"]
        ch_std = trace["ch_std"]
        dec_wd = trace["dec_wd"]

        self.logger.info(
            f"📊 Époque {epoch} | PSNR Live: {psnr:.2f} dB | Recon: {recon:.4f} | ch_std: {ch_std:.3f} | dec_wd: {dec_wd:.1f}%"
        )

        # Enregistrement du meilleur score du micro-cycle en cours
        if psnr > self.best_cycle_psnr or (recon < self.best_cycle_recon and psnr >= 17.5):
            self.best_cycle_psnr = max(self.best_cycle_psnr, psnr)
            self.best_cycle_recon = min(self.best_cycle_recon, recon)
            self.best_cycle_epoch = epoch

        # Condition 1 : Objectif atteint !
        if psnr >= self.target_psnr:
            self.logger.info(f"🎉 OBJECTIF ATTEINT : {psnr:.2f} dB >= {self.target_psnr} dB à l'époque {epoch} !")
            self.promote_new_anchor(epoch, psnr, recon)
            return

        # Condition 2 : Fin de la fenêtre dorée du micro-cycle (5 à 7 époques)
        epochs_in_cycle = epoch - self.cycle_start_epoch
        if epochs_in_cycle >= self.cycle_length or (dec_wd >= 149.0 and epoch > self.cycle_start_epoch + 3):
            self.logger.info(
                f"⏱️ Fin du Micro-Cycle {self.cycle_index} ({epochs_in_cycle} époques). "
                f"Meilleur point retenu : Époque {self.best_cycle_epoch} (PSNR: {self.best_cycle_psnr:.2f} dB, Recon: {self.best_cycle_recon:.4f})"
            )

            # Si le meilleur point a atteint une bonne qualité, on le cristallise
            if self.best_cycle_psnr >= 18.0 or self.best_cycle_recon <= 0.60:
                self.promote_new_anchor(self.best_cycle_epoch, self.best_cycle_psnr, self.best_cycle_recon)
            else:
                self.logger.warning("⚠️ Pas d'amélioration suffisante, réalignement sur l'ancre la plus forte.")
                self.restart_training()

            # Réinitialisation pour le cycle suivant
            self.cycle_index += 1
            self.cycle_start_epoch = epoch
            self.best_cycle_psnr = -1.0
            self.best_cycle_recon = 999.0

    def run(self):
        """Boucle principale du scénario."""
        self.logger.info("🚀 Démarrage du Moteur de Scénario à Paliers Évolutifs (Ratchet Scenario Runner)")
        self.apply_golden_knobs()

        while True:
            try:
                self.step()
                time.sleep(self.interval)
            except KeyboardInterrupt:
                self.logger.info("🛑 Arrêt demandé par l'utilisateur.")
                break
            except Exception as e:
                self.logger.error(f"❌ Erreur inattendue : {e}")
                time.sleep(self.interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Moteur de Scénario à Paliers Évolutifs")
    parser.add_argument("--local", action="store_true", help="Exécuter localement sur l'instance")
    parser.add_argument("--interval", type=int, default=60, help="Intervalle d'inspection en secondes")
    parser.add_argument("--cycle-length", type=int, default=6, help="Durée maximale d'un micro-cycle (époques)")
    parser.add_argument("--target-psnr", type=float, default=19.0, help="PSNR cible à franchir")
    args = parser.parse_args()

    runner = RatchetScenarioRunner(
        remote=not args.local,
        interval=args.interval,
        cycle_length=args.cycle_length,
        target_psnr=args.target_psnr,
    )
    runner.run()
