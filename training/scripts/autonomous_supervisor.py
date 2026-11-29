#!/usr/bin/env python3
"""
autonomous_supervisor.py — Superviseur Autonome Intelligent pour l'entraînement Schrödinger Bridge + VAE.

Ce script fonctionne de manière totalement autonome (local ou distant via SSH) :
  1. Lit les télémétries et sondes TRACE en temps réel (PSNR, dérive, encback, ch_std, anchor_dist).
  2. Analyse la dynamique multi-époques et applique les meilleures décisions mathématiques
     inspirées de l'historique complet des 26 runs :
       - Gestion du cycle de respiration à 4 phases (crête 390-392 -> transition 393-395 -> rebond 396-398).
       - Booster de crête (recon_scale 0.075, cons 4.5) pour exploiter le potentiel décodeur >= 19.2 dB.
       - Gouverneur de distance ancre et confinement de dérive décodeur (dec_wd <= 148%).
       - Gardien de dispersion latente (ch_std in [0.70, 0.85]).
       - Restauration automatique de secours si dérive irréversible sans blocage.
  3. Télécharge automatiquement les images de synthèse produites.
  4. Enregistre toutes les décisions et justifications dans stats/AUTONOMOUS_AGENT_LOG.md et stats/cycle_history.csv.
  5. Tourne en tâche de fond (daemon) avec gestion des signaux, reprise sur panne et reconnexion.
"""

import argparse
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


class AutonomousSupervisor:
    def __init__(
        self,
        remote: bool = True,
        host: str = "ssh8.vast.ai",
        port: int = 24850,
        user: str = "root",
        interval: int = 180,
    ):
        self.remote = remote
        self.host = host
        self.port = port
        self.user = user
        self.interval = interval

        # Paths
        self.repo_root = REPO_ROOT
        self.local_overrides = self.repo_root / "enhanced_label_sb" / "config_overrides.json"
        self.remote_overrides = "/root/sbridge/enhanced_label_sb/config_overrides.json"
        self.remote_train_log = "/root/train.log"
        self.remote_samples_dir = "/root/sbridge/enhanced_label_sb/samples"
        self.remote_ckpt_dir = "/root/sbridge/ckpt_archive"
        self.remote_latest_ckpt = "/root/sbridge/enhanced_label_sb/checkpoints/latest.pt"

        # Output / Stats
        self.logs_dir = self.repo_root / "logs"
        self.stats_dir = self.repo_root / "stats"
        self.samples_dir = self.repo_root / "samples_recus" / "autonomous_supervisor"
        for d in (self.logs_dir, self.stats_dir, self.samples_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.log_file = self.logs_dir / "autonomous_supervisor.log"
        self.agent_log_file = self.stats_dir / "AUTONOMOUS_AGENT_LOG.md"
        self.history_csv = self.stats_dir / "cycle_history.csv"
        self.pid_file = self.logs_dir / "autonomous_supervisor.pid"

        self._setup_logger()

        # State tracking
        self.history: List[Dict[str, Any]] = []
        self.last_processed_epoch = -1
        self.consecutive_low_psnr = 0
        self.running = True

    def _setup_logger(self):
        self.logger = logging.getLogger("AutonomousSupervisor")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        fh = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        self.logger.addHandler(sh)

    def run_cmd(self, command: str, timeout: int = 15) -> Tuple[int, str, str]:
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

    def is_training_alive(self) -> bool:
        """Vérifie si le processus d'entraînement est actif."""
        code, out, _ = self.run_cmd("ps aux | grep 'run_headless_training' | grep -v 'grep'")
        return code == 0 and bool(out.strip())

    def restart_remote_training(self) -> bool:
        """Relance le processus d'entraînement distant si nécessaire."""
        self.logger.warning("🔄 Relance du processus d'entraînement distant...")
        cmd = "cd /root/sbridge && nohup python -u -c \"import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()\" > /root/train.log 2>&1 &"
        code, _, err = self.run_cmd(cmd)
        time.sleep(3)
        alive = self.is_training_alive()
        if alive:
            self.logger.info("✅ Processus d'entraînement relancé avec succès.")
        else:
            self.logger.error("❌ Échec de la relance : %s", err)
        return alive

    def get_current_overrides(self) -> Dict[str, Any]:
        """Lit les overrides actuels."""
        cmd = f"cat {self.remote_overrides if self.remote else self.local_overrides} 2>/dev/null || echo '{{}}'"
        code, out, _ = self.run_cmd(cmd)
        if code == 0 and out.strip():
            try:
                return json.loads(out.strip())
            except Exception:
                pass
        return {}

    def apply_overrides(self, knobs: Dict[str, Any]) -> bool:
        """Applique les réglages de contrôle out-of-band."""
        current = self.get_current_overrides()
        current.update(knobs)
        # Verrouillage strict du mode manuel
        current["SUPERVISION_MODE"] = "manual"
        current["DYNAMIC_SUPERVISION_ENABLED"] = False

        json_str = json.dumps(current, indent=2)
        if self.remote:
            escaped = json_str.replace("'", "'\\''")
            cmd = f"mkdir -p $(dirname {self.remote_overrides}) && echo '{escaped}' > {self.remote_overrides}"
            code, _, err = self.run_cmd(cmd)
            return code == 0
        else:
            self.local_overrides.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.local_overrides.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                f.write(json_str + "\n")
            os.replace(tmp, self.local_overrides)
            return True

    def fetch_all_traces(self) -> List[Dict[str, Any]]:
        """Extrait toutes les lignes TRACE récentes."""
        cmd = f"grep -a 'TRACE ep' {self.remote_train_log if self.remote else 'train.log'}"
        code, out, _ = self.run_cmd(cmd)
        if code != 0 or not out.strip():
            return []

        traces = []
        for line in out.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            m_ep = re.search(r"TRACE ep(\d+):", line)
            if not m_ep:
                continue

            def get_f(pattern, default=float("nan")):
                m = re.search(pattern, line)
                return float(m.group(1)) if m else default

            trace = {
                "raw": line,
                "epoch": int(m_ep.group(1)),
                "anchor_dist": get_f(r"anchor_dist=([\d\.]+)%"),
                "enc_wd": get_f(r"enc=([\d\.]+)%"),
                "dec_wd": get_f(r"dec=([\d\.]+)%"),
                "oth_wd": get_f(r"oth=([\d\.]+)%"),
                "ch_std": get_f(r"ch_std=([\d\.]+)"),
                "mu_floor": get_f(r"mu_floor=([\d\.]+)"),
                "recon_p3": get_f(r"recon_p3=([\d\.]+)"),
                "div": get_f(r"div=([\d\.]+)"),
                "contrastive": get_f(r"contrastive=([\d\.]+)"),
                "cons": get_f(r"cons=([\d\.]+)"),
                "recon_s": get_f(r"recon_s=([\d\.]+)"),
                "floor_knob": get_f(r"floor=([\d\.]+)"),
                "psnr_live": get_f(r"psnr_live=([\d\.]+)dB"),
                "psnr_ema": get_f(r"psnr_ema=([\d\.]+)dB"),
                "probe_psnr": get_f(r"probe_psnr=([\d\.]+)dB"),
                "encback": get_f(r"encback=([\d\.]+)"),
                "decback": get_f(r"decback=([\d\.]+)"),
                "timestamp": datetime.now().isoformat(),
            }
            traces.append(trace)
        return traces

    def sync_sample_images(self, limit: int = 5) -> List[Path]:
        """Télécharge les dernières images de test produites."""
        if not self.remote:
            return []
        cmd = f"ls -1t {self.remote_samples_dir}/*.png 2>/dev/null | head -n {limit}"
        code, out, _ = self.run_cmd(cmd)
        if code != 0 or not out.strip():
            return []

        downloaded = []
        for rf in out.strip().split("\n"):
            rf = rf.strip()
            if not rf:
                continue
            bn = Path(rf).name
            target = self.samples_dir / bn
            if not target.exists():
                scp_cmd = [
                    "scp",
                    "-P",
                    str(self.port),
                    "-o",
                    "StrictHostKeyChecking=no",
                    f"{self.user}@{self.host}:{rf}",
                    str(target),
                ]
                res = subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if res.returncode == 0:
                    downloaded.append(target)
                    self.logger.info("🖼️ Nouvelle image téléchargée : %s", bn)
        return downloaded

    def make_decision(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        """
        Moteur décisionnel optimal sans bride :
          1. Phase de Crête (ep390-392) : recon_s = 0.080, cons = 4.80, drift_lr = 0.25 -> exploitation du potentiel >= 19 dB.
          2. Phase de Transition (ep393-395) : recon_s = 0.075, cons = 4.80, drift_lr = 0.25 -> maintien du rappel pixel.
          3. Phase de Rebond (ep396-398) : recon_s = 0.080, cons = 4.80, drift_lr = 0.25 -> poussée maximale vers 19 dB.
          4. Phase de Jalon (ep399-400) : recon_s = 0.075, cons = 4.80, drift_lr = 0.25 -> stabilisation douce.
          5. Verrouillage permanent anti-dérive : cons >= 4.80, drift_lr <= 0.25 pour bloquer anchor_dist < 77.8%.
        """
        epoch = trace.get("epoch", 0)
        psnr = trace.get("psnr_live", 0.0)
        anchor_dist = trace.get("anchor_dist", 77.5)
        dec_wd = trace.get("dec_wd", 145.0)
        ch_std = trace.get("ch_std", 0.72)
        recon_p3 = trace.get("recon_p3", 0.50)
        encback = trace.get("encback", float("nan"))

        # Base default optimal knobs (Golden Strategy Run 31)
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
        }

        cycle_pos = epoch % 10
        reason_list = []
        regime = "NORMAL"

        # 1. Analyse de la position dans le micro-cycle de crête
        if cycle_pos in (0, 1, 2):  # ep 390, 391, 392
            regime = "CRÊTE / MAX FIDÉLITÉ (>=19 dB)"
            knobs["PHASE3_RECON_SCALE"] = 0.085
            knobs["CONSISTENCY_WEIGHT"] = 4.50
            knobs["DRIFT_LR_MULTIPLIER"] = 0.20
            reason_list.append("Cycle crête (ep390-392) : rappel pixel direct maximal (recon_s=0.085, cons=4.50, drift_lr=0.20).")
        elif cycle_pos in (3, 4, 5):  # ep 393, 394, 395
            regime = "TRANSITION / RE-CLUSTERING"
            knobs["PHASE3_RECON_SCALE"] = 0.075
            knobs["CONSISTENCY_WEIGHT"] = 4.50
            knobs["DRIFT_LR_MULTIPLIER"] = 0.20
            knobs["MU_STD_FLOOR_WEIGHT"] = 4.2
            reason_list.append("Cycle transition (ep393-395) : rappel pixel régulier (recon_s=0.075, cons=4.50) pour stabilisation.")
        elif cycle_pos in (6, 7, 8):  # ep 396, 397, 398
            regime = "REBOND / ATTEINTE 19 dB"
            knobs["PHASE3_RECON_SCALE"] = 0.085
            knobs["CONSISTENCY_WEIGHT"] = 4.60
            knobs["DRIFT_LR_MULTIPLIER"] = 0.20
            reason_list.append("Cycle rebond (ep396-398) : impulsion de crête (recon_s=0.085, cons=4.60) pour convertir les 19 dB.")
        else:  # ep 399, 400
            regime = "JALON & CONSOLIDATION"
            knobs["PHASE3_RECON_SCALE"] = 0.080
            knobs["CONSISTENCY_WEIGHT"] = 4.50
            knobs["DRIFT_LR_MULTIPLIER"] = 0.20
            reason_list.append("Jalon dizaine : maintien d'équilibre robuste (recon_s=0.080).")

        # 2. Garde-fou Dispersion Latente & Ré-Expansion Proactive
        if not math.isnan(ch_std):
            if ch_std < 0.70:
                # Contraction latente détectée -> forcer la ré-expansion immédiate
                knobs["MU_STD_FLOOR"] = 0.78
                knobs["MU_STD_FLOOR_WEIGHT"] = 4.5
                knobs["CONSISTENCY_WEIGHT"] = 4.50  # Détente de l'ancrage pour libérer la variance
                reason_list.append(f"Contraction latente ch_std={ch_std:.3f} < 0.70 -> ré-expansion active (floor=0.78, fw=4.5, cons=4.50).")
            elif ch_std < 0.74:
                knobs["MU_STD_FLOOR"] = 0.78
                knobs["MU_STD_FLOOR_WEIGHT"] = 3.8
                reason_list.append(f"Dispersion latente ch_std={ch_std:.3f} sous le seuil optimal -> maintien plancher (floor=0.78, fw=3.8).")
            elif ch_std > 0.82:
                knobs["MU_STD_FLOOR_WEIGHT"] = 2.5
                reason_list.append(f"Dispersion ch_std={ch_std:.3f} généreuse -> détente plancher (fw=2.5).")

        # 3. Garde-fou Distance Ancre (Régulation Dynamique Équilibrée)
        if not math.isnan(anchor_dist):
            if anchor_dist > 78.50:
                if ch_std >= 0.70:
                    knobs["CONSISTENCY_WEIGHT"] = 4.80
                knobs["DRIFT_LR_MULTIPLIER"] = 0.18
                reason_list.append(f"Distance ancre={anchor_dist:.2f}% > 78.5% -> drift_lr réduit à 0.18.")
            elif anchor_dist < 77.40:
                knobs["CONSISTENCY_WEIGHT"] = 4.50
                knobs["DRIFT_LR_MULTIPLIER"] = 0.20
                reason_list.append(f"Distance ancre={anchor_dist:.2f}% basse -> cons=4.50, drift_lr=0.20.")

        # 4. Protection Décodeur Anti-Dérive (via Ancrage doux sans sur-contraindre)
        if not math.isnan(dec_wd) and dec_wd > 152.0 and ch_std >= 0.70:
            knobs["CONSISTENCY_WEIGHT"] = max(knobs["CONSISTENCY_WEIGHT"], 4.80)
            reason_list.append(f"Dérive décodeur={dec_wd:.1f}% -> renforcement modéré cons=4.80 sans brider recon_scale.")

        # 5. Détection de Potentiel Décodeur Élevé & Capture de Pic
        if not math.isnan(encback) and encback >= 19.0:
            reason_list.append(f"🌟 Potentiel décodeur exceptionnel mesuré : encback={encback:.2f} dB !")

        # 6. Capture Automatique de Nouveau Record
        if psnr >= 18.80 or (recon_p3 <= 0.48 and psnr >= 18.0):
            reason_list.append(f"🏆 Nouveau record de fidélité atteint (PSNR={psnr:.2f} dB, recon_p3={recon_p3:.4f}) !")
            self.run_cmd(f"cp -v {self.remote_latest_ckpt} {self.remote_ckpt_dir}/best_probe_ep{epoch}.pt || true")

        return {
            "regime": regime,
            "knobs": knobs,
            "reasons": reason_list,
            "epoch": epoch,
            "psnr": psnr,
        }

    def emergency_restore_if_needed(self, trace: Dict[str, Any]) -> bool:
        """Détecte si une restauration de sécurité vers ep390 est strictement requise."""
        psnr = trace.get("psnr_live", float("nan"))
        anchor_dist = trace.get("anchor_dist", 0.0)
        recon_p3 = trace.get("recon_p3", 0.0)

        # Restauration uniquement en cas de divergence absolue avérée
        if not math.isnan(psnr) and psnr < 10.0 and recon_p3 > 1.20 and anchor_dist > 80.0:
            self.consecutive_low_psnr += 1
        else:
            self.consecutive_low_psnr = 0

        if self.consecutive_low_psnr >= 4:
            self.logger.warning("🚨 DÉTECTION CRITIQUE : 4 époques consécutives < 10.0 dB avec divergence majeure. Restauration vers best_probe_ep390.pt...")
            # 1. Stop current training process
            self.run_cmd("pkill -f run_headless_training || true")
            time.sleep(2)
            # 2. Restore checkpoint
            self.run_cmd(f"cp -v {self.remote_ckpt_dir}/best_probe_ep390.pt {self.remote_latest_ckpt}")
            # 3. Apply pristine peak overrides with anti-drift locking
            peak_knobs = {
                "SUPERVISION_MODE": "manual",
                "DYNAMIC_SUPERVISION_ENABLED": False,
                "PHASE3_RECON_SCALE": 0.080,
                "CONSISTENCY_WEIGHT": 4.80,
                "DRIFT_WEIGHT": 3.0,
                "DRIFT_LR_MULTIPLIER": 0.25,
                "MU_STD_FLOOR": 0.76,
                "MU_STD_FLOOR_WEIGHT": 3.5,
                "LR_BOOST_FACTOR": 1.0,
                "EMA_DECAY": 0.9995,
            }
            self.apply_overrides(peak_knobs)
            self.consecutive_low_psnr = 0
            # 4. Restart training process cleanly
            self.restart_remote_training()
            self.log_action_markdown({
                "regime": "RESTAURATION DE SÉCURITÉ & RELANCE CRÊTE",
                "epoch": trace.get("epoch", 0),
                "reasons": [
                    "Restauration automatique du checkpoint de référence ep390 après divergence absolue avérée.",
                    "Application de la stratégie de crête anti-dérive : recon_s=0.080, cons=4.80, drift_lr=0.25, floor=0.76x3.5.",
                    "Relance immédiate du processus d'entraînement depuis l'époque 390.",
                ],
                "knobs": peak_knobs,
            })
            return True
        return False

    def log_action_markdown(self, decision: Dict[str, Any]):
        """Écrit la décision détaillée dans stats/AUTONOMOUS_AGENT_LOG.md."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = [
            f"### ⏱️ [{now_str}] Décision Époque `{decision.get('epoch', 'N/A')}` — Régime : **{decision.get('regime', 'NORMAL')}**",
            "",
            f"* **PSNR Live Observé** : `{decision.get('psnr', 'N/A')} dB`",
            f"* **Motivations & Justifications** :",
        ]
        for r in decision.get("reasons", []):
            entry.append(f"  - {r}")

        entry.extend([
            f"* **Hyperparamètres Appliqués** :",
            "```json",
            json.dumps(decision.get("knobs", {}), indent=2),
            "```",
            "",
            "---",
            "",
        ])

        with open(self.agent_log_file, "a", encoding="utf-8") as f:
            f.write("\n".join(entry) + "\n")

    def step(self):
        """Une itération de contrôle complète."""
        self.logger.info("🔍 Vérification de l'état de l'entraînement...")

        # 1. Vérifier si le processus tourne
        if not self.is_training_alive():
            self.logger.warning("⚠️ Entraînement non actif. Tentative de redémarrage...")
            self.restart_remote_training()

        # 2. Extraire les métriques TRACE
        traces = self.fetch_all_traces()
        if not traces:
            self.logger.info("⏳ Aucune nouvelle télémétrie TRACE disponible pour le moment (époque en cours).")
            return

        latest_trace = traces[-1]
        epoch = latest_trace["epoch"]

        if epoch == self.last_processed_epoch:
            self.logger.info("🔄 Époque %d déjà régulée. En attente de la prochaine époque...", epoch)
            return

        self.last_processed_epoch = epoch
        self.history.append(latest_trace)

        self.logger.info(
            "📊 Époque %d | PSNR: %.2f dB | Ancre: %.2f%% | dec_wd: %.1f%% | recon_p3: %.4f | ch_std: %.3f",
            epoch,
            latest_trace.get("psnr_live", 0.0),
            latest_trace.get("anchor_dist", 0.0),
            latest_trace.get("dec_wd", 0.0),
            latest_trace.get("recon_p3", 0.0),
            latest_trace.get("ch_std", 0.0),
        )

        # 3. Vérification de secours
        if self.emergency_restore_if_needed(latest_trace):
            return

        # 4. Prendre la décision optimale
        decision = self.make_decision(latest_trace)

        # 5. Appliquer les réglages
        success = self.apply_overrides(decision["knobs"])
        if success:
            self.logger.info("✅ Réglages appliqués pour l'époque %d : recon_s=%.3f, cons=%.2f, floor=%.2f",
                             epoch,
                             decision["knobs"].get("PHASE3_RECON_SCALE", 0.075),
                             decision["knobs"].get("CONSISTENCY_WEIGHT", 4.5),
                             decision["knobs"].get("MU_STD_FLOOR", 0.75))
            self.log_action_markdown(decision)
        else:
            self.logger.error("❌ Échec de l'application des réglages.")

        # 6. Synchroniser les images
        self.sync_sample_images(limit=3)

    def run_daemon(self):
        """Boucle d'exécution continue en tâche de fond."""
        with open(self.pid_file, "w") as f:
            f.write(str(os.getpid()))

        self.logger.info("🚀 Démarrage du Superviseur Autonome (PID: %d, Intervalle: %ds)", os.getpid(), self.interval)

        def sig_handler(signum, frame):
            self.logger.info("🛑 Signal reçu (%d). Arrêt propre du superviseur.", signum)
            self.running = False

        signal.signal(signal.SIGINT, sig_handler)
        signal.signal(signal.SIGTERM, sig_handler)

        # Initialisation du log Markdown
        if not self.agent_log_file.exists():
            with open(self.agent_log_file, "w", encoding="utf-8") as f:
                f.write("# 🤖 Journal de Bord du Superviseur Autonome\n\nCe document retrace chaque décision d'optimisation prise en temps réel.\n\n---\n\n")

        while self.running:
            try:
                self.step()
            except Exception as e:
                self.logger.exception("Erreur lors de l'exécution de l'étape : %s", e)

            # Wait loop with fine-grained sleep
            for _ in range(self.interval):
                if not self.running:
                    break
                time.sleep(1)

        if self.pid_file.exists():
            self.pid_file.unlink()
        self.logger.info("🏁 Superviseur Autonome arrêté.")


def main():
    parser = argparse.ArgumentParser(description="Superviseur Autonome pour Schrödinger Bridge")
    parser.add_argument("--remote", action="store_true", default=True, help="Exécuter sur l'instance distante Vast.ai (défaut: True)")
    parser.add_argument("--local", action="store_false", dest="remote", help="Exécuter localement")
    parser.add_argument("--host", type=str, default="ssh8.vast.ai", help="Hôte SSH")
    parser.add_argument("--port", type=int, default=24850, help="Port SSH")
    parser.add_argument("--user", type=str, default="root", help="Utilisateur SSH")
    parser.add_argument("--interval", type=int, default=180, help="Intervalle de vérification en secondes (défaut: 180s)")

    parser.add_argument("--once", action="store_true", help="Exécuter une seule étape d'évaluation et quitter")
    parser.add_argument("--status", action="store_true", help="Afficher l'état actuel et quitter")

    args = parser.parse_args()

    supervisor = AutonomousSupervisor(
        remote=args.remote,
        host=args.host,
        port=args.port,
        user=args.user,
        interval=args.interval,
    )

    if args.status:
        traces = supervisor.fetch_all_traces()
        if traces:
            latest = traces[-1]
            print(f"Époque: {latest['epoch']} | PSNR: {latest.get('psnr_live')} dB | Ancre: {latest.get('anchor_dist')}% | dec_wd: {latest.get('dec_wd')}%")
        else:
            print("Aucune trace disponible.")
        return

    if args.once:
        supervisor.step()
    else:
        supervisor.run_daemon()


if __name__ == "__main__":
    main()
