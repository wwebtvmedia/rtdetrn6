#!/usr/bin/env python3
"""
base_scenario.py — Base class for local & remote training scenario runners.
"""

import json
import logging
import math
import os
import re
import subprocess
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


class BaseScenario(ABC):
    """
    Base abstraction for a training scenario.
    Handles metrics extraction, remote/local overrides injection,
    dynamic image synchronization, and progress logging.
    """

    def __init__(
        self,
        name: str,
        description: str,
        remote: bool = True,
        host: str = "ssh8.vast.ai",
        port: int = 24850,
        user: str = "root",
        log_file: Optional[Path] = None,
        image_sync_dir: Optional[Path] = None,
    ):
        self.name = name
        self.description = description
        self.remote = remote
        self.host = host
        self.port = port
        self.user = user

        # Paths
        self.repo_root = REPO_ROOT
        self.local_overrides = self.repo_root / "enhanced_label_sb" / "config_overrides.json"
        self.remote_overrides = "/root/sbridge/enhanced_label_sb/config_overrides.json"
        self.remote_train_log = "/root/train.log"
        self.remote_samples_dir = "/root/sbridge/enhanced_label_sb/samples"

        # Logging
        self.logs_dir = self.repo_root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = log_file or (self.logs_dir / f"scenario_{self.name}.log")
        self.report_file = self.repo_root / "stats" / f"scenario_{self.name}_report.md"
        self.report_file.parent.mkdir(parents=True, exist_ok=True)

        # Image sync directory
        self.image_sync_dir = image_sync_dir or (self.repo_root / "samples_recus" / f"scenario_{self.name}")
        self.image_sync_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logger()

    def _setup_logger(self):
        self.logger = logging.getLogger(f"Scenario.{self.name}")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        # File Handler
        fh = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        # Stream Handler
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

    def run_cmd(self, command: str) -> Tuple[int, str, str]:
        """Runs a bash command locally or remotely via SSH."""
        if self.remote:
            ssh_cmd = [
                "ssh",
                "-p",
                str(self.port),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ConnectTimeout=10",
                f"{self.user}@{self.host}",
                command,
            ]
            res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return res.returncode, res.stdout, res.stderr
        else:
            res = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return res.returncode, res.stdout, res.stderr

    def get_current_knobs(self) -> Dict[str, Any]:
        """Reads current config_overrides.json from target."""
        if self.remote:
            code, out, _ = self.run_cmd(f"cat {self.remote_overrides} 2>/dev/null || echo '{{}}'")
            if code == 0 and out.strip():
                try:
                    return json.loads(out.strip())
                except Exception:
                    pass
            return {}
        else:
            if self.local_overrides.exists():
                try:
                    with open(self.local_overrides) as f:
                        return json.load(f)
                except Exception:
                    pass
            return {}

    def apply_knobs(self, updates: Dict[str, Any]) -> bool:
        """Applies knob updates to config_overrides.json (forces manual supervision mode)."""
        current = self.get_current_knobs()
        current.update(updates)
        # Ensure manual mode to avoid internal training.py auto-overwriting
        current["SUPERVISION_MODE"] = "manual"
        current["DYNAMIC_SUPERVISION_ENABLED"] = False

        json_str = json.dumps(current, indent=2)
        if self.remote:
            escaped = json_str.replace("'", "'\\''")
            cmd = f"mkdir -p $(dirname {self.remote_overrides}) && echo '{escaped}' > {self.remote_overrides}"
            code, _, err = self.run_cmd(cmd)
            if code != 0:
                self.logger.error("Failed to apply remote overrides: %s", err)
                return False
            self.logger.info("Applied %d overrides to remote config_overrides.json", len(updates))
            return True
        else:
            self.local_overrides.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.local_overrides.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                f.write(json_str + "\n")
            os.replace(tmp, self.local_overrides)
            self.logger.info("Applied %d overrides to local config_overrides.json", len(updates))
            return True

    def fetch_latest_trace(self) -> Optional[Dict[str, Any]]:
        """Parses the latest TRACE line from train.log."""
        cmd = f"grep -a 'TRACE ep' {self.remote_train_log if self.remote else 'train.log'} | tail -n 1"
        code, out, _ = self.run_cmd(cmd)
        if code != 0 or not out.strip():
            return None

        line = out.strip()
        m_ep = re.search(r"TRACE ep(\d+):", line)
        if not m_ep:
            return None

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
            "psnr_live": get_f(r"psnr_live=([\d\.]+)dB"),
            "psnr_ema": get_f(r"psnr_ema=([\d\.]+)dB"),
            "probe_psnr": get_f(r"probe_psnr=([\d\.]+)dB"),
            "timestamp": datetime.now().isoformat(),
        }
        return trace

    def sync_images(self, limit: int = 5) -> List[Path]:
        """Synchronizes recent generated PNG samples to local directory."""
        if not self.remote:
            return []

        # Find recent PNGs on remote
        cmd = f"ls -1t {self.remote_samples_dir}/*.png 2>/dev/null | head -n {limit}"
        code, out, _ = self.run_cmd(cmd)
        if code != 0 or not out.strip():
            return []

        files = [f.strip() for f in out.strip().split("\n") if f.strip()]
        downloaded = []
        for rf in files:
            bn = Path(rf).name
            target = self.image_sync_dir / bn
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
                    self.logger.info("🖼️ Synced new sample image: %s", bn)

        return downloaded

    def generate_verification_report(self, history: List[Dict[str, Any]], assessment: Dict[str, Any]) -> None:
        """Writes a detailed status and verification report in Markdown."""
        lines = [
            f"# 📋 Rapport d'Évaluation du Scénario : `{self.name}`",
            "",
            f"> **Date** : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
            f"> **Description** : {self.description}  ",
            f"> **Mode d'Exécution** : {'Remote (SSH ' + self.host + ':' + str(self.port) + ')' if self.remote else 'Local'}  ",
            f"> **Statut Global de Santé** : **{assessment.get('health_status', 'UNKNOWN')}**",
            "",
            "---",
            "",
            "## 1. 📊 Dernier État & Métriques Clés",
            "",
        ]

        if history:
            latest = history[-1]
            lines.extend(
                [
                    f"* **Dernière Époque Observée** : `ep{latest.get('epoch', 'N/A')}`",
                    f"* **PSNR Live** : `{latest.get('psnr_live', 'N/A')} dB` (EMA : `{latest.get('psnr_ema', 'N/A')} dB`)",
                    f"* **Dérive Décodeur (`dec_wd`)** : `{latest.get('dec_wd', 'N/A')}%` *(Seuil critique: 148%)*",
                    f"* **Dispersion Latente (`ch_std`)** : `{latest.get('ch_std', 'N/A')}` *(Cible: 0.70 - 0.85)*",
                    f"* **Distance Ancre** : `{latest.get('anchor_dist', 'N/A')}%`",
                    f"* **Perte Reconstruction P3** : `{latest.get('recon_p3', 'N/A')}`",
                    "",
                ]
            )

        lines.extend(
            [
                "## 2. 🩺 Diagnostic & Actions Prises",
                "",
                f"* **Régime Actif** : `{assessment.get('regime', 'N/A')}`",
                f"* **Analyse** : {assessment.get('message', 'N/A')}",
                "",
                "### Boutons de Contrôle Appliqués :",
                "```json",
                json.dumps(assessment.get("knobs_applied", {}), indent=2),
                "```",
                "",
                "---",
                "",
                "## 3. 📈 Historique Récent des 10 Dernières Époques",
                "",
                "| Époque | PSNR Live | PSNR EMA | Dérive Décodeur | Dispersion $\\mu$ | Recon P3 | Ancre |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

        for rec in history[-10:]:
            lines.append(
                f"| ep{rec.get('epoch', '')} | {rec.get('psnr_live', '')} dB | {rec.get('psnr_ema', '')} dB | "
                f"{rec.get('dec_wd', '')}% | {rec.get('ch_std', '')} | {rec.get('recon_p3', '')} | {rec.get('anchor_dist', '')}% |"
            )

        lines.append("")
        with open(self.report_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @abstractmethod
    def evaluate_and_step(self) -> Dict[str, Any]:
        """
        Core logic of the scenario.
        Inspects metrics, computes next knob values, applies them, and returns assessment.
        """
        pass
