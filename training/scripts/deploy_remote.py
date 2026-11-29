#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import time

print("🛑 1. Neutralisation de tout processus de supervision ou d'entraînement existant...")
subprocess.run("pkill -9 -f run_headless_training || true", shell=True)
subprocess.run("pkill -9 -f autonomous_supervisor.py || true", shell=True)
subprocess.run("pkill -9 -f ratchet_scenario_runner.py || true", shell=True)
subprocess.run("pkill -9 -f vast_training_manager.py || true", shell=True)
time.sleep(2)

print("📦 2. Restauration de l'ancre dorée ep390...")
src_ckpt = "/root/sbridge/ckpt_archive/best_probe_ep390.pt"
dst_ckpt = "/root/sbridge/enhanced_label_sb/checkpoints/latest.pt"
shutil.copy(src_ckpt, dst_ckpt)
print(f"✅ Ancre restaurée : {dst_ckpt}")

print("🎛️ 3. Application des Golden Knobs (Overridables exclusifs)...")
knobs = {
    "SUPERVISION_MODE": "manual",
    "DYNAMIC_SUPERVISION_ENABLED": False,
    "PHASE3_RECON_SCALE": 0.085,
    "CONSISTENCY_WEIGHT": 4.5,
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
overrides_path = "/root/sbridge/enhanced_label_sb/config_overrides.json"
with open(overrides_path, "w") as f:
    json.dump(knobs, f, indent=2)
print(f"✅ Overrides appliqués dans {overrides_path}")

print("🚀 4. Démarrage de l'entraînement headless...")
train_cmd = (
    "cd /root/sbridge && nohup python -u -c \""
    "import sys; sys.path.insert(0,'src'); "
    "from main import run_headless_training; "
    "run_headless_training()\" > /root/train.log 2>&1 &"
)
subprocess.Popen(train_cmd, shell=True)
time.sleep(3)

print("🛡️ 5. Démarrage du Ratchet Scenario Runner...")
ratchet_cmd = (
    "nohup python3 /root/sbridge/scripts/ratchet_scenario_runner.py "
    "--local --interval 60 --cycle-length 6 --target-psnr 19.0 > /root/sbridge/logs/ratchet_scenario.log 2>&1 &"
)
subprocess.Popen(ratchet_cmd, shell=True)
time.sleep(3)

print("🔍 6. Vérification des processus actifs :")
subprocess.run("ps aux | grep -E 'python|ratchet' | grep -v grep", shell=True)
print("\n🎉 DÉPLOIEMENT DU SCÉNARIO TERMINÉ AVEC SUCCÈS !")
