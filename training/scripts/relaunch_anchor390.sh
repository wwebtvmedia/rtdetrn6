#!/bin/bash
# relaunch_anchor390.sh — relance du trainer depuis latest.pt (= ep390 complet)
# avec AUTO_ANCHOR_DISABLE=1 (l'ancre ep390 reste le bassin de la consistency)
# + freeze drift 5 epochs + le paquet overrides 6.5 (déjà en place dans
# enhanced_label_sb/config_overrides.json — LE chemin que le trainer lit).
# NOTE: ce script doit être lancé par ssh avec une commande ne contenant pas
# la chaîne du pattern pkill (sinon le shell s'auto-tue).
set -eu
cd /root/sbridge
pkill -f "run_headles[s]" 2>/dev/null || true
sleep 5
mv /root/train.log /root/train.log.pre_$(date -u +%H%M) 2>/dev/null || true
RESTORE_DRIFT_FREEZE_EPOCHS=5 RESTORE_DRIFT_FREEZE_MULT=0.05 AUTO_ANCHOR_DISABLE=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
sleep 35
echo "PROCS: $(pgrep -fc 'run_headles[s]')"
grep -a "Loaded checkpoint\|RESTORE-FREEZE\|config_overrides applied" /root/train.log | head -4 | cut -c1-220
