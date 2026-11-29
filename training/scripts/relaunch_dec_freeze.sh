#!/bin/bash
# relaunch_dec_freeze.sh — active DEC_FREEZE_EPOCHS (gel absolu du décodeur
# post-restore). Le levier après l'échec des doses DEC_ANCHOR 1000/10000
# (06/10 23:30 → 07/10 02:30 : wd[dec] resté à 7-9%/ep, creux 16,88/16,22).
# Le décodeur reste EXACTEMENT à son état au restart pendant N epochs pendant
# que consistency (mu) ramène l'encodeur vers l'ancre — les deux côtés du
# mapping convergent vers le bassin ensemble.
# Lancement: bash scripts/relaunch_dec_freeze.sh   (via ssh, jamais inline)
set -eu
cd /root/sbridge
TS=$(date -u +%Y%m%d_%H%M)
cp enhanced_label_sb/checkpoints/latest.pt /root/snapshots/pre_decfreeze_${TS}.pt 2>/dev/null || true
pkill -f "run_headles[s]" 2>/dev/null || true
sleep 5
mv /root/train.log /root/train.log.pre_decfreeze_${TS} 2>/dev/null || true
RESTORE_DRIFT_FREEZE_EPOCHS=3 RESTORE_DRIFT_FREEZE_MULT=0.05 DEC_FREEZE_EPOCHS=5 AUTO_ANCHOR_DISABLE=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
sleep 30
echo "PROCS: $(pgrep -fc 'run_headles[s]')"
grep -a "Loaded checkpoint\|RESTORE-FREEZE\|DEC-FREEZE\|config_overrides applied" /root/train.log | head -5 | cut -c1-200
