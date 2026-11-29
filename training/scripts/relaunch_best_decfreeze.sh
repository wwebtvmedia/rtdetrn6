#!/bin/bash
# relaunch_best_decfreeze.sh — LA FUSION COMPLÈTE : restore du best (18.04)
# + DEC_FREEZE 5ep (le décodeur gelé pendant que consistency ramène l'enc)
# + la recette Décision 9 déjà en place dans les overrides (recon_s 0.080,
# cons 4.80, drift_lr 0.25, floor 0.76x3.5) + AUTO_ANCHOR_DISABLE.
# Le restore du gardien fait la même chose mais attend <12.5 ; ce script
# permet de repartir du haut sans descendre au pincement.
# Lancement: bash scripts/relaunch_best_decfreeze.sh   (via ssh, jamais inline)
set -eu
cd /root/sbridge
TS=$(date -u +%Y%m%d_%H%M)
cp enhanced_label_sb/checkpoints/latest.pt /root/snapshots/pre_bestdecfreeze_${TS}.pt 2>/dev/null || true
pkill -f "run_headles[s]" 2>/dev/null || true
sleep 5
cp watch/best.pt enhanced_label_sb/checkpoints/latest.pt
mv /root/train.log /root/train.log.pre_bestdecfreeze_${TS} 2>/dev/null || true
RESTORE_DRIFT_FREEZE_EPOCHS=5 RESTORE_DRIFT_FREEZE_MULT=0.05 DEC_FREEZE_EPOCHS=5 AUTO_ANCHOR_DISABLE=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
sleep 30
echo "PROCS: $(pgrep -fc 'run_headles[s]')"
grep -a "Loaded checkpoint\|RESTORE-FREEZE\|DEC-FREEZE\|config_overrides applied" /root/train.log | head -5 | cut -c1-180
