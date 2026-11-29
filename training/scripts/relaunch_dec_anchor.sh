#!/bin/bash
# relaunch_dec_anchor.sh — active DEC_ANCHOR_WEIGHT au prochain creux de cycle.
# Le patch DEC-ANCHOR (4b22228) est déjà dans le code déployé ; le trainer
# actuel (relancé 22:21) a l'ancien code en mémoire. Ce restart l'active :
#   - DEC_ANCHOR_WEIGHT=1000 (dose initiale, décrite dans DECISION_LOG J7 ;
#     ajuster par le dec_wd/ep observé : >2%/ep -> x10, PSNR chute -> /10)
#   - reprend depuis latest.pt (le trainer sauvegarde chaque epoch)
#   - AUTO_ANCHOR_DISABLE=1 et freeze drift 3 epochs seulement (le drift est
#     déjà chaud, on limite le gel pour laisser le lead-lag se recaler)
# Lancement: bash scripts/relaunch_dec_anchor.sh   (via ssh, pas de pkill inline)
set -eu
cd /root/sbridge
TS=$(date -u +%Y%m%d_%H%M)
cp enhanced_label_sb/checkpoints/latest.pt /root/snapshots/pre_decanchor_${TS}.pt 2>/dev/null || true
pkill -f "run_headles[s]" 2>/dev/null || true
sleep 5
mv /root/train.log /root/train.log.pre_decanchor_${TS} 2>/dev/null || true
RESTORE_DRIFT_FREEZE_EPOCHS=3 RESTORE_DRIFT_FREEZE_MULT=0.05 AUTO_ANCHOR_DISABLE=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
sleep 30
echo "PROCS: $(pgrep -fc 'run_headles[s]')"
grep -a "Loaded checkpoint\|RESTORE-FREEZE\|config_overrides applied" /root/train.log | head -3 | cut -c1-200
