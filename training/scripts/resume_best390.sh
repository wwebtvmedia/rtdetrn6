#!/bin/bash
# resume_best390.sh v2 — reprise depuis le record 19.18 (ep390) avec TOUTES
# les leçons (07/10 17:40, demande « reprendre 19.18 »):
#   - les overrides au BON endroit: enhanced_label_sb/config_overrides.json
#     (BASE_DIR — le bug du mauvais fichier corrigé)
#   - la recette fusion: recon_s 0.080 + cons 4.80 + drift_lr 0.25 +
#     floor 0.76x3.5 (Décision 9) + DEC_ANCHOR 10000
#   - RESYNC_ANCHOR_ON_LOAD=1: l'ancre recollée au live ep390 AU CHARGEMENT ->
#     la cible de la consistency DEVIENT le bassin du record (l'ancre ep390)
#   - AUTO_ANCHOR_DISABLE=1: l'ancre reste ep390 (pas de recollage ultérieur)
#   - RESTORE_DRIFT_FREEZE 5ep + DEC_FREEZE 5ep: les deux gels post-restore
set -eu
cd /root/sbridge
TS=$(date -u +%Y%m%d_%H%M)
echo "=== 1. sauvegarde de l'état courant ==="
cp enhanced_label_sb/checkpoints/latest.pt /root/snapshots/pre_390v2_${TS}.pt 2>/dev/null || true
echo "=== 2. arrêt du trainer ==="
pkill -f "run_headles[s]" 2>/dev/null || true
sleep 5
echo "=== 3. latest.pt <- ep390 (19.18) ==="
cp ckpt_archive/best_probe_ep390.pt enhanced_label_sb/checkpoints/latest.pt
echo "=== 4. overrides (le BON fichier) ==="
cat > enhanced_label_sb/config_overrides.json <<'EOF'
{
  "SUPERVISION_MODE": "manual",
  "DYNAMIC_SUPERVISION_ENABLED": false,
  "PHASE3_RECON_SCALE": 0.08,
  "CONSISTENCY_WEIGHT": 4.8,
  "DRIFT_WEIGHT": 3.0,
  "DRIFT_LR_MULTIPLIER": 0.25,
  "MU_STD_FLOOR": 0.76,
  "MU_STD_FLOOR_WEIGHT": 3.5,
  "LR_BOOST_FACTOR": 0.5,
  "EMA_DECAY": 0.9995,
  "DEC_ANCHOR_WEIGHT": 10000
}
EOF
grep -oE '"(PHASE3_RECON_SCALE|CONSISTENCY_WEIGHT|DEC_ANCHOR_WEIGHT)": [^,}]*' enhanced_label_sb/config_overrides.json || true
echo "=== 5. rotation du log ==="
mv /root/train.log /root/train.log.pre_390v2_${TS} 2>/dev/null || true
echo "=== 6. relance ==="
RESTORE_DRIFT_FREEZE_EPOCHS=5 RESTORE_DRIFT_FREEZE_MULT=0.05 \
  DEC_FREEZE_EPOCHS=5 AUTO_ANCHOR_DISABLE=1 RESYNC_ANCHOR_ON_LOAD=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
sleep 30
echo "PROCS: $(pgrep -fc 'run_headles[s]')"
grep -a "Loaded checkpoint\|RESYNC-ON-LOAD\|RESTORE-FREEZE\|DEC-FREEZE\|config_overrides applied" /root/train.log | head -6 | cut -c1-170
echo "=== fait — l'ancre = ep390 (le bassin 19.18), consistency 4.8, gels 5ep ==="
