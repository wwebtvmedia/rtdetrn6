#!/bin/bash
# ============================================================================
# launch_triphase_fusion_remote.sh — Lancement de la Stratégie Triphasée Fusion
# ============================================================================
set -eu
cd /root/sbridge
TS=$(date -u +%Y%m%d_%H%M%S)

echo "======================================================================"
echo "🚀 LANCEMENT DE LA STRATÉGIE TRIPHASÉE FUSION & RATCHET CONTRÔLÉ"
echo "======================================================================"

echo "=== 1. Sauvegarde de l'état précédent ==="
mkdir -p /root/snapshots /root/sbridge/watch
cp enhanced_label_sb/checkpoints/latest.pt "/root/snapshots/pre_triphase_${TS}.pt" 2>/dev/null || true

echo "=== 2. Arrêt propre des processus antérieurs ==="
pkill -f "run_headles[s]" 2>/dev/null || true
pkill -f "best_restore_watch" 2>/dev/null || true
pkill -f "run_scenario" 2>/dev/null || true
sleep 4

echo "=== 3. Restauration du socle Champion ep390 (19.18 dB) ==="
cp ckpt_archive/best_probe_ep390.pt enhanced_label_sb/checkpoints/latest.pt

echo "=== 4. Injection de la Recette Fusion dans config_overrides.json ==="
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
  "DEC_ANCHOR_WEIGHT": 10000,
  "TARGET_PSNR_MIN": 17.0,
  "TARGET_PSNR_MAX": 20.0
}
EOF

echo "=== 5. Rotation du journal de bord train.log ==="
mv /root/train.log "/root/train.log.pre_triphase_${TS}" 2>/dev/null || true

echo "=== 6. Démarrage de l'entraînement (Phase 1 : Double Gel + Ancre Fixée) ==="
RESTORE_DRIFT_FREEZE_EPOCHS=5 RESTORE_DRIFT_FREEZE_MULT=0.05 \
  DEC_FREEZE_EPOCHS=5 AUTO_ANCHOR_DISABLE=1 RESYNC_ANCHOR_ON_LOAD=1 \
  nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &

sleep 15
echo "Processus d'entraînement actifs : $(pgrep -fc 'run_headles[s]')"

echo "=== 7. Démarrage du Gardien Box-Side (best_restore_watch.sh) ==="
nohup bash /root/sbridge/scripts/best_restore_watch.sh >> /root/sbridge/watch.log 2>&1 < /dev/null &

echo "=== 8. Démarrage du Superviseur de Scénario Triphasé en arrière-plan ==="
nohup python -u /root/sbridge/training_scenarios/run_scenario.py --local --scenario triphase_fusion_ratchet --interval 180 >> /root/sbridge/logs/scenario_triphase_fusion_ratchet.log 2>&1 < /dev/null &

sleep 5
echo "======================================================================"
echo "✅ STRATÉGIE TRIPHASÉE DÉPLOYÉE ET ACTIVE EN REMOTE"
echo "======================================================================"
