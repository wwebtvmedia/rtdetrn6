#!/bin/bash
# relaunch_phase2_ep060.sh — RUN CORRECTIVE (2026-10-15) depuis ep060.
# Bilan du run1 (14/10) : λ_adv monté au cap 0.05 en ~35 pas contre un D
# réinitialisé (acc 0.75 > cible 0.65) + perte perceptuelle à 27% de la loss
# totale => régression nette (nettete 207 -> 111 des l'ep061).
# Config douce ici : PID plancher 1e-4 / cap 0.01 / rampe lente, perc OFF,
# edge+FF conservés (ciblés sur le déficit mesure : 0.09x nettete réelle).
# Usage: bash scripts/relaunch_phase2_ep060.sh   (sur la machine Vast)
set -e

REPO=/root/sbridge
cd "$REPO"

# 1. Vérifie les prérequis
[ -f "$REPO/watch/best_cg_dsot_ep060.pt" ] || { echo "FATAL: watch/best_cg_dsot_ep060.pt absent"; exit 1; }
[ -f "$REPO/data/precomputed_ep390/train_latents.pt" ] || { echo "FATAL: latents précalculés absents"; exit 1; }

# 2. Nettoie un éventuel run précédent (mais jamais pkill inline : B6)
if tmux has-session -t sb_phase2 2>/dev/null; then
    echo "tmux sb_phase2 existe déjà — session conservée, arrêt manuel requis."
    exit 1
fi

# 3. Préserve le log du run précédent avant réécriture
if [ -f stats/cg_dsot_phase2/training_ep060.log ]; then
    n=1
    while [ -f stats/cg_dsot_phase2/training_ep060_run${n}.log ]; do n=$((n+1)); done
    mv -f stats/cg_dsot_phase2/training_ep060.log \
          stats/cg_dsot_phase2/training_ep060_run${n}.log
    echo "Log précédent conservé: training_ep060_run${n}.log"
fi

# 4. Lancement : ép060, 50 epochs, edge+FF actifs, perc OFF.
#    CONFIG C : λ_adv FIGÉ au plancher 1e-4 (max=start=1e-4).
#    Bilan intermédiaire run2 (λ=0.01, D acc 0.84) : samples 177->159 alors
#    que la cible décodée réelle est à 322 — l'adversarial écrase edge/ff.
tmux new-session -d -s sb_phase2 "
    cd $REPO &&
    CG_START_EPOCH=60 CG_EPOCHS=50 CG_PERC_BATCH=32 \
    CG_W_EDGE=0.5 CG_W_FF=0.2 CG_W_PERC=0 \
    CG_PID_START_W=5e-4 CG_PID_MIN_W=1e-4 CG_PID_MAX_W=5e-3 \
    python scripts/train_cg_dsot_phase2_extended.py
"

echo "===================================================="
echo "  Config C lancée depuis ep060 (tmux: sb_phase2)"
echo "  Log: stats/cg_dsot_phase2/training_ep060.log"
echo "  Config: λ_adv FIGÉ 1e-4 (adv OFF),"
echo "          w_edge=0.5 w_ff=0.2 w_perc=0"
echo "  Gate: sample_ep061 >= ~200 ? (run2 λ=0.01: 177,"
echo "        OLD_ep060: 207, cible décodeur: 322)"
echo "===================================================="
