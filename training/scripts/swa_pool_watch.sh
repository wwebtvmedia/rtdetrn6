#!/bin/bash
# swa_pool_watch.sh — pool SWA automatique (box-side).
# 1. toutes les 5 min: si latest.pt a changé (nouvelle epoch), l'archiver dans
#    /root/swa_pool/ (rotation 12)
# 2. à chaque 3e nouvelle archivage: lancer swa_probe.py sur le pool + ep390
#    + watch/best, logger les moyennes dans /root/swa_pool/swa_results.log
# 3. si une moyenne bat watch/best de >0.5 dB sur le protocole, écrire un ckpt
#    enrichi /root/sbridge/swa_winner.pt (l'utilisateur décide de son usage)
# Le probe tourne CPU 8 threads — le training garde son GPU.
set -u
POOL=/root/swa_pool
LOG=$POOL/swa_results.log
mkdir -p "$POOL"
LAST_MTIME=""
NEW_COUNT=0

while true; do
    LATEST=/root/sbridge/enhanced_label_sb/checkpoints/latest.pt
    M=$(stat -c %Y "$LATEST" 2>/dev/null || echo 0)
    if [ "$M" != "$LAST_MTIME" ] && [ "$M" != "0" ]; then
        LAST_MTIME=$M
        EP=$(python3 -c "import torch;print(torch.load('$LATEST',map_location='cpu',weights_only=False).get('epoch','?'))" 2>/dev/null || echo "?")
        cp "$LATEST" "$POOL/swa_ep${EP}.pt" 2>/dev/null
        NEW_COUNT=$((NEW_COUNT+1))
        echo "[$(date -u +%H:%M:%S)] archivé swa_ep${EP}.pt (pool: $(ls $POOL/*.pt 2>/dev/null | wc -l) états)" >> "$POOL/swa_pool.log"
        # rotation: garder 12 états les plus récents
        N=$(ls -t $POOL/swa_ep*.pt 2>/dev/null | wc -l)
        if [ "$N" -gt 12 ]; then
            ls -t $POOL/swa_ep*.pt | tail -n +13 | while read f; do rm -f "$f"; done
        fi
        if [ $((NEW_COUNT % 3)) -eq 0 ]; then
            echo "[$(date -u +%H:%M:%S)] === probe SWA ===" >> "$LOG"
            cd /root/sbridge
            python3 scripts/swa_probe.py ckpt_archive/best_probe_ep390.pt \
                $(ls -t $POOL/swa_ep*.pt | head -6) --n 32 --device cpu >> "$LOG" 2>&1
            tail -3 "$LOG" | grep -a "BEST" >> "$POOL/swa_pool.log" || true
        fi
    fi
    sleep 300
done
