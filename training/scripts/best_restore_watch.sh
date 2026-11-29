#!/bin/bash
# ============================================================================
# best_restore_watch.sh — gardien "rebuild-and-harvest" (box-side)
#
# Toutes les 5 min:
#   1. lit le dernier TRACE (psnr_live) du train.log courant
#   2. si nouveau max: snapshot latest.pt -> watch/best.pt (le MEILLEUR état)
#   3. si le probe glisse >= 2.5 dB sous le best ET < 12.5:
#      RESTORE automatique du best.pt (pkill + cp + relaunch) — le rebuild
#      repart du meilleur état au lieu de couler vers 10
#
# Le restore ep390 (3x<12) reste le filet de la veille — ce gardien le
# rend quasiment jamais nécessaire (il restaure AVANT le passage sous 12).
# ============================================================================
set -u
WATCH_DIR=/root/sbridge/watch
STATE=/root/sbridge/watch_state.txt
LOG=/root/sbridge/watch.log
SNAP_BEST=$WATCH_DIR/best.pt
LATEST=/root/sbridge/enhanced_label_sb/checkpoints/latest.pt
TRAINLOG=/root/train.log
PROG="/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/STM32_Programmer_CLI"

mkdir -p "$WATCH_DIR"
BEST_PSNR=0
BEST_SNAP=""

log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }

probe_psnr() {
    tr "\r" "\n" < "$TRAINLOG" 2>/dev/null | grep -a "TRACE" | tail -1 | grep -oa "psnr_live=[0-9.]*" | cut -d= -f2
}

probe_epoch() {
    tr "\r" "\n" < "$TRAINLOG" 2>/dev/null | grep -a "TRACE" | tail -1 | grep -oa "TRACE ep[0-9]*" | grep -o "[0-9]*"
}

restore_best() {
    log "RESTORE depuis $BEST_SNAP (best=$BEST_PSNR dB)"
    pkill -f "run_headles[s]" 2>/dev/null
    sleep 4
    cp "$BEST_SNAP" "$LATEST" || { log "ERREUR cp restore"; return 1; }
    mv "$TRAINLOG" "$TRAINLOG.slide.$(date -u +%H%M)" 2>/dev/null
    cd /root/sbridge && RESTORE_DRIFT_FREEZE_EPOCHS=5 RESTORE_DRIFT_FREEZE_MULT=0.05 DEC_FREEZE_EPOCHS=5 AUTO_ANCHOR_DISABLE=1 nohup python -u -c "import sys; sys.path.insert(0,'src'); from main import run_headless_training; run_headless_training()" >> /root/train.log 2>&1 < /dev/null &
    sleep 20
    log "RESTORE relaunch: $(pgrep -fc 'run_headles[s]') processus; freeze drift 5ep + DEC-FREEZE 5ep + ancre fixée; best réarmé à 0"
    BEST_PSNR=0
    BEST_SNAP=""
    echo 0 > "$STATE"
}

log "=== gardien démarré ==="
# Reprise d'état (bug 06/10 20:37: un restart du gardien écrasait le best
# 17.59 par un probe 13.52 — BEST_PSNR repartait à 0 et le premier cycle
# faisait cp latest.pt -> watch/best.pt). L'état est persisté dans STATE.
if [ -f "$STATE" ] && [ -f "$SNAP_BEST" ]; then
    BEST_PSNR=$(cat "$STATE" 2>/dev/null || echo 0)
    BEST_SNAP=$SNAP_BEST
    log "reprise d'état: best=$BEST_PSNR (depuis $STATE)"
fi
while true; do
    PSNR=$(probe_psnr)
    EP=$(probe_epoch)
    if [ -n "$PSNR" ]; then
        NEWBEST=0
        # nouveau max absolu -> snapshot le meilleur état
        if awk "BEGIN{exit !($PSNR > $BEST_PSNR)}"; then
            cp "$LATEST" "$SNAP_BEST" 2>/dev/null && NEWBEST=1
            BEST_PSNR=$PSNR
            BEST_SNAP=$SNAP_BEST
            echo "$PSNR" > "$STATE"
            log "nouveau best: $PSNR dB (ep$EP) snap=$NEWBEST"
        fi
        # glissade confirmée: >= 2.5 dB sous le best ET sous 12.5 -> restore
        if awk "BEGIN{exit !($PSNR < $BEST_PSNR - 2.5 && $PSNR < 12.5)}"; then
            log "glissade: probe=$PSNR vs best=$BEST_PSNR -> restore"
            restore_best
        else
            log "sonde: probe=$PSNR best=$BEST_PSNR ep=$EP ok"
        fi
    fi
    sleep 300
done
