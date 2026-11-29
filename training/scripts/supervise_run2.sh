#!/bin/bash
# supervise_run2.sh — supervise la run corrective ep061-110 jusqu'au bout.
# Télécharge chaque nouveau sample au fil de l'eau ; à la fin : les 11
# samples + ckpt ep110 + log. Détecte crash / session morte / stall (>30min
# sans écriture de log) / timeout de fenêtre.
# Usage: bash scripts/supervise_run2.sh   (local, en tâche de fond)
set -u
cd "$(dirname "$0")/.."
DEST=downloaded_images/cg_dsot_phase2_v3
SSH="ssh -p 31096 -o ConnectTimeout=10 -o StrictHostKeyChecking=no"
SCP="scp -P 31096 -o ConnectTimeout=10 -o StrictHostKeyChecking=no"
HOST="ssh9.vast.ai"
LOGR=/root/sbridge/stats/cg_dsot_phase2/training_ep060.log
mkdir -p "$DEST"

last_sz=0; stall=0; last_new=""; fails=0
for i in $(seq 1 200); do
    s=$($SSH root@$HOST "L=$LOGR; echo \"#STAT SZ=\$(stat -c%s \$L 2>/dev/null) CP=\$(grep -c 'Checkpoint and sample saved' \$L) DONE=\$(grep -c 'Training Complete' \$L) CR=\$(grep -c Traceback \$L) AL=\$(tmux has-session -t sb_phase2 2>/dev/null && echo 1 || echo 0) NEW=\$(ls -t /root/sbridge/stats/cg_dsot_phase2/sample_ep*.png 2>/dev/null | head -1 | xargs -r basename)\"" 2>/dev/null | grep '^#STAT' | tail -1)
    if [ -z "$s" ]; then
        fails=$((fails+1)); echo "[iter $i] ssh fail ($fails)"
        [ "$fails" -ge 3 ] && { echo SSH_FAIL_X3; exit 2; }
        sleep 90; continue
    fi
    fails=0
    sz=$(sed -n 's/.*SZ=\([0-9]*\).*/\1/p' <<<"$s")
    cp=$(sed -n 's/.*CP=\([0-9]*\).*/\1/p' <<<"$s")
    done_=$(sed -n 's/.*DONE=\([0-9]*\).*/\1/p' <<<"$s")
    cr=$(sed -n 's/.*CR=\([0-9]*\).*/\1/p' <<<"$s")
    al=$(sed -n 's/.*AL=\([0-9]*\).*/\1/p' <<<"$s")
    new=$(sed -n 's/.*NEW=\([^ ]*\).*/\1/p' <<<"$s")
    echo "[iter $i] $s"

    if [ "${cr:-0}" -ge 1 ]; then
        echo "CRASH iter=$i"
        $SSH root@$HOST "tail -c 3000 $LOGR" 2>/dev/null
        exit 1
    fi
    if [ "${al:-1}" = "0" ] && [ "${done_:-0}" = "0" ]; then
        echo "SESSION_DEAD iter=$i"; exit 1
    fi

    # stall : log figé > 20 iters (~30 min)
    if [ "${sz:-0}" = "$last_sz" ] && [ "$sz" -gt 0 ]; then
        stall=$((stall+1))
        if [ "$stall" -ge 20 ]; then echo "STALL sz=$sz iter=$i"; exit 2; fi
    else
        stall=0; last_sz=${sz:-0}
    fi

    # télécharge le sample le plus récent s'il est nouveau
    if [ -n "$new" ] && [ "$new" != "$last_new" ]; then
        if $SCP root@$HOST:/root/sbridge/stats/cg_dsot_phase2/"$new" "$DEST/" >/dev/null 2>&1; then
            echo "  fetched $new"; last_new=$new
        fi
    fi

    if [ "${done_:-0}" -ge 1 ]; then
        echo "TRAINING_COMPLETE iter=$i — fetching final artifacts"
        for e in 061 065 070 075 080 085 090 095 100 105 110; do
            $SCP root@$HOST:/root/sbridge/stats/cg_dsot_phase2/sample_ep$e.png "$DEST/" >/dev/null 2>&1
        done
        $SCP root@$HOST:/root/sbridge/watch/best_cg_dsot_ep110.pt remote_downloads/checkpoints/ >/dev/null 2>&1
        $SSH root@$HOST "cat $LOGR" > "$DEST/training_ep060_run2_full.log" 2>/dev/null
        echo "FINAL_FETCH_DONE"
        exit 0
    fi
    sleep 90
done
echo WINDOW_TIMEOUT; exit 2
