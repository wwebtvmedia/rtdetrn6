#!/bin/bash
# supervise_v3.sh — Auto-fetch samples, logs, and best EMA checkpoints from Vast.ai (#61975836)
set -u
cd "$(dirname "$0")/.."
DEST=downloaded_images/cg_dsot_v4
HOST="${VAST_HOST:-84.249.79.112}"
PORT="${VAST_PORT:-30117}"
SSH="ssh -p $PORT -o ConnectTimeout=10 -o StrictHostKeyChecking=no"
SCP="scp -P $PORT -o ConnectTimeout=10 -o StrictHostKeyChecking=no"
LOGR="/root/sbridge/stats/cg_dsot_v4/training_v4_ep102.log"
mkdir -p "$DEST" remote_downloads/checkpoints

last_sz=0; stall=0; last_new=""; fails=0
for i in $(seq 1 200); do
    s=$($SSH root@$HOST "L=$LOGR; sz=\$(stat -c%s \"\$L\" 2>/dev/null || echo 0); ev=\$(grep -c 'EVAL ' \"\$L\" 2>/dev/null); ev=\${ev:-0}; dn=\$(grep -c 'Training Complete' \"\$L\" 2>/dev/null); dn=\${dn:-0}; cr=\$(grep -c 'Traceback' \"\$L\" 2>/dev/null); cr=\${cr:-0}; al=\$(tmux has-session -t sb_v4 2>/dev/null && echo 1 || echo 0); nw=\$(ls -t /root/sbridge/stats/cg_dsot_v4/sample_v4_ep*.png 2>/dev/null | head -1 | xargs -r basename); echo \"#STAT SZ=\$sz EV=\$ev DONE=\$dn CR=\$cr AL=\$al NEW=\$nw\"" 2>/dev/null | grep '^#STAT' | tail -1)
    if [ -z "$s" ]; then
        fails=$((fails+1)); echo "[iter $i] ssh fail ($fails)"
        [ "$fails" -ge 3 ] && { echo SSH_FAIL_X3; exit 2; }
        sleep 90; continue
    fi
    fails=0
    sz=$(sed -n 's/.*SZ=\([0-9]*\).*/\1/p' <<<"$s")
    done_=$(sed -n 's/.*DONE=\([0-9]*\).*/\1/p' <<<"$s")
    cr=$(sed -n 's/.*CR=\([0-9]*\).*/\1/p' <<<"$s")
    al=$(sed -n 's/.*AL=\([0-9]*\).*/\1/p' <<<"$s")
    new=$(sed -n 's/.*NEW=\([^ ]*\).*/\1/p' <<<"$s")
    echo "[iter $i] $s"

    if [ "${cr:-0}" -ge 1 ]; then
        echo "CRASH iter=$i"
        $SSH root@$HOST "tail -n 40 $LOGR" 2>/dev/null
        exit 1
    fi
    if [ "${al:-1}" = "0" ] && [ "${done_:-0}" = "0" ]; then
        echo "SESSION_DEAD iter=$i"; exit 1
    fi
    if [ "${sz:-0}" = "$last_sz" ] && [ "$sz" -gt 0 ]; then
        stall=$((stall+1))
        [ "$stall" -ge 20 ] && { echo "STALL sz=$sz iter=$i"; exit 2; }
    else
        stall=0; last_sz=${sz:-0}
    fi

    if [ -n "$new" ] && [ "$new" != "$last_new" ]; then
        if $SCP "root@$HOST:/root/sbridge/stats/cg_dsot_v4/$new" "$DEST/" >/dev/null 2>&1; then
            echo "  fetched $new"; last_new=$new
            rsync -az -e "$SSH" "root@$HOST:$LOGR" "$DEST/" >/dev/null 2>&1 || true
            sleep 3
            rsync -az -e "$SSH" "root@$HOST:/root/sbridge/watch/best_cg_dsot_v4_best.pt" "root@$HOST:/root/sbridge/watch/best_cg_dsot_v4_latest.pt" remote_downloads/checkpoints/ >/dev/null 2>&1 || true
            $SSH root@$HOST "grep 'EVAL \|NEW BEST' $LOGR | tail -n 3" 2>/dev/null
        fi
    fi

    if [ "${done_:-0}" -ge 1 ]; then
        echo "TRAINING_COMPLETE — fetching all samples + best v4 checkpoint + full log"
        $SCP "root@$HOST:/root/sbridge/stats/cg_dsot_v4/sample_v4_ep*.png" "$DEST/" >/dev/null 2>&1
        $SCP "root@$HOST:/root/sbridge/watch/best_cg_dsot_v4_best.pt" remote_downloads/checkpoints/ >/dev/null 2>&1
        $SSH root@$HOST "cat $LOGR" > "$DEST/training_v4_full.log" 2>/dev/null
        echo "FINAL_FETCH_DONE"
        exit 0
    fi
    sleep 90
done
echo WINDOW_TIMEOUT; exit 2
