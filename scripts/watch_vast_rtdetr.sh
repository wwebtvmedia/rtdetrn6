#!/bin/bash
# ============================================================================
# watch_vast_rtdetr.sh — Lanceur autonome (sans Gemini) de surveillance,
#                        rapatriement périodique et contrôle de convergence.
#
# Usage:
#   ./scripts/watch_vast_rtdetr.sh once    # Vérification + rapatriement immédiat
#   ./scripts/watch_vast_rtdetr.sh start   # Démarre le daemon en arrière-plan (15 min)
#   ./scripts/watch_vast_rtdetr.sh stop    # Arrête le daemon
#   ./scripts/watch_vast_rtdetr.sh status  # Affiche le rapport CONVERGENCE_REPORT.md
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MONITOR_PY="$REPO_ROOT/training/rtdetr_n6/monitor_and_pull_vast.py"
LOG_DIR="$REPO_ROOT/remote_runs"
PID_FILE="$LOG_DIR/monitor.pid"
LOG_FILE="$LOG_DIR/monitor.log"
REPORT_FILE="$LOG_DIR/CONVERGENCE_REPORT.md"

HOST="${VAST_HOST:-ssh4.vast.ai}"
PORT="${VAST_PORT:-25970}"
INSTANCE_ID="${VAST_INSTANCE_ID:-63160385}"
INTERVAL="${INTERVAL:-900}"
HF_REPO_ID="${HF_REPO_ID:-rtdetr-n6-depth-robot}"
HF_PRIVATE="${HF_PRIVATE:-0}"

mkdir -p "$LOG_DIR"
MODE="${1:-status}"

HF_ARGS=()
if [ -n "$HF_REPO_ID" ]; then
  HF_ARGS+=(--push-hf-repo "$HF_REPO_ID")
  [ "$HF_PRIVATE" = "1" ] && HF_ARGS+=(--hf-private)
fi

case "$MODE" in
  once)
    python3 "$MONITOR_PY" --host "$HOST" --port "$PORT" --instance-id "$INSTANCE_ID" --once
    ;;
  push-hf)
    python3 "$REPO_ROOT/training/rtdetr_n6/push_to_hf.py" --repo-id "${2:-$HF_REPO_ID}" --local-root "$LOG_DIR" $([ "$HF_PRIVATE" = "1" ] && echo "--private")
    ;;
  deploy)
    shift || true
    bash "$REPO_ROOT/scripts/download_test_compile_n6.sh" "$@"
    ;;
  start)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "[INFO] Monitor already running (PID $(cat "$PID_FILE"))."
      exit 0
    fi
    nohup python3 -u "$MONITOR_PY" \
      --host "$HOST" --port "$PORT" --instance-id "$INSTANCE_ID" \
      --interval "$INTERVAL" --auto-compile-n6 --auto-stop-on-done "${HF_ARGS[@]}" \
      >> "$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    echo "[OK] Autonomous Vast.ai monitor started (PID $(cat "$PID_FILE"), every ${INTERVAL}s, HF_REPO=${HF_REPO_ID:-disabled})."
    echo "     Log    : tail -f $LOG_FILE"
    echo "     Report : cat $REPORT_FILE"
    ;;
  stop)
    if [ -f "$PID_FILE" ]; then
      kill "$(cat "$PID_FILE")" 2>/dev/null || true
      rm -f "$PID_FILE"
      echo "[OK] Monitor stopped."
    else
      echo "[INFO] No monitor PID file found."
    fi
    ;;
  status)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "[RUNNING] Monitor PID $(cat "$PID_FILE")"
    else
      echo "[STOPPED] Monitor not running (start with: $0 start)"
    fi
    [ -f "$REPORT_FILE" ] && cat "$REPORT_FILE" || echo "(No report yet — run '$0 once')"
    ;;
  *)
    echo "Usage: $0 {once|start|stop|status}"
    exit 1
    ;;
esac
