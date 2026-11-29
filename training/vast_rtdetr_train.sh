#!/bin/bash
# ============================================================================
# vast_rtdetr_train.sh — End-to-End Vast.ai Training Launcher for RT-DETR-N6-Depth
#
# Runs inside a persistent tmux session (`rtdetr_train`):
#   1. Generates metric pseudo-depth for COCO 2017 via Depth Anything V2 Metric Indoor
#      (resumable — skips images already processed)
#   2. Trains RTDETRN6Depth (auto-resumes from latest.pt if present)
#   3. Exports best.pt -> FP32 ONNX + Static INT8 QDQ ONNX + robot_calib.h
#
# Environment overrides:
#   CONFIG         (default: training/configs/rtdetr_n6_coco_depth.yaml)
#   COCO_ROOT      (default: /workspace/datasets/coco2017)
#   DEPTH_ROOT     (default: /workspace/datasets/coco2017/depth_metric_indoor)
#   OUTPUT_DIR     (default: /workspace/runs/rtdetr_n6_coco_depth)
#   DEPTH_TEACHER  (default: small | base | large)
#   DEPTH_BATCH    (default: 32)
#   BATCH_SIZE     (default: 64 — set 32 on 12GB GPUs)
#   EPOCHS         (default: 72)
#   VARIANT        (default: small — nano | small | base)
#   ROBOT_SUBSET   (default: 0 — set 1 for 20 tabletop graspable COCO classes)
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CONFIG="${CONFIG:-$SCRIPT_DIR/configs/rtdetr_n6_coco_depth.yaml}"
COCO_ROOT="${COCO_ROOT:-/workspace/datasets/coco2017}"
DEPTH_ROOT="${DEPTH_ROOT:-$COCO_ROOT/depth_metric_indoor}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/runs/rtdetr_n6_coco_depth}"
DEPTH_TEACHER="${DEPTH_TEACHER:-small}"
DEPTH_BATCH="${DEPTH_BATCH:-32}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-72}"
VARIANT="${VARIANT:-small}"
ROBOT_SUBSET="${ROBOT_SUBSET:-0}"
RUN_STAGE2_SIM="${RUN_STAGE2_SIM:-0}"
TMUX_SESSION="${TMUX_SESSION:-rtdetr_train}"

mkdir -p "$OUTPUT_DIR" "$DEPTH_ROOT"

EXTRA_DEPTH_ARGS=""
EXTRA_TRAIN_ARGS=""
if [ "$ROBOT_SUBSET" = "1" ]; then
    EXTRA_DEPTH_ARGS="--robot-subset"
    EXTRA_TRAIN_ARGS="--robot-subset"
fi

RESUME_ARG=""
if [ -f "$OUTPUT_DIR/latest.pt" ]; then
    RESUME_ARG="--resume $OUTPUT_DIR/latest.pt"
    echo "[INFO] Found existing checkpoint: $OUTPUT_DIR/latest.pt (will auto-resume)"
fi

RUN_SCRIPT="$OUTPUT_DIR/run_pipeline.sh"
cat > "$RUN_SCRIPT" <<EOF
#!/bin/bash
set -euo pipefail
cd "$REPO_ROOT"

echo "=== [STEP 1/3] Metric Depth Pseudo-Label Generation (Depth Anything V2: $DEPTH_TEACHER) ==="
python3 -u training/rtdetr_n6/generate_coco_depth.py \\
    --coco-root "$COCO_ROOT" \\
    --depth-root "$DEPTH_ROOT" \\
    --splits val2017 train2017 \\
    --teacher "$DEPTH_TEACHER" \\
    --batch-size "$DEPTH_BATCH" \\
    $EXTRA_DEPTH_ARGS

echo "=== [STEP 2/3] Training RT-DETR-N6-Depth ($VARIANT, epochs=$EPOCHS, bs=$BATCH_SIZE) ==="
python3 -u training/rtdetr_n6/train.py \\
    --config "$CONFIG" \\
    --output-dir "$OUTPUT_DIR" \\
    --variant "$VARIANT" \\
    --epochs "$EPOCHS" \\
    --batch-size "$BATCH_SIZE" \\
    $EXTRA_TRAIN_ARGS \\
    $RESUME_ARG

echo "=== [STEP 3/3] Exporting Stage-1 best.pt to FP32 + Static INT8 QDQ ONNX for STM32N6 ==="
python3 -u training/rtdetr_n6/export_n6.py \\
    --config "$CONFIG" \\
    --checkpoint "$OUTPUT_DIR/best.pt" \\
    --calib-dir "$COCO_ROOT/val2017" \\
    --calib-samples 128 \\
    --out-dir "$OUTPUT_DIR/export_n6"

if [ "$RUN_STAGE2_SIM" = "1" ]; then
    echo "=== [STAGE 2] Launching Eye-in-Hand Robot Arm Digital Twin Fine-Tuning ==="
    STAGE1_CKPT="$OUTPUT_DIR/best.pt" bash training/digital_twin/run_stage2_sim_finetune.sh
fi

echo "=== ALL STEPS COMPLETE! Artifacts in $OUTPUT_DIR ==="
EOF
chmod +x "$RUN_SCRIPT"

# Periodic checkpoint backup loop (every 10 min)
mkdir -p /workspace/backup_rtdetr
nohup bash -c "while true; do sleep 600; [ -f '$OUTPUT_DIR/best.pt' ] && cp -f '$OUTPUT_DIR/best.pt' /workspace/backup_rtdetr/best.pt; [ -f '$OUTPUT_DIR/latest.pt' ] && cp -f '$OUTPUT_DIR/latest.pt' /workspace/backup_rtdetr/latest.pt; done" > "$OUTPUT_DIR/backup.log" 2>&1 &

if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
    tmux new-session -d -s "$TMUX_SESSION" "bash '$RUN_SCRIPT' 2>&1 | tee -a '$OUTPUT_DIR/train.log'"
    echo "[OK] Pipeline launched in tmux session '$TMUX_SESSION'!"
    echo "     Attach : tmux attach -t $TMUX_SESSION"
    echo "     Logs   : tail -f $OUTPUT_DIR/train.log"
else
    nohup bash "$RUN_SCRIPT" > "$OUTPUT_DIR/train.log" 2>&1 &
    echo "[OK] Pipeline launched via nohup (PID $!). Logs: tail -f $OUTPUT_DIR/train.log"
fi
