#!/bin/bash
# ============================================================================
# run_stage2_sim_finetune.sh — Stage-2 Eye-in-Hand Digital Twin Fine-Tuning
#                              (Run on Vast.ai AFTER Stage-1 COCO Training!)
#
# Steps:
#   1. Install PyBullet (7-DOF Franka Panda physics + wrist RGB-D) + Azure DT SDK
#   2. Generate Eye-in-Hand Robot Arm RGB-D dataset (exact depth + exact masks)
#   3. Fine-tune Stage-1 COCO `best.pt` on the Eye-in-Hand Digital Twin dataset
#   4. Export Sim-Refined FP32 + Static INT8 QDQ ONNX + `robot_calib.h`
#   5. Run closed-loop Eye-in-Hand Pick-and-Place evaluation + Azure DTDL v3 telemetry
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

STAGE1_CKPT="${STAGE1_CKPT:-/workspace/runs/rtdetr_n6_coco_depth/best.pt}"
SIM_DATA="${SIM_DATA:-/workspace/datasets/robot_digital_twin}"
OUT_DIR="${OUT_DIR:-/workspace/runs/rtdetr_n6_digital_twin}"
NUM_TRAIN="${NUM_TRAIN:-3000}"
NUM_VAL="${NUM_VAL:-300}"
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-64}"

cd "$REPO_ROOT"

echo "=== [1/5] Installing Digital Twin dependencies (MuJoCo + Azure Digital Twins SDK) ==="
apt-get install -y -qq libegl1 libosmesa6-dev libglfw3 2>/dev/null || true
pip install -q -r training/digital_twin/requirements_digital_twin.txt || pip install -q mujoco
export MUJOCO_GL="${MUJOCO_GL:-egl}"

echo "=== [2/5] Generating Eye-in-Hand MuJoCo 6-DOF Robot Arm RGB-D dataset ($NUM_TRAIN train / $NUM_VAL val) ==="
python3 -u training/digital_twin/generate_sim_dataset.py \
    --out "$SIM_DATA" \
    --num-train "$NUM_TRAIN" \
    --num-val "$NUM_VAL" \
    --backend "${SIM_BACKEND:-mujoco}"

echo "=== [3/5] Stage-2 Fine-Tuning RT-DETR-N6-Depth from Stage-1 COCO checkpoint ==="
INIT_ARG=""
if [ -f "$STAGE1_CKPT" ]; then
    echo "[INFO] Initializing from Stage-1 COCO checkpoint: $STAGE1_CKPT"
    INIT_ARG="--init-weights $STAGE1_CKPT"
else
    echo "[WARN] Stage-1 checkpoint $STAGE1_CKPT not found — training from scratch on Digital Twin!"
fi

python3 -u training/rtdetr_n6/train.py \
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
    --output-dir "$OUT_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    $INIT_ARG

echo "=== [4/5] Exporting Sim-Refined FP32 & Static INT8 QDQ ONNX (PC & STM32N6) ==="
python3 -u training/rtdetr_n6/export_n6.py \
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
    --checkpoint "$OUT_DIR/best.pt" \
    --calib-dir "$SIM_DATA/val2017" \
    --calib-samples 128 \
    --out-dir "$OUT_DIR/export_n6"

echo "=== [5/5] Closed-Loop Eye-in-Hand MuJoCo Visual Servoing Evaluation (Quantized INT8 ONNX) ==="
python3 -u training/digital_twin/sim_robot_visual_servo.py \
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
    --model "$OUT_DIR/export_n6/rtdetr_n6_depth_int8.onnx" \
    --backend "${SIM_BACKEND:-mujoco}" \
    --episodes 20 \
    --out-dir "$OUT_DIR/sim_eval"

echo "[OK] Stage-2 Digital Twin Fine-Tuning & Pick-and-Place Evaluation Complete!"
