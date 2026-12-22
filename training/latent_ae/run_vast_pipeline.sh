#!/usr/bin/env bash
# Autonomous end-to-end Vast.ai pipeline for Latent Auto-Encoder Transformer:
#   1. Generates 3D ray-traced dynamic multi-object scenes (occlusions, varied
#      velocities, 6-DOF robot-arm camera motion, exact metric depth & flow)
#   2. Runs 3-pass training (MAE pre-training -> rollout anti-drift -> finetune)
#   3. Evaluates strictly on held-out test videos and saves metrics.json
#
# Usage:
#   bash training/latent_ae/run_vast_pipeline.sh
#   NUM_VIDEOS=400 FRAMES=32 IMG_SIZE=256 bash training/latent_ae/run_vast_pipeline.sh

set -euo pipefail

DATA_DIR="${DATA_DIR:-/workspace/datasets/raytrace_npz}"
RUN_DIR="${RUN_DIR:-/workspace/runs/latent_ae}"
CONFIG="${CONFIG:-training/configs/latent_ae_staircase.yaml}"
NUM_VIDEOS="${NUM_VIDEOS:-200}"
FRAMES="${FRAMES:-32}"
IMG_SIZE="${IMG_SIZE:-256}"
DEPTH_SIZE="${DEPTH_SIZE:-64}"
MAX_OBJS="${MAX_OBJS:-6}"
CLIP_LEN="${CLIP_LEN:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
AMP="${AMP:-bf16}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$DATA_DIR" "$RUN_DIR"

echo "=== [1/3] Generating 3D Ray-Traced Dynamic Scenes on ${DEVICE} ==="
python3 -m training.latent_ae.raytrace_scene_gen \
    --out-dir "$DATA_DIR" \
    --num-videos "$NUM_VIDEOS" \
    --frames "$FRAMES" \
    --img-size "$IMG_SIZE" \
    --depth-size "$DEPTH_SIZE" \
    --max-objs "$MAX_OBJS" \
    --device "$DEVICE"

echo "=== [2/3] Running 3-Pass Latent AE Transformer Training (amp=${AMP}) ==="
python3 -m training.latent_ae.train \
    --pass all \
    --data-dir "$DATA_DIR" \
    --config "$CONFIG" \
    --clip-len "$CLIP_LEN" \
    --batch-size "$BATCH_SIZE" \
    --amp "$AMP" \
    --save-path "${RUN_DIR}/best.pt"

echo "=== [3/4] Evaluating on Strict Held-Out Test Split ==="
python3 -m training.latent_ae.eval \
    --checkpoint "${RUN_DIR}/best.pt" \
    --data-dir "$DATA_DIR" \
    --split test \
    --clip-len "$CLIP_LEN" \
    --batch-size "$BATCH_SIZE" \
    --out-json "${RUN_DIR}/metrics.json"

echo "=== [4/4] Exporting ONNX (FP32 + INT8 + Android metadata JSON) ==="
python3 -m training.latent_ae.export_onnx \
    --checkpoint "${RUN_DIR}/best.pt" \
    --out-dir "${RUN_DIR}/onnx" \
    --clip-len "$CLIP_LEN" \
    --quantize-int8

echo "=== [DONE] Checkpoint: ${RUN_DIR}/best.pt | Metrics: ${RUN_DIR}/metrics.json | ONNX: ${RUN_DIR}/onnx/ ==="
