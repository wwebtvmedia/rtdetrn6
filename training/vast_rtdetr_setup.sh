#!/bin/bash
# ============================================================================
# vast_rtdetr_setup.sh — Provision a Vast.ai GPU box for RT-DETR-N6-Depth
#
# Usage (on Vast.ai instance):
#   bash training/vast_rtdetr_setup.sh [--val-only]
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COCO_ROOT="${COCO_ROOT:-/workspace/datasets/coco2017}"
VAL_ONLY="${1:-}"

echo "======================================================================"
echo "  RT-DETR-N6-Depth — Vast.ai Environment & COCO 2017 Setup"
echo "======================================================================"

echo "[1/3] Installing system utilities (tmux, aria2, unzip, rsync)..."
apt-get update -qq
apt-get install -y -qq git tmux aria2 unzip rsync libgl1 libglib2.0-0 || true

echo "[2/3] Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r "$SCRIPT_DIR/requirements_rtdetr.txt"

echo "[3/3] Downloading COCO 2017 into $COCO_ROOT..."
mkdir -p "$COCO_ROOT"
if [ "$VAL_ONLY" = "--val-only" ]; then
    python3 "$SCRIPT_DIR/rtdetr_n6/download_coco.py" --out "$COCO_ROOT" --val-only
else
    python3 "$SCRIPT_DIR/rtdetr_n6/download_coco.py" --out "$COCO_ROOT"
fi

echo "[OK] Vast.ai setup complete!"
nvidia-smi || true
