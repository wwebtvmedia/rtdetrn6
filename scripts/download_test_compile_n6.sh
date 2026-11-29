#!/bin/bash
# ============================================================================
# download_test_compile_n6.sh — End-to-End Download -> ONNX FP32/INT8 Export
#                               -> ONNX Inference Test (PC / Webcam)
#                               -> ST Edge AI 4.0 Compile -> STM32N6 Firmware
#                               -> Optional STM32N6570-DK Flash
#
# Usage examples:
#   # 1. Pull latest from Vast.ai, export ONNX, run headless inference test, compile N6 firmware:
#   ./scripts/download_test_compile_n6.sh --from vast
#
#   # 2. Download from Hugging Face Hub, test live on PC webcam (/dev/video0), compile N6:
#   ./scripts/download_test_compile_n6.sh --from hf --live
#
#   # 3. Use already-pulled local checkpoint, test on a specific image/video, compile N6:
#   ./scripts/download_test_compile_n6.sh --from local --source /path/to/test.jpg
#
#   # 4. Full pipeline + flash STM32N6570-DK board over ST-LINK SWD:
#   ./scripts/download_test_compile_n6.sh --from vast --flash
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

# Defaults
SOURCE_MODE="vast"          # vast | hf | local
HF_REPO_ID="${HF_REPO_ID:-webtvmedianet/rtdetr-n6-depth-robot}"
VAST_HOST="${VAST_HOST:-ssh4.vast.ai}"
VAST_PORT="${VAST_PORT:-25970}"
VAST_INSTANCE_ID="${VAST_INSTANCE_ID:-63160385}"
LOCAL_RUNS="$REPO_ROOT/remote_runs"
EXPORT_DIR="$REPO_ROOT/build/rtdetr_n6_export"
INFER_OUT_DIR="$REPO_ROOT/build/onnx_inference_test"
CHECKPOINT=""
CONFIG=""
CALIB_DIR=""
CALIB_SAMPLES=32
INFER_SOURCE="auto"         # auto | 0 (webcam) | path to image/dir/video
LIVE_GUI=0
MAX_FRAMES=6
SCORE_THRESH="0.25"
SKIP_INFER=0
SKIP_N6_COMPILE=0
DO_FLASH=0
DO_ANDROID=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --from <vast|hf|local>    Where to fetch best.pt (default: vast)
  --hf-repo <repo_id>       Hugging Face repo (default: $HF_REPO_ID)
  --checkpoint <path>       Explicit local .pt checkpoint (overrides auto Stage2/Stage1)
  --config <yaml>           Explicit model config YAML
  --calib-dir <dir>         Real calibration images folder for Static INT8 QDQ
  --calib-samples <N>       Number of INT8 calibration samples (default: 32)
  --source <auto|0|path>    ONNX inference input: 'auto', webcam '0', image/dir/video
  --live                    Run interactive OpenCV webcam test (sets --source 0)
  --max-frames <N>          Max frames in headless ONNX test (default: 6)
  --score-thresh <float>    Detection score threshold (default: 0.25)
  --skip-infer              Skip PC ONNX inference test
  --skip-n6                 Skip ST Edge AI 4.0 + STM32N6 firmware compilation
  --android                 Also bundle INT8 ONNX & build Android camera/video-fusion APK
  --flash                   Flash FSBL + NPU weights + signed firmware to STM32N6570-DK
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) SOURCE_MODE="$2"; shift 2 ;;
    --hf-repo) HF_REPO_ID="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --calib-dir) CALIB_DIR="$2"; shift 2 ;;
    --calib-samples) CALIB_SAMPLES="$2"; shift 2 ;;
    --source) INFER_SOURCE="$2"; shift 2 ;;
    --live) LIVE_GUI=1; [ "$INFER_SOURCE" = "auto" ] && INFER_SOURCE="0"; shift ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --score-thresh) SCORE_THRESH="$2"; shift 2 ;;
    --skip-infer) SKIP_INFER=1; shift ;;
    --skip-n6) SKIP_N6_COMPILE=1; shift ;;
    --android) DO_ANDROID=1; shift ;;
    --flash) DO_FLASH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo_error "Unknown option: $1" ;;
  esac
done

# ============================================================================
# STEP 1: DOWNLOAD CHECKPOINT (Vast.ai / Hugging Face / Local)
# ============================================================================
echo_info "=== [STEP 1/5] Acquiring trained checkpoint (source=$SOURCE_MODE) ==="
mkdir -p "$LOCAL_RUNS" "$EXPORT_DIR" "$INFER_OUT_DIR"

case "$SOURCE_MODE" in
  vast)
    python3 "$REPO_ROOT/training/rtdetr_n6/monitor_and_pull_vast.py" \
      --host "$VAST_HOST" --port "$VAST_PORT" --instance-id "$VAST_INSTANCE_ID" \
      --local-root "$LOCAL_RUNS" --once
    ;;
  hf)
    echo_info "Downloading from Hugging Face Hub: https://huggingface.co/$HF_REPO_ID"
    python3 - "$HF_REPO_ID" "$LOCAL_RUNS" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo_id, local_dir = sys.argv[1], sys.argv[2]
path = snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
print(f"[HF][OK] Downloaded snapshot to {path}")
PYEOF
    ;;
  local)
    echo_info "Using existing local checkpoints in $LOCAL_RUNS"
    ;;
  *)
    echo_error "Invalid --from value '$SOURCE_MODE' (expected: vast | hf | local)"
    ;;
esac

# Auto-pick best available checkpoint (Stage 2 MuJoCo preferred over Stage 1 COCO)
if [ -z "$CHECKPOINT" ]; then
  if [ -f "$LOCAL_RUNS/stage2_mujoco/best.pt" ]; then
    CHECKPOINT="$LOCAL_RUNS/stage2_mujoco/best.pt"
    [ -z "$CONFIG" ] && CONFIG="$REPO_ROOT/training/configs/rtdetr_n6_digital_twin_finetune.yaml"
    STAGE_TAG="stage2_mujoco"
  elif [ -f "$LOCAL_RUNS/stage1_coco/best.pt" ]; then
    CHECKPOINT="$LOCAL_RUNS/stage1_coco/best.pt"
    [ -z "$CONFIG" ] && CONFIG="$REPO_ROOT/training/configs/rtdetr_n6_coco_depth.yaml"
    STAGE_TAG="stage1_coco"
  else
    echo_error "No checkpoint found under $LOCAL_RUNS/{stage2_mujoco,stage1_coco}/best.pt. Pass --checkpoint <path>."
  fi
else
  STAGE_TAG="custom"
  [ -z "$CONFIG" ] && CONFIG="$REPO_ROOT/training/configs/rtdetr_n6_coco_depth.yaml"
fi

echo_success "Selected checkpoint ($STAGE_TAG): $CHECKPOINT"
echo_info    "Selected config: $CONFIG"

# ============================================================================
# STEP 2: EXPORT FP32 ONNX + STATIC INT8 QDQ ONNX (+ OPTIONAL ST EDGE AI 4.0)
# ============================================================================
echo_info "=== [STEP 2/5] Exporting FP32 & Static INT8 QDQ ONNX (+ Parity Check) ==="

EXPORT_ARGS=(
  --config "$CONFIG"
  --checkpoint "$CHECKPOINT"
  --out-dir "$EXPORT_DIR"
  --calib-samples "$CALIB_SAMPLES"
)

if [ -n "$CALIB_DIR" ] && [ -d "$CALIB_DIR" ]; then
  EXPORT_ARGS+=(--calib-dir "$CALIB_DIR")
else
  EXPORT_ARGS+=(--synthetic-calib)
fi

if [ "$SKIP_N6_COMPILE" = "0" ]; then
  EXPORT_ARGS+=(--compile-stedgeai --sync-firmware)
fi

python3 -u "$REPO_ROOT/training/rtdetr_n6/export_n6.py" "${EXPORT_ARGS[@]}"

FP32_ONNX="$EXPORT_DIR/rtdetr_n6_depth_fp32.onnx"
INT8_ONNX="$EXPORT_DIR/rtdetr_n6_depth_int8.onnx"
[ -f "$INT8_ONNX" ] || echo_error "Expected INT8 QDQ ONNX missing: $INT8_ONNX"

# ============================================================================
# STEP 3: PC ONNX INFERENCE TEST (EXACT SAME INT8 QDQ GRAPH AS STM32N6)
# ============================================================================
if [ "$SKIP_INFER" = "0" ]; then
  echo_info "=== [STEP 3/5] Running PC ONNX Inference Test (INT8 QDQ vs FP32 Parity + FPS) ==="

  TEST_SRC="$INFER_SOURCE"
  if [ "$TEST_SRC" = "auto" ]; then
    # Prefer real pulled sample images if present, else synthesize clean test inputs
    if [ -d "$LOCAL_RUNS/$STAGE_TAG/samples" ] && [ -n "$(ls -A "$LOCAL_RUNS/$STAGE_TAG/samples"/*.png 2>/dev/null || true)" ]; then
      TEST_SRC="$LOCAL_RUNS/$STAGE_TAG/samples"
    else
      SYNTH_DIR="$INFER_OUT_DIR/test_inputs"
      mkdir -p "$SYNTH_DIR"
      python3 - "$SYNTH_DIR" <<'PYEOF'
import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

out = Path(sys.argv[1])
for i in range(4):
    img = Image.new("RGB", (320, 240), (210 - i * 12, 205 - i * 10, 195 - i * 8))
    d = ImageDraw.Draw(img)
    # Draw tabletop surface + graspable geometric objects
    d.rectangle([0, 130, 320, 240], fill=(165, 130, 95))
    d.rectangle([45 + i * 25, 90, 95 + i * 25, 175], fill=(40, 120, 210), outline=(20, 40, 80), width=2)
    d.ellipse([175 - i * 12, 115, 245 - i * 12, 185], fill=(215, 65, 55), outline=(90, 20, 20), width=2)
    img.save(out / f"tabletop_{i:02d}.png")
print(f"[INFO] Generated 4 synthetic tabletop test images in {out}")
PYEOF
      TEST_SRC="$SYNTH_DIR"
    fi
  fi

  INFER_ARGS=(
    --config "$CONFIG"
    --model "$INT8_ONNX"
    --compare-fp32 "$FP32_ONNX"
    --source "$TEST_SRC"
    --score-thresh "$SCORE_THRESH"
    --save-dir "$INFER_OUT_DIR"
  )

  if [ "$LIVE_GUI" = "0" ]; then
    INFER_ARGS+=(--headless --max-frames "$MAX_FRAMES")
  fi

  python3 -u "$REPO_ROOT/training/rtdetr_n6/test_camera_pc.py" "${INFER_ARGS[@]}"
  echo_success "ONNX inference test complete! Outputs saved in $INFER_OUT_DIR"
else
  echo_info "=== [STEP 3/5] Skipping PC ONNX inference test (--skip-infer) ==="
fi

# ============================================================================
# STEP 4: STM32N6 CAMERA FIRMWARE COMPILATION & SIGNING
# ============================================================================
if [ "$SKIP_N6_COMPILE" = "0" ]; then
  echo_info "=== [STEP 4/5] Building & Signing STM32N6570-DK Camera Firmware ==="
  bash "$SCRIPT_DIR/build_rtdetr_n6.sh"
else
  echo_info "=== [STEP 4/5] Skipping STM32N6 build (--skip-n6) ==="
fi

# ============================================================================
# STEP 5: OPTIONAL FLASH TO STM32N6570-DK (224 KB CHUNKED WORKAROUND)
# ============================================================================
if [ "$DO_FLASH" = "1" ]; then
  echo_info "=== [STEP 5/5] Flashing STM32N6570-DK (FSBL + App + NPU Weights) ==="
  FSBL_BIN="$REPO_ROOT/firmware/Template_XIP_FSBL_trusted.bin"
  APP_BIN="$REPO_ROOT/build/rtdetr_n6_cam_trusted.bin"
  WEIGHTS_BIN="$REPO_ROOT/st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw"

  [ -f "$FSBL_BIN" ]    || echo_error "Missing FSBL: $FSBL_BIN"
  [ -f "$APP_BIN" ]     || echo_error "Missing signed app: $APP_BIN"
  [ -f "$WEIGHTS_BIN" ] || echo_error "Missing NPU weights: $WEIGHTS_BIN"

  TMP_FLASH="$(mktemp -d)"
  trap 'rm -rf "$TMP_FLASH"' EXIT

  flash_chunked_n6() {
    local file="$1"
    local start_addr="$2"
    local label="$3"
    local file_size
    file_size=$(stat -c%s "$file")
    echo_info "Flashing $label ($file_size bytes) @ $start_addr in $((CHUNK_SIZE / 1024)) KB chunks..."
    local offset=0
    local idx=0
    while [ "$offset" -lt "$file_size" ]; do
      local cfile="$TMP_FLASH/chunk_${idx}.bin"
      local caddr
      caddr=$(printf "0x%08X" $((start_addr + offset)))
      dd if="$file" of="$cfile" bs=1 skip="$offset" count="$CHUNK_SIZE" status=none
      "$PROG" -c port=SWD freq=4000 mode=Normal -el "$EL" --download "$cfile" "$caddr" --verify --skipErase > /dev/null
      rm -f "$cfile"
      offset=$((offset + CHUNK_SIZE))
      idx=$((idx + 1))
    done
    echo_success "Flashed $label cleanly ($idx chunks)."
  }

  echo_info "Mass-erasing external XSPI2 NOR flash..."
  "$PROG" -c port=SWD freq=4000 mode=Normal -el "$EL" -e all > /dev/null
  flash_chunked_n6 "$FSBL_BIN"    "$ADDR_FSBL"    "FSBL"
  flash_chunked_n6 "$APP_BIN"     "$ADDR_APP"     "RT-DETR Camera App"
  flash_chunked_n6 "$WEIGHTS_BIN" "$ADDR_WEIGHTS" "RT-DETR NPU Weights"
  echo_success "STM32N6570-DK flashed! Switch BOOT1=L and reset board to run live camera + NPU."
else
  echo_info "=== [STEP 5/5] Flash skipped (pass --flash to program STM32N6570-DK) ==="
fi

if [ "$DO_ANDROID" = "1" ]; then
  echo_info "=== [ANDROID] Building Android Camera + Video Fusion APK with latest INT8 ONNX ==="
  bash "$SCRIPT_DIR/build_android_apk.sh" --onnx "$INT8_ONNX"
fi

echo ""
echo_success "================================================================="
echo_success " ALL DONE! Generated Artifacts:"
echo_info    "   Checkpoint  : $CHECKPOINT"
echo_info    "   FP32 ONNX   : $FP32_ONNX"
echo_info    "   INT8 ONNX   : $INT8_ONNX"
[ -d "$INFER_OUT_DIR" ] && echo_info "   ONNX Test   : $INFER_OUT_DIR"
[ -f "$REPO_ROOT/st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw" ] && \
  echo_info "   NPU Weights : $REPO_ROOT/st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw"
[ -f "$REPO_ROOT/build/rtdetr_n6_cam_trusted.bin" ] && \
  echo_info "   N6 Firmware : $REPO_ROOT/build/rtdetr_n6_cam_trusted.bin"
[ -f "$REPO_ROOT/build/rtdetr_n6_depth_android.apk" ] && \
  echo_info "   Android APK : $REPO_ROOT/build/rtdetr_n6_depth_android.apk"
echo_success "================================================================="
