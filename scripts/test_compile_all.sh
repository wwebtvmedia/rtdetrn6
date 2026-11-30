#!/bin/bash
# ============================================================================
# test_compile_all.sh — Run All Local Evaluations + Compile STM32N6 & Android
#
# Executes:
#   1. External OOD Benchmark (NYU Depth V2 Kinect + held-out COCO val2017)
#   2. ST Edge AI 4.0 Neural-ART vs Python FP32/INT8 Parity Verification
#   3. Closed-Loop Moving Conveyor Intercept Benchmark (INT8 ONNX)
#   4. Stage-2 Export -> PC ONNX Inference Test -> ST Edge AI 4.0 Compile
#      -> Signed STM32N6570-DK Camera Firmware + Android APK
#
# Usage:
#   ./scripts/test_compile_all.sh              # Full local test + N6 + Android
#   ./scripts/test_compile_all.sh --conveyor   # Build N6 firmware with ENABLE_CONVEYOR=1
#   ./scripts/test_compile_all.sh --skip-bench # Skip NYU/COCO external bench
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

SKIP_BENCH=0
ENABLE_CONVEYOR="${ENABLE_CONVEYOR:-0}"
DO_FLASH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-bench) SKIP_BENCH=1; shift ;;
    --conveyor)   ENABLE_CONVEYOR=1; shift ;;
    --flash)      DO_FLASH=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--skip-bench] [--conveyor] [--flash]"
      exit 0
      ;;
    *) echo_error "Unknown option: $1" ;;
  esac
done

cd "$REPO_ROOT"

STAGE1_CKPT="$REPO_ROOT/remote_runs/stage1_coco/best.pt"
STAGE2_CKPT="$REPO_ROOT/remote_runs/stage2_mujoco/best.pt"
STAGE2_INT8="$REPO_ROOT/remote_runs/stage2_mujoco/export_n6/rtdetr_n6_depth_int8.onnx"

if [ "$SKIP_BENCH" = "0" ] && [ -f "$STAGE1_CKPT" ]; then
  echo_info "=== [1/4] Running External Unseen Benchmark (NYU Depth V2 Kinect + COCO val2017) ==="
  python3 -u "$REPO_ROOT/training/rtdetr_n6/eval_external_bench.py" \
    --checkpoint "$STAGE1_CKPT" \
    --out-dir "$REPO_ROOT/test_bench_unseen" \
    --score-thresh 0.22

  echo_info "=== [2/4] Running STM32N6 Neural-ART vs Python FP32/INT8 Parity Check ==="
  python3 -u "$REPO_ROOT/training/rtdetr_n6/compare_n6_vs_python.py" \
    --config "$REPO_ROOT/training/configs/rtdetr_n6_coco_depth.yaml" \
    --checkpoint "$STAGE1_CKPT" \
    --calib-dir "$REPO_ROOT/test_bench_unseen/coco_val2017_heldout/images" \
    --out-dir "$REPO_ROOT/build/n6_vs_python"
else
  echo_info "=== [1-2/4] Skipping Stage-1 external benchmarks ==="
fi

if [ -f "$STAGE2_INT8" ]; then
  echo_info "=== [3/4] Running Closed-Loop Conveyor Intercept Benchmark (Stage-2 INT8 ONNX) ==="
  python3 -u "$REPO_ROOT/training/digital_twin/conveyor_interceptor.py" \
    --config "$REPO_ROOT/training/configs/rtdetr_n6_digital_twin_finetune.yaml" \
    --model "$STAGE2_INT8" \
    --belt-speed 0.14 \
    --episodes 5 \
    --out-dir "$REPO_ROOT/build/conveyor_eval"
elif [ -f "$STAGE2_CKPT" ]; then
  echo_info "=== [3/4] Stage-2 INT8 ONNX not pre-exported yet; will test in step 4 ==="
fi

echo_info "=== [4/4] Exporting, Testing PC ONNX, Compiling STM32N6 Firmware & Building Android APK ==="
DEPLOY_ARGS=(--from local --android)
[ "$DO_FLASH" = "1" ] && DEPLOY_ARGS+=(--flash)
ENABLE_CONVEYOR="$ENABLE_CONVEYOR" bash "$SCRIPT_DIR/download_test_compile_n6.sh" "${DEPLOY_ARGS[@]}"

# If building standard tabletop mode, also smoke-check ENABLE_CONVEYOR=1 build and switch back cleanly
if [ "$ENABLE_CONVEYOR" = "0" ]; then
  echo_info "=== [VERIFY] Smoke-testing ENABLE_CONVEYOR=1 STM32N6 firmware build ==="
  ENABLE_CONVEYOR=1 bash "$SCRIPT_DIR/build_rtdetr_n6.sh"
  echo_info "=== [RESTORE] Restoring default tabletop STM32N6 firmware build (ENABLE_CONVEYOR=0) ==="
  ENABLE_CONVEYOR=0 bash "$SCRIPT_DIR/build_rtdetr_n6.sh"
fi

echo ""
echo_success "================================================================="
echo_success " LOCAL TEST + STM32N6 + ANDROID BUILD COMPLETE"
echo_info    "   STM32N6 Firmware : $REPO_ROOT/build/rtdetr_n6_cam_trusted.bin"
echo_info    "   STM32N6 Weights  : $REPO_ROOT/st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw"
echo_info    "   Android APK      : $REPO_ROOT/build/rtdetr_n6_depth_android.apk"
echo_info    "   ONNX Test Visuals: $REPO_ROOT/build/onnx_inference_test/"
[ -f "$REPO_ROOT/test_bench_unseen/benchmark_results.json" ] && \
  echo_info "   External Bench   : $REPO_ROOT/test_bench_unseen/benchmark_results.json"
[ -f "$REPO_ROOT/build/n6_vs_python/n6_vs_python_summary.json" ] && \
  echo_info "   N6 vs Python     : $REPO_ROOT/build/n6_vs_python/n6_vs_python_summary.json"
[ -d "$REPO_ROOT/build/conveyor_eval" ] && \
  echo_info "   Conveyor Eval    : $REPO_ROOT/build/conveyor_eval/"
echo_success "================================================================="
