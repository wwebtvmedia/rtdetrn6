#!/bin/bash
# ============================================================================
# build_rtdetr_n6.sh — Compile & Sign STM32N6 RT-DETR + Camera + Depth Firmware
#
# Prerequisites:
#   Run `python3 training/rtdetr_n6/export_n6.py --compile-stedgeai --sync-firmware ...`
#   first so `st_ai_output_rtdetr_n6/` and `stm32n6_app/App/robot_calib.h` exist.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi}"
RTDETR_STAI_DIR="${RTDETR_STAI_DIR:-$PROJECT_ROOT/st_ai_output_rtdetr_n6}"
ENABLE_CONVEYOR="${ENABLE_CONVEYOR:-0}"

[ -f "$RTDETR_STAI_DIR/rtdetr_n6.c" ] || echo_error "Missing $RTDETR_STAI_DIR/rtdetr_n6.c — run export_n6.py --compile-stedgeai --sync-firmware first."

echo_info "Compiling STM32N6 RT-DETR + Camera + Depth firmware (ENABLE_CONVEYOR=$ENABLE_CONVEYOR)..."
make -C "$APP_DIR" \
    APP_MODE=rtdetr \
    ENABLE_CONVEYOR="$ENABLE_CONVEYOR" \
    STM32CUBE_DIR="$STM32CUBE_DIR" \
    TOOLCHAIN_DIR="$TOOLCHAIN_DIR" \
    RTDETR_STAI_DIR="$RTDETR_STAI_DIR" \
    -j"$(nproc)"

mkdir -p "$PROJECT_ROOT/build"
"$SCRIPT_DIR/stm32n6_sign.sh" "$APP_DIR/build/rtdetr_n6_cam.bin" "$PROJECT_ROOT/build/rtdetr_n6_cam_trusted.bin" fsbl

echo_success "Firmware built & signed:"
echo_info "  App (flash @ 0x70100000): $PROJECT_ROOT/build/rtdetr_n6_cam_trusted.bin"
echo_info "  Weights (flash @ 0x71000000): $RTDETR_STAI_DIR/rtdetr_n6_atonbuf.xSPI2.raw"
echo_info "  FSBL (flash @ 0x70000000): $PROJECT_ROOT/firmware/Template_XIP_FSBL_trusted.bin"
