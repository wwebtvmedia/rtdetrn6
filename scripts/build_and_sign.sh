#!/bin/bash
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# ============================================================================
# STM32N6 BUILD & SIGN UTILITY
# ============================================================================
# This script compiles the application and generates the signed 'trusted' 
# binary required by the STM32N6 bootloader.

# --- PATHS (Adjust if needed) ---
PROJECT_ROOT=$(pwd)
STM32CUBE_DIR="/home/pc/sby/STM32CubeN6"
TOOLCHAIN_DIR="/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi"
STAI_DIR="$PROJECT_ROOT/st_ai_output"
APP_DIR="$PROJECT_ROOT/stm32n6_app"

# Helper for colors
echo_info()    { echo -e "\033[1;34m[INFO]\033[0m $1"; }
echo_success() { echo -e "\033[1;32m[SUCCESS]\033[0m $1"; }
echo_error()   { echo -e "\033[1;31m[ERROR]\033[0m $1"; }

# 1. Compile
echo_info "Compiling application in $APP_DIR..."
cd "$APP_DIR" || exit 1
# Optional: make clean
# make clean

make \
    STM32CUBE_DIR="$STM32CUBE_DIR" \
    TOOLCHAIN_DIR="$TOOLCHAIN_DIR" \
    STAI_DIR="$STAI_DIR" \
    -j$(nproc)

if [ $? -ne 0 ]; then
    echo_error "Compilation failed."
    exit 1
fi
echo_success "Application compiled successfully."

# 2. Sign
echo_info "Signing binary..."
cd "$PROJECT_ROOT" || exit 1
"$SCRIPT_DIR/stm32n6_sign.sh" "$APP_DIR/build/sb_display.bin" "$PROJECT_ROOT/build/sb_display_trusted.bin" fsbl

if [ -f "$PROJECT_ROOT/build/sb_display_trusted.bin" ]; then
    echo_success "Signed binary generated: build/sb_display_trusted.bin"
    echo_info "Binary size: $(stat -c%s "$PROJECT_ROOT/build/sb_display_trusted.bin") bytes"
else
    echo_error "Signing failed."
    exit 1
fi
