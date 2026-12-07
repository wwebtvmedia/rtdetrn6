#!/bin/bash
# ============================================================================
# rtdetr_n6_dev.sh — Compile, Deploy (Flash), and Debug STM32N6 RT-DETR App
#
# Usage:
#   ./scripts/rtdetr_n6_dev.sh compile              Build & sign rtdetr_n6_cam_trusted.bin
#   ./scripts/rtdetr_n6_dev.sh deploy [--all|--app-only]
#                                                   Flash NPU weights @ 0x71000000 + app @ 0x70100000
#                                                   (--all also flashes FSBL; --app-only skips weights)
#   ./scripts/rtdetr_n6_dev.sh debug [uart [secs]]  Reset & capture UART (default 10s)
#   ./scripts/rtdetr_n6_dev.sh debug regs           Hot-plug SWD & decode fault/PC via rtdetr_n6_cam.elf
#   ./scripts/rtdetr_n6_dev.sh debug reset          Pulse hardware reset
#   ./scripts/rtdetr_n6_dev.sh all                  Compile + Deploy (prompts for BOOT1=1/0) + UART debug
#
# Environment overrides:
#   BOARD_REV=CR4|CR5 (default CR4), ENABLE_CONVEYOR=0|1 (default 0)
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi}"
ADDR2LINE="$TOOLCHAIN_DIR/bin/arm-none-eabi-addr2line"
APP_ELF="$APP_DIR/build/rtdetr_n6_cam.elf"
APP_BIN="$PROJECT_ROOT/build/rtdetr_n6_cam_trusted.bin"
FSBL_BIN="$PROJECT_ROOT/firmware/Template_XIP_FSBL_trusted.bin"
WEIGHTS_BIN="$PROJECT_ROOT/st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw"

flash_chunked_ur() {
    local file="$1"
    local start_addr="$2"
    local label="$3"
    [ -f "$file" ] || echo_error "Missing $label binary: $file"

    local file_size
    file_size=$(stat -c%s "$file")
    echo_info "Flashing $label ($file_size bytes) -> $start_addr (192 KB chunks, mode=UR)..."

    local tmp_dir
    tmp_dir=$(mktemp -d)
    trap "rm -rf '$tmp_dir'; trap - RETURN" RETURN

    local offset=0
    local chunk_num=0
    while [ "$offset" -lt "$file_size" ]; do
        local chunk_file="$tmp_dir/chunk_${chunk_num}.bin"
        local current_addr
        current_addr=$(printf "0x%08X" $((start_addr + offset)))
        dd if="$file" of="$chunk_file" bs="$CHUNK_SIZE" skip="$chunk_num" count=1 status=none

        local ok=0
        for freq in 4000 2000 1000 500; do
            if "$PROG" -c port=SWD freq="$freq" mode=UR -el "$EL" --download "$chunk_file" "$current_addr" --verify > /dev/null 2>&1; then
                echo_info "  [OK] Chunk $chunk_num -> $current_addr (@ ${freq} kHz)"
                ok=1
                break
            fi
            sleep 0.2
        done
        [ "$ok" -eq 1 ] || echo_error "Flash failed at chunk $chunk_num (@ $current_addr). Ensure BOOT1=1 (SW1 Pin 2 ON) + NRST."

        rm -f "$chunk_file"
        offset=$((offset + CHUNK_SIZE))
        chunk_num=$((chunk_num + 1))
    done
    echo_success "$label flashed & verified ($chunk_num chunks)."
}

cmd_compile() {
    BOARD_REV="${BOARD_REV:-CR4}" ENABLE_CONVEYOR="${ENABLE_CONVEYOR:-0}" \
        "$SCRIPT_DIR/build_rtdetr_n6.sh"
}

cmd_deploy() {
    local flash_fsbl=0
    local flash_weights=1
    case "${1:-}" in
        --all)
            flash_fsbl=1
            ;;
        --app-only)
            flash_weights=0
            ;;
        "")
            ;;
        *)
            echo_error "Unknown deploy option: $1 (expected --all or --app-only)"
            ;;
    esac

    if [ "$flash_fsbl" -eq 1 ]; then
        flash_chunked_ur "$FSBL_BIN" "$ADDR_FSBL" "FSBL"
    fi
    if [ "$flash_weights" -eq 1 ]; then
        flash_chunked_ur "$WEIGHTS_BIN" "$ADDR_WEIGHTS" "NPU Weights"
    fi
    flash_chunked_ur "$APP_BIN" "$ADDR_APP" "RT-DETR Camera App"
    "$SCRIPT_DIR/n6_check_flash.sh"
}

cmd_debug() {
    local mode="${1:-uart}"
    case "$mode" in
        uart)
            local secs="${2:-10}"
            "$SCRIPT_DIR/n6_fault.sh" uart "$secs"
            ;;
        regs)
            local cr
            cr=$("$PROG" -c port=SWD mode=HOTPLUG --coreReg 2>&1 | sed 's/\x1b\[[0-9;]*m//g' || true)
            if ! echo "$cr" | grep -qE '^PC '; then
                echo "$cr" | grep -iE 'error|fail|st-link' | head -n 5 || true
                echo_error "Failed to read core registers over SWD."
            fi
            echo "$cr" | grep -E '^(PC|LR|SP|XPSR) '
            if [ -f "$APP_ELF" ] && [ -x "$ADDR2LINE" ]; then
                local pc lr
                pc=$(echo "$cr" | awk '/^PC /{print $3}')
                lr=$(echo "$cr" | awk '/^LR /{print $3}')
                echo_info "PC -> $("$ADDR2LINE" -e "$APP_ELF" -f -i "$pc" 2>/dev/null | tr '\n' ' ')"
                echo_info "LR -> $("$ADDR2LINE" -e "$APP_ELF" -f -i "$lr" 2>/dev/null | tr '\n' ' ')"
            fi
            "$SCRIPT_DIR/n6_fault.sh" regs | grep -A 20 "System Control Block" || true
            ;;
        reset)
            "$SCRIPT_DIR/n6_debug.sh" reset
            ;;
        *)
            echo "Usage: $0 debug {uart [secs]|regs|reset}"
            exit 1
            ;;
    esac
}

case "${1:-help}" in
    compile)
        cmd_compile
        ;;
    deploy)
        cmd_deploy "${2:-}"
        ;;
    debug)
        shift
        cmd_debug "$@"
        ;;
    all)
        cmd_compile
        echo_info "Switch BOOT1=1 (SW1 Pin 2 ON), press NRST, then press Enter to flash..."
        read -r _
        cmd_deploy "${2:-}"
        echo_info "Switch BOOT1=0 (SW1 Pin 2 OFF), press NRST, then press Enter to capture UART..."
        read -r _
        cmd_debug uart 10
        ;;
    *)
        sed -n '2,15p' "$0"
        exit 1
        ;;
esac
