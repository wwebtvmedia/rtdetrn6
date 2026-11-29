#!/bin/bash
# ============================================================================
# STM32N6 FLASH & ERASE SCRIPT (BUG WORKAROUND VERSION)
# ============================================================================
# This script erases the external XSPI flash and then flashes the signed 
# binaries (FSBL, Weights, and Application).
#
# WORKAROUND: STM32CubeProgrammer/External Loader for STM32N6 has a bug where
# writes larger than 0x38400 (225 KB) cause data mirroring/corruption.
# This script flashes in 224 KB chunks to avoid this.
# ============================================================================

set -e # Exit on error

# --- 1. CONFIGURATION ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

BUILD_DIR="$PROJECT_ROOT/build"

FSBL_SIGNED="$BUILD_DIR/Template_XIP_FSBL_trusted.bin"
APP_SIGNED="$BUILD_DIR/sb_display_trusted.bin"
WEIGHTS="$STAI_OUTPUT/network_data.bin"

# Chunk staging dir — auto-removed on exit so an interrupted run does not
# leave chunk_*.bin files scattered in the repo root.
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

# --- 2. HELPERS ---
flash_chunked() {
    local file=$1
    local start_addr=$2
    local label=$3
    
    local file_size=$(stat -c%s "$file")
    echo_info "Flashing $label ($file_size bytes) to $start_addr in chunks..."
    
    local offset=0
    local chunk_num=0
    while [ $offset -lt $file_size ]; do
        local chunk_file="$TMP_DIR/chunk_${chunk_num}.bin"
        local current_addr=$(printf "0x%08X" $((start_addr + offset)))
        
        # Extract chunk
        dd if="$file" of="$chunk_file" bs=1 skip=$offset count=$CHUNK_SIZE status=none
        
        echo_info "  Chunk $chunk_num: $current_addr ($(stat -c%s "$chunk_file") bytes)"
        
        # Flash chunk (skip erase for all but potentially the first, but we did a mass erase anyway)
        # Using --skipErase to avoid re-erasing sectors we just wrote
        "$PROG" -c port=SWD freq=4000 mode=Normal -el "$EL" --download "$chunk_file" "$current_addr" --verify --skipErase > /dev/null
        
        rm "$chunk_file"
        offset=$((offset + CHUNK_SIZE))
        chunk_num=$((chunk_num + 1))
    done
}

# --- 3. PREREQUISITES CHECK ---
echo_info "Checking prerequisites..."
[ -f "$PROG" ] || echo_error "STM32_Programmer_CLI not found at $PROG"
[ -f "$EL" ] || echo_error "External loader not found at $EL"
[ -f "$FSBL_SIGNED" ] || echo_error "FSBL binary not found at $FSBL_SIGNED."
[ -f "$APP_SIGNED" ] || echo_error "Application binary not found at $APP_SIGNED."
[ -f "$WEIGHTS" ] || echo_error "Weights binary not found at $WEIGHTS."

# --- 3b. LAYOUT SANITY ---
# Each signed image must fit entirely before the next region begins, or the
# chunked writes below will spill into the following component.
fsbl_size=$(stat -c%s "$FSBL_SIGNED")
app_size=$(stat -c%s "$APP_SIGNED")
if [ $((ADDR_FSBL + fsbl_size)) -gt $((ADDR_APP)) ]; then
    echo_error "FSBL ($fsbl_size bytes) overruns the app region at $ADDR_APP."
fi
if [ $((ADDR_APP + app_size)) -gt $((ADDR_WEIGHTS)) ]; then
    echo_error "App image ($app_size bytes) overruns the weights region at $ADDR_WEIGHTS."
fi

# --- 4. FLASHING ---
echo_info "Preparing to erase and flash STM32N6570-DK external XSPI flash."
echo_info "IMPORTANT: Board must be in Development Boot Mode (BOOT1=1)."
read -p "Press Enter once the board is in dev boot mode (or Ctrl+C to cancel)..."

# Step 1: Mass Erase
echo_info "Step 1: Erasing full flash (Mass Erase)..."
"$PROG" -c port=SWD freq=4000 mode=Normal -el "$EL" -e all
echo_success "Flash erased."

# Step 2: Flash FSBL (usually small enough to flash in one go, but we use chunked for safety)
flash_chunked "$FSBL_SIGNED" "$ADDR_FSBL" "FSBL"

# Step 3: Flash Application
flash_chunked "$APP_SIGNED" "$ADDR_APP" "Application"

# Step 4: Flash Weights
flash_chunked "$WEIGHTS" "$ADDR_WEIGHTS" "Weights"

echo_success "Flashing complete!"
echo_info "To run: Flip BOOT1 back to XIP position and press the NRST button."
