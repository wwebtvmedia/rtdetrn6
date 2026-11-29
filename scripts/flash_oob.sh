#!/bin/bash
set -e

# --- 1. CONFIGURATION ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

ADDR_START="0x70000000"
FILE="workspace/oob/STM32N6570-DK_OoB.bin"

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
        local chunk_file="chunk_oob_${chunk_num}.bin"
        local current_addr=$(printf "0x%08X" $((start_addr + offset)))
        
        # Extract chunk
        dd if="$file" of="$chunk_file" bs=1 skip=$offset count=$CHUNK_SIZE status=none
        
        echo_info "  Chunk $chunk_num: $current_addr ($(stat -c%s "$chunk_file") bytes)"
        
        # Flash chunk (skip erase since we did mass erase)
        "$PROG" -c port=SWD freq=4000 mode=Normal -el "$EL" --download "$chunk_file" "$current_addr" --verify --skipErase > /dev/null
        
        rm "$chunk_file"
        offset=$((offset + CHUNK_SIZE))
        chunk_num=$((chunk_num + 1))
    done
}

# --- 3. FLASHING ---
echo_info "Preparing to flash OoB Demo."
echo_info "IMPORTANT: Board must be in Development Boot Mode (BOOT1=1)."

# Step 1: Mass Erase (already done, but let's include it for completeness if needed)
# echo_info "Step 1: Erasing full flash (Mass Erase)..."
# "$PROG" -c port=SWD freq=1000 mode=Normal -el "$EL" -e all
# echo_success "Flash erased."

# Step 2: Flash in chunks
flash_chunked "$FILE" "$ADDR_START" "OoB Demo"

echo_success "Flashing complete!"
echo_info "To run: Flip BOOT1 back to XIP position (L/0) and press the NRST button."
