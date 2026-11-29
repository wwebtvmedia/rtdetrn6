#!/bin/bash
# ============================================================================
# STM32N6 ROBUST APP FLASH UTILITY WITH AUTO SPEED ADAPTATION & VERIFICATION
# ============================================================================
# Flashes the application binary to 0x70100000 with auto-fallback on SWD speed.

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

APP_BIN="$PROJECT_ROOT/build/sb_display_trusted.bin"

if [ ! -f "$APP_BIN" ]; then
    echo_error "Binary not found: $APP_BIN (Run ./build_and_sign.sh first)"
fi

file_size=$(stat -c%s "$APP_BIN")
echo_info "Flashing Application ($file_size bytes) to $ADDR_APP with verification..."

SECTOR_SIZE=65536
app_off=$((ADDR_APP - 0x70000000))
first_sector=$((app_off / SECTOR_SIZE))
last_sector=$(((app_off + file_size - 1) / SECTOR_SIZE))
weights_sector=$(((ADDR_WEIGHTS - 0x70000000) / SECTOR_SIZE))

if [ $last_sector -ge $weights_sector ]; then
    echo_error "App image ($file_size bytes) overruns the weights region at $ADDR_WEIGHTS (sector $weights_sector). Rebuild smaller."
fi

# Chunked download with automatic on-demand sector erase
ACTIVE_FREQ=3300
ACTIVE_MODE=HOTPLUG

# Chunked Flashing with verification and speed retry
offset=0
chunk_num=0
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

while [ $offset -lt $file_size ]; do
    chunk_file="$TMP_DIR/chunk_${chunk_num}.bin"
    current_addr=$(printf "0x%08X" $((ADDR_APP + offset)))
    dd if="$APP_BIN" of="$chunk_file" bs=1 skip=$offset count=$CHUNK_SIZE status=none
    
    chunk_ok=0
    for freq in $ACTIVE_FREQ 3300 2000 1000 500; do
        if "$PROG" -c port=SWD freq=$freq mode=HOTPLUG -el "$EL" --download "$chunk_file" "$current_addr" --verify > /dev/null 2>&1; then
            echo_info "  [OK] Chunk $chunk_num -> $current_addr (verified @ ${freq} kHz mode=HOTPLUG)"
            chunk_ok=1
            ACTIVE_FREQ=$freq
            break
        fi
        sleep 0.2
    done
    
    if [ $chunk_ok -eq 0 ]; then
        echo_error "Flash failed at chunk $chunk_num (@ $current_addr) after all speed retries!"
        exit 1
    fi
    
    rm -f "$chunk_file"
    offset=$((offset + CHUNK_SIZE))
    chunk_num=$((chunk_num + 1))
done

echo_success "Application flashed and verified successfully!"
