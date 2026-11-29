#!/bin/bash
# ============================================================================
# STM32N6 GENERIC BLOCK FLASHER (HOTPLUG, no BOOT1 switch required)
# ============================================================================
# Usage: flash_block_hotplug.sh <binary> <address-hex>
# Chunked download (192 KB, sector-aligned) with auto speed fallback and
# per-chunk verify. The external loader erases covered sectors on download,
# so no explicit UR-mode erase (which needs BOOT1=1) is required.

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

BIN="$1"
ADDR="$2"

if [ -z "$BIN" ] || [ -z "$ADDR" ] || [ ! -f "$BIN" ]; then
    echo "[ERROR] Usage: $0 <binary> <address-hex>  (file missing or args invalid)"
    exit 1
fi

file_size=$(stat -c%s "$BIN")
echo_info "Flashing $(basename "$BIN") ($file_size bytes) -> $ADDR (HOTPLUG chunked)"

ACTIVE_FREQ=3300
offset=0
chunk_num=0
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

while [ $offset -lt $file_size ]; do
    chunk_file="$TMP_DIR/chunk_${chunk_num}.bin"
    current_addr=$(printf "0x%08X" $((ADDR + offset)))
    dd if="$BIN" of="$chunk_file" bs=4096 skip=$((offset / 4096)) count=$((CHUNK_SIZE / 4096)) status=none
    actual=$((file_size - offset))
    [ $actual -gt $CHUNK_SIZE ] && actual=$CHUNK_SIZE
    truncate -s $actual "$chunk_file"

    chunk_ok=0
    for freq in $ACTIVE_FREQ 3300 2000 1000 500; do
        if "$PROG" -c port=SWD freq=$freq mode=HOTPLUG -el "$EL" --download "$chunk_file" "$current_addr" --verify > /dev/null 2>&1; then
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

    [ $((chunk_num % 8)) -eq 0 ] && echo_info "  [OK] chunk $chunk_num -> $current_addr"
    rm -f "$chunk_file"
    offset=$((offset + CHUNK_SIZE))
    chunk_num=$((chunk_num + 1))
done

echo_success "$(basename "$BIN") flashed and verified ($chunk_num chunks)."
