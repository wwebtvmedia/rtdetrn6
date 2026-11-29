#!/bin/bash
# ============================================================================
# flash_hybrid.sh — flash the STM32N6 hybrid build (HYBRID_DEPLOYMENT_PLAN.md).
#
# Layout:
#   0x70000000  FSBL    (Template_XIP_FSBL_trusted.bin)
#   0x70100000  App     (sb_display_trusted.bin — 3 conv nets + 2 C attentions)
#   0x71000000  netA weights (NPU)  neta_atonbuf.xSPI2.raw   (~8.6 MB)
#   0x71900000  netB weights (NPU)  netb_atonbuf.xSPI2.raw   (~2.8 MB)
#   0x71C00000  netC weights (NPU)  netc_atonbuf.xSPI2.raw   (~1.3 MB)
#   0x71D40000  drift weights       drift_weights.bin        (~30 MB, live drift)
#   0x73B00000  netA weights (SW)   netasw_data.bin          (~8.6 MB)
#   0x74400000  netB weights (SW)   netbsw_data.bin          (~2.8 MB)
#   0x74700000  netC weights (SW)   netcsw_data.bin          (~1.3 MB)
# NPU/drift addresses match NET{A,B,C}_WEIGHTS_ADDR / DRIFT_WEIGHTS_ADDR and the
# SW addresses match NET{A,B,C}SW_WEIGHTS_ADDR in app_ai_display.c. The runtime
# selects the NPU(ATON) or SW backend per s_use_aton (USER1 very-long-press);
# both weight sets are resident, so no reflash is needed to switch.
# Flashing uses mode=UR (under reset) so erase/program don't fight a running app.
# ============================================================================
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

CHUNK=196608                       # 192 KB = 3 x 64KB NOR sectors (sector-aligned & below 225KB limit!)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

flash_blob() {
    local file="$1" addr="$2" label="$3"
    [ -f "$file" ] || echo_error "missing $file"
    local size; size=$(stat -c%s "$file")
    local total_chunks=$(( (size + CHUNK - 1) / CHUNK ))
    echo_info "$label: $(basename "$file") ($size B, $total_chunks chunks) -> $addr"
    local n=0 off=0
    while [ "$off" -lt "$size" ]; do
        dd if="$file" of="$TMP/chunk.bin" bs=$CHUNK skip=$n count=1 status=none
        local a; a=$(printf "0x%08X" $((addr + off)))
        local ok=0
        for freq in 8000 4000 2000; do
            for mode in Normal HOTPLUG UR; do
                if "$PROG" -c port=SWD freq=$freq mode=$mode -el "$EL" \
                     --download "$TMP/chunk.bin" "$a" --verify >/dev/null 2>&1; then
                    ok=1; break 2
                fi
            done
            sleep 0.2
        done
        [ "$ok" = 1 ] || echo_error "$label: chunk $n @ $a failed after retries"
        n=$((n + 1)); off=$((off + CHUNK))
        if [ $((n % 10)) -eq 0 ] || [ "$n" -eq "$total_chunks" ]; then
            echo_info "  -> $label: $n/$total_chunks chunks written & verified"
        fi
    done
    echo_success "$label flashed successfully ($n chunks)"
}

# ── Region overlap validation ─────────────────────────────────────────────
check_regions() {
    local prev_end=-1 prev_name="(none)"
    while [ $# -ge 3 ]; do
        local addr="$1" file="$2" label="$3"; shift 3
        [ -f "$file" ] || echo_error "$label: missing $file"
        local size; size=$(stat -c%s "$file")
        local base=$((addr)) end=$((addr + size))
        if [ "$base" -lt "$prev_end" ]; then
            echo_error "$label: @$addr ($size B) OVERLAPS $prev_name -- shrink the blob or move the region before flashing."
        fi
        prev_end=$end
        prev_name="$label (@$addr, $size B, ends 0x$(printf '%X' "$end"))"
    done
}

check_regions \
    "$ADDR_FSBL" "$PROJECT_ROOT/build/Template_XIP_FSBL_trusted.bin" "FSBL" \
    "$ADDR_APP"  "$PROJECT_ROOT/build/sb_display_trusted.bin"        "App" \
    0x71000000 "$PROJECT_ROOT/st_ai_output_segA/neta_atonbuf.xSPI2.raw" "netA weights (NPU)" \
    0x71900000 "$PROJECT_ROOT/st_ai_output_segB/netb_atonbuf.xSPI2.raw" "netB weights (NPU)" \
    0x71C00000 "$PROJECT_ROOT/st_ai_output_segC/netc_atonbuf.xSPI2.raw" "netC weights (NPU)" \
    0x71D40000 "$PROJECT_ROOT/build/drift_weights.bin"             "drift weights" \
    0x73B00000 "$PROJECT_ROOT/st_ai_output_segA_sw/netasw_data.bin" "netA weights (SW)" \
    0x74400000 "$PROJECT_ROOT/st_ai_output_segB_sw/netbsw_data.bin" "netB weights (SW)" \
    0x74700000 "$PROJECT_ROOT/st_ai_output_segC_sw/netcsw_data.bin" "netC weights (SW)"

echo_info "Hybrid flash — board must be in Development boot mode (BOOT1=1)."

flash_blob "$PROJECT_ROOT/build/Template_XIP_FSBL_trusted.bin" "$ADDR_FSBL" "FSBL"
flash_blob "$PROJECT_ROOT/build/sb_display_trusted.bin"        "$ADDR_APP"  "App"
# NPU build: atonbuf.xSPI2 weight blobs (baked addrs).
flash_blob "$PROJECT_ROOT/st_ai_output_segA/neta_atonbuf.xSPI2.raw" 0x71000000 "netA weights (NPU)"
flash_blob "$PROJECT_ROOT/st_ai_output_segB/netb_atonbuf.xSPI2.raw" 0x71900000 "netB weights (NPU)"
flash_blob "$PROJECT_ROOT/st_ai_output_segC/netc_atonbuf.xSPI2.raw" 0x71C00000 "netC weights (NPU)"
flash_blob "$PROJECT_ROOT/build/drift_weights.bin"             0x71D40000   "drift weights"
# Pure-SW (CPU/Lite) generator weights — external --binary blobs, bound at
# runtime via stai_netXsw_set_weights(). Bases mirror NET{A,B,C}SW_WEIGHTS_ADDR
# in app_ai_display.c; placed after the drift blob (drift ends ~0x73A06E80).
flash_blob "$PROJECT_ROOT/st_ai_output_segA_sw/netasw_data.bin" 0x73B00000 "netA weights (SW)"
flash_blob "$PROJECT_ROOT/st_ai_output_segB_sw/netbsw_data.bin" 0x74400000 "netB weights (SW)"
flash_blob "$PROJECT_ROOT/st_ai_output_segC_sw/netcsw_data.bin" 0x74700000 "netC weights (SW)"

echo_success "Hybrid flash complete — flip BOOT1 to XIP and press NRST."
