#!/bin/bash
# ============================================================================
# STM32N6 CENTRALIZED SIGNING SCRIPT
# ============================================================================
# This script detects the board's bootloader version and signs binaries
# with the correct header version (-hv).
#
# Usage: ./stm32n6_sign.sh <input_bin> <output_bin> [type]
# Default type is 'fsbl' (used for both FSBL and App on STM32N6 ROM/FSBL flow).
# ============================================================================

# --- CONFIGURATION ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

INPUT_BIN=$1
OUTPUT_BIN=$2
TYPE=${3:-fsbl}

if [ -z "$INPUT_BIN" ] || [ -z "$OUTPUT_BIN" ]; then
    echo "Usage: $0 <input_bin> <output_bin> [type]"
    exit 1
fi

[ -f "$INPUT_BIN" ] || echo_error "Input file $INPUT_BIN not found."
[ -f "$SIGN" ] || echo_error "Signing tool not found at $SIGN"

# --- VERSION DETECTION ---
echo_info "Detecting board bootloader version..."
# Probe the board and pull the BL Version line. The board prints something
# like "BL Version : 2.1.0" — the SigningTool's -hv expects only the
# "major.minor" form (2.1 / 2.3), so extract exactly that token.
BL_VERSION_LINE=$("$PROG" -c port=SWD mode=Normal 2>/dev/null | grep -i "BL Version")
HV=$(echo "$BL_VERSION_LINE" | grep -oE '[0-9]+\.[0-9]+' | head -n1)

case "$HV" in
    2.1|2.3)
        echo_info "Detected bootloader header version: $HV"
        ;;
    *)
        # Default to 2.1 for Rev Z board (Silicon Cut 1.1, BL Version 2.1)
        HV="2.1"
        echo_info "Could not detect a supported board version (is it connected and in BOOT1=1 mode?)."
        echo_info "Defaulting to -hv $HV for Revision Z hardware."
        ;;
esac

# --- SIGNING ---
echo_info "Signing $INPUT_BIN -> $OUTPUT_BIN (type: $TYPE, hv: $HV)..."

# Delete output first to avoid SigningTool's interactive "overwrite?" prompt
rm -f "$OUTPUT_BIN"

# The SigningTool can create the output file and STILL fail (bad -hv, licence,
# mid-write error) — success must be gated on its exit code AND a non-empty
# output, otherwise a truncated -trusted.bin gets flashed at 0x70000000 and the
# board silently refuses to boot while this log says everything succeeded.
if "$SIGN" -bin "$INPUT_BIN" -nk -of 0x80000000 -t "$TYPE" -o "$OUTPUT_BIN" -hv "$HV" -align \
   && [ -f "$OUTPUT_BIN" ] && [ -s "$OUTPUT_BIN" ]; then
    in_size=$(stat -c%s "$INPUT_BIN")
    out_size=$(stat -c%s "$OUTPUT_BIN")
    if [ "$out_size" -le "$in_size" ]; then
        echo_error "Signed output suspiciously small ($out_size B <= input $in_size B) — SigningTool likely failed mid-write."
    fi
    echo_success "Successfully signed: $OUTPUT_BIN ($out_size bytes)"
else
    echo_error "Signing failed (exit $?)."
fi
