#!/bin/bash
# ============================================================================
# STM32N6 — read back and verify the flashed images
#   Reads the FSBL header, the app header + vector table, and the weights
#   start via the external loader, and checks the STM2 magic / entry point.
#   The board may be in either boot mode (SWD halts the CPU to read).
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

[ -f "$EL" ] || echo_error "External loader not found: $EL"

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo_info "Reading flash regions via external loader ($EL)..."
fail=0
for entry in "0x70000000:FSBL_header" "0x70100000:APP_header" \
             "0x70100400:APP_vectors" "0x71000000:Weights_start"; do
    addr="${entry%%:*}"; name="${entry##*:}"
    if "$PROG" -c port=SWD mode=Normal -el "$EL" \
         --upload "$addr" 0x20 "$TMP/$name.bin" >/dev/null 2>&1; then
        python3 - "$TMP/$name.bin" "$addr" "$name" <<'PY'
import sys
d = open(sys.argv[1], 'rb').read()
addr, name = sys.argv[2], sys.argv[3]
print(f"  {name:14s} @ {addr} : {d[:16].hex()}")
if name == "APP_vectors":
    sp  = int.from_bytes(d[0:4], 'little')
    rst = int.from_bytes(d[4:8], 'little')
    print(f"  {'':14s}   SP=0x{sp:08x}  Reset=0x{rst:08x}")
elif name in ("FSBL_header", "APP_header"):
    print(f"  {'':14s}   magic {d[:4]}  ->  {'STM2 OK' if d[:4]==b'STM2' else 'NOT SIGNED / BAD'}")
PY
    else
        echo "  [ERROR] $name @ $addr : READ FAILED"
        fail=1
    fi
done

if [ "$fail" -ne 0 ]; then
    echo_error "One or more reads failed — replug USB / check BOOT pins, then retry."
fi
echo_success "Flash check complete."
