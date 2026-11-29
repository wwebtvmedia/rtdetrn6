#!/bin/bash
# ============================================================================
# STM32N6 — board state / health check
#   Reports: USB ST-LINK presence, UART VCP device, and SWD target info.
#   Use this first whenever the board seems unresponsive.
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

echo_info "1. USB — ST-LINK probe:"
lsusb 2>/dev/null | grep -iE "st-?link" | sed 's/^/   /' \
    || echo "   (no ST-LINK on USB — check the cable / replug)"

echo_info "2. UART — virtual COM port:"
ls -1 /dev/ttyACM* 2>/dev/null | sed 's/^/   /' \
    || echo "   (no /dev/ttyACM* — VCP not enumerated; replug USB)"

echo_info "3. SWD — connecting to the target:"
out=$("$PROG" -c port=SWD mode=Normal 2>&1 | sed 's/\x1b\[[0-9;]*m//g')
echo "$out" | grep -iE "Board|Device ID|Revision ID|BL Version|ST-LINK SN|ST-LINK FW|Device CPU|Error" | sed 's/^/   /'

if echo "$out" | grep -qiE "Error|DEV_USB"; then
    echo_error "SWD connect failed — physically replug the USB cable and retry."
fi
echo_success "Board state check complete."
