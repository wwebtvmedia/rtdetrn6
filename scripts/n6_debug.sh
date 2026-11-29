#!/bin/bash
# ============================================================================
# STM32N6 — debug helper
#
#   ./n6_debug.sh uart    pulse a hardware reset and capture the UART (30 s)
#   ./n6_debug.sh reset   pulse a hardware reset (board runs the flashed app)
#   ./n6_debug.sh gdb     launch ST-LINK gdbserver + arm-none-eabi-gdb
#
# For 'uart'/'reset' the board must have BOOT1 in XIP to actually run the app.
# 'gdb' attaches to whatever is running; for reliable source-level debug of
# the XIP app, STM32CubeIDE is recommended (see STM32N6_DEBUG_NOTES.md).
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

GDB="/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi/bin/arm-none-eabi-gdb"
GDBSRV="/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.linux64_2.2.400.202601091506/tools/bin/ST-LINK_gdbserver"
ELF="$PROJECT_ROOT/stm32n6_app/build/sb_display.elf"

MODE="${1:-uart}"
TIMEOUT=130
case "$MODE" in
  reset)
    echo_info "Pulsing hardware reset (board runs the flashed app)..."
    "$PROG" -c port=SWD mode=Normal reset=HWrst 2>&1 \
        | sed 's/\x1b\[[0-9;]*m//g' | grep -iE "Board|Reset mode|Error"
    echo_success "Reset done."
    ;;

  uart)
    TTY=$(ls -1 /dev/ttyACM* 2>/dev/null | head -1)
    [ -z "$TTY" ] && echo_error "No /dev/ttyACM* found — replug the USB cable."
    echo_info "Capturing $TTY @115200 for $TIMEOUT s; resetting the board in 2 s..."
    stty -F "$TTY" 115200 raw -echo 2>/dev/null
    ( sleep 2; "$PROG" -c port=SWD mode=Normal reset=HWrst >/dev/null 2>&1 ) &
    timeout $TIMEOUT cat "$TTY" | tee /tmp/n6_uart.log
    echo
    echo_success "UART capture done -> /tmp/n6_uart.log ($(wc -c < /tmp/n6_uart.log 2>/dev/null) bytes)"
    ;;

  gdb)
    [ -f "$ELF" ] || echo_error "ELF not found: $ELF  (build the app first)"
    [ -f "$GDBSRV" ] || echo_error "ST-LINK gdbserver not found: $GDBSRV"
    echo_info "Starting ST-LINK gdbserver on :61234 ..."
    "$GDBSRV" -cp "$CUBEPROG_BIN_DIR" --swd --attach -p 61234 &
    GSPID=$!
    sleep 4
    echo_info "Launching arm-none-eabi-gdb (target remote :61234)..."
    echo_info "  useful: 'monitor halt', 'bt', 'info registers', 'x/4i \$pc'"
    "$GDB" "$ELF" -ex "target remote :61234"
    kill "$GSPID" 2>/dev/null
    echo_success "gdb session ended."
    ;;

  *)
    echo "Usage: $0 {uart|reset|gdb}"
    exit 1
    ;;
esac
