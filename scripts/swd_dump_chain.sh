#!/bin/bash
# ============================================================================
# swd_dump_chain.sh — SWD-upload the 6 generator-stage buffers from a board
# running a TRACE_STAGES=1 build, for exact comparison against the CPU golden
# (src/sim_n6_gen_segments.py -> /tmp/n6gen).
#
# Buffer addresses are read from the ELF symbol table (arm-none-eabi-nm), so
# they always match the build. The TRACE_STAGES build snapshots the pre-attn
# netA/netB outputs into s_dbg_x1/s_dbg_x2 (attn overwrites s_x1/s_x2 in place),
# so all six stages survive to the end of the frame:
#
#   tag      <- symbol        meaning
#   z        <- s_input_z     drift/baked latent
#   x1       <- s_dbg_x1      netA NPU output (pre-attn1)
#   x1_attn  <- s_x1          after C attention 1
#   x2       <- s_dbg_x2      netB NPU output (pre-attn2)
#   x2_attn  <- s_x2          after C attention 2
#   out      <- s_output      netC NPU output (final tensor)
#
# Build + flash the board with:  make TRACE_STAGES=1 ...   (see Makefile)
# Then run this between frames (buffers persist until the next frame's stage
# overwrites them); for a guaranteed-consistent snapshot, halt the core first.
#
# Usage:  scripts/swd_dump_chain.sh [OUTDIR]   (default /tmp/n6gen_board)
# ============================================================================
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

OUTDIR="${1:-/tmp/n6gen_board}"
ELF="$APP_DIR/build/sb_display.elf"
NM="$TOOLCHAIN_DIR/bin/arm-none-eabi-nm"
mkdir -p "$OUTDIR"

[ -f "$ELF" ] || echo_error "ELF not found: $ELF (build with TRACE_STAGES=1 first)"
[ -x "$NM" ]  || echo_error "nm not found: $NM"

# tag:symbol:bytes  (bytes = element count * 4; float32 buffers)
STAGES=(
  "z:s_input_z:4608"
  "x1:s_dbg_x1:589824"
  "x1_attn:s_x1:589824"
  "x2:s_dbg_x2:1179648"
  "x2_attn:s_x2:1179648"
  "out:s_output:110592"
)

addr_of() { "$NM" "$ELF" | awk -v s="$1" '$3==s {print "0x"$1; found=1} END{if(!found) exit 1}'; }

echo_info "Uploading generator-stage buffers from board -> $OUTDIR"
for entry in "${STAGES[@]}"; do
    IFS=':' read -r tag sym bytes <<< "$entry"
    addr=$(addr_of "$sym") || echo_error "symbol $sym not in $ELF (is this a TRACE_STAGES build?)"
    out="$OUTDIR/$tag.bin"
    if "$PROG" -c port=SWD mode=HOTPLUG --upload "$addr" "$bytes" "$out" >/dev/null 2>&1; then
        echo_success "  $tag <- $sym @ $addr ($bytes B)"
    else
        echo_error "  upload failed for $tag ($sym @ $addr) — is the board connected/running?"
    fi
done
echo_success "Done. Compare with: .venv/bin/python src/compare_gen_chain.py"
