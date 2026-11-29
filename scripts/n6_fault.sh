#!/bin/bash
# ============================================================================
# n6_fault.sh — STM32N6570-DK live fault diagnosis
#
#   ./n6_fault.sh             (= regs)  hot-plug the RUNNING board and decode
#                                       the Cortex-M55 / SCB fault registers
#   ./n6_fault.sh regs                  same as above
#   ./n6_fault.sh uart [secs]           reset the board, capture UART (def 180s)
#   ./n6_fault.sh sym  ADDR [ADDR..]    translate code address(es) via the ELF
#   ./n6_fault.sh mem  ADDR [N]         read N 32-bit words from target memory
#
# 'regs' attaches WITHOUT resetting, so it inspects a board that is currently
# hung/faulted. It reads the live core registers, the System Control Block
# fault-status registers (CFSR/HFSR/DFSR/MMFAR/BFAR/SFSR/SFAR), decodes the
# active bits, recovers the hardware-stacked exception frame, and symbolises
# the faulting PC against build/sb_display.elf.
#
# This is the exact workflow that root-caused the inference HardFault — the
# CPU was found in HardFault_Handler with a precise bus fault, BFAR pointing
# 42 MB into a 32 MB PSRAM. See STM32N6_FAULT_DEBUG.md.
# ============================================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/stm32n6_config.sh"

TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi}"
ADDR2LINE="$TOOLCHAIN_DIR/bin/arm-none-eabi-addr2line"
NM="$TOOLCHAIN_DIR/bin/arm-none-eabi-nm"
ELF="$PROJECT_ROOT/stm32n6_app/build/sb_display.elf"

C0='\033[0m'; CR='\033[0;31m'; CG='\033[0;32m'; CY='\033[1;33m'; CB='\033[0;34m'

# ── helpers ────────────────────────────────────────────────────────────────
hp() { "$PROG" -c port=SWD mode=HOTPLUG "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g'; }

# read_words ADDR COUNT  -> space-separated hex values (no 0x)
read_words() {
    hp -r32 "$1" "$2" | grep -E '^0x' | sed -E 's/^0x[0-9A-Fa-f]+ : //' | tr '\n' ' '
}

# bit ADDR_VALUE_HEX BITNUM -> 1/0
bit() { echo $(( (0x$1 >> $2) & 1 )); }

# symbolise ADDR -> "function  (file:line)" using the ELF
symbolise() {
    local a="$1" fl fn
    a="0x${a#0x}"
    fl=$("$ADDR2LINE" -e "$ELF" -f -i "$a" 2>/dev/null | tr '\n' '|')
    fn="${fl%%|*}"
    if [ -z "$fn" ] || [ "$fn" = "??" ]; then
        # library code with no debug info: nearest preceding symbol from nm
        fn=$("$NM" -nC --defined-only "$ELF" 2>/dev/null | awk -v t=$((a)) '
            /^[0-9A-Fa-f]+ [Tt] / { v=strtonum("0x"$1); if (v<=t){n=$3; b=v} }
            END { if(n!="") printf "%s (+0x%x)", n, t-b }')
        echo "${fn:-<unknown>}"
    else
        echo "$fn  (${fl#*|}" | sed 's/|.*$//' | sed 's/$/)/'
    fi
}

# show_source ADDR -> print the source line + surrounding context for ADDR
# (needs the ELF built with -g; uses pc2line.py).
show_source() {
    if [ -x "$SCRIPT_DIR/pc2line.py" ]; then
        "$SCRIPT_DIR/pc2line.py" --elf "$ELF" --context 6 "$1" 2>/dev/null
    else
        echo "  (pc2line.py not found — cannot show source context)"
    fi
}

# ── regs: live fault decode ────────────────────────────────────────────────
do_regs() {
    [ -f "$ELF" ] || echo -e "${CY}[warn] ELF not found ($ELF) — PC will not be symbolised${C0}"
    echo -e "${CB}== reading live core registers (hot-plug, no reset) ==${C0}"
    local cr; cr=$(hp --coreReg)
    echo "$cr" | grep -qE '^PC ' || { echo -e "${CR}[error] could not read registers — board not connected? replug USB.${C0}"; echo "$cr" | grep -iE 'error|fail' | head -3; exit 1; }

    local PC LR SP XPSR MSP PSP
    PC=$(  echo "$cr" | awk '/^PC /{print $3}')
    LR=$(  echo "$cr" | awk '/^LR /{print $3}')
    SP=$(  echo "$cr" | awk '/^SP /{print $3}')
    XPSR=$(echo "$cr" | awk '/^XPSR/{print $3}')
    MSP=$( echo "$cr" | awk '/^MSP/{print $3}')
    PSP=$( echo "$cr" | awk '/^PSP/{print $3}')
    printf "  PC=%s  LR=%s  SP=%s  XPSR=%s\n" "$PC" "$LR" "$SP" "$XPSR"
    [ -f "$ELF" ] && echo -e "  PC -> $(symbolise "$PC")"

    local excno=$(( 0x${XPSR#0x} & 0x1FF ))
    local exname
    case $excno in
        0)  exname="Thread mode (not in an exception)";;
        2)  exname="NMI";;
        3)  exname="HardFault";;
        4)  exname="MemManage fault";;
        5)  exname="BusFault";;
        6)  exname="UsageFault";;
        7)  exname="SecureFault";;
        *)  exname="exception #$excno";;
    esac
    if [ "$excno" -ne 0 ]; then
        echo -e "  ${CR}>> CPU is executing in: $exname${C0}"
    else
        echo -e "  ${CG}>> CPU in thread mode${C0} (if hung, it is a spin/WFE loop, not a fault)"
    fi

    echo -e "\n${CB}== System Control Block fault-status registers ==${C0}"
    local CFSR HFSR DFSR MMFAR BFAR SFSR SFAR
    CFSR=$( read_words 0xE000ED28 1)
    HFSR=$( read_words 0xE000ED2C 1)
    DFSR=$( read_words 0xE000ED30 1)
    MMFAR=$(read_words 0xE000ED34 1)
    BFAR=$( read_words 0xE000ED38 1)
    SFSR=$( read_words 0xE000EDE4 1)
    SFAR=$( read_words 0xE000EDE8 1)
    CFSR=${CFSR// /}; HFSR=${HFSR// /}; DFSR=${DFSR// /}
    MMFAR=${MMFAR// /}; BFAR=${BFAR// /}; SFSR=${SFSR// /}; SFAR=${SFAR// /}
    printf "  CFSR =0x%s   HFSR =0x%s   DFSR=0x%s\n" "$CFSR" "$HFSR" "$DFSR"
    printf "  MMFAR=0x%s   BFAR =0x%s\n" "$MMFAR" "$BFAR"
    printf "  SFSR =0x%s   SFAR =0x%s\n" "$SFSR" "$SFAR"

    echo -e "\n${CB}== decode ==${C0}"
    # MMFSR [7:0]
    [ "$(bit "$CFSR" 0)" = 1 ] && echo "  MMFSR.IACCVIOL   instruction access violation (MPU)"
    [ "$(bit "$CFSR" 1)" = 1 ] && echo "  MMFSR.DACCVIOL   data access violation (MPU)"
    [ "$(bit "$CFSR" 4)" = 1 ] && echo "  MMFSR.MSTKERR    fault stacking the exception frame"
    [ "$(bit "$CFSR" 7)" = 1 ] && echo -e "  MMFSR.MMARVALID  -> MMFAR (0x$MMFAR) is the faulting address"
    # BFSR [15:8]
    [ "$(bit "$CFSR" 8)"  = 1 ] && echo "  BFSR.IBUSERR     instruction prefetch bus error"
    [ "$(bit "$CFSR" 9)"  = 1 ] && echo -e "  ${CR}BFSR.PRECISERR   precise data bus error${C0}"
    [ "$(bit "$CFSR" 10)" = 1 ] && echo -e "  ${CR}BFSR.IMPRECISERR imprecise data bus error${C0} (PC is approximate)"
    [ "$(bit "$CFSR" 12)" = 1 ] && echo "  BFSR.STKERR      fault stacking the exception frame"
    [ "$(bit "$CFSR" 15)" = 1 ] && echo -e "  ${CR}BFSR.BFARVALID   -> BFAR (0x$BFAR) is the faulting address${C0}"
    # UFSR [31:16]
    [ "$(bit "$CFSR" 16)" = 1 ] && echo "  UFSR.UNDEFINSTR  undefined instruction"
    [ "$(bit "$CFSR" 17)" = 1 ] && echo "  UFSR.INVSTATE    invalid EPSR state (bad Thumb/IT)"
    [ "$(bit "$CFSR" 18)" = 1 ] && echo "  UFSR.INVPC       invalid PC on exception return"
    [ "$(bit "$CFSR" 19)" = 1 ] && echo "  UFSR.NOCP        coprocessor / MVE-FP disabled"
    [ "$(bit "$CFSR" 20)" = 1 ] && echo "  UFSR.STKOF       stack overflow"
    [ "$(bit "$CFSR" 24)" = 1 ] && echo "  UFSR.UNALIGNED   unaligned access"
    [ "$(bit "$CFSR" 25)" = 1 ] && echo "  UFSR.DIVBYZERO   divide by zero"
    # HFSR
    [ "$(bit "$HFSR" 1)"  = 1 ] && echo "  HFSR.VECTTBL     bus fault reading the vector table"
    [ "$(bit "$HFSR" 30)" = 1 ] && echo "  HFSR.FORCED      a configurable fault escalated to HardFault"
    # SFSR
    [ "$(bit "$SFSR" 0)" = 1 ] && echo "  SFSR.INVEP       invalid secure entry point"
    [ "$(bit "$SFSR" 3)" = 1 ] && echo "  SFSR.AUVIOL      attribution-unit violation (SAU/IDAU)"
    [ "$(bit "$SFSR" 6)" = 1 ] && echo -e "  SFSR.SFARVALID   -> SFAR (0x$SFAR) is the faulting address"
    [ "$CFSR" = "00000000" ] && [ "$HFSR" = "00000000" ] && [ "$SFSR" = "00000000" ] && \
        echo "  (all fault-status registers clear — no latched fault)"

    # ── recover the hardware-stacked exception frame ───────────────────────
    if [ "$excno" -ne 0 ]; then
        echo -e "\n${CB}== hardware-stacked exception frame ==${C0}"
        # In this app faults occur in Thread mode on MSP. Scan a window of the
        # main stack for the frame {R0..R3,R12,LR,PC,xPSR}: stacked xPSR has the
        # Thumb bit set and a small exception number; stacked PC is even and in
        # the XIP code window.
        local base words idx=-1
        # Base the scan on SP, not MSP: in handler mode SP == MSP, and SP is
        # always present in --coreReg output (the MSP line sometimes is not).
        base=$(( (0x${SP#0x}) & ~0xF ))
        # read_words' count is in BYTES — ask for 1024 (256 words) so the
        # window covers fault_report's frame plus a 104-byte extended (FP)
        # exception frame above it.
        words=$(read_words "$(printf 0x%X "$base")" 1024)
        local arr=($words) i pcv xpv lrv
        # frame = {R0..R3,R12,LR,PC,xPSR}: stacked xPSR has the Thumb bit set
        # and IPSR 0 (the fault hit Thread mode); stacked PC is even and in the
        # XIP code window 0x70100000..0x71000000. Pass 1 also requires a sane
        # stacked LR; pass 2 drops it (the faulting routine may scratch LR).
        for ((i=0; i<${#arr[@]}-7; i++)); do
            xpv=$(( 0x${arr[$((i+7))]} ))
            pcv=$(( 0x${arr[$((i+6))]} ))
            lrv=$(( (0x${arr[$((i+5))]}) & ~1 ))
            if (( (xpv>>24)&1 )) && (( (xpv&0x1FF)==0 )) && (( (pcv&1)==0 )) && \
               (( pcv>=0x70100000 && pcv<0x71000000 )) && \
               (( lrv>=0x70100000 && lrv<0x71000000 )); then
                idx=$i; break
            fi
        done
        if [ "$idx" -lt 0 ]; then
            for ((i=0; i<${#arr[@]}-7; i++)); do
                xpv=$(( 0x${arr[$((i+7))]} ))
                pcv=$(( 0x${arr[$((i+6))]} ))
                if (( (xpv>>24)&1 )) && (( (xpv&0x1FF)==0 )) && (( (pcv&1)==0 )) && \
                   (( pcv>=0x70100000 && pcv<0x71000000 )); then
                    idx=$i; break
                fi
            done
        fi
        if [ "$idx" -ge 0 ]; then
            local fa=$(( base + idx*4 )) spc="0x${arr[$((idx+6))]}" slr="0x${arr[$((idx+5))]}"
            printf "  frame @ 0x%08X\n" "$fa"
            printf "  R0 =0x%s  R1=0x%s  R2=0x%s  R3=0x%s\n" \
                "${arr[$idx]}" "${arr[$((idx+1))]}" "${arr[$((idx+2))]}" "${arr[$((idx+3))]}"
            printf "  R12=0x%s  stacked LR=%s  stacked xPSR=0x%s\n" \
                "${arr[$((idx+4))]}" "$slr" "${arr[$((idx+7))]}"
            echo -e "  ${CR}>> stacked PC = $spc   <-- the instruction that faulted${C0}"
            if [ -f "$ELF" ]; then
                echo -e "  PC -> $(symbolise "$spc")"
                echo -e "  LR -> $(symbolise "$slr")"
                echo -e "\n${CB}== source around the faulting PC ($spc) ==${C0}"
                show_source "$spc"
            fi
        else
            if [ "${#arr[@]}" -eq 0 ]; then
                echo -e "  ${CY}stack read returned nothing — SWD glitch; press NRST and retry,"
                echo -e "  or run ./n6_fault.sh uart (the firmware self-reports the frame).${C0}"
            else
                echo -e "  ${CY}frame not auto-located — raw stack window below.${C0}"
                echo -e "  ${CY}The exception frame is 8 consecutive words R0,R1,R2,R3,R12,LR,PC,xPSR"
                echo -e "  (xPSR ends in ...1000000-ish, PC even & 0x701xxxxx..0x70Fxxxxx).${C0}"
                local j
                for ((j=0; j+3<${#arr[@]}; j+=4)); do
                    printf "  0x%08X:  %s %s %s %s\n" $((base+j*4)) \
                        "${arr[$j]}" "${arr[$((j+1))]}" "${arr[$((j+2))]}" "${arr[$((j+3))]}"
                done
                echo -e "  ${CY}(or just run ./n6_fault.sh uart)${C0}"
            fi
        fi
    fi
    echo
    echo -e "${CB}Next:${C0} decode further with the ARMv8-M ref manual; see STM32N6_FAULT_DEBUG.md"
}

# ── uart: reset + capture ──────────────────────────────────────────────────
do_uart() {
    local secs="${1:-180}"
    local tty; tty=$(ls -1 /dev/ttyACM* 2>/dev/null | head -1)
    [ -z "$tty" ] && { echo -e "${CR}[error] no /dev/ttyACM* — replug the USB cable.${C0}"; exit 1; }
    echo -e "${CB}[info] capturing $tty @115200 for ${secs}s; resetting board in 2s...${C0}"
    stty -F "$tty" 115200 raw -echo 2>/dev/null
    ( sleep 2; "$PROG" -c port=SWD mode=Normal reset=HWrst >/dev/null 2>&1 ) &
    timeout "$secs" cat "$tty" | tee /tmp/n6_fault.log
    echo
    echo -e "${CG}[done] -> /tmp/n6_fault.log ($(wc -c < /tmp/n6_fault.log 2>/dev/null) bytes)${C0}"

    # If the firmware printed a CPU FAULT dump, resolve the faulting PC to source.
    local fpc flr
    fpc=$(grep -a 'stacked PC' /tmp/n6_fault.log 2>/dev/null | grep -oE '0x[0-9A-Fa-f]+' | tail -1)
    if [ -n "${fpc:-}" ]; then
        flr=$(grep -a 'stacked LR' /tmp/n6_fault.log 2>/dev/null | grep -oE '0x[0-9A-Fa-f]+' | tail -1)
        echo
        echo -e "${CR}== CPU FAULT captured — faulting PC = $fpc ==${C0}"
        if [ -f "$ELF" ]; then
            echo -e "  PC -> $(symbolise "$fpc")"
            [ -n "${flr:-}" ] && echo -e "  LR -> $(symbolise "$flr")"
            echo -e "\n${CB}== source around the faulting PC ==${C0}"
            show_source "$fpc"
        fi
    fi
}

# ── main ───────────────────────────────────────────────────────────────────
case "${1:-regs}" in
    regs|"")  do_regs ;;
    uart)     do_uart "${2:-180}" ;;
    sym)      shift; [ $# -gt 0 ] || { echo "usage: $0 sym ADDR..."; exit 1; }
              for a in "$@"; do echo -e "$a -> $(symbolise "$a")"; done ;;
    mem)      [ -n "${2:-}" ] || { echo "usage: $0 mem ADDR [N]"; exit 1; }
              hp -r32 "$2" "${3:-8}" | grep -E '^0x' ;;
    *)        echo "usage: $0 {regs|uart [secs]|sym ADDR..|mem ADDR [N]}"; exit 1 ;;
esac
