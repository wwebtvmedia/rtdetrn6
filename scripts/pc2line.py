#!/usr/bin/env python3
"""pc2line.py — map an STM32N6 firmware PC to source file:line and print the
surrounding source lines.

The firmware ELF must be built with -g (DWARF). `objcopy -O binary` strips the
.debug_* sections, so a -g build flashes a byte-identical image — an ELF built
with -g from the *same* sources resolves PCs for firmware already on the board.

addr2line (ARM toolchain) does the DWARF lookup; this script adds the
inline-frame chain and the source-context printout.

Usage:
    ./pc2line.py 0x70228abc [0xADDR ...]
    ./pc2line.py --elf other.elf --context 8 0x70228abc

Get the faulting PC from `./n6_fault.sh uart` (the firmware's fault_report
prints the stacked exception frame).
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ELF = os.path.join(ROOT, "stm32n6_app", "build", "sb_display.elf")
DEFAULT_ADDR2LINE = (
    "/home/pc/sby/demoicair/tools/"
    "arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi/bin/"
    "arm-none-eabi-addr2line"
)
DEFAULT_OBJDUMP = DEFAULT_ADDR2LINE.replace("addr2line", "objdump")
# Directories to try when a DWARF path is recorded relative to the build dir.
SRC_BASES = [ROOT, os.path.join(ROOT, "stm32n6_app"), os.path.join(ROOT, "st_ai_output")]


def resolve(addr2line, elf, addr):
    """Return [(func, file, line), ...] innermost-last for addr (inline chain)."""
    res = subprocess.run(
        [addr2line, "-f", "-i", "-C", "-e", elf, hex(addr)],
        capture_output=True, text=True,
    )
    lines = res.stdout.splitlines()
    frames = []
    for i in range(0, len(lines) - 1, 2):
        func = lines[i].strip()
        loc = lines[i + 1].strip()
        path, _, tail = loc.rpartition(":")
        line = tail.split()[0] if tail else "?"      # drop "(discriminator N)"
        frames.append((func, path, line))
    return frames


def find_source(path):
    """Resolve a DWARF-recorded source path to an existing file, if possible."""
    if os.path.isabs(path) and os.path.isfile(path):
        return path
    for base in SRC_BASES:
        cand = os.path.normpath(os.path.join(base, path))
        if os.path.isfile(cand):
            return cand
    return path if os.path.isfile(path) else None


def print_context(path, line, ctx):
    try:
        n = int(line)
    except ValueError:
        return
    src = find_source(path)
    if not src:
        print(f"        (source not on disk: {path})")
        return
    with open(src, errors="replace") as f:
        text = f.readlines()
    lo, hi = max(1, n - ctx), min(len(text), n + ctx)
    for i in range(lo, hi + 1):
        mark = ">>" if i == n else "  "
        print(f"     {mark} {i:6d} | {text[i - 1].rstrip()}")


def print_disasm(objdump, elf, addr, span):
    """Fallback for code with no DWARF (precompiled library): disassemble a
    window around addr and mark the faulting instruction with >>."""
    lo, hi = addr - span, addr + span + 4
    out = subprocess.run(
        [objdump, "-d", "-C", "--no-show-raw-insn",
         f"--start-address={hex(lo)}", f"--stop-address={hex(hi)}", elf],
        capture_output=True, text=True,
    ).stdout
    shown = False
    for line in out.splitlines():
        m = re.match(r"\s*([0-9a-fA-F]+):\s", line)
        if not m:
            continue
        a = int(m.group(1), 16)
        mark = ">>" if a == addr else "  "
        print(f"     {mark} {line.strip()}")
        shown = True
    if not shown:
        print("        (no disassembly — address not in an executable section)")


def main():
    ap = argparse.ArgumentParser(description="resolve an STM32N6 fault PC to source")
    ap.add_argument("addrs", nargs="+", help="hex PC address(es), e.g. 0x70228abc")
    ap.add_argument("--elf", default=DEFAULT_ELF, help=f"firmware ELF (default: {DEFAULT_ELF})")
    ap.add_argument("--addr2line", default=DEFAULT_ADDR2LINE)
    ap.add_argument("--objdump", default=DEFAULT_OBJDUMP)
    ap.add_argument("--context", "-c", type=int, default=6, help="source lines each side")
    args = ap.parse_args()

    if not os.path.isfile(args.elf):
        sys.exit(f"ELF not found: {args.elf}  (build the firmware first)")
    if not os.path.isfile(args.addr2line):
        sys.exit(f"addr2line not found: {args.addr2line}")

    # Warn once if the ELF has no DWARF line info.
    has_dwarf = subprocess.run(
        ["readelf", "-S", args.elf], capture_output=True, text=True
    ).stdout
    if ".debug_line " not in has_dwarf and ".debug_info" not in has_dwarf:
        print("WARNING: ELF has no DWARF line info — build with -g. "
              "Only function names will resolve.\n", file=sys.stderr)

    for s in args.addrs:
        try:
            addr = int(s, 16) & ~1          # strip the Thumb bit
        except ValueError:
            print(f"\n=== {s} ===\n  not a hex address")
            continue
        print(f"\n=== {hex(addr)} ===")
        frames = resolve(args.addr2line, args.elf, addr)
        if not frames or all(f[0] in ("??", "") for f in frames):
            print("  no symbol — address not in this ELF "
                  "(library code, or wrong firmware?)")
            continue
        printed_src = False
        for idx, (func, path, line) in enumerate(frames):
            tag = "(inlined into)" if idx < len(frames) - 1 else "at"
            loc = f"{path}:{line}" if path not in ("??", "") else "<no line info>"
            print(f"  {func}  {tag}  {loc}")
            if path not in ("??", "") and line not in ("?", "0"):
                print_context(path, line, args.context)
                printed_src = True
        if not printed_src:
            print("     no DWARF source (precompiled library) — disassembly around the PC:")
            print_disasm(args.objdump, args.elf, addr, span=args.context * 4)


if __name__ == "__main__":
    main()
