# 🔥 STM32N6 Fault & Recovery Log

Companion to `STM32N6_DEPLOY.md`. The firmware's fault handler (`fault_report`,
`main.c`) points here. Every incident below was reproduced, root-caused and
resolved on physical STM32N6570-DK hardware during the `best_cg_dsot_ep100.pt`
deployment (2026-10-10).

---

## Incident 1 — Precise BusFault in `draw_char` (stale NPU CACHEAXI tags)

**Symptom**
```
*** CPU FAULT: BusFault ***
  stacked PC   = 0x70139A1E   (draw_char, app_ai_display.c:306)
  stacked LR   = 0x00100051   <- glyph pointer (compiler-allocated)
  CFSR = 0x00008200 (PRECISERR, BFARVALID)   BFAR = 0x00100051
```
Fault fired after the first NPU inference of a fresh boot, in the status-bar
renderer.

**Root cause**
1. `Font16` (sFONT descriptor: glyph-table pointer + metrics) lived in AXISRAM
   `.data` at `0x34000010` — memory the NPU's DMA/cache subsystem also reaches.
2. `npu_cache_enable()` → `HAL_CACHEAXI_Enable()` only sets `CR1.EN`. It does
   **not** invalidate the CACHEAXI (NPU cache) RAM, and the peripheral reset
   does not clear the tag RAM either. Tags left valid from the BootROM/FSBL
   session — whose AXISRAM contents are pre-app stack data holding aliased
   (`0x00nnnnnn` view) code addresses such as `0x0010000b` — survive into the
   application.
3. The first NPU traffic evicts those stale lines, writing pre-app garbage over
   live `.data`: `Font16.table` became `0x0010000b`; `glyph = table + (c-32)*32
   + row*2 = 0x00100051`; the load from the un-mapped alias faulted.

Evidence: live SWD dump of `0x34000010` showed `0x0010000B` while the correct
initializer `0x706FF340` sat in the `.data` load image; the corrupted value is
bit-consistent with the faulting address arithmetic above.

**Fix (both in the tree)**
- `Core/Src/main.c`: full `npu_cache_invalidate()` immediately after
  `npu_cache_enable()`, before any NPU run (no legitimate dirty line can exist
  at that point, so dropping all lines is safe).
- `App/fonts/fonts.h` + `App/fonts/font16.c`: `Font16` is now `const` — the
  descriptor lives in XIP flash (`0x706FF400`), out of reach of any RAM
  corruption. Defense in depth for the status bar.

**Result**: three-plus consecutive NPU frames, zero faults, `[TILE] black=0
white=0 color=9216`.

---

## Incident 2 — Mass-reflash lockout (RIF debug lock + blank FSBL slot)

**Symptom**: `scripts/reflash_and_readback_all.py` died at its under-reset
**batch** sector erase (`-e 16 31` — 16 sectors in one command fails on this
setup; single-sector erases work). It had already erased sector 0 (FSBL1) and
its disconnect reset the board. The BootROM then faced a blank FSBL slot:

- no boot, no serial banner, no DFU for long stretches;
- SWD could halt the core but **every memory read failed** (`Error: Data read
  failed`) — the RIF/firewall locks debug-mastered memory access in the
  boot-failure state;
- USB DFU (`0483:df11`) appeared only intermittently: its `@FSBL` partition
  downloads stage the image in **RAM at `0x34180400`** (UM3234 §3.7) and
  *execute* it — it never writes the NOR. Our XIP-era assumption that the
  download persisted to flash was wrong (readback was RAM-buffer-served; after
  a reset the partition read all-zeros).

**Recovery path that worked**
1. DFU-download a **RAM-resident rescue FSBL** linked at `0x34180400`
   (`stm32n6_app/rescue/`): identical bring-up to the stock FSBL (clocks →
   XSPI2/XSPIM port 2 → SFDP NOR memory-mapped) plus a polled USART1 trace,
   with the signed stock FSBL embedded in `.rodata`; it erases NOR sector 0,
   programs the FSBL, reads back and compares, then `NVIC_SystemReset()`.
2. After the FSBL was back in the NOR the BootROM resumed the normal boot
   path, debug reopened, and the remaining blocks were reflashed over SWD.
3. One latch state survived every NRST (locked debug, silent, no DFU, reads
   blocked even halted under reset): only a **full power cycle** cleared it.

**Lessons / rules**
- The FSBL image used on this board (`Template_XIP_FSBL.bin` from the
  `Boot/Debug` build) is **RAM-linked at `0x34180400`** — the BootROM copies
  it from NOR to SRAM2 and runs it. Never assume XIP linkage for the FSBL.
- DFU `@FSBL` downloads execute from RAM; they are a rescue channel, not a
  NOR programmer.
- Prefer `scripts/flash_app.sh` / `scripts/flash_block_hotplug.sh`
  (chunked `--download`, auto-erase ≤3 sectors per op) over
  batch UR erases. Never mass-erase while the board owns the boot path.
- In **BOOT1=1 flash mode**, always connect **`mode=UR`** for downloads and
  readbacks: the serial-boot BootROM polls USB/USART with the NOR's XSPI
  configured (XSPI1↔XSPIM-P2 swapped), and a HOTPLUG attach races it — every
  HOTPLUG transfer fails, every UR transfer succeeds.
- After any failed SWD transfer, `--hardRst` the board before retrying: a
  failed loader operation wedges XSPI2/NOR until reset.

---

## Incident 3 — Unstable flashing: IWDG reset loop of a crashed app

**Symptom**: chunked downloads failed at random chunks; after the first
failure *everything* failed until a chip reset; single-sector erases and short
reads kept working.

**Root cause**: flashing was attempted while a corrupt/half-written app was
booting: the app configured the IWDG early, crashed into missing sectors, and
the unfed watchdog reset the chip every few seconds — killing long transfers
mid-flight. (Flashing earlier in the day was rock-stable because a healthy
running app kept feeding the IWDG.)

**Fix / procedure**: before mass-flashing, **erase the app entry sectors
(16–17)** so no application code runs and the IWDG is never configured; the
chip then sits in a stable fault state and 100 % of transfers succeed. Resume
flashing per-block; on any chunk failure reset the board and continue from the
last verified chunk (see `/tmp/flash_resume.sh` pattern — per-chunk retry with
board reset, never restarting a block from zero).

---

## Incident 4 — (Historical, ep300 build) white-image saturation on the NPU path

Distinct from the doc's earlier InstanceNorm divergence: with the
`best_rflow_ep300_final` rebuild the NPU chain was **input-dead** — `out`
stats bit-identical across frames whose int8 inputs differed, x1/x2 int8
requantization slamming 27 %/22 % of values into the ±127 rails, output pinned
at mean ≈ +0.94 → 96.9 % of tile pixels at `0xFFDF`. Mismatched quantization
calibration/scale sets were the prime suspect.

**Resolution**: the full `best_cg_dsot_ep100.pt` rebuild
(`scripts/build_quantize_and_compile.sh`, fresh calibration + regenerated
segments + synced `seg_requant.h`) eliminated it: zero rail saturation, output
range [-0.96, +0.97], frame-to-frame variation restored, 1 874 unique tile
colors.

---

## Incident 5 — ATON images visually wrong with healthy statistics (output-side NHWC transposes)

**Symptom** (ep100 deployment): SW backend rendered correct images; ATON
backend rendered *wrong* images while every telemetry statistic looked
plausible (min/max/mean/std healthy, zero NaN, zero rail saturation,
frame-to-frame variation present). Tile metrics hinted at trouble: skewed
gradient anisotropy (dx 15 vs dy 24) and decorrelated color channels.

**Root cause**: an uncommitted debugging experiment from the washed-out-image
session had added `nhwc_to_nchw()` output transposes on all three NPU segment
outputs, on the assumption that the ATON graphs emit channels-last. The
compiled graphs actually have **NHWC inputs but NCHW outputs** — verified in
the deployed ONNX artifacts:

```
generator_segA_int8_OE_3_3_1.onnx: IN [1,12,12,8]  -> OUT Div_81_out_0 [1,256,24,24]
generator_segC_int8_OE_3_3_1.onnx: IN [1,48,48,128] -> OUT Tanh_76_out_0 [1,3,96,96]
```

HEAD's code was correct all along (input transpose + plain output `memcpy`,
with the comment *"Outputs are NCHW, so only the inputs need transposing"*).
The extra output transposes permuted every tensor — including the final
`[1,3,96,96]` image — which is invisible to per-tensor statistics (they are
permutation-invariant) but scrambles the picture.

**Fix**: reverted the three output paths to plain `memcpy` and removed the
dead `nhwc_to_nchw` helper ([app_ai_display.c](stm32n6_app/App/app_ai_display.c)),
with the ONNX shapes quoted in a comment so the convention is not "fixed"
again. Input-side `nchw_to_nhwc` transposes stay — inputs really are
channels-last.

**Result** (live hardware): R-G channel correlation 0.955 (natural-image
coherence), balanced gradients (8.5/8.5), per-channel std ≈ 60, clean
74.3 s ATON frames. Verification artifacts: `logs/aton_fixed/`.

**Lesson**: when a layout bug is suspected, check the model's declared IO
shapes (`python3 -c "import onnx; ..."`) before adding transposes — and
never trust summary statistics to validate image *content*; a permuted image
has identical min/mean/std.

---

## Incident 6 — DRIFT-mode images degenerate (latent-driven attention explosion)

**Symptom** (2026-10-10, ep100 deployment): in DRIFT (live) mode the rendered
image collapses to a flat wash — tile std ≈ 14–26 (healthy ≈ 60), 574 unique
colors, R-G correlation 0.5. The user reported it on ATON and asked for a SW
comparison.

**Diagnosis**: live telemetry shows the attention layer exploding *before* the
safety clamp: `[ATTN-PASS2] qkv[0]=0xC40B4286 (−561) scores=0 ctx=−559
attn[0]=0x46B7922D (+19,116)`. Crucially the **identical explosion appears on
the Pure-SW backend** (switched live via SWD writes to `s_use_aton` /
`s_live_mode`), while frames fed with *baked* latents show healthy attention
(qkv 0.14, attn −0.006) on both backends. The defect therefore follows the
**latent source, not the generator backend**: drift-transformed latents
(`fill_with_noise` → 10-block drift on CPU) sit outside the distribution the
generator's INT8 quantization was calibrated for, and attention amplifies them
until the ±16 sanitizer flattens everything.

**Status**: OPEN — model/calibration issue (candidates: recalibrate netA's
input quantization over drift-latent statistics, clamp/denormalize the drift
output range before injection, or re-bake drift scale factors). Not an ATON
path defect. Artifacts: `logs/drift_check/`.

---

## Incident 7 — Post-flashing boot latch (recurring, OPEN)

**Symptom** (3 occurrences, 2026-10-10): after a BOOT1=1 UR-mode flashing
session, the first boot back in BOOT1=0 sometimes lands in the locked state —
no serial output, no USB DFU enumeration, SWD memory reads blocked even under
reset-halt. Multiple `--hardRst` cycles do not clear it; **only a full power
cycle does**, after which the freshly flashed image boots normally.

**Working theory**: the external loader leaves the MX66UW1G45G in a state the
BootROM's initial (pre-calibration) FSBL read occasionally misinterprets →
both FSBL slots evaluated invalid → blocking failure (debug lock, no serial
boot fallback). Not deterministic — the same flash+reset sequence has booted
fine several times today.

**Mitigation (operational)**: after any flash-mode session, expect one power
cycle to be needed. Candidate root-cause work (next session): capture the NOR
status/volatile-config registers via the loader immediately after a flashing
session and compare against a clean power-on state; consider restoring the
NOR's volatile configuration (or issuing its soft reset command) as a
post-flash step in `flash_block_hotplug.sh`.

---

---

## Incident 8 — Hand-written MVE GEMM hung the first frame (intrinsics fix)

**Symptom**: firmware with `aton_asm_linear_f32` (raw `.s` Helium GEMM) wired
into the attention booted, printed banners, then never completed a frame
("time stuck at 0"); the IWDG then reset it into the Incident-7 latch.

**Root cause**: the raw-assembly kernels had never executed on a real M55 —
their earlier "validation suite" only checked the C-level semantics on a host
emulator. `aton_asm_linear_f32` contains an avoidable construct
(`wlstp.32 lr, lr, …` — same register as count source and loop predicate)
and no device bring-up ever exercised it.

**Fix**: the attention hot path now uses **MVE intrinsics** (`sb_attention.c`:
`mve_linear_f32` with 4-way register blocking, `mve_dot_f32`,
`mve_vfma_row_f32`) — the compiler emits the identical VLDRW/VFMA/WLSTP
microcode (verified in disassembly) while guaranteeing correct
low-overhead-loop and register handling. Parity vs PyTorch re-verified
(4.4e-07). The `.s` kernels stay in the tree for future bench bring-up.

**Measured on hardware (attn1 / attn2, ms per frame)**:
| variant | attn1 | attn2 | frame | verdict |
|---|---|---|---|---|
| scalar C + NaN checks in-loop (baseline) | 9 042 | 12 627 | 74.3 s | reference |
| 4-way register-blocked MVE GEMM | 17 745 | 19 986 | 89.7 s | ❌ 5 interleaved W streams defeat the XSPI/NOR prefetcher |
| weights relocated NOR → PSRAM | 82 366 | 82 140 | 216.5 s | ❌ PSRAM runs prefetch-disabled (NPU coherency rule) → latency-bound |
| **sequential MVE dot per output row** | **6 415** | **9 736** | **68.1 s** | ✅ shipped — 2 read streams, 4-wide VFMA |

**Root bottleneck (measured)**: the attention GEMMs re-stream ~50 MB of
weights per layer per frame; NOR XIP delivers only ≈5 MB/s effective for
streamed reads — the layer is memory-bound, not compute-bound. Future levers,
in order of expected payoff: (1) reconfigure the NOR memory-mapped mode to
octal-DDR in the FSBL/EXTMEM SFDP setup (fixes ALL XIP traffic), (2) relocate
the dec5 weight set (0.5 MB) into the free AXISRAM gap, (3) batch the two
attention passes to share W rows between the H and W sweeps.

---

## Remote backend switch (GEN: ATON ↔ SW) without buttons

`s_use_aton` is hot in the D-cache, so an SWD write to the variable is
invisible to the running app. The deterministic remote method is to patch its
**initializer in the NOR `.data` load image** (map: `.data 0x34000000 … load
address 0x70713E3C`; `s_use_aton` is word +8 → `0x70713E44`), then reset:

```bash
# sector 0x70710000 holds the load image; read → patch byte @0x3E44 → halt →
# write back → --hardRst.  01 = ATON (default), 00 = Pure-SW.
```
The crt0 copy runs before the caches are enabled, so the patched value always
takes effect at boot. Verified in both directions on hardware (SW frame loop
and 75.9 s ATON frames).

---

## Verified state after this session

| Item | Value |
|---|---|
| Checkpoint | `best_cg_dsot_ep100.pt` (full pipeline rebuilt, audit 0 NaN / 0 overflow) |
| Boot | Clean, `[PTRS]` diagnostics pass, no faults in ATON or SW mode |
| ATON frame | `netA=1.57s attn1=9.05s netB=14.7s attn2=12.6s netC=37.0s total=75.9s` |
| Tile quality | 1 874 unique colors, 0 white / 0 black, natural gradient structure |
| Framebuffer | 31 146 unique colors |
| int8 requant | 0 values at either rail |
| Backends | ATON default; SW verified working (user-confirmed on LCD) |
