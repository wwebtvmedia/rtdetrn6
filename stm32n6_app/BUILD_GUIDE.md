# STM32N6570-DK Display Demo — Complete Build & Flash Guide

This guide builds the Schrödinger Bridge generative model demo that runs on the
STM32N6 NPU and displays a 96×96 generated image centred on the MB1860A panel.

> **⚠️ Current pipeline:** the steps below describe the original **monolithic**
> single-binary path (`network_data.bin` at `0x71000000`). The project now ships
> a **hybrid** build — 3 conv segments (netA/B/C) + 2 hand-written C attentions +
> an on-device drift latent generator — fully automated by
> `scripts/deploy_to_stm32n6.sh` (build/quantize/codegen/sign) and
> `scripts/flash_hybrid.sh` (flash). The generator runs on **either** the
> Neural-ART NPU (ATON) **or** a pure-CPU/Lite backend, selectable at runtime —
> both weight sets are flashed, no reflash needed to switch. See the **Runtime
> controls** and **Memory budget** sections below for the current layout.
>
> ### Runtime controls (on-board buttons)
>
> | Button | Press | Action |
> |--------|-------|--------|
> | **USER1** (PC13) | short (≥20 ms) | next class |
> | **USER1** (PC13) | long (≥500 ms) | cycle zoom (1×→2×→3×) |
> | **USER1** (PC13) | very-long (≥1500 ms) | toggle generator **ATON ⇄ SW** (`s_use_aton`) |
> | **TAMP** (PE0) | short (≥20 ms) | regenerate latent (seed++) |
> | **TAMP** (PE0) | long (≥500 ms) | toggle **DRIFT ⇄ BAKED** latent (`s_live_mode`) |
>
> The status bar shows both current modes: `… DRIFT/BAKED … GEN: ATON/SW`.
> Default boot is **DRIFT + ATON**. For a deterministic SW-vs-ATON A/B, switch to
> BAKED (same latent both ways).

## Prerequisites

| Tool | Version | Source |
|------|---------|--------|
| STM32CubeIDE | 2.1.1 | Downloaded (`.sh.zip`) |
| STM32CubeProgrammer | bundled with IDE | — |
| ARM GNU Toolchain | 15.2.rel1 | `/home/pc/sby/demoicair_fixed/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi/` |
| ST Edge AI 4.0 | installed | `/home/pc/opt/ST/STEdgeAI/4.0/` |
| STM32CubeN6 package | 1.x | [st.com/stm32cuben6](https://www.st.com/en/embedded-software/stm32cuben6.html) |

---

## Step 0 — Install STM32CubeIDE 2.1.1

```bash
# Unzip the downloaded bundle
cd ~/Downloads
unzip st-stm32cubeide_2.1.1_28236_20260312_0043_amd64.deb_bundle.sh.zip

# Make executable and run the installer
chmod +x st-stm32cubeide_2.1.1_28236_20260312_0043_amd64.deb_bundle.sh
sudo ./st-stm32cubeide_2.1.1_28236_20260312_0043_amd64.deb_bundle.sh

# STM32CubeIDE installs to /opt/st/stm32cubeide_2.1.1/
# STM32CubeProgrammer CLI is at:
#   /opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*/
#   tools/bin/STM32_Programmer_CLI
```

---

## Step 1 — Download STM32CubeN6 firmware package

The BSP drivers and HAL are in the STM32CubeN6 package:

```bash
# Option A: via STM32CubeIDE Package Manager
#   Help → Manage Embedded Software Packages → STM32Cube → STM32CubeN6 → Install

# Option B: direct download from st.com
# Navigate to: https://www.st.com/en/embedded-software/stm32cuben6.html
# Download STM32Cube_FW_N6_V1.x.x.zip, extract to ~/STM32CubeN6/
```

---

## Step 2 — Artifacts produced by stedgeai (already done)

The `stedgeai generate` command already ran successfully and produced:

```
st_ai_output/
├── network.c           ← ST.AI C code (1.1 MB)
├── network.h           ← network interface header
├── network_details.h   ← tensor/layer metadata
└── network_data.bin    ← quantised INT8 weights (13.6 MB)
```

These files are the "AI model" side of your firmware.

---

## Step 3 — Project structure

```
stm32n6_app/
├── App/
│   ├── app_ai_display.c    ← inference + display logic (this repo)
│   └── app_ai_display.h
├── Core/
│   ├── Inc/main.h
│   └── Src/main.c          ← HAL init + main loop
├── Linker/
│   └── STM32N6570_APP.ld   ← linker script (app only, not FSBL)
├── Makefile
└── BUILD_GUIDE.md          ← this file

# Plus ST.AI generated files (copy or symlink from st_ai_output/):
#   network.c, network.h, network_details.h
```

---

## Step 4 — Understand the two-binary boot model

The STM32N6 **always requires a FSBL** (First Stage Boot Loader).  
The NPU-mapped SRAM clocks and the XSPI memory controllers (Flash + PSRAM)
**must be configured by the FSBL** before your application starts.

```
NOR Flash  (MX66UW1G45G, 128 MB, XSPI2)  — mapped at 0x70000000
  0x70000000   FSBL                (~32 KB)
  0x70100000   Application binary  (~272 KB; signed image, code at 0x70100400)
  0x71000000   network_data.bin    (INT8 weights, 13.6 MB)

PSRAM  (APS256XX, 32 MB, XSPI1)  — mapped at 0x90000000
  0x90000000   ST.AI activations + output buffer + framebuffer
               (linker .psram_bss, NOLOAD, ~11.0 MB total)

The FSBL configures XSPI2 (NOR Flash XIP); the application configures
XSPI1 (PSRAM) itself before the first access to 0x90000000.
```

### Getting the FSBL

ST provides a ready-made FSBL example with the STM32N6570-DK Getting Started package:

```bash
# Clone the ST image classification example (includes FSBL)
git clone https://github.com/STMicroelectronics/STM32N6-GettingStarted-ImageClassification.git

# The FSBL project is at:
#   STM32N6-GettingStarted-ImageClassification/FSBL/
# Pre-built binary (if provided):
#   STM32N6-GettingStarted-ImageClassification/Binary/fsbl.bin
```

The FSBL does:
1. Configures XSPI2 in Memory-Mapped XIP mode (NOR Flash accessible at 0x70000000)
2. Jumps to application entry at `0x70100400`

> **Important:** The standard FSBL template does **NOT** initialise PSRAM (XSPI1).
> Our `App_AI_Display_Init()` calls `BSP_XSPI_RAM_Init(0)` +
> `BSP_XSPI_RAM_EnableMemoryMappedMode(0)` at startup to enable PSRAM access
> at `0x90000000` before any large buffer is touched.

---

## Step 5 — Option A: Build with STM32CubeIDE (recommended)

### 5A.1 — Create a new STM32 project

1. Open STM32CubeIDE
2. **File → New → STM32 Project**
3. Board selector: search `STM32N6570-DK`, select it, click **Next**
4. Project name: `sb_display`, C project, **Finish**
5. When asked "Initialize all peripherals with default mode?": click **Yes** (gives you a base CubeMX config)

### 5A.2 — Configure peripherals in CubeMX (`.ioc` file)

Double-click the `.ioc` file to open CubeMX:

| Peripheral | Setting |
|-----------|---------|
| XSPI1 | Memory-mapped NOR Flash (configured by FSBL — leave as-is or match FSBL config) |
| XSPI2 | Memory-mapped PSRAM (configured by FSBL — leave as-is or match FSBL config) |
| LTDC | Enable, pixel format RGB565, width 800, height 480 |
| NPU | Enable |
| RCC | PLL1 → 480 MHz SYSCLK |

Click **Generate Code**.

### 5A.3 — Add application files to the project

In the Project Explorer, right-click `Core/Src` → **Import → File System**:
- Add `app_ai_display.c` from this repo

Right-click `Core/Inc` → **Import**: add `app_ai_display.h`

Add ST.AI generated files:
- Copy `st_ai_output/network.c` → project `Core/Src/`
- Copy `st_ai_output/network.h`, `network_details.h` → project `Core/Inc/`

### 5A.4 — Add ST.AI runtime library

The ST.AI runtime is bundled with STM32CubeIDE:

```
/opt/st/stm32cubeide_2.1.1/plugins/
  com.st.stm32cube.ide.mcu.externaltools.ai.*/
    tools/Lib/GCC/libStAI_CM55_fp_rel.a   ← link this
    tools/Inc/                             ← include this dir
```

In CubeIDE: **Project → Properties → C/C++ Build → Settings → GCC Linker → Libraries**:
- Add library path: (path above ending in `GCC/`)
- Add library: `StAI_CM55_fp_rel`

Include path: **GCC Compiler → Include paths** → add the `tools/Inc/` path.

### 5A.5 — Update `main.c`

Replace the generated `main.c` with (or merge into) `Core/Src/main.c` from this repo.
Key additions:
```c
#include "app_ai_display.h"
// in main(): call App_AI_Display_Init() then App_AI_Display_Run() in while(1)
```

### 5A.6 — Set linker script for application start at 0x70100400

**Project → Properties → C/C++ Build → Settings → GCC Linker → General**:
- Linker script: point to `Linker/STM32N6570_APP.ld` from this repo

Or in the CubeMX-generated `.ld`, change the FLASH origin from `0x70000000` to `0x70100400`.

### 5A.7 — Build

**Project → Build Project** (or Ctrl+B)

Expected output in `Debug/` or `Release/`:
```
sb_display.elf
sb_display.bin
sb_display.hex
```

---

## Step 6 — Option B: Build with Makefile

```bash
# Set paths
export STM32CUBE_DIR=~/STM32CubeN6
export TOOLCHAIN_DIR=/home/pc/sby/demoicair_fixed/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi
export STAI_DIR=/home/pc/sby/enhancedoptimaltransport/st_ai_output

# Copy ST.AI generated files into project
cp $STAI_DIR/network.c  stm32n6_app/Core/Src/
cp $STAI_DIR/network.h  stm32n6_app/Core/Inc/
cp $STAI_DIR/network_details.h stm32n6_app/Core/Inc/

# Build
cd stm32n6_app
make STM32CUBE_DIR=$STM32CUBE_DIR \
     TOOLCHAIN_DIR=$TOOLCHAIN_DIR \
     STAI_DIR=$STAI_DIR

# Output: build/sb_display.bin, build/sb_display.hex
```

---

## Step 7 — Flash the board

Connect the STM32N6570-DK via USB-C (STLINK connector on the board).

### 7.1 — Flash the FSBL (first time only)

```bash
STM32_Programmer_CLI \
  --connect port=SWD freq=8000 reset=HWrst \
  --download /path/to/fsbl.bin 0x70000000 \
  --verify
```

### 7.2 — Flash the weight binary (network_data.bin)

```bash
STM32_Programmer_CLI \
  --connect port=SWD freq=8000 reset=HWrst \
  --download /home/pc/sby/enhancedoptimaltransport/st_ai_output/network_data.bin \
             0x71000000 \
  --verify
```

> **Note:** The weight binary is 13.6 MB. The NOR Flash on the DK is 128 MB total,
> so 0x71000000 (16 MB offset from base) is well within range.

### 7.3 — Flash the application binary

```bash
STM32_Programmer_CLI \
  --connect port=SWD freq=8000 reset=HWrst \
  --download build/sb_display.bin 0x70100400 \
  --verify --go
```

`--go` performs a hardware reset and starts execution.

### 7.4 — Via STM32CubeIDE (alternative)

In CubeIDE: **Run → Run Configurations → STM32 Cortex-M C/C++ Application**
- Set load address to `0x70100400` in the **Startup** tab
- Add a second memory segment for `network_data.bin` at `0x71000000`

---

## Step 8 — Expected behaviour

After `--go`:
1. FSBL runs (~50 ms): configures clocks, XSPI, PSRAM
2. Application starts at `0x70100400`
3. `App_AI_Display_Init()`:
   - NPU clocks enabled
   - LCD initialised (panel goes white or black briefly)
   - ST.AI network context bound to PSRAM activations and Flash weights
4. `App_AI_Display_Run()`:
   - Next class's baked `(z, text_embedding)` copied into the NPU input buffers
   - NPU inference runs (~TBD ms depending on clock speed)
   - 96×96 float32 output converted to RGB565
   - Image painted centred on the 800×480 panel (at pixel 352, 192)
5. 2-second pause, then a new image is generated

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Screen stays black | LTDC not initialised | Check BSP_LCD_Init return code; verify LTDC clocks in CubeMX |
| Red square on screen | ST.AI returned non-SUCCESS | Check `stai_network_run` error; verify weights at 0x71000000 |
| Hard fault at startup | PSRAM not accessible | FSBL must configure XSPI2 before app starts |
| `stai_network_init` returns error | ST.AI library version mismatch | Match `NetworkRuntime1200_CM55_GCC.a` version to `network.c` generation date |
| `Error_Handler()` called | Clock config failed | Use CubeMX-generated SystemClock_Config for exact HSE/HSI values |

---

## Memory budget summary

Current **hybrid** layout (monolithic `network_data.bin` row kept for the legacy
single-binary path only):

| Region | Address | Size | Content |
|--------|---------|------|---------|
| Flash FSBL | 0x70000000 | ~61 KB | Template_XIP_FSBL_trusted.bin |
| Flash code | 0x70100000 | ~6.0 MB | Application binary (XIP, sb_display_trusted.bin) |
| Flash netA weights (NPU) | 0x71000000 | ~8.6 MB | neta_atonbuf.xSPI2.raw |
| Flash netB weights (NPU) | 0x71900000 | ~2.8 MB | netb_atonbuf.xSPI2.raw |
| Flash netC weights (NPU) | 0x71C00000 | ~1.3 MB | netc_atonbuf.xSPI2.raw |
| Flash drift weights | 0x71D40000 | ~30 MB | drift_weights.bin (live drift) |
| Flash netA weights (SW) | 0x73B00000 | ~8.6 MB | netasw_data.bin |
| Flash netB weights (SW) | 0x74400000 | ~2.8 MB | netbsw_data.bin |
| Flash netC weights (SW) | 0x74700000 | ~1.3 MB | netcsw_data.bin |
| _Flash weights (legacy)_ | _0x71000000_ | _13.6 MB_ | _network_data.bin (monolithic only)_ |
| AXISRAM .data/.bss | 0x34000000 | ~70 KB | initialised + zero data |
| AXISRAM stack | top of AXISRAM | 32 KB | call stack (_estack = 0x34200000) |
| DTCM heap | 0x30000000 | 16 KB | newlib heap |
| PSRAM activations | 0x90000000 | 10.13 MB | ST.AI scratch (.psram_bss) |
| PSRAM output buf | .psram_bss | 108 KB | float32[1,3,96,96] |
| PSRAM framebuffer | .psram_bss | 750 KB | RGB565[800×480] |
| PSRAM NPU/SW arena | 0x91000000 | ~7.1 MB | NPU atonbuf **and** SW activation scratch (shared — only one backend runs per frame) |
| **PSRAM total used** | | **~11.0 MB** | of 32 MB available (firmware ≤0x91000000) |
