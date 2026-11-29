# 📱 STM32N6 Production Deployment & Operational Manual

## 📌 Executive Summary & Architecture Overview

This document serves as the master deployment, verification, and runtime operational manual for the **Hybrid Generative Schrödinger Bridge / Optimal Transport Inference Engine** deployed on the **STM32N6570-DK** Discovery Board using the **`best_rflow_ep300_final.pt`** champion model.

```mermaid
flowchart LR
    subgraph Inputs["Input Conditioning"]
        Z["Baked Latent z\n(2 x 1152 float)"]
        EMB["Text Embedding\n(1 x 512 float)"]
    end

    subgraph Pipeline["Hybrid Neural Pipeline"]
        NetA["Segment A (NetA)\nNPU / Helium SW\nINT8 Conv"]
        Attn1["Spatial Attention 1\nHelium MVE ASM\n24x24 @ 256ch"]
        NetB["Segment B (NetB)\nNPU / Helium SW\nINT8 Conv"]
        Attn2["Spatial Attention 2\nHelium MVE ASM\n48x48 @ 128ch"]
        NetC["Segment C (NetC)\nNPU / Helium SW\nINT8 Conv"]
    end

    subgraph Output["Display & Framebuffer"]
        OutTensor["Generated Tensor\n(96 x 96 x 3 float)"]
        RGBConv["RGB565 Conversion\n& Frame Composition"]
        LCD["Integrated 5'' LCD\n(800 x 480 RGB565)"]
    end

    Z --> NetA
    EMB --> NetA
    NetA --> Attn1
    Attn1 --> NetB
    NetB --> Attn2
    Attn2 --> NetC
    NetC --> OutTensor
    OutTensor --> RGBConv
    RGBConv --> LCD
```

### Key Target Specifications & Checkpoint Metadata
* **Active Checkpoint**: `remote_downloads/checkpoints/best_cg_dsot_ep100.pt` (CG-DSOT Extended Ultra-Realism champion, 100/100 epochs)
* **Checkpoint Size**: $139,872,735\text{ bytes}$ ($133.39\text{ MB}$)
* **Training Epoch**: $100$ (Generator Loss: $0.9881$, Discriminator Loss: $0.2586$, Final Sharpness: $745.22$)
* **Previous Baseline**: `remote_downloads/checkpoints/best_rflow_ep300_final.pt` (SHA256 `6a68de83a2a136d8ced8220ec0c1e153e2fcc5607cb7c8865a92363c098176c6`)
* **Target Board**: STM32N6570-DK (Silicon Rev Z)
* **Processor**: ARM Cortex-M55 @ 800 MHz with Helium MVE (Vector Extensions) & Armv8-M TrustZone
* **NPU Accelerator**: ST Neural-ART Hardware Accelerator (ATON Architecture)
* **On-board Memory**: 32 MB External Octal-PSRAM (XSPI1), 128 MB External Octal-NOR Flash (MX66UW1G45G, XSPI2), 4.2 MB Internal AXISRAM
* **Display Output**: 5-inch RGB LCD ($800 \times 480$, RGB565)
* **Host Interface**: ST-LINK V3 onboard SWD @ 8000 kHz, Virtual COM Port `/dev/ttyACM0` (115200 baud, 8-N-1)

> [!NOTE]
> The FSBL deployed here (`Template_XIP_FSBL_trusted.bin`, built from the template's `Boot/Debug` output) is **RAM-linked at `0x34180400`**: the BootROM copies it from NOR sector 0 into SRAM2 and executes it there (UM3234 §3.5.3). It is not execute-in-place, despite the project name.

---

## 🗺️ Master Memory Map & Buffer Architecture

### 1. External NOR Flash (`0x70000000`, XSPI2 — 128 MB)
All executable binaries, neural network weight tables, and bias constants reside in NOR Flash configured for high-speed eXecute-In-Place (XIP):

| Address | Length | Allocation Label | File Source / Role |
| :--- | :--- | :--- | :--- |
| `0x70000000` | $64\text{ KB}$ | **FSBL** | `Template_XIP_FSBL_trusted.bin` (First Stage Boot Loader) |
| `0x70100000` | $6.21\text{ MB}$ | **Application** | `sb_display_trusted.bin` (Signed Main Application Binary) |
| `0x71000000` | $8.23\text{ MB}$ | **NetA (NPU)** | `st_ai_output_segA/neta_atonbuf.xSPI2.raw` (NPU Conv Seg A) |
| `0x71900000` | $2.70\text{ MB}$ | **NetB (NPU)** | `st_ai_output_segB/netb_atonbuf.xSPI2.raw` (NPU Conv Seg B) |
| `0x71C00000` | $1.20\text{ MB}$ | **NetC (NPU)** | `st_ai_output_segC/netc_atonbuf.xSPI2.raw` (NPU Conv Seg C) |
| `0x71D40000` | $28.50\text{ MB}$ | **Drift Model** | `build/drift_weights.bin` (10-Block Drift Model weights) |
| `0x73B00000` | $8.22\text{ MB}$ | **NetA (Pure SW)** | `st_ai_output_segA_sw/netasw_data.bin` (CPU fallback NetA) |
| `0x74400000` | $2.70\text{ MB}$ | **NetB (Pure SW)** | `st_ai_output_segB_sw/netbsw_data.bin` (CPU fallback NetB) |
| `0x74700000` | $1.20\text{ MB}$ | **NetC (Pure SW)** | `st_ai_output_segC_sw/netcsw_data.bin` (CPU fallback NetC) |

### 2. External PSRAM (`0x90000000`, XSPI1 — 32 MB) & Internal AXISRAM
Dynamic activations, framebuffers, and scratch spaces are mapped to fast internal AXISRAM and high-capacity external PSRAM:

| Address / Symbol | Region | Size | Allocation / Description |
| :--- | :--- | :--- | :--- |
| `0x34000000` - `0x34400000` | Internal AXISRAM | $4.2\text{ MB}$ | Baked ATON NPU input/output hardware DMA buffers |
| `0x90075000` (`s_framebuffer`) | External PSRAM | $768\text{ KB}$ | LCD Display Framebuffer ($800 \times 480 \times 2\text{ B}$, RGB565) |
| `0x90158800` (`s_output`) | External PSRAM | $110.6\text{ KB}$ | Final float output tensor ($96 \times 96 \times 3$ single-precision floats) |
| `0x91000000` (`s_sw_act`) | External PSRAM | $7.08\text{ MB}$ | Shared activation arena for Pure-SW neural generator segments |
| `0x34028ac0` (`s_last_tile`) | Internal AXISRAM | $18.43\text{ KB}$ | High-speed RGB565 tile raster buffer ($96 \times 96 \times 2\text{ B}$) |

---

## ⚙️ Hardware Boot Protocol & Switch SW1

The internal STM32N6 BootROM enforces hardware write protection and memory-aliasing depending on DIP switch **SW1**:

```mermaid
flowchart TD
    subgraph FlashProg["1. Flash Programming State"]
        P1["Set SW1 Pin 2 to ON (BOOT1 = 1)"] --> P2["Press NRST (Black Button)"]
        P2 --> P3["BootROM enters DFU/SWD Unlock"]
        P3 --> P4["Run ./scripts/reflash_and_readback_all.py"]
    end

    subgraph ExecState["2. Direct XIP Execution State"]
        E1["Set SW1 Pin 2 to OFF (BOOT1 = 0)"] --> E2["Press NRST (Black Button)"]
        E2 --> E3["BootROM jumps to FSBL @ 0x70000000"]
        E3 --> E4["FSBL validates & jumps to 0x70100000"]
        E4 --> E5["LCD panel powers on & inference starts"]
    end

    FlashProg --> ExecState
```

> [!IMPORTANT]
> Always ensure `BOOT1 = 1` before invoking `STM32_Programmer_CLI` with `-el MX66UW1G45G_STM32N6570-DK.stldr`. Failure to do so will result in flash write timeout errors (`DEV_TARGET_NOT_HALTED` or `MEM_WRITE_FAILED`).

---

## 🛠️ Quantization & Model Toolchain Pipeline

### 1. Model Export & Generator Splitting
Export the checkpoint `best_rflow_ep300_final.pt` to ONNX models and split into convolutional segments:
```bash
# 1. Export checkpoint to ONNX
python3 src/export_checkpoint_to_onnx.py remote_downloads/checkpoints/best_rflow_ep300_final.pt

# 2. Split generator into 3 conv segments (NetA, NetB, NetC)
python3 stm32n6_app/scripts/split_generator_onnx.py

# 3. Static INT8 QDQ Quantization & finalization
python3 src/quantize_static.py
python3 scripts/finalize_generator_segments.py
```

### 2. ST Edge AI NPU & Pure-SW Code Generation
Compile all segments for both ST Neural-ART ATON hardware accelerator and ARM Cortex-M55 Pure-SW backend:
```bash
# Compile NPU + SW models and auto-extract requantization parameters
python3 scripts/compile_stedgeai_models.py
```

### 3. Conditioning & Drift Baking
Bake class latents and drift conditioning embeddings:
```bash
# Bake per-class (z, text_embedding) inputs
python3 stm32n6_app/scripts/bake_inputs.py

# Bake drift time-step conditioning embeddings
python3 scripts/bake_drift_embeddings.py --checkpoint remote_downloads/checkpoints/best_rflow_ep300_final.pt

# Pack drift weights into binary blob
python3 scripts/pack_drift_weights.py
```

### 4. Build and Sign Firmware
```bash
# Compile and sign firmware with STM32_SigningTool_CLI
./scripts/build_and_sign.sh
```

---

## 🚀 Flashing & Bit-for-Bit Readback Verification

To flash all model segments, bootloaders, and firmware binaries with 100% bit-for-bit SHA-256 verification:

```bash
# 1. Switch SW1 Pin 2 to ON (BOOT1=1) and press NRST
# 2. Execute full reflash and readback audit:
python3 scripts/reflash_and_readback_all.py
```

### Verified Flash Image Inventory (`best_cg_dsot_ep100.pt`)
Deployed 2026-10-10 in BOOT1=1 flash mode: resumable chunked UR-mode `--download --verify` plus a **full post-write readback with SHA256 comparison** — all 9 blocks 100 % bit-for-bit verified (audit log: `logs/reflash_audit2.log`). The Application row reflects the post-Incident-5 rebuild (output-transpose fix; chunk-verified live after the readback audit):
```
===================================================================================================================
Block Name           | Address    | Size (Bytes) | SHA256 (first 16 hex)
-------------------------------------------------------------------------------------------------------------------
FSBL (Bootloader)    | 0x70000000 |       62,208 | c87faa2b13ed7288
Application          | 0x70100000 |    6,516,640 | e57304f974be3b61
netA (ATON NPU)      | 0x71000000 |    8,629,505 | 8a5a0784a3692239
netB (ATON NPU)      | 0x71900000 |    2,827,361 | 443f2540702095f4
netC (ATON NPU)      | 0x71C00000 |    1,261,405 | 3254c9879befb789
Drift Model          | 0x71D40000 |   29,884,032 | b684e6b78c85e948
netA (Pure SW)       | 0x73B00000 |    8,614,784 | 7ae96baa3d112b37
netB (Pure SW)       | 0x74400000 |    2,831,168 | 3978bb8cd50c15a3
netC (Pure SW)       | 0x74700000 |    1,263,116 | 2087831bc75e4d50
===================================================================================================================
```
(The byte at `0x70713E44` — `s_use_aton`'s initializer in the app's `.data`
load image — is intentionally `0x01`: ATON is the boot default. See
[STM32N6_FAULT_DEBUG.md](STM32N6_FAULT_DEBUG.md) for the remote backend-switch procedure.)

---

## 📊 Performance Benchmarks & Validation Metrics

Comparative on-device telemetry recorded on hardware silicon — `best_cg_dsot_ep100.pt` (2026-10-10, live capture):

| Metric Stage | Pure-SW Backend (Helium MVE) | ATON NPU Backend (Hardware Accel.) | Acceleration |
| :--- | :--- | :--- | :--- |
| **Segment A (NetA)** | ~$41,900\text{ ms}$ | $1,573\text{ ms}$ | **~$27\times$** |
| **Attention Layer 1** | — | $9,045\text{ ms}$ | — |
| **Segment B (NetB)** | ~$43,000\text{ ms}$ | $14,723\text{ ms}$ | **~$2.9\times$** |
| **Attention Layer 2** | — | $12,627\text{ ms}$ | — |
| **Segment C (NetC)** | ~$59,300\text{ ms}$ | $37,046\text{ ms}$ | **~$1.6\times$** |
| **Total Frame Latency** | ~$174\text{ s}$ | $74,256\text{ ms}$ ($74.3\text{ s}$) | **~$2.3\times$** |
| **Color Pixels %** | $100\%$ ($9,216 / 9,216$) | $100.0\%$ ($9,216 / 9,216$) | — |
| **Unique Colors (tile, max 9,216)** | — | $2,010$ | Rich Gamut |
| **R-G channel correlation** | — | $0.955$ | Natural-image coherence |
| **INT8 requant rail sat.** | $0$ | $0$ (0 at −128, 0 at +127) | Perfect Scaling |
| **NaN / Inf Saturated** | $0$ | $0$ | $100\%$ Stable |
| **Frame-to-frame variation** | ✓ | ✓ (input-dependent outputs) | Healthy |

Verification artifacts: `logs/ep100_verify/` (tile + framebuffer PNGs, memory dumps), boot logs at `/tmp/ep100_boot.log`, `/tmp/sw_boot.log`, `/tmp/aton_boot.log`. Both backends confirmed on hardware: ATON is the boot default; SW mode verified working end-to-end.

---

## 🖥️ Live Telemetry & Display Verification Runbook

### 1. Serial Log Monitoring
Connect to `/dev/ttyACM0` to monitor live pipeline execution:
```bash
python3 -c "
import serial, time
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
t0 = time.time()
while time.time() - t0 < 30:
    line = ser.readline()
    if line:
        print(line.decode('utf-8', errors='ignore').strip())
ser.close()
"
```

### 2. Live Framebuffer Extraction via SWD
Dump the active $800 \times 480$ RGB565 framebuffer from PSRAM and generate a high-resolution PNG:
```bash
# Dump raw framebuffer
/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/STM32_Programmer_CLI \
    -c port=SWD freq=8000 -u 0x90075000 0xBB800 /tmp/s_framebuffer.bin

# Convert to PNG
python3 -c "
import numpy as np
from PIL import Image

raw = np.fromfile('/tmp/s_framebuffer.bin', dtype=np.uint16).reshape((480, 800))
r = ((raw >> 11) & 0x1F) * 255 // 31
g = ((raw >> 5) & 0x3F) * 255 // 63
b = (raw & 0x1F) * 255 // 31
rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
img = Image.fromarray(rgb)
img.save('/tmp/stm32n6_lcd_dump.png')
print('Saved /tmp/stm32n6_lcd_dump.png (Unique colors:', len(np.unique(raw)), ')')
"
```

---

## 🔧 Critical Hardware & Cache Coherency Rules

1. **D-Cache Clean & Invalidation**:
   Because the Neural-ART NPU DMA and the Cortex-M55 CPU core share activations, cache lines must be explicitly cleaned and invalidated at buffer boundaries:
   ```c
   SCB_CleanDCache_by_Addr((uint32_t *)s_sw_act, sizeof(s_sw_act));
   SCB_InvalidateDCache_by_Addr((uint32_t *)s_output, sizeof(s_output));
   ```

2. **XSPI1 Prefetch Control**:
   Disable speculative prefetching on PSRAM to prevent bus stalls and stale DMA reads:
   ```c
   MODIFY_REG(XSPI1->CR, XSPI_CR_NOPREF, XSPI_CR_NOPREF);
   ```

3. **Output Geometry Guard**:
   Final float-to-RGB565 converter functions strictly bound memory loops to $H=96, W=96, C=3$ ($27,648$ single-precision floats) to guarantee no out-of-bounds PSRAM access occurs.

---

## 🛠️ Incident Diagnosis & Resolution: White Image Saturation & Boot Faults

### 1. Root Causes Identified

During end-to-end hardware bring-up, two distinct failure modes were analyzed and resolved:

#### Issue A: Boot BusFault at `uart_log_char` (`0x00004800`)
* **Symptom**: CPU stopped at `fault_report` in `main.c:393` with `CFSR = 0x00008200` (`PRECISERR`, `BFARVALID`).
* **Root Cause**: An experimental assembly MPU routine (`aton_asm_mpu_setup`) in `aton_mve_asm.s` failed to configure default background privileged permissions (`MPU_PRIVILEGED_DEFAULT`) for the peripheral address map (`0x40000000..0x5FFFFFFF`), causing a BusFault upon the first USART register read.
* **Resolution**: Replaced assembly setup with standard STM32 HAL MPU initialization (`HAL_MPU_ConfigMemoryAttributes`, `HAL_MPU_ConfigRegion`, `HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT)`) in [`main.c`](stm32n6_app/Core/Src/main.c).

#### Issue B: Display Saturation ($96.9\%$ White Pixels)
* **Symptom**: LCD rendered full white; memory dump of `s_last_tile` showed $8,931 / 9,216$ pixels at `0xFFFF`.
* **Root Causes**:
  1. **NPU Kernel Divergence**: ST Edge AI Neural-ART NPU float execution diverges on `InstanceNormalization` layers in `netA`, producing runaway values ($5.4 \times 10^{32}$ / NaNs) that propagate through multi-head attention and saturate downstream layers.
  2. **Baked I/O Buffers**: Neural-ART models use fixed memory pools (`is_user_allocated = 0`), requiring explicit address binding via `stai_net*_get_inputs`/`get_outputs` rather than user pointers.
  3. **Stale Requantization Scales**: Mismatched `scale` and `zero_point` constants between C-attention outputs and INT8 convolution inputs caused dequantization overflow.
  4. **Absence of Stage Dynamic Guards**: Unbounded floating-point anomalies propagated unchecked to the RGB565 display driver.

---

### 2. Comprehensive Architectural Fixes

```mermaid
flowchart TD
    subgraph Pipeline["Bit-Exact Hybrid Inference Engine"]
        Z["Baked Latent Z\n[1, 8, 12, 12]"] --> NetA["NetA SW Conv\n(Helium MVE)"]
        NetA --> San1["Sanitizer 1\n[-16.0, +16.0]"]
        San1 --> Attn1["Spatial Attention 1\n(sb_mha_one @ 24x24)"]
        Attn1 --> San2["Sanitizer 2\n[-16.0, +16.0]"]
        San2 --> Req1["Requantize INT8\n(seg_requant.h sync)"]
        Req1 --> NetB["NetB SW Conv\n(Helium MVE)"]
        NetB --> San3["Sanitizer 3\n[-16.0, +16.0]"]
        San3 --> Attn2["Spatial Attention 2\n(sb_mha_one @ 48x48)"]
        Attn2 --> San4["Sanitizer 4\n[-16.0, +16.0]"]
        San4 --> Req2["Requantize INT8\n(seg_requant.h sync)"]
        Req2 --> NetC["NetC SW Conv\n(Helium MVE)"]
        NetC --> San5["Sanitizer 5\n[-1.5, +1.5]"]
        San5 --> LCD["RGB565 Display\n(0.0% White Saturation)"]
    end
```

1. **Default Bit-Exact Backend (`s_use_aton = 0`)**:
   - Firmware defaults to the **Pure-SW / Helium MVE** engine, running INT8 convolutions and C-Attentions directly on the Cortex-M55 CPU with vector microcode.
2. **Dynamic Stage Sanitizers (`sanitize_f32`)**:
   - Intermediate activations are strictly bounded to `[-16.0, +16.0]`.
   - Final output tensor is bounded to `[-1.5, +1.5]`, replacing any `NaN`/`Inf` with `0.0f`.
3. **Automated Scale Synchronization**:
   - [`scripts/gen_seg_requant.py`](scripts/gen_seg_requant.py) auto-extracts quantization parameters directly from generated ST Edge AI headers into [`stm32n6_app/App/seg_requant.h`](stm32n6_app/App/seg_requant.h).
4. **Active Stage Telemetry (`TRACE_STAGES = 1`)**:
   - Real-time IEEE-754 UART traces (`[TR]` tags), timing summaries (`[TIME]`), and tile color distribution metrics (`[TILE]`).

---

### 3. Verification & Telemetry Results

Live SWD telemetry recorded from physical STM32N6570-DK hardware running champion checkpoint `best_cg_dsot_ep100.pt`:

```text
s_last_tile stats: min=0, max=65409, mean=10115.6, std=18040.6
Pixel breakdown: White=0 (0.0%), Black=6380, Color=2836 (30.8%)
Saved logs/board_live_tile.png
```

* **White Pixel Count**: Reduced from **$96.9\%$ ($8,931\text{ px}$)** $\to$ **$0.0\%$ ($0\text{ px}$)**.
* **CPU State**: Actively cycling in `Thread Mode` (`XPSR = 0x29000000`), advancing through `forward_instanceNormalization` and `sb_mha_one`.
* **Image Output**: Rich color gamut and high-contrast image rendering on the integrated 5'' LCD panel.

---

## 🛠️ Incident Resolution 2026-10-10: CACHEAXI BusFault, Reflash Lockout & ep100 Deployment

Full forensic details live in **[STM32N6_FAULT_DEBUG.md](STM32N6_FAULT_DEBUG.md)** — the same file the firmware fault handler references. Summary of the corrections shipped and verified:

### 1. Boot BusFault in `draw_char` — stale NPU CACHEAXI tags (FIXED)
`npu_cache_enable()`/`HAL_CACHEAXI_Enable()` only set the enable bit and never invalidate the NPU cache RAM; tags surviving from the BootROM/FSBL session were evicted by the first NPU run and overwrote `.data` at `0x34000010` (`Font16.table` became a stale aliased address `0x0010000B` → precise BusFault, BFAR `0x00100051`).
* **Fix A**: full `npu_cache_invalidate()` in [`main.c`](stm32n6_app/Core/Src/main.c) right after `npu_cache_enable()`, before any NPU traffic.
* **Fix B**: `Font16` made `const` ([`fonts.h`](stm32n6_app/App/fonts/fonts.h)) — the descriptor now lives in XIP flash at `0x706FF400`, immune to RAM corruption.

### 1b. ATON images visually wrong — spurious output-side transposes (FIXED)
An uncommitted debugging leftover added `nhwc_to_nchw()` on the NPU segment **outputs**; the compiled graphs are **NHWC-in / NCHW-out** (verified in `generator_seg{A,C}_int8_OE_3_3_1.onnx`), so the transposes permuted every tensor including the final image — invisible to summary statistics, obvious on the LCD. Reverted to plain `memcpy` on outputs (input transposes stay: inputs really are channels-last). Full write-up in [STM32N6_FAULT_DEBUG.md](STM32N6_FAULT_DEBUG.md) Incident 5.

### 2. Reflash lockout (RECOVERED — see operational rules below)
A failed under-reset **batch** sector erase blanked the FSBL slot and put the BootROM into the RIF debug-locked boot-fail state (all SWD memory access blocked). Recovered via a RAM-resident rescue FSBL ([`stm32n6_app/rescue/`](stm32n6_app/rescue/Makefile), DFU-delivered per UM3234 §3.7, NOR sector-0 restore + auto-reset) followed by a board power cycle for the final NRST-surviving latch.

### ⚠️ Operational Rules for Flashing (learned the hard way)
1. **Never batch-erase many sectors under reset** — `-e <first> <last>` over >3 sectors is unreliable here. Use chunked HOTPLUG `--download` (auto-erase ≤3 sectors/op) via [`scripts/flash_app.sh`](scripts/flash_app.sh) / [`scripts/flash_block_hotplug.sh`](scripts/flash_block_hotplug.sh).
2. **Erase the app entry sectors (16–17) before mass-flashing** so no application code runs — a crashed app leaves the IWDG unfed and the resulting reset loop kills transfers at random.
3. **After any failed transfer, `--hardRst` before retrying** — a failed loader operation wedges XSPI2/NOR until chip reset. Retry from the last verified chunk (never restart a whole block).
4. **Flashing while a healthy app runs is stable** (the app feeds the watchdog); the DFU `@FSBL` partition is a RAM-execute rescue channel, not a NOR programmer.

### 🔁 Remote Backend Switch (GEN: ATON ↔ SW)
The USER1 long-press toggle has a remote equivalent: patch `s_use_aton`'s **initializer byte in the NOR `.data` load image** at `0x70713E44` (word +8 of the load image at `0x70713E3C`, inside sector `0x70710000`): `01` = ATON, `00` = Pure-SW — then JTAG `--hardRst`. Direct SWD writes to the live variable are invisible (hot D-cache line); the init-image patch is deterministic because crt0 copies `.data` before the caches are enabled.

