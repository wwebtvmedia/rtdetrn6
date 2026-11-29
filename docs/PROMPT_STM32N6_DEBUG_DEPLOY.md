# 📱 Comprehensive STM32N6 Debugging, Deployment & LCD Handoff Prompt

## 📌 Context & Objective
You are the embedded systems and Edge AI specialist responsible for **firmware development, debugging, flashing, and LCD visual validation** on the **STM32N6570-DK discovery board** (ARM Cortex-M55 @ 800 MHz + Neural-ART NPU).
Your goal is to ensure the hybrid generative inference engine runs cleanly on-device, drives the LCD panel ($800 \times 480$), and renders sharp $96 \times 96$ generated images in real time without crashes or white-screen degradations.

---

## 🔌 Hardware & Target Specifications
* **Target Board**: STM32N6570-DK (Silicon Rev Z)
* **CPU Core**: ARM Cortex-M55 with Helium MVE vector extensions and Armv8-M TrustZone
* **NPU**: ST Neural-ART Hardware Neural Accelerator (ATON architecture)
* **Display**: Integrated 5-inch RGB LCD ($800 \times 480$, RGB565)
* **Debugger Interface**: ST-LINK V3 onboard (SWD @ 8000 kHz)
* **Virtual COM Port**: `/dev/ttyACM0` (115200 baud, 8-N-1)

---

## 🗺️ Memory Map & Buffer Architecture

### 1. External NOR Flash (`0x70000000`, XSPI2)
| Address | Size | Content |
| :--- | :--- | :--- |
| `0x70000000` | $64\text{ KB}$ | First Stage Boot Loader (FSBL) |
| `0x70100000` | $6.52\text{ MB}$ | Main Application Binary (`sb_display_trusted.bin`) |
| `0x71000000` | $8.61\text{ MB}$ | NetA NPU weights |
| `0x71900000` | $2.83\text{ MB}$ | NetB NPU weights |
| `0x71C00000` | $1.26\text{ MB}$ | NetC NPU weights |
| `0x71D40000` | $29.7\text{ MB}$ | 10-Block Drift weights |
| `0x73B00000` | $8.61\text{ MB}$ | NetASW Pure-SW weights |
| `0x74400000` | $2.83\text{ MB}$ | NetBSW Pure-SW weights |
| `0x74700000` | $1.26\text{ MB}$ | NetCSW Pure-SW weights |

### 2. External PSRAM (`0x90000000`, XSPI1, 32 MB) & Internal AXISRAM
| Address / Global | Section | Size | Role |
| :--- | :--- | :--- | :--- |
| `0x34000000` - `0x34400000` | AXISRAM | $4.2\text{ MB}$ | Baked NPU input/output buffers |
| `0x90075000` (`s_framebuffer`) | `.psram_bss` | $768\text{ KB}$ | LCD Display Framebuffer ($800 \times 480 \times 2\text{ B}$) |
| `0x90158800` (`s_output`) | `.psram_bss` | $110\text{ KB}$ | Final float output tensor ($96 \times 96 \times 3$ floats) |
| `0x91000000` (`s_sw_act`) | `.psram_bss` | $7.08\text{ MB}$ | Shared activation scratch arena (zeroed on boot) |
| `0x34028ac0` (`s_last_tile`) | Internal | $18.4\text{ KB}$ | RGB565 tile buffer ($96 \times 96 \times 2\text{ B}$) |

---

## ⚙️ Hardware Switch SW1 & Booting Protocol

The board's internal BootROM enforces hardware write protection on NOR Flash based on the **SW1** DIP switch:

```mermaid
flowchart TD
    subgraph ModeFlash["1. Flashing Mode (BOOT1 = 1)"]
        F1["Set SW1 Pin 2 to ON (BOOT1=1)"] --> F2["Press NRST (Black Button)"]
        F2 --> F3["BootROM unlocks NOR Flash"]
        F3 --> F4["Run ./scripts/flash_app.sh"]
    end

    subgraph ModeRun["2. XIP Execution Mode (BOOT1 = 0)"]
        R1["Set SW1 Pin 2 to OFF (BOOT1=0)"] --> R2["Press NRST (Black Button)"]
        R2 --> R3["BootROM executes FSBL @ 0x70000000"]
        R3 --> R4["App boots @ 0x70100000 -> LCD Turns ON"]
    end

    ModeFlash --> ModeRun
```

* **To Program Flash**: Set `BOOT1 = 1`, press **NRST**, run flash script.
* **To Run Application**: Set `BOOT1 = 0`, press **NRST**.

---

## 🛠️ Essential Tool Paths & CLI Commands

### Toolchain & Programmer Locations
* **STM32CubeProgrammer CLI**:
  `/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/STM32_Programmer_CLI`
* **External Flash Loader (`.stldr`)**:
  `/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr`
* **ARM GNU Toolchain**:
  `/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi/bin/`

---

## 💻 Standard Operational Workflow

### 1. Build and Sign Firmware
```bash
cd /home/pc/sby/enhancedoptimaltransport
./scripts/build_and_sign.sh
# Generates build/sb_display_trusted.bin (6,520,192 bytes)
```

### 2. Flash Application Binary
```bash
# Ensure BOOT1 = 1 on switch SW1, press NRST, then execute:
./scripts/flash_app.sh
```

### 3. Monitor Serial Output (UART)
```bash
python3 -c "
import serial, time
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
t0 = time.time()
while time.time() - t0 < 10:
    line = ser.readline()
    if line:
        print(line.decode('utf-8', errors='ignore').strip())
ser.close()
"
```

### 4. Dump Framebuffer & Verify Display Output via SWD
```bash
# Dump 800x480 RGB565 framebuffer from PSRAM
/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/STM32_Programmer_CLI \
    -c port=SWD freq=8000 -u 0x90075000 0xBB800 /tmp/s_framebuffer.bin

# Convert raw binary to PNG image
python3 -c "
import numpy as np
from PIL import Image

data = np.fromfile('/tmp/s_framebuffer.bin', dtype=np.uint16).reshape((480, 800))
r = ((data >> 11) & 0x1F) * 255 // 31
g = ((data >> 5) & 0x3F) * 255 // 63
b = (data & 0x1F) * 255 // 31
rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
img = Image.fromarray(rgb)
img.save('/tmp/stm32n6_lcd_dump.png')
print('Framebuffer saved to /tmp/stm32n6_lcd_dump.png (Unique colors:', len(np.unique(data)), ')')
"
```

---

## 🔍 Key Firmware Fixes Already Implemented
1. **$96 \times 96 \times 3$ Output Tensor Geometry**:
   - `float_nchw_to_rgb565` correctly indexes `H=96, W=96` ($27,648$ floats) instead of reading out-of-bounds uninitialized PSRAM memory.
2. **Lazy Drift Initialization**:
   - `App_AI_Drift_Init()` is deferred on demand inside `run_live_drift_preemptible()`. This prevents eager boot crashes while in default **BAKED MODE**.
3. **PSRAM Coherency & Prefetch**:
   - `s_sw_act` ($7.08\text{ MB}$) allocated in `.psram_bss` and zero-initialized.
   - XSPI1 prefetch disabled (`MODIFY_REG(XSPI1->CR, XSPI_CR_NOPREF, ...)`).
   - CPU D-cache clean/invalidation (`SCB_CleanDCache_by_Addr`) placed around all tensor transitions.
