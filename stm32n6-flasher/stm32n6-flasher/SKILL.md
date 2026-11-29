---
name: stm32n6-flasher
description: Verify, iterate, chunk, sign, flash, and verify STM32N6570-DK boards using STM32CubeProgrammer and STM32_SigningTool_CLI.
---

# STM32N6 Flasher Skill

This skill provides a reliable workflow for building, signing, and flashing applications to the STM32N6570-DK board. Due to the size of the external OSPI flash and the nature of the STM32CubeProgrammer, large binaries can cause verification timeouts. This workflow uses chunked flashing to ensure 100% data integrity.

## Prerequisites & Tools

The following tools and commands are used in this workflow:
- `STM32CubeProgrammer_CLI` (usually mapped to `$PROG`): Used to connect, erase, flash, and verify memory.
- `STM32_SigningTool_CLI` (usually mapped to `$SIGN`): Used to sign binaries with specific header versions (`-hv 2.1` for Rev Z, etc.).
- `split` (GNU coreutils): Used to chunk large binaries into 224KB segments to prevent verification errors.
- `lsusb`: To check for the presence of the ST-LINK debug probe.
- `stty` & `cat`: To monitor UART boot logs from `/dev/ttyACM0`.
- `make` & `arm-none-eabi-gcc`: To iterate and recompile source code.

## Workflow: Verify, Iterate, Flash, and Verify

When executing a flash iteration, strictly follow these steps:

### 1. Verification of Connection
Ensure the board is connected and responsive:
```bash
lsusb | grep ST-LINK
# Use the local config if available
source stm32n6_config.sh
$PROG -c port=SWD mode=Normal
```

### 2. Iterate (Compile)
If there are code changes, compile the project cleanly:
```bash
source stm32n6_config.sh
make clean && make -j$(nproc)
```

### 3. Sign the Binaries
Use the STM32 Signing Tool. The Header Version (`-hv`) must match the board revision (e.g., `-hv 2.1` for Rev Z/Cut 1.1).
```bash
source stm32n6_config.sh
$SIGN -bin path/to/FSBL.bin -nk -of 0x80000000 -t FSBL -o build/FSBL_SIGNED.bin -hv 2.1 -align
$SIGN -bin path/to/APP.bin -nk -of 0x80000000 -t APP -o build/APP_SIGNED.bin -hv 2.1 -align
```

### 4. Chunk the Binaries
Large binaries should be split into 224KB chunks to guarantee successful verification by STM32CubeProgrammer.
```bash
mkdir -p build/chunks
split -b 229376 build/FSBL_SIGNED.bin build/chunks/f_
split -b 229376 build/APP_SIGNED.bin build/chunks/a_
# Rename to .bin for CubeProgrammer compatibility
for f in build/chunks/*; do mv "$f" "${f}.bin"; done
```

### 5. Flash and Verify
Flash the chunks sequentially, using the external memory loader (`-el`). Erase the flash first, then write and verify each chunk. Calculate the offset for subsequent chunks (e.g., add `0x38000` for each 224KB chunk).

*Example addresses (adjust based on actual target memory map):*
- FSBL: `0x70000000`
- APP Chunk 1: `0x70100000`
- APP Chunk 2: `0x70138000` (0x70100000 + 224KB)

```bash
source stm32n6_config.sh
# Erase flash (Optional/Targeted)
$PROG -c port=SWD -el $EL -e all
# Flash FSBL
$PROG -c port=SWD -el $EL -d build/chunks/f_aa.bin 0x70000000 -v
# Flash App chunks
$PROG -c port=SWD -el $EL -d build/chunks/a_aa.bin 0x70100000 -v
$PROG -c port=SWD -el $EL -d build/chunks/a_ab.bin 0x70138000 -v
```

### 6. Verify Header via Read
Confirm that the STM32 header signature was successfully written:
```bash
$PROG -c port=SWD -el $EL -r8 0x70000000 16
```
*Expected Output:* You should see the magic bytes `53 54 4D 32` ("STM2") at the start.

### 7. Reset and Monitor
Reset the MCU and monitor the UART for logs:
```bash
$PROG -c port=SWD -rst
stty -F /dev/ttyACM0 115200 raw -echo
timeout 5s cat /dev/ttyACM0
```
