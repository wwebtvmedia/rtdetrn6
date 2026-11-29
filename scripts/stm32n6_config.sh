#!/bin/bash
# ============================================================================
# STM32N6 COMMON CONFIGURATION
# ============================================================================

# Tool Paths
CUBEPROG_BIN_DIR="/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin"
PROG="$CUBEPROG_BIN_DIR/STM32_Programmer_CLI"
SIGN="$CUBEPROG_BIN_DIR/STM32_SigningTool_CLI"
EL="$CUBEPROG_BIN_DIR/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr"

# Project Paths — derive from THIS file's location so the config works no
# matter where the caller is or which script sourced it. (Was $(pwd) when
# every .sh lived at the project root.)
_CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$_CFG_DIR/.." && pwd)"
SCRIPTS_DIR="$_CFG_DIR"
APP_DIR="$PROJECT_ROOT/stm32n6_app"
STAI_OUTPUT="$PROJECT_ROOT/st_ai_output"
STM32CUBE_DIR="/home/pc/sby/STM32CubeN6"

# Memory Addresses
ADDR_FSBL="0x70000000"
ADDR_APP="0x70100000"
ADDR_WEIGHTS="0x71000000"

# Flash Chunk Size (192 KB = 3 * 64KB sectors, strictly sector-aligned to prevent erase collisions & under 225KB bug)
CHUNK_SIZE=196608 # 192 KB (3 * 65536)

# Common Echo Helpers
echo_info() { echo -e "\033[0;34m[INFO]\033[0m $1"; }
echo_success() { echo -e "\033[0;32m[SUCCESS]\033[0m $1"; }
echo_error() { echo -e "\033[0;31m[ERROR]\033[0m $1"; exit 1; }
