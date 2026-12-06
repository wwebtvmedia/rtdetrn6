#!/bin/bash
# ============================================================================
# STM32N6 COMPLETE PIPELINE: QUANTIZE, CODEGEN, COMPILE, SIGN & FLASH
# ============================================================================
# Master script to execute the full end-to-end deployment workflow:
#   1. Export PyTorch checkpoint -> ONNX graphs (Generator & Drift blocks)
#   2. Generate calibration data
#   3. Split generator into 3 conv segments & QDQ INT8 quantize (netA, netB, netC)
#   4. ST Edge AI Code Generation:
#        - 3x NPU (Neural-ART) segments with dedicated octoFlash/hyperRAM mappings
#        - 3x Pure-SW fallback segments (Lite -E)
#        - 10x Drift sub-networks (classic c-api forward_conv2d)
#   5. Sync headers, requant scales, baked embeddings & pack weights
#   6. Compile firmware application (Arm GNU Toolchain Cortex-M55 / Helium)
#   7. Sign FSBL & App binaries with STM32 Signing Tool
#   8. (Optional) Flash external NOR flash (MX66UW1G45G) & 100% byte verification
# ============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

STEDGEAI="/home/pc/opt/ST/STEdgeAI_4.1/4.1/Utilities/linux/stedgeai"
TOOLCHAIN_DIR="/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi"
ONNX_DIR="$PROJECT_ROOT/enhanced_label_sb/onnx"
APP_DRIFT_DIR="$APP_DIR/App/drift"
DRIFT_BLOCKS=(head down1 down2_conv down2_block mid1 mid2 up2_conv up2_block up1 tail)

# Parse arguments
CHECKPOINT_SRC=""
DO_FLASH=0
SKIP_EXPORT=0
SKIP_CODEGEN=0
DO_AUDIT=1

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -c, --checkpoint <path>   Specify champion PyTorch checkpoint to deploy"
    echo "                            (default: remote_downloads/checkpoints/best_cg_dsot_ep100.pt)"
    echo "  --flash                   Flash all signed binaries & weights to STM32N6 board"
    echo "  --skip-export             Skip PyTorch -> ONNX export step"
    echo "  --skip-codegen            Skip ST Edge AI code generation"
    echo "  --no-audit                Skip local ATON emulator and NaN integrity audit"
    echo "  -h, --help                Show this help message"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--checkpoint)
            CHECKPOINT_SRC="$2"
            shift 2
            ;;
        --flash)
            DO_FLASH=1
            shift
            ;;
        --skip-export)
            SKIP_EXPORT=1
            shift
            ;;
        --skip-codegen)
            SKIP_CODEGEN=1
            shift
            ;;
        --no-audit)
            DO_AUDIT=0
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo_error "Unknown option: $1"
            ;;
    esac
done

# Default champion checkpoint fallback resolution
if [ -z "$CHECKPOINT_SRC" ]; then
    if [ -f "$PROJECT_ROOT/remote_downloads/checkpoints/best_cg_dsot_v4_best.pt" ]; then
        CHECKPOINT_SRC="$PROJECT_ROOT/remote_downloads/checkpoints/best_cg_dsot_v4_best.pt"
    elif [ -f "$PROJECT_ROOT/remote_downloads/checkpoints/best_cg_dsot_ep100.pt" ]; then
        CHECKPOINT_SRC="$PROJECT_ROOT/remote_downloads/checkpoints/best_cg_dsot_ep100.pt"
    elif [ -f "$PROJECT_ROOT/remote_downloads/checkpoints/best_rflow_ep300_final.pt" ]; then
        CHECKPOINT_SRC="$PROJECT_ROOT/remote_downloads/checkpoints/best_rflow_ep300_final.pt"
    else
        CHECKPOINT_SRC="$PROJECT_ROOT/enhanced_label_sb/checkpoints/latest.pt"
    fi
fi

echo_info "============================================================================"
echo_info "STM32N6 FULL QUANTIZATION, CODE GENERATION & COMPILATION PIPELINE"
echo_info "============================================================================"
echo_info "Target Checkpoint : $CHECKPOINT_SRC"
echo_info "Project Root      : $PROJECT_ROOT"
echo_info "STEdgeAI Tool     : $STEDGEAI"
echo_info "Toolchain Dir     : $TOOLCHAIN_DIR"
echo_info "Flash to Board    : $([ $DO_FLASH -eq 1 ] && echo 'YES' || echo 'NO')"
echo_info "============================================================================"

# Verification of prerequisites
[ -f "$CHECKPOINT_SRC" ]          || echo_error "Checkpoint not found at $CHECKPOINT_SRC"
[ -f "$STEDGEAI" ]                || echo_error "stedgeai not found at $STEDGEAI"
[ -f "$PROG" ]                    || echo_error "STM32_Programmer_CLI not found at $PROG"
[ -f "$SIGN" ]                    || echo_error "STM32_SigningTool_CLI not found at $SIGN"
[ -f "$EL" ]                      || echo_error "External loader not found at $EL"
[ -d "$STM32CUBE_DIR" ]           || echo_error "STM32CubeN6 not found at $STM32CUBE_DIR"
[ -d "$PROJECT_ROOT/.venv" ]      || echo_error "Virtual environment (.venv) not found."

cd "$PROJECT_ROOT"
source .venv/bin/activate

# Ensure target checkpoint is symlinked/copied to latest.pt for Python exporters
mkdir -p "$PROJECT_ROOT/enhanced_label_sb/checkpoints"
if [ "$(realpath "$CHECKPOINT_SRC")" != "$(realpath "$PROJECT_ROOT/enhanced_label_sb/checkpoints/latest.pt" 2>/dev/null)" ]; then
    echo_info "Setting active model checkpoint -> $PROJECT_ROOT/enhanced_label_sb/checkpoints/latest.pt"
    cp -f "$CHECKPOINT_SRC" "$PROJECT_ROOT/enhanced_label_sb/checkpoints/latest.pt"
fi

# ── STEP 1: EXPORT PYTORCH TO ONNX ──────────────────────────────────────────
if [ $SKIP_EXPORT -eq 0 ]; then
    echo_info "[1/9] Exporting Generator and Drift models to ONNX (Opset 14)..."
    python3 src/export_for_stm32.py
    python3 src/reexport_drift_modular.py
    echo_success "ONNX models exported to $ONNX_DIR."
else
    echo_info "[1/9] Skipping ONNX export step (--skip-export)."
fi

# ── STEP 2: CALIBRATION & GENERATOR QUANTIZATION ────────────────────────────
if [ $SKIP_CODEGEN -eq 0 ]; then
    echo_info "[2/9] Generating calibration data and splitting generator into conv segments..."
    python3 src/generate_calibration_data.py
    python3 stm32n6_app/scripts/split_generator_onnx.py
    python3 src/quantize_static.py
    python3 scripts/finalize_generator_segments.py
    echo_success "INT8 quantized generator segments created."

    # ── STEP 3: ST EDGE AI GENERATOR CODEGEN (NPU & SW) ─────────────────────
    echo_info "[3/9] Compiling generator segments via ST Edge AI (NPU & Pure-SW)..."
    SEG_WEIGHTS_ADDR_A=0x71000000
    SEG_WEIGHTS_ADDR_B=0x71900000
    SEG_WEIGHTS_ADDR_C=0x71C00000
    MPOOL_TEMPLATE="$PROJECT_ROOT/profiles/stm32n6_gen_npu.mpool"
    NPU_PROF_DIR="$PROJECT_ROOT/build/npu_profiles"
    mkdir -p "$NPU_PROF_DIR"

    for seg in A B C; do
        lc=$(echo "$seg" | tr 'A-Z' 'a-z')
        base_var="SEG_WEIGHTS_ADDR_$seg"; wbase="${!base_var}"
        seg_mpool="$NPU_PROF_DIR/stm32n6_seg$seg.mpool"
        seg_json="$NPU_PROF_DIR/neural_art_seg$seg.json"
        sed "s/0x71000000/$wbase/" "$MPOOL_TEMPLATE" > "$seg_mpool"
        
        PROF_NAME="allmems--O3"
        PROF_OPTS="--native-float --cache-maintenance --Ocache-opt --enable-virtual-mem-pools --Os --optimization 3 --Oauto-sched"
        cat > "$seg_json" <<EOF
{
    "Globals": {},
    "Profiles": {
        "$PROF_NAME": {
            "memory_pool": "$seg_mpool",
            "options": "$PROF_OPTS"
        }
    }
}
EOF
        # Generate NPU Neural-ART code
        rm -rf "$PROJECT_ROOT/workspace_seg$seg" "$PROJECT_ROOT/st_ai_output_seg$seg"
        "$STEDGEAI" generate \
            --model    "$ONNX_DIR/generator_seg${seg}_int8.onnx" \
            --target   stm32n6 \
            --st-neural-art "$PROF_NAME@$seg_json" --enable-epoch-controller \
            --name     "net$lc" \
            --workspace "$PROJECT_ROOT/workspace_seg$seg" \
            --output   "$PROJECT_ROOT/st_ai_output_seg$seg"
        
        # Generate Pure-SW fallback code
        rm -rf "$PROJECT_ROOT/workspace_seg${seg}_sw" "$PROJECT_ROOT/st_ai_output_seg${seg}_sw"
        "$STEDGEAI" generate \
            --model    "$ONNX_DIR/generator_seg${seg}_int8.onnx" \
            --target   stm32n6 \
            --st-neural-art=-E --binary \
            --name     "net${lc}sw" \
            --workspace "$PROJECT_ROOT/workspace_seg${seg}_sw" \
            --output   "$PROJECT_ROOT/st_ai_output_seg${seg}_sw"
    done

    # ── STEP 4: ST EDGE AI DRIFT BLOCKS CODEGEN ─────────────────────────────
    echo_info "[4/9] Compiling 10 drift blocks via ST Edge AI (legacy C API)..."
    "$SCRIPT_DIR/generate_drift_blocks_legacy.sh"
    
    # Sync drift C files into application
    mkdir -p "$APP_DRIFT_DIR"
    rm -f "$APP_DRIFT_DIR"/drift_*_details.h
    DRIFT_SYNC_EXTS=(.c .h _config.h _data.c _data.h _data_params.c _data_params.h)
    for name in "${DRIFT_BLOCKS[@]}"; do
        src_dir="$PROJECT_ROOT/st_ai_output_drift_legacy/$name"
        for ext in "${DRIFT_SYNC_EXTS[@]}"; do
            cp -f "$src_dir/drift_${name}${ext}" "$APP_DRIFT_DIR/"
        done
    done
    echo_success "ST Edge AI codegen complete and synced."
else
    echo_info "[2..4/9] Skipping code generation (--skip-codegen)."
fi

# ── STEP 5: SYNC HEADERS, REQUANT SCALES & BAKE WEIGHTS ─────────────────────
echo_info "[5/9] Synchronizing requant scales, attention weights, baked inputs & packing weights..."
python3 "$PROJECT_ROOT/stm32n6_app/scripts/export_attention_weights.py"
python3 "$SCRIPT_DIR/gen_seg_requant.py"
python3 "$PROJECT_ROOT/stm32n6_app/scripts/bake_inputs.py"
python3 "$SCRIPT_DIR/bake_drift_embeddings.py"
mkdir -p "$PROJECT_ROOT/build"
python3 "$SCRIPT_DIR/pack_drift_weights.py"
echo_success "Headers, attention weights and packed blobs synchronized successfully."

# ── STEP 6: VERIFICATION & AUDIT ────────────────────────────────────────────
if [ $DO_AUDIT -eq 1 ]; then
    echo_info "[6/9] Running local ATON quantization emulator and NaN/overflow audit..."
    python3 "$SCRIPT_DIR/verify_aton_quantization.py"
    python3 "$SCRIPT_DIR/verify_overflow_and_nan.py"
    echo_success "Verification audit PASSED with 0 NaNs and 0 overflows."
fi

# ── STEP 7: COMPILE FIRMWARE APPLICATION ────────────────────────────────────
echo_info "[7/9] Compiling STM32N6 firmware application (M55 + Helium MVE)..."
cd "$APP_DIR"
make clean
make -j"$(nproc)"
cd "$PROJECT_ROOT"
echo_success "Firmware compiled: $APP_DIR/build/sb_display.bin"

# ── STEP 8: SIGN FSBL & APPLICATION BINARIES ────────────────────────────────
echo_info "[8/9] Signing binaries for STM32N6 Secure/Non-Secure boot ROM..."
FSBL_PATH="$STM32CUBE_DIR/Projects/STM32N6570-DK/Templates/Template_FSBL_XIP/STM32CubeIDE/Boot/Debug/Template_XIP_FSBL.bin"
FSBL_SIGNED="$PROJECT_ROOT/build/Template_XIP_FSBL_trusted.bin"
APP_SIGNED="$PROJECT_ROOT/build/sb_display_trusted.bin"

[ -f "$FSBL_PATH" ] || echo_error "FSBL binary missing at $FSBL_PATH"
"$SCRIPT_DIR/stm32n6_sign.sh" "$FSBL_PATH"                 "$FSBL_SIGNED" fsbl
"$SCRIPT_DIR/stm32n6_sign.sh" "$APP_DIR/build/sb_display.bin" "$APP_SIGNED"  fsbl
echo_success "Binaries signed: $FSBL_SIGNED and $APP_SIGNED"

# ── STEP 9: OPTIONAL BOARD FLASHING & VERIFICATION ──────────────────────────
if [ $DO_FLASH -eq 1 ]; then
    echo_info "[9/9] Flashing to STM32N6570-DK external NOR Flash (MX66UW1G45G)..."
    python3 "$SCRIPT_DIR/reflash_and_readback_all.py"
    echo_success "Board flashed and 100% verified. Flip BOOT1 to XIP and reset."
else
    echo_info "[9/9] Skipping flashing. To flash to board, run:"
    echo_info "      python3 scripts/reflash_and_readback_all.py"
    echo_info "      or rerun this script with --flash"
fi

echo_info "============================================================================"
echo_success "PIPELINE COMPLETED SUCCESSFULLY!"
echo_info "============================================================================"
