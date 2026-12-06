#!/bin/bash
# ============================================================================
# STM32N6 DEPLOYMENT PIPELINE — FULL AUTOMATION
# ============================================================================
# Generator runs as 3 ST Edge AI conv segments (netA/netB/netC) plus 2
# hand-written C attentions (sb_attention.c). Drift runs on-device as a chain
# of 11 CLASSIC-c-api sub-networks (drift_head … drift_tail, incl. mid_attn)
# for LIVE mode, and also ships per-class baked (z, text_embedding) pairs for
# BAKED mode.
#
# IMPORTANT — drift uses the CLASSIC c-api ("--c-api legacy"), NOT the lite
# runtime. The lite forward_lite_conv2d kernel produces NaN/garbage on this
# model (stedgeai_bug_report/KERNEL_ISOLATION.md); the classic non-lite
# forward_conv2d kernel is correct. The firmware (App/drift/, app_ai_display.c,
# Makefile) is wired to the classic ai_drift_<name>_run API accordingly.
#
#   1.  Calibration data
#   2.  Quantize the original generator.onnx -> 3 conv segments
#   3.  stedgeai generate x3  (netA/netB/netC, NPU/Neural-ART -> st_ai_output_seg{A,B,C}/)
#   3b. Sync netB/netC INT8 requant scales       -> App/seg_requant.h
#   3c. stedgeai generate x3  (netA/netB/netC, pure-SW/Lite -E -> st_ai_output_seg{A,B,C}_sw/)
#       The runtime-selectable SW backend (USER1 very-long-press toggles ATON<->SW).
#   4.  stedgeai generate x11 (drift blocks, classic c-api
#                             -> st_ai_output_drift_legacy/<name>/)
#   5.  Sync the 11 drift block classic-c-api files into stm32n6_app/App/drift/
#   6.  Bake per-class (z, text_embedding)       -> App/baked_inputs.h
#   7.  Bake per-(class,step) cond embedding     -> App/baked_drift_embeddings.h
#   8.  Pack drift block weights                 -> build/drift_weights.bin +
#                                                   App/drift_weights_map.h
#   9.  Compile firmware
#  10.  Sign FSBL + application
#  11.  Flash FSBL + app + netA/B/C (NPU) + drift + netA/B/C (SW) weights
# ============================================================================

set -e

# --- 1. CONFIGURATION ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/stm32n6_config.sh"

STEDGEAI="/home/pc/opt/ST/STEdgeAI_4.1/4.1/Utilities/linux/stedgeai"
TOOLCHAIN_DIR="/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi"

ONNX_DIR="$PROJECT_ROOT/enhanced_label_sb/onnx"
APP_DRIFT_DIR="$APP_DIR/App/drift"

# 10 stedgeai drift blocks. mid_attn is EXCLUDED — stedgeai mis-compiles the
# attention on-device (board output ~0.47x correct), so mid_attn runs as
# hand-written C (sb_spatial_split_attention / sb_attn_drift_mid, baked via
# stm32n6_app/scripts/export_attention_weights.py). The legacy classic-c-api
# pipeline consumes drift_<name>_full.onnx (from src/reexport_drift_modular.py).
DRIFT_BLOCKS=(head down1 down2_conv down2_block mid1 mid2 up2_conv up2_block up1 tail)

# --- 2. PREREQUISITES CHECK ---
echo_info "Checking prerequisites..."
[ -f "$STEDGEAI" ]                || echo_error "stedgeai not found at $STEDGEAI"
[ -f "$PROG" ]                    || echo_error "STM32_Programmer_CLI not found at $PROG"
[ -f "$SIGN" ]                    || echo_error "STM32_SigningTool_CLI not found at $SIGN"
[ -f "$EL" ]                      || echo_error "External loader not found at $EL"
[ -d "$STM32CUBE_DIR" ]           || echo_error "STM32CubeN6 not found at $STM32CUBE_DIR"
[ -d "$PROJECT_ROOT/.venv" ]      || echo_error "Virtual env (.venv) not found. Run 'python3 -m venv .venv' first."
[ -f "$ONNX_DIR/generator.onnx" ] || echo_error "generator.onnx missing — run src/export_for_stm32.py first."
for name in "${DRIFT_BLOCKS[@]}"; do
    [ -f "$ONNX_DIR/drift_${name}_full.onnx" ] || echo_error "drift_${name}_full.onnx missing — run src/reexport_drift_modular.py first."
done

cd "$PROJECT_ROOT"
source .venv/bin/activate

# --- 3. CALIBRATION ---------------------------------------------------------
echo_info "Step 1/11: generating calibration data..."
python3 src/generate_calibration_data.py
echo_success "Calibration data ready."

# --- 4. SPLIT + QUANTIZE GENERATOR ------------------------------------------
# Three-step: split FP32 generator.onnx into 3 conv-only segments at the two
# SpatialSplitAttention boundaries, INT8-QDQ-quantize each segment (Conv-only)
# against its own calibration set, then concretize spatial dims and decompose
# DepthToSpace so atonn / stedgeai will accept the result. The older one-shot
# quantize_segments_from_original.py was retired in 286691a — it depended on
# helper functions (simplify_onnx, fix_dcr_mode, ...) that have since been
# removed from src/quantize_static.py.
echo_info "Step 2/11: split generator.onnx + quantize each conv segment..."
python3 stm32n6_app/scripts/split_generator_onnx.py
python3 src/quantize_static.py
python3 scripts/finalize_generator_segments.py
echo_success "generator_seg{A,B,C}_int8.onnx ready."

# --- 5. ST EDGE AI: GENERATOR SEGMENTS (NPU / Neural-ART) -------------------
# Real NPU build of the 3 conv segments. atonn DOES ingest these (the INT8 conv
# segments + 2 C attentions split out the attention that atonn couldn't handle);
# the earlier "atonn can't ingest" note referred to the monolithic generator.
#
# TWO baked-address constraints must be satisfied per segment, or the NPU writes
# garbage all over memory (root cause of the "green fill then black" bug):
#   1. ACTIVATIONS (hyperRAM / PSRAM): the stock profile pools the WHOLE PSRAM at
#      0x90000000, which overlaps the firmware framebuffer + I/O buffers. We use a
#      project-local profile (profiles/neural_art_gen_npu.json ->
#      profiles/stm32n6_gen_npu.mpool) that relocates hyperRAM to 0x91000000-
#      0x92000000 (disjoint from the firmware .psram_bss at 0x90000000-0x91000000,
#      enforced by the linker PSRAM LENGTH=16M).
#   2. WEIGHTS (octoFlash / XSPI2): weights are BAKED at the octoFlash offset and
#      memory-mapped (the firmware never calls set_weights). All 3 nets cannot
#      share 0x71000000 — netB/netC would read netA's weights. So each segment is
#      generated with its OWN octoFlash offset matching where flash_hybrid.sh
#      flashes its atonbuf.xSPI2.raw and the NET{A,B,C}_WEIGHTS_ADDR defines in
#      App/app_ai_display.c. KEEP THESE THREE IN SYNC.
SEG_WEIGHTS_ADDR_A=0x71000000   # == NETA_WEIGHTS_ADDR / flash_hybrid.sh
SEG_WEIGHTS_ADDR_B=0x71900000   # == NETB_WEIGHTS_ADDR
SEG_WEIGHTS_ADDR_C=0x71C00000   # == NETC_WEIGHTS_ADDR
MPOOL_TEMPLATE="$PROJECT_ROOT/profiles/stm32n6_gen_npu.mpool"   # hyperRAM @0x91000000, octoFlash @0x71000000
NPU_PROF_DIR="$PROJECT_ROOT/build/npu_profiles"
mkdir -p "$NPU_PROF_DIR"
echo_info "Step 3/11: stedgeai generate x3 (netA/netB/netC, NPU / Neural-ART)..."
for seg in A B C; do
    lc=$(echo "$seg" | tr 'A-Z' 'a-z')
    base_var="SEG_WEIGHTS_ADDR_$seg"; wbase="${!base_var}"
    # Per-seg memory profile: relocated activations (template) + per-seg weight base.
    seg_mpool="$NPU_PROF_DIR/stm32n6_seg$seg.mpool"
    seg_json="$NPU_PROF_DIR/neural_art_seg$seg.json"
    sed "s/0x71000000/$wbase/" "$MPOOL_TEMPLATE" > "$seg_mpool"   # only octoFlash uses 0x71000000
    # All 3 segs use --O3. (netA's epochs 13->14 2-epoch EC block does NOT hang —
    # the WFE-clock-gating fix + the firmware's busy-poll run loop handle it. An
    # earlier --Oauto special-case for netA was dropped: it produced byte-identical
    # garbage output to --O3, so scheduling is not the netA-output problem. See
    # project_stm32n6_npu_roadmap memory: netA garbage is an on-device SW-float
    # kernel divergence vs onnxruntime, independent of the schedule.)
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
    rm -rf "$PROJECT_ROOT/workspace_seg$seg" "$PROJECT_ROOT/st_ai_output_seg$seg"
    "$STEDGEAI" generate \
        --model    "$ONNX_DIR/generator_seg${seg}_int8.onnx" \
        --target   stm32n6 \
        --st-neural-art "$PROF_NAME@$seg_json" --enable-epoch-controller \
        --name     "net$lc" \
        --workspace "$PROJECT_ROOT/workspace_seg$seg" \
        --output   "$PROJECT_ROOT/st_ai_output_seg$seg"
    # Sanity: NPU atonbuf weight blob must have been produced.
    raw="$PROJECT_ROOT/st_ai_output_seg$seg/net${lc}_atonbuf.xSPI2.raw"
    [ -f "$raw" ] || echo_error "  net$lc: NPU atonbuf not produced (check workspace_seg$seg log)"
    echo_success "  net$lc generated (NPU, weights@$wbase, $(stat -c%s "$raw") B)."
done

# Sync the netB/netC INT8 input requant scales (App/seg_requant.h) to whatever the
# freshly-generated segments carry. The firmware quantizes the C-attention outputs
# to INT8 with these before the NPU net; stale values -> netB/netC dequantize wrong
# -> full-white image on-device. Read them from stai_net{b,c}.h so they can't rot.
echo_info "Step 3b/11: syncing netB/netC requant scales -> App/seg_requant.h ..."
python3 "$SCRIPT_DIR/gen_seg_requant.py"
echo_success "seg_requant.h regenerated."

# Pure-SW (CPU/Lite) generator segments — the runtime-selectable backend to the
# NPU nets (USER1 long-press toggles s_use_aton). Same source ONNX, but built
# with --st-neural-art=-E (CPU fallback) and distinct --name net{a,b,c}sw so
# both backends link side-by-side. External weights (--binary) flashed after the
# drift blob; bound via stai_netXsw_set_weights. NCHW + user-allocatable I/O, so
# the firmware feeds these without the NHWC transpose the NPU path needs.
echo_info "Step 3c/11: stedgeai generate x3 (netA/netB/netC, pure-SW / Lite -E)..."
for seg in A B C; do
    lc=$(echo "$seg" | tr 'A-Z' 'a-z')
    rm -rf "$PROJECT_ROOT/workspace_seg${seg}_sw" "$PROJECT_ROOT/st_ai_output_seg${seg}_sw"
    "$STEDGEAI" generate \
        --model    "$ONNX_DIR/generator_seg${seg}_int8.onnx" \
        --target   stm32n6 \
        --st-neural-art=-E --binary \
        --name     "net${lc}sw" \
        --workspace "$PROJECT_ROOT/workspace_seg${seg}_sw" \
        --output   "$PROJECT_ROOT/st_ai_output_seg${seg}_sw"
    dbin="$PROJECT_ROOT/st_ai_output_seg${seg}_sw/net${lc}sw_data.bin"
    [ -f "$dbin" ] || echo_error "  net${lc}sw: SW weights not produced (check workspace_seg${seg}_sw log)"
    echo_success "  net${lc}sw generated (pure-SW, $(stat -c%s "$dbin") B)."
done

# --- 6. ST EDGE AI: DRIFT BLOCKS (LIVE mode, classic c-api) -----------------
# Classic c-api ("--c-api legacy") so Conv runs through the correct non-lite
# forward_conv2d kernel (the lite kernel NaNs on this model). Output ->
# st_ai_output_drift_legacy/<name>/. See generate_drift_blocks_legacy.sh.
echo_info "Step 4/11: stedgeai generate x11 drift blocks (classic c-api)..."
"$SCRIPT_DIR/generate_drift_blocks_legacy.sh"
echo_success "Drift blocks generated under st_ai_output_drift_legacy/."

# --- 7. SYNC DRIFT BLOCK C FILES INTO THE APP -------------------------------
# The classic c-api splits each network across multiple TUs. Sync the whole
# set (NOT the old single _details.h, which the lite codegen produced and
# which no longer exists). The Makefile picks these up via
#   C_SRCS += $(wildcard App/drift/drift_*.c)
echo_info "Step 5/11: syncing drift block classic-c-api files into $APP_DRIFT_DIR ..."
mkdir -p "$APP_DRIFT_DIR"
# Drop any stale lite-codegen artifacts (e.g. *_details.h) before re-syncing.
rm -f "$APP_DRIFT_DIR"/drift_*_details.h
DRIFT_SYNC_EXTS=(.c .h _config.h _data.c _data.h _data_params.c _data_params.h)
for name in "${DRIFT_BLOCKS[@]}"; do
    src_dir="$PROJECT_ROOT/st_ai_output_drift_legacy/$name"
    for ext in "${DRIFT_SYNC_EXTS[@]}"; do
        f="$src_dir/drift_${name}${ext}"
        [ -f "$f" ] || echo_error "missing $f — drift codegen failed?"
        cp "$f" "$APP_DRIFT_DIR/"
    done
done
echo_success "11 drift blocks synced into App/drift/ (classic c-api file set)."

# --- 8. BAKE (z, text_embedding) PAIRS (BAKED mode) -------------------------
echo_info "Step 6/11: baking per-class (z, text_embedding) into baked_inputs.h..."
python3 stm32n6_app/scripts/bake_inputs.py
echo_success "baked_inputs.h regenerated."

# --- 9. BAKE DRIFT COND EMBEDDINGS ------------------------------------------
echo_info "Step 7/11: baking per-(class,step) drift cond embeddings..."
python3 scripts/bake_drift_embeddings.py
echo_success "baked_drift_embeddings.h regenerated."

# --- 10. PACK DRIFT WEIGHTS -------------------------------------------------
echo_info "Step 8/11: packing drift block weights into build/drift_weights.bin..."
mkdir -p "$PROJECT_ROOT/build"
python3 scripts/pack_drift_weights.py
echo_success "drift_weights.bin + drift_weights_map.h regenerated."

# --- 11. COMPILE ------------------------------------------------------------
echo_info "Step 9/11: compiling STM32N6 application..."
cd "$APP_DIR"
make clean
make \
    STM32CUBE_DIR="$STM32CUBE_DIR" \
    TOOLCHAIN_DIR="$TOOLCHAIN_DIR" \
    STAI_DIR="$STAI_OUTPUT" \
    -j"$(nproc)"
cd "$PROJECT_ROOT"
echo_success "Firmware compiled: $APP_DIR/build/sb_display.bin"

# --- 12. SIGN ---------------------------------------------------------------
# STM32N6 ROM bootloader only boots binaries with a valid "STM2" header.
# Sign both FSBL and the application via the centralized signing script.
# The script auto-detects the board's HV version (board must be in Dev boot
# mode, BOOT1=1).
echo_info "Step 10/11: signing FSBL + application..."
FSBL_PATH="$STM32CUBE_DIR/Projects/STM32N6570-DK/Templates/Template_FSBL_XIP/STM32CubeIDE/Boot/Debug/Template_XIP_FSBL.bin"
FSBL_SIGNED="$PROJECT_ROOT/build/Template_XIP_FSBL_trusted.bin"
APP_SIGNED="$PROJECT_ROOT/build/sb_display_trusted.bin"
[ -f "$FSBL_PATH" ] || echo_error "FSBL not found at $FSBL_PATH"
"$SCRIPT_DIR/stm32n6_sign.sh" "$FSBL_PATH"                 "$FSBL_SIGNED" fsbl
"$SCRIPT_DIR/stm32n6_sign.sh" "$APP_DIR/build/sb_display.bin" "$APP_SIGNED"  fsbl
echo_success "Signed."

# --- 13. FLASH --------------------------------------------------------------
echo_info "Step 11/11: flashing (board must be in Development boot mode)..."
"$SCRIPT_DIR/flash_hybrid.sh"

echo_success "Deployment complete — flip BOOT1 to XIP and press NRST."
