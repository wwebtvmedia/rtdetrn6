/**
 * app_rtdetr_camera.c — STM32N6570-DK Live Camera (IMX335 + DCMIPP + ISP)
 *                       + Neural-ART NPU RT-DETR-N6-Depth (Box + Shape Mask + Depth)
 *                       + 3D Robot Arm Grasp Pose Telemetry (UART1 + 800x480 LCD).
 *
 * Uses the EXACT SAME Static INT8 QDQ ONNX model tested on PC (`test_camera_pc.py`)
 * compiled by ST Edge AI 4.0 into `st_ai_output_rtdetr_n6/`.
 *
 * Pipeline per frame:
 *   1. DCMIPP Pipe1 + IMX335 + ST ISP captures 800x480 RGB565 frame into PSRAM `s_cam_fb`
 *   2. Copy camera frame to LCD framebuffer `s_lcd_fb` & downsample to NPU input [1,3,256,256] INT8
 *   3. Clean D-cache -> run `stai_rtdetr_n6_run()` on Neural-ART NPU -> invalidate D-cache
 *   4. Decode all 6 NPU outputs (NMS-free):
 *        - OUT_1: cls_logits  [1, C, 8, 8]
 *        - OUT_2: boxes       [1, 4, 8, 8]
 *        - OUT_3: obj_depth   [1, 2, 8, 8]
 *        - OUT_4: depth_map   [1, 1, 64, 64]
 *        - OUT_5: mask_coeffs [1, P, 8, 8]
 *        - OUT_6: mask_protos [1, P, 64, 64]
 *   5. For each detection:
 *        - Reconstruct 64x64 shape mask inside bounding box (`sigmoid(coeffs . protos)`)
 *        - Compute exact shape centroid, PCA grasp angle (deg), minor-axis grip width (m)
 *        - Compute foreground-only mask median depth fused with query depth (weighted by sigma)
 *        - Backproject via `rtdetr_project_3d()` (from `robot_calib.h`) -> Robot Base (X, Y, Z)
 *   6. Overlay bounding boxes, shape contour, grasp axis, and depth inset on 800x480 LCD
 *      and transmit compact JSON pose packets over UART1 (115200 baud) to robot controller.
 */

#include "app_rtdetr_camera.h"
#include "main.h"
#include "robot_calib.h"
#ifdef RTDETR_ENABLE_CONVEYOR
#include "conveyor_tracker.h"
static ConveyorTracker_t s_conveyor;
static const float s_arm_ee_home_m[3] = { 0.30f, 0.00f, 0.38f };
#endif
#include "fonts.h"
#include "stai.h"
#include "stai_ext.h"
#include "stai_rtdetr_n6.h"
#include "stm32n6570_discovery.h"
#include "stm32n6570_discovery_bus.h"
#include "stm32n6570_discovery_camera.h"
#include "stm32n6570_discovery_lcd.h"
#include "stm32n6570_discovery_xspi.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

extern void uart_log(const char *s);

#ifndef RTDETR_DISPLAY_ONLY
#define RTDETR_DISPLAY_ONLY 0
#endif

#ifndef RTDETR_NPU_DECIMATE
#define RTDETR_NPU_DECIMATE 2U
#endif

#ifndef RTDETR_TRACE
#define RTDETR_TRACE 0
#endif

#if RTDETR_TRACE
#define TRACE_LOG(s) uart_log(s)
#else
#define TRACE_LOG(s) ((void)0)
#endif

#if defined(BSP_CAMERA_USE_I2C2) && BSP_CAMERA_USE_I2C2
/* EDK32N6570$CR4 routes the camera connector I2C to I2C2 (PD14/PD4)
 * rather than I2C1 (PH9/PC1, CR5). Redirect BSP_CAMERA's I2C1 calls. */
int32_t __wrap_BSP_I2C1_Init(void) { return BSP_I2C2_Init(); }
int32_t __wrap_BSP_I2C1_DeInit(void) { return BSP_I2C2_DeInit(); }
int32_t __wrap_BSP_I2C1_ReadReg16(uint16_t DevAddr, uint16_t Reg, uint8_t *pData, uint16_t Length)
{
    return BSP_I2C2_ReadReg16(DevAddr, Reg, pData, Length);
}
int32_t __wrap_BSP_I2C1_WriteReg16(uint16_t DevAddr, uint16_t Reg, uint8_t *pData, uint16_t Length)
{
    return BSP_I2C2_WriteReg16(DevAddr, Reg, pData, Length);
}
#endif

extern int32_t __real_IMX335_SetExposure(void *pObj, int32_t exposure);
int32_t __wrap_IMX335_SetExposure(void *pObj, int32_t exposure)
{
    int32_t rc = __real_IMX335_SetExposure(pObj, exposure);
    /* ISP_Algo_AEC_Init passes exposure_min=0; when VMAX reads 0 right after
     * streaming start, shutter=0-0 fails the <9 check unless clamped >= 100 us. */
    if (rc != 0 && exposure < 100) {
        rc = __real_IMX335_SetExposure(pObj, 100);
    }
    return rc;
}

/* Keep STM32N6570_APP.ld NOR dead-page skip section active on this board */
__attribute__((section(".dead_page_skip_data"), used))
const uint8_t sb_dead_page_skip[512] = {0};

/* ── Internal AXISRAM Ping-Pong Framebuffers (256x256, zero PSRAM, zero copy) */
__attribute__((aligned(32)))
static uint16_t s_cam_fb[2][RTDETR_CAM_H * RTDETR_CAM_W];
static volatile uint32_t s_cam_ready_idx = 0;
static volatile uint32_t s_cam_write_idx = 0;

static volatile uint32_t s_lcd_swap_pending_addr = 0;
extern LTDC_HandleTypeDef hlcd_ltdc;

/* ── ST.AI Network Context & Baked NPU I/O Buffer Pointers ───────────────── */
static uint8_t s_net_ctx[STAI_RTDETR_N6_CONTEXT_SIZE] __attribute__((aligned(32)));
static stai_network *s_net = (stai_network *)s_net_ctx;
static stai_ptr s_in_ptrs[STAI_RTDETR_N6_IN_NUM];
static stai_ptr s_out_ptrs[STAI_RTDETR_N6_OUT_NUM];

static volatile uint32_t s_cam_frame_ready = 0;
static volatile uint32_t s_cam_err = 0;
static uint32_t s_cam_ok = 0;
static uint32_t s_npu_ok = 0;
static uint32_t s_frame_counter = 0;
static uint32_t s_cam_frame_seq = 0;
static uint32_t s_last_npu_seq = 0;
static uint32_t s_last_cam_tick = 0;
static rtdetr_det3d_t s_last_dets[RTDETR_MAX_DETS];
static int s_last_n_dets = 0;
static uint8_t s_npu_enabled = 1U;
static uint32_t s_btn_prev = 0;
static uint32_t s_btn_last_tick = 0;

/* Quantization scales & offsets auto-synced from ST Edge AI generated header */
static const float   k_in_scale[]  = STAI_RTDETR_N6_IN_1_SCALES;
static const int32_t k_in_zp[]     = STAI_RTDETR_N6_IN_1_OFFSETS;
static const float   k_o1_scale[]  = STAI_RTDETR_N6_OUT_1_SCALES;
static const int32_t k_o1_zp[]     = STAI_RTDETR_N6_OUT_1_OFFSETS;
static const float   k_o2_scale[]  = STAI_RTDETR_N6_OUT_2_SCALES;
static const int32_t k_o2_zp[]     = STAI_RTDETR_N6_OUT_2_OFFSETS;
static const float   k_o3_scale[]  = STAI_RTDETR_N6_OUT_3_SCALES;
static const int32_t k_o3_zp[]     = STAI_RTDETR_N6_OUT_3_OFFSETS;
static const float   k_o4_scale[]  = STAI_RTDETR_N6_OUT_4_SCALES;
static const int32_t k_o4_zp[]     = STAI_RTDETR_N6_OUT_4_OFFSETS;
static const float   k_o5_scale[]  = STAI_RTDETR_N6_OUT_5_SCALES;
static const int32_t k_o5_zp[]     = STAI_RTDETR_N6_OUT_5_OFFSETS;
static const float   k_o6_scale[]  = STAI_RTDETR_N6_OUT_6_SCALES;
static const int32_t k_o6_zp[]     = STAI_RTDETR_N6_OUT_6_OFFSETS;

/* Scratch buffers in internal RAM for shape mask & depth median */
static uint8_t s_obj_mask[64 * 64];
static float   s_depth_samples[256];

/* Precomputed LUTs to eliminate per-pixel float math in preprocess & depth inset */
static int8_t   s_r_lut[32];
static int8_t   s_g_lut[64];
static int8_t   s_b_lut[32];
static uint16_t s_depth_lut[256];

/* ── System Tick & Camera Interrupt Handlers ─────────────────────────────── */
void SysTick_Handler(void)
{
    HAL_IncTick();
}

void DCMIPP_IRQHandler(void)
{
    BSP_CAMERA_IRQHandler(0);
}

void CSI_IRQHandler(void)
{
    HAL_DCMIPP_CSI_IRQHandler(&hcamera_dcmipp);
}

void LTDC_UP_IRQHandler(void)
{
    LTDC_TypeDef *ltdc = LTDC_NS;
    uint32_t isr = ltdc->ISR;
    ltdc->ICR = isr; /* Clear all pending LTDC flags (LIF, RRIF, etc.) */
    if (isr & LTDC_ISR_LIF) {
        uint32_t pending = s_lcd_swap_pending_addr;
        if (pending != 0U) {
            LTDC_Layer1_NS->CFBAR = pending;
            LTDC_Layer1_NS->RCR   = LTDC_LxRCR_IMR | LTDC_LxRCR_GRMSK;
            s_lcd_swap_pending_addr = 0U;
        }
    }
}

void LTDC_LO_IRQHandler(void)
{
    LTDC_UP_IRQHandler();
}

static inline void iwdg_kick(void)
{
    IWDG->KR = 0x0000AAAAu;
}

void BSP_CAMERA_FrameEventCallback(uint32_t Instance)
{
    (void)Instance;
    /* In SNAPSHOT mode, Pipe1 is now stopped; s_cam_write_idx holds the exact completed frame. */
    s_cam_ready_idx = s_cam_write_idx;
    s_cam_frame_ready = 1U;
}

void BSP_CAMERA_PipeErrorCallback(uint32_t Instance)
{
    (void)Instance;
    s_cam_err = 1U;
    s_cam_frame_ready = 0U;
}

void BSP_CAMERA_ErrorCallback(uint32_t Instance)
{
    (void)Instance;
    s_cam_err = 1U;
    s_cam_frame_ready = 0U;
}

/* Override BSP __weak MX_DCMIPP_Init to decimate camera capture to 1/2 rate (~15 fps),
 * halving XSPI1 PSRAM write bandwidth to prevent DCMIPP Pipe1 FIFO overruns. */
HAL_StatusTypeDef MX_DCMIPP_Init(DCMIPP_HandleTypeDef *hdcmipp)
{
    DCMIPP_PipeConfTypeDef pPipeConf = {0};
    DCMIPP_CSI_PIPE_ConfTypeDef pCSIPipeConf = {0};
    DCMIPP_CSI_ConfTypeDef csiconf = {0};
    DCMIPP_DownsizeTypeDef DonwsizeConf = {0};

    if (HAL_DCMIPP_Init(hdcmipp) != HAL_OK) {
        return HAL_ERROR;
    }

    csiconf.DataLaneMapping = DCMIPP_CSI_PHYSICAL_DATA_LANES;
    csiconf.NumberOfLanes   = DCMIPP_CSI_TWO_DATA_LANES;
    csiconf.PHYBitrate      = DCMIPP_CSI_PHY_BT_1600;
    if (HAL_DCMIPP_CSI_SetConfig(hdcmipp, &csiconf) != HAL_OK) {
        return HAL_ERROR;
    }
    if (HAL_DCMIPP_CSI_SetVCConfig(hdcmipp, DCMIPP_VIRTUAL_CHANNEL0, DCMIPP_CSI_DT_BPP10) != HAL_OK) {
        return HAL_ERROR;
    }

    pCSIPipeConf.DataTypeMode = DCMIPP_DTMODE_DTIDA;
    pCSIPipeConf.DataTypeIDA  = DCMIPP_DT_RAW10;
    pCSIPipeConf.DataTypeIDB  = DCMIPP_DT_RAW10;
    if (HAL_DCMIPP_CSI_PIPE_SetConfig(hdcmipp, DCMIPP_PIPE1, &pCSIPipeConf) != HAL_OK) {
        return HAL_ERROR;
    }

    pPipeConf.FrameRate         = DCMIPP_FRAME_RATE_ALL;
    pPipeConf.PixelPackerFormat = DCMIPP_PIXEL_PACKER_FORMAT_RGB565_1;
    pPipeConf.PixelPipePitch    = RTDETR_CAM_W * 2U;
    if (HAL_DCMIPP_PIPE_SetConfig(hdcmipp, DCMIPP_PIPE1, &pPipeConf) != HAL_OK) {
        return HAL_ERROR;
    }

    /* 1/2 H & V decimation (2592x1944 -> 1296x972) so Downsize stays within <= 0xFFFF ratio */
    DCMIPP_DecimationConfTypeDef DecConf = {0};
    DecConf.HRatio = DCMIPP_HDEC_1_OUT_2;
    DecConf.VRatio = DCMIPP_VDEC_1_OUT_2;
    if (HAL_DCMIPP_PIPE_SetDecimationConfig(hdcmipp, DCMIPP_PIPE1, &DecConf) != HAL_OK) {
        return HAL_ERROR;
    }
    if (HAL_DCMIPP_PIPE_EnableDecimation(hdcmipp, DCMIPP_PIPE1) != HAL_OK) {
        return HAL_ERROR;
    }

    /* Hardware downsize 1296x972 -> 256x256 directly in DCMIPP Pipe1 */
    DonwsizeConf.HRatio     = 41472;
    DonwsizeConf.VRatio     = 31104;
    DonwsizeConf.HSize      = RTDETR_CAM_W;
    DonwsizeConf.VSize      = RTDETR_CAM_H;
    DonwsizeConf.HDivFactor = 202;
    DonwsizeConf.VDivFactor = 269;
    if (HAL_DCMIPP_PIPE_SetDownsizeConfig(hdcmipp, DCMIPP_PIPE1, &DonwsizeConf) != HAL_OK) {
        return HAL_ERROR;
    }
    if (HAL_DCMIPP_PIPE_EnableDownsize(hdcmipp, DCMIPP_PIPE1) != HAL_OK) {
        return HAL_ERROR;
    }

    return HAL_OK;
}

/* ── Small helpers ───────────────────────────────────────────────────────── */
static inline float dequant_s8(int8_t v, float scale, int32_t zp)
{
    return ((float)((int32_t)v - zp)) * scale;
}

static inline float fast_sigmoid(float x)
{
    if (x < -15.0f) return 0.0f;
    if (x >  15.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline int clamp_i(int v, int lo, int hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float clamp_f(float v, float lo, float hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static uint16_t depth_to_rgb565(float d_norm)
{
    int u = clamp_i((int)(d_norm * 255.0f), 0, 255);
    int r = clamp_i((int)(255.0f - u * 1.4f), 0, 255);
    int g = clamp_i(255 - (u > 128 ? (u - 128) * 2 : (128 - u) * 2), 0, 255);
    int b = u;
    return (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
}

static void lcd_put_pixel(uint16_t *fb, int x, int y, uint16_t col)
{
    if ((unsigned)x < RTDETR_CAM_W && (unsigned)y < RTDETR_CAM_H) {
        fb[y * RTDETR_CAM_W + x] = col;
    }
}

static void lcd_draw_rect(uint16_t *fb, int x1, int y1, int x2, int y2, uint16_t col)
{
    x1 = clamp_i(x1, 0, RTDETR_CAM_W - 1);
    x2 = clamp_i(x2, 0, RTDETR_CAM_W - 1);
    y1 = clamp_i(y1, 0, RTDETR_CAM_H - 1);
    y2 = clamp_i(y2, 0, RTDETR_CAM_H - 1);
    for (int x = x1; x <= x2; x++) {
        lcd_put_pixel(fb, x, y1, col);
        lcd_put_pixel(fb, x, y2, col);
    }
    for (int y = y1; y <= y2; y++) {
        lcd_put_pixel(fb, x1, y, col);
        lcd_put_pixel(fb, x2, y, col);
    }
}

static void lcd_draw_line(uint16_t *fb, int x0, int y0, int x1, int y1, uint16_t col)
{
    int dx = (x1 > x0) ? (x1 - x0) : (x0 - x1);
    int dy = (y1 > y0) ? (y1 - y0) : (y0 - y1);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx - dy;
    for (int step = 0; step < 256; step++) {
        lcd_put_pixel(fb, x0, y0, col);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x0 += sx; }
        if (e2 <  dx) { err += dx; y0 += sy; }
    }
}

static void init_perf_luts(void)
{
    const float inv_scale = 1.0f / k_in_scale[0];
    const int32_t zp = k_in_zp[0];
    for (int i = 0; i < 32; i++) {
        int q = clamp_i((int)lrintf(((float)i * (1.0f / 31.0f)) * inv_scale) + zp, -128, 127);
        s_r_lut[i] = (int8_t)q;
        s_b_lut[i] = (int8_t)q;
    }
    for (int i = 0; i < 64; i++) {
        int q = clamp_i((int)lrintf(((float)i * (1.0f / 63.0f)) * inv_scale) + zp, -128, 127);
        s_g_lut[i] = (int8_t)q;
    }
    for (int i = 0; i < 256; i++) {
        float dn = dequant_s8((int8_t)(i - 128), k_o4_scale[0], k_o4_zp[0]);
        s_depth_lut[i] = depth_to_rgb565(dn);
    }
}

/* Convert 256x256 RGB565 internal-SRAM camera frame -> NCHW INT8 [1, 3, 256, 256] NPU input.
 * Zero downsampling (DCMIPP Pipe1 already outputs 256x256) and 32-bit packed planar writes. */
static void preprocess_cam_to_npu_s8(const uint16_t *rgb565, int8_t *dst_nchw)
{
    const int plane = RTDETR_NET_SIZE * RTDETR_NET_SIZE;

    int8_t *dst_r = dst_nchw;
    int8_t *dst_g = dst_nchw + plane;
    int8_t *dst_b = dst_nchw + 2 * plane;

    if ((((uintptr_t)dst_nchw & 3U) == 0U) && ((plane & 3) == 0)) {
        uint32_t *dst_r32 = (uint32_t *)dst_r;
        uint32_t *dst_g32 = (uint32_t *)dst_g;
        uint32_t *dst_b32 = (uint32_t *)dst_b;
        const int plane32 = plane >> 2;

        for (int i = 0, i32 = 0; i32 < plane32; i += 4, i32++) {
            uint16_t p0 = rgb565[i + 0];
            uint16_t p1 = rgb565[i + 1];
            uint16_t p2 = rgb565[i + 2];
            uint16_t p3 = rgb565[i + 3];

            dst_r32[i32] = ((uint32_t)(uint8_t)s_r_lut[(p0 >> 11) & 0x1FU])
                         | ((uint32_t)(uint8_t)s_r_lut[(p1 >> 11) & 0x1FU] << 8)
                         | ((uint32_t)(uint8_t)s_r_lut[(p2 >> 11) & 0x1FU] << 16)
                         | ((uint32_t)(uint8_t)s_r_lut[(p3 >> 11) & 0x1FU] << 24);
            dst_g32[i32] = ((uint32_t)(uint8_t)s_g_lut[(p0 >> 5) & 0x3FU])
                         | ((uint32_t)(uint8_t)s_g_lut[(p1 >> 5) & 0x3FU] << 8)
                         | ((uint32_t)(uint8_t)s_g_lut[(p2 >> 5) & 0x3FU] << 16)
                         | ((uint32_t)(uint8_t)s_g_lut[(p3 >> 5) & 0x3FU] << 24);
            dst_b32[i32] = ((uint32_t)(uint8_t)s_b_lut[p0 & 0x1FU])
                         | ((uint32_t)(uint8_t)s_b_lut[p1 & 0x1FU] << 8)
                         | ((uint32_t)(uint8_t)s_b_lut[p2 & 0x1FU] << 16)
                         | ((uint32_t)(uint8_t)s_b_lut[p3 & 0x1FU] << 24);
        }
        return;
    }

    for (int i = 0; i < plane; i++) {
        uint16_t p = rgb565[i];
        dst_r[i] = s_r_lut[(p >> 11) & 0x1FU];
        dst_g[i] = s_g_lut[(p >> 5)  & 0x3FU];
        dst_b[i] = s_b_lut[p & 0x1FU];
    }
}

/* Simple insertion sort for robust median depth */
static float compute_median(float *arr, int n)
{
    for (int i = 1; i < n; i++) {
        float key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
    return arr[n / 2];
}

/* Decode all 6 NPU INT8 tensors into 3D robot targets (Box + Shape Mask + Depth) */
static int decode_rtdetr_outputs(rtdetr_det3d_t *dets, int max_dets, float score_thresh)
{
    const int8_t *cls_s8   = (const int8_t *)s_out_ptrs[0]; /* [C, 8, 8] */
    const int8_t *box_s8   = (const int8_t *)s_out_ptrs[1]; /* [4, 8, 8] */
    const int8_t *odep_s8  = (const int8_t *)s_out_ptrs[2]; /* [2, 8, 8] */
    const int8_t *dmap_s8  = (const int8_t *)s_out_ptrs[3]; /* [1, 64, 64] */
    const int8_t *mcoef_s8 = (const int8_t *)s_out_ptrs[4]; /* [P, 8, 8] */
    const int8_t *mprot_s8 = (const int8_t *)s_out_ptrs[5]; /* [P, 64, 64] */

    const int n_cls = STAI_RTDETR_N6_OUT_1_CHANNEL;
    const int n_q   = STAI_RTDETR_N6_OUT_1_HEIGHT * STAI_RTDETR_N6_OUT_1_WIDTH; /* 64 */
    const int n_p   = STAI_RTDETR_N6_OUT_5_CHANNEL;                             /* 16 */
    const int dh    = STAI_RTDETR_N6_OUT_4_HEIGHT;                              /* 64 */
    const int dw    = STAI_RTDETR_N6_OUT_4_WIDTH;                               /* 64 */

    int count = 0;

    for (int q = 0; q < n_q; q++) {
        /* 1. Find best class score for query q */
        int best_c = 0;
        int8_t best_raw = cls_s8[q];
        for (int c = 1; c < n_cls; c++) {
            int8_t v = cls_s8[c * n_q + q];
            if (v > best_raw) {
                best_raw = v;
                best_c = c;
            }
        }
        float score = fast_sigmoid(dequant_s8(best_raw, k_o1_scale[0], k_o1_zp[0]));
        if (score < score_thresh) continue;

        /* 2. Box (cx, cy, w, h) in [0, 1] */
        float cx = clamp_f(dequant_s8(box_s8[0 * n_q + q], k_o2_scale[0], k_o2_zp[0]), 0.0f, 1.0f);
        float cy = clamp_f(dequant_s8(box_s8[1 * n_q + q], k_o2_scale[0], k_o2_zp[0]), 0.0f, 1.0f);
        float bw = clamp_f(dequant_s8(box_s8[2 * n_q + q], k_o2_scale[0], k_o2_zp[0]), 0.01f, 1.0f);
        float bh = clamp_f(dequant_s8(box_s8[3 * n_q + q], k_o2_scale[0], k_o2_zp[0]), 0.01f, 1.0f);

        /* 3. Reconstruct 64x64 shape mask inside bounding box + compute PCA & masked depth */
        int x1 = clamp_i((int)((cx - 0.5f * bw) * dw), 0, dw - 1);
        int x2 = clamp_i((int)ceilf((cx + 0.5f * bw) * dw), x1 + 1, dw);
        int y1 = clamp_i((int)((cy - 0.5f * bh) * dh), 0, dh - 1);
        int y2 = clamp_i((int)ceilf((cy + 0.5f * bh) * dh), y1 + 1, dh);

        float coeffs_s[32];
        float mask_bias = 0.0f;
        int np_clamped = (n_p < 32) ? n_p : 32;
        for (int p = 0; p < np_clamped; p++) {
            float cs = dequant_s8(mcoef_s8[p * n_q + q], k_o5_scale[0], k_o5_zp[0]) * k_o6_scale[0];
            coeffs_s[p] = cs;
            mask_bias -= cs * (float)k_o6_zp[0];
        }

        memset(s_obj_mask, 0, sizeof(s_obj_mask));
        float sum_x = 0.0f, sum_y = 0.0f;
        int m_cnt = 0;
        int d_cnt = 0;
        const int hw = dh * dw;

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                int idx = y * dw + x;
                float logit = mask_bias;
                for (int p = 0; p < np_clamped; p++) {
                    logit += coeffs_s[p] * (float)mprot_s8[p * hw + idx];
                }
                if (logit >= 0.0f) { /* sigmoid(logit) >= 0.5 */
                    s_obj_mask[idx] = 1U;
                    sum_x += ((float)x + 0.5f) / (float)dw;
                    sum_y += ((float)y + 0.5f) / (float)dh;
                    m_cnt++;
                    if (d_cnt < 256) {
                        float zm = dequant_s8(dmap_s8[idx], k_o4_scale[0], k_o4_zp[0]) * RTDETR_MAX_DEPTH;
                        if (zm >= RTDETR_MIN_DEPTH && zm <= RTDETR_MAX_DEPTH) {
                            s_depth_samples[d_cnt++] = zm;
                        }
                    }
                }
            }
        }

        /* 4. Exact shape centroid, PCA grasp angle (deg), minor-axis grasp width */
        float scx = cx, scy = cy, angle_deg = (bw >= bh) ? 0.0f : 90.0f;
        float minor_n = (bw < bh) ? bw : bh;
        if (m_cnt >= 4) {
            scx = sum_x / (float)m_cnt;
            scy = sum_y / (float)m_cnt;
            float mu20 = 0.0f, mu02 = 0.0f, mu11 = 0.0f;
            for (int y = y1; y < y2; y++) {
                float yn = ((float)y + 0.5f) / (float)dh - scy;
                for (int x = x1; x < x2; x++) {
                    if (!s_obj_mask[y * dw + x]) continue;
                    float xn = ((float)x + 0.5f) / (float)dw - scx;
                    mu20 += xn * xn;
                    mu02 += yn * yn;
                    mu11 += xn * yn;
                }
            }
            float theta = 0.5f * atan2f(2.0f * mu11, mu20 - mu02);
            angle_deg = theta * (180.0f / 3.14159265f);
            float nx = -sinf(theta), ny = cosf(theta);
            float pmin = 1e6f, pmax = -1e6f;
            for (int y = y1; y < y2; y++) {
                float yn = ((float)y + 0.5f) / (float)dh - scy;
                for (int x = x1; x < x2; x++) {
                    if (!s_obj_mask[y * dw + x]) continue;
                    float xn = ((float)x + 0.5f) / (float)dw - scx;
                    float pr = xn * nx + yn * ny;
                    if (pr < pmin) pmin = pr;
                    if (pr > pmax) pmax = pr;
                }
            }
            if (pmax > pmin) minor_n = pmax - pmin;
        }

        /* 5. Uncertainty-weighted fusion of per-query depth and foreground shape-mask median depth */
        float z_q = clamp_f(dequant_s8(odep_s8[0 * n_q + q], k_o3_scale[0], k_o3_zp[0]) * RTDETR_MAX_DEPTH,
                            RTDETR_MIN_DEPTH, RTDETR_MAX_DEPTH);
        float log_sig = clamp_f(dequant_s8(odep_s8[1 * n_q + q], k_o3_scale[0], k_o3_zp[0]), -3.0f, 3.0f);
        float sigma_m = expf(log_sig) * RTDETR_MAX_DEPTH * 0.25f;

        float z_map = z_q;
        if (d_cnt >= 4) {
            z_map = compute_median(s_depth_samples, d_cnt);
        } else {
            int cy_d = clamp_i((int)(cy * dh), 0, dh - 1);
            int cx_d = clamp_i((int)(cx * dw), 0, dw - 1);
            z_map = clamp_f(dequant_s8(dmap_s8[cy_d * dw + cx_d], k_o4_scale[0], k_o4_zp[0]) * RTDETR_MAX_DEPTH,
                            RTDETR_MIN_DEPTH, RTDETR_MAX_DEPTH);
        }
        float w_q = 1.0f / (1.0f + sigma_m);
        float z_fused = clamp_f(w_q * z_q + (1.0f - w_q) * z_map, RTDETR_MIN_DEPTH, RTDETR_MAX_DEPTH);

        /* 6. Project to 3D robot arm base frame via robot_calib.h */
        float xb, yb, zb;
        rtdetr_project_3d(scx, scy, z_fused, &xb, &yb, &zb);
        float f_avg = 0.5f * (CAM_FX_NET + CAM_FY_NET);
        float grip_m = (minor_n * (float)RTDETR_IMG_SIZE) * z_fused / f_avg;

        /* Insert sorted by score (keep top max_dets) */
        int slot = count;
        if (count >= max_dets) {
            int min_i = 0;
            for (int k = 1; k < max_dets; k++) {
                if (dets[k].score < dets[min_i].score) min_i = k;
            }
            if (score <= dets[min_i].score) continue;
            slot = min_i;
        } else {
            count++;
        }

        dets[slot].class_id        = best_c;
        dets[slot].score           = score;
        dets[slot].cx_n            = cx;
        dets[slot].cy_n            = cy;
        dets[slot].w_n             = bw;
        dets[slot].h_n             = bh;
        dets[slot].centroid_x      = scx;
        dets[slot].centroid_y      = scy;
        dets[slot].grasp_angle_deg = angle_deg;
        dets[slot].grip_width_m    = grip_m;
        dets[slot].depth_m         = z_fused;
        dets[slot].depth_sigma_m   = sigma_m;
        dets[slot].x_base_m        = xb;
        dets[slot].y_base_m        = yb;
        dets[slot].z_base_m        = zb;
    }

    return count;
}

/* Paint a 128x128 colorized depth map inset in the top-right corner of the LCD */
static void draw_depth_inset_on_lcd(uint16_t *fb)
{
    const int8_t *dmap_s8 = (const int8_t *)s_out_ptrs[3];
    const int dh = STAI_RTDETR_N6_OUT_4_HEIGHT;
    const int dw = STAI_RTDETR_N6_OUT_4_WIDTH;
    const int x0 = RTDETR_CAM_W - dw - 4;
    const int y0 = 4;

    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            uint16_t c = s_depth_lut[(uint8_t)((int32_t)dmap_s8[y * dw + x] + 128)];
            fb[(y0 + y) * RTDETR_CAM_W + (x0 + x)] = c;
        }
    }
    lcd_draw_rect(fb, x0 - 1, y0 - 1, x0 + dw, y0 + dh, 0xFFFF);
}

void App_RTDETR_Camera_Init(void)
{
    iwdg_kick();
    init_perf_luts();
    if (stai_runtime_init() != STAI_SUCCESS) {
        uart_log("[RTDETR][ERR] stai_runtime_init failed!\r\n");
    }
    HAL_NVIC_SetPriority(NPU0_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(NPU0_IRQn);

    /* Keep display and camera clocks active during any WFE sleep */
    __HAL_RCC_LTDC_CLK_SLEEP_ENABLE();
    __HAL_RCC_DMA2D_CLK_SLEEP_ENABLE();
    __HAL_RCC_DCMIPP_CLK_SLEEP_ENABLE();
    __HAL_RCC_CSI_CLK_SLEEP_ENABLE();

    uart_log("[RTDETR] Initializing PSRAM (XSPI1)...\r\n");
    if (BSP_XSPI_RAM_Init(0) == BSP_ERROR_NONE) {
        BSP_XSPI_RAM_EnableMemoryMappedMode(0);
        CLEAR_BIT(XSPI1->CR, XSPI_CR_NOPREF);
    } else {
        uart_log("[RTDETR][ERR] PSRAM init failed!\r\n");
    }

    BSP_PB_Init(BUTTON_USER1, BUTTON_MODE_GPIO);
    s_btn_prev = BSP_PB_GetState(BUTTON_USER1);

    memset(s_cam_fb, 0, sizeof(s_cam_fb));
    SCB_CleanDCache_by_Addr((uint32_t *)s_cam_fb, sizeof(s_cam_fb));

    uart_log("[RTDETR] Initializing 256x256 zero-copy LTDC window on 800x480 LCD...\r\n");
    BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE);
    BSP_LCD_SetActiveLayer(0, 0);
    HAL_LTDC_SetWindowSize(&hlcd_ltdc, RTDETR_CAM_W, RTDETR_CAM_H, 0);
    HAL_LTDC_SetWindowPosition(&hlcd_ltdc,
                               (RTDETR_DISP_W - RTDETR_CAM_W) / 2U,
                               (RTDETR_DISP_H - RTDETR_CAM_H) / 2U, 0);
    BSP_LCD_SetLayerAddress(0, 0, (uint32_t)s_cam_fb[0]);
    BSP_LCD_Reload(0, BSP_LCD_RELOAD_IMMEDIATE);
    BSP_LCD_Reload(0, BSP_LCD_RELOAD_NONE);
    s_lcd_swap_pending_addr = 0U;
    /* Program LTDC Line Interrupt at the exact first line of VBLANK (AccumulatedActiveH + 1) */
    uint32_t vblank_line = (LTDC_NS->AWCR & 0xFFFFU) + 1U;
    LTDC_NS->LIPCR = vblank_line;
    LTDC_NS->ICR   = 0x0FU;
    LTDC_NS->IER   = LTDC_IER_LIE;
    HAL_NVIC_SetPriority(LTDC_UP_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(LTDC_UP_IRQn);
    HAL_NVIC_SetPriority(LTDC_LO_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(LTDC_LO_IRQn);
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_1, GPIO_PIN_SET);
    BSP_LCD_DisplayOn(0);
    iwdg_kick();

    uart_log("[RTDETR] Initializing IMX335 + DCMIPP + ISP Camera...\r\n");
    /* BSP_CAMERA_HwReset() drives PC8 (EN_CAM) without enabling GPIOC clock;
     * I2C1_MspInit() calls HAL_PWREx_EnableVddIO4() which needs PWR clock. */
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    int32_t cam_rc = BSP_CAMERA_Init(0, CAMERA_R2592x1944, CAMERA_PF_RAW_RGGB10);
    if (cam_rc == BSP_ERROR_NONE) {
        s_cam_ready_idx = 0U;
        s_cam_write_idx = 0U;
        int32_t start_rc = BSP_CAMERA_Start(0, (uint8_t *)s_cam_fb[0], CAMERA_MODE_SNAPSHOT);
        if (start_rc == BSP_ERROR_NONE) {
            s_cam_ok = 1U;
            s_last_cam_tick = HAL_GetTick();
            uart_log("[RTDETR] Camera snapshot ping-pong 256x256 RGB565 -> internal AXISRAM OK.\r\n");
        } else {
            char cbuf[80];
            snprintf(cbuf, sizeof(cbuf), "[RTDETR][WARN] BSP_CAMERA_Start failed (rc=%ld).\r\n", (long)start_rc);
            uart_log(cbuf);
        }
    } else {
        char cbuf[160];
        snprintf(cbuf, sizeof(cbuf),
                 "[RTDETR][WARN] BSP_CAMERA_Init failed (rc=%ld; is MB1854 IMX335 module connected?).\r\n",
                 (long)cam_rc);
        uart_log(cbuf);
        uint8_t cam_id = 0xFFU;
        int32_t i2c_rc = BSP_I2C1_Init();
        int32_t rd_rc = BSP_I2C1_ReadReg16(0x34U, 0x3912U, &cam_id, 1U);
        snprintf(cbuf, sizeof(cbuf),
                 "[RTDETR][DIAG] I2C1 init=%ld read16(0x34,0x3912)=%ld id=0x%02X i2c_err=0x%lX pclk1=%lu\r\n",
                 (long)i2c_rc, (long)rd_rc, (unsigned)cam_id,
                 (unsigned long)HAL_I2C_GetError(&hbus_i2c1),
                 (unsigned long)HAL_RCC_GetPCLK1Freq());
        uart_log(cbuf);
        uart_log("[RTDETR][DIAG] I2C1 scan:");
        for (uint16_t a = 0x08U; a <= 0x77U; a++) {
            if (HAL_I2C_IsDeviceReady(&hbus_i2c1, (uint16_t)(a << 1U), 1U, 10U) == HAL_OK) {
                snprintf(cbuf, sizeof(cbuf), " 0x%02X", (unsigned)a);
                uart_log(cbuf);
            }
        }
        uart_log("\r\n");
        int32_t i2c2_rc = BSP_I2C2_Init();
        snprintf(cbuf, sizeof(cbuf), "[RTDETR][DIAG] I2C2 init=%ld scan:", (long)i2c2_rc);
        uart_log(cbuf);
        for (uint16_t a = 0x08U; a <= 0x77U; a++) {
            if (HAL_I2C_IsDeviceReady(&hbus_i2c2, (uint16_t)(a << 1U), 1U, 10U) == HAL_OK) {
                snprintf(cbuf, sizeof(cbuf), " 0x%02X", (unsigned)a);
                uart_log(cbuf);
            }
        }
        uart_log("\r\n");
    }
    iwdg_kick();

#if !RTDETR_DISPLAY_ONLY
    uart_log("[RTDETR] Initializing Neural-ART NPU model (rtdetr_n6)...\r\n");
    if (stai_rtdetr_n6_init(s_net) == STAI_SUCCESS) {
        stai_size n_in = STAI_RTDETR_N6_IN_NUM;
        stai_size n_out = STAI_RTDETR_N6_OUT_NUM;
        stai_rtdetr_n6_get_inputs(s_net, s_in_ptrs, &n_in);
        stai_rtdetr_n6_get_outputs(s_net, s_out_ptrs, &n_out);
        s_npu_ok = 1U;
        uart_log("[RTDETR] Neural-ART NPU model ready (1 in, 6 outs: box+shape+depth).\r\n");
#ifdef RTDETR_ENABLE_CONVEYOR
        conveyor_tracker_init(&s_conveyor, NULL);
        uart_log("[RTDETR] Optional Conveyor Belt Kalman Tracker & Intercept Planner ENABLED.\r\n");
#endif
    } else {
        uart_log("[RTDETR][ERR] stai_rtdetr_n6_init failed!\r\n");
    }
#else
    uart_log("[RTDETR] Display-only mode (NPU disabled by default).\r\n");
#endif
}

static void render_lcd_with_overlay(uint16_t *fb, const rtdetr_det3d_t *dets, int n_dets)
{
    /* Wait for any previous VBLANK swap to latch before handing off fb */
    uint32_t t_wait = HAL_GetTick();
    while (s_lcd_swap_pending_addr != 0U && ((HAL_GetTick() - t_wait) < 25U)) {
        iwdg_kick();
    }

    for (int i = 0; i < n_dets; i++) {
        const rtdetr_det3d_t *d = &dets[i];
        int x1 = (int)((d->cx_n - 0.5f * d->w_n) * RTDETR_CAM_W);
        int y1 = (int)((d->cy_n - 0.5f * d->h_n) * RTDETR_CAM_H);
        int x2 = (int)((d->cx_n + 0.5f * d->w_n) * RTDETR_CAM_W);
        int y2 = (int)((d->cy_n + 0.5f * d->h_n) * RTDETR_CAM_H);
        lcd_draw_rect(fb, x1, y1, x2, y2, 0x07E0); /* Green box */

        /* Draw red principal grasp axis through exact shape centroid */
        int sx = (int)(d->centroid_x * RTDETR_CAM_W);
        int sy = (int)(d->centroid_y * RTDETR_CAM_H);
        float ang = d->grasp_angle_deg * (3.14159265f / 180.0f);
        int dx = (int)(cosf(ang) * 18.0f);
        int dy = (int)(sinf(ang) * 18.0f);
        lcd_draw_line(fb, sx - dx, sy - dy, sx + dx, sy + dy, 0xF800); /* Red grasp axis */
    }
    if (s_npu_ok && s_npu_enabled && !RTDETR_DISPLAY_ONLY) {
        draw_depth_inset_on_lcd(fb);
    }
    SCB_CleanDCache_by_Addr((uint32_t *)fb, sizeof(s_cam_fb[0]));
    __DMB();
    /* Hand off completed buffer directly to LTDC VBLANK ISR (zero copy) */
    s_lcd_swap_pending_addr = (uint32_t)fb;
}

static void camera_start_next_snapshot(void)
{
    if (!s_cam_ok) {
        return;
    }
    s_cam_frame_ready = 0U;
    if (HAL_DCMIPP_CSI_PIPE_Start(&hcamera_dcmipp, DCMIPP_PIPE1, DCMIPP_VIRTUAL_CHANNEL0,
                                  (uint32_t)s_cam_fb[s_cam_write_idx], DCMIPP_MODE_SNAPSHOT) != HAL_OK) {
        s_cam_err = 1U;
    }
}

static void button_poll_toggle_npu(void)
{
    uint32_t cur = BSP_PB_GetState(BUTTON_USER1);
    uint32_t now = HAL_GetTick();
    if (cur != s_btn_prev && (now - s_btn_last_tick) > 200U) {
        s_btn_last_tick = now;
        if (cur == GPIO_PIN_SET) {
            s_npu_enabled ^= 1U;
            if (!s_npu_enabled) {
                s_last_n_dets = 0;
                TRACE_LOG("[RTDETR][BTN] NPU processing PAUSED (display-only)\r\n");
            } else {
                TRACE_LOG("[RTDETR][BTN] NPU processing RESUMED\r\n");
            }
        }
    }
    s_btn_prev = cur;
}

void App_RTDETR_Camera_Run(void)
{
    button_poll_toggle_npu();
    if (!s_cam_ok) {
        iwdg_kick();
        HAL_Delay(10);
        return;
    }

    BSP_CAMERA_BackgroundProcess();

    uint32_t now = HAL_GetTick();
    if (s_cam_err ||
        hcamera_dcmipp.PipeState[1] == HAL_DCMIPP_PIPE_STATE_ERROR ||
        (now - s_last_cam_tick) > 600U) {
        uint32_t err_code = hcamera_dcmipp.ErrorCode;
        s_cam_err = 0U;
        s_cam_frame_ready = 0U;
        BSP_CAMERA_Stop(0);
        hcamera_dcmipp.ErrorCode = HAL_DCMIPP_ERROR_NONE;
        if (HAL_DCMIPP_CSI_PIPE_Start(&hcamera_dcmipp, DCMIPP_PIPE1, DCMIPP_VIRTUAL_CHANNEL0,
                                      (uint32_t)s_cam_fb[s_cam_write_idx], DCMIPP_MODE_SNAPSHOT) == HAL_OK) {
            s_last_cam_tick = HAL_GetTick();
#if RTDETR_TRACE
            char rbuf[80];
            snprintf(rbuf, sizeof(rbuf), "[RTDETR][REC] Camera pipe restarted (err=0x%lX)\r\n",
                     (unsigned long)err_code);
            uart_log(rbuf);
#else
            (void)err_code;
#endif
        }
        iwdg_kick();
        HAL_Delay(5);
        return;
    }

    /* Wait for snapshot completion */
    if (!s_cam_frame_ready) {
        iwdg_kick();
        HAL_Delay(2);
        return;
    }

    /* Snapshot complete in s_cam_fb[ready_idx]; immediately start next DMA capture
     * into the opposite ping-pong buffer so capture N+1 overlaps with NPU/CPU N. */
    uint32_t ready_idx = s_cam_ready_idx;
    s_cam_frame_ready = 0U;
    s_cam_frame_seq++;
    s_last_cam_tick = HAL_GetTick();
    SCB_InvalidateDCache_by_Addr((uint32_t *)s_cam_fb[ready_idx], sizeof(s_cam_fb[0]));

    s_cam_write_idx = ready_idx ^ 1U;
    camera_start_next_snapshot();

    if (!s_npu_ok || !s_npu_enabled || RTDETR_DISPLAY_ONLY ||
        (s_cam_frame_seq - s_last_npu_seq) < RTDETR_NPU_DECIMATE) {
        render_lcd_with_overlay(s_cam_fb[ready_idx], s_last_dets, s_last_n_dets);
        iwdg_kick();
        return;
    }
    s_last_npu_seq = s_cam_frame_seq;

    uint32_t t0 = HAL_GetTick();

    /* 1. Convert 256x256 RGB565 (internal AXISRAM) -> 256x256 INT8 NCHW NPU input */
    preprocess_cam_to_npu_s8(s_cam_fb[ready_idx], (int8_t *)s_in_ptrs[0]);
    SCB_CleanDCache_by_Addr((uint32_t *)s_in_ptrs[0], STAI_RTDETR_N6_IN_1_SIZE_BYTES);

    /* 2. Execute Neural-ART NPU inference in parallel with DCMIPP DMA capture N+1 */
    iwdg_kick();
    stai_ext_rtdetr_n6_new_inference(s_net);
    stai_return_code rc = stai_rtdetr_n6_run(s_net, STAI_MODE_ASYNC);
    if (rc == STAI_RUNNING_WFE || rc == STAI_RUNNING_NO_WFE) {
        stai_return_code st = stai_ext_rtdetr_n6_get_nn_run_status(s_net);
        while (st == STAI_RUNNING_WFE || st == STAI_RUNNING_NO_WFE) {
            iwdg_kick();
            if (st == STAI_RUNNING_WFE) {
                stai_ext_wfe();
            }
            stai_ext_rtdetr_n6_run_continue(s_net);
            st = stai_ext_rtdetr_n6_get_nn_run_status(s_net);
        }
        rc = (st == STAI_DONE || st == STAI_SUCCESS) ? STAI_SUCCESS : st;
    }
    uint32_t dt_ms = HAL_GetTick() - t0;

    if (rc != STAI_SUCCESS) {
#if RTDETR_TRACE
        char ebuf[64];
        snprintf(ebuf, sizeof(ebuf), "[RTDETR][ERR] stai_rtdetr_n6_run failed rc=%d!\r\n", (int)rc);
        uart_log(ebuf);
#endif
        render_lcd_with_overlay(s_cam_fb[ready_idx], s_last_dets, s_last_n_dets);
        HAL_Delay(50);
        return;
    }

    /* 3. Invalidate D-cache on all 6 NPU output buffers before CPU decode */
    static const uint32_t k_out_bytes[STAI_RTDETR_N6_OUT_NUM] = STAI_RTDETR_N6_OUT_SIZES_BYTES;
    for (int i = 0; i < STAI_RTDETR_N6_OUT_NUM; i++) {
        SCB_InvalidateDCache_by_Addr((uint32_t *)s_out_ptrs[i], (int32_t)k_out_bytes[i]);
    }

    /* 4. Decode boxes + shape masks + PCA grasp angle + metric depth -> 3D Robot Base XYZ */
    s_last_n_dets = decode_rtdetr_outputs(s_last_dets, RTDETR_MAX_DETS, 0.35f);
    const rtdetr_det3d_t *dets = s_last_dets;
    int n_dets = s_last_n_dets;

    /* 5. Draw overlay in-place on s_cam_fb[ready_idx] & swap LTDC on VBLANK (zero copy) */
    render_lcd_with_overlay(s_cam_fb[ready_idx], dets, n_dets);

#if RTDETR_TRACE
    /* 6. Stream compact 3D robot arm JSON packet over UART1 (115200 baud) */
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"frame\":%lu,\"ms\":%lu,\"n\":%d,\"dets\":[",
             (unsigned long)s_frame_counter++, (unsigned long)dt_ms, n_dets);
    uart_log(buf);
    for (int i = 0; i < n_dets; i++) {
        const rtdetr_det3d_t *d = &dets[i];
        snprintf(buf, sizeof(buf),
                 "%s{\"c\":%d,\"s\":%.2f,\"z\":%.3f,\"sig\":%.3f,\"x\":%.3f,\"y\":%.3f,\"zb\":%.3f,\"ang\":%.1f,\"gw\":%.3f}",
                 (i > 0 ? "," : ""), d->class_id, d->score, d->depth_m, d->depth_sigma_m,
                 d->x_base_m, d->y_base_m, d->z_base_m, d->grasp_angle_deg, d->grip_width_m);
        uart_log(buf);
    }
#ifdef RTDETR_ENABLE_CONVEYOR
    {
        ConveyorObs_t cobs[RTDETR_MAX_DETS];
        for (int i = 0; i < n_dets; i++) {
            cobs[i].class_id        = dets[i].class_id;
            cobs[i].score           = dets[i].score;
            cobs[i].xyz_base_m[0]   = dets[i].x_base_m;
            cobs[i].xyz_base_m[1]   = dets[i].y_base_m;
            cobs[i].xyz_base_m[2]   = dets[i].z_base_m;
            cobs[i].grasp_angle_deg = dets[i].grasp_angle_deg;
            cobs[i].grip_width_m    = dets[i].grip_width_m;
        }
        conveyor_tracker_update(&s_conveyor, cobs, n_dets, (float)t0 * 1e-3f);
        ConveyorPlan_t plan;
        if (conveyor_tracker_plan_intercept(&s_conveyor, s_arm_ee_home_m, (float)HAL_GetTick() * 1e-3f, &plan)) {
            snprintf(buf, sizeof(buf),
                     "],\"intercept\":{\"id\":%u,\"st\":%d,\"t\":%.3f,\"v\":%.3f,\"px\":%.3f,\"py\":%.3f,\"pz\":%.3f}}\r\n",
                     (unsigned)plan.track_id, (int)plan.state, plan.t_intercept_s, plan.belt_speed_m_s,
                     plan.p_intercept_m[0], plan.p_intercept_m[1], plan.p_intercept_m[2]);
            uart_log(buf);
        } else {
            uart_log("]}\r\n");
        }
    }
#else
    uart_log("]}\r\n");
#endif
#else
    (void)dt_ms;
    s_frame_counter++;
#endif
}
