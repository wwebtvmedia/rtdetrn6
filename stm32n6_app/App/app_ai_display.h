#ifndef APP_AI_DISPLAY_H
#define APP_AI_DISPLAY_H

#include <stdint.h>

/* ── Display geometry ─────────────────────────────────────────── */
#define APP_IMG_W              96
#define APP_IMG_H              96
#define DISPLAY_W              800
#define DISPLAY_H              480
/* Centre the 96×96 tile on the 800×480 panel */
#define DISPLAY_X_OFFSET       ((DISPLAY_W - APP_IMG_W) / 2)   /* 352 */
#define DISPLAY_Y_OFFSET       ((DISPLAY_H - APP_IMG_H) / 2)   /* 192 */

/* ── Network input/output sizes (from st_ai_output/network.h) ─── */
/* Input 1 – z latent:           FLOAT32, shape [1,8,12,12]        */
/* Input 2 – text embedding:     FLOAT32, shape [1,512]            */
/* Output  – RGB image:          FLOAT32, shape [1,3,96,96]        */
#define NET_IN1_FLOATS         1152                       /* 1*8*12*12  */
#define NET_IN2_FLOATS         512                        /* 1*512      */
#define NET_IN1_SIZE_BYTES     (NET_IN1_FLOATS * 4)       /* 4608       */
#define NET_IN2_SIZE_BYTES     (NET_IN2_FLOATS * 4)       /* 2048       */
#define NET_OUT_SIZE_BYTES     110592                     /* 1*3*96*96*4 */
#define NET_ACT_SIZE           10618880                   /* activation scratch (10.13 MiB) */

/* ── Public API ───────────────────────────────────────────────── */
/**
 * Initialise the ST.AI network context and display panel.
 * Must be called once after HAL_Init() and SystemClock_Config().
 * Requires:
 *   - XSPI2 in XIP mode (code + weights flash accessible at 0x70000000)
 *   - XSPI1 in Memory-Mapped mode (PSRAM accessible at 0x90000000)
 *   - LTDC clock enabled, BSP drivers linked
 */
void App_AI_Display_Init(void);

/**
 * Initialise the modular Drift blocks.
 */
void App_AI_Drift_Init(void);

/**
 * Run live Drift inference to generate a new latent vector z.
 */
void run_live_drift(float *z, unsigned cls);

/**
 * Run one inference and paint the result on the MB1860A panel.
 * Cycles through the baked classes (airplane → ... → truck → uncond → ...).
 * The (z, text_embedding) pair for each class was captured on-host by
 * stm32n6_app/scripts/bake_inputs.py from the same drift_static_int8 +
 * label_embeddings.json pipeline as test_stm32_onnx.py, so on-device
 * generator(z, text_embedding) reproduces the host result for that class.
 */
void App_AI_Display_Run(void);

#endif /* APP_AI_DISPLAY_H */
