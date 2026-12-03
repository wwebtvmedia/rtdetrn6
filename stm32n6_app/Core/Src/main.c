#include "main.h"
#ifdef APP_RTDETR_CAMERA
#include "app_rtdetr_camera.h"
#elif defined(REPRO_TEST)
#include "app_repro_test.h"
#else
#include "app_ai_display.h"
#endif
#include "stm32n6xx_ll_bus.h"
#include <stdio.h>
#include <string.h>

/* ── Global handles ───────────────────────────────────────────── */
UART_HandleTypeDef huart1;
RNG_HandleTypeDef hrng;

/* ── forward declarations ─────────────────────────────────────── */
static void MX_GPIO_Init(void);
static void MX_USART1_UART_Init(void);
static void MX_RNG_Init(void);

void uart_log_char(char c)
{
    uint32_t timeout = 200000;
    while (!(USART1->ISR & USART_ISR_TXE_TXFNF) && --timeout);
    if (timeout) {
        USART1->TDR = (uint8_t)c;
    }
}

/* Retarget newlib printf to UART1 — needed by app_repro_test.c and
 * repro_dump.c which use printf/%02x/%08x for the framed hex dump. The
 * production app uses uart_log() directly so this retarget is a no-op
 * for non-REPRO_TEST builds (no printf calls). */
int __io_putchar(int ch)
{
    uart_log_char((char)ch);
    return ch;
}

void uart_log(const char *s)
{
    while (*s) uart_log_char(*s++);
    uint32_t tc_to = 200000;
    while (!(USART1->ISR & USART_ISR_TC) && --tc_to);
}

void uart_log_hex(uint32_t v)
{
    static const char hexd[] = "0123456789ABCDEF";
    uart_log_char('0');
    uart_log_char('x');
    for (int i = 28; i >= 0; i -= 4)
        uart_log_char(hexd[(v >> i) & 0xFu]);
}

static void check_firewalls(void)
{
    if (IAC_S->ISR[0] || IAC_S->ISR[1] || IAC_S->ISR[2] || IAC_S->ISR[3] || IAC_S->ISR[4]) {
        uart_log("[FIREWALL] Violation Detected!\r\n");
        IAC_S->ICR[0] = 0xFFFFFFFF;
        IAC_S->ICR[1] = 0xFFFFFFFF;
        IAC_S->ICR[2] = 0xFFFFFFFF;
        IAC_S->ICR[3] = 0xFFFFFFFF;
        IAC_S->ICR[4] = 0xFFFFFFFF;
    }
}

#include "aton_mve_asm.h"

/* Configure the ARMv8-M MPU so the address space is correctly typed for
 * caching: external flash + PSRAM + AXISRAM as Normal Memory, Outer+Inner
 * Write-Back, RW-Allocate. */
static void MPU_Config(void)
{
    HAL_MPU_Disable();

    MPU_Attributes_InitTypeDef attr = {0};
    attr.Number     = MPU_ATTRIBUTES_NUMBER0;
    attr.Attributes = 0xFF;   /* Normal, Outer WB-RWA / Inner WB-RWA */
    HAL_MPU_ConfigMemoryAttributes(&attr);

    MPU_Region_InitTypeDef r = {0};
    r.Enable           = MPU_REGION_ENABLE;
    r.AttributesIndex  = MPU_ATTRIBUTES_NUMBER0;
    r.AccessPermission = MPU_REGION_ALL_RW;
    r.IsShareable      = MPU_ACCESS_NOT_SHAREABLE;

    /* External NOR flash (XSPI2) — 128 MB, cacheable, executable */
    r.Number       = MPU_REGION_NUMBER0;
    r.BaseAddress  = 0x70000000UL;
    r.LimitAddress = 0x77FFFFFFUL;
    r.DisableExec  = MPU_INSTRUCTION_ACCESS_ENABLE;
    HAL_MPU_ConfigRegion(&r);

    /* External PSRAM (XSPI1) — 32 MB, cacheable, non-executable */
    r.Number       = MPU_REGION_NUMBER1;
    r.BaseAddress  = 0x90000000UL;
    r.LimitAddress = 0x91FFFFFFUL;
    r.DisableExec  = MPU_INSTRUCTION_ACCESS_DISABLE;
    HAL_MPU_ConfigRegion(&r);

    /* AXISRAM (AXIFLEXMEM + AXISRAM1..6) — 4 MB, cacheable Normal Outer/Inner WB-RWA */
    r.Number       = MPU_REGION_NUMBER2;
    r.BaseAddress  = 0x34000000UL;
    r.LimitAddress = 0x343FFFFFUL;
    HAL_MPU_ConfigRegion(&r);

    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

int main(void)
{
    /* MPU + I/D caches FIRST — without these the SW Lite inner loops stall
     * on every weight/activation read; with them, ~20-50x speedup expected. */
    MPU_Config();
    SCB_EnableICache();
    SCB_EnableDCache();

    HAL_Init();
    /* Keep SysTick TICKINT enabled (HAL_Init turns it on). The 1 ms tick is
     * needed for HAL timeouts and for our app_ai_display SysTick_Handler that
     * ticks the on-screen elapsed-time counter while inference runs. */

    MX_GPIO_Init();
    MX_USART1_UART_Init();
    MX_RNG_Init();

    uart_log("\\r\\n--- SECURE BOOT (STABLE) ---\\r\\n");


    NPU_RIF_Init();
#ifdef APP_RTDETR_CAMERA
    App_RTDETR_Camera_Init();
    uart_log("[INFO] Entering RT-DETR-N6 Camera + 3D Depth loop...\r\n");
    while (1) {
        GPIOO->ODR ^= (1UL << 1); /* Toggle Green */
        App_RTDETR_Camera_Run();
        check_firewalls();
    }
#elif defined(REPRO_TEST)
    App_Repro_Test_Init();
    uart_log("[INFO] Entering REPRO bisection loop...\\r\\n");
    while (1) {
        GPIOO->ODR ^= (1UL << 1); /* Toggle Green */
        App_Repro_Test_Run();
        check_firewalls();
        /* Long delay between dumps so the operator can change
         * stedgeai_bypass_kernel_from from gdb between runs. */
        for (volatile int i = 0; i < 50000000; i++);
    }
#else
    App_AI_Display_Init();

    uart_log("[INFO] Entering inference loop...\\r\\n");

    while (1) {
        GPIOO->ODR ^= (1UL << 1); /* Toggle Green */
        App_AI_Display_Run();
        check_firewalls();
        for (volatile int i = 0; i < 5000000; i++);
    }
#endif
}

static void MX_USART1_UART_Init(void)
{
    GPIO_InitTypeDef GPIO_InitStruct = {0};
    RCC_PeriphCLKInitTypeDef PeriphClkInitStruct = {0};
    __HAL_RCC_USART1_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    PeriphClkInitStruct.PeriphClockSelection = RCC_PERIPHCLK_USART1;
    PeriphClkInitStruct.Usart1ClockSelection = RCC_USART1CLKSOURCE_IC9;
    PeriphClkInitStruct.ICSelection[RCC_IC9].ClockSelection = RCC_ICCLKSOURCE_PLL1;
    PeriphClkInitStruct.ICSelection[RCC_IC9].ClockDivider = 12;
    HAL_RCCEx_PeriphCLKConfig(&PeriphClkInitStruct);
    GPIO_InitStruct.Pin = GPIO_PIN_5 | GPIO_PIN_6;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_PULLUP;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    GPIO_InitStruct.Alternate = GPIO_AF7_USART1;
    HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);
    huart1.Instance = USART1;
    huart1.Init.BaudRate = 115200;
    huart1.Init.WordLength = UART_WORDLENGTH_8B;
    huart1.Init.StopBits = UART_STOPBITS_1;
    huart1.Init.Parity = UART_PARITY_NONE;
    huart1.Init.Mode = UART_MODE_TX_RX;
    huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart1.Init.OverSampling = UART_OVERSAMPLING_16;
    huart1.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
    huart1.Init.ClockPrescaler = UART_PRESCALER_DIV1;
    huart1.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
    HAL_UART_Init(&huart1);
}

static void MX_RNG_Init(void)
{
    __HAL_RCC_RNG_CLK_ENABLE();
    hrng.Instance = RNG;
    hrng.Init.ClockErrorDetection = RNG_CED_ENABLE;
    HAL_RNG_Init(&hrng);
}

static void MX_GPIO_Init(void)
{
    GPIO_InitTypeDef GPIO_InitStruct = {0};
    __HAL_RCC_GPIOO_CLK_ENABLE();
    HAL_GPIO_WritePin(GPIOO, GPIO_PIN_1, GPIO_PIN_RESET);
    GPIO_InitStruct.Pin   = GPIO_PIN_1;
    GPIO_InitStruct.Mode  = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull  = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOO, &GPIO_InitStruct);
    __HAL_RCC_GPIOG_CLK_ENABLE();
    HAL_GPIO_WritePin(GPIOG, GPIO_PIN_10, GPIO_PIN_RESET);
    GPIO_InitStruct.Pin   = GPIO_PIN_10;
    GPIO_InitStruct.Mode  = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull  = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOG, &GPIO_InitStruct);
}

void led_step(uint8_t n)
{
    for (uint8_t i = 0; i < n; i++) {
        HAL_GPIO_WritePin(GPIOO, GPIO_PIN_1, GPIO_PIN_SET);
        HAL_Delay(150);
        HAL_GPIO_WritePin(GPIOO, GPIO_PIN_1, GPIO_PIN_RESET);
        HAL_Delay(150);
    }
    HAL_Delay(600);
}

void led_interleave(uint8_t cycles)
{
    for (uint8_t i = 0; i < cycles; i++) {
        HAL_GPIO_WritePin(GPIOO, GPIO_PIN_1,  GPIO_PIN_SET);
        HAL_GPIO_WritePin(GPIOG, GPIO_PIN_10, GPIO_PIN_RESET);
        HAL_Delay(120);
        HAL_GPIO_WritePin(GPIOO, GPIO_PIN_1,  GPIO_PIN_RESET);
        HAL_GPIO_WritePin(GPIOG, GPIO_PIN_10, GPIO_PIN_SET);
        HAL_Delay(120);
    }
    HAL_GPIO_WritePin(GPIOG, GPIO_PIN_10, GPIO_PIN_RESET);
}

static void RISAF_Config_Default(RISAF_TypeDef *risaf, uint32_t size)
{
    RISAF_BaseRegionConfig_t risaf_conf = {0};
    risaf_conf.StartAddress = 0x0;
    risaf_conf.EndAddress   = size;
    risaf_conf.Filtering    = RISAF_FILTER_ENABLE;
    risaf_conf.PrivWhitelist  = RIF_CID_MASK;
    risaf_conf.ReadWhitelist  = RIF_CID_MASK;
    risaf_conf.WriteWhitelist = RIF_CID_MASK;
    risaf_conf.Secure = RIF_ATTRIBUTE_SEC;
    HAL_RIF_RISAF_ConfigBaseRegion(risaf, 0, &risaf_conf);
    risaf_conf.Secure = RIF_ATTRIBUTE_NSEC;
    HAL_RIF_RISAF_ConfigBaseRegion(risaf, 1, &risaf_conf);
}

void NPU_RIF_Init(void)
{
    /* SEVONPEND: make ANY interrupt transitioning to pending generate a wake
     * event, even if taken/cleared before the runtime's __WFE() executes. The
     * LL_ATON bare-metal OSAL waits for each NPU epoch with __WFE(); without
     * SEVONPEND, if the NPU epoch-done IRQ fires in the tiny window just before
     * WFE, the event is lost and WFE sleeps forever -> the INTERMITTENT, timing-
     * sensitive hang (it moved when the per-epoch UART tracer changed timing).
     * This is the standard fix for WFE lost-wakeup races. */
    SCB->SCR |= SCB_SCR_SEVONPEND_Msk;
    __HAL_RCC_SYSCFG_CLK_ENABLE();
    RCC->MEMENR |= RCC_MEMENR_AXISRAM3EN | RCC_MEMENR_AXISRAM4EN |
                   RCC_MEMENR_AXISRAM5EN | RCC_MEMENR_AXISRAM6EN |
                   RCC_MEMENR_CACHEAXIRAMEN;
    /* AXISRAM2 (0x34100000 = the NPU codegen's "cpuRAM2" pool, 1 MB of netA
     * activations) must be clocked + brought OUT OF SHUTDOWN, exactly as ST's
     * NPU_Validation misc_toolbox does. We previously only handled SRAM3-6, so
     * AXISRAM2 stayed in shutdown: netA ran the early epochs (activations in
     * npuRAM3-6) then HUNG the bus at the epochs 13->14 block — the first one
     * that touches cpuRAM2 @0x34100000. */
    RAMCFG_SRAM2_AXI->CR &= ~RAMCFG_CR_SRAMSD;
    RAMCFG_SRAM3_AXI->CR &= ~RAMCFG_CR_SRAMSD;
    RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;
    RAMCFG_SRAM5_AXI->CR &= ~RAMCFG_CR_SRAMSD;
    RAMCFG_SRAM6_AXI->CR &= ~RAMCFG_CR_SRAMSD;
    /* CRITICAL: keep every memory/peripheral the NPU touches CLOCKED IN SLEEP.
     * The LL_ATON runtime waits for each epoch with __WFE(), which puts the core
     * to sleep and GATES any clock not sleep-enabled. If the NPU, its cache/RAMs,
     * the AXISRAM activation banks, or XSPI1/XSPI2 (PSRAM I/O + weight flash) get
     * gated during that WFE, the NPU stalls mid-inference and WFE never wakes ->
     * the "hang" that moved to a different epoch every codegen change. (ST N6 docs:
     * all internal+external memories used in inference must stay clocked in LP mode.) */
    __HAL_RCC_NPU_CLK_SLEEP_ENABLE();
    __HAL_RCC_CACHEAXI_CLK_SLEEP_ENABLE();
    __HAL_RCC_CACHEAXIRAM_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_RAMCFG_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM1_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM2_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM3_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM4_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM5_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_AXISRAM6_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_FLEXRAM_MEM_CLK_SLEEP_ENABLE();
    __HAL_RCC_XSPI1_CLK_SLEEP_ENABLE();   /* PSRAM (I/O buffers) */
    __HAL_RCC_XSPI2_CLK_SLEEP_ENABLE();   /* NOR flash (NPU weights @0x71000000) */
    __HAL_RCC_XSPIM_CLK_SLEEP_ENABLE();
    MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_DCACTIVE_Msk | MEMSYSCTL_MSCR_ICACTIVE_Msk;
    __HAL_RCC_NPU_CLK_ENABLE();
    __HAL_RCC_NPU_FORCE_RESET();
    __HAL_RCC_NPU_RELEASE_RESET();
    __HAL_RCC_RIFSC_CLK_ENABLE();
    RIMC_MasterConfig_t master_conf = {0};
    master_conf.MasterCID = RIF_CID_1;
    /* NPU master: SECURE|PRIV — matches ST NPU_Validation ("Enable Secure access
     * for NPU") and our own secure (-mcmse) app. A NON-secure NPU master in a
     * secure app is inconsistent: netA's NPU execution hung (A.run start, no done)
     * even after all RISAF memories were granted. The display masters stay NSEC
     * (the panel output stage needs non-secure — see project-stm32n6-lcd-bringup). */
    RIMC_MasterConfig_t npu_master = {0};
    npu_master.MasterCID = RIF_CID_1;
    npu_master.SecPriv   = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
    HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &npu_master);
    master_conf.SecPriv = RIF_ATTRIBUTE_NSEC | RIF_ATTRIBUTE_PRIV;
    HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DMA2D, &master_conf);
    HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC1, &master_conf);
    HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC2, &master_conf);
    HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DCMIPP, &npu_master);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU,
                                          RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DCMIPP,
                                          RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_CSI,
                                          RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
    /* LTDC + DMA2D default to secure-only after reset; with the app running
     * non-secure that gates LTDC's output stage (registers R/W goes through
     * but PB13/PB14/PE11 stay LOW — see project-stm32n6-lcd-bringup). Make
     * them non-secure-accessible so the panel actually receives sync. */
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDC,
                                          RIF_ATTRIBUTE_NSEC | RIF_ATTRIBUTE_PRIV);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL1,
                                          RIF_ATTRIBUTE_NSEC | RIF_ATTRIBUTE_PRIV);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL2,
                                          RIF_ATTRIBUTE_NSEC | RIF_ATTRIBUTE_PRIV);
    HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DMA2D,
                                          RIF_ATTRIBUTE_NSEC | RIF_ATTRIBUTE_PRIV);
    __HAL_RCC_RISAF_CLK_ENABLE();
    /* The CACHEAXI (NPU cache) IP must be CLOCKED + reset before its config RISAF
     * (RISAF15) can be written — ST's rule "the IP should be clocked before
     * setting its RISAF" (NPU_Config -> npu_cache_enable -> ..._clocks_and_reset
     * runs before RISAF_Config). We only set CACHEAXIRAMEN (the cache RAM) before,
     * so writing RISAF15 stalled the bus on an unclocked peripheral -> silent hang
     * in NPU_RIF_Init (isolated via [RIF] pre7/pre8/pre15 breadcrumbs: died at 15). */
    __HAL_RCC_CACHEAXI_CLK_ENABLE();
    __HAL_RCC_CACHEAXI_FORCE_RESET();
    __HAL_RCC_CACHEAXI_RELEASE_RESET();
    /* Actually ENABLE the NPU cache (HAL_CACHEAXI_Enable via npu_cache_enable).
     * The netA codegen is built --cache-maintenance --Ocache-opt with cacheable
     * weights; with the cache only clocked (not enabled) netA ran the first EC
     * epochs (3, 8) but hung at the epochs 13->14 EC block — a clocked-but-disabled
     * cache survives small epochs then wedges on a later cache-dependent one.
     * ST enables it in NPU_Config (before RISAF_Config), so do it here pre-RISAF.
     * (npu_cache_enable's weak ..._clocks_and_reset is empty -> the manual
     * clock+reset above is what actually clocks the IP for HAL_CACHEAXI_Init.) */
    extern void npu_cache_enable(void);
    npu_cache_enable();
    /* HAL_CACHEAXI_Enable only sets CR1.EN — it does NOT drop the cache RAM
     * tags, and the CACHEAXI IP reset above does not clear the RAM either.
     * Tags left valid from the BootROM/FSBL session (pre-.data AXISRAM stack
     * contents, aliased 0x0010xxxx code addresses) survive into the app; the
     * first NPU traffic then evicts them and writes pre-app garbage over live
     * memory — Font16.table in .data @0x34000010 got 0x0010000b -> precise
     * BusFault in draw_char (BFAR=0x00100051). Full invalidate BEFORE any NPU
     * run discards every stale line; no legit dirty line can exist yet. */
    extern void npu_cache_invalidate(void);
    npu_cache_invalidate();
    /* EndAddress values are the PER-INSTANCE address-space limits from ST's
     * NPU_Validation (RISAFx_LIMIT_ADDRESS_SPACE_SIZE). Using these exact maxima
     * is mandatory: an oversized EndAddress (we previously used 0xFFFFFFFF for
     * RISAF7) malforms the region and cuts off the live CPU -> instant boot fault.
     * Set covers the full ST NPU set so the NPU master can reach FLEXMEM + its
     * cache; without RISAF7/15 those memories stay in reset-default (secure/CID1-
     * only) and the NSEC NPU access faults -> silent bus hang inside neta_run. */
    RISAF_Config_Default(RISAF2,  0x000FFFFF);  /* SRAM1_AXI */
    RISAF_Config_Default(RISAF3,  0x000FFFFF);  /* SRAM2_AXI */
    RISAF_Config_Default(RISAF4,  0xFFFFFFFF);  /* NPU MST0 */
    RISAF_Config_Default(RISAF5,  0xFFFFFFFF);  /* NPU MST1 */
    RISAF_Config_Default(RISAF6,  0xFFFFFFFF);  /* SRAM3,4,5,6_AXI */
    uart_log("[RIF] pre7\r\n");
    RISAF_Config_Default(RISAF7,  0x0007FFFF);  /* FLEXMEM (limit 0x7FFFF; was 0xFFFFFFFF = boot crash) */
    uart_log("[RIF] pre8\r\n");
    RISAF_Config_Default(RISAF8,  0x0003FFFF);  /* NPU_CACHE */
    uart_log("[RIF] pre15\r\n");
    RISAF_Config_Default(RISAF15, 0x00000FFF);  /* NPU_CACHE config (limit 0xFFF; was 0x3FFFF) */
    uart_log("[RIF] post15\r\n");
    RISAF_Config_Default(RISAF11, 0x0FFFFFFF);  /* OCTOSPI1 PSRAM 0x90000000 */
    RISAF_Config_Default(RISAF12, 0x0FFFFFFF);  /* OCTOSPI2 flash 0x70000000 — NPU reads netA weights here */
    __DSB();
}

void Error_Handler(void)
{
    while (1) {
        HAL_GPIO_TogglePin(GPIOO, GPIO_PIN_1);
        for (volatile uint32_t d = 0; d < 400000UL; d++);
    }
}

/* ── Cortex-M55 fault reporter ─────────────────────────────────────
 * Instead of a silent while(1), dump the System Control Block fault
 * status registers + the hardware-stacked exception frame over UART,
 * then strobe LED1. The stacked PC is the faulting instruction; for a
 * precise bus fault (CFSR BFSR bit BFARVALID) BFAR is the bad address.
 * Decode CFSR/HFSR with the ARMv8-M reference manual. */
#define FAULT_REG32(a) (*(volatile uint32_t *)(uintptr_t)(a))

__attribute__((used))
void fault_report(uint32_t *frame, uint32_t exc_return, uint32_t id)
{
    static const char *const names[] = {
        "?", "HardFault", "MemManage", "BusFault",
        "UsageFault", "SecureFault", "NMI"
    };
    uart_log("\r\n\r\n*** CPU FAULT: ");
    uart_log(names[id <= 6u ? id : 0u]);
    uart_log(" ***\r\n");

    /* Hardware-stacked frame: R0,R1,R2,R3,R12,LR,PC,xPSR */
    uart_log("  stacked PC   = "); uart_log_hex(frame[6]); uart_log("  <-- faulting instr\r\n");
    uart_log("  stacked LR   = "); uart_log_hex(frame[5]); uart_log("\r\n");
    uart_log("  stacked xPSR = "); uart_log_hex(frame[7]); uart_log("\r\n");
    uart_log("  R0="); uart_log_hex(frame[0]);
    uart_log(" R1="); uart_log_hex(frame[1]);
    uart_log(" R2="); uart_log_hex(frame[2]);
    uart_log(" R3="); uart_log_hex(frame[3]); uart_log("\r\n");
    uart_log("  R12="); uart_log_hex(frame[4]);
    uart_log(" EXC_RETURN="); uart_log_hex(exc_return); uart_log("\r\n");

    uart_log("  CFSR  = "); uart_log_hex(FAULT_REG32(0xE000ED28)); uart_log("\r\n");
    uart_log("  HFSR  = "); uart_log_hex(FAULT_REG32(0xE000ED2C)); uart_log("\r\n");
    uart_log("  DFSR  = "); uart_log_hex(FAULT_REG32(0xE000ED30)); uart_log("\r\n");
    uart_log("  MMFAR = "); uart_log_hex(FAULT_REG32(0xE000ED34)); uart_log("\r\n");
    uart_log("  BFAR  = "); uart_log_hex(FAULT_REG32(0xE000ED38)); uart_log("  <-- faulting address (if BFARVALID)\r\n");
    uart_log("  SFSR  = "); uart_log_hex(FAULT_REG32(0xE000EDE4)); uart_log("\r\n");
    uart_log("  SFAR  = "); uart_log_hex(FAULT_REG32(0xE000EDE8)); uart_log("\r\n");
    uart_log("*** HALTED — see STM32N6_FAULT_DEBUG.md ***\r\n");

    while (1) {
        HAL_GPIO_TogglePin(GPIOO, GPIO_PIN_1);
        for (volatile uint32_t d = 0; d < 400000UL; d++);
    }
}

/* Naked stubs: pick the active stack (EXC_RETURN bit 2: 0=MSP, 1=PSP),
 * pass frame ptr + EXC_RETURN + a fault id, tail-call fault_report(). */
#define FAULT_STUB(name, id)                       \
__attribute__((naked)) void name(void)             \
{                                                  \
    __asm volatile (                               \
        "tst   lr, #4            \n"               \
        "ite   eq                \n"               \
        "mrseq r0, msp           \n"               \
        "mrsne r0, psp           \n"               \
        "mov   r1, lr            \n"               \
        "movs  r2, #" #id "      \n"               \
        "b     fault_report      \n"               \
    );                                             \
}

FAULT_STUB(HardFault_Handler,   1)
FAULT_STUB(MemManage_Handler,   2)
FAULT_STUB(BusFault_Handler,    3)
FAULT_STUB(UsageFault_Handler,  4)
FAULT_STUB(SecureFault_Handler, 5)
FAULT_STUB(NMI_Handler,         6)
