#include "stm32n6xx.h"
#include "partition_stm32n657xx.h"

uint32_t SystemCoreClock = 480000000U; /* 480 MHz default */

void SystemInit(void)
{
  /* Setup SAU and TrustZone partitions */
  TZ_SAU_Setup();

  /* Enable RIFSC clock and clear all Illegal Access flags.
   * If a previous boot left a flag set, some bus masters might be blocked. */
  RCC->AHB3ENSR |= 0x00000200UL; /* RIFSCEN (bit 9) */
  (void)RCC->AHB3ENR;
  __DSB();
  IAC_S->ICR[0] = 0xFFFFFFFF;
  IAC_S->ICR[1] = 0xFFFFFFFF;
  IAC_S->ICR[2] = 0xFFFFFFFF;
  IAC_S->ICR[3] = 0xFFFFFFFF;
  IAC_S->ICR[4] = 0xFFFFFFFF;
  __DSB();

  /* Set VTOR FIRST so any fault before the LED blink lands in our handlers,
   * not in the FSBL's vector table. */
  SCB->VTOR = 0x70100400UL;

  /* FPU access (must come before any FP use, e.g. printf/libc) */
#if (__FPU_PRESENT == 1) && (__FPU_USED == 1)
  SCB->CPACR |= ((3UL << 20U)|(3UL << 22U));
#endif

  /* Disable UNALIGN_TRP (bit 3) so unaligned accesses are supported in hardware */
  SCB->CCR &= ~(1UL << 3);
  /* Enable UsageFault, BusFault, MemManage handlers */
  SCB->SHCSR |= (1UL << 18) | (1UL << 17) | (1UL << 16);


  /* Enable PWR clock, then enable VDDIO2 supply.
   * LED1 (PO1) lives in the VDDIO2 power domain — without VDDIO2SV the pad
   * is electrically Hi-Z no matter what we write to GPIOO->MODER/ODR, which is
   * exactly why the LED never blinked. The FSBL sets this bit too, but assume
   * nothing about state on entry: setting it again is harmless. */
  RCC->AHB4ENSR = 0x00040000UL;  /* bit 18 = PWREN */
  (void)RCC->AHB4ENR;
  __DSB();
  PWR->SVMCR3 |= 0x00000100UL;   /* bit 8 = VDDIO2SV */
  (void)PWR->SVMCR3;
  __DSB();

  /* Enable GPIOO clock via the dedicated set-register. Read-back required
   * before the first peripheral access (otherwise the MODER write can BusFault
   * if the clock hasn't propagated yet). */
  RCC->AHB4ENSR = 0x00004000UL;  /* bit 14 = GPIOOEN */
  (void)RCC->AHB4ENR;            /* ensure ENR reflects the set */
  __DSB();

  /* PO1 as push-pull output */
  GPIOO->MODER  = (GPIOO->MODER  & ~(3UL << (1 * 2))) | (1UL << (1 * 2));
  GPIOO->OTYPER &= ~(1UL << 1);
  GPIOO->OSPEEDR = (GPIOO->OSPEEDR & ~(3UL << (1 * 2))) | (1UL << (1 * 2));
  GPIOO->PUPDR  &= ~(3UL << (1 * 2));
  __DSB();

  /* 5 fast blinks = entered SystemInit cleanly */
  for (int i = 0; i < 10; i++) {
    GPIOO->ODR ^= (1UL << 1);
    for (volatile int d = 0; d < 200000; d++) { __asm__("nop"); }
  }
  GPIOO->BSRR = (1UL << 1);  /* leave LED ON */
}

void SystemCoreClockUpdate(void)
{
  SystemCoreClock = 480000000U;
}
