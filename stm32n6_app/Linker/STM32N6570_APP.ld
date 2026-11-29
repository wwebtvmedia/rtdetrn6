/*
 * STM32N6570_APP.ld — Application XIP linker script
 *
 * Memory layout verified against ST official template:
 *   Templates/Template_FSBL_XIP/STM32CubeIDE/AppS/STM32N657XX_XIP.ld
 *   Applications/VENC/VENC_USB/STM32CubeIDE/Appli/STM32N657XX.ld
 *
 * STM32N6570-DK memory map:
 *   XSPI2 → NOR Flash (MX66UW1G45G 128MB) → CPU address 0x70000000
 *   XSPI1 → PSRAM (APS256XX 32MB)          → CPU address 0x90000000
 *
 * The FSBL (First Stage Boot Loader) must configure XSPI2 in XIP mode
 * before jumping to 0x70100400.  PSRAM is initialised by the application
 * via BSP_XSPI_RAM_Init(0) + BSP_XSPI_RAM_EnableMemoryMappedMode(0).
 */

ENTRY(Reset_Handler)

_Min_Heap_Size  = 0x4000;   /* 16 KB heap  */
_Min_Stack_Size = 0x8000;   /* 32 KB stack */

/* Stack in AXISRAM1, top of region — matches ST's STM32N657XX_XIP.ld template.
 * DTCM is fine in theory on CM55, but every working ST sample uses AXISRAM here
 * so don't change this variable while debugging. */
_estack = ORIGIN(RAM) + LENGTH(RAM);
_sstack = _estack - _Min_Stack_Size;

/* Export PSRAM bounds for optional MPU config */
__psram_region_start__ = ORIGIN(PSRAM);
__psram_region_end__   = ORIGIN(PSRAM) + LENGTH(PSRAM);

MEMORY
{
  /* NOR Flash XIP — app starts at +0x400 (STM2 v2.3 header size with -align).
   * The app region runs up to the weights blob, which app_ai_display.c binds
   * memory-mapped at 0x71000000 (WEIGHTS_FLASH_ADDR).  Max app span therefore
   * is 0x71000000 - 0x70100400 = 0xEFFC00 = 15359K — do not raise past this
   * or the XIP image collides with network_data.bin. */
  ROM    (rx)   : ORIGIN = 0x70100400,   LENGTH = 15359K

  /* AXISRAM — firmware low 1 MB; NPU activation pools use 0x34100000-0x343C0000. */
  RAM    (rw)   : ORIGIN = 0x34000000,   LENGTH = 1024K

  /* DTCM (128 KB) — stack lives here */
  DTCM   (rw)   : ORIGIN = 0x30000000,   LENGTH = 128K

  /* External PSRAM via XSPI1 (32 MB total, 0x90000000-0x92000000).
   * SPLIT TO AVOID NPU/framebuffer collision: the firmware .psram_bss (LCD
   * framebuffer + netA/B/C I/O buffers) is confined to the low 16 MB here
   * (0x90000000-0x91000000). The NPU generator's activation arena is RESERVED
   * for the high 16 MB (0x91000000-0x92000000) via profiles/stm32n6_gen_npu.mpool
   * (hyperRAM offset=0x91000000). Keeping LENGTH=16M is the hard guard: the
   * linker physically cannot place a firmware buffer into the NPU window.
   * Do NOT raise past 16M without also moving the mpool hyperRAM offset up. */
  PSRAM  (rw)   : ORIGIN = 0x90000000,   LENGTH = 16M
}

SECTIONS
{
  /* ── Vector table + code + rodata in Flash (XIP) ───────────── */
  .isr_vector :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector))
    . = ALIGN(4);
  } > ROM

  /* [PAGE-SKIP] la NOR : la page 0x70138400-0x701384FF est morte en écriture
   * (07/10/2026 — le byte 0x70138440 refuse 0xCD, confirmé sur NOR fraîche).
   * La section réserve 0x200 bytes à cette adresse exacte : le contenu du
   * binaire y est 0x00 = les bytes morts lus 0x00 (le verify passe). */
  /* [PAGE-SKIP] la NOR : la page 0x70138400-0x701384FF morte en écriture
   * (07/10/2026). La section est placée à l'adresse fixe 0x70138400 dans la ROM. */
  .dead_page_skip 0x70138400 :
  {
    KEEP(*(.dead_page_skip_data))
  } > ROM

  .text :
  {
    . = ALIGN(4);
    *(.text)
    *(.text*)
    *(.glue_7)
    *(.glue_7t)
    *(.eh_frame)
    *(.RamFunc)
    *(.RamFunc*)
    KEEP(*(.init))
    KEEP(*(.fini))
    . = ALIGN(4);
    _etext = .;
  } > ROM

  .rodata :
  {
    . = ALIGN(4);
    *(.rodata)
    *(.rodata*)
    . = ALIGN(4);
  } > ROM

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > ROM
  .ARM :
  {
    __exidx_start = .;
    *(.ARM.exidx*)
    __exidx_end = .;
  } > ROM

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array*))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > ROM

  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array*))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > ROM

  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array*))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } > ROM

  /* ── Initialised data loaded from Flash, runs in AXISRAM ────── */
  _sidata = LOADADDR(.data);
  .data :
  {
    . = ALIGN(4);
    _sdata = .;
    *(.data)
    *(.data*)
    . = ALIGN(4);
    _edata = .;
  } > RAM AT > ROM

  /* ── Zero-initialised BSS in AXISRAM ─────────────────────────── */
  .bss :
  {
    . = ALIGN(4);
    _sbss = .;
    __bss_start__ = _sbss;
    *(.bss)
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    _ebss = .;
    __bss_end__ = _ebss;
  } > RAM

  /* ── PSRAM: large buffers (activations + framebuffers) ────────── */
  .psram_section (NOLOAD) :
  {
    . = ALIGN(32);
    *(.psram_bss)
    *(.psram_bss*)
    . = ALIGN(32);
  } > PSRAM

  /* ── Stack in DTCM ────────────────────────────────────────────── */
  ._user_heap_stack :
  {
    . = ALIGN(8);
    PROVIDE(end = .);
    PROVIDE(_end = .);
    . = . + _Min_Heap_Size;
    . = . + _Min_Stack_Size;
    . = ALIGN(8);
  } > DTCM

  .ARM.attributes 0 : { *(.ARM.attributes) }
}
