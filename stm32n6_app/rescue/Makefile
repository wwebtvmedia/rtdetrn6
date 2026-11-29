# ============================================================================
# RAM-RESIDENT FSBL RESCUE IMAGE for STM32N6570-DK
# ============================================================================
# Builds a minimal FSBL clone linked at the BootROM serial-boot download
# buffer (0x34108000) that maps the external NOR (XSPI2 / XSPIM port 2) and
# boots the signed application at 0x70100000. Used to recover a board whose
# NOR FSBL slot is blank and whose BootROM has fallen into the RIF-locked
# serial-boot (USB DFU) state — see STM32N6_FAULT_DEBUG.md.
#
# Deliver with:
#   STM32_Programmer_CLI -c port=USB1 -d build/rescue_trusted.bin 1 -s

CUBE   ?= /home/pc/sby/STM32CubeN6
TC     ?= /home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi/bin/arm-none-eabi
EXTMEM := $(CUBE)/Middlewares/ST/STM32_ExtMem_Manager
HAL    := $(CUBE)/Drivers/STM32N6xx_HAL_Driver/Src

PREFIX := $(TC)

BUILD  := build

C_SOURCES := \
Src/main.c \
Src/fsbl_blob.c \
Src/extmem.c \
Src/stm32n6xx_hal_msp.c \
Src/stm32n6xx_it.c \
Src/system_stm32n6xx_fsbl.c \
$(EXTMEM)/stm32_extmem.c \
$(EXTMEM)/sal/stm32_sal_xspi.c \
$(EXTMEM)/nor_sfdp/stm32_sfdp_driver.c \
$(EXTMEM)/nor_sfdp/stm32_sfdp_data.c \
$(EXTMEM)/boot/stm32_boot_xip.c \
$(HAL)/stm32n6xx_hal.c \
$(HAL)/stm32n6xx_hal_rcc.c \
$(HAL)/stm32n6xx_hal_rcc_ex.c \
$(HAL)/stm32n6xx_hal_gpio.c \
$(HAL)/stm32n6xx_hal_xspi.c \
$(HAL)/stm32n6xx_hal_dma.c \
$(HAL)/stm32n6xx_hal_cortex.c \
$(HAL)/stm32n6xx_hal_pwr.c \
$(HAL)/stm32n6xx_hal_pwr_ex.c \
$(HAL)/stm32n6xx_hal_bsec.c \
$(HAL)/stm32n6xx_hal_exti.c

ASM_SOURCES := \
Startup/startup_stm32n657xx_fsbl.s

C_INCLUDES := \
-IInc \
-I$(EXTMEM) \
-I$(EXTMEM)/sal \
-I$(EXTMEM)/nor_sfdp \
-I$(EXTMEM)/boot \
-I$(CUBE)/Drivers/STM32N6xx_HAL_Driver/Inc \
-I$(CUBE)/Drivers/CMSIS/Device/ST/STM32N6xx/Include \
-I$(CUBE)/Drivers/CMSIS/Include

C_DEFS := \
-DNO_OTP_FUSE \
-DUSE_FULL_DRIVER=1 \
-DSTM32N657xx

CPU := -mcpu=cortex-m55
MCU := $(CPU) -mthumb -mcmse $(C_DEFS) $(C_INCLUDES) -Og -ffunction-sections -fdata-sections -fno-common -fno-omit-frame-pointer -Wall -fstack-usage -g3

.PHONY: all clean sign

all: $(BUILD)/rescue.elf $(BUILD)/rescue.bin $(BUILD)/rescue.su

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(PREFIX)-gcc -c $(MCU) $< -o $@

$(BUILD)/%.o: %.s
	@mkdir -p $(dir $@)
	$(PREFIX)-gcc -c $(CPU) -mthumb -mcmse -x assembler-with-cpp $< -o $@

$(BUILD)/rescue.elf: $(addprefix $(BUILD)/,$(C_SOURCES:.c=.o) $(ASM_SOURCES:.s=.o)) rescue.ld
	$(PREFIX)-gcc $(MCU) -T rescue.ld -Wl,-Map=$(BUILD)/rescue.map,--cref -Wl,--gc-sections -Wl,--print-memory-usage $(filter-out rescue.ld,$^) -o $@
	$(PREFIX)-size $@

$(BUILD)/rescue.bin: $(BUILD)/rescue.elf
	$(PREFIX)-objcopy -O binary $< $@

$(BUILD)/rescue.su: $(BUILD)/rescue.elf
	@true

sign: $(BUILD)/rescue.bin
	../../scripts/stm32n6_sign.sh $(BUILD)/rescue.bin $(BUILD)/rescue_trusted.bin fsbl

clean:
	rm -rf $(BUILD)
