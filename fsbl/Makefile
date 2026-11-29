PROJECT   = Template_XIP_FSBL
BUILD_DIR = build

TOOLCHAIN_DIR ?= /home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi
CROSS      = $(TOOLCHAIN_DIR)/bin/arm-none-eabi-
CC         = $(CROSS)gcc
AS         = $(CROSS)gcc -x assembler-with-cpp
OBJCOPY    = $(CROSS)objcopy
SIZE       = $(CROSS)size

STM32CUBE_DIR ?= /home/pc/sby/STM32CubeN6
HAL_DIR    = $(STM32CUBE_DIR)/Drivers/STM32N6xx_HAL_Driver
CMSIS_DIR  = $(STM32CUBE_DIR)/Drivers/CMSIS
BOOT_DIR   = $(STM32CUBE_DIR)/Middlewares/ST/STM32_ExtMem_Manager/boot

MCU        = -mcpu=cortex-m55 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16
DEFS       = -DSTM32N657xx -DUSE_HAL_DRIVER -DUSE_FULL_LL_DRIVER

INCLUDES   = -IInc -I$(HAL_DIR)/Inc -I$(CMSIS_DIR)/Device/ST/STM32N6xx/Include -I$(CMSIS_DIR)/Core/Include
INCLUDES  += -I$(STM32CUBE_DIR)/Middlewares/ST/STM32_ExtMem_Manager
INCLUDES  += -I$(STM32CUBE_DIR)/Middlewares/ST/STM32_ExtMem_Manager/inc
INCLUDES  += -I$(BOOT_DIR)

C_SRCS     = Src/main.c Src/extmem.c Src/stm32_boot_xip.c Src/stm32n6xx_it.c Src/system_stm32n6xx_fsbl.c
C_SRCS    += $(STM32CUBE_DIR)/Middlewares/ST/STM32_ExtMem_Manager/stm32_extmem.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_rcc.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_rcc_ex.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_gpio.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_pwr.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_pwr_ex.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_uart.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_uart_ex.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_xspi.c
C_SRCS    += $(HAL_DIR)/Src/stm32n6xx_hal_cortex.c

ASM_SRCS   = Startup/startup_stm32n657xx_fsbl.s

CFLAGS     = $(MCU) $(DEFS) $(INCLUDES) -O2 -Wall -ffunction-sections -fdata-sections -std=c11 -mcmse
ASFLAGS    = $(MCU) $(DEFS) $(INCLUDES)
LDFLAGS    = $(MCU) -TLinker/STM32N657XX_AXISRAM2_fsbl.ld -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/$(PROJECT).map

OBJS       = $(addprefix $(BUILD_DIR)/, $(notdir $(C_SRCS:.c=.o)))
OBJS      += $(addprefix $(BUILD_DIR)/, $(notdir $(ASM_SRCS:.s=.o)))

vpath %.c $(sort $(dir $(C_SRCS)))
vpath %.s $(sort $(dir $(ASM_SRCS)))

$(BUILD_DIR)/$(PROJECT).bin: $(BUILD_DIR)/$(PROJECT).elf
	$(OBJCOPY) -O binary $< $@

$(BUILD_DIR)/$(PROJECT).elf: $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) -lm -lc -lnosys -o $@
	$(SIZE) $@

$(BUILD_DIR)/%.o: %.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.s | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)
