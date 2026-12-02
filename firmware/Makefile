# Build the Yahboom STM32 balance-car firmware (HAL version) with GCC on macOS.
#
# Compiler/linker flags mirror Yahboom's STM32CubeIDE "Debug" build
# (vendor/.../3.HAL(stm32ide)/stm32_Balance_Car_HAL/Debug/*.mk), so the
# binary behaves the same as their factory build.
#
#   make            build build/balance_car.{elf,hex,bin}
#   make find-boot-seq   try the 4 possible DTR/RTS sequences, report which works
#   make probe      talk to the board's bootloader, read chip info (changes nothing)
#   make backup     read the whole flash into backup_<date>.bin
#   make flash      build, then write build/balance_car.bin to the board
#   make flash-motor-test   build + write the motor test (Motor_Test() in
#                   APP/app_control.c) instead of balancing; `make flash` undoes it
#   make flash-factory   write Yahboom's prebuilt factory .hex
#   make restore    write back the backup_*.bin taken from this robot
#   make monitor    open the board's USB serial port (230400 baud)
#   make compdb     regenerate compile_commands.json (VS Code IntelliSense)
#   make test       build + run the host tests (test/) with the Mac's cc
#   make clean

TARGET := balance_car
BUILD  := build

# ---- Toolchain -------------------------------------------------------------
# Arm GNU Toolchain, unpacked (no installer) into ~/opt. Override with
#   make TOOLCHAIN=/some/other/bin
TOOLCHAIN ?= $(HOME)/opt/arm-gnu-toolchain-15.3.rel2-darwin-arm64-arm-none-eabi/bin
CC      := $(TOOLCHAIN)/arm-none-eabi-gcc
OBJCOPY := $(TOOLCHAIN)/arm-none-eabi-objcopy
SIZE    := $(TOOLCHAIN)/arm-none-eabi-size

# ---- Sources ---------------------------------------------------------------
C_SRCS   := $(shell find APP BSP Core Drivers -name '*.c' | sort)
ASM_SRCS := Core/Startup/startup_stm32f103rctx.s
LDSCRIPT := STM32F103RCTX_FLASH.ld

INC_DIRS := \
  Core/Inc \
  Drivers/STM32F1xx_HAL_Driver/Inc \
  Drivers/STM32F1xx_HAL_Driver/Inc/Legacy \
  Drivers/CMSIS/Device/ST/STM32F1xx/Include \
  Drivers/CMSIS/Include \
  BSP BSP/Beep BSP/Enconder BSP/Key BSP/Motor BSP/Usart1 BSP/MPU6050 \
  BSP/MPU6050/DMP BSP/IIC_Software BSP/LED BSP/delay BSP/INT_Sever BSP/OLED \
  BSP/Timer BSP/Battery BSP/Ultrasonic BSP/Bluetooth BSP/Lidar BSP/k210 \
  BSP/IRtracking BSP/PS2 BSP/CCD BSP/ElE_Track \
  APP APP/filter APP/KF APP/PID APP/mode APP/APPLidar APP/APPK210 APP/OLED_Show

DEFS := -DDEBUG -DUSE_HAL_DRIVER -DSTM32F103xE -DUSE_FULL_LL_DRIVER

# ---- Flags -----------------------------------------------------------------
MCU     := -mcpu=cortex-m3 -mthumb -mfloat-abi=soft
OPT     ?= -O0
CFLAGS  := $(MCU) -std=gnu11 -g3 $(OPT) $(DEFS) $(addprefix -I,$(INC_DIRS)) \
           -ffunction-sections -fdata-sections -Wall --specs=nano.specs -MMD -MP
ASFLAGS := $(MCU) -g3 -DDEBUG -x assembler-with-cpp --specs=nano.specs -MMD -MP
LDFLAGS := $(MCU) -T$(LDSCRIPT) --specs=nosys.specs --specs=nano.specs -static \
           -Wl,-Map=$(BUILD)/$(TARGET).map -Wl,--gc-sections \
           -u _printf_float -u _scanf_float \
           -Wl,--start-group -lc -lm -Wl,--end-group

OBJS := $(addprefix $(BUILD)/,$(C_SRCS:.c=.o) $(ASM_SRCS:.s=.o))

# ---- Board connection (USB-C port, CH340 USB-serial chip) ------------------
# First matching USB serial device; override with  make flash PORT=/dev/cu.xxx
PORT ?= $(firstword $(wildcard /dev/cu.wchusbserial* /dev/cu.usbserial-*))
FLASH_BAUD ?= 115200
# How stm32flash wiggles DTR/RTS to drop the chip into its ROM bootloader and
# back out. Format "<enter>:<exit>"; "x" = assert line x (pin LOW),
# "-x" = de-assert (pin HIGH), "," = 100 ms pause, "&" = at the same time.
# Board wiring (schematic Q4/Q5): RESET is held while RTS asserted AND DTR
# de-asserted; RTS asserted also pulls BOOT0 high.
#   enter: both idle -> rts (reset + BOOT0) -> dtr (release reset, BOOT0 stays
#          high -> ROM bootloader) -> pause so the bootloader is ready
#   exit:  rts (reset) -> -rts (release reset, BOOT0 low -> runs our firmware)
# Verified on this board 2026-11-18 (reads Device ID 0x0414).
BOOT_SEQ ?= -dtr&-rts,rts,dtr,:-dtr&rts,-rts
STM32FLASH := stm32flash -b $(FLASH_BAUD) -i '$(BOOT_SEQ)'
FACTORY_HEX := prebuilt/stm32_Balance_Car_L.hex

# ---- Rules -----------------------------------------------------------------
all: $(BUILD)/$(TARGET).hex $(BUILD)/$(TARGET).bin
	@$(SIZE) $(BUILD)/$(TARGET).elf

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	@echo "CC  $<"
	@$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.s
	@mkdir -p $(dir $@)
	@echo "AS  $<"
	@$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS) $(LDSCRIPT)
	@echo "LD  $@"
	@$(CC) $(OBJS) $(LDFLAGS) -o $@

$(BUILD)/%.hex: $(BUILD)/%.elf
	@$(OBJCOPY) -O ihex $< $@

$(BUILD)/%.bin: $(BUILD)/%.elf
	@$(OBJCOPY) -O binary $< $@

check-port:
	@test -n "$(PORT)" || { echo "No board found: plug in the USB-C cable (ls /dev/cu.*)"; exit 1; }
	@echo "Using $(PORT)"

probe: check-port
	$(STM32FLASH) $(PORT)

# Read-only: each attempt only asks the bootloader for the chip ID.
# The 4 candidates = {RTS asserted or not for BOOT0} x {DTR pulse polarity}.
BOOT_SEQ_CANDIDATES := '-dtr&-rts,rts,dtr,:-dtr&rts,-rts'  '-dtr&-rts,-rts,dtr,:-dtr&-rts' \
                       '-dtr&-rts,rts,-dtr,:-rts'           '-dtr&-rts,dtr,-dtr,:-dtr'
find-boot-seq: check-port
	@for s in $(BOOT_SEQ_CANDIDATES); do \
	  echo "--- trying BOOT_SEQ=$$s"; \
	  if stm32flash -b $(FLASH_BAUD) -i "$$s" $(PORT) 2>&1 | grep 'Device ID'; then \
	    echo ">>> This one works. Set it as the BOOT_SEQ default in firmware/Makefile:"; \
	    echo "    BOOT_SEQ ?= $$s"; exit 0; fi; \
	done; echo "None worked. Check the cable/power switch, then see README 'Flashing troubleshooting'."; exit 1

backup: check-port
	$(STM32FLASH) -r backup_$$(date +%Y%m%d_%H%M%S).bin $(PORT)

flash: all check-port
	$(STM32FLASH) -w $(BUILD)/$(TARGET).bin -v -g 0x0 $(PORT)

# Separate build folder, so the normal build's objects stay as they are.
flash-motor-test: check-port
	$(MAKE) BUILD=$(BUILD)/motor_test DEFS="$(DEFS) -DMOTOR_TEST" all
	$(STM32FLASH) -w $(BUILD)/motor_test/$(TARGET).bin -v -g 0x0 $(PORT)

flash-factory: check-port
	$(STM32FLASH) -w $(FACTORY_HEX) -v -g 0x0 $(PORT)

# Put back the exact firmware the robot shipped with (from `make backup`).
# It differs from both of Yahboom's downloadable .hex files.
RESTORE ?= $(lastword $(sort $(wildcard backup_*.bin)))
restore: check-port
	@test -n "$(RESTORE)" || { echo "No backup_*.bin found; run make backup first"; exit 1; }
	$(STM32FLASH) -w $(RESTORE) -v -g 0x0 $(PORT)

# --lower-dtr/--lower-rts: keep the reset/BOOT0 lines idle so opening the
# port doesn't reset the board. Quit picocom with Ctrl-A then Ctrl-X.
monitor: check-port
	picocom -b 230400 --lower-dtr --lower-rts --imap lfcrlf $(PORT)

# One JSON entry per .c file with its exact compile command, so the editor
# knows every include path and #define the real build uses.
compdb:
	@{ echo '['; \
	  $(foreach s,$(C_SRCS),printf '  {"directory": "%s", "file": "%s", "command": "%s"},\n' \
	    "$(CURDIR)" "$(s)" "$(CC) $(CFLAGS) -c $(s) -o $(BUILD)/$(s:.c=.o)";) \
	  echo ']'; } | sed -e ':a' -e 'N' -e '$$!ba' -e 's/},\n]/}\n]/' > compile_commands.json
	@echo "Wrote compile_commands.json ($(words $(C_SRCS)) files)"

# Host tests for the HAL-free modules (APP/drive_cmd.c, APP/packet_parser.c,
# APP/ultra_guard.c),
# built with the Mac's own compiler, not the ARM one.
HOST_CC ?= cc
test:
	@mkdir -p $(BUILD)/host
	$(HOST_CC) -std=c11 -Wall -Wextra -IAPP -o $(BUILD)/host/test_drive_cmd \
	  test/test_drive_cmd.c APP/drive_cmd.c APP/packet_parser.c -lm
	$(BUILD)/host/test_drive_cmd
	$(HOST_CC) -std=c11 -Wall -Wextra -IAPP -o $(BUILD)/host/test_ultra_guard \
	  test/test_ultra_guard.c APP/ultra_guard.c
	$(BUILD)/host/test_ultra_guard

clean:
	rm -rf $(BUILD)

-include $(OBJS:.o=.d)

.PHONY: all check-port find-boot-seq probe backup flash flash-motor-test flash-factory restore monitor compdb test clean
