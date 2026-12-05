# Host builds of the dp_link codec (firmware/common/dp_link) and its test program.
#   make            build/dp_link_host (strict warnings, -O2) and build/dp_link_host_asan (address + undefined sanitizers)
#   make cross      compile dp_link.c for the WE2 (arm-none-eabi-gcc, Cortex-M55) and the XIAO (xtensa-esp32s3-elf-gcc)
#   make test       selftest + a short fuzz run with both binaries
#   make clean

SRC_DIR := ../../common/dp_link
BUILD   := build
CC      ?= cc
WARN    := -std=c99 -pedantic -Wall -Wextra -Werror -Wshadow -Wconversion -Wsign-conversion -Wcast-align -Wcast-qual \
           -Wstrict-prototypes -Wmissing-prototypes -Wundef -Wdouble-promotion -Wfloat-equal
# The test program uses the same flags except the ones that only matter for the codec itself.
TWARN   := -std=c99 -pedantic -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion
ARM_CC  ?= arm-none-eabi-gcc
XT_CC   ?= $(firstword $(wildcard $(HOME)/.espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc) xtensa-esp32s3-elf-gcc)

LIB_SRC := $(SRC_DIR)/dp_link.c
LIB_HDR := $(SRC_DIR)/dp_link.h

.PHONY: all cross test clean

all: $(BUILD)/dp_link_host $(BUILD)/dp_link_host_asan

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/dp_link.o: $(LIB_SRC) $(LIB_HDR) | $(BUILD)
	$(CC) $(WARN) -O2 -c $(LIB_SRC) -o $@

$(BUILD)/dp_link_host: dp_link_host.c $(BUILD)/dp_link.o $(LIB_HDR) | $(BUILD)
	$(CC) $(TWARN) -O2 -I$(SRC_DIR) dp_link_host.c $(BUILD)/dp_link.o -o $@

$(BUILD)/dp_link_host_asan: dp_link_host.c $(LIB_SRC) $(LIB_HDR) | $(BUILD)
	$(CC) $(WARN) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	    -c $(LIB_SRC) -o $(BUILD)/dp_link_asan.o
	$(CC) $(TWARN) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	    -I$(SRC_DIR) dp_link_host.c $(BUILD)/dp_link_asan.o -o $@

cross: $(LIB_SRC) $(LIB_HDR) | $(BUILD)
	$(ARM_CC) $(WARN) -O2 -mcpu=cortex-m55 -mthumb -mfloat-abi=hard -c $(LIB_SRC) -o $(BUILD)/dp_link_cm55.o
	$(XT_CC) $(WARN) -Os -mlongcalls -c $(LIB_SRC) -o $(BUILD)/dp_link_esp32s3.o

test: all
	./$(BUILD)/dp_link_host selftest
	./$(BUILD)/dp_link_host_asan selftest
	./$(BUILD)/dp_link_host_asan fuzz 1 1

clean:
	rm -rf $(BUILD)
