# Host build of the engine (no ESP-IDF): a shared library for the Python parity tests and a small timing probe.
#   make            -> build/libdms_engine.so       the device arithmetic (double, plain products)
#                      build/libdms_engine_np.so    the same with numpy's product order (DMS_ENGINE_NP_ROUNDING=1, parity host)
#                      build/libdms_engine_fast.so  float32 centre loops (DMS_ENGINE_FAST_GEOMETRY=1)
#                      build/dms_engine_bench       host timing probe
#   make clean
CC ?= gcc
CFLAGS ?= -std=c99 -O2 -ffp-contract=off -fPIC -Wall -Wextra -Wno-unused-parameter -Wstack-usage=8192
SRCS := src/dms_engine.c src/dms_engine_config.c src/dms_geom.c src/dms_calib.c src/dms_runtime.c src/dms_decision.c \
        src/dms_drowsy.c src/dms_alerts.c src/dms_adapter.c
HDRS := include/dms_engine.h include/dms_engine_config.h src/dms_internal.h
BUILD := build

all: $(BUILD)/libdms_engine.so $(BUILD)/libdms_engine_np.so $(BUILD)/libdms_engine_fast.so $(BUILD)/dms_engine_bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libdms_engine.so: $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -shared -o $@ $(SRCS) -lm

$(BUILD)/libdms_engine_np.so: $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -DDMS_ENGINE_NP_ROUNDING=1 -Iinclude -Isrc -shared -o $@ $(SRCS) -lm

$(BUILD)/libdms_engine_fast.so: $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -DDMS_ENGINE_FAST_GEOMETRY=1 -Iinclude -Isrc -shared -o $@ $(SRCS) -lm

$(BUILD)/libdms_engine_count.so: $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -DDMS_ENGINE_COUNT_OPS=1 -Iinclude -Isrc -shared -o $@ $(SRCS) -lm

$(BUILD)/libdms_engine_fast_count.so: $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -DDMS_ENGINE_COUNT_OPS=1 -DDMS_ENGINE_FAST_GEOMETRY=1 -Iinclude -Isrc -shared -o $@ $(SRCS) -lm

count: $(BUILD)/libdms_engine_count.so $(BUILD)/libdms_engine_fast_count.so

$(BUILD)/dms_engine_bench: host/dms_engine_bench.c $(SRCS) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ host/dms_engine_bench.c $(SRCS) -lm

clean:
	rm -rf $(BUILD)

.PHONY: all clean count
