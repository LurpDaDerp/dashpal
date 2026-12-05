# mpgraph: host shared objects (tests), host warning check, Cortex-M55 cross build and size report.
#   make -C firmware/we2/mpgraph            all of the below + size report
#   make -C firmware/we2/mpgraph host       build_mpgraph/libmpgraph.so (driven by tests/test_mpgraph_*.py through ctypes): the
#                                           default build, float-only warp set-up (MPG_NO_DOUBLE=1 is the source default)
#   make -C firmware/we2/mpgraph hostdp     build_mpgraph/libmpgraph_dp.so: OpenCV's double set-up (MPG_NO_DOUBLE=0)
#   make -C firmware/we2/mpgraph hostmve    build_mpgraph/libmpgraph_mve.so: the Helium path through the host MVE shim
#   make -C firmware/we2/mpgraph m55        build_mpgraph/m55/libmpgraph.a with arm-none-eabi-gcc -mcpu=cortex-m55 -O2 (Helium on)
ROOT := $(abspath ../../..)
OUT ?= $(ROOT)/build_mpgraph
SRCS := src/mpg_detect.c src/mpg_warp.c src/mpg_geometry.c src/mpg_lens.c src/mpg_measure.c src/mpg_track.c src/mpg_tables.c
HDRS := include/mpgraph.h src/mpg_internal.h src/mpg_tables.h src/mpg_mve.h
WARN := -std=c99 -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -Iinclude -Isrc
CC ?= gcc
HOSTCC := gcc
ARMCC := /usr/bin/arm-none-eabi-gcc
ARMSIZE := /usr/bin/arm-none-eabi-size
ARMAR := /usr/bin/arm-none-eabi-ar
M55FLAGS := -mcpu=cortex-m55 -mfloat-abi=hard -mthumb -O2 -ffunction-sections -fdata-sections

.PHONY: all host hostdp hostmve hostmvefill hostcheck m55 m55sp m55dp m55scalar size
all: host hostdp hostmve hostmvefill hostcheck m55 m55sp m55dp m55scalar size

host: $(OUT)/libmpgraph.so
$(OUT)/libmpgraph.so: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) -O2 -fPIC -shared -o $@ $(SRCS) -lm

# OpenCV's double-precision warp set-up (only for an FPU with double precision; bit-exact OpenCV corner arithmetic)
hostdp: $(OUT)/libmpgraph_dp.so
$(OUT)/libmpgraph_dp.so: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) -DMPG_NO_DOUBLE=0 -O2 -fPIC -shared -o $@ $(SRCS) -lm

# the Helium (MVE) warp path compiled on the host through the plain-C intrinsics model of src/mpg_mve.h
hostmve: $(OUT)/libmpgraph_mve.so
$(OUT)/libmpgraph_mve.so: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) -DMPG_MVE_SHIM=1 -O2 -fPIC -shared -o $@ $(SRCS) -lm

# the same with the letterbox fill (MPG_WARP_FILL=1, the WE2's DPV_FAST_CROP build) and the path counters
hostmvefill: $(OUT)/libmpgraph_mvefill.so
$(OUT)/libmpgraph_mvefill.so: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) -DMPG_MVE_SHIM=1 -DMPG_WARP_FILL=1 -DMPG_WARP_STATS=1 -O2 -fPIC -shared -o $@ $(SRCS) -lm

hostcheck: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)/hostcheck
	for s in $(SRCS); do $(HOSTCC) $(WARN) -O2 -c $$s -o $(OUT)/hostcheck/$$(basename $$s .c).o || exit 1; done
	for s in $(SRCS); do $(HOSTCC) $(WARN) -DMPG_MVE_SHIM=1 -O2 -c $$s -o $(OUT)/hostcheck/mve_$$(basename $$s .c).o || exit 1; done
	for s in $(SRCS); do $(HOSTCC) $(WARN) -DMPG_MVE_SHIM=1 -DMPG_WARP_FILL=1 -DMPG_WARP_STATS=1 -O2 -c $$s -o $(OUT)/hostcheck/fill_$$(basename $$s .c).o || exit 1; done
	for s in $(SRCS); do $(HOSTCC) $(WARN) -DMPG_NO_DOUBLE=0 -O2 -c $$s -o $(OUT)/hostcheck/dp_$$(basename $$s .c).o || exit 1; done

m55: $(OUT)/m55/libmpgraph.a
$(OUT)/m55/libmpgraph.a: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)/m55
	for s in $(SRCS); do $(ARMCC) $(WARN) $(M55FLAGS) -c $$s -o $(OUT)/m55/$$(basename $$s .c).o || exit 1; done
	rm -f $@ && $(ARMAR) rcs $@ $(OUT)/m55/*.o

# Cortex-M55 with a single-precision-only FPU (the default build must not need double precision): a double operation left
# in the code would become a soft-float call (__aeabi_d*), which tests/test_mpgraph_build.py looks for
m55sp: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)/m55sp
	for s in $(SRCS); do $(ARMCC) $(WARN) -march=armv8.1-m.main+mve.fp -mfloat-abi=hard -mthumb -O2 -ffunction-sections -fdata-sections -c $$s -o $(OUT)/m55sp/$$(basename $$s .c).o || exit 1; done

# opt-in double-precision set-up (MPG_NO_DOUBLE=0), only once bring-up shows the FPU has double precision
m55dp: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)/m55dp
	for s in $(SRCS); do $(ARMCC) $(WARN) -DMPG_NO_DOUBLE=0 $(M55FLAGS) -c $$s -o $(OUT)/m55dp/$$(basename $$s .c).o || exit 1; done

# scalar-only M55 build (MPG_NO_MVE=1), for code-size and bring-up comparisons with the Helium path
m55scalar: $(SRCS) $(HDRS)
	@mkdir -p $(OUT)/m55scalar
	for s in $(SRCS); do $(ARMCC) $(WARN) -DMPG_NO_MVE=1 $(M55FLAGS) -c $$s -o $(OUT)/m55scalar/$$(basename $$s .c).o || exit 1; done

size: m55
	$(ARMSIZE) -t $(OUT)/m55/*.o
