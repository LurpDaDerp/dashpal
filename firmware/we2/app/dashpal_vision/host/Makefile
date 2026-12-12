# dashpal_vision host builds (tests only; the WE2 build is firmware/we2/tools/build.sh).
#   make -C firmware/we2/app/dashpal_vision/host            all of the below
#   lib       build_we2app/libdpv_host.so   portable core + mpgraph + dp_link + host harness (tests/we2app_lib.py)
#   prelu     build_we2app/prelu_ref_test   DP_PRELU against TFLM's reference kernel compiled from the SDK tree
#   m55check  every portable source compiled for the Cortex-M55 with -Werror (warnings in our code fail the target)
#   tflm_plan build_we2app/tflm_plan        TFLM memory plan of the Vela models (SDK TFLM sources on the host, tflm_plan.cc)
ROOT := $(abspath ../../../../..)
APP := $(abspath ..)
MPG := $(ROOT)/firmware/we2/mpgraph
DPL := $(ROOT)/firmware/common/dp_link
SDK := $(ROOT)/firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/EPII_CM55M_APP_S
TFLM := $(SDK)/library/inference/tflmtag2412_u55tag2411
OUT ?= $(ROOT)/build_we2app
# EXTRA: build options for a variant library (e.g. OUT=$(ROOT)/build_we2app_f1 EXTRA=-DDPV_TRACK_ONLY=1)
EXTRA ?=

CORE := $(APP)/dpv_core.c $(APP)/dpv_pipe.c $(APP)/dpv_motion.c $(APP)/dpv_acq.c $(APP)/dpv_view.c $(APP)/dpv_orient.c $(APP)/dpv_linkio.c $(APP)/dpv_sha256.c \
        $(APP)/dp_prelu.c $(APP)/gaze_runner.c $(APP)/dpv_gaze.c $(APP)/dpv_models.c $(APP)/dpv_stagedbg.c \
        $(APP)/dpv_gaze_ridge.c $(APP)/dpv_f4.c $(APP)/dpv_gze.c $(APP)/dpv_gze_w.c $(APP)/dpv_clip.c
MPGSRC := $(wildcard $(MPG)/src/*.c)
INC := -I$(APP) -I$(MPG)/include -I$(DPL)
WARN := -std=c99 -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -Wno-unused-function
# the gaze C side must round exactly like numpy (dpv_gaze.h): no fused multiply-add anywhere in the portable code
FPC := -ffp-contract=off
HOSTCC := gcc
HOSTCXX := g++
ARMCC := /usr/bin/arm-none-eabi-gcc
M55 := -mcpu=cortex-m55 -mfloat-abi=hard -mthumb -O2 -ffunction-sections -fdata-sections

.PHONY: all lib prelu m55check tflm_plan
all: lib prelu m55check tflm_plan

lib: $(OUT)/libdpv_host.so
$(OUT)/libdpv_host.so: $(CORE) $(APP)/host/dpv_host.c $(MPGSRC) $(DPL)/dp_link.c $(wildcard $(APP)/*.h) $(MPG)/include/mpgraph.h $(DPL)/dp_link.h
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) $(FPC) -O2 -fPIC -shared -DDPV_STAGE_DBG=1 $(EXTRA) $(INC) -o $@ $(CORE) $(APP)/host/dpv_host.c $(MPGSRC) $(DPL)/dp_link.c -lm

prelu: $(OUT)/prelu_ref_test
$(OUT)/prelu_ref_test: $(APP)/dp_prelu.c $(APP)/dp_prelu.h $(APP)/host/prelu_ref_test.cc
	@mkdir -p $(OUT)
	$(HOSTCC) $(WARN) -O2 -I$(APP) -c $(APP)/dp_prelu.c -o $(OUT)/dp_prelu_host.o
	$(HOSTCXX) -std=c++17 -O2 -DTF_LITE_STATIC_MEMORY -I$(TFLM) -I$(TFLM)/third_party/gemmlowp \
	  -I$(TFLM)/third_party/flatbuffers/include -I$(TFLM)/third_party/ruy -I$(APP) \
	  $(APP)/host/prelu_ref_test.cc $(TFLM)/tensorflow/lite/kernels/internal/quantization_util.cc \
	  $(TFLM)/tensorflow/lite/kernels/internal/common.cc $(OUT)/dp_prelu_host.o -o $@

m55check:
	@mkdir -p $(OUT)/m55
	for s in $(CORE); do $(ARMCC) $(WARN) $(FPC) $(M55) $(EXTRA) $(INC) -c $$s -o $(OUT)/m55/$$(basename $$s .c).o || exit 1; done
	/usr/bin/arm-none-eabi-objdump -d -m armv8.1-m.main $(OUT)/m55/dp_prelu.o > $(OUT)/m55/dp_prelu.dis

# ---- TFLM memory plan on the host (the SDK's TFLM and CMSIS-NN sources, portable C paths) ----
CMSISNN := $(SDK)/library/cmsis_nn/cmsis_nn_7_0_0
TFLM_MICRO := $(filter-out %_test.cc %/fake_micro_context.cc %/mock_micro_graph.cc %/test_helpers.cc %/test_helper_custom_ops.cc \
              %/recording_micro_allocator.cc %/system_setup.cc, $(wildcard $(TFLM)/tensorflow/lite/micro/*.cc))
TFLM_SUB := $(filter-out %_test.cc %/recording_single_arena_buffer_allocator.cc, \
              $(wildcard $(TFLM)/tensorflow/lite/micro/arena_allocator/*.cc) $(wildcard $(TFLM)/tensorflow/lite/micro/memory_planner/*.cc) \
              $(wildcard $(TFLM)/tensorflow/lite/micro/tflite_bridge/*.cc))
TFLM_SRC := $(TFLM_MICRO) $(TFLM_SUB) $(TFLM)/tensorflow/lite/micro/kernels/kernel_util.cc \
            $(TFLM)/tensorflow/lite/micro/kernels/cmsis_nn/batch_matmul.cc \
            $(wildcard $(TFLM)/tensorflow/lite/core/api/*.cc) $(wildcard $(TFLM)/tensorflow/lite/kernels/internal/*.cc) \
            $(TFLM)/tensorflow/lite/core/c/common.cc $(TFLM)/tensorflow/lite/kernels/kernel_util.cc \
            $(TFLM)/tensorflow/compiler/mlir/lite/schema/schema_utils.cc $(TFLM)/tensorflow/compiler/mlir/lite/core/api/error_reporter.cc
CMSISNN_SRC := $(wildcard $(CMSISNN)/Source/*/*.c)
TFLM_INC := -I$(TFLM) -I$(TFLM)/third_party/gemmlowp -I$(TFLM)/third_party/flatbuffers/include -I$(TFLM)/third_party/ruy \
            -I$(CMSISNN) -I$(CMSISNN)/Include
TFLM_DEF := -DTF_LITE_STATIC_MEMORY -DCMSIS_NN -fno-exceptions -fno-rtti -fno-threadsafe-statics
TFLM_OBJ := $(OUT)/tflm_obj
tflm_plan: $(OUT)/tflm_plan
$(OUT)/tflm_plan: $(APP)/host/tflm_plan.cc $(APP)/dpv_resolver.h
	@mkdir -p $(TFLM_OBJ)
	cd $(TFLM_OBJ) && for s in $(CMSISNN_SRC); do $(HOSTCC) -O1 -w $(TFLM_INC) -c $$s -o nn_$$(basename $$s .c).o || exit 1; done
	cd $(TFLM_OBJ) && i=0 && for s in $(TFLM_SRC); do i=$$((i+1)); $(HOSTCXX) -std=c++17 -O1 -w $(TFLM_DEF) $(TFLM_INC) -c $$s -o tf$${i}_$$(basename $$s .cc).o || exit 1; done
	ar rcs $(TFLM_OBJ)/libtflm_host.a $(TFLM_OBJ)/*.o
	$(HOSTCXX) -std=c++17 -O1 $(TFLM_DEF) $(TFLM_INC) -I$(APP) $(APP)/host/tflm_plan.cc $(TFLM_OBJ)/libtflm_host.a -o $@
