# Host (x86) build of TensorFlow Lite Micro from the fetched espressif/esp-tflite-micro
# component with the REFERENCE kernels, plus tflm_check: loads a .tflite with the firmware's
# exact op resolver, allocates it, reports arena_used_bytes (identical planner and alignment to
# the device) and runs raw int8 inputs to compare against LiteRT (tools/tflm_host_check.py).
cmake_minimum_required(VERSION 3.16)
project(tflm_host CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(TFLM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/managed_components/espressif__esp-tflite-micro)
set(TFL ${TFLM_ROOT}/tensorflow/lite)
file(GLOB TFLM_MICRO ${TFL}/micro/*.cc)
list(FILTER TFLM_MICRO EXCLUDE REGEX ".*(_test|test_helpers|mock_micro_graph|fake_micro_context|hexdump)\\.cc$")
file(GLOB TFLM_KERNELS ${TFL}/micro/kernels/*.cc)
list(FILTER TFLM_KERNELS EXCLUDE REGEX ".*(_test|test)\\.cc$")
file(GLOB TFLM_ARENA ${TFL}/micro/arena_allocator/*.cc ${TFL}/micro/memory_planner/*.cc ${TFL}/micro/tflite_bridge/*.cc)
list(FILTER TFLM_ARENA EXCLUDE REGEX ".*_test\\.cc$")
file(GLOB TFLM_CORE ${TFL}/core/api/*.cc ${TFL}/core/c/*.cc ${TFL}/kernels/kernel_util.cc ${TFL}/kernels/internal/*.cc
     ${TFL}/kernels/internal/reference/*.cc ${TFL}/schema/*.cc)
list(FILTER TFLM_CORE EXCLUDE REGEX ".*_test\\.cc$")
file(GLOB TFL_ARRAY ${TFL}/array.cc ${TFLM_ROOT}/tensorflow/compiler/mlir/lite/core/api/error_reporter.cc ${TFLM_ROOT}/tensorflow/compiler/mlir/lite/schema/schema_utils.cc)
add_library(tflm STATIC ${TFLM_MICRO} ${TFLM_KERNELS} ${TFLM_ARENA} ${TFLM_CORE} ${TFL_ARRAY})
target_include_directories(tflm PUBLIC ${TFLM_ROOT} ${TFLM_ROOT}/third_party/flatbuffers/include ${TFLM_ROOT}/third_party/gemmlowp
                           ${TFLM_ROOT}/third_party/ruy ${TFLM_ROOT}/third_party/kissfft)
target_compile_definitions(tflm PUBLIC TF_LITE_STATIC_MEMORY TF_LITE_DISABLE_X86_NEON)
target_compile_options(tflm PRIVATE -O2 -w -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-unwind-tables -fno-asynchronous-unwind-tables)
target_compile_options(tflm PUBLIC -fno-exceptions -fno-rtti)
add_executable(tflm_check tflm_check.cc)
target_link_libraries(tflm_check tflm)
target_compile_options(tflm_check PRIVATE -O2 -Wall)
