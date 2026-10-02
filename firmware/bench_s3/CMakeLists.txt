cmake_minimum_required(VERSION 3.16)
# On-chip timing of candidate models for the XIAO ESP32S3 Sense (a development tool, not shipped):
# reads every .tflite in the "models" partition (tools/build_models_partition.py --out ...), runs it
# in TFLM + ESP-NN with the arena in PSRAM and, when it fits, in internal RAM, single and dual core,
# and prints one JSON line per operator and per run.  See README.md.
if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/../components)
    set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/../components)
endif()
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(dms_bench_s3)
