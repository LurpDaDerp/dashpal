cmake_minimum_required(VERSION 3.16)
# Kernel check for the XIAO ESP32S3 Sense (a development tool, not shipped): the driver monitor's
# int8 kernels (../xiao_esp32s3_sense/components/esp-nn, esp_nn_dms.h) against the esp-nn kernels they
# replace, bit for bit, on random layers and on every model of the "models" partition.  Flash only the
# application image (0x10000) over the dashcam's; the partition table, models and storage stay.
set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/../xiao_esp32s3_sense/components/esp-nn)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(dms_kernel_check)
