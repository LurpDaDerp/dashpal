# Build check of the dms_engine component for the XIAO ESP32-S3 (not flashed: the device is not assembled).
#   . ~/esp/esp-idf/export.sh && idf.py -B build set-target esp32s3 build
cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/..")
set(COMPONENTS main esp_psram)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(dms_engine_idf_check)
