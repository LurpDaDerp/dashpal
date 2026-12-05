cmake_minimum_required(VERSION 3.16)
# DashPal 4.0 firmware for the Seeed XIAO ESP32-S3 (ESP-IDF v5.5). The vision runs on the Grove Vision AI V2.
# Components: firmware/components (dms_core: dms_aim and the shared event / config tables; dms_engine: the
# driver-monitoring engine, the C twin of dms/) and the WE2-XIAO link codec firmware/common/dp_link.
set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/../components ${CMAKE_CURRENT_LIST_DIR}/../common/dp_link)
# only main and what it requires: a component in progress elsewhere in firmware/components never breaks this build
set(COMPONENTS main)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(dms_xiao_esp32s3_sense)
