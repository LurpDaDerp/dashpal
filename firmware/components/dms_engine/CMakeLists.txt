# DashPal 4.0 driver-monitoring engine (C twin of dms/). ESP-IDF component; also a plain CMake library for host builds.
set(DMS_ENGINE_SRCS
    src/dms_engine.c
    src/dms_engine_config.c
    src/dms_geom.c
    src/dms_calib.c
    src/dms_runtime.c
    src/dms_decision.c
    src/dms_drowsy.c
    src/dms_alerts.c
    src/dms_adapter.c)

if(ESP_PLATFORM)
    idf_component_register(SRCS ${DMS_ENGINE_SRCS} INCLUDE_DIRS include PRIV_INCLUDE_DIRS src)
    # the engine's arithmetic follows dms term by term: no fused multiply-add contraction; the once-a-second centre loops
    # run in float32 on the ESP32-S3 (no double-precision hardware; README.md gives the measured parity cost)
    target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off -O2 -Wstack-usage=8192)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DMS_ENGINE_FAST_GEOMETRY=1)
else()
    cmake_minimum_required(VERSION 3.16)
    project(dms_engine C)
    add_library(dms_engine STATIC ${DMS_ENGINE_SRCS})
    target_include_directories(dms_engine PUBLIC include PRIVATE src)
    target_compile_options(dms_engine PRIVATE -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Wstack-usage=8192)
    target_link_libraries(dms_engine PUBLIC m)
endif()
