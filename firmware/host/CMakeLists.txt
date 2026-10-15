# Host build of the portable core as a shared library for the Python parity tests
# (tests/test_c_parity.py loads it with ctypes).  Usage:
#   cmake -S firmware/host -B firmware/host/build -DCMAKE_BUILD_TYPE=Release && cmake --build firmware/host/build
cmake_minimum_required(VERSION 3.16)
project(dms_core_host C)
set(CMAKE_C_STANDARD 99)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
file(GLOB DMS_CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/*.c)
add_library(dms_core SHARED ${DMS_CORE_SOURCES})
target_include_directories(dms_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(dms_core PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(dms_core PUBLIC m)

# The firmware's pure-C MediaPipe glue (anchors, decode, NMS, ROI, crop, projection, tracking)
# as a shared library for tests/test_mcu_glue.py (ctypes against dms/mcu_pipeline.py).
add_library(mp_glue SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main/glue/mp_glue.c ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main/glue/mp_compact.c)
target_include_directories(mp_glue PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main/glue)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main/glue/mp_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_options(mp_glue PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(mp_glue PUBLIC m)

# The firmware's pure-C camera image-quality statistics, KY-012 buzzer rhythms and passive-buzzer tones for
# tests/test_fw_pure.py.
set(FW_MAIN ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main)
add_library(fw_pure SHARED ${FW_MAIN}/image_quality.c ${FW_MAIN}/buzzer_pattern.c ${FW_MAIN}/buzzer_tones.c ${FW_MAIN}/alert_sounds.c
            ${FW_MAIN}/bhv_preproc.c ${FW_MAIN}/bhv_preproc_fast.c ${FW_MAIN}/bhv_rule.c ${FW_MAIN}/button_seq.c)
target_include_directories(fw_pure PUBLIC ${FW_MAIN} ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(fw_pure PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(fw_pure PUBLIC m)

# The hardware-in-the-loop replay's host twin of the back end (compact detector decode, egaze head,
# phone-at-ear crop / rule -> front end -> dms-core -> the device's result line) plus the protocol helpers (hil_proto.c) for tools/hil_twin.py and
# tests/test_hil.py.
add_library(hil_host SHARED ${DMS_CORE_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/hil_host.c ${FW_MAIN}/hil_proto.c ${FW_MAIN}/image_quality.c
            ${FW_MAIN}/egaze.c ${FW_MAIN}/glue/mp_glue.c ${FW_MAIN}/glue/det_compact.c ${FW_MAIN}/bhv_preproc.c ${FW_MAIN}/bhv_rule.c)
target_include_directories(hil_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include ${FW_MAIN} ${FW_MAIN}/glue)
set_source_files_properties(${FW_MAIN}/egaze.c ${FW_MAIN}/glue/det_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_options(hil_host PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(hil_host PUBLIC m)

# The DashPal BLE link (docs/BLE_PROTOCOL.md): the protocol codec and the link logic, pure C99, for
# tests/test_ble_proto.py and tests/test_ble_link.py (which also build it with plain cc).
add_library(ble_host SHARED ${FW_MAIN}/ble_proto.c ${FW_MAIN}/ble_link.c)
target_include_directories(ble_host PUBLIC ${FW_MAIN})
target_compile_options(ble_host PRIVATE -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion)
target_link_libraries(ble_host PUBLIC m)
# ... and the line-protocol simulator the cross-repository test drives (docs/BLE_PROTOCOL.md section 9).
add_executable(ble_sim ${CMAKE_CURRENT_SOURCE_DIR}/ble_sim.c ${FW_MAIN}/ble_proto.c ${FW_MAIN}/ble_link.c)
target_include_directories(ble_sim PRIVATE ${FW_MAIN})
target_compile_options(ble_sim PRIVATE -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion)
target_link_libraries(ble_sim PRIVATE m)

# The trip-log writers (trip_log.c: events.jsonl, summary.json, trip.json, features.csv) over an in-memory storage
# stand-in, for tests/test_fw_trip_log.py (which also builds it with plain cc).
add_library(trip_log_host SHARED ${CMAKE_CURRENT_SOURCE_DIR}/trip_log_host.c ${FW_MAIN}/trip_log.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/dms_config_gen.c)
target_include_directories(trip_log_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim ${FW_MAIN} ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(trip_log_host PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(trip_log_host PUBLIC m)
