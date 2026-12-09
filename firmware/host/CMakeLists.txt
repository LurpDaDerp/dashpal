# Host builds of the XIAO firmware's portable C for the Python tests (ctypes). Usage:
#   cmake -S firmware/host -B firmware/host/build -DCMAKE_BUILD_TYPE=Release && cmake --build firmware/host/build
# dms_core is what firmware 4.0 keeps of the 3.x core: the frozen aim score (dms_aim.c) and the settings struct
# (dms_config_gen.c), for tests/test_aim.py.
cmake_minimum_required(VERSION 3.16)
project(dms_core_host C)
set(CMAKE_C_STANDARD 99)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
file(GLOB DMS_CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/*.c)
add_library(dms_core SHARED ${DMS_CORE_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/dms_core_sizes.c)
target_include_directories(dms_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(dms_core PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(dms_core PUBLIC m)

# The firmware's buzzer rhythms, passive-buzzer tones, alert-sound choice, button sequences and pairing tick for tests/test_fw_pure.py.
set(FW_MAIN ${CMAKE_CURRENT_SOURCE_DIR}/../xiao_esp32s3_sense/main)
add_library(fw_pure SHARED ${FW_MAIN}/buzzer_pattern.c ${FW_MAIN}/buzzer_tones.c ${FW_MAIN}/alert_sounds.c ${FW_MAIN}/button_seq.c ${FW_MAIN}/led_pattern.c ${FW_MAIN}/pair_tick.c)
target_include_directories(fw_pure PUBLIC ${FW_MAIN} ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(fw_pure PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(fw_pure PUBLIC m)

# The DashPal BLE link (docs/BLE_PROTOCOL.md): the protocol codec, the link logic and the aiming stream, pure C99, for
# tests/test_ble_proto.py, tests/test_ble_link.py and tests/test_ble_view.py (which also build it with plain cc).
add_library(ble_host SHARED ${FW_MAIN}/ble_proto.c ${FW_MAIN}/ble_link.c ${FW_MAIN}/ble_view.c)
target_include_directories(ble_host PUBLIC ${FW_MAIN})
target_compile_options(ble_host PRIVATE -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion)
target_link_libraries(ble_host PUBLIC m)

# The link (its cryptography over mbedTLS from the ESP-IDF tree, $IDF_PATH else ~/esp/esp-idf, with its upstream default
# configuration; ble_auth; the simulator): tests/test_ble_crypto.py, test_ble_auth.py and test_ble_sim.py build the same
# with firmware/host/build_ble.sh.  Without the tree these targets are skipped.
if(DEFINED ENV{IDF_PATH})
    set(BLE_IDF_DIR $ENV{IDF_PATH})
else()
    set(BLE_IDF_DIR $ENV{HOME}/esp/esp-idf)
endif()
set(BLE_MBEDTLS_DIR ${BLE_IDF_DIR}/components/mbedtls/mbedtls)
if(EXISTS ${BLE_MBEDTLS_DIR}/CMakeLists.txt)
    set(ENABLE_PROGRAMS OFF CACHE BOOL "" FORCE)
    set(ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(MBEDTLS_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
    set(GEN_FILES OFF CACHE BOOL "" FORCE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    add_subdirectory(${BLE_MBEDTLS_DIR} ${CMAKE_CURRENT_BINARY_DIR}/mbedtls_cmake EXCLUDE_FROM_ALL)
    # mbedTLS headers as system headers: our -Werror -Wconversion apply to our files only
    set_target_properties(mbedcrypto PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${BLE_MBEDTLS_DIR}/include)
    set(BLE_STRICT -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion)
    add_library(ble_crypto SHARED ${FW_MAIN}/ble_crypto_mbedtls.c)
    target_include_directories(ble_crypto PUBLIC ${FW_MAIN})
    target_compile_options(ble_crypto PRIVATE ${BLE_STRICT})
    target_link_libraries(ble_crypto PRIVATE mbedcrypto)
    # the link core (codec, link logic, authentication, cryptography) for tests/test_ble_auth.py ...
    set(BLE_AUTH_SOURCES ${FW_MAIN}/ble_proto.c ${FW_MAIN}/ble_link.c ${FW_MAIN}/ble_view.c ${FW_MAIN}/ble_auth.c ${FW_MAIN}/ble_selftest.c ${FW_MAIN}/ble_crypto_mbedtls.c)
    add_library(ble_auth SHARED ${BLE_AUTH_SOURCES})
    target_include_directories(ble_auth PUBLIC ${FW_MAIN})
    target_compile_options(ble_auth PRIVATE ${BLE_STRICT})
    target_link_libraries(ble_auth PRIVATE mbedcrypto m)
    # ... and the line-protocol simulator the cross-repository test drives (docs/BLE_PROTOCOL.md section 9)
    add_executable(ble_sim ${CMAKE_CURRENT_SOURCE_DIR}/ble_sim.c ${BLE_AUTH_SOURCES})
    target_include_directories(ble_sim PRIVATE ${FW_MAIN})
    target_compile_options(ble_sim PRIVATE ${BLE_STRICT})
    target_link_libraries(ble_sim PRIVATE mbedcrypto m)
else()
    message(STATUS "no mbedTLS tree at ${BLE_MBEDTLS_DIR}: the Bluetooth cryptography targets are skipped (set IDF_PATH)")
endif()

# The trip-log writers (trip_log.c: events.jsonl, summary.json, trip.json) over an in-memory storage stand-in: a build check
# of the same files the XIAO simulation (firmware/host/xiao_sim, tests/test_xiao_sim.py) links.
add_library(trip_log_host SHARED ${CMAKE_CURRENT_SOURCE_DIR}/trip_log_host.c ${FW_MAIN}/trip_log.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/dms_config_gen.c)
target_include_directories(trip_log_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim ${FW_MAIN} ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(trip_log_host PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(trip_log_host PUBLIC m)

# DashPal 4.0: the XIAO's WE2 link layer (we2_link, link_clock, view_relay) with the dp_link codec; tests/test_xiao_link.py
# builds and runs the same harness on its own (with the sanitizers when available)
add_executable(xiao_link_test ${CMAKE_CURRENT_SOURCE_DIR}/xiao_link_test.c ${FW_MAIN}/we2_link.c ${FW_MAIN}/link_clock.c
               ${FW_MAIN}/view_relay.c ${FW_MAIN}/ble_view.c ${CMAKE_CURRENT_SOURCE_DIR}/../common/dp_link/dp_link.c
               ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/dms_aim.c ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/src/dms_config_gen.c)
target_include_directories(xiao_link_test PRIVATE ${FW_MAIN} ${CMAKE_CURRENT_SOURCE_DIR}/../common/dp_link ${CMAKE_CURRENT_SOURCE_DIR}/../components/dms_core/include)
target_compile_options(xiao_link_test PRIVATE -O2 -Wall -Wextra -Werror -Wshadow)
target_link_libraries(xiao_link_test PRIVATE m)
