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
