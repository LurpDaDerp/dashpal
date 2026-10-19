set(FW_MAIN ${CMAKE_CURRENT_LIST_DIR}/../../xiao_esp32s3_sense/main)
idf_component_register(SRCS "kernel_check.cc" "ref_mp_compact.c" "ref_image_quality.c" "${FW_MAIN}/glue/mp_compact.c" "${FW_MAIN}/image_quality.c"
                       INCLUDE_DIRS "." "${FW_MAIN}" "${FW_MAIN}/glue"
                       REQUIRES esp_timer esp_partition esp_driver_usb_serial_jtag esp_mm esp-nn espressif__esp-tflite-micro)
# the crop's float coordinates in the reference's operation order (as main/CMakeLists.txt)
set_source_files_properties(ref_mp_compact.c ${FW_MAIN}/glue/mp_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra -Wno-missing-field-initializers)
