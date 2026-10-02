idf_component_register(SRCS "bench_main.cc"
                       INCLUDE_DIRS "."
                       REQUIRES esp_timer esp_partition esp_driver_usb_serial_jtag dms_core espressif__esp-nn espressif__esp-tflite-micro)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra -Wno-missing-field-initializers)
