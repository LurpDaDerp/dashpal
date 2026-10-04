# Driver monitoring dashcam application for the XIAO ESP32S3 Sense.
idf_component_register(SRCS "main.cpp"
                            "pipeline.cc"
                            "tflm_models.cc"
                            "camera_xiao.c"
                            "models_store.c"
                            "app_settings.c"
                            "trip_log.c"
                            "serial_io.c"
                            "alerts.c"
                            "buzzer_pattern.c"
                            "storage.c"
                            "retention.c"
                            "fs_proto.c"
                            "config_edit.c"
                            "console_fs.c"
                            "clips.c"
                            "power.c"
                            "status_log.c"
                            "stream.c"
                            "image_quality.c"
                            "glue/mp_glue.c"
                            "glue/mp_compact.c"
                            "gaze_worker.c"
                            "hil.c"
                            "hil_proto.c"
                       INCLUDE_DIRS "." "glue"
                       REQUIRES dms_core esp_timer esp_partition esp_mm
                                esp_driver_gpio esp_driver_tsens esp_driver_usb_serial_jtag json esp32-camera joltwallet__littlefs)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra -Wno-missing-field-initializers)
# TFLM's DebugLog (its own error text) is routed through ESP_LOG by tflm_models.cc
target_link_libraries(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=DebugLog")
# the compact crop reproduces dms/compact_pipeline.py bit for bit: no fused multiply-adds
set_source_files_properties(glue/mp_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
