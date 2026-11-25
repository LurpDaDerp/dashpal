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
                            "buzzer_tones.c"
                            "alert_sounds.c"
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
                            "camcheck.c"
                            "glue/mp_glue.c"
                            "glue/mp_compact.c"
                            "glue/det_compact.c"
                            "gaze_worker.c"
                            "egaze.c"
                            "hil.c"
                            "hil_proto.c"
                            "behavior.c"
                            "bhv_preproc.c"
                            "bhv_preproc_fast.c"
                            "bhv_rule.c"
                            "button_seq.c"
                            "ble_proto.c"
                            "ble_link.c"
                            "ble_view.c"
                            "view_jpeg.c"
                            "ble_auth.c"
                            "ble_crypto_mbedtls.c"
                            "ble_selftest.c"
                            "ble_gatt.c"
                            "aim_flag.c"
                       INCLUDE_DIRS "." "glue"
                       REQUIRES dms_core esp_timer esp_partition esp_mm
                                esp_driver_gpio esp_driver_ledc esp_driver_tsens esp_driver_usb_serial_jtag json esp32-camera joltwallet__littlefs
                                bt nvs_flash bootloader_support esp_hw_support mbedtls)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra -Wno-missing-field-initializers)
# bench debug only (idf.py -B build_soundcycle -DDASHPAL_SOUND_CYCLE=1 build): the firmware does nothing
# but play every buzzer sound in turn, forever
if(DASHPAL_SOUND_CYCLE)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DASHPAL_SOUND_CYCLE=1)
endif()
# TFLM's DebugLog (its own error text) is routed through ESP_LOG by tflm_models.cc
target_link_libraries(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=DebugLog")
# the compact crop reproduces dms/compact_pipeline.py bit for bit: no fused multiply-adds
set_source_files_properties(glue/mp_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# the gaze model's head / geometry (egaze.c, from the esp-gaze repository): the same float operations
# as its host build and Python twin
set_source_files_properties(egaze.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# the compact detector's decode (esp-eyestate repository): bit-parity with its Python twin
set_source_files_properties(glue/det_compact.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
