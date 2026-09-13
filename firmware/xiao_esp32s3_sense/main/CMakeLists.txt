# Driver monitoring application for the XIAO ESP32S3 Sense.
set(DMS_MONITOR_SRC "${CMAKE_CURRENT_LIST_DIR}/../../components/dms_core/src/dms_monitor.c")
set(app_srcs
    "main.cpp"
    "pipeline.cc"
    "tflm_models.cc"
    "camera_xiao.c"
    "models_store.c"
    "alerts.c"
    "serial_io.c"
    "glue/mp_glue.c")
option(DMS_RULES_STUB "Build with a stub rule engine (zeroed monitor output)" OFF)
if(DMS_RULES_STUB OR NOT EXISTS "${DMS_MONITOR_SRC}")
    message(WARNING "dms_monitor.c not found or stub forced: building with the rule-engine STUB")
    list(APPEND app_srcs "dms_monitor_stub.c")
    set(app_defs DMS_RULES_STUB=1)
endif()
idf_component_register(SRCS ${app_srcs}
                       INCLUDE_DIRS "." "glue"
                       REQUIRES dms_core esp_timer esp_partition driver)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra -Wno-missing-field-initializers)
target_compile_definitions(${COMPONENT_LIB} PRIVATE GAZENET_TOKEN_BLOCK=8 ${app_defs})
