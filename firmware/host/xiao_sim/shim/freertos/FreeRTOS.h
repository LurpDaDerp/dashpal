/* Host shim (xiao_sim): the FreeRTOS names main.cpp uses. The engine task runs on a host thread (xiao_sim_app.c). */
#ifndef XSIM_FREERTOS_H
#define XSIM_FREERTOS_H
#include <stdint.h>
typedef uint8_t StackType_t;
typedef int BaseType_t;
typedef uint32_t TickType_t;
typedef struct { void *opaque[4]; } StaticTask_t;
typedef void *TaskHandle_t;
typedef void (*TaskFunction_t)(void *);
#define pdMS_TO_TICKS(ms) ((TickType_t)(ms))
#define pdTRUE 1
#define pdFALSE 0
#endif
