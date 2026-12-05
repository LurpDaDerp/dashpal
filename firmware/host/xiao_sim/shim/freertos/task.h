/* Host shim (xiao_sim). */
#ifndef XSIM_FREERTOS_TASK_H
#define XSIM_FREERTOS_TASK_H
#include "freertos/FreeRTOS.h"
#ifdef __cplusplus
extern "C" {
#endif
TaskHandle_t xTaskCreateStaticPinnedToCore(TaskFunction_t fn, const char *name, uint32_t stack_bytes, void *arg, unsigned prio,
                                           StackType_t *stack, StaticTask_t *tcb, int core);
void vTaskDelay(TickType_t ticks);
#ifdef __cplusplus
}
#endif
#endif
