/* host stand-in: the task watchdog does nothing in the simulator */
#ifndef ESP_TASK_WDT_H
#define ESP_TASK_WDT_H
#ifdef __cplusplus
extern "C" {
#endif
static inline int esp_task_wdt_add(void *task) { (void)task; return 0; }
static inline int esp_task_wdt_reset(void) { return 0; }
#ifdef __cplusplus
}
#endif
#endif
