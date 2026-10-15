/* Host shim of ESP-IDF's capability allocator for the firmware's pure-C modules (trip_log_host.c): plain malloc. */
#ifndef HOST_SHIM_ESP_HEAP_CAPS_H
#define HOST_SHIM_ESP_HEAP_CAPS_H
#include <stdlib.h>
#define MALLOC_CAP_SPIRAM (1u << 10)
#define MALLOC_CAP_8BIT (1u << 2)
static inline void *heap_caps_malloc(size_t size, unsigned caps) { (void)caps; return malloc(size); }
static inline void heap_caps_free(void *p) { free(p); }
#endif
