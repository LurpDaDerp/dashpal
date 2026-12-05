/* Host shim (xiao_sim): ESP-IDF's capability allocator as plain malloc, and fixed figures for the heap reports. */
#ifndef XSIM_ESP_HEAP_CAPS_H
#define XSIM_ESP_HEAP_CAPS_H
#include <stdlib.h>
#define MALLOC_CAP_SPIRAM (1u << 10)
#define MALLOC_CAP_8BIT (1u << 2)
#define MALLOC_CAP_INTERNAL (1u << 11)
static inline void *heap_caps_malloc(size_t size, unsigned caps) { (void)caps; return malloc(size); }
static inline void *heap_caps_calloc(size_t n, size_t size, unsigned caps) { (void)caps; return calloc(n, size); }
static inline void heap_caps_free(void *p) { free(p); }
static inline size_t heap_caps_get_free_size(unsigned caps) { return caps & MALLOC_CAP_SPIRAM ? 6u << 20 : 200u << 10; }
static inline size_t heap_caps_get_largest_free_block(unsigned caps) { (void)caps; return 100u << 10; }
static inline size_t heap_caps_get_minimum_free_size(unsigned caps) { (void)caps; return 150u << 10; }
static inline int heap_caps_monitor_local_minimum_free_size_start(void) { return 0; }
#endif
