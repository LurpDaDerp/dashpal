/* Host shim (xiao_sim): a deterministic stand-in for the hardware random number generator. */
#ifndef XSIM_ESP_RANDOM_H
#define XSIM_ESP_RANDOM_H
#include <stddef.h>
#include <stdint.h>
static inline void esp_fill_random(void *buf, size_t n)
{
    static uint32_t x = 0x2545F491u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        ((uint8_t *)buf)[i] = (uint8_t)x;
    }
}
static inline uint32_t esp_random(void)
{
    uint32_t v;
    esp_fill_random(&v, sizeof v);
    return v;
}
#endif
