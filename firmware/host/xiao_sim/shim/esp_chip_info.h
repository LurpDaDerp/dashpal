/* Host shim (xiao_sim). */
#ifndef XSIM_ESP_CHIP_INFO_H
#define XSIM_ESP_CHIP_INFO_H
#include <string.h>
typedef struct {
    int model;
    unsigned features;
    unsigned revision;
    unsigned char cores;
} esp_chip_info_t;
static inline void esp_chip_info(esp_chip_info_t *i)
{
    memset(i, 0, sizeof *i);
    i->cores = 2;
}
#endif
