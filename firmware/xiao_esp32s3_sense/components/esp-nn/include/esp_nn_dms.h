/*
 * DMS patch: the driver monitor's faster int8 kernels for ESP32-S3 (src/convolution/esp_nn_dms_*).
 *
 * They replace esp-nn's kernels for the layer shapes the dashcam's models use and give the same output
 * bytes: every result is the same integer accumulator requantized with the same rounding
 * (firmware/kernel_check checks them against the kernels they replace, bit for bit).  A layer they
 * do not cover runs on esp-nn's own kernel as before.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1: the DMS kernels where they apply (the default); 0: esp-nn's own kernels only (the comparison in
 * firmware/kernel_check). */
extern volatile int esp_nn_dms_mode;

/* 1: the scratch-size queries also reserve what esp-nn's own kernels need (kernel_check runs both on one
 * interpreter); 0 (the default): the DMS kernels' alone for the layers they cover */
extern volatile int esp_nn_dms_reserve_old;

/* layers run by a DMS kernel since boot: [0] pointwise convolution, [1] depthwise convolution */
extern volatile uint32_t esp_nn_dms_hits[2];

#ifdef __cplusplus
}
#endif
