/* bhv_preprocess (esp-behavior bhv_preproc.c) bit for bit, ~2x faster on the ESP32-S3 (12.9 vs 25.9 ms
 * on the bench frame): two 256-entry gray tables instead of the per-sample arithmetic, no per-sample
 * bounds test when the crop lies inside the frame (otherwise the reference runs).  Pure C99;
 * tests/test_fw_pure.py checks it against bhv_preprocess. */
#ifndef BHV_PREPROC_FAST_H
#define BHV_PREPROC_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int behavior_preprocess(const uint8_t *frame, int width, int height, float cx, float cy, float side, int8_t *out);

#ifdef __cplusplus
}
#endif
#endif
