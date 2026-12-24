/* Model bring-up order and error bits (pure C, host-tested; dpv_main.c supplies the hash and load callbacks).
 *
 * Each model is hashed (SHA-256 of its flash image) BEFORE TFLM sees it: a corrupted or half-flashed flatbuffer is never
 * parsed, allocated or run. HEALTH bits (dpv_core.h, docs/LINK_PROTOCOL.md section 5):
 *   hash mismatch        bit 6 (the reason) and, for the detector or the landmark model, bit 5 (the XIAO's camera-error
 *                        mask): the model is not loaded; for a gaze graph the gaze stage is off (bit 13, dpv_core.c)
 *   load: arena too small / over its limit   bit 7 for the detector or the landmark model only
 *   load: any other failure                  bit 5 for the detector or the landmark model only
 * A gaze graph that fails only turns the gaze stage off (bit 13): the front end keeps sending head-only FRAMEs, which is
 * not a broken camera path. */
#ifndef DPV_MODELS_H
#define DPV_MODELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int (*hash)(void *user, int which, uint8_t out[32]);   /* 0 hashed; -1 not hashable (size unknown): load unchecked */
    int (*load)(void *user, int which);                     /* DPV_TFLM_OK, DPV_TFLM_ALLOC or another DPV_TFLM_* failure */
    void *user;
} dpv_models_ops_t;

/* Models 0 .. n-1, gaze graphs from first_gaze on. want[i]: the build's SHA-256. out8[i]: the first 8 bytes of the hash
 * (zeros when not hashed), loaded[i]: 1 when the model loaded. Returns the HEALTH error bits. */
uint32_t dpv_models_bringup(const dpv_models_ops_t *ops, const uint8_t (*want)[32], int n, int first_gaze, uint8_t (*out8)[8],
                            uint8_t *loaded);
/* The same rule for a model that loaded but uses more arena than it may share (dpv_main.c): bit 7 for the detector or the
 * landmark model, nothing for a gaze graph (the caller turns the gaze stage off). */
uint32_t dpv_models_over_limit_err(int which, int first_gaze);

#ifdef __cplusplus
}
#endif
#endif
