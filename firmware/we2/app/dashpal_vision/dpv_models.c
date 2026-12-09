/* See dpv_models.h. */
#if ((defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)) && defined(__arm__)
#pragma GCC optimize("Os")   /* console and camera twins only: ITCM room (dpv_main.c, top) */
#endif
#include "dpv_models.h"

#include <string.h>

#include "dpv_core.h"
#include "dpv_tflm.h"

uint32_t dpv_models_bringup(const dpv_models_ops_t *ops, const uint8_t (*want)[32], int n, int first_gaze, uint8_t (*out8)[8],
                            uint8_t *loaded)
{
    uint32_t err = 0;
    int i;
    for (i = 0; i < n; ++i) {
        const int front = i < first_gaze;
        uint8_t h[32];
        int rc;
        memset(out8[i], 0, 8);
        loaded[i] = 0;
        if (ops->hash(ops->user, i, h) == 0) {
            memcpy(out8[i], h, 8);
            if (memcmp(h, want[i], 32) != 0) {   /* never handed to TFLM */
                err |= DPV_ERR_MODEL_HASH;
                if (front) err |= DPV_ERR_MODEL;
                continue;
            }
        }
        rc = ops->load(ops->user, i);
        if (rc == DPV_TFLM_OK) loaded[i] = 1;
        else if (front) err |= rc == DPV_TFLM_ALLOC ? DPV_ERR_ARENA : DPV_ERR_MODEL;
    }
    return err;
}

uint32_t dpv_models_over_limit_err(int which, int first_gaze) { return which < first_gaze ? DPV_ERR_ARENA : 0u; }
