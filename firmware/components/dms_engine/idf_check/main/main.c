/* Build check and on-target timing probe of the dms_engine component (XIAO ESP32-S3). It allocates the engine state once in
 * PSRAM, feeds a synthetic 15 fps driver, recalibrates once, and prints the mean and worst step time and the least free stack
 * of this task (16 KB main task; tools/dms_engine_stack.py gives the compiler's worst chain, 6.4 KB). Not run yet: the device is
 * not assembled. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dms_engine.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

void app_main(void)
{
    dms_engine_t *e = heap_caps_malloc(dms_engine_size(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!e || dms_engine_init(e, &dms_config_default) != DMS_OK) {
        printf("dms_engine: init failed\n");
        return;
    }
    dms_ctx_t ctx = {NAN, NAN, 0, 0, 1};
    static dms_out_t out;
    dms_frame_t f;
    int64_t worst = 0, sum = 0;
    const int n = 15 * 300;
    for (int k = 0; k < n; k++) {
        memset(&f, 0, sizeof f);
        f.t = 1.0 + k / 15.0;
        f.flags = DMS_F_FACE | DMS_F_GAZE | DMS_F_GAZE_RAN | DMS_F_HEAD_R | DMS_F_EYE_OK_R | DMS_F_EYE_OK_L | DMS_F_LID | DMS_F_R_DROWSY;
        float gx = 0.1f + 0.01f * (float)((k * 7919) % 13 - 6) / 6.0f, gy = 0.08f, gz = -1.0f;
        float gn = sqrtf(gx * gx + gy * gy + gz * gz);
        f.gaze[0] = gx / gn;
        f.gaze[1] = gy / gn;
        f.gaze[2] = gz / gn;
        f.ray[2] = 1.0f;
        f.head_R[0] = f.head_R[4] = f.head_R[8] = 1.0f;
        f.lid[0] = f.lid[1] = f.r_drowsy = 0.3f;
        f.iod_px = 80;
        f.lm_box[0] = 0.35f;
        f.lm_box[1] = 0.25f;
        f.lm_box[2] = 0.65f;
        f.lm_box[3] = 0.75f;
        f.img_w = 640;
        f.img_h = 480;
        int64_t t0 = esp_timer_get_time();
        dms_engine_step(e, &f, &ctx, &out);
        int64_t dt = esp_timer_get_time() - t0;
        sum += dt;
        if (dt > worst) worst = dt;
    }
    dms_engine_recalibrate(e, f.t + 0.01);
    printf("dms_engine: %d steps, mean %lld us, worst %lld us, state %u bytes, least free stack %u bytes\n", n,
           (long long)(sum / n), (long long)worst, (unsigned)dms_engine_size(), (unsigned)uxTaskGetStackHighWaterMark(NULL));
}
