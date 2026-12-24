#define _POSIX_C_SOURCE 199309L
/* Host timing probe: a synthetic 15 fps driver through the engine; prints the mean and worst step time, and the time of the
 * once-a-second centre update steps. Host proxy only: device numbers are estimates (README.md). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dms_engine.h"
#include "dms_internal.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv)
{
    double minutes = argc > 1 ? atof(argv[1]) : 10.0;
    dms_engine_t *e = (dms_engine_t *)malloc(dms_engine_size());
    if (dms_engine_init(e, &dms_config_default) != DMS_OK) return 1;
    dms_ctx_t ctx = {NAN, NAN, 0, 0, 1};
    dms_out_t out;
    dms_frame_t f;
    unsigned seed = 1;
    double worst = 0, sum = 0;
    long n = (long)(minutes * 60 * 15);
    for (long k = 0; k < n; k++) {
        memset(&f, 0, sizeof f);
        f.t = 1.0 + k / 15.0;
        f.flags = DMS_F_FACE | DMS_F_GAZE | DMS_F_GAZE_RAN | DMS_F_HEAD_R | DMS_F_EYE_OK_R | DMS_F_EYE_OK_L | DMS_F_LID | DMS_F_R_DROWSY;
        seed = seed * 1103515245u + 12345u;
        double nx = ((seed >> 8) % 1000) / 1000.0 - 0.5;
        seed = seed * 1103515245u + 12345u;
        double ny = ((seed >> 8) % 1000) / 1000.0 - 0.5;
        double glance = fmod(f.t, 20.0) > 17.0 ? 0.5 : 0.0;
        double gx = 0.1 + 0.02 * nx + glance, gy = 0.08 + 0.02 * ny, gz = -1.0;
        double gn = sqrt(gx * gx + gy * gy + gz * gz);
        f.gaze[0] = (float)(gx / gn);
        f.gaze[1] = (float)(gy / gn);
        f.gaze[2] = (float)(gz / gn);
        f.ray[0] = 0.1f;
        f.ray[1] = 0.05f;
        f.ray[2] = 0.99373f;
        float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        memcpy(f.head_R, R, sizeof R);
        f.lid[0] = f.lid[1] = f.r_drowsy = fmod(f.t, 4.0) < 0.2 ? 0.08f : 0.30f;
        f.iod_px = 80;
        f.head_ypr_deg[0] = f.head_ypr_deg[1] = f.head_ypr_deg[2] = 0;
        f.lm_box[0] = 0.35f;
        f.lm_box[1] = 0.25f;
        f.lm_box[2] = 0.65f;
        f.lm_box[3] = 0.75f;
        f.mar = 0.2f;
        f.img_w = 640;
        f.img_h = 480;
        double t0 = now_s();
        dms_engine_step(e, &f, &ctx, &out);
        double dt = now_s() - t0;
        sum += dt;
        if (dt > worst) worst = dt;
    }
    printf("frames %ld, mean step %.1f us, worst step %.1f us, engine state %zu bytes, overflows %u\n", n, 1e6 * sum / n, 1e6 * worst,
           dms_engine_size(), dms_engine_overflows(e));
    free(e);
    return 0;
}
