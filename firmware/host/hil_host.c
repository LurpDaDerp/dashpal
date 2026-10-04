/* Host twin of the firmware's back end for the hardware-in-the-loop replay (tools/hil_twin.py):
 * the same C as the board runs after the landmarks - the compact gaze network (gazec, inputs from
 * gaze_inputs.c, exactly gaze_worker_compute), the front end, dms-core - and the same result line
 * (hil_proto.c hil_format_result), so a host run and a device run of the same frames compare line by
 * line.  The landmarks come from the Python twin of the compact pipeline (LiteRT int8 models,
 * dms/compact_pipeline.py crops); the face-box image-quality statistics from image_quality.c.
 *
 * Mirrors main.cpp finish_frame (firmware 3.0): context with unknown speed / yaw rate / time,
 * brightness / sharpness only with a face, dms_frontend_process(..., run_gaze 0, the network's gaze
 * as the override), dms_core_step, dms_frontend_set_openness. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dms_core.h"
#include "dms_frontend.h"
#include "gaze_inputs.h"
#include "gazec.h"
#include "hil_proto.h"
#include "image_quality.h"

typedef struct {
    gazec_t net;
    void *blob, *ws;
    int have_net;
    dms_config_t cfg;
    dms_core_t *core;
    dms_frontend_t *fe;
    dms_input_t in, ctx;
    dms_output_t out;
    gaze_inputs_t gi;
    int width, height;
    char line[HIL_RESULT_MAX];
} hil_host_t;

size_t hil_host_sizeof(void) { return sizeof(hil_host_t); }

static void *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = NULL;
    if (n > 0 && posix_memalign(&buf, 16, (size_t)n) == 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *len = buf ? (size_t)n : 0;
    return buf;
}

/* weights: gazec_weights.bin; focal_scale: the device's front_end.focal_scale; keys / values: extra
 * dms_config_set overrides (the device's config.json).  0, or a negative step number. */
int hil_host_init(hil_host_t *h, const char *weights, int width, int height, double focal_scale, const char *const *keys, const double *values,
                  int n_keys)
{
    memset(h, 0, sizeof *h);
    h->width = width;
    h->height = height;
    size_t len = 0;
    h->blob = read_file(weights, &len);
    if (!h->blob) return -1;
    size_t ws = gazec_workspace_bytes(h->blob, len);
    if (!ws || posix_memalign(&h->ws, 16, ws) != 0) return -2;
    if (gazec_init(&h->net, h->blob, len, h->ws, ws) != GAZEC_OK) return -3;
    h->have_net = 1;
    dms_config_defaults(&h->cfg);
    h->cfg.front_end.focal_scale = focal_scale;
    for (int i = 0; i < n_keys; ++i)
        if (dms_config_set(&h->cfg, keys[i], values[i]) != 0) return -10 - i;
    h->core = malloc(dms_core_sizeof());
    h->fe = malloc(dms_frontend_sizeof());
    if (!h->core || !h->fe) return -4;
    if (dms_core_init(h->core, &h->cfg) != 0) return -5;
    if (dms_frontend_init(h->fe, NULL, &h->cfg, h->net.stats_mean) != 0) return -6;
    return 0;
}

void hil_host_reset(hil_host_t *h)
{
    dms_core_reset(h->core);
    dms_frontend_reset(h->fe);
}

void hil_host_free(hil_host_t *h)
{
    free(h->blob);
    free(h->ws);
    free(h->core);
    free(h->fe);
    memset(h, 0, sizeof *h);
}

/* The face box main.cpp's image-quality statistics use (the 468 mesh points' bounding box in pixels). */
static void face_box(const float *lm, int w, int hgt, int *x0, int *y0, int *x1, int *y1)
{
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (int i = 0; i < 468; ++i) {
        float x = lm[i * 3], y = lm[i * 3 + 1];
        minx = x < minx ? x : minx;
        maxx = x > maxx ? x : maxx;
        miny = y < miny ? y : miny;
        maxy = y > maxy ? y : maxy;
    }
    *x0 = (int)(minx * w);
    *x1 = (int)(maxx * w);
    *y0 = (int)(miny * hgt);
    *y1 = (int)(maxy * hgt);
}

/* main.cpp's image-quality call: the face box sampled every 2nd pixel, the whole frame every 8th. */
void hil_host_image_quality(const uint16_t *frame_be, int w, int hgt, const float *landmarks, float *luma, float *sharp)
{
    int x0 = 0, y0 = 0, x1 = w - 1, y1 = hgt - 1;
    if (landmarks) face_box(landmarks, w, hgt, &x0, &y0, &x1, &y1);
    iq_luma_stats_rgb565(frame_be, w, hgt, x0, y0, x1, y1, landmarks ? 2 : 8, luma, sharp);
}

/* One frame of the back end.  landmarks: 478 x 3 normalized (NULL / face 0 = no face); want_gaze:
 * gaze_every_n selects this frame.  Returns the result line (static in h), or NULL. */
const char *hil_host_step(hil_host_t *h, unsigned seq, double t, int face, int tracked, int ran_detector, float presence, const float *landmarks,
                          float luma, float sharp, int want_gaze, int send_landmarks, float ms_rx, float ms_dec)
{
    float gaze[3] = {0};
    int gaze_ran = 0;
    if (face && want_gaze && landmarks) {   /* gaze_worker_compute */
        float med[4], ctx7[7];
        dms_frontend_stat_median(h->fe, med);
        if (gaze_inputs_compute(landmarks, h->width, h->height, (float)h->cfg.front_end.focal_scale, &h->gi) == 0) {
            gaze_inputs_full_context(&h->gi, med, ctx7);
            gaze_ran = gazec_run(&h->net, h->gi.cloud, ctx7, h->gi.validity, gaze, NULL) == GAZEC_OK;
        }
    }
    memset(&h->ctx, 0, sizeof h->ctx);
    h->ctx.speed_kmh = NAN;
    h->ctx.yaw_rate_dps = NAN;
    h->ctx.local_min = NAN;
    h->ctx.brightness = face ? (double)luma : NAN;
    h->ctx.sharpness = face ? (double)sharp : NAN;
    dms_frontend_process(h->fe, t, face ? landmarks : NULL, h->width, h->height, presence, 0, gaze_ran ? gaze : NULL, &h->ctx, &h->in);
    dms_core_step(h->core, &h->in, &h->out);
    dms_frontend_set_openness(h->fe, h->out.openness);

    hil_result_t r;
    memset(&r, 0, sizeof r);
    r.seq = seq;
    r.t = t;
    r.face = face;
    r.tracked = tracked;
    r.ran_detector = ran_detector;
    r.presence = presence;
    r.landmarks = face ? landmarks : NULL;
    r.send_landmarks = send_landmarks;
    r.width = h->width;
    r.height = h->height;
    r.gaze_ran = gaze_ran;
    r.gaze = gaze_ran ? gaze : NULL;
    r.luma = luma;
    r.sharp = sharp;
    r.out = &h->out;
    r.cfg = &h->cfg;
    r.ms_rx = ms_rx;
    r.ms_dec = ms_dec;
    return hil_format_result(h->line, sizeof h->line, &r) ? h->line : NULL;
}
