/* Host twin of the firmware's back end for the hardware-in-the-loop replay (tools/hil_twin.py):
 * the same C as the board runs around the models - the compact detector's decode / NMS / ROI
 * (det_compact.c, mp_glue.c: pipeline.cc run_detector), the egaze head on the gaze CNN's int8
 * embeddings (egaze.c: gaze_worker_compute), the phone-at-ear model's crop, schedule and k-of-n rule
 * (bhv_preproc.c, bhv_rule.c: behavior.c), the front end, dms-core - and the same result line
 * (hil_proto.c hil_format_result), so a host run and a device run of the same frames compare line by
 * line.  The int8 models themselves run in Python (LiteRT); the landmarks and eye crops come from the
 * Python twin of the compact pipeline (dms/compact_pipeline.py crops, bit-identical to mp_compact.c).
 *
 * Mirrors main.cpp (firmware 3.1+): backend_task (image quality, behavior_frame) and finish_frame
 * (context with unknown speed / yaw rate / time, brightness / sharpness only with a face,
 * dms_frontend_process(..., run_gaze 0, the network's gaze as the override, the front end without a
 * training mean), phone_handheld and the eye model's P(closed) set after it, dms_core_step,
 * dms_frontend_set_openness, the behaviour rule reset on DRIVER_CHANGE / CAMERA_BUMP). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bhv_config.h"
#include "bhv_preproc.h"
#include "bhv_rule.h"
#include "det_compact.h"
#include "dms_core.h"
#include "dms_frontend.h"
#include "egaze.h"
#include "hil_proto.h"
#include "image_quality.h"
#include "mp_glue.h"

typedef struct {
    egaze_head_t head;
    void *blob;
    dms_config_t cfg;
    dms_core_t *core;
    dms_frontend_t *fe;
    dms_input_t in, ctx;
    dms_output_t out;
    int width, height;
    /* behavior.c */
    int bhv_active;
    bhv_rule_t rule;
    bhv_rule_cfg_t rule_cfg;
    int bhv_started;
    double bhv_last_t;
    int bhv_ran, bhv_margin, bhv_fired;   /* this frame */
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

static void bhv_reset(hil_host_t *h)
{
    bhv_rule_reset(&h->rule);
    h->bhv_started = 0;
    h->bhv_last_t = 0.0;
}

/* egaze_head: egaze_head.bin; focal_scale: the device's front_end.focal_scale; keys / values: extra
 * dms_config_set overrides (the device's config.json); behavior_margin_q: device.behavior_margin_q,
 * 0 = no behaviour model (phone_handheld NaN, as device.behavior 0).  0, or a negative step number. */
int hil_host_init(hil_host_t *h, const char *egaze_head, int width, int height, double focal_scale, const char *const *keys,
                  const double *values, int n_keys, int behavior_margin_q)
{
    memset(h, 0, sizeof *h);
    h->width = width;
    h->height = height;
    size_t len = 0;
    h->blob = read_file(egaze_head, &len);
    if (!h->blob) return -1;
    if (egaze_head_init(&h->head, h->blob, len) != EGAZE_OK) return -2;
    dms_config_defaults(&h->cfg);
    h->cfg.front_end.focal_scale = focal_scale;
    for (int i = 0; i < n_keys; ++i)
        if (dms_config_set(&h->cfg, keys[i], values[i]) != 0) return -10 - i;
    h->core = malloc(dms_core_sizeof());
    h->fe = malloc(dms_frontend_sizeof());
    if (!h->core || !h->fe) return -4;
    if (dms_core_init(h->core, &h->cfg) != 0) return -5;
    if (dms_frontend_init(h->fe, NULL, &h->cfg, NULL) != 0) return -6;   /* gaze_worker_training_mean() is NULL on the device */
    h->bhv_active = behavior_margin_q > 0;
    h->rule_cfg.n = BHV_RULE_N;
    h->rule_cfg.k = BHV_RULE_K;
    h->rule_cfg.margin_q = behavior_margin_q;
    h->rule_cfg.max_gap_s = BHV_RULE_MAX_GAP_S;
    h->rule_cfg.cooldown_s = BHV_RULE_COOLDOWN_S;
    bhv_reset(h);
    mp_glue_init();
    return 0;
}

int hil_host_egaze_info(const hil_host_t *h, int *n_emb, float *scale, int *zero_point)
{
    *n_emb = h->head.n_emb;
    *scale = h->head.emb_scale;
    *zero_point = h->head.emb_zero_point;
    return 0;
}

void hil_host_reset(hil_host_t *h)
{
    dms_core_reset(h->core);
    dms_frontend_reset(h->fe);
    bhv_reset(h);
}

void hil_host_free(hil_host_t *h)
{
    free(h->blob);
    free(h->core);
    free(h->fe);
    memset(h, 0, sizeof *h);
}

/* pipeline.cc run_detector after the invoke: the compact detector's four int8 outputs (+ scale /
 * zero point each) and its .norm (mean[16], std[16]) -> the face to acquire's ROI (cx, cy, w, h, rotation in
 * frame pixels; mp_detection_to_roi), picked by mp_pick_face against ref (valid, cx, cy, w, t: where the
 * pipeline last tracked the face it kept) at frame time t with the rule's numbers; *keep 0 = only another
 * face (report it, do not track it).  1 = a face, 0 = none. */
int hil_host_detect(const int8_t *cls8, float s0, int z0, const int8_t *reg8, float s1, int z1, const int8_t *cls16, float s2, int z2,
                    const int8_t *reg16, float s3, int z3, const float *norm, int width, int height, const double ref[5], double t,
                    double box, double ratio, double accept_s, double roi_out[5], int *keep)
{
    detc_outputs_t o;
    o.cls8 = (detc_tensor_t){cls8, s0, z0};
    o.reg8 = (detc_tensor_t){reg8, s1, z1};
    o.cls16 = (detc_tensor_t){cls16, s2, z2};
    o.reg16 = (detc_tensor_t){reg16, s3, z3};
    o.mean = norm;
    o.std = norm + 16;
    mp_detection_t cand[MP_MAX_DETECTIONS], kept[MP_MAX_DETECTIONS];
    int n = detc_decode(&o, MP_DETECTOR_MIN_SCORE, (detc_detection_t *)cand, MP_MAX_DETECTIONS);
    n = mp_weighted_nms(cand, n, MP_NMS_IOU, kept, MP_MAX_DETECTIONS);
    *keep = 1;
    if (n <= 0) return 0;
    const mp_roi_t pad = mp_letterbox_roi(width, height, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE);
    mp_roi_t rois[MP_MAX_DETECTIONS];
    float scores[MP_MAX_DETECTIONS];
    for (int i = 0; i < n; i++) {
        mp_unletterbox(&kept[i], &pad, width, height);
        rois[i] = mp_detection_to_roi(&kept[i], width, height);
        scores[i] = kept[i].score;
    }
    mp_face_ref_t r = {0, 0.0, 0.0, 0.0, 0.0};
    if (ref) {
        r.valid = ref[0] != 0.0;
        r.cx = ref[1];
        r.cy = ref[2];
        r.w = ref[3];
        r.t = ref[4];
    }
    const int bi = mp_pick_face(rois, scores, n, &r, mp_face_ref_live(&r, t, accept_s), box, ratio, width, keep);
    const mp_roi_t roi = rois[bi];
    roi_out[0] = roi.cx;
    roi_out[1] = roi.cy;
    roi_out[2] = roi.w;
    roi_out[3] = roi.h;
    roi_out[4] = roi.rotation;
    return 1;
}

/* main.cpp's image-quality calls: the face box (468 mesh points) sampled every 2nd pixel, the whole frame every 8th;
 * scene: the whole frame's mean luma every 8th pixel on every call (the same value as luma without landmarks). */
void hil_host_image_quality(const uint16_t *frame_be, int w, int hgt, const float *landmarks, float *luma, float *sharp, float *scene)
{
    int x0 = 0, y0 = 0, x1 = w - 1, y1 = hgt - 1;
    if (landmarks) {
        float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
        for (int i = 0; i < 468; ++i) {
            float x = landmarks[i * 3], y = landmarks[i * 3 + 1];
            minx = x < minx ? x : minx;
            maxx = x > maxx ? x : maxx;
            miny = y < miny ? y : miny;
            maxy = y > maxy ? y : maxy;
        }
        x0 = (int)(minx * w);
        x1 = (int)(maxx * w);
        y0 = (int)(miny * hgt);
        y1 = (int)(maxy * hgt);
    }
    iq_luma_stats_rgb565(frame_be, w, hgt, x0, y0, x1, y1, landmarks ? 2 : 8, luma, sharp);
    if (scene) {
        *scene = *luma;
        if (landmarks) {
            float scene_var;
            iq_luma_stats_rgb565(frame_be, w, hgt, 0, 0, w - 1, hgt - 1, 8, scene, &scene_var);
        }
    }
}

/* behavior.c behavior_frame, first half: is the model due on this frame (engine time t)?
 * 0 = not due; 1 = due without a face (the rule's window cleared, nothing to run); 2 = due with a
 * face: the model's input tensor (BHV_INPUT_BYTES int8) is written to input - run the model, then
 * hil_host_bhv_end.  Clears this frame's behaviour state first. */
int hil_host_bhv_begin(hil_host_t *h, double t, int face, const uint8_t *frame_be, const float *landmarks, int8_t *input)
{
    h->bhv_ran = h->bhv_margin = h->bhv_fired = 0;
    if (!h->bhv_active) return 0;
    if (h->bhv_started && t >= h->bhv_last_t && t - h->bhv_last_t < BHV_RUN_PERIOD_MS * 1e-3) return 0;
    h->bhv_started = 1;
    h->bhv_last_t = t;
    if (face && landmarks) {
        const mp_roi_t roi = mp_landmarks_to_roi(landmarks, h->width, h->height);
        if (bhv_preprocess(frame_be, h->width, h->height, (float)roi.cx, (float)roi.cy, (float)roi.w, input) == 0) return 2;
    }
    h->bhv_fired = bhv_rule_update(&h->rule, &h->rule_cfg, (float)t, 0, 0);
    return 1;
}

/* ... second half: the model's raw int8 logits (BHV_N_OUT). */
void hil_host_bhv_end(hil_host_t *h, double t, const int8_t *q)
{
    int best = -1000;
    for (int c = 0; c < BHV_N_OUT; ++c)
        if (c != BHV_PHONE_EAR && q[c] > best) best = q[c];
    h->bhv_ran = 1;
    h->bhv_margin = (int)q[BHV_PHONE_EAR] - best;
    h->bhv_fired = bhv_rule_update(&h->rule, &h->rule_cfg, (float)t, 1, bhv_rule_hit(q, BHV_N_OUT, BHV_PHONE_EAR, h->rule_cfg.margin_q));
}

/* One frame of the back end.  landmarks: 478 x 3 normalized (NULL / face 0 = no face); want_gaze:
 * gaze_every_n selects this frame; emb_r / emb_l: the gaze CNN's int8 embeddings of the two eye crops
 * (NULL: no gaze); rects: the eye rects (right, left) x (cx, cy, w, h, rotation); closed_p: the eye
 * model's P(closed) right / left (NaN unknown).  Call hil_host_bhv_begin (/ _end) first.  Returns the
 * result line (static in h), or NULL. */
const char *hil_host_step(hil_host_t *h, unsigned seq, double t, int face, int tracked, int ran_detector, float presence, const float *landmarks,
                          float luma, float sharp, float scene, int want_gaze, const int8_t *emb_r, const int8_t *emb_l, const float *rects,
                          const float *closed_p, int send_landmarks, float ms_rx, float ms_dec)
{
    float gaze[3] = {0};
    int gaze_ran = 0;
    if (face && want_gaze && landmarks && emb_r && emb_l && rects) {   /* gaze_worker_compute */
        egaze_rect_t rc[2];
        for (int k = 0; k < 2; ++k) {
            rc[k].cx = rects[5 * k];
            rc[k].cy = rects[5 * k + 1];
            rc[k].w = rects[5 * k + 2];
            rc[k].h = rects[5 * k + 3];
            rc[k].rotation = rects[5 * k + 4];
        }
        gaze_ran = egaze_compute(&h->head, emb_r, emb_l, landmarks, rc, h->width, h->height, (float)h->cfg.front_end.focal_scale, gaze) == EGAZE_OK;
    }
    memset(&h->ctx, 0, sizeof h->ctx);
    h->ctx.speed_kmh = NAN;
    h->ctx.phone_live = NAN;
    h->ctx.yaw_rate_dps = NAN;
    h->ctx.local_min = NAN;
    h->ctx.brightness = face ? (double)luma : NAN;
    h->ctx.sharpness = face ? (double)sharp : NAN;
    dms_frontend_process(h->fe, t, face ? landmarks : NULL, h->width, h->height, presence, 0, gaze_ran ? gaze : NULL, &h->ctx, &h->in);
    h->in.phone_handheld = h->bhv_active ? (h->bhv_fired ? 1.0 : 0.0) : NAN;
    h->in.scene_luma = (double)scene;   /* the whole frame's mean luma (the front end leaves it NaN) */
    if (face && closed_p) {
        h->in.closed_p_r = (double)closed_p[0];
        h->in.closed_p_l = (double)closed_p[1];
    }
    dms_core_step(h->core, &h->in, &h->out);
    dms_frontend_set_openness(h->fe, h->out.openness);
    for (int i = 0; i < h->out.n_events; ++i)
        if (h->out.events[i].type == DMS_EV_DRIVER_CHANGE || h->out.events[i].type == DMS_EV_CAMERA_BUMP) bhv_reset(h);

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
    r.closed_p[0] = face && closed_p ? closed_p[0] : NAN;
    r.closed_p[1] = face && closed_p ? closed_p[1] : NAN;
    r.bhv_ran = h->bhv_ran;
    r.bhv_margin = h->bhv_margin;
    r.bhv_fired = h->bhv_fired;
    r.out = &h->out;
    r.cfg = &h->cfg;
    r.ms_rx = ms_rx;
    r.ms_dec = ms_dec;
    return hil_format_result(h->line, sizeof h->line, &r) ? h->line : NULL;
}
