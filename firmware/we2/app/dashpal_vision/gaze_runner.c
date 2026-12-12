/* Gaze stage: see gaze_runner.h. Compile with -ffp-contract=off (it inlines nothing of dpv_gaze.c, but keeps the rule). */
#include "dpv_stagedbg.h"
#include "gaze_runner.h"

#include <math.h>
#include <string.h>

#include "dpv_config.h"
#include "dpv_pipe.h"
#if DPV_GAZE_CHEAD
#include "dpv_gaze_ridge.h"
#include "dpv_gaze_ridge_w.h"
#endif
#if DPV_GAZE_EYE
#include "dpv_gaze_ridge.h"
#include "dpv_gze.h"   /* weights: dpv_gze_w (dpv_gze_w.c, ITCM) */
#endif

#define EW_SHIFT 0.125f        /* EWMA weight */
#define RATE_MIN_FRAMES 4u     /* frames measured before the rate may drop to every second frame */
#define RATE_PERIOD_MAX_US 2000000u   /* longer periods (pause, stall, no frames) are not frame times */

static uint32_t now(const gaze_runner_t *g)
{
    return g->now_us ? g->now_us(g->ctx) : 0u;
}

static int find_io(const dpv_tensor_t *t, int n, uint32_t elems)
{
    int i;
    for (i = 0; i < n; ++i)
        if (t[i].type == DPV_T_I16 && dpv_tensor_elems(&t[i]) == elems && t[i].data) return i;
    return -1;
}

const char *gaze_runner_chead_name(void)
{
#if DPV_GAZE_CHEAD
    return DPV_GZR_KIND " " DPV_GZR_ARM " (weights " DPV_GZR_SHA ")";
#else
    return "none";
#endif
}

const char *gaze_runner_eye_name(void)
{
#if DPV_GAZE_EYE
    return dpv_gze_w.name;
#else
    return "none";
#endif
}

const char *gaze_runner_head_name(void)
{
#if DPV_GAZE_HEAD_BOOT == 3
    return "E1: unit mean of the C head and the eye head";
#elif DPV_GAZE_HEAD_BOOT == 2
    return gaze_runner_eye_name();
#elif DPV_GAZE_HEAD_BOOT
    return gaze_runner_chead_name();
#else
    return "graphs A and B";
#endif
}

int gaze_runner_set_head(gaze_runner_t *g, int head)
{
    if (head == 1 && !DPV_GAZE_CHEAD) return -1;
    if (head == 2 && !DPV_GAZE_EYE) return -1;
    if (head == 3 && !(DPV_GAZE_CHEAD && DPV_GAZE_EYE)) return -1;   /* E1 needs both heads */
    if (head < 0 || head > 3) return -1;
    g->head_sel = (uint8_t)head;
    g->present = head != 0 ? 1u : g->graphs_ok;
    return 0;
}

int gaze_runner_init(gaze_runner_t *g)
{
    const dpv_net_t *a = g->graph_a, *b = g->graph_b;
    g->present = 0;
    g->a_in = g->a_out = g->b_tok = g->b_R = g->b_out = -1;
    g->every_frame = 1;
    g->head_rfit = 0;
    g->ran_last = 0;
    g->ew_rest_us = g->ew_gaze_us = 0.0f;
    g->n_rest = g->n_gaze = g->rate_switches = 0;
    g->ew_per_ran_us = g->ew_per_skip_us = 0.0f;
    g->n_per_ran = g->n_per_skip = g->hold_frames = g->no_gain_switches = g->hold_reprobes = g->hold_grown = 0;
    g->hold_ref_us = 0.0f;
    g->frames = g->runs = g->skipped = 0;
    memset(g->invalid, 0, sizeof(g->invalid));
    if (g->full_rate_us == 0u) g->full_rate_us = DPV_GAZE_FULL_RATE_US;
    if (g->skip_max_us == 0u) g->skip_max_us = DPV_GAZE_SKIP_MAX_US;
    g->graphs_ok = 0;
    g->head_sel = DPV_GAZE_HEAD_BOOT;
    if (g->head_sel != 0) g->present = 1;   /* the C heads need no graph */
    if (!a || !b || !a->ready || !b->ready || !a->invoke || !b->invoke) return g->present ? 0 : -1;
    g->a_in = find_io(a->in, a->n_in, DPV_GZ_HEAD_N * 2);
    g->a_out = find_io(a->out, a->n_out, 6);
    g->b_tok = find_io(b->in, b->n_in, DPV_GZ_EYE_N * 4);
    g->b_R = find_io(b->in, b->n_in, 9);
    g->b_out = find_io(b->out, b->n_out, 3);
    if (g->a_in < 0 || g->a_out < 0 || g->b_tok < 0 || g->b_R < 0 || g->b_out < 0 || a->n_in != 1 || b->n_in != 2)
        return g->present ? 0 : -1;
    g->graphs_ok = 1;
    g->present = 1;
    return 0;
}

static float ew(float m, uint32_t n, float x)
{
    return n ? m + EW_SHIFT * (x - m) : x;
}

void gaze_runner_note_frame(gaze_runner_t *g, uint32_t period_us, uint32_t prev_gaze_us, int prev_skipped)
{
    float pred;
    if (period_us == 0u || period_us > RATE_PERIOD_MAX_US || prev_gaze_us > period_us) return;
    g->ew_rest_us = ew(g->ew_rest_us, g->n_rest, (float)(period_us - prev_gaze_us));
    g->n_rest++;
    if (prev_gaze_us) {
        g->ew_gaze_us = ew(g->ew_gaze_us, g->n_gaze, (float)prev_gaze_us);
        g->n_gaze++;
    }
    if (!g->every_frame) {   /* the no-gain guard's two periods */
        if (prev_gaze_us) {
            g->ew_per_ran_us = ew(g->ew_per_ran_us, g->n_per_ran, (float)period_us);
            g->n_per_ran++;
        } else if (prev_skipped) {
            g->ew_per_skip_us = ew(g->ew_per_skip_us, g->n_per_skip, (float)period_us);
            g->n_per_skip++;
        }
    }
    pred = g->ew_rest_us + g->ew_gaze_us;
    if (g->hold_frames) {
        /* early end of the hold: the frame has stayed longer by more than half the gaze time than when the guard decided
         * (for example VIEW streaming started and the frame became compute-bound), so skipping may pay off now: decide again
         * below */
        const int grown = DPV_GAZE_HOLD_FRAMES - g->hold_frames >= DPV_GAZE_HOLD_SETTLE &&
                          pred > g->hold_ref_us + 0.5f * g->ew_gaze_us;
        g->hold_grown = grown ? g->hold_grown + 1u : 0u;
        if (g->hold_grown >= DPV_GAZE_GAIN_SAMPLES) {   /* sustained, not one long frame */
            g->hold_frames = 0;
            g->hold_grown = 0;
            g->hold_reprobes++;
        } else {
            g->hold_frames--;
            return;
        }
    }
    if (g->n_rest < RATE_MIN_FRAMES || g->n_gaze == 0u) return;
    /* pred is also the age of the gaze the engine holds on a skipped frame (one period that contains the gaze stage) */
    if (g->every_frame && pred > (float)g->full_rate_us && pred <= 0.95f * (float)g->skip_max_us) {
        g->every_frame = 0;
        g->rate_switches++;
        g->n_per_ran = g->n_per_skip = 0;
    } else if (!g->every_frame && (pred <= 0.95f * (float)g->full_rate_us || pred > (float)g->skip_max_us)) {
        g->every_frame = 1;   /* fast enough for 15 fps, or too slow for the engine's 0.25 s gaze hold */
        g->rate_switches++;
    } else if (!g->every_frame && g->n_per_ran >= DPV_GAZE_GAIN_SAMPLES && g->n_per_skip >= DPV_GAZE_GAIN_SAMPLES &&
               g->ew_per_ran_us - g->ew_per_skip_us < 0.25f * g->ew_gaze_us) {
        g->every_frame = 1;   /* skipping does not shorten the frame (capture-bound): run every frame, retry later */
        g->rate_switches++;
        g->no_gain_switches++;
        g->hold_frames = DPV_GAZE_HOLD_FRAMES;
        g->hold_grown = 0;
        /* frame period at the decision (capture-bound: the same after gaze and after skipped frames) */
        g->hold_ref_us = g->ew_per_ran_us > g->ew_per_skip_us ? g->ew_per_ran_us : g->ew_per_skip_us;
    }
}

static void invalid_out(gaze_runner_t *g, gaze_result_t *out, uint8_t why)
{
    out->valid = 0;
    out->why = why;
    out->gaze_cam[0] = out->gaze_cam[1] = out->gaze_cam[2] = NAN;
    if (why < sizeof(g->invalid) / sizeof(g->invalid[0])) g->invalid[why]++;
}

static int invoke_timed(dpv_net_t *n, uint32_t *t_us, uint32_t *cpu_us, const gaze_runner_t *g)
{
    const uint32_t t0 = now(g);
    int rc;
#if DPV_STAGE_DBG
    int k;
    for (k = 0; k < n->n_in; ++k) dpv_sd_add(DPV_SD_GZ_IN, n->in[k].data, n->in[k].bytes);
#endif
    n->cpu_us = 0;
    rc = n->invoke(n);
#if DPV_STAGE_DBG
    if (rc == 0)
        for (k = 0; k < n->n_out; ++k) dpv_sd_add(DPV_SD_GZ_OUT, n->out[k].data, n->out[k].bytes);
#endif
    *t_us = now(g) - t0;
    *cpu_us = n->cpu_us;
    return rc;
}

#if DPV_GAZE_EYE
/* Eye head: per-eye features on the substituted landmarks (and the mesh's own), the binned fuse, g = R_fit e'; g_ray in the
 * measurement's ray frame (ray_to_cam gives g_cam back). DPV_GZ_OK, DPV_GZ_RULE_C (no rigid mesh fit) or DPV_GZ_RULE_D. */
static int eye_head(gaze_runner_t *g, const float *lm, int img_w, int img_h, const mpg_measure_t *m, float g_ray[3])
{
    const float *lme = g->lm_me ? g->lm_me : lm;
    float xm[2][DPV_GZE_NF], vm[2], gc[3], Rn[9];
    int i, s, ok;
    (void)vm;
    if (!(m->flags & MPG_M_RESID)) return DPV_GZ_RULE_C;   /* no rigid mesh fit: no head frame */
    ok = dpv_gze_ray(lme, img_w, img_h, g->K, g->gze_ray) &&
         dpv_gze_features(lm, img_w, img_h, g->K, g->gze_ray, m->R_fit, xm, g->gze_vis);
    for (s = 0; ok && s < 2; ++s)
        for (i = 0; i < DPV_GZE_NF; ++i) g->gze_x[s][i] = xm[s][i];
    if (ok && dpv_gze_w.n_in != DPV_GZE_NF) {   /* the mesh's own eye points (same ray and head), then log(outer-corner distance, px) */
        const float du = (lme[3 * 33] - lme[3 * 263]) * (float)img_w, dv = (lme[3 * 33 + 1] - lme[3 * 263 + 1]) * (float)img_h;
        const float lsz = logf(sqrtf(du * du + dv * dv));
        ok = dpv_gze_features(lme, img_w, img_h, g->K, g->gze_ray, m->R_fit, xm, vm) && isfinite(lsz);
        for (s = 0; ok && s < 2; ++s) {
            for (i = 0; i < DPV_GZE_NF; ++i) g->gze_x[s][DPV_GZE_NF + i] = xm[s][i];
            g->gze_x[s][2 * DPV_GZE_NF] = lsz;
        }
    }
    ok = ok && dpv_gz_eye_fuse_bins((const dpv_gz_head_t *)dpv_gze_w.net, (const dpv_gz_head_t *)dpv_gze_w.net_me, dpv_gze_w.gk,
                                    dpv_gze_w.gb, dpv_gze_w.centers, dpv_gze_w.nb, g->gze_x[0], g->gze_x[1], g->gze_vis[0],
                                    g->gze_vis[1], m->R_fit, gc);
    if (!ok) return DPV_GZ_RULE_D;
    mpg_ray_rotation(m->ray, Rn);
    for (i = 0; i < 3; ++i) g_ray[i] = Rn[3 * i] * gc[0] + Rn[3 * i + 1] * gc[1] + Rn[3 * i + 2] * gc[2];
    return DPV_GZ_OK;
}
#endif

#if DPV_GAZE_CHEAD
/* C head: [standardised features, H = Rn(ray) head_R] -> g_ray. DPV_GZ_OK, DPV_GZ_RULE_C (no head_R) or DPV_GZ_RULE_D. */
static int ridge_head(gaze_runner_t *g, const mpg_measure_t *m, float g_ray[3])
{
    float Rn[9], H[9];
    int i, j;
    const float *hR = (g->head_rfit && (m->flags & MPG_M_RESID)) ? m->R_fit : m->head_R;
    if (!(m->flags & MPG_M_HEAD_R) && hR == m->head_R) return DPV_GZ_RULE_C;
    mpg_ray_rotation(m->ray, Rn);
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j)
            H[3 * i + j] = Rn[3 * i] * hR[j] + Rn[3 * i + 1] * hR[3 + j] + Rn[3 * i + 2] * hR[6 + j];
#if DPV_STAGE_DBG
    dpv_sd_add(DPV_SD_GZ_IN, g->feat, sizeof(g->feat));
    dpv_sd_add(DPV_SD_GZ_IN, H, sizeof(H));
#endif
    if (!dpv_gz_head(&dpv_gzr_head, g->feat, H, g_ray)) return DPV_GZ_RULE_D;
#if DPV_STAGE_DBG
    dpv_sd_add(DPV_SD_GZ_OUT, g_ray, sizeof(float) * 3);
#endif
    return DPV_GZ_OK;
}
#endif

#if DPV_GAZE_CHEAD && DPV_GAZE_EYE
void gaze_e1_combine(const float c[3], const float e[3], int eye_ok, float out[3])
{
    float sm[3], n;
    int i;
    if (!eye_ok) {   /* eye head invalid: the C head's gaze unchanged (bit for bit the 'x gz 1' output) */
        for (i = 0; i < 3; ++i) out[i] = c[i];
        return;
    }
    for (i = 0; i < 3; ++i) sm[i] = c[i] + e[i];
    n = sqrtf(sm[0] * sm[0] + sm[1] * sm[1] + sm[2] * sm[2]);
    for (i = 0; i < 3; ++i) out[i] = sm[i] / n;
}
#endif

void gaze_runner_gate(gaze_runner_t *g, gaze_result_t *out)
{
    memset(out, 0, sizeof(*out));
    g->frames++;
    g->ran_last = 0;
    invalid_out(g, out, DPV_GZ_CLIPPED);
}

int gaze_runner_run(gaze_runner_t *g, const float *lm, int img_w, int img_h, const mpg_measure_t *m, gaze_result_t *out)
{
    const uint32_t t0 = now(g);
    dpv_net_t *a = g->graph_a, *b = g->graph_b;
    int run, cam_set = 0;
    memset(out, 0, sizeof(*out));
    g->frames++;
    if (!g->present) {
        invalid_out(g, out, DPV_GZ_OFF);
        return 0;
    }
    /* rule a, features, rule b: no graphs on failure */
    if (!dpv_gz_landmarks_ok(lm, img_w, img_h)) {
        invalid_out(g, out, DPV_GZ_RULE_A);
        g->ran_last = 0;
        out->t_us = now(g) - t0;
        return 0;
    }
    dpv_gz_features(lm, img_w, img_h, g->feat);
    if (!dpv_gz_inputs_in_range(g->feat)) {
        invalid_out(g, out, DPV_GZ_RULE_B);
        g->ran_last = 0;
        out->t_us = now(g) - t0;
        return 0;
    }
    if (!m || !(m->flags & MPG_M_RAY)) {
        invalid_out(g, out, DPV_GZ_NO_RAY);
        g->ran_last = 0;
        out->t_us = now(g) - t0;
        return 0;
    }
    /* rate: every frame, or every second face frame */
    /* the C head (head_sel 1) costs well under a millisecond: skipping it gains nothing, so it runs on every face frame */
    run = g->rate_mode == DPV_GZ_RATE_EVERY || (g->rate_mode == DPV_GZ_RATE_AUTO && (g->every_frame || g->head_sel != 0)) ||
          !g->ran_last;
    if (!run) {
        g->skipped++;
        g->ran_last = 0;
        invalid_out(g, out, DPV_GZ_SKIPPED);
        out->t_us = now(g) - t0;
        return 0;
    }
    g->ran_last = 1;
    g->runs++;
    out->ran = 1;
#if DPV_GAZE_CHEAD && DPV_GAZE_EYE
    if (g->head_sel == 3) {   /* E1: unit mean of the C head's and the eye head's camera gaze; eye head invalid -> C head alone */
        const uint32_t t1 = now(g);
        float ge[3], gc_c[3], gc_e[3];
        const int why = ridge_head(g, m, g->g_ray);
        if (why != DPV_GZ_OK) {   /* C head invalid: the frame is invalid */
            if (why != DPV_GZ_RULE_C) out->t_a_us = out->t_cpu_a_us = now(g) - t1;
            invalid_out(g, out, why);
            out->t_us = now(g) - t0;
            return 0;
        }
        mpg_ray_to_cam(g->g_ray, m->ray, gc_c);
        g->e1_eye_ok = (uint8_t)(eye_head(g, lm, img_w, img_h, m, ge) == DPV_GZ_OK);
        if (g->e1_eye_ok) mpg_ray_to_cam(ge, m->ray, gc_e);
        gaze_e1_combine(gc_c, gc_e, g->e1_eye_ok, out->gaze_cam);
        out->t_a_us = out->t_cpu_a_us = now(g) - t1;
        cam_set = 1;
    } else
#endif
#if DPV_GAZE_EYE
    if (g->head_sel == 2) {   /* eye head: per-eye features on the substituted landmarks (and the mesh's own), R_fit */
        const uint32_t t1 = now(g);
        const int why = eye_head(g, lm, img_w, img_h, m, g->g_ray);
        if (why != DPV_GZ_RULE_C) out->t_a_us = out->t_cpu_a_us = now(g) - t1;   /* rule C: before the head ran */
        if (why != DPV_GZ_OK) {
            invalid_out(g, out, why);
            out->t_us = now(g) - t0;
            return 0;
        }
    } else
#endif
#if DPV_GAZE_CHEAD
    if (g->head_sel == 1) {   /* C head: [standardised features, H = Rn(ray) head_R] -> g_ray (tools/gaze_eval/arms device_rows) */
        const uint32_t t1 = now(g);
        const int why = ridge_head(g, m, g->g_ray);
        if (why != DPV_GZ_RULE_C) out->t_a_us = out->t_cpu_a_us = now(g) - t1;   /* rule C: before the head ran */
        if (why != DPV_GZ_OK) {
            invalid_out(g, out, why);
            out->t_us = now(g) - t0;
            return 0;
        }
    } else
#endif
    {
    dpv_gz_gather(g->feat, g->head, g->eye);
    {   /* graph A: head tokens -> a6 */
        dpv_tensor_t *ti = &a->in[g->a_in], *to = &a->out[g->a_out];
        int i;
        dpv_gz_quantize16(g->head, DPV_GZ_HEAD_N * 2, ti->scale, ti->zero_point, (int16_t *)ti->data);
        if (invoke_timed(a, &out->t_a_us, &out->t_cpu_a_us, g) != 0) {
            invalid_out(g, out, DPV_GZ_NET);
            out->t_us = now(g) - t0;
            return -1;
        }
        for (i = 0; i < 6; ++i) g->a6[i] = dpv_gz_dequant16(((const int16_t *)to->data)[i], to->scale, to->zero_point);
    }
    if (!dpv_gz_rot6d(g->a6, g->R)) {   /* rule c: graph B would get a degenerate R */
        invalid_out(g, out, DPV_GZ_RULE_C);
        out->t_us = now(g) - t0;
        return 0;
    }
    {   /* graph B: eye tokens and R -> e3 (A's output was read above, so B may reuse its arena) */
        dpv_tensor_t *tt = &b->in[g->b_tok], *tr = &b->in[g->b_R], *to = &b->out[g->b_out];
        int i;
        dpv_gz_quantize16(g->eye, DPV_GZ_EYE_N * 4, tt->scale, tt->zero_point, (int16_t *)tt->data);
        dpv_gz_quantize16(g->R, 9, tr->scale, tr->zero_point, (int16_t *)tr->data);
        if (invoke_timed(b, &out->t_b_us, &out->t_cpu_b_us, g) != 0) {
            invalid_out(g, out, DPV_GZ_NET);
            out->t_us = now(g) - t0;
            return -1;
        }
        for (i = 0; i < 3; ++i) g->e3[i] = dpv_gz_dequant16(((const int16_t *)to->data)[i], to->scale, to->zero_point);
    }
    if (!dpv_gz_post(g->R, g->e3, g->e, g->g_ray)) {
        invalid_out(g, out, DPV_GZ_RULE_D);
        out->t_us = now(g) - t0;
        return 0;
    }
    }
    if (!cam_set) mpg_ray_to_cam(g->g_ray, m->ray, out->gaze_cam);
    if (!(isfinite(out->gaze_cam[0]) && isfinite(out->gaze_cam[1]) && isfinite(out->gaze_cam[2]))) {
        invalid_out(g, out, DPV_GZ_NO_RAY);
        out->t_us = now(g) - t0;
        return 0;
    }
    out->valid = 1;
    out->why = DPV_GZ_OK;
    g->invalid[DPV_GZ_OK]++;
    out->t_us = now(g) - t0;
    return 0;
}
