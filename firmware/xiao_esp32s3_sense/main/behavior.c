/* See behavior.h. */
#include "behavior.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "bhv_config.h"
#include "bhv_preproc.h"
#include "bhv_preproc_fast.h"
#include "bhv_rule.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "mp_glue.h"
#include "tflm_models.h"

static const char *TAG = "behavior";

static int s_active = 0;
static bhv_rule_t s_rule;
static bhv_rule_cfg_t s_cfg;
static int s_started = 0;
static double s_last_run_t = 0.0;
static behavior_stats_t s_stats;

int behavior_init(int enabled, int margin_q)
{
    s_active = 0;
    s_cfg.n = BHV_RULE_N;
    s_cfg.k = BHV_RULE_K;
    s_cfg.margin_q = margin_q;
    s_cfg.max_gap_s = BHV_RULE_MAX_GAP_S;
    s_cfg.cooldown_s = BHV_RULE_COOLDOWN_S;
    behavior_reset();
    memset(&s_stats, 0, sizeof s_stats);
    if (!enabled) {
        ESP_LOGI(TAG, "phone-at-ear model off (device.behavior 0): PHONE_HANDHELD never fires");
        return -1;
    }
    if (!tflm_bhv_input()) {
        ESP_LOGW(TAG, "phone-at-ear model not loaded (%s missing from the models partition?): PHONE_HANDHELD never fires", BHV_MODEL_FILE);
        return -1;
    }
    s_active = 1;
    ESP_LOGI(TAG, "phone-at-ear model: one run per %d ms of engine time on the back end (core %d) with a face; rule %d of %d runs, "
                  "margin %d output steps, cooldown %.0f s",
             BHV_RUN_PERIOD_MS, APP_BACKEND_CORE, s_cfg.k, s_cfg.n, s_cfg.margin_q, (double)s_cfg.cooldown_s);
    return 0;
}

int behavior_active(void) { return s_active; }

void behavior_reset(void)
{
    bhv_rule_reset(&s_rule);
    s_started = 0;
    s_last_run_t = 0.0;
}

double behavior_frame(const camera_fb_t *fb, const pipeline_result_t *r, double t, behavior_frame_t *info)
{
    memset(info, 0, sizeof *info);
    if (!s_active) return NAN;
    /* due once BHV_RUN_PERIOD_MS of engine time has passed (or the clock went back: a replay) */
    if (s_started && t >= s_last_run_t && t - s_last_run_t < BHV_RUN_PERIOD_MS * 1e-3) return 0.0;
    s_started = 1;
    s_last_run_t = t;
    int fired = 0;
    if (!r->face) {
        fired = bhv_rule_update(&s_rule, &s_cfg, (float)t, 0, 0);   /* no face: the window clears */
    } else {
        const int64_t t0 = esp_timer_get_time();
        const mp_roi_t roi = mp_landmarks_to_roi(r->landmarks, (int)fb->width, (int)fb->height);
        int8_t *in = tflm_bhv_input();
        if (behavior_preprocess(fb->buf, (int)fb->width, (int)fb->height, (float)roi.cx, (float)roi.cy, (float)roi.w, in) != 0) {
            fired = bhv_rule_update(&s_rule, &s_cfg, (float)t, 0, 0);
        } else {
            const int64_t t1 = esp_timer_get_time();
            const int8_t *q = NULL;
            int n = 0;
            if (tflm_bhv_run(&q, &n) != 0 || n != BHV_N_OUT) {
                ESP_LOGW(TAG, "phone-at-ear model invoke failed");
                return 0.0;
            }
            const int64_t t2 = esp_timer_get_time();
            int best = -1000;
            for (int c = 0; c < n; ++c)
                if (c != BHV_PHONE_EAR && q[c] > best) best = q[c];
            info->ran = 1;
            info->margin = (int)q[BHV_PHONE_EAR] - best;
            info->pre_ms = (float)(t1 - t0) * 1e-3f;
            info->run_ms = (float)(t2 - t1) * 1e-3f;
            fired = bhv_rule_update(&s_rule, &s_cfg, (float)t, 1, bhv_rule_hit(q, n, BHV_PHONE_EAR, s_cfg.margin_q));
            s_stats.runs++;
            s_stats.sum_pre_ms += info->pre_ms;
            s_stats.sum_run_ms += info->run_ms;
            if (info->pre_ms + info->run_ms > s_stats.max_ms) s_stats.max_ms = info->pre_ms + info->run_ms;
            s_stats.last_margin = info->margin;
        }
    }
    info->fired = fired;
    if (fired) {
        s_stats.fired++;
        ESP_LOGI(TAG, "phone at the ear: %d of the last %d runs over the margin (%d)", s_cfg.k, s_cfg.n, s_cfg.margin_q);
    }
    return fired ? 1.0 : 0.0;
}

void behavior_take_stats(behavior_stats_t *s)
{
    *s = s_stats;
    const int last = s_stats.last_margin;
    memset(&s_stats, 0, sizeof s_stats);
    s_stats.last_margin = last;
}
