/* dms-core fatigue score: the twin of dms/fatigue.py (10 minutes of personal baseline, then a
 * per-minute weighted score of PERCLOS, long blinks, blink duration, nods, yawns and reduced
 * gaze dispersion, the three eye-closure rows sharing one weight; levels 40 / 60 / 80 with their
 * repeat periods; F1 / F4 holds). */
#include "dms_core_internal.h"

#define F_ (cfg->fatigue)

void dms_fatigue_reset(dms_fatigue_t *f, const dms_config_t *cfg)
{
    f->active = 0;
    f->score = 0.0;
    f->level = DMS_FATIGUE_ALERT;
    f->learn_progress = 0.0;
    dms_ring_init(&f->blinks_r, DMS_CAP_BLINKS);
    dms_ring_init(&f->nods_r, DMS_CAP_EVENTS_LIST);
    dms_ring_init(&f->yawns_r, DMS_CAP_EVENTS_LIST);
    dms_samplering_init(&f->disp, (int)(F_.dispersion_window_s / F_.dispersion_sample_s) + 2, F_.dispersion_sample_s);
    f->learning = 1;
    dms_ring_init(&f->learn_perclos_r, DMS_CAP_LEARN_PERCLOS);
    f->learn_long = f->learn_bd_n = f->learn_nods = f->learn_n = 0;
    f->learn_bd_sum = f->learn_yawns = 0.0;
    f->learn_sx = f->learn_sy = f->learn_sxx = f->learn_syy = 0.0;
    /* until the personal baseline is learned the score runs against population priors */
    f->base_perclos = F_.prior_perclos;
    f->base_long_blinks = F_.prior_long_blinks_pm;
    f->base_blink_s = F_.prior_blink_s;
    f->base_nods = F_.prior_nods;
    f->base_yawns = F_.prior_yawns;
    f->base_dispersion = NAN;
    f->last_update_t = NAN;
    f->last_early_t = f->last_drowsy_t = f->last_severe_t = -1e9;
}

static double ramp(double x, double lo, double hi)
{
    if (!(isfinite(x) && isfinite(lo) && isfinite(hi)) || hi <= lo) return NAN;
    return dms_py_min(1.0, dms_py_max(0.0, (x - lo) / (hi - lo)));
}

static void finish_learning(dms_fatigue_t *f, const dms_config_t *cfg)
{
    f->learning = 0;
    double minutes = F_.learn_s / 60.0;
    double pc = 0.0;
    for (int k = 0; k < f->learn_perclos_r.n; ++k) pc += f->learn_perclos[dms_ring_at(&f->learn_perclos_r, k)];
    /* the personal baseline, never above the most an alert driver shows (drowsy from the start is not normal) */
    f->base_perclos = dms_py_min(f->learn_perclos_r.n ? pc / f->learn_perclos_r.n : 0.0, F_.base_max_perclos);
    f->base_long_blinks = dms_py_min(f->learn_long / minutes, F_.base_max_long_blinks_pm);
    f->base_blink_s = f->learn_bd_n >= 3 ? dms_py_min(f->learn_bd_sum / f->learn_bd_n, F_.base_max_blink_s) : F_.prior_blink_s;
    f->base_nods = dms_py_min(f->learn_nods * F_.nod_window_s / F_.learn_s, F_.base_max_nods);
    f->base_yawns = dms_py_min(f->learn_yawns * F_.yawn_window_s / F_.learn_s, F_.base_max_yawns);
    if (f->learn_n >= 20) {
        double n = (double)f->learn_n;
        double vx = f->learn_sxx / n - dms_py_sq(f->learn_sx / n);
        double vy = f->learn_syy / n - dms_py_sq(f->learn_sy / n);
        f->base_dispersion = sqrt(dms_py_max(0.0, vx + vy));
    } else {
        f->base_dispersion = NAN;
    }
}

static double score_now(dms_fatigue_t *f, const dms_config_t *cfg, double t, const dms_context_t *ctx, double perclos,
                        double fps)
{
    int blink_ok = fps >= cfg->timing.blink_stats_min_fps;
    int long_n = 0, bd_n = 0;
    double bd_sum = 0.0;
    for (int k = 0; k < f->blinks_r.n; ++k) {
        const double *b = f->blinks[dms_ring_at(&f->blinks_r, k)];
        if (b[0] >= t - F_.long_blink_window_s && b[1] >= cfg->drowsiness.long_blink_s) long_n++;
        if (b[0] >= t - F_.blink_duration_window_s) {
            bd_sum += b[1];
            bd_n++;
        }
    }
    double long_pm = long_n / (F_.long_blink_window_s / 60.0);
    double bd = bd_n >= 3 ? bd_sum / bd_n : NAN;
    double yw = 0.0;
    for (int k = 0; k < f->yawns_r.n; ++k) yw += f->yawns[dms_ring_at(&f->yawns_r, k)][1];
    double disp = dms_samplering_dispersion(&f->disp, t, F_.dispersion_window_s, 20);
    double base_d = f->base_dispersion;
    const double sub[6] = {
        ramp(perclos, f->base_perclos, dms_py_max(F_.perclos_target, f->base_perclos + 0.05)),
        blink_ok ? ramp(long_pm, f->base_long_blinks, dms_py_max(F_.long_blink_target_pm, f->base_long_blinks + 1.0)) : NAN,
        blink_ok ? ramp(bd, f->base_blink_s, F_.blink_duration_target * f->base_blink_s) : NAN,
        ramp((double)f->nods_r.n, f->base_nods, dms_py_max(F_.nod_target, f->base_nods + 1.0)),
        ramp(yw, f->base_yawns, dms_py_max(F_.yawn_target, f->base_yawns + 1.0)),
        isfinite(base_d) && base_d > 0 ? ramp(base_d - disp, 0.0, (1.0 - F_.dispersion_target) * base_d) : NAN,
    };
    double weights[6] = {F_.perclos_weight, F_.long_blink_weight, F_.blink_duration_weight,
                         F_.nod_weight, F_.yawn_weight, F_.dispersion_weight};
    /* the eye-closure rows (0-2) share their weight: the measured ones carry the rows that cannot be measured
     * (below blink_stats_min_fps the blink rows: PERCLOS alone then stands for eye closure) */
    double closure_w = 0.0, measured_w = 0.0;
    for (int k = 0; k < 3; ++k) {
        closure_w += weights[k];
        if (isfinite(sub[k])) measured_w += weights[k];
    }
    if (measured_w > 0.0)
        for (int k = 0; k < 3; ++k) weights[k] = weights[k] * closure_w / measured_w;
    double wsum = 0.0, acc = 0.0;
    for (int k = 0; k < 6; ++k) {
        if (isfinite(sub[k])) {
            wsum += weights[k];
            acc += weights[k] * sub[k];
        }
    }
    double score = wsum > 0 ? 100.0 * acc / wsum : 0.0;
    if (ctx->trip_s > F_.long_trip_s) score *= F_.long_trip_factor;
    if (ctx->night) score *= F_.night_factor;
    return dms_py_min(100.0, score);
}

static const char *const LEVEL_NAMES[4] = {"ALERT", "EARLY", "DROWSY", "SEVERE"};

void dms_fatigue_update(dms_fatigue_t *f, const dms_config_t *cfg, double t, const dms_context_t *ctx, double perclos,
                        const dms_drowsiness_t *drw, int has_gaze, double gaze_yaw, double gaze_pitch, double fps,
                        int ready, dms_evlist_t *ev)
{
    int driving = ctx->speed_kmh >= F_.min_speed_kmh;
    for (int k = 0; k < drw->new_blinks_r.n; ++k) {
        const double *b = drw->new_blinks[dms_ring_at(&drw->new_blinks_r, k)];
        int i = dms_ring_push(&f->blinks_r);
        f->blinks[i][0] = b[0];
        f->blinks[i][1] = b[1];
        if (f->learning && driving) {
            if (b[1] >= cfg->drowsiness.long_blink_s) f->learn_long++;
            f->learn_bd_sum += b[1];
            f->learn_bd_n++;
        }
    }
    if (drw->new_nod) {
        f->nods[dms_ring_push(&f->nods_r)] = t;
        if (f->learning && driving) f->learn_nods++;
    }
    if (drw->new_yawn > 0.0) {
        int i = dms_ring_push(&f->yawns_r);
        f->yawns[i][0] = t;
        f->yawns[i][1] = drw->new_yawn;
        if (f->learning && driving) f->learn_yawns += drw->new_yawn;
    }
    if (has_gaze && driving) {
        double before = f->disp.last_t;
        dms_samplering_push(&f->disp, t, gaze_yaw, gaze_pitch);
        if (f->learning && f->disp.last_t != before) {
            f->learn_n++;
            f->learn_sx += gaze_yaw;
            f->learn_sy += gaze_pitch;
            f->learn_sxx += gaze_yaw * gaze_yaw;
            f->learn_syy += gaze_pitch * gaze_pitch;
        }
    }
    double lo = t - dms_py_max(F_.long_blink_window_s, F_.blink_duration_window_s);
    while (f->blinks_r.n > 0 && f->blinks[f->blinks_r.head][0] < lo) dms_ring_pop(&f->blinks_r);
    while (f->nods_r.n > 0 && f->nods[f->nods_r.head] < t - F_.nod_window_s) dms_ring_pop(&f->nods_r);
    while (f->yawns_r.n > 0 && f->yawns[f->yawns_r.head][0] < t - F_.yawn_window_s) dms_ring_pop(&f->yawns_r);

    int tick = !isfinite(f->last_update_t) || t - f->last_update_t >= F_.update_s;
    if (tick) f->last_update_t = t;
    f->learn_progress = F_.learn_s > 0 ? dms_py_min(1.0, ctx->drive_s / F_.learn_s) : 1.0;
    if (f->learning) {
        if (tick && driving && isfinite(perclos)) f->learn_perclos[dms_ring_push(&f->learn_perclos_r)] = perclos;
        if (ctx->drive_s >= F_.learn_s) finish_learning(f, cfg);
    }
    double score = f->score;
    f->active = ready || !f->learning;
    if (f->active && tick) {
        score = score_now(f, cfg, t, ctx, perclos, fps);
        f->score = score;
    }

    int level = 0;
    if (f->active) {
        if (score >= F_.severe_score)
            level = 3;
        else if (score >= F_.drowsy_score)
            level = 2;
        else if (score >= F_.early_score)
            level = 1;
    }
    if (t - drw->last_repeat_t <= cfg->drowsiness.microsleep_hold_s)
        level = 3;
    else if (t - drw->last_microsleep_t <= cfg->drowsiness.microsleep_hold_s)
        level = level > 2 ? level : 2;
    int entered = level != f->level;
    if (entered) dms_ev_push(ev, DMS_EV_FATIGUE_LEVEL, t, t, score, LEVEL_NAMES[level], 0, 0);
    f->level = level;
    int audible = ctx->alert_ok;
    if (level == 1 && t - f->last_early_t >= F_.early_repeat_s) {
        f->last_early_t = t;
        dms_ev_push(ev, DMS_EV_FATIGUE_EARLY, t, t, score, "", audible, 0);
    } else if (level == 2 && (entered || t - f->last_drowsy_t >= F_.drowsy_repeat_s)) {
        f->last_drowsy_t = t;
        dms_ev_push(ev, DMS_EV_FATIGUE_DROWSY, t, t, score, "", audible, 1);
    } else if (level == 3 && (entered || t - f->last_severe_t >= F_.severe_repeat_s)) {
        f->last_severe_t = t;
        dms_ev_push(ev, DMS_EV_FATIGUE_SEVERE, t, t, score, "", audible, 1);
    }
}
