/* dms-core drowsiness rules: the twin of dms/drowsiness.py (eye openness and the closure clock,
 * F1 microsleep / F2 sleep / F3 unresponsive / F4 repeat, blinks, PERCLOS, yawns, head nods). */
#include "dms_core_internal.h"

#define D_ (cfg->drowsiness)
#define NOD_SPEED_BASE_S 0.1

static void reset_episode(dms_drowsiness_t *d)
{
    d->closed = 0;
    d->closure_s = 0.0;
    d->counted_s = 0.0;
    d->closed_frames = 0;
    d->ep_look_down = 0;
    d->ep_min_ratio = INFINITY;
    d->ep_start = 0.0;
    d->deep_frames = 0;
    d->fired[0] = d->fired[1] = d->fired[2] = 0;
    d->lowered = 0;
    d->ep_kind = DMS_EP_NONE;
    d->ep_t0 = 0.0;
    d->ep_frames = 0;
    d->ep_ld_frames = 0;
    d->ep_ld_last = 0.0;
}

static void reset_yawn(dms_drowsiness_t *d)
{
    d->y_phase = 0;
    d->y_open_t = 0.0;
    d->y_high_first = NAN;
    d->y_high_last = NAN;
    d->y_run = 0.0;
    d->y_best = 0.0;
    d->y_smile = 0;
    d->y_rev = 0;
    d->y_dir = 0;
    d->y_ext = 0.0;
}

void dms_drowsiness_reset(dms_drowsiness_t *d, const dms_config_t *cfg)
{
    d->readable = 0;
    d->openness = NAN;
    d->look_down = 0;
    d->perclos = NAN;
    d->blink_rate_pm = 0.0;
    d->blink_mean_s = NAN;
    d->yawns_15min = 0.0;
    d->nods_10min = 0;
    d->yawn_active = 0;
    d->mouth_ratio = NAN;
    d->closed_frac = D_.closed_ear_prior;
    d->last_p = NAN;
    dms_ring_init(&d->closed_mins_r, DMS_CAP_CLOSED_MINS);
    reset_episode(d);
    dms_ring_init(&d->blinks_r, DMS_CAP_BLINKS);
    dms_ring_init(&d->new_blinks_r, DMS_CAP_SHORT);
    dms_ring_init(&d->micro_r, DMS_CAP_SHORT);
    d->last_microsleep_t = -1e9;
    d->last_repeat_t = -1e9;
    dms_bucketwin_init(&d->perclos_w, (int)nearbyint(D_.perclos_window_s), 1.0);
    dms_ring_init(&d->yawns_r, DMS_CAP_EVENTS_LIST);
    dms_ring_init(&d->nods_r, DMS_CAP_EVENTS_LIST);
    d->new_yawn = 0.0;
    d->new_nod = 0;
    reset_yawn(d);
    d->half_s = 0.0;
    d->half_done = 0;
    dms_ring_init(&d->pitch_r, DMS_CAP_PITCH);
    d->nod_t = NAN;
    d->nod_depth = 0.0;
    d->nod_low = 0.0;
    d->nod_closure = 0.0;
}

/* ------------------------------------------------------------------ eyes (before the gaze pipeline) */
static double openness(const dms_drowsiness_t *d, double ear, double open_b)
{
    double closed_b = d->closed_frac * open_b;
    double o = (ear - closed_b) / (open_b - closed_b);
    return dms_py_min(1.5, dms_py_max(0.0, o));
}

static int need_frames(const dms_config_t *cfg, double period)
{
    return period > cfg->timing.low_rate_period_s ? (int)cfg->timing.low_rate_min_closed_frames : 1;
}

static void microsleep(dms_drowsiness_t *d, const dms_config_t *cfg, double t, double t_start, double dur,
                       const char *detail, const dms_context_t *ctx, dms_evlist_t *ev)
{
    dms_ev_push(ev, DMS_EV_MICROSLEEP, t, t_start, dur, detail, ctx->alert_ok, 1);
    d->last_microsleep_t = t;
    d->microsleeps[dms_ring_push(&d->micro_r)] = t;
    while (d->micro_r.n > 0 && d->microsleeps[d->micro_r.head] < t - D_.repeat_window_s) dms_ring_pop(&d->micro_r);
    if (d->micro_r.n >= D_.repeat_count) {
        d->last_repeat_t = t;
        dms_ev_push(ev, DMS_EV_REPEAT_MICROSLEEP, t, d->microsleeps[d->micro_r.head], (double)d->micro_r.n, "", 0, 0);
        dms_ring_clear(&d->micro_r);
    }
}

/* --- episode bookkeeping shared by both paths (drowsiness.py _start / _continue / _end) */
static void ep_start(dms_drowsiness_t *d, const dms_eye_view_t *v, double raw, double open_b, int kind, int deep)
{
    d->closed = 1;
    d->lowered = 0;
    d->closure_s = v->dt;
    d->closed_frames = 1;
    d->deep_frames = deep ? 1 : 0;
    d->ep_look_down = v->look_down;
    d->ep_min_ratio = raw / open_b;
    d->fired[0] = d->fired[1] = d->fired[2] = 0;
    d->ep_start = v->t - v->dt;
    d->ep_kind = kind;
    d->ep_t0 = v->t;
    d->ep_frames = 1;
    d->ep_ld_frames = v->look_down ? 1 : 0;
    d->ep_ld_last = v->look_down ? v->t : -1e9;
}

static void ep_continue(dms_drowsiness_t *d, const dms_eye_view_t *v, double raw, double open_b, int deep)
{
    d->closure_s += v->dt;
    d->closed_frames++;
    if (deep) d->deep_frames++;
    double r = raw / open_b;
    if (r < d->ep_min_ratio) d->ep_min_ratio = r;
}

static void ep_end(dms_drowsiness_t *d, const dms_config_t *cfg, const dms_eye_view_t *v)
{
    double dur = d->closure_s;
    if (d->ep_kind != DMS_EP_LOWERED && dur >= D_.min_blink_s && d->closed_frames >= need_frames(cfg, v->period)) {
        int i = dms_ring_push(&d->blinks_r);
        d->blinks[i][0] = v->t;
        d->blinks[i][1] = dur;
        i = dms_ring_push(&d->new_blinks_r);
        d->new_blinks[i][0] = v->t;
        d->new_blinks[i][1] = dur;
        int fps_ok = v->period > 0.0 && 1.0 / v->period >= cfg->timing.blink_stats_min_fps;
        if (fps_ok && dur < D_.microsleep_s && !d->ep_look_down && d->ep_ld_frames == 0) {
            d->closed_mins[dms_ring_push(&d->closed_mins_r)] = d->ep_min_ratio;
            int m = d->closed_mins_r.n;
            if (m >= D_.closed_learn_count) {
                double srt[DMS_CAP_CLOSED_MINS];
                for (int k = 0; k < m; ++k) srt[k] = d->closed_mins[dms_ring_at(&d->closed_mins_r, k)];
                dms_sort(srt, m);
                double med = m % 2 ? srt[m / 2] : 0.5 * (srt[m / 2 - 1] + srt[m / 2]);
                d->closed_frac = dms_py_min(D_.closed_ear_max, dms_py_max(D_.closed_ear_min, med));
            }
        }
    }
    reset_episode(d);
}

/* an eye-closure probability is present: it separates a closure from lids lowered by a downward look */
static void eyes_prob(dms_drowsiness_t *d, const dms_config_t *cfg, const dms_eye_view_t *v, double combined, double raw,
                      double open_b)
{
    double p = v->closed_p;
    if (d->ep_kind != DMS_EP_CLOSED) {
        double enter = v->look_down ? D_.look_down_openness : D_.prob_max_openness;
        if (p >= (v->look_down ? D_.look_down_prob : D_.closed_prob) && combined < enter)
            ep_start(d, v, raw, open_b, DMS_EP_CLOSED, p >= D_.deep_prob);
        else
            d->lowered = v->look_down && combined < D_.closed_openness;
        return;
    }
    double leave = d->ep_look_down ? D_.look_down_open_openness : dms_py_max(D_.open_openness, D_.prob_max_openness);
    if (p < (d->ep_look_down ? D_.look_down_open_prob : D_.open_prob) || combined > leave) {
        ep_end(d, cfg, v);
        d->lowered = v->look_down && combined < D_.closed_openness;
        return;
    }
    ep_continue(d, v, raw, open_b, p >= D_.deep_prob);
    d->ep_look_down = d->ep_look_down || v->look_down;
}

/* openness alone: a low-lid episode is classified over its onset window (drowsiness.py _eyes_ear) */
static void eyes_ear(dms_drowsiness_t *d, const dms_config_t *cfg, const dms_eye_view_t *v, double combined, double raw,
                     double open_b)
{
    int deep = combined < D_.perclos_openness;
    if (d->ep_kind == DMS_EP_NONE) {
        if (combined < D_.closed_openness) ep_start(d, v, raw, open_b, DMS_EP_PENDING, deep);
        return;
    }
    if (combined > D_.open_openness) {
        ep_end(d, cfg, v);
        return;
    }
    if (v->look_down) d->ep_ld_last = v->t;
    if (d->ep_kind == DMS_EP_PENDING) {
        d->ep_frames++;
        if (v->look_down) d->ep_ld_frames++;
        ep_continue(d, v, raw, open_b, deep);
        if (v->t - d->ep_t0 >= D_.look_down_onset_s && d->ep_frames >= 2) {
            if (d->ep_ld_frames >= D_.look_down_share * d->ep_frames) {
                d->ep_kind = DMS_EP_LOWERED;
                d->closed = 0;
                d->lowered = 1;
                d->closure_s = 0.0;
                d->closed_frames = 0;
                d->deep_frames = 0;
            } else {
                d->ep_kind = DMS_EP_CLOSED;
                d->ep_look_down = 0;
            }
        }
    } else if (d->ep_kind == DMS_EP_CLOSED) {
        ep_continue(d, v, raw, open_b, deep);
    } else if (v->t - d->ep_ld_last >= D_.look_down_onset_s) {
        /* the lids stayed low after the look-down evidence ended: from then on it is a closure */
        d->ep_kind = DMS_EP_CLOSED;
        d->closed = 1;
        d->lowered = 0;
        d->ep_start = d->ep_ld_last;
        d->closure_s = v->t - d->ep_ld_last;
        d->closed_frames = 1;
        d->deep_frames = deep ? 1 : 0;
        d->fired[0] = d->fired[1] = d->fired[2] = 0;
        d->ep_look_down = 0;
        d->ep_min_ratio = raw / open_b;
    }
}

void dms_drowsiness_eyes(dms_drowsiness_t *d, const dms_config_t *cfg, const dms_eye_view_t *v,
                         const dms_context_t *ctx, dms_evlist_t *ev)
{
    double open_b = isfinite(v->ear_open) && v->ear_open > 0.05 ? v->ear_open : D_.ear_open_prior;
    double min_vis = cfg->quality.min_eye_visibility;
    int rr = isfinite(v->ear_r) && v->vis_r >= min_vis;
    int rl = isfinite(v->ear_l) && v->vis_l >= min_vis;
    double combined = NAN, raw = NAN;
    if (isfinite(v->head_yaw) && fabs(v->head_yaw) > D_.near_eye_yaw_deg) {
        int right_near = v->eye_w_r >= v->eye_w_l;
        if (right_near && rr) {
            combined = openness(d, v->ear_r, open_b);
            raw = v->ear_r;
        } else if (!right_near && rl) {
            combined = openness(d, v->ear_l, open_b);
            raw = v->ear_l;
        }
    } else if (rr && rl) {
        double o_r = openness(d, v->ear_r, open_b), o_l = openness(d, v->ear_l, open_b);
        if (o_r >= o_l) {
            combined = o_r;
            raw = v->ear_r;
        } else {
            combined = o_l;
            raw = v->ear_l;
        }
    } else if (rr) {
        combined = openness(d, v->ear_r, open_b);
        raw = v->ear_r;
    } else if (rl) {
        combined = openness(d, v->ear_l, open_b);
        raw = v->ear_l;
    }
    d->readable = isfinite(combined);
    d->openness = combined;
    d->look_down = v->look_down;
    d->last_p = v->closed_p;
    if (v->quality != DMS_Q_TRACKING || !d->readable || v->gap_reset) {
        reset_episode(d);
        return;
    }
    if (isfinite(v->closed_p))
        eyes_prob(d, cfg, v, combined, raw, open_b);
    else
        eyes_ear(d, cfg, v, combined, raw, open_b);
    /* a closure counts once it is confirmed (not while its onset may still turn out to be a look down) */
    d->counted_s = d->closed && d->ep_kind == DMS_EP_CLOSED && d->closed_frames >= need_frames(cfg, v->period) ? d->closure_s : 0.0;
    if (d->closed && d->counted_s > 0.0 && v->baseline && d->deep_frames >= D_.deep_share * d->closed_frames) {
        double f1 = d->ep_look_down ? dms_py_max(D_.microsleep_s, D_.look_down_min_s) : D_.microsleep_s;
        if (!d->fired[0] && d->counted_s >= f1) {
            d->fired[0] = 1;
            microsleep(d, cfg, v->t, d->ep_start, d->counted_s, "", ctx, ev);
        }
        if (!d->fired[1] && d->counted_s >= D_.sleep_s) {
            d->fired[1] = 1;
            dms_ev_push(ev, DMS_EV_SLEEP, v->t, d->ep_start, d->counted_s, "", ctx->critical_ok, 0);
        }
        if (!d->fired[2] && d->counted_s >= D_.unresponsive_s) {
            d->fired[2] = 1;
            dms_ev_push(ev, DMS_EV_UNRESPONSIVE, v->t, d->ep_start, d->counted_s, "eyes_closed", ctx->critical_ok, 1);
        }
    }
}

/* ------------------------------------------------------------------ yawns */
static void yawn_event(dms_drowsiness_t *d, double t, double t_start, double weight, const char *detail, dms_evlist_t *ev)
{
    int i = dms_ring_push(&d->yawns_r);
    d->yawns[i][0] = t;
    d->yawns[i][1] = weight;
    d->new_yawn += weight;
    dms_ev_push(ev, DMS_EV_YAWN, t, t_start, weight, detail, 0, 0);
}

static void yawn(dms_drowsiness_t *d, const dms_config_t *cfg, double t, double dt, double r, double wr, double fps,
                 dms_evlist_t *ev)
{
    if (d->y_phase == 0) {
        if (r >= D_.yawn_slow_ratio) {
            reset_yawn(d);
            d->y_phase = 1;
            d->y_open_t = t - dt;
            d->y_dir = 1;
            d->y_ext = r;
        } else {
            return;
        }
    }
    /* speech: count reversals of the mouth opening with a swing >= speech_swing */
    if (d->y_dir > 0) {
        if (r > d->y_ext) {
            d->y_ext = r;
        } else if (d->y_ext - r >= D_.speech_swing) {
            d->y_rev++;
            d->y_dir = -1;
            d->y_ext = r;
        }
    } else {
        if (r < d->y_ext) {
            d->y_ext = r;
        } else if (r - d->y_ext >= D_.speech_swing) {
            d->y_rev++;
            d->y_dir = 1;
            d->y_ext = r;
        }
    }
    if (d->y_phase == 1 && isfinite(wr) && wr >= D_.smile_width_ratio) d->y_smile = 1;
    if (r >= D_.yawn_ratio) {
        if (!isfinite(d->y_high_first)) d->y_high_first = t - dt;
        d->y_phase = 2;
        d->y_run += dt;
        if (d->y_run > d->y_best) d->y_best = d->y_run;
        d->y_high_last = t;
    } else {
        d->y_run = 0.0;
    }
    if (r < D_.yawn_slow_ratio) {
        if (isfinite(d->y_high_first)) {
            double length = t - d->y_open_t;
            int slow_ok = 1;
            if (fps >= D_.yawn_slow_min_fps)
                slow_ok = d->y_high_first - d->y_open_t >= D_.yawn_slow_s && t - d->y_high_last >= D_.yawn_slow_s;
            int speech = fps >= D_.speech_min_fps && length > 0.0 && d->y_rev / length >= D_.speech_rate_hz;
            if (d->y_best >= D_.yawn_hold_s && d->y_high_last - d->y_high_first <= D_.yawn_max_s && slow_ok && !speech && !d->y_smile)
                yawn_event(d, t, d->y_open_t, 1.0, "", ev);
        }
        reset_yawn(d);
    }
}

/* ------------------------------------------------------------------ the rest (after the gaze pipeline) */
void dms_drowsiness_rules(dms_drowsiness_t *d, const dms_config_t *cfg, double t, double dt, int quality, double mar,
                          double mouth_w, double mar_neutral, double mouth_w_neutral, double head_pitch_rel,
                          double period, int gap_reset, const dms_context_t *ctx, dms_evlist_t *ev)
{
    d->new_yawn = 0.0;
    d->new_nod = 0;
    int tracking = quality == DMS_Q_TRACKING;
    double fps = period > 0.0 ? 1.0 / period : 0.0;

    /* PERCLOS (P80) over valid, not-looking-down tracked time (an eye-closure probability, when
     * present, must agree that the eye is closed) */
    if (tracking && d->readable && !d->look_down && !d->lowered) {
        int shut = d->openness < D_.perclos_openness && d->closed && d->closure_s >= D_.perclos_min_s &&
                   !(isfinite(d->last_p) && d->last_p < D_.closed_prob);
        dms_bucketwin_add(&d->perclos_w, t, shut ? dt : 0.0, dt);
    }
    double closed_s, valid_s;
    dms_bucketwin_sums(&d->perclos_w, t, &closed_s, &valid_s);
    d->perclos = valid_s >= 0.5 * D_.perclos_window_s && fps >= D_.perclos_min_fps ? closed_s / valid_s : NAN;

    /* yawn */
    double neutral = isfinite(mar_neutral) ? mar_neutral : D_.yawn_neutral_prior;
    double ratio = isfinite(mar) ? mar / dms_py_max(neutral, D_.yawn_neutral_floor) : NAN;
    d->mouth_ratio = ratio;
    double wr = isfinite(mouth_w) && isfinite(mouth_w_neutral) && mouth_w_neutral > 0 ? mouth_w / mouth_w_neutral : NAN;
    if (!tracking || !isfinite(ratio) || gap_reset)
        reset_yawn(d);
    else
        yawn(d, cfg, t, dt, ratio, wr, fps, ev);
    d->yawn_active = d->y_phase > 0;

    /* covered yawn (hand over the mouth): head tilted back + squinting, mouth not reading open */
    if (tracking && isfinite(head_pitch_rel) && head_pitch_rel >= D_.half_yawn_pitch_deg && d->readable &&
        D_.half_yawn_openness_lo <= d->openness && d->openness <= D_.half_yawn_openness_hi &&
        (!isfinite(ratio) || ratio < D_.yawn_ratio)) {
        d->half_s += dt;
        if (d->half_s >= D_.half_yawn_hold_s && !d->half_done) {
            d->half_done = 1;
            yawn_event(d, t, t - d->half_s, 0.5, "covered", ev);
        }
    } else {
        d->half_s = 0.0;
        d->half_done = 0;
    }

    /* head nod */
    if (tracking && isfinite(head_pitch_rel)) {
        int i = dms_ring_push(&d->pitch_r);
        d->pitch_hist[i][0] = t;
        d->pitch_hist[i][1] = head_pitch_rel;
        double lo = t - dms_py_max(D_.nod_drop_s, 2.0 * NOD_SPEED_BASE_S);
        while (d->pitch_r.n > 0 && d->pitch_hist[d->pitch_r.head][0] < lo) dms_ring_pop(&d->pitch_r);
        if (isfinite(d->nod_t)) {
            d->nod_closure = dms_py_max(d->nod_closure, d->counted_s);
            if (head_pitch_rel < d->nod_low) d->nod_low = head_pitch_rel;
            /* upward speed over >= 0.1 s (frame-to-frame differences at 30-100 fps are landmark noise) */
            double speed = 0.0;
            for (int k = d->pitch_r.n - 1; k >= 0; --k) {
                const double *ph = d->pitch_hist[dms_ring_at(&d->pitch_r, k)];
                if (t - ph[0] >= NOD_SPEED_BASE_S) {
                    speed = (head_pitch_rel - ph[1]) / (t - ph[0]);
                    break;
                }
            }
            if (speed >= D_.nod_recover_dps && head_pitch_rel - d->nod_low >= 0.5 * d->nod_depth) {
                d->nods[dms_ring_push(&d->nods_r)] = t;
                d->new_nod = 1;
                dms_ev_push(ev, DMS_EV_HEAD_NOD, t, d->nod_t, d->nod_depth, "", 0, 0);
                /* (once: not when the closure itself already raised a microsleep during the nod) */
                if (d->nod_closure >= D_.nod_closure_s && !d->fired[0] && d->last_microsleep_t < d->nod_t) {
                    d->fired[0] = 1;
                    microsleep(d, cfg, t, d->nod_t, d->nod_closure, "nod", ctx, ev);
                }
                d->nod_t = NAN;
            } else if (t - d->nod_t > D_.nod_recover_s) {
                d->nod_t = NAN;
            }
        }
        if (!isfinite(d->nod_t) && head_pitch_rel <= -D_.nod_drop_deg && d->readable && d->openness < D_.nod_openness) {
            double top = -1e9;
            for (int k = 0; k < d->pitch_r.n; ++k) {
                const double *ph = d->pitch_hist[dms_ring_at(&d->pitch_r, k)];
                if (ph[0] >= t - D_.nod_drop_s && ph[1] > top) top = ph[1];
            }
            if (top - head_pitch_rel >= D_.nod_drop_deg) {
                d->nod_t = t;
                d->nod_low = head_pitch_rel;
                d->nod_depth = top - head_pitch_rel;
                d->nod_closure = d->counted_s;
            }
        }
    } else {
        dms_ring_clear(&d->pitch_r);
        d->nod_t = NAN;
    }

    /* statistics */
    while (d->blinks_r.n > 0 && d->blinks[d->blinks_r.head][0] < t - 300.0) dms_ring_pop(&d->blinks_r);
    while (d->yawns_r.n > 0 && d->yawns[d->yawns_r.head][0] < t - cfg->fatigue.yawn_window_s) dms_ring_pop(&d->yawns_r);
    while (d->nods_r.n > 0 && d->nods[d->nods_r.head] < t - cfg->fatigue.nod_window_s) dms_ring_pop(&d->nods_r);
    int n60 = 0;
    double total = 0.0;
    for (int k = 0; k < d->blinks_r.n; ++k)
        if (d->blinks[dms_ring_at(&d->blinks_r, k)][0] >= t - 60.0) n60++;
    for (int k = 0; k < d->blinks_r.n; ++k) total += d->blinks[dms_ring_at(&d->blinks_r, k)][1];
    d->blink_rate_pm = (double)n60;
    d->blink_mean_s = d->blinks_r.n ? total / d->blinks_r.n : NAN;
    double yw = 0.0;
    for (int k = 0; k < d->yawns_r.n; ++k) yw += d->yawns[dms_ring_at(&d->yawns_r, k)][1];
    d->yawns_15min = yw;
    d->nods_10min = d->nods_r.n;
}
