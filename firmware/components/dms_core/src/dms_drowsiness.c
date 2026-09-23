#include "dms_drowsiness.h"

#include <math.h>
#include <string.h>

void dms_drowsy_init(dms_drowsy_t *d) { dms_drowsy_reset(d); }

void dms_drowsy_reset(dms_drowsy_t *d)
{
    memset(d, 0, sizeof *d);
    d->max_dt = DMS_FRONT_END_MAX_DT_S;
    dms_hist1d_init(&d->ear_hist, DMS_DROWSINESS_EAR_HIST_LO, DMS_DROWSINESS_EAR_HIST_HI, DMS_DROWSINESS_EAR_HIST_BIN, DMS_DROWSINESS_EAR_WINDOW_S);
    dms_hist1d_init(&d->closed_hist, DMS_DROWSINESS_EAR_HIST_LO, DMS_DROWSINESS_EAR_HIST_HI, DMS_DROWSINESS_EAR_HIST_BIN, DMS_DROWSINESS_EAR_CLOSED_WINDOW_S);
    dms_hist1d_init(&d->pitch_hist, -90.0f, 90.0f, 1.0f, DMS_DROWSINESS_NOD_BASELINE_WINDOW_S);
    dms_ecount_init(&d->microsleeps, DMS_DROWSINESS_SCORE_WINDOW_S, d->microsleep_times, DMS_DR_COUNT_CAP);
    d->slow_blink_last = -1e9;
    dms_twin_init(&d->perclos, DMS_DROWSINESS_PERCLOS_WINDOW_S, 2, d->perclos_ts, d->perclos_vals, DMS_DR_PERCLOS_CAP);
    dms_bucket_init(&d->perclos_long_sum, DMS_DROWSINESS_PERCLOS_LONG_WINDOW_S, DMS_DROWSINESS_PERCLOS_LONG_BUCKET_S);
    dms_ecount_init(&d->yawns, DMS_DROWSINESS_YAWN_WINDOW_S, d->yawn_times, DMS_DR_COUNT_CAP);
    dms_ecount_init(&d->yawns_score, DMS_DROWSINESS_SCORE_WINDOW_S, d->yawn_score_times, DMS_DR_COUNT_CAP);
    d->frequent_yawn_last = -1e9;
    dms_ecount_init(&d->nods, DMS_DROWSINESS_NOD_WINDOW_S, d->nod_times, DMS_DR_COUNT_CAP);
    d->level = DMS_LEVEL_ALERT;
    d->level_last_event = -1e9;
}

static void baselines(dms_drowsy_t *d, float *ear_open, float *ear_closed)
{
    float q;
    if (!dms_hist1d_quantile(&d->ear_hist, DMS_DROWSINESS_EAR_OPEN_PERCENTILE / 100.0f, &q)) q = DMS_DROWSINESS_EAR_OPEN_PRIOR;
    if (d->ear_seen_s < DMS_DROWSINESS_EAR_SEED_S) q = dms_maxf(q, DMS_DROWSINESS_EAR_OPEN_PRIOR);
    float open = dms_maxf(q, DMS_DROWSINESS_EAR_OPEN_FLOOR);
    float closed = DMS_DROWSINESS_EAR_CLOSED_RATIO * open;
    if (dms_hist1d_mass(&d->closed_hist) >= DMS_DROWSINESS_EAR_CLOSED_MIN_MASS) {
        float observed;
        if (dms_hist1d_quantile(&d->closed_hist, 0.02f, &observed)) closed = dms_clampf(observed, 0.0f, DMS_DROWSINESS_EAR_CLOSED_MAX_RATIO * open);
    }
    *ear_open = open;
    *ear_closed = closed;
}

static void blink_push(dms_drowsy_t *d, double t, float dur)
{
    if (d->blink_count == DMS_DR_BLINK_CAP) { d->blink_head = (d->blink_head + 1) % DMS_DR_BLINK_CAP; d->blink_count--; }
    int slot = (d->blink_head + d->blink_count) % DMS_DR_BLINK_CAP;
    d->blink_t[slot] = t;
    d->blink_dur[slot] = dur;
    d->blink_count++;
}

static void blink_stats(dms_drowsy_t *d, double t, float *rate, float *mean, int *long_count)
{
    while (d->blink_count > 0 && d->blink_t[d->blink_head] < t - (double)DMS_DROWSINESS_BLINK_WINDOW_S) {
        d->blink_head = (d->blink_head + 1) % DMS_DR_BLINK_CAP;
        d->blink_count--;
    }
    int n = d->blink_count;
    double elapsed = DMS_DROWSINESS_BLINK_WINDOW_S;
    if (d->has_t_first) {
        double e = t - d->t_first;
        if (e < 1e-6) e = 1e-6;
        if (e < elapsed) elapsed = e;
    }
    *rate = elapsed >= (double)DMS_DROWSINESS_BLINK_RATE_MIN_ELAPSED_S ? (float)(60.0 * n / elapsed) : 0.0f;
    float sum = 0.0f;
    int lc = 0;
    for (int i = 0; i < n; ++i) {
        float dur = d->blink_dur[(d->blink_head + i) % DMS_DR_BLINK_CAP];
        sum += dur;
        if (dur > DMS_DROWSINESS_LONG_BLINK_S) lc++;
    }
    *mean = n ? sum / (float)n : 0.0f;
    *long_count = lc;
}

static void end_closure(dms_drowsy_t *d, double t, dms_events_t *events, int counted)
{
    float duration = (float)(t - d->closure_start);
    if (counted && !d->closure_ignored) {
        if (duration >= DMS_DROWSINESS_BLINK_MIN_S && duration <= DMS_DROWSINESS_BLINK_MAX_S) {
            blink_push(d, t, duration);
            dms_events_push(events, DMS_EVENT_BLINK, t, d->closure_start, duration, "", 1);
            /* the closed-eye level is learned from blinks only */
            for (int i = 0; i < d->closure_nreads; ++i) dms_hist1d_add(&d->closed_hist, d->closure_reads[i], t, 1.0f);
        } else if (duration > DMS_DROWSINESS_BLINK_MAX_S) {
            blink_push(d, t, duration);   /* a prolonged closure also counts as a (long) blink for the statistics */
        }
    }
    d->closure_active = 0;
    d->closure_ignored = 0;
    d->closure_prolonged_sent = d->closure_alert_sent = d->closure_microsleep_sent = d->closure_sleep_sent = d->closure_eyes_closed_sent = 0;
}

static void level_event(dms_events_t *events, dms_drowsy_level_t level, double t, float score, const char *detail)
{
    dms_events_push(events, level == DMS_LEVEL_SEVERE ? DMS_EVENT_SEVERE_DROWSY : DMS_EVENT_DROWSY, t,
                    t - (double)DMS_DROWSINESS_PERCLOS_WINDOW_S, score, detail, 1);
}

void dms_drowsy_update(dms_drowsy_t *d, double t, const dms_features_t *feat, const float *head_turn_deg,
                       const float *head_pitch_dev, dms_events_t *events, dms_drowsy_state_t *st)
{
    double raw_dt = d->has_t_prev ? t - d->t_prev : 0.0;
    if (raw_dt < 0.0) raw_dt = 0.0;
    float dt = dms_clampf((float)raw_dt, 0.0f, d->max_dt);
    double dt_d = raw_dt < (double)d->max_dt ? raw_dt : (double)d->max_dt;   /* double copy for the long accumulators */
    float gap_limit = dms_maxf(DMS_DROWSINESS_STREAM_GAP_S, DMS_DROWSINESS_STREAM_GAP_FACTOR * (d->has_dt_typical ? d->dt_typical : 0.0f));
    int gap = d->has_t_prev && raw_dt > (double)gap_limit;
    if (d->has_t_prev && !gap && raw_dt > 0.0) {
        d->dt_typical = d->has_dt_typical ? 0.9f * d->dt_typical + 0.1f * (float)raw_dt : (float)raw_dt;
        d->has_dt_typical = 1;
    }
    d->t_prev = t;
    d->has_t_prev = 1;
    if (!d->has_t_first) { d->has_t_first = 1; d->t_first = t; }
    if (gap) {
        /* unknown state across the gap: drop every running episode silently */
        if (d->closure_active) { d->closure_ignored = 1; end_closure(d, t, events, 0); }
        d->yawn_active = 0;
        d->nod_drop_active = 0;
        d->pitch_head = d->pitch_count = 0;
    }
    int head_turned = head_turn_deg && *head_turn_deg > DMS_DROWSINESS_CLOSURE_HEAD_TURN_DEG;
    int head_down = head_pitch_dev && isfinite(*head_pitch_dev) && *head_pitch_dev <= -DMS_ATTENTION_LOOK_DOWN_DEG;
    float ear_read = isfinite(feat->ear_near) ? feat->ear_near : feat->ear;
    int ear_ok = feat->face_present && isfinite(ear_read);
    /* look-down guard: lowered lids while looking down neither start a closure nor count for
     * PERCLOS; a closure that began at the baseline pose keeps running (nodding off) ... */
    if (d->closure_active && head_down && t - d->closure_start < (double)DMS_DROWSINESS_PROLONGED_CLOSURE_S) {
        /* ... unless it is younger than its first event: the eyes lead the head (and the pitch
         * arrives one frame late), so lids that dropped just before the head were a look down */
        d->closure_ignored = 1;
        end_closure(d, t, events, 0);
    }
    int usable = ear_ok && !head_turned && (d->closure_active || !head_down);

    /* ---- eye closure ---- */
    float openness = NAN, ear_open = 0.0f, ear_closed = 0.0f;
    int has_baselines = 0;
    if (ear_ok) {
        /* long closures and lowered lids must not drag the open-eye baseline down */
        if (!d->closure_active && !head_down) dms_hist1d_add(&d->ear_hist, ear_read, t, 1.0f);
        d->ear_seen_s += dt;
        baselines(d, &ear_open, &ear_closed);
        has_baselines = 1;
        float span = ear_open - ear_closed;
        if (span < 1e-6f) span = 1e-6f;
        openness = dms_clampf((ear_read - ear_closed) / span, 0.0f, 1.0f);
    }
    if (usable) {
        float closed = openness < DMS_DROWSINESS_PERCLOS_CLOSED ? 1.0f : 0.0f;
        float vals[2] = {closed, 1.0f};
        dms_twin_push(&d->perclos, t, vals, dt);
        dms_bucket_push(&d->perclos_long_sum, t, (double)closed * dt_d, dt_d);
        if (d->closure_active) {
            if (openness > DMS_DROWSINESS_CLOSE_EXIT) end_closure(d, t, events, 1);
        } else if (openness < DMS_DROWSINESS_CLOSE_ENTER) {
            d->closure_active = 1;
            d->closure_start = t;
            d->closure_frames = 0;
            d->closure_deep_frames = 0;
            d->closure_nreads = 0;
            d->closure_ignored = 0;
            d->closure_next_repeat = DMS_DROWSINESS_MICROSLEEP_S + DMS_DROWSINESS_MICROSLEEP_REPEAT_S;
        }
        if (d->closure_active) {
            if (d->closure_nreads < DMS_DR_CLOSURE_READS_CAP) d->closure_reads[d->closure_nreads++] = ear_read;
            d->closure_frames++;
            if (openness < DMS_DROWSINESS_PERCLOS_CLOSED) d->closure_deep_frames++;
            /* deep closure (P80 / BERN ">= 80 % closed"): lowered lids hovering near close_enter do not escalate */
            int deep = (double)d->closure_deep_frames >= (double)DMS_DROWSINESS_CLOSURE_DEEP_FRACTION * (double)d->closure_frames;
            float duration = (float)(t - d->closure_start);
            int low_rate = d->has_dt_typical && d->dt_typical > DMS_DROWSINESS_BLINK_MAX_S;
            if (low_rate && d->closure_frames < DMS_DROWSINESS_CLOSURE_MIN_FRAMES_LOW_RATE) duration = 0.0f;   /* one or two closed frames seconds apart are blinks */
            if (duration >= DMS_DROWSINESS_PROLONGED_CLOSURE_S && !d->closure_prolonged_sent) {
                d->closure_prolonged_sent = 1;
                dms_events_push(events, DMS_EVENT_PROLONGED_CLOSURE, t, d->closure_start, duration, "", 0);
            }
            if (duration >= DMS_DROWSINESS_PROLONGED_CLOSURE_ALERT_S && !d->closure_alert_sent) {
                d->closure_alert_sent = 1;
                dms_events_push(events, DMS_EVENT_PROLONGED_CLOSURE, t, d->closure_start, duration, "alert", 0);
            }
            if (duration >= DMS_DROWSINESS_MICROSLEEP_S && deep && !d->closure_microsleep_sent) {
                d->closure_microsleep_sent = 1;
                dms_ecount_push(&d->microsleeps, t);
                /* a microsleep confirmed late (the closure deepened slowly) repeats from its own time */
                d->closure_next_repeat = dms_maxf(d->closure_next_repeat, duration + DMS_DROWSINESS_MICROSLEEP_REPEAT_S);
                dms_events_push(events, DMS_EVENT_MICROSLEEP, t, d->closure_start, duration, "", 1);
            } else if (d->closure_microsleep_sent && deep && duration >= d->closure_next_repeat) {
                d->closure_next_repeat += DMS_DROWSINESS_MICROSLEEP_REPEAT_S;
                dms_events_push(events, DMS_EVENT_MICROSLEEP, t, d->closure_start, duration, "repeat", 1);
            }
            if (duration >= DMS_DROWSINESS_SLEEP_S && deep && !d->closure_sleep_sent) {
                d->closure_sleep_sent = 1;
                dms_events_push(events, DMS_EVENT_SLEEP, t, d->closure_start, duration, "", 1);
            }
            if (duration >= DMS_DROWSINESS_EYES_CLOSED_S && deep && !d->closure_eyes_closed_sent) {
                d->closure_eyes_closed_sent = 1;
                dms_events_push(events, DMS_EVENT_EYES_CLOSED, t, d->closure_start, duration, "", 1);
            }
        }
    } else if (d->closure_active) {
        /* the eyes stopped being measurable: the closure cannot be scored, drop it without a blink event */
        d->closure_ignored = 1;
        end_closure(d, t, events, 0);
    }

    float rate, mean_dur;
    int long_count;
    blink_stats(d, t, &rate, &mean_dur, &long_count);
    if (d->has_dt_typical && d->dt_typical > DMS_DROWSINESS_BLINK_MAX_S) { rate = 0.0f; mean_dur = 0.0f; long_count = 0; }
    if (d->blink_count >= DMS_DROWSINESS_SLOW_BLINK_MIN_COUNT && mean_dur > DMS_DROWSINESS_SLOW_BLINK_MEAN_S
        && t - d->slow_blink_last >= (double)DMS_DROWSINESS_SLOW_BLINK_REPEAT_S) {
        d->slow_blink_last = t;
        dms_events_push(events, DMS_EVENT_SLOW_BLINKS, t, t - (double)DMS_DROWSINESS_BLINK_WINDOW_S, mean_dur, "", 1);
    }

    /* ---- PERCLOS (60 s) and the long-window PERCLOS (180 s, 1-s buckets) ---- */
    dms_twin_expire(&d->perclos, t);
    float usable_s = dms_twin_total(&d->perclos, 1);
    int has_perclos = usable_s > 0.0f;
    float perclos = has_perclos ? dms_twin_total(&d->perclos, 0) / usable_s : 0.0f;
    int perclos_valid = usable_s >= DMS_DROWSINESS_PERCLOS_MIN_USABLE_S;
    double closed_long_s, usable_long_s;
    dms_bucket_totals(&d->perclos_long_sum, t, &closed_long_s, &usable_long_s);
    int perclos_long_valid = usable_long_s >= (double)DMS_DROWSINESS_PERCLOS_LONG_MIN_USABLE_S;
    float perclos_long = perclos_long_valid ? (float)(closed_long_s / usable_long_s) : -1.0f;

    /* ---- yawns ---- */
    int mar_ok = feat->face_present && isfinite(feat->mar);
    if (mar_ok && feat->mar > DMS_DROWSINESS_YAWN_MAR) {
        if (!d->yawn_active) { d->yawn_active = 1; d->yawn_start = t; d->yawn_sent = 0; }
    } else if (d->yawn_active && (!mar_ok || feat->mar < DMS_DROWSINESS_YAWN_MAR_EXIT || (!d->yawn_sent && feat->mar <= DMS_DROWSINESS_YAWN_MAR))) {
        d->yawn_active = 0;
    }
    if (d->yawn_active) {
        float duration = (float)(t - d->yawn_start);
        if (duration > DMS_DROWSINESS_YAWN_MAX_S) {
            d->yawn_active = 0;
        } else if (duration >= DMS_DROWSINESS_YAWN_MIN_S && !d->yawn_sent) {
            d->yawn_sent = 1;
            dms_ecount_push(&d->yawns, t);
            dms_ecount_push(&d->yawns_score, t);
            dms_events_push(events, DMS_EVENT_YAWN, t, d->yawn_start, duration, "", 1);
            int n = dms_ecount_count(&d->yawns, t);
            if (n >= DMS_DROWSINESS_YAWN_COUNT && t - d->frequent_yawn_last >= (double)DMS_DROWSINESS_FREQUENT_YAWN_REPEAT_S) {
                d->frequent_yawn_last = t;
                dms_events_push(events, DMS_EVENT_FREQUENT_YAWNING, t, d->yawn_start, (float)n, "", d->level != DMS_LEVEL_ALERT);
            }
        }
    }

    /* ---- head nods (a head drop with closed eyes) ---- */
    if (feat->face_present && isfinite(feat->head_pitch)) {
        dms_hist1d_add(&d->pitch_hist, feat->head_pitch, t, 1.0f);
        float baseline;
        int has_baseline = dms_hist1d_median(&d->pitch_hist, &baseline);
        if (d->pitch_count == DMS_DR_PITCH_CAP) { d->pitch_head = (d->pitch_head + 1) % DMS_DR_PITCH_CAP; d->pitch_count--; }
        int slot = (d->pitch_head + d->pitch_count) % DMS_DR_PITCH_CAP;
        d->pitch_t[slot] = t;
        d->pitch_v[slot] = feat->head_pitch;
        d->pitch_count++;
        double keep = dms_maxf(DMS_DROWSINESS_NOD_DROP_S, DMS_DROWSINESS_NOD_RECOVER_S);
        while (d->pitch_count > 0 && d->pitch_t[d->pitch_head] < t - keep) { d->pitch_head = (d->pitch_head + 1) % DMS_DR_PITCH_CAP; d->pitch_count--; }
        if (has_baseline) {
            float near = baseline - DMS_DROWSINESS_NOD_NEAR_DEG;
            int dropped = feat->head_pitch <= baseline - DMS_DROWSINESS_NOD_DROP_DEG;
            /* a nod is a head drop with closed eyes: an open-eye dip (cluster glance) is not one */
            int eyes_shut = d->closure_active || (isfinite(openness) && openness < DMS_DROWSINESS_CLOSE_ENTER);
            if (!d->nod_drop_active) {
                int any = 0;
                for (int i = 0; i < d->pitch_count && !any; ++i) {
                    int k = (d->pitch_head + i) % DMS_DR_PITCH_CAP;
                    if (d->pitch_t[k] >= t - (double)DMS_DROWSINESS_NOD_DROP_S && d->pitch_v[k] >= near) any = 1;
                }
                if (dropped && any) {
                    d->nod_drop_active = 1;
                    d->nod_drop_t = t;
                    d->nod_closed_s = eyes_shut ? dt_d : 0.0;
                }
            } else {
                if (eyes_shut) d->nod_closed_s += dt_d;
                if (feat->head_pitch >= near) {
                    if (t - d->nod_drop_t <= (double)DMS_DROWSINESS_NOD_RECOVER_S && d->nod_closed_s >= (double)DMS_DROWSINESS_NOD_MIN_CLOSED_S) {
                        dms_ecount_push(&d->nods, t);
                        dms_events_push(events, DMS_EVENT_HEAD_NOD, t, d->nod_drop_t, (float)(t - d->nod_drop_t), "", 1);
                    }
                    d->nod_drop_active = 0;
                } else if (t - d->nod_drop_t > (double)DMS_DROWSINESS_NOD_RECOVER_S) {
                    d->nod_drop_active = 0;   /* stayed down: HEAD_DOWN territory, not a nod */
                }
            }
        }
    } else {
        d->nod_drop_active = 0;
    }

    /* ---- score and level ---- */
    int n_blinks = d->blink_count;
    float long_share = n_blinks >= DMS_DROWSINESS_SLOW_BLINK_MIN_COUNT ? (float)long_count / (float)n_blinks : 0.0f;
    int p60_ok = perclos_valid && has_perclos;
    float score = 0.0f;
    /* both windows must agree: one bad minute (awake LBW driver: 60-s PERCLOS 0.189) is not drowsiness */
    if (p60_ok && perclos_long_valid) score += DMS_DROWSINESS_SCORE_PERCLOS_GAIN * (perclos < perclos_long ? perclos : perclos_long);
    score += DMS_DROWSINESS_SCORE_LONG_BLINK_SHARE * long_share;
    score += DMS_DROWSINESS_SCORE_YAWN * (float)dms_ecount_count(&d->yawns_score, t);
    score += DMS_DROWSINESS_SCORE_NOD * (float)dms_ecount_count(&d->nods, t);
    { int nm = dms_ecount_count(&d->microsleeps, t) - 1; score += DMS_DROWSINESS_SCORE_MICROSLEEP * (float)(nm > 0 ? nm : 0); }
    score = dms_clampf(score, 0.0f, 100.0f);
    int raw_drowsy = (p60_ok && perclos >= DMS_DROWSINESS_PERCLOS_DROWSY && perclos_long_valid && perclos_long >= DMS_DROWSINESS_PERCLOS_LONG_DROWSY)
                     || score >= DMS_DROWSINESS_SCORE_DROWSY;
    int raw_severe = (p60_ok && perclos >= DMS_DROWSINESS_PERCLOS_SEVERE) || score >= DMS_DROWSINESS_SCORE_SEVERE;
    /* level with hysteresis: rises at once; falls one step after the current level's entry
     * condition has been false for level_recovery_s AND the exit thresholds are met */
    dms_drowsy_level_t level = d->level;
    int risen = 0;
    if (raw_severe && level != DMS_LEVEL_SEVERE) { level = DMS_LEVEL_SEVERE; risen = 1; }
    else if (raw_drowsy && level == DMS_LEVEL_ALERT) { level = DMS_LEVEL_DROWSY; risen = 1; }
    if (risen) {
        if (d->level == DMS_LEVEL_ALERT) d->episode_start = t;
        d->level_calm_active = 0;
        d->level_last_event = t;
        level_event(events, level, t, score, "");
    } else if (level != DMS_LEVEL_ALERT) {
        int holds = level == DMS_LEVEL_SEVERE ? raw_severe : raw_drowsy;
        if (holds) {
            d->level_calm_active = 0;
            if (t - d->level_last_event >= (double)DMS_DROWSINESS_DROWSY_REPEAT_S) {   /* repeat only while the evidence persists */
                d->level_last_event = t;
                level_event(events, level, t, score, "repeat");
            }
        } else {
            if (!d->level_calm_active) { d->level_calm_active = 1; d->level_calm_since = t; }
            if (t - d->level_calm_since >= (double)DMS_DROWSINESS_LEVEL_RECOVERY_S) {
                if (level == DMS_LEVEL_SEVERE) {
                    if ((!p60_ok || perclos < DMS_DROWSINESS_PERCLOS_SEVERE_EXIT) && score < DMS_DROWSINESS_SCORE_SEVERE_EXIT) {
                        level = DMS_LEVEL_DROWSY;   /* no new warning on the way down; DROWSY repeats only while raw_drowsy holds */
                        if (raw_drowsy) { d->level_calm_active = 0; }
                        else { d->level_calm_active = 1; d->level_calm_since = t; }
                    }
                } else if ((!perclos_long_valid || perclos_long < DMS_DROWSINESS_PERCLOS_RECOVER) && score < DMS_DROWSINESS_SCORE_DROWSY_EXIT) {
                    level = DMS_LEVEL_ALERT;
                    d->level_calm_active = 0;
                    dms_events_push(events, DMS_EVENT_DROWSINESS_RECOVERED, t, d->episode_start, (float)(t - d->episode_start), "", 1);
                }
            }
        }
    }
    d->level = level;

    memset(st, 0, sizeof *st);
    st->openness = openness;
    st->eyes_open = !isfinite(openness) || openness >= DMS_DROWSINESS_EYES_OPEN_THRESHOLD;
    st->has_baselines = has_baselines;
    st->ear_open = ear_open;
    st->ear_closed = ear_closed;
    st->closure_active = d->closure_active;
    st->closure_duration_s = d->closure_active ? (float)(t - d->closure_start) : 0.0f;
    st->blink_rate_per_min = rate;
    st->blink_mean_duration_s = mean_dur;
    st->long_blink_count = long_count;
    st->perclos_valid = perclos_valid;
    st->perclos = perclos_valid ? perclos : -1.0f;
    st->perclos_long_valid = perclos_long_valid;
    st->perclos_long = perclos_long;
    st->yawn_active = d->yawn_active;
    st->yawn_count_window = dms_ecount_count(&d->yawns, t);
    st->nod_count_window = dms_ecount_count(&d->nods, t);
    st->score = score;
    st->level = level;
}
