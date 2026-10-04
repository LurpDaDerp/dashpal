/* dms-core alert manager: the twin of dms/alert_manager.py (tiers, warm-up, advisory rate
 * limit, D4 / F3 no-return, the stop conditions, repeated-distraction advisory, shadow mode).
 * ``audible`` means "would sound": it stays set in shadow mode. */
#include "dms_core_internal.h"

#define A_ (cfg->alerts)

void dms_alerts_reset(dms_alerts_t *a)
{
    a->critical = 0;
    a->critical_start = 0.0;
    a->clear_run = 0.0;
    a->critical_pending = NAN;
    a->critical_seen_ok = 0;
    a->distraction_warning = 0;
    a->d4_deadline = NAN;
    a->fatigue_until = -1e9;
    for (int i = 0; i < DMS_EVENT_COUNT; ++i) {
        a->has_advisory[i] = 0;
        a->last_advisory[i] = 0.0;
    }
    dms_ring_init(&a->repeat_r, DMS_CAP_SHORT);
    a->has_last_voiced = 0;
    a->last_voiced_type = 0;
    a->last_voiced_t = 0.0;
}

static void voice(dms_alerts_t *a, const dms_config_t *cfg, dms_event_t *e, double t, int warmup, int ready, dms_alert_out_t *out)
{
    int tier = e->tier;
    if (tier == 0 || !e->audible) {
        e->audible = 0;
        return;
    }
    /* before the initial calibration only the eyes-closed rules (and the fatigue hold after a microsleep) sound */
    int pre_ready_audible = e->type == DMS_EV_MICROSLEEP || e->type == DMS_EV_SLEEP || e->type == DMS_EV_UNRESPONSIVE ||
                            e->type == DMS_EV_FATIGUE_DROWSY || e->type == DMS_EV_FATIGUE_SEVERE;
    if (!ready && !pre_ready_audible) {
        e->audible = 0;
        return;
    }
    /* the warm-up silences the gaze-based advisories and warnings, except D1; the tiredness alerts
     * (eye closure, yawns, nods: no gaze) and FACE_LOST (the face detector) sound during it */
    int warmup_audible = e->type == DMS_EV_LONG_GLANCE || e->type == DMS_EV_FACE_LOST || e->type == DMS_EV_FATIGUE_EARLY || e->type == DMS_EV_FATIGUE_DROWSY ||
                         e->type == DMS_EV_FATIGUE_SEVERE;
    if (warmup && (tier == 1 || tier == 2) && !warmup_audible) {
        e->audible = 0;
        return;
    }
    if (tier == 1) {
        if ((a->has_advisory[e->type] && t - a->last_advisory[e->type] < A_.advisory_repeat_s) || a->critical) {
            e->audible = 0;
            return;
        }
        a->has_advisory[e->type] = 1;
        a->last_advisory[e->type] = t;
        out->chime = 1;
    } else if (tier == 2) {
        e->clip = 1;
        if (e->type == DMS_EV_LONG_GLANCE || e->type == DMS_EV_VATS || e->type == DMS_EV_FACE_LOST) {
            a->distraction_warning = 1;
            if (!isfinite(a->d4_deadline)) a->d4_deadline = t + cfg->distraction.unresponsive_s;
            a->repeat_times[dms_ring_push(&a->repeat_r)] = t;
        } else if (e->type == DMS_EV_FATIGUE_DROWSY || e->type == DMS_EV_FATIGUE_SEVERE) {
            a->fatigue_until = t + A_.warning_beeps_s;
        }
    } else if (tier == 3) {
        e->clip = 1;
        if (!a->critical) {
            a->critical = 1;
            a->critical_start = t;
            a->clear_run = 0.0;
        }
        if (e->type != DMS_EV_UNRESPONSIVE && !isfinite(a->critical_pending)) {
            a->critical_pending = t + cfg->drowsiness.critical_return_s;
            a->critical_seen_ok = 0;
        }
    }
    a->has_last_voiced = 1;
    a->last_voiced_type = e->type;
    a->last_voiced_t = e->t;
}

static void push_and_voice(dms_alerts_t *a, const dms_config_t *cfg, dms_evlist_t *ev, int type, double t, double t_start,
                           double value, const char *detail, int audible, int clip, int warmup, int ready, dms_alert_out_t *out)
{
    dms_event_t *e = dms_ev_push(ev, type, t, t_start, value, detail, audible, clip);
    if (e) voice(a, cfg, e, t, warmup, ready, out);
}

void dms_alerts_update(dms_alerts_t *a, const dms_config_t *cfg, double t, double dt, dms_evlist_t *ev, int forward_ok,
                       int eyes_open, int warmup, int ready, const dms_context_t *ctx, dms_alert_out_t *out)
{
    out->sound = DMS_SOUND_NONE;
    out->critical_level = 0;
    out->chime = 0;
    int ok = eyes_open && (forward_ok || !ready);   /* before the initial calibration open eyes clear a critical alert */
    int n = ev->n;
    for (int tier = 3; tier >= 0; --tier)          /* sorted(events, key=-tier): stable */
        for (int i = 0; i < n; ++i)
            if (ev->ev[i].tier == tier) voice(a, cfg, &ev->ev[i], t, warmup, ready, out);

    /* D4: no forward-road gaze within 3 s of a distraction warning */
    if (isfinite(a->d4_deadline)) {
        if (forward_ok) {
            a->d4_deadline = NAN;
        } else if (t >= a->d4_deadline) {
            a->d4_deadline = NAN;
            double u = cfg->distraction.unresponsive_s;
            push_and_voice(a, cfg, ev, DMS_EV_UNRESPONSIVE, t, t - u, u, "no_return", ctx->critical_ok, 1, warmup, ready, out);
        }
    }
    /* F3: no on-road gaze (eyes open) within 3 s of a critical alert */
    if (isfinite(a->critical_pending)) {
        if (ok) {
            a->critical_seen_ok = 1;
            a->critical_pending = NAN;
        } else if (t >= a->critical_pending) {
            a->critical_pending = NAN;
            if (eyes_open) {   /* still closed: the closure rules escalate (F2 / F3) */
                double u = cfg->drowsiness.critical_return_s;
                push_and_voice(a, cfg, ev, DMS_EV_UNRESPONSIVE, t, t - u, u, "no_return", ctx->critical_ok, 1, warmup, ready, out);
            }
        }
    }

    /* stop conditions */
    if (a->distraction_warning && forward_ok) a->distraction_warning = 0;
    if (a->critical) {
        a->clear_run = ok ? a->clear_run + dt : 0.0;
        if (a->clear_run >= A_.critical_clear_s) {
            a->critical = 0;
            a->critical_pending = NAN;
        }
    }

    /* anti-annoyance 8: repetition gives one advisory line instead of louder beeps */
    while (a->repeat_r.n > 0 && a->repeat_times[a->repeat_r.head] < t - cfg->distraction.repeat_window_s) dms_ring_pop(&a->repeat_r);
    if (a->repeat_r.n >= cfg->distraction.repeat_count) {
        dms_ring_clear(&a->repeat_r);
        push_and_voice(a, cfg, ev, DMS_EV_REPEATED_DISTRACTION, t, t, (double)cfg->distraction.repeat_count, "",
                       ctx->alert_ok, 0, warmup, ready, out);
    }

    int warning_active = a->distraction_warning || t < a->fatigue_until;
    if (a->critical) {
        out->sound = DMS_SOUND_CRITICAL;
        out->critical_level = (int)dms_py_min(A_.critical_levels - 1, (double)(int)((t - a->critical_start) / A_.critical_step_s));
    } else if (warning_active) {
        out->sound = DMS_SOUND_WARNING;
    }
    if (A_.shadow_mode != 0.0) {
        out->sound = DMS_SOUND_NONE;
        out->chime = 0;
    }
}
