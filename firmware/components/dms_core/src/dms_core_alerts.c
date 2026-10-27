/* dms-core alert manager: the twin of dms/alert_manager.py (tiers, warm-up, advisory rate
 * limit, the log-only advisories, the LONG_GLANCE re-alert / VATS dedupe, D4 / F3 no-return, the
 * stop conditions incl. the 10-s distraction-warning cap and the critical stand-down when the
 * driver left, repeated-distraction advisory, the no-face sound, shadow mode).
 * No tier-1 or tier-2 alert starts while the face is out of view except the no-face alert (FACE_LOST);
 * tier 3 is never muted by this.  While the face is out of view D4 holds, and when the no-face sound is
 * wanted a pending D4 and the distraction warning end (the hand-over).  Output priority: critical,
 * no face, warning.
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
    a->warning_start = 0.0;
    a->d4_deadline = NAN;
    a->d4_return = 0.0;
    a->last_glance_t = -1e9;
    a->fatigue_until = -1e9;
    for (int i = 0; i < DMS_EVENT_COUNT; ++i) {
        a->has_advisory[i] = 0;
        a->last_advisory[i] = 0.0;
    }
    dms_ring_init(&a->repeat_r, DMS_CAP_SHORT);
    a->has_last_voiced = 0;
    a->last_voiced_type = 0;
    a->last_voiced_t = 0.0;
    a->nf_on = 0;
    a->nf_quiet_until = -1e9;
}

static void voice(dms_alerts_t *a, const dms_config_t *cfg, dms_event_t *e, double t, int warmup, int ready, int in_view,
                  dms_alert_out_t *out)
{
    int tier = e->tier;
    /* FATIGUE_EARLY / REPEATED_DISTRACTION / MONITORING_LIMITED: logged, never sounded (alerts.py LOG_ONLY) */
    int log_only = e->type == DMS_EV_FATIGUE_EARLY || e->type == DMS_EV_REPEATED_DISTRACTION || e->type == DMS_EV_MONITORING_LIMITED;
    if (tier == 0 || !e->audible || log_only) {
        e->audible = 0;
        return;
    }
    /* no tier-1 or tier-2 alert starts while the face is out of view, except the no-face alert itself */
    if (!in_view && tier < 3 && e->type != DMS_EV_FACE_LOST && e->type != DMS_EV_CAMERA_AIM) {
        e->audible = 0;
        return;
    }
    /* before the initial calibration only the eyes-closed rules (and the fatigue hold after a microsleep) and
     * FACE_LOST (no gaze needed) sound */
    int pre_ready_audible = e->type == DMS_EV_MICROSLEEP || e->type == DMS_EV_SLEEP || e->type == DMS_EV_UNRESPONSIVE ||
                            e->type == DMS_EV_FATIGUE_DROWSY || e->type == DMS_EV_FATIGUE_SEVERE || e->type == DMS_EV_FACE_LOST ||
                            e->type == DMS_EV_CAMERA_AIM;
    if (!ready && !pre_ready_audible) {
        e->audible = 0;
        return;
    }
    /* the warm-up silences the gaze-based advisories and warnings, except D1; the tiredness alerts
     * (eye closure, yawns, nods: no gaze) and FACE_LOST (the face detector) sound during it */
    int warmup_audible = e->type == DMS_EV_LONG_GLANCE || e->type == DMS_EV_FACE_LOST || e->type == DMS_EV_FATIGUE_EARLY || e->type == DMS_EV_FATIGUE_DROWSY ||
                         e->type == DMS_EV_FATIGUE_SEVERE || e->type == DMS_EV_CAMERA_AIM;   /* the camera, not the gaze */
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
        if (e->type == DMS_EV_LONG_GLANCE || e->type == DMS_EV_VATS) {   /* the distraction warnings */
            if (!isfinite(a->d4_deadline)) {
                a->d4_deadline = t + cfg->distraction.unresponsive_s;
                a->d4_return = 0.0;
            }
            a->repeat_times[dms_ring_push(&a->repeat_r)] = t;
            /* a repeat soon after a LONG_GLANCE that sounded: logged, D4 and the repeat counter armed, no sound */
            if ((e->type == DMS_EV_LONG_GLANCE && t - a->last_glance_t < cfg->distraction.realert_min_s) ||
                (e->type == DMS_EV_VATS && t - a->last_glance_t < cfg->distraction.vats_after_glance_s)) {
                e->audible = 0;
                return;
            }
            a->distraction_warning = 1;
            a->warning_start = t;
            if (e->type == DMS_EV_LONG_GLANCE) a->last_glance_t = t;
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
                           double value, const char *detail, int audible, int clip, int warmup, int ready, int in_view,
                           dms_alert_out_t *out)
{
    dms_event_t *e = dms_ev_push(ev, type, t, t_start, value, detail, audible, clip);
    if (e) voice(a, cfg, e, t, warmup, ready, in_view, out);
}

void dms_alerts_update(dms_alerts_t *a, const dms_config_t *cfg, double t, double dt, dms_evlist_t *ev, int forward_ok,
                       int eyes_open, int warmup, int ready, double face_gone_s, int in_view, int no_face, int nf_moving,
                       double absent_s, const dms_context_t *ctx, dms_alert_out_t *out)
{
    out->sound = DMS_SOUND_NONE;
    out->critical_level = 0;
    out->chime = 0;
    int ok = eyes_open && (forward_ok || !ready);   /* before the initial calibration open eyes clear a critical alert */
    int n = ev->n;
    for (int tier = 3; tier >= 0; --tier)          /* sorted(events, key=-tier): stable */
        for (int i = 0; i < n; ++i)
            if (ev->ev[i].tier == tier) voice(a, cfg, &ev->ev[i], t, warmup, ready, in_view, out);

    /* the hand-over: when the no-face sound is wanted (moving, at the warnings' speed gate), it replaces a pending D4
     * and the distraction warning */
    if (no_face && nf_moving) {
        a->distraction_warning = 0;
        a->d4_deadline = NAN;
    }
    /* D4: no forward-road gaze within 5 s of a distraction warning (a return of unresponsive_return_s cancels it;
     * shorter returns between looks away do not); the car known to have stopped cancels it too.  While the face is
     * out of view it holds: it fires on the face's return if the gaze is still off the road.  An absence of
     * face_gone_stop_s drops it, whatever the speed meanwhile, so it never fires minutes later on the driver
     * getting back in: moving with a live phone the hand-over above ended it at face_lost_s, so a hold this long
     * means the phone gave no live speed (none, or gone - a speed it left held, or one known before a disconnect,
     * proves nothing about now) or the car never moved (the driver left). */
    if (isfinite(a->d4_deadline)) {
        if (ctx->stopped) {
            a->d4_deadline = NAN;
        } else if (forward_ok) {
            a->d4_return += dt;
            if (a->d4_return >= cfg->distraction.unresponsive_return_s) a->d4_deadline = NAN;
        } else if (!in_view) {
            a->d4_return = 0.0;
            if (absent_s >= A_.face_gone_stop_s) a->d4_deadline = NAN;
        } else {
            a->d4_return = 0.0;
            if (t >= a->d4_deadline) {
                double t0 = a->d4_deadline - cfg->distraction.unresponsive_s;   /* the warning */
                a->d4_deadline = NAN;
                push_and_voice(a, cfg, ev, DMS_EV_UNRESPONSIVE, t, t0, t - t0, "no_return", ctx->critical_ok, 1, warmup, ready,
                               in_view, out);
            }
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
                push_and_voice(a, cfg, ev, DMS_EV_UNRESPONSIVE, t, t - u, u, "no_return_critical", ctx->critical_ok, 1, warmup,
                               ready, in_view, out);
            }
        }
    }

    /* stop conditions */
    if (a->distraction_warning && (forward_ok || ctx->stopped)) a->distraction_warning = 0;
    if (a->critical) {
        a->clear_run = ok ? a->clear_run + dt : 0.0;
        if (a->clear_run >= A_.critical_clear_s) {
            a->critical = 0;
            a->critical_pending = NAN;
        } else if (face_gone_s >= A_.face_gone_stop_s) {
            /* the driver left the car (no known speed >= 10 km/h since the face went): stand down, logged */
            a->critical = 0;
            a->critical_pending = NAN;
            a->distraction_warning = 0;
            a->d4_deadline = NAN;
            dms_ev_push(ev, DMS_EV_CRITICAL_STAND_DOWN, t, t - face_gone_s, face_gone_s, "face_gone", 0, 0);
        }
    }

    /* anti-annoyance 8: repetition gives one advisory line instead of louder beeps */
    while (a->repeat_r.n > 0 && a->repeat_times[a->repeat_r.head] < t - cfg->distraction.repeat_window_s) dms_ring_pop(&a->repeat_r);
    if (a->repeat_r.n >= cfg->distraction.repeat_count) {
        dms_ring_clear(&a->repeat_r);
        push_and_voice(a, cfg, ev, DMS_EV_REPEATED_DISTRACTION, t, t, (double)cfg->distraction.repeat_count, "",
                       ctx->alert_ok, 0, warmup, ready, in_view, out);
    }

    /* the no-face sound: wanted while the face is out of view and the car moving at the warnings' speed gate; once
     * stopped, quiet for no_face_restart_s (a sound already on is never held on by this) */
    int want = no_face && nf_moving;
    if (want && !a->nf_on && t < a->nf_quiet_until) want = 0;
    if (a->nf_on && !want) a->nf_quiet_until = t + A_.no_face_restart_s;
    a->nf_on = want;

    /* a distraction warning sounds at most warning_max_s (D4 keeps its own deadline) */
    int warning_active = (a->distraction_warning && t - a->warning_start < A_.warning_max_s) || t < a->fatigue_until;
    if (a->critical) {
        out->sound = DMS_SOUND_CRITICAL;
        out->critical_level = (int)dms_py_min(A_.critical_levels - 1, (double)(int)((t - a->critical_start) / A_.critical_step_s));
    } else if (a->nf_on) {
        out->sound = DMS_SOUND_NO_FACE;
    } else if (warning_active) {
        out->sound = DMS_SOUND_WARNING;
    }
    if (A_.shadow_mode != 0.0) {
        out->sound = DMS_SOUND_NONE;
        out->chime = 0;
    }
}
