/* Output adapter (dms/adapter.py): BLE events with tier / audible / detail, the continuous sound, the advisory chime, the
 * critical level and the no-face rules, with DashPal 3.6's alert-manager semantics. */
#include "dms_internal.h"

static const dms_cfg_adapter_t *AC(const dms_engine_t *e) { return &e->c.adapter; }

int ev_tier(int id)
{
    switch (id) {
    case DMS_EV_MICROSLEEP:
    case DMS_EV_SLEEP:
    case DMS_EV_UNRESPONSIVE: return 3;
    case DMS_EV_LONG_GLANCE:
    case DMS_EV_VATS:
    case DMS_EV_FACE_LOST: return 2;
    case DMS_EV_FATIGUE_DROWSY:
    case DMS_EV_CAMERA_AIM:
    case DMS_EV_MONITORING_LIMITED: return 1;
    default: return 0;
    }
}

int ev_detail_code(int id, int detail)
{
    if (id == DMS_EV_UNRESPONSIVE && detail == DMS_DETAIL_NO_RETURN) return 1;
    if (id == DMS_EV_UNRESPONSIVE && detail == DMS_DETAIL_EYES_CLOSED) return 2;
    if (id == DMS_EV_UNRESPONSIVE && detail == DMS_DETAIL_NO_RETURN_CRITICAL) return 3;
    if (id == DMS_EV_CRITICAL_STAND_DOWN && detail == DMS_DETAIL_FACE_GONE) return 5;
    return 0;
}

void ev_make(dms_event_t *ev, int id, double t, double t_start, double value, int detail, int audible)
{
    memset(ev, 0, sizeof *ev);
    ev->id = (uint8_t)id;
    ev->t = t;
    ev->t_start = t_start;
    ev->value = value;
    ev->detail = (uint16_t)detail;
    ev->audible = (uint8_t)(audible ? 1 : 0);
    ev->tier = (uint8_t)ev_tier(id);
    ev->detail_code = (uint8_t)ev_detail_code(id, detail);
}

void ad_reset(dms_engine_t *e)
{
    adapter_t *a = &e->ad;
    memset(a, 0, sizeof *a);
    a->alert_ok = 1;
    a->move_start_t = NAN;
    a->move_last_kmh = NAN;
    a->nf_quiet_until = -1e9;
    a->critical_pending = NAN;
    a->last_glance_t = -1e9;
}

int ad_context(dms_engine_t *e, double t, double dt, double speed_kmh, double phone_live)
{
    adapter_t *a = &e->ad;
    const dms_cfg_adapter_t *c = AC(e);
    int known = isfinite(speed_kmh);
    double v = known ? (speed_kmh > 0.0 ? speed_kmh : 0.0) : INFINITY;
    if (v >= c->alert_gate_on_kmh) {
        a->alert_ok = 1;
        a->alert_low_s = 0.0;
    } else if (a->alert_ok) {
        a->alert_low_s = v < c->alert_gate_off_kmh ? a->alert_low_s + dt : 0.0;
        if (a->alert_low_s >= c->alert_gate_off_hold_s - 1e-9) {
            a->alert_ok = 0;
            a->alert_low_s = 0.0;
        }
    }
    int stationary = known && v < c->stationary_kmh;
    a->stop_s = stationary ? a->stop_s + dt : 0.0;
    a->stopped = stationary && a->stop_s >= c->stop_hold_s - 1e-9;
    int phone_gone = isfinite(phone_live) && phone_live < 0.5;
    if (phone_gone) {
        a->nf_moving = 0;
        a->speed_unknown_s = 0.0;
        a->move_start_t = NAN;
        a->move_readings = 0;
    } else if (known) {
        a->speed_unknown_s = 0.0;
        if (!stationary) {
            if (!a->nf_moving) {
                if (!isfinite(a->move_start_t)) {
                    a->move_start_t = t;
                    a->move_readings = 1;
                } else if (speed_kmh != a->move_last_kmh) {
                    a->move_readings++;
                }
                double held = t - a->move_start_t;
                if ((held >= c->no_face_move_hold_s - 1e-9 && a->move_readings >= c->no_face_move_readings) || held >= c->no_face_move_hold_max_s - 1e-9) {
                    a->nf_moving = 1;
                    a->move_start_t = NAN;
                    a->move_readings = 0;
                }
            }
        } else {
            a->move_start_t = NAN;
            a->move_readings = 0;
            if (a->stopped) a->nf_moving = 0;
        }
    } else {
        a->move_start_t = NAN;
        a->move_readings = 0;
        a->speed_unknown_s += dt;
        if (a->speed_unknown_s >= c->no_face_unknown_s - 1e-9) a->nf_moving = 0;
    }
    a->move_last_kmh = speed_kmh;
    a->nf_sound_now = a->nf_moving && a->alert_ok;
    return a->nf_sound_now;
}

static int is_dist_warning(int id) { return id == DMS_EV_LONG_GLANCE || id == DMS_EV_VATS; }
static int pre_ready_audible(int id) { return id == DMS_EV_MICROSLEEP || id == DMS_EV_SLEEP || id == DMS_EV_UNRESPONSIVE || id == DMS_EV_CAMERA_AIM; }

static void voice(dms_engine_t *e, dms_event_t *ev, double t, int ready, int in_view, int *chime)
{
    adapter_t *a = &e->ad;
    const dms_cfg_adapter_t *c = AC(e);
    int tier = ev->tier, id = ev->id;
    if (tier == 0 || !ev->audible || id == DMS_EV_MONITORING_LIMITED) {
        ev->audible = 0;
        return;
    }
    if (!in_view && tier < 3 && id != DMS_EV_FACE_LOST && id != DMS_EV_CAMERA_AIM && !is_dist_warning(id)) {
        ev->audible = 0;
        return;
    }
    if (!ready && !pre_ready_audible(id)) {
        ev->audible = 0;
        return;
    }
    if (tier == 1) {
        if ((a->adv_has[id] && t - a->adv_t[id] < c->advisory_repeat_s) || a->critical) {
            ev->audible = 0;
            return;
        }
        a->adv_has[id] = 1;
        a->adv_t[id] = t;
        *chime = 1;
    } else if (tier == 2) {
        if (is_dist_warning(id)) {
            if ((id == DMS_EV_LONG_GLANCE && t - a->last_glance_t < c->realert_min_s) || (id == DMS_EV_VATS && t - a->last_glance_t < c->vats_after_glance_s)) {
                ev->audible = 0;
                return;
            }
            a->distraction_warning = 1;
            a->warning_start = t;
            if (id == DMS_EV_LONG_GLANCE) a->last_glance_t = t;
        }
    } else if (tier == 3) {
        if (!a->critical) {
            a->critical = 1;
            a->critical_start = t;
            a->clear_run = 0.0;
        }
        if (id != DMS_EV_UNRESPONSIVE && !isfinite(a->critical_pending)) a->critical_pending = t + c->critical_return_s;
    }
    a->last_voiced = *ev;
    a->has_last_voiced = 1;
}

double ad_critical_level_at(const dms_engine_t *e, double t)
{
    const adapter_t *a = &e->ad;
    const dms_cfg_adapter_t *c = AC(e);
    if (!a->critical) return 0;
    int lv = (int)((t - a->critical_start) / c->critical_step_s + 1e-9);
    return lv < c->critical_levels - 1 ? lv : c->critical_levels - 1;
}

static int push(dms_event_t *evs, int n, int cap, const dms_event_t *ev, uint8_t *lost)
{
    if (n < cap) {
        evs[n] = *ev;
        return n + 1;
    }
    (*lost)++;
    return n;
}

int ad_step(dms_engine_t *e, double t, double dt, const ad_in_t *in, dms_event_t *evs, int n, int cap, int *sound, int *chime,
            int *critical_level, uint8_t *lost)
{
    adapter_t *a = &e->ad;
    const dms_cfg_adapter_t *c = AC(e);
    int nf_sound = a->nf_sound_now;     /* the engine always runs ad_context first */
    *sound = DMS_SOUND_NONE;
    *chime = 0;
    *critical_level = 0;
    if (in->face_lost_active && !in->stalled) {
        int aud = nf_sound && in->ready;
        if (!a->face_lost_logged || (aud && !a->face_lost_logged_audible)) {
            a->face_lost_logged = 1;
            a->face_lost_logged_audible = a->face_lost_logged_audible || aud;
            dms_event_t ev;
            ev_make(&ev, DMS_EV_FACE_LOST, t, t - a->absent_s, a->absent_s, DMS_DETAIL_NONE, aud);
            n = push(evs, n, cap, &ev, lost);
        }
    } else if (!in->face_lost_active) {
        a->face_lost_logged = a->face_lost_logged_audible = 0;
    }
    for (int tier = 3; tier >= 0; tier--)
        for (int k = 0; k < n; k++)
            if (evs[k].tier == tier) voice(e, &evs[k], t, in->ready, in->in_view, chime);
    int ok = in->eyes_open && (in->forward_ok || !in->ready);
    if (isfinite(a->critical_pending)) {
        if (ok) {
            a->critical_pending = NAN;
        } else if (t >= a->critical_pending - 1e-9) {
            a->critical_pending = NAN;
            if (in->eyes_open) {
                dms_event_t ev;
                ev_make(&ev, DMS_EV_UNRESPONSIVE, t, t - c->critical_return_s, c->critical_return_s, DMS_DETAIL_NO_RETURN_CRITICAL, 1);
                voice(e, &ev, t, in->ready, in->in_view, chime);
                n = push(evs, n, cap, &ev, lost);
            }
        }
    }
    int want_nf = in->face_lost_active && nf_sound && in->ready && !in->stalled;
    if (want_nf) a->distraction_warning = 0;
    int back = in->has_sustained ? in->forward_sustained : in->forward_ok;
    if (a->distraction_warning && (back || a->stopped || !in->decision_gate_open || in->stalled)) a->distraction_warning = 0;
    if (!in->in_view) {
        a->absent_s += dt;
        if (isfinite(in->speed_kmh) && in->speed_kmh >= c->stationary_kmh) a->absent_moving = 1;
    } else {
        a->absent_s = 0.0;
        a->absent_moving = 0;
    }
    double face_gone_s = a->absent_moving ? 0.0 : a->absent_s;
    if (a->critical) {
        /* the first good frame counts from half-way after the last bad one (no frame-rate bias) */
        a->clear_run = ok ? a->clear_run + (a->ok_prev ? dt : 0.5 * dt) : 0.0;
        if (a->clear_run >= c->critical_clear_s - 1e-9) {
            a->critical = 0;
            a->critical_pending = NAN;
        } else if (face_gone_s >= c->face_gone_stop_s - 1e-9) {
            a->critical = 0;
            a->critical_pending = NAN;
            a->distraction_warning = 0;
            dms_event_t ev;
            ev_make(&ev, DMS_EV_CRITICAL_STAND_DOWN, t, t - face_gone_s, face_gone_s, DMS_DETAIL_FACE_GONE, 0);
            n = push(evs, n, cap, &ev, lost);
        }
    }
    a->ok_prev = (uint8_t)(ok ? 1 : 0);
    if (want_nf && !a->nf_on && t < a->nf_quiet_until) want_nf = 0;
    if (a->nf_on && !want_nf) a->nf_quiet_until = t + c->no_face_restart_s;
    a->nf_on = (uint8_t)want_nf;
    int warning_active = a->distraction_warning && t - a->warning_start < c->warning_max_s;
    if (a->critical) {
        *sound = DMS_SOUND_CRITICAL;
        *critical_level = (int)ad_critical_level_at(e, t);
    } else if (a->nf_on) {
        *sound = DMS_SOUND_NO_FACE;
    } else if (warning_active) {
        *sound = DMS_SOUND_WARNING;
    }
    if (c->shadow_mode || in->muted) {
        *sound = DMS_SOUND_NONE;
        *chime = 0;
    }
    return n;
}
