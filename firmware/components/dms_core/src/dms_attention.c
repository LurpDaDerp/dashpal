#include "dms_attention.h"

#include <math.h>
#include <string.h>

#define UNUSABLE_RESET_S 2.0

static int unbounded_lo(float v) { return v <= -1.0e8f; }
static int unbounded_hi(float v) { return v >= 1.0e8f; }

void dms_driver_relative(float dyaw, float dpitch, float *left, float *up)
{
    float l = DMS_ATTENTION_IMAGE_RIGHT_IS_DRIVER_LEFT ? dyaw : -dyaw;
    if (DMS_ATTENTION_DRIVER_SIDE_IS_RIGHT) l = -l;
    *left = l * DMS_ATTENTION_REL_YAW_GAIN;
    *up = dpitch * DMS_ATTENTION_REL_PITCH_GAIN;
}

/* attention._widen_far.push on one (lo, hi) range; the unbounded ends stay unbounded */
static void push_range(float lo, float hi, float margin, float *out_lo, float *out_hi)
{
    int has_lo = !unbounded_lo(lo), has_hi = !unbounded_hi(hi);
    *out_lo = lo;
    *out_hi = hi;
    if (has_lo && has_hi) {
        if (fabsf(lo) <= fabsf(hi)) {
            if (lo * hi >= 0.0f) *out_lo = lo >= 0.0f ? lo + margin : lo - margin;
        } else {
            *out_hi = hi <= 0.0f ? hi - margin : hi + margin;
        }
    } else if (has_lo) {
        *out_lo = lo >= 0.0f ? lo + margin : lo - margin;
    } else if (has_hi) {
        *out_hi = hi <= 0.0f ? hi - margin : hi + margin;
    }
}

static int in_range(float v, float lo, float hi)
{
    return (unbounded_lo(lo) || v >= lo) && (unbounded_hi(hi) || v <= hi);
}

int dms_classify_zone(float left, float up, float margin)
{
    for (int i = 0; i < DMS_NUM_ZONES; ++i) {
        const dms_zone_t *z = &DMS_ZONES[i];
        float llo = z->left_lo, lhi = z->left_hi, ulo = z->up_lo, uhi = z->up_hi;
        if (margin > 0.0f && z->kind == DMS_ZONE_KIND_FAR) {
            push_range(z->left_lo, z->left_hi, margin, &llo, &lhi);
            push_range(z->up_lo, z->up_hi, margin, &ulo, &uhi);
        }
        if (z->ellipse) {
            float a = llo != 0.0f ? llo : 1e-6f, b = ulo != 0.0f ? ulo : 1e-6f;
            float x = left / a, y = (up - z->center_up) / b;
            if (x * x + y * y <= 1.0f) return i;
        } else if (in_range(left, llo, lhi) && in_range(up, ulo, uhi)) {
            return i;
        }
    }
    return DMS_ZONE_OTHER;
}

const char *dms_zone_name(int zone)
{
    if (zone >= 0 && zone < DMS_NUM_ZONES) return DMS_ZONES[zone].name;
    return zone == DMS_ZONE_OTHER ? "OTHER" : "UNKNOWN";
}

int dms_zone_kind(int zone)
{
    if (zone >= 0 && zone < DMS_NUM_ZONES) return (int)DMS_ZONES[zone].kind;
    return zone == DMS_ZONE_OTHER ? (int)DMS_ZONE_KIND_OTHER : -1;
}

static int is_phone_zone(int zone)
{
    const char *n = dms_zone_name(zone);
    return strcmp(n, "LAP") == 0 || strcmp(n, "CENTER_STACK") == 0;
}

void dms_attention_init(dms_attention_t *a) { dms_attention_reset(a); }

void dms_attention_reset(dms_attention_t *a)
{
    memset(a, 0, sizeof *a);
    a->max_dt = DMS_FRONT_END_MAX_DT_S;
    dms_ecount_init(&a->phone_glances, DMS_ATTENTION_PHONE_PATTERN_WINDOW_S, a->phone_times, DMS_ATT_PHONE_CAP);
    a->glance_mirror_only = 1;
    dms_twin_init(&a->offroad, DMS_ATTENTION_VATS_WINDOW_S, 1, a->offroad_ts, a->offroad_vals, DMS_ATT_OFFROAD_CAP);
    a->buffer = DMS_ATTENTION_ATTEND_BUFFER_S;
    dms_twin_init(&a->prc, DMS_ATTENTION_PRC_WINDOW_S, 6, a->prc_ts, a->prc_vals, DMS_ATT_PRC_CAP);
}

static void end_glance(dms_attention_t *a)
{
    a->glance_active = 0;
    a->has_glance_last_emit = 0;
    a->glance_stare_emitted = 0;
    a->glance_mirror_only = 1;
}

static void reset_glances(dms_attention_t *a, int keep_far)
{
    end_glance(a);
    a->road_active = 0;
    if (!keep_far) a->far_active = 0;
    a->onroad_active = 0;
    a->offroad_active = 0;
    a->mirror_dwell_active = 0;
    a->delay_zone_active = 0;
}

static void phone_pattern(dms_attention_t *a, double t, dms_events_t *events)
{
    int n = dms_ecount_count(&a->phone_glances, t);
    if (n >= DMS_ATTENTION_PHONE_PATTERN_COUNT && (!a->has_phone_last_emit || t - a->phone_last_emit >= (double)DMS_ATTENTION_ESCALATION_S)) {
        a->has_phone_last_emit = 1;
        a->phone_last_emit = t;
        dms_events_push(events, DMS_EVENT_PHONE_PATTERN, t, dms_ecount_first(&a->phone_glances), (float)n, "", 1);
    }
}

static void head_rules(dms_attention_t *a, double t, const float *head_dev, const float *pitch_dev, dms_events_t *events, dms_att_state_t *st)
{
    if (!head_dev || !isfinite(*head_dev)) {
        a->head_turn_active = a->head_down_active = 0;
        return;
    }
    if (*head_dev >= DMS_ATTENTION_HEAD_TURN_DEG) {
        if (!a->head_turn_active) { a->head_turn_active = 1; a->head_turn_since = t; }
        float dur = (float)(t - a->head_turn_since);
        st->head_turned_s = dur;
        float need = a->usable ? DMS_ATTENTION_HEAD_RULE_S : dms_maxf(DMS_ATTENTION_HEAD_RULE_S, DMS_ATTENTION_HEAD_RULE_AUDIBLE_S);
        if (dur >= need && (!a->has_head_turn_last_emit || t - a->head_turn_last_emit >= (double)DMS_ATTENTION_ESCALATION_S)) {
            a->has_head_turn_last_emit = 1;
            a->head_turn_last_emit = t;
            /* audible only as the eyes-unreadable fallback: with a readable gaze the gaze rules decide */
            dms_events_push(events, DMS_EVENT_HEAD_TURNED, t, a->head_turn_since, dur, "", !a->usable);
        }
    } else {
        a->head_turn_active = 0;
        a->has_head_turn_last_emit = 0;
    }
    if (pitch_dev && isfinite(*pitch_dev) && *pitch_dev <= -DMS_ATTENTION_HEAD_DOWN_DEG) {
        if (!a->head_down_active) { a->head_down_active = 1; a->head_down_since = t; }
        float dur = (float)(t - a->head_down_since);
        st->head_down_s = dur;
        float need = a->usable ? DMS_ATTENTION_HEAD_RULE_S : dms_maxf(DMS_ATTENTION_HEAD_RULE_S, DMS_ATTENTION_HEAD_RULE_AUDIBLE_S);
        if (dur >= need && (!a->has_head_down_last_emit || t - a->head_down_last_emit >= (double)DMS_ATTENTION_ESCALATION_S)) {
            a->has_head_down_last_emit = 1;
            a->head_down_last_emit = t;
            dms_events_push(events, DMS_EVENT_HEAD_DOWN, t, a->head_down_since, dur, "", !a->usable);
        }
    } else {
        a->head_down_active = 0;
        a->has_head_down_last_emit = 0;
    }
}

void dms_attention_update(dms_attention_t *a, double t, const float *rel, int usable, const float *head_dev, const float *pitch_dev,
                          dms_confidence_t confidence, dms_events_t *events, dms_att_state_t *st)
{
    float dt = 0.0f;
    if (a->has_t_last) {
        double d = t - a->t_last;
        if (d < 0.0) d = 0.0;
        dt = (float)d;
        if (dt > a->max_dt) dt = a->max_dt;
    }
    a->t_last = t;
    a->has_t_last = 1;
    memset(st, 0, sizeof *st);
    st->zone = DMS_ZONE_UNKNOWN;
    st->zone_kind = -1;
    st->left_deg = st->up_deg = NAN;
    st->buffer_s = a->buffer;
    int calibrated = confidence == DMS_CONF_PROVISIONAL || confidence == DMS_CONF_CONFIRMED || confidence == DMS_CONF_STALE;
    int full = confidence == DMS_CONF_CONFIRMED;
    float margin = full ? 0.0f : DMS_ATTENTION_PROVISIONAL_MARGIN_DEG;
    st->enabled = calibrated;
    if (calibrated && !a->has_enabled_since) { a->has_enabled_since = 1; a->enabled_since = t; }
    if (!calibrated) a->has_enabled_since = 0;

    a->usable = usable ? 1 : 0;
    head_rules(a, t, head_dev, pitch_dev, events, st);

    int gaze_ok = calibrated && usable && rel && isfinite(rel[0]) && isfinite(rel[1]);
    if (!gaze_ok) {
        if (!a->unusable_active) { a->unusable_active = 1; a->unusable_since = t; }
        else if (t - a->unusable_since >= UNUSABLE_RESET_S) reset_glances(a, 0);
        if (!calibrated) reset_glances(a, 0);
        return;
    }
    if (a->unusable_active) {
        /* the gaze was unreadable for a while: that time is neither on-road nor off-road, so every
         * running dwell clock is moved forward by it */
        double shift = t - a->unusable_since;
        if (a->far_active) a->far_since += shift;
        if (a->glance_active) a->glance_since += shift;
        if (a->road_active) a->road_since += shift;
        if (a->mirror_dwell_active) a->mirror_dwell_since += shift;
        if (a->delay_zone_active) a->delay_zone_since += shift;
    }
    a->unusable_active = 0;

    float left, up;
    dms_driver_relative(rel[0], rel[1], &left, &up);
    int zone = dms_classify_zone(left, up, margin);
    int kind = dms_zone_kind(zone);
    st->zone = zone;
    st->zone_kind = kind;
    st->left_deg = left;
    st->up_deg = up;
    int on_road = kind == DMS_ZONE_KIND_ROAD;
    int on_road_wide = kind == DMS_ZONE_KIND_ROAD || kind == DMS_ZONE_KIND_ROAD_WIDE;
    int mirror_or_instrument = kind == DMS_ZONE_KIND_MIRROR || kind == DMS_ZONE_KIND_INSTRUMENT;
    int beyond_axis = !mirror_or_instrument
                      && (fabsf(left) > DMS_ATTENTION_HARD_LEFT_DEG + margin || up < DMS_ATTENTION_HARD_DOWN_DEG - margin || up > DMS_ATTENTION_HARD_UP_DEG + margin);
    int far = kind == DMS_ZONE_KIND_FAR || beyond_axis;
    const char *zname = dms_zone_name(zone);

    /* ---- A1 far-off glances ---- */
    if (far) {
        if (!a->far_active) {
            a->far_active = 1;
            a->far_since = t;
            a->far_zone = zone;
            a->far_confirmed = a->far_audible = 0;
            a->phone_counted_this_glance = 0;
        }
        float dwell = (float)(t - a->far_since);
        st->far_glance_s = dwell;
        if (dwell >= DMS_ATTENTION_FAR_GLANCE_CONFIRM_S && !a->far_confirmed) {
            a->far_confirmed = 1;
            dms_events_push(events, DMS_EVENT_OFF_ROAD_GLANCE, t, a->far_since, dwell, zname, 0);
            if (is_phone_zone(zone) || is_phone_zone(a->far_zone)) {
                dms_ecount_push(&a->phone_glances, t);
                a->phone_counted_this_glance = 1;
                phone_pattern(a, t, events);
            }
        }
        if (dwell >= DMS_ATTENTION_FAR_GLANCE_ALERT_S && !a->far_audible) {
            a->far_audible = 1;
            dms_events_push(events, DMS_EVENT_OFF_ROAD_GLANCE, t, a->far_since, dwell, zname, 1);
        }
    } else {
        a->far_active = 0;
        if (is_phone_zone(zone) && a->glance_active && !a->phone_counted_this_glance
            && t - a->glance_since >= (double)DMS_ATTENTION_FAR_GLANCE_CONFIRM_S) {
            dms_ecount_push(&a->phone_glances, t);
            a->phone_counted_this_glance = 1;
            phone_pattern(a, t, events);
        }
    }

    /* ---- A2 long glance / stare ---- */
    if (full) {
        if (on_road) {
            if (!a->road_active) { a->road_active = 1; a->road_since = t; }
            if (a->glance_active && t - a->road_since >= (double)DMS_ATTENTION_GLANCE_GAP_TOLERANCE_S) end_glance(a);
        } else {
            a->road_active = 0;
            if (!a->glance_active) {
                a->glance_active = 1;
                a->glance_since = t;
                a->glance_mirror_only = 1;
                a->glance_stare_emitted = 0;
                a->has_glance_last_emit = 0;
                a->phone_counted_this_glance = 0;
            }
            if (!mirror_or_instrument) a->glance_mirror_only = 0;
        }
        if (a->glance_active && !on_road) {
            float dur = (float)(t - a->glance_since);
            st->glance_s = dur;
            float limit = a->glance_mirror_only ? DMS_ATTENTION_LONG_GLANCE_MIRROR_S : DMS_ATTENTION_LONG_GLANCE_S;
            if (dur >= DMS_ATTENTION_STARE_S) {
                if (!a->glance_stare_emitted || (a->has_glance_last_emit && t - a->glance_last_emit >= (double)DMS_ATTENTION_ESCALATION_S)) {
                    a->glance_stare_emitted = 1;
                    a->has_glance_last_emit = 1;
                    a->glance_last_emit = t;
                    dms_events_push(events, DMS_EVENT_PROLONGED_STARE, t, a->glance_since, dur, zname, 1);
                }
            } else if (dur >= limit) {
                if (!a->has_glance_last_emit || t - a->glance_last_emit >= (double)DMS_ATTENTION_ESCALATION_S) {
                    a->has_glance_last_emit = 1;
                    a->glance_last_emit = t;
                    dms_events_push(events, DMS_EVENT_LONG_GLANCE, t, a->glance_since, dur, zname, 1);
                }
            }
        }
    } else {
        reset_glances(a, 1);
    }

    /* ---- A3 VATS ---- */
    if (full) {
        float counted = 0.0f;
        if (!on_road_wide) {
            if (kind == DMS_ZONE_KIND_MIRROR) {
                if (!a->mirror_dwell_active) { a->mirror_dwell_active = 1; a->mirror_dwell_since = t; }
                if (t - a->mirror_dwell_since >= (double)DMS_ATTENTION_VATS_MIRROR_IGNORE_S) counted = 1.0f;
            } else {
                counted = 1.0f;
            }
        }
        if (kind != DMS_ZONE_KIND_MIRROR) a->mirror_dwell_active = 0;
        dms_twin_push(&a->offroad, t, &counted, dt);
        float total = dms_twin_total(&a->offroad, 0);
        st->offroad_30s = total;
        if (total >= DMS_ATTENTION_VATS_OFFROAD_S && (!a->has_vats_last_emit || t - a->vats_last_emit >= 5.0)) {
            a->has_vats_last_emit = 1;
            a->vats_last_emit = t;
            dms_events_push(events, DMS_EVENT_VATS_DISTRACTION, t, t - (double)DMS_ATTENTION_VATS_WINDOW_S, total, zname, 1);
        }
        if (total < DMS_ATTENTION_VATS_OFFROAD_S) a->has_vats_last_emit = 0;
    }

    /* ---- A4 AttenD buffer ---- */
    if (full) {
        if (on_road_wide) {
            a->offroad_active = 0;
            if (!a->onroad_active) { a->onroad_active = 1; a->onroad_since = t; }
            if (t - a->onroad_since >= (double)DMS_ATTENTION_ATTEND_REFILL_LATENCY_S) {
                a->buffer += dt;
                if (a->buffer > DMS_ATTENTION_ATTEND_BUFFER_S) a->buffer = DMS_ATTENTION_ATTEND_BUFFER_S;
            }
        } else {
            a->onroad_active = 0;
            if (!a->offroad_active) { a->offroad_active = 1; a->offroad_since = t; }
            if (mirror_or_instrument) {
                if (!a->delay_zone_active) { a->delay_zone_active = 1; a->delay_zone_since = t; }
                if (t - a->delay_zone_since >= (double)DMS_ATTENTION_ATTEND_MIRROR_DELAY_S) a->buffer = dms_maxf(0.0f, a->buffer - dt);
            } else {
                a->delay_zone_active = 0;
                a->buffer = dms_maxf(0.0f, a->buffer - dt);
            }
        }
        if (on_road_wide) a->delay_zone_active = 0;
        st->buffer_s = a->buffer;
        if (a->buffer <= 1e-4f) {   /* "empty" up to float32 accumulation error (Python: 1e-9 on float64) */
            if (!a->has_buffer_last_emit || t - a->buffer_last_emit >= (double)DMS_ATTENTION_ESCALATION_S) {
                a->has_buffer_last_emit = 1;
                a->buffer_last_emit = t;
                dms_events_push(events, DMS_EVENT_ATTENTION_BUFFER_EMPTY, t, a->offroad_active ? a->offroad_since : t, 0.0f, zname, 0);
            }
        } else {
            a->has_buffer_last_emit = 0;
        }
    }

    /* ---- A5 gaze concentration / mirror checks ---- */
    if (full) {
        float inside = hypotf(left, up) <= DMS_ATTENTION_PRC_CONE_DEG ? 1.0f : 0.0f;
        float vals[6] = {inside, 1.0f, left, up, left * left, up * up};
        dms_twin_push(&a->prc, t, vals, dt);
        float usable_s = dms_twin_total(&a->prc, 1);
        if (usable_s >= 0.5f * DMS_ATTENTION_PRC_WINDOW_S) {
            float prc = dms_twin_total(&a->prc, 0) / usable_s;
            float ml = a->prc.sum[2] / usable_s, mu = a->prc.sum[3] / usable_s;
            float var = dms_maxf(0.0f, a->prc.sum[4] / usable_s - ml * ml) + dms_maxf(0.0f, a->prc.sum[5] / usable_s - mu * mu);
            float sd = sqrtf(var);
            st->has_prc = 1;
            st->prc = prc;
            st->gaze_sd_deg = sd;
            if (prc >= DMS_ATTENTION_PRC_CONCENTRATION && sd < DMS_ATTENTION_PRC_MAX_SD_DEG) {
                if (!a->has_prc_last_emit || t - a->prc_last_emit >= 30.0) {
                    a->has_prc_last_emit = 1;
                    a->prc_last_emit = t;
                    dms_events_push(events, DMS_EVENT_GAZE_CONCENTRATION, t, t - (double)DMS_ATTENTION_PRC_WINDOW_S, prc, "", 1);
                }
            }
        }
        if (kind == DMS_ZONE_KIND_MIRROR) { a->has_last_mirror = 1; a->last_mirror_t = t; }
        int has_since = a->has_last_mirror || a->has_enabled_since;
        double since = a->has_last_mirror ? a->last_mirror_t : a->enabled_since;
        if (has_since && t - since >= (double)DMS_ATTENTION_MIRROR_CHECK_S) {
            if (!a->has_mirror_check_last_emit || t - a->mirror_check_last_emit >= (double)DMS_ATTENTION_MIRROR_CHECK_S) {
                a->has_mirror_check_last_emit = 1;
                a->mirror_check_last_emit = t;
                dms_events_push(events, DMS_EVENT_NO_MIRROR_CHECK, t, since, (float)(t - since), "", 1);
            }
        }
    }
}
