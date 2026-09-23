#include "dms_attention.h"

#include <math.h>
#include <string.h>

#define UNUSABLE_RESET_S 2.0   /* a glance whose gaze was unusable this long starts over */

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
    switch (zone) {
    case DMS_ZONE_OTHER: return "OTHER";
    case DMS_ZONE_LOOK_DOWN: return "LOOK_DOWN";
    case DMS_ZONE_LOOK_UP: return "LOOK_UP";
    default: return "UNKNOWN";
    }
}

int dms_zone_kind(int zone)
{
    if (zone >= 0 && zone < DMS_NUM_ZONES) return (int)DMS_ZONES[zone].kind;
    if (zone == DMS_ZONE_OTHER) return (int)DMS_ZONE_KIND_OTHER;
    if (zone == DMS_ZONE_LOOK_DOWN || zone == DMS_ZONE_LOOK_UP) return (int)DMS_ZONE_KIND_FAR;
    return -1;
}

const char *dms_glance_class_name(int glance_class)
{
    static const char *const names[4] = {"forward", "driving_task", "lateral", "cabin"};
    return (glance_class >= 0 && glance_class < 4) ? names[glance_class] : "none";
}

/* attention.LATERAL_ZONES: outside-world gaze through the side glass while within the hard limits */
static int is_lateral_zone(int zone)
{
    const char *n = dms_zone_name(zone);
    return strcmp(n, "OTHER") == 0 || strcmp(n, "PASSENGER") == 0;
}

/* attention.PHONE_ZONES */
static int is_phone_zone(int zone)
{
    const char *n = dms_zone_name(zone);
    return strcmp(n, "LAP") == 0 || strcmp(n, "LOOK_DOWN") == 0;
}

void dms_attention_init(dms_attention_t *a) { dms_attention_reset(a); }

void dms_attention_reset(dms_attention_t *a)
{
    memset(a, 0, sizeof *a);
    a->max_dt = DMS_FRONT_END_MAX_DT_S;
    dms_ecount_init(&a->phone_glances, DMS_ATTENTION_PHONE_PATTERN_WINDOW_S, a->phone_times, DMS_ATT_PHONE_CAP);
    a->glance_rank = DMS_GLANCE_FORWARD;
    dms_twin_init(&a->offroad, DMS_ATTENTION_VATS_WINDOW_S, 1, a->offroad_ts, a->offroad_vals, DMS_ATT_OFFROAD_CAP);
    a->buffer = DMS_ATTENTION_ATTEND_BUFFER_S;
    dms_twin_init(&a->prc, DMS_ATTENTION_PRC_WINDOW_S, 6, a->prc_ts, a->prc_vals, DMS_ATT_PRC_CAP);
    dms_twin_init(&a->expo, DMS_ATTENTION_EXPOSURE_WINDOW_S, 3, a->expo_ts, a->expo_vals, DMS_ATT_EXPO_CAP);
    dms_ecount_init(&a->glance_starts, DMS_ATTENTION_EXPOSURE_WINDOW_S, a->glance_start_times, DMS_ATT_GLANCE_CAP);
}

/* attention._end_glance */
static void end_glance(dms_attention_t *a)
{
    a->glance_active = 0;
    a->has_glance_last_emit = 0;
    a->glance_stare_emitted = 0;
    a->glance_rank = DMS_GLANCE_FORWARD;
    a->glance_counted = 0;
    a->glance_head_sum = 0.0;
    a->glance_head_n = 0;
    a->phone_active = 0;
    a->phone_counted_this_glance = 0;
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

/* attention._glance_limit: the single-glance limit of a glance class */
static float glance_limit(int rank, int moving)
{
    if (rank == DMS_GLANCE_DRIVING_TASK) return DMS_ATTENTION_LONG_GLANCE_MIRROR_S;
    if (rank == DMS_GLANCE_LATERAL) return moving ? DMS_ATTENTION_LATERAL_GLANCE_MOVING_S : DMS_ATTENTION_LATERAL_GLANCE_S;
    return DMS_ATTENTION_LONG_GLANCE_S;
}

/* attention.TimeMedian.push: causal median of the pitch samples of the last look_filter_s seconds
 * (bounded ring, the oldest dropped when full; insertion sort of a copy).  Fewer than 3 samples ->
 * the raw value: a 1-2 sample "median" cannot reject a spike and only delays (at 1 Hz a look-down
 * would enter a frame late and a lowered-lid look would be held instead of timed) */
static float pitch_median_push(dms_attention_t *a, double t, float v)
{
    if (a->pf_count == DMS_ATT_PITCH_FILTER_CAP) { a->pf_head = (a->pf_head + 1) % DMS_ATT_PITCH_FILTER_CAP; a->pf_count--; }
    int slot = (a->pf_head + a->pf_count) % DMS_ATT_PITCH_FILTER_CAP;
    a->pf_t[slot] = t;
    a->pf_v[slot] = v;
    a->pf_count++;
    while (a->pf_count > 0 && a->pf_t[a->pf_head] < t - (double)DMS_ATTENTION_LOOK_FILTER_S) {
        a->pf_head = (a->pf_head + 1) % DMS_ATT_PITCH_FILTER_CAP;
        a->pf_count--;
    }
    int n = a->pf_count;
    if (n < 3) return v;
    float s[DMS_ATT_PITCH_FILTER_CAP];
    for (int i = 0; i < n; ++i) {
        float x = a->pf_v[(a->pf_head + i) % DMS_ATT_PITCH_FILTER_CAP];
        int j = i - 1;
        while (j >= 0 && s[j] > x) { s[j + 1] = s[j]; j--; }
        s[j + 1] = x;
    }
    return (n % 2) ? s[n / 2] : 0.5f * (s[n / 2 - 1] + s[n / 2]);
}

/* attention._pitch_override: LOOK_DOWN / LOOK_UP with entry / exit hysteresis */
static void pitch_override(dms_attention_t *a, int ok, float pitch_dev)
{
    if (!ok) {
        a->look_down = a->look_up = 0;
        return;
    }
    if (a->look_down) a->look_down = pitch_dev <= -DMS_ATTENTION_LOOK_DOWN_EXIT_DEG;
    else a->look_down = pitch_dev <= -DMS_ATTENTION_LOOK_DOWN_DEG;
    if (a->look_up) a->look_up = pitch_dev >= DMS_ATTENTION_LOOK_UP_EXIT_DEG;
    else a->look_up = pitch_dev >= DMS_ATTENTION_LOOK_UP_DEG;
}

/* attention._display: exposure, glance count and road share over exposure_window_s */
static void display(dms_attention_t *a, double t, dms_att_state_t *st)
{
    dms_twin_expire(&a->expo, t);
    st->exposure_60s = dms_twin_total(&a->expo, 0);
    st->offroad_glances_60s = dms_ecount_count(&a->glance_starts, t);
    float total = dms_twin_total(&a->expo, 2);
    if (total >= 0.5f * DMS_ATTENTION_EXPOSURE_WINDOW_S) {
        float share = dms_twin_total(&a->expo, 1) / total;
        st->has_road_share = 1;
        st->road_share_60s = share < 1.0f ? share : 1.0f;
    }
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
                          dms_confidence_t confidence, float speed_kmh, dms_events_t *events, dms_att_state_t *st)
{
    float dt = 0.0f;
    double gap_hold = 0.0;
    if (a->has_t_last) {
        double d = t - a->t_last;
        if (d < 0.0) d = 0.0;
        dt = (float)d;
        if (dt > a->max_dt) dt = a->max_dt;
        gap_hold = d - (double)a->max_dt;
        if (gap_hold < 0.0) gap_hold = 0.0;
    }
    a->t_last = t;
    a->has_t_last = 1;
    /* stream gap (LBW sessions drop frames for seconds): the time beyond max_dt since the last frame is
     * unknown, a hold like an unreadable gaze - running dwell clocks move forward by it (unless a hold
     * already runs: its span includes the gap), a gap of UNUSABLE_RESET_S or more starts glances over */
    if (gap_hold >= UNUSABLE_RESET_S) {
        reset_glances(a, 0);
    } else if (gap_hold > 0.0 && !a->unusable_active) {
        if (a->far_active) a->far_since += gap_hold;
        if (a->glance_active) a->glance_since += gap_hold;
        if (a->road_active) a->road_since += gap_hold;
        if (a->mirror_dwell_active) a->mirror_dwell_since += gap_hold;
        if (a->delay_zone_active) a->delay_zone_since += gap_hold;
        if (a->phone_active) a->phone_since += gap_hold;
    }
    memset(st, 0, sizeof *st);
    st->zone = DMS_ZONE_UNKNOWN;
    st->zone_kind = -1;
    st->left_deg = st->up_deg = NAN;
    st->buffer_s = a->buffer;
    st->glance_class = DMS_GLANCE_NONE;
    int calibrated = confidence == DMS_CONF_PROVISIONAL || confidence == DMS_CONF_CONFIRMED || confidence == DMS_CONF_STALE;
    int full = confidence == DMS_CONF_CONFIRMED;
    float margin = full ? 0.0f : DMS_ATTENTION_PROVISIONAL_MARGIN_DEG;
    int moving = speed_kmh >= 0.0f && isfinite(speed_kmh) && speed_kmh >= DMS_ATTENTION_LATERAL_SPEED_KMH;   /* speed < 0 = unknown */
    st->enabled = calibrated;
    if (calibrated && !a->has_enabled_since) { a->has_enabled_since = 1; a->enabled_since = t; }
    if (!calibrated) a->has_enabled_since = 0;

    /* ---- A6 head rules (independent of the gaze; the raw pitch) ---- */
    a->usable = usable ? 1 : 0;
    head_rules(a, t, head_dev, pitch_dev, events, st);

    /* ---- head-pitch override: LOOK_DOWN / LOOK_UP on the median-filtered pitch ----
     * (the aux head pitch can jump 5-28 deg frame to frame: single-frame dips must not enter) */
    int has_pitch_f = 0;
    float pitch_f = 0.0f;
    if (pitch_dev && isfinite(*pitch_dev)) {
        pitch_f = pitch_median_push(a, t, *pitch_dev);
        has_pitch_f = 1;
    }
    pitch_override(a, calibrated && has_pitch_f, pitch_f);
    st->look_down = a->look_down;
    int has_override = a->look_down || a->look_up;
    int override_zone = a->look_down ? DMS_ZONE_LOOK_DOWN : DMS_ZONE_LOOK_UP;

    int gaze_ok = calibrated && usable && rel && isfinite(rel[0]) && isfinite(rel[1]);
    if (!gaze_ok && !has_override) {
        if (!a->unusable_active) { a->unusable_active = 1; a->unusable_since = t; }
        else if (t - a->unusable_since >= UNUSABLE_RESET_S) reset_glances(a, 0);
        if (!calibrated) reset_glances(a, 0);
        display(a, t, st);
        return;
    }
    if (a->unusable_active) {
        /* the gaze was unreadable for a while: that time is neither on-road nor off-road (the
         * spec's "hold"), so every running dwell clock is moved forward by it */
        double shift = t - a->unusable_since;
        if (a->far_active) a->far_since += shift;
        if (a->glance_active) a->glance_since += shift;
        if (a->road_active) a->road_since += shift;
        if (a->mirror_dwell_active) a->mirror_dwell_since += shift;
        if (a->delay_zone_active) a->delay_zone_since += shift;
        if (a->phone_active) a->phone_since += shift;
    }
    a->unusable_active = 0;

    /* ---- zone and glance class ---- */
    float left = NAN, up = NAN;
    int zone = DMS_ZONE_OTHER;
    int beyond_axis = 0;
    if (gaze_ok) {
        dms_driver_relative(rel[0], rel[1], &left, &up);
        zone = dms_classify_zone(left, up, margin);
        int k = dms_zone_kind(zone);
        beyond_axis = k != DMS_ZONE_KIND_MIRROR && k != DMS_ZONE_KIND_INSTRUMENT
                      && (fabsf(left) > DMS_ATTENTION_HARD_LEFT_DEG + margin || up < DMS_ATTENTION_HARD_DOWN_DEG - margin || up > DMS_ATTENTION_HARD_UP_DEG + margin);
    }
    int rank;
    if (has_override) {
        /* the head pitch overrides the gaze (a lowered-lid look down has no gaze at all);
         * a gaze far zone keeps its own name, the class is cabin either way */
        if (dms_zone_kind(zone) != DMS_ZONE_KIND_FAR) zone = override_zone;
        rank = DMS_GLANCE_CABIN;
    } else {
        int k = dms_zone_kind(zone);
        if (k == DMS_ZONE_KIND_ROAD || k == DMS_ZONE_KIND_ROAD_WIDE) rank = DMS_GLANCE_FORWARD;
        else if (k == DMS_ZONE_KIND_INSTRUMENT) rank = DMS_GLANCE_DRIVING_TASK;
        else if (k == DMS_ZONE_KIND_MIRROR) rank = DMS_GLANCE_LATERAL;   /* the gaze pitch reads at gain ~0.1: the mirror boxes also hold level side gaze at the road scene */
        else if (beyond_axis) rank = DMS_GLANCE_CABIN;
        else if (is_lateral_zone(zone)) rank = DMS_GLANCE_LATERAL;
        else rank = DMS_GLANCE_CABIN;
    }
    int kind = dms_zone_kind(zone);
    st->zone = zone;
    st->zone_kind = kind;
    st->left_deg = left;
    st->up_deg = up;
    int forward = rank == DMS_GLANCE_FORWARD;
    int far = rank == DMS_GLANCE_CABIN && (kind == DMS_ZONE_KIND_FAR || beyond_axis);
    int delay_kind = kind == DMS_ZONE_KIND_MIRROR || kind == DMS_ZONE_KIND_INSTRUMENT;   /* attention.DELAY_KINDS */
    const char *zname = dms_zone_name(zone);

    /* ---- A1 far-off glances (info: statistics) ---- */
    if (far) {
        if (!a->far_active) {
            a->far_active = 1;
            a->far_since = t;
            a->far_zone = zone;
            a->far_confirmed = 0;
        }
        float dwell = (float)(t - a->far_since);
        st->far_glance_s = dwell;
        if (dwell >= DMS_ATTENTION_FAR_GLANCE_CONFIRM_S && !a->far_confirmed) {
            a->far_confirmed = 1;
            dms_events_push(events, DMS_EVENT_OFF_ROAD_GLANCE, t, a->far_since, dwell, zname, 0);
        }
    } else {
        a->far_active = 0;
    }

    /* ---- A2 long glance / stare per glance class ----
     * runs on a PROVISIONAL / STALE reference too (a driver whose reference never confirms must
     * still hear a long glance); ROAD_WIDE is the windshield and never starts a glance */
    if (forward) {
        if (!a->road_active) { a->road_active = 1; a->road_since = t; }
        if (a->glance_active && t - a->road_since >= (double)DMS_ATTENTION_GLANCE_GAP_TOLERANCE_S) end_glance(a);
    } else {
        a->road_active = 0;
        if (!a->glance_active) {
            end_glance(a);
            a->glance_active = 1;
            a->glance_since = t;
        }
        if (rank > a->glance_rank) a->glance_rank = rank;
        if (head_dev && isfinite(*head_dev)) {
            a->glance_head_sum += (double)*head_dev;
            a->glance_head_n++;
        }
    }
    if (a->glance_active && !forward) {   /* a brief return never fires an alert */
        float dur = (float)(t - a->glance_since);
        st->glance_s = dur;
        if (!a->glance_counted && dur >= DMS_ATTENTION_GLANCE_COUNT_MIN_S) {
            a->glance_counted = 1;
            dms_ecount_push(&a->glance_starts, a->glance_since);
        }
        /* phone pattern: a LAP / LOOK_DOWN dwell of phone_glance_min_s, counted once per glance */
        if (is_phone_zone(zone)) {
            if (!a->phone_active) { a->phone_active = 1; a->phone_since = t; }
            if (!a->phone_counted_this_glance && t - a->phone_since >= (double)DMS_ATTENTION_PHONE_GLANCE_MIN_S) {
                a->phone_counted_this_glance = 1;
                dms_ecount_push(&a->phone_glances, t);
                phone_pattern(a, t, events);
            }
        } else {
            a->phone_active = 0;
        }
        float limit = glance_limit(a->glance_rank, moving);
        /* eye-head coupling guard: a sustained lateral look turns the head; a lateral "glance" with the
         * head at rest is a reference offset (mean head deviation over the glance; unknown -> no guard) */
        int coupled = a->glance_rank != DMS_GLANCE_LATERAL || a->glance_head_n == 0
                      || a->glance_head_sum >= (double)DMS_ATTENTION_LATERAL_HEAD_MIN_DEG * a->glance_head_n;
        if (!coupled) {
            /* silent */
        } else if (dur >= limit + DMS_ATTENTION_STARE_AFTER_S) {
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
    st->glance_class = forward ? DMS_GLANCE_FORWARD : a->glance_rank;
    if (!full) {
        /* A3 / A4 need a confirmed reference: their clocks start over meanwhile */
        a->onroad_active = 0;
        a->offroad_active = 0;
        a->mirror_dwell_active = 0;
        a->delay_zone_active = 0;
    }

    /* ---- A3 accumulated eyes-off-road (VATS) ----
     * lateral frames count only while moving (without speed, side gaze is ambiguous: intersections);
     * mirror dwells shorter than vats_mirror_ignore_s never count */
    if (full) {
        int mirror_ok = 0;
        if (kind == DMS_ZONE_KIND_MIRROR) {
            if (!a->mirror_dwell_active) { a->mirror_dwell_active = 1; a->mirror_dwell_since = t; }
            mirror_ok = t - a->mirror_dwell_since >= (double)DMS_ATTENTION_VATS_MIRROR_IGNORE_S;
        } else {
            a->mirror_dwell_active = 0;
        }
        float counted;
        if (forward || (rank == DMS_GLANCE_LATERAL && !moving)) counted = 0.0f;
        else if (kind == DMS_ZONE_KIND_MIRROR) counted = mirror_ok ? 1.0f : 0.0f;
        else counted = 1.0f;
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

    /* ---- A4 AttenD attention buffer ---- */
    if (full) {
        if (forward) {
            a->offroad_active = 0;
            if (!a->onroad_active) { a->onroad_active = 1; a->onroad_since = t; }
            if (t - a->onroad_since >= (double)DMS_ATTENTION_ATTEND_REFILL_LATENCY_S) {
                a->buffer += dt;
                if (a->buffer > DMS_ATTENTION_ATTEND_BUFFER_S) a->buffer = DMS_ATTENTION_ATTEND_BUFFER_S;
            }
        } else {
            a->onroad_active = 0;
            if (!a->offroad_active) { a->offroad_active = 1; a->offroad_since = t; }
            if (delay_kind) {
                /* AttenD: a mirror / instrument glance starts depleting only after the delay */
                if (!a->delay_zone_active) { a->delay_zone_active = 1; a->delay_zone_since = t; }
                if (t - a->delay_zone_since >= (double)DMS_ATTENTION_ATTEND_MIRROR_DELAY_S) a->buffer = dms_maxf(0.0f, a->buffer - dt);
            } else {
                a->delay_zone_active = 0;
                a->buffer = dms_maxf(0.0f, a->buffer - dt);
            }
        }
        if (forward) a->delay_zone_active = 0;
        st->buffer_s = a->buffer;
        if (a->buffer <= 1e-4f) {   /* "empty" up to float32 accumulation error */
            if (!a->has_buffer_last_emit || t - a->buffer_last_emit >= (double)DMS_ATTENTION_ESCALATION_S) {
                a->has_buffer_last_emit = 1;
                a->buffer_last_emit = t;
                /* displayed, not voiced: LONG_GLANCE / VATS voice the same situations */
                dms_events_push(events, DMS_EVENT_ATTENTION_BUFFER_EMPTY, t, a->offroad_active ? a->offroad_since : t, 0.0f, zname, 0);
            }
        } else {
            a->has_buffer_last_emit = 0;
        }
    }

    /* ---- A5 gaze concentration (gaze frames only) / mirror checks ---- */
    if (full && gaze_ok) {
        float inside = hypotf(left, up) <= DMS_ATTENTION_PRC_CONE_DEG ? 1.0f : 0.0f;
        float vals[6] = {inside, 1.0f, left, up, left * left, up * up};
        dms_twin_push(&a->prc, t, vals, dt);
        float usable_s = dms_twin_total(&a->prc, 1);
        if (usable_s >= 0.5f * DMS_ATTENTION_PRC_WINDOW_S) {
            float prc = dms_twin_total(&a->prc, 0) / usable_s;
            /* the mean gaze is signed (dms_twin_sum); the squared sums stay clamped */
            float ml = dms_twin_sum(&a->prc, 2) / usable_s, mu = dms_twin_sum(&a->prc, 3) / usable_s;
            float var = dms_maxf(0.0f, dms_twin_total(&a->prc, 4) / usable_s - ml * ml)
                        + dms_maxf(0.0f, dms_twin_total(&a->prc, 5) / usable_s - mu * mu);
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
    }
    if (full) {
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

    /* ---- display: exposure (severity-weighted off-road time) and road share ---- */
    float w = 0.0f;
    if (rank == DMS_GLANCE_DRIVING_TASK) w = DMS_ATTENTION_EXPOSURE_W_DRIVING_TASK;
    else if (rank == DMS_GLANCE_LATERAL) w = DMS_ATTENTION_EXPOSURE_W_LATERAL;
    else if (rank == DMS_GLANCE_CABIN) w = DMS_ATTENTION_EXPOSURE_W_CABIN;
    if (w > 0.0f && a->glance_active && t - a->glance_since > (double)DMS_ATTENTION_EXPOSURE_LONG_AFTER_S) w *= DMS_ATTENTION_EXPOSURE_LONG_FACTOR;
    float expo_vals[3] = {w, forward ? 1.0f : 0.0f, 1.0f};
    dms_twin_push(&a->expo, t, expo_vals, dt);
    display(a, t, st);
}
