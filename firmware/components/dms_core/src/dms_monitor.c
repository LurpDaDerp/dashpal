#include "dms_monitor.h"

#include <math.h>
#include <string.h>

#include "dms_attention.h"
#include "dms_calibration.h"
#include "dms_drowsiness.h"
#include "dms_features.h"
#include "dms_util.h"

#define GAZE_WINDOW_CAP 16
#define ACTIVE_HOLD_S 3.0
#define CRITICAL_REPEAT_S 1.5f

struct dms_monitor {
    gazenet_t *net;
    gaze_inputs_t inputs;
    float training_mean[4];
    /* subject statistic tracker (gaze_inputs.SubjectStatisticTracker) */
    dms_hist1d_t stat_hist[4];
    int stat_count;
    dms_calib_t calib;
    float calib_scratch[2 * DMS_HIST2D_CAP];
    dms_attention_t att;
    dms_drowsy_t drow;
    /* arbiter */
    int has_last_voiced[DMS_EVENT_COUNT];
    double last_voiced[DMS_EVENT_COUNT];
    int has_last_seen[DMS_EVENT_COUNT];
    double last_seen[DMS_EVENT_COUNT];
    double suppressed_until[DMS_EVENT_COUNT];
    int has_speed;
    float speed_kmh;
    int ack_head, ack_count;
    double ack_times[16];
    int has_last_voiced_any;
    int last_voiced_any_priority;
    double last_voiced_any_t;
    /* runtime */
    int has_t_prev_step;
    double t_prev_step;
    int has_dt_typical;
    float dt_typical;
    int has_t_last;
    double t_last;
    int has_last_face;
    double last_face_t;
    int has_absent_last_emit;
    double absent_last_emit;
    int absent_voiced;
    int has_prev_head;
    float prev_head_dir[3];
    double prev_head_t;
    int has_prev_head_dev;
    float prev_head_dev;
    float prev_head_pitch_dev;     /* valid with has_prev_head_dev */
    int unreadable_active;         /* eyes-unreadable episode (face present, no eye measurable) */
    double unreadable_since;
    int unreadable_emitted;
    int gw_head, gw_count;
    double gw_t[GAZE_WINDOW_CAP];
    float gw_yaw[GAZE_WINDOW_CAP], gw_pitch[GAZE_WINDOW_CAP];
    int has_last_gaze;
    float last_gaze[3], last_rot[9];
    double t_gaze;
    dms_events_t events;
    dms_features_t feat;
};

size_t dms_monitor_sizeof(void) { return sizeof(dms_monitor_t); }
size_t dms_output_sizeof(void) { return sizeof(dms_output_t); }
size_t dms_frame_sizeof(void) { return sizeof(dms_frame_t); }

/* --- subject statistic tracker --- */
static void stats_reset(dms_monitor_t *m)
{
    for (int k = 0; k < 4; ++k)
        dms_hist1d_init(&m->stat_hist[k], m->training_mean[k] + DMS_FRONT_END_STAT_HIST_LO * 4.0f, m->training_mean[k] + DMS_FRONT_END_STAT_HIST_HI * 4.0f,
                        DMS_FRONT_END_STAT_HIST_BIN, DMS_FRONT_END_STAT_WINDOW_S);
    m->stat_count = 0;
}

static void stats_push(dms_monitor_t *m, const float stats[4], double t)
{
    for (int k = 0; k < 4; ++k) if (!isfinite(stats[k])) return;
    for (int k = 0; k < 4; ++k) dms_hist1d_add(&m->stat_hist[k], stats[k], t, 1.0f);
    m->stat_count++;
}

static void stats_current(const dms_monitor_t *m, float out[4])
{
    memcpy(out, m->training_mean, sizeof(float) * 4);
    if (m->stat_count < DMS_FRONT_END_STAT_WARMUP_FRAMES) return;
    for (int k = 0; k < 4; ++k) {
        float med;
        if (dms_hist1d_median(&m->stat_hist[k], &med)) out[k] = med;
    }
}

/* --- arbiter --- */
static void arbiter_reset(dms_monitor_t *m)
{
    memset(m->has_last_voiced, 0, sizeof m->has_last_voiced);
    memset(m->has_last_seen, 0, sizeof m->has_last_seen);
    for (int i = 0; i < DMS_EVENT_COUNT; ++i) m->suppressed_until[i] = -1.0;
    m->has_speed = 0;
    m->speed_kmh = -1.0f;
    m->ack_head = m->ack_count = 0;
    m->has_last_voiced_any = 0;
}

static int is_fast_repeat(dms_event_type_t e) { return e == DMS_EVENT_MICROSLEEP || e == DMS_EVENT_SLEEP || e == DMS_EVENT_EYES_CLOSED; }
static int is_drowsiness_type(dms_event_type_t e)
{
    return e == DMS_EVENT_DROWSY || e == DMS_EVENT_SEVERE_DROWSY || e == DMS_EVENT_FREQUENT_YAWNING || e == DMS_EVENT_SLOW_BLINKS;
}
static float cooldown_of(dms_event_type_t e)
{
    if (is_fast_repeat(e)) return CRITICAL_REPEAT_S;
    if (is_drowsiness_type(e)) return DMS_ALERTS_DROWSINESS_COOLDOWN_S;
    return DMS_ALERTS_ALERT_COOLDOWN_S;
}
static int speed_gated(const dms_monitor_t *m, dms_event_type_t e)
{
    if (!m->has_speed || m->speed_kmh >= DMS_ALERTS_SPEED_GATE_KMH) return 0;
    return !(e == DMS_EVENT_DRIVER_NOT_VISIBLE || e == DMS_EVENT_PROLONGED_CLOSURE || e == DMS_EVENT_MICROSLEEP || e == DMS_EVENT_SLEEP || e == DMS_EVENT_EYES_CLOSED);
}

/* returns the index of the voiced event in ``ev`` or -1; fills the active mask */
static int arbiter_update(dms_monitor_t *m, double t, const dms_events_t *ev, uint32_t *active_mask)
{
    int order[DMS_MAX_EVENTS_PER_FRAME];
    for (int i = 0; i < ev->n; ++i) order[i] = i;
    for (int i = 1; i < ev->n; ++i) {            /* stable insertion sort, priority descending */
        int k = order[i], j = i - 1;
        while (j >= 0 && DMS_EVENT_PRIORITY[ev->items[order[j]].type] < DMS_EVENT_PRIORITY[ev->items[k].type]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = k;
    }
    int voiced = -1;
    for (int i = 0; i < ev->n; ++i) {
        const dms_revent_t *e = &ev->items[order[i]];
        if (DMS_EVENT_SEVERITY[e->type] == DMS_SEVERITY_INFO) continue;
        m->has_last_seen[e->type] = 1;
        m->last_seen[e->type] = t;
        if (!e->eligible) continue;
        if (voiced < 0) {
            if (t < m->suppressed_until[e->type] || speed_gated(m, e->type)) continue;
            /* one audible alert at a time: a lower-priority alert waits while a higher one was just voiced */
            if (m->has_last_voiced_any && DMS_EVENT_PRIORITY[e->type] < m->last_voiced_any_priority && t - m->last_voiced_any_t < ACTIVE_HOLD_S) continue;
            if (!m->has_last_voiced[e->type] || t - m->last_voiced[e->type] >= (double)cooldown_of(e->type)) {
                voiced = order[i];
                m->has_last_voiced[e->type] = 1;
                m->last_voiced[e->type] = t;
                m->has_last_voiced_any = 1;
                m->last_voiced_any_priority = DMS_EVENT_PRIORITY[e->type];
                m->last_voiced_any_t = t;
            }
        }
    }
    uint32_t mask = 0;
    for (int i = 0; i < DMS_EVENT_COUNT; ++i)
        if (m->has_last_seen[i] && t - m->last_seen[i] <= ACTIVE_HOLD_S) mask |= (uint32_t)1u << i;
    *active_mask = mask;
    return voiced;
}

void dms_monitor_acknowledge(dms_monitor_t *m, float t)
{
    /* repeated presses do not silence the device: at most ack_abuse_count within ack_abuse_window_s */
    while (m->ack_count > 0 && (double)t - m->ack_times[m->ack_head] > (double)DMS_ALERTS_ACK_ABUSE_WINDOW_S) { m->ack_head = (m->ack_head + 1) % 16; m->ack_count--; }
    if (m->ack_count >= DMS_ALERTS_ACK_ABUSE_COUNT) return;
    if (m->ack_count == 16) { m->ack_head = (m->ack_head + 1) % 16; m->ack_count--; }
    m->ack_times[(m->ack_head + m->ack_count) % 16] = (double)t;
    m->ack_count++;
    /* the critical family (closed eyes) and a blinded camera can never be acknowledged away */
    for (int i = 0; i < DMS_EVENT_COUNT; ++i) {
        if (is_fast_repeat((dms_event_type_t)i) || i == DMS_EVENT_DRIVER_NOT_VISIBLE) continue;
        if (m->has_last_seen[i] && (double)t - m->last_seen[i] <= ACTIVE_HOLD_S) m->suppressed_until[i] = (double)t + DMS_ALERTS_ACK_SUPPRESS_S;
    }
}

void dms_monitor_set_vehicle_speed(dms_monitor_t *m, float kmh)
{
    m->has_speed = kmh >= 0.0f;
    m->speed_kmh = kmh;
}

void dms_monitor_set_training_mean(dms_monitor_t *m, const float mean[4])
{
    memcpy(m->training_mean, mean, sizeof m->training_mean);
    stats_reset(m);
}

/* --- lifecycle --- */
static void runtime_reset(dms_monitor_t *m)
{
    m->has_t_last = m->has_last_face = m->has_absent_last_emit = m->absent_voiced = 0;
    m->has_t_prev_step = m->has_dt_typical = 0;
    m->has_prev_head = m->has_prev_head_dev = 0;
    m->unreadable_active = m->unreadable_emitted = 0;
    m->gw_head = m->gw_count = 0;
    m->has_last_gaze = 0;
}

int dms_monitor_init(dms_monitor_t *m, gazenet_t *net)
{
    memset(m, 0, sizeof *m);
    m->net = net;
    if (net) memcpy(m->training_mean, net->stats_mean, sizeof m->training_mean);
    stats_reset(m);
    dms_calib_init(&m->calib, m->calib_scratch);
    dms_attention_init(&m->att);
    dms_drowsy_init(&m->drow);
    arbiter_reset(m);
    runtime_reset(m);
    return 0;
}

void dms_monitor_reset(dms_monitor_t *m)
{
    stats_reset(m);
    dms_calib_reset(&m->calib);
    dms_attention_reset(&m->att);
    dms_drowsy_reset(&m->drow);
    arbiter_reset(m);
    runtime_reset(m);
}

void dms_monitor_reset_calibration(dms_monitor_t *m) { dms_calib_reset(&m->calib); }

/* --- the causal gaze median (monitor._filtered_gaze) --- */
static int sort_floats(float *a, int n)
{
    for (int i = 1; i < n; ++i) { float v = a[i]; int j = i - 1; while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
    return n;
}

static int filtered_gaze(dms_monitor_t *m, double t, const float *gaze, float out[3])
{
    if (!gaze) { m->gw_head = m->gw_count = 0; return 0; }
    float yaw, pitch;
    dms_vector_to_angles_deg(gaze, &yaw, &pitch);
    if (m->gw_count == GAZE_WINDOW_CAP) { m->gw_head = (m->gw_head + 1) % GAZE_WINDOW_CAP; m->gw_count--; }
    int slot = (m->gw_head + m->gw_count) % GAZE_WINDOW_CAP;
    m->gw_t[slot] = t; m->gw_yaw[slot] = yaw; m->gw_pitch[slot] = pitch;
    m->gw_count++;
    while (m->gw_count > 0 && m->gw_t[m->gw_head] < t - (double)DMS_FRONT_END_GAZE_MEDIAN_WINDOW_S) { m->gw_head = (m->gw_head + 1) % GAZE_WINDOW_CAP; m->gw_count--; }
    if (m->gw_count < 2) { memcpy(out, gaze, 3 * sizeof(float)); return 1; }
    float ys[GAZE_WINDOW_CAP], ps[GAZE_WINDOW_CAP];
    int n = m->gw_count;
    for (int i = 0; i < n; ++i) { int k = (m->gw_head + i) % GAZE_WINDOW_CAP; ys[i] = m->gw_yaw[k]; ps[i] = m->gw_pitch[k]; }
    sort_floats(ys, n);
    sort_floats(ps, n);
    float my = (n % 2) ? ys[n / 2] : 0.5f * (ys[n / 2 - 1] + ys[n / 2]);
    float mp = (n % 2) ? ps[n / 2] : 0.5f * (ps[n / 2 - 1] + ps[n / 2]);
    dms_angles_to_vector(my, mp, out);
    return 1;
}

/* --- the step (monitor._step) --- */
static void step(dms_monitor_t *m, double t, const float *gaze, const float *rotation, const dms_features_t *feat, int gaze_stale, dms_output_t *out)
{
    (void)rotation;
    dms_events_t *ev = &m->events;
    dms_events_clear(ev);
    int face_present = feat->face_present;
    memset(out, 0, sizeof *out);
    out->t = (float)t;
    out->face_present = face_present;
    out->gaze_yaw = out->gaze_pitch = out->head_yaw = out->head_pitch = out->head_roll = NAN;
    out->ref_yaw = out->ref_pitch = out->rel_left = out->rel_up = out->head_dev_deg = NAN;
    out->zone = -1;
    out->zone_kind = -1;
    out->zone_name = "UNKNOWN";
    out->perclos = -1.0f;
    out->prc = -1.0f;
    out->voiced = -1;
    out->gaze_stale = gaze_stale;
    m->t_last = t;
    m->has_t_last = 1;

    if (m->has_t_prev_step && t < m->t_prev_step - 1.0) dms_monitor_reset(m);   /* the clock went backwards: a stream restart */
    /* frame-period-proof accumulators: every tracker clips dt to max(max_dt_s, factor x the typical period) */
    {
        double raw_dt = m->has_t_prev_step ? t - m->t_prev_step : 0.0;
        if (raw_dt < 0.0) raw_dt = 0.0;
        if (raw_dt > 0.0 && (!m->has_dt_typical || raw_dt <= dms_maxf(1.0f, DMS_FRONT_END_DT_GAP_FACTOR * m->dt_typical))) {
            m->dt_typical = m->has_dt_typical ? 0.9f * m->dt_typical + 0.1f * (float)raw_dt : (float)raw_dt;
            m->has_dt_typical = 1;
        }
        m->t_prev_step = t;
        m->has_t_prev_step = 1;
        float eff_dt = dms_maxf(DMS_FRONT_END_MAX_DT_S, DMS_FRONT_END_DT_CLIP_PERIOD_FACTOR * (m->has_dt_typical ? m->dt_typical : 0.0f));
        m->calib.max_dt = m->att.max_dt = m->drow.max_dt = eff_dt;
    }

    /* drowsiness first: it decides whether the eyes are open (gaze usability).  It gets THIS
     * frame's head deviation against the resting head pose learned so far: a lowered-lid look
     * down must be recognised on the frame the lids drop, not a frame later (1 s on a slow device) */
    dms_drowsy_state_t ds;
    float pre_dev = 0.0f, pre_pitch_dev = 0.0f;
    int has_pre_dev = face_present && feat->has_head && dms_calib_head_deviation(&m->calib, feat->head_dir, &pre_dev, &pre_pitch_dev);
    dms_drowsy_update(&m->drow, t, feat, has_pre_dev ? &pre_dev : NULL, has_pre_dev ? &pre_pitch_dev : NULL, ev, &ds);
    int eyes_open = face_present ? ds.eyes_open : 0;

    /* head speed */
    float head_speed = 0.0f;
    if (feat->has_head && m->has_prev_head && t - m->prev_head_t > 1e-3)
        head_speed = dms_angular_distance_deg(feat->head_dir, m->prev_head_dir) / (float)(t - m->prev_head_t);
    if (feat->has_head) { memcpy(m->prev_head_dir, feat->head_dir, sizeof m->prev_head_dir); m->prev_head_t = t; m->has_prev_head = 1; }
    else if (!face_present) m->has_prev_head = 0;

    float filtered[3];
    int has_filtered = filtered_gaze(m, t, face_present && !gaze_stale ? gaze : NULL, filtered);
    float in_frame = face_present ? feat->in_frame_fraction : 0.0f;
    dms_quality_t q;
    q.face_present = face_present;
    q.in_frame_fraction = in_frame;
    q.eyes_open = eyes_open;
    q.vis_right = face_present ? feat->vis_right : 1.0f;
    q.vis_left = face_present ? feat->vis_left : 1.0f;
    q.head_speed_deg_s = head_speed;
    q.usable = face_present && has_filtered && in_frame >= DMS_FRONT_END_MIN_IN_FRAME_FRACTION && eyes_open;

    if (face_present && eyes_open) stats_push(m, feat->stats, t);

    dms_ref_state_t rs;
    int before = ev->n;
    dms_calib_update(&m->calib, t, q.usable ? filtered : NULL, &q, feat, ev, &rs);
    for (int i = before; i < ev->n; ++i) {
        if (ev->items[i].type == DMS_EVENT_DRIVER_CHANGE) {
            stats_reset(m);
            dms_drowsy_reset(&m->drow);
            dms_attention_reset(&m->att);
        } else if (ev->items[i].type == DMS_EVENT_CAMERA_MOVED) {
            /* a seat / camera move may be a driver swap without a face gap */
            stats_reset(m);
            dms_drowsy_reset(&m->drow);
            dms_attention_reset(&m->att);
        }
    }

    float rel[2];
    int has_rel = q.usable && rs.has_reference && has_filtered && dms_calib_relative_angles(&m->calib, filtered, &rel[0], &rel[1]);
    float head_dev = 0.0f, head_pitch_dev = 0.0f;
    int has_head_dev = face_present && feat->has_head && dms_calib_head_deviation(&m->calib, feat->head_dir, &head_dev, &head_pitch_dev);
    m->has_prev_head_dev = has_head_dev;
    m->prev_head_dev = head_dev;
    m->prev_head_pitch_dev = head_pitch_dev;

    dms_att_state_t as;
    dms_attention_update(&m->att, t, has_rel ? rel : NULL, q.usable, has_head_dev ? &head_dev : NULL, has_head_dev ? &head_pitch_dev : NULL,
                         rs.confidence, m->has_speed ? m->speed_kmh : -1.0f, ev, &as);

    /* face-presence state machine */
    if (face_present) {
        m->has_last_face = 1;
        m->last_face_t = t;
        m->has_absent_last_emit = 0;
        m->absent_voiced = 0;
    } else if (m->has_last_face) {
        double absent = t - m->last_face_t;
        int due = (!m->has_absent_last_emit && absent >= (double)DMS_ALERTS_DRIVER_ABSENT_S)
                  || (m->has_absent_last_emit && !m->absent_voiced && absent >= (double)DMS_ALERTS_DRIVER_ABSENT_ALERT_S)
                  || (m->absent_voiced && t - m->absent_last_emit >= (double)DMS_ALERTS_DRIVER_ABSENT_REPEAT_S);
        if (due) {
            m->has_absent_last_emit = 1;
            m->absent_last_emit = t;
            int audible = absent >= (double)DMS_ALERTS_DRIVER_ABSENT_ALERT_S;
            m->absent_voiced = m->absent_voiced || audible;
            dms_events_push(ev, DMS_EVENT_DRIVER_NOT_VISIBLE, t, m->last_face_t, (float)absent, "", audible);
        }
    }

    /* eyes unreadable (sunglasses, hidden iris): the face is tracked but no eye can be measured;
     * the gaze and closure rules are silent, only the head rules run - report it once per episode */
    int eyes_readable = 1;
    if (face_present) eyes_readable = isfinite(feat->ear_near) || isfinite(feat->ear);
    if (face_present && !eyes_readable) {
        if (!m->unreadable_active) { m->unreadable_active = 1; m->unreadable_since = t; }
        if (!m->unreadable_emitted && t - m->unreadable_since >= (double)DMS_ALERTS_EYES_UNREADABLE_S) {
            m->unreadable_emitted = 1;
            dms_events_push(ev, DMS_EVENT_EYES_UNREADABLE, t, m->unreadable_since, (float)(t - m->unreadable_since), "", 1);
        }
    } else {
        m->unreadable_active = 0;
        m->unreadable_emitted = 0;
    }

    if (DMS_ALERTS_MICROSLEEP_NEEDS_CALIBRATION && rs.confidence == DMS_CONF_NONE)
        for (int i = 0; i < ev->n; ++i)
            if (ev->items[i].type == DMS_EVENT_MICROSLEEP) ev->items[i].eligible = 0;   /* not yet driving as far as we can tell */
    uint32_t mask;
    int voiced = arbiter_update(m, t, ev, &mask);

    /* assemble */
    out->gaze_usable = q.usable;
    out->gaze_age_s = m->has_last_gaze ? (float)(t - m->t_gaze) : 0.0f;
    if (has_filtered) {
        memcpy(out->gaze, filtered, sizeof out->gaze);
        dms_vector_to_angles_deg(filtered, &out->gaze_yaw, &out->gaze_pitch);
    }
    if (has_rel) { out->rel_left = as.left_deg; out->rel_up = as.up_deg; }
    out->zone = as.zone >= 0 ? as.zone : -1;
    out->zone_kind = as.zone_kind;
    out->zone_name = dms_zone_name(as.zone);
    out->ref_yaw = rs.yaw;
    out->ref_pitch = rs.pitch;
    out->confidence = rs.confidence;
    out->ref_seconds = rs.admitted_s;
    out->ref_concentration = rs.concentration;
    out->calib_weight = rs.weight;
    out->head_mode_s = rs.head_mode_s;
    out->head_yaw = feat->has_head ? feat->head_yaw : NAN;
    out->head_pitch = feat->has_head ? feat->head_pitch : NAN;
    out->head_roll = feat->has_head ? feat->head_roll : NAN;
    out->head_dev_deg = has_head_dev ? head_dev : NAN;
    out->attention_buffer_s = as.buffer_s;
    out->offroad_30s = as.offroad_30s;
    out->glance_s = as.glance_s;
    out->prc = as.has_prc ? as.prc : -1.0f;
    out->gaze_sd_deg = as.has_prc ? as.gaze_sd_deg : -1.0f;
    out->openness = isfinite(ds.openness) ? ds.openness : 1.0f;
    out->perclos = ds.perclos_valid ? ds.perclos : -1.0f;
    out->blink_rate_per_min = ds.blink_rate_per_min;
    out->blink_mean_duration_s = ds.blink_mean_duration_s;
    out->yawns_10min = ds.yawn_count_window;
    out->yawn_active = ds.yawn_active;
    out->closure_s = ds.closure_duration_s;
    out->drowsiness_score = ds.score;
    out->drowsy_level = ds.level;
    out->glance_class = as.glance_class;
    out->exposure_60s = as.exposure_60s;
    out->offroad_glances_60s = as.offroad_glances_60s;
    out->road_share_60s = as.has_road_share ? as.road_share_60s : -1.0f;
    out->head_pitch_dev = has_head_dev ? head_pitch_dev : NAN;
    out->perclos_long = ds.perclos_long_valid ? ds.perclos_long : -1.0f;
    out->eyes_readable = eyes_readable;
    out->n_events = ev->n;
    for (int i = 0; i < ev->n; ++i) {
        dms_event_t *e = &out->events[i];
        e->type = ev->items[i].type;
        e->t = (float)ev->items[i].t;
        e->t_start = (float)ev->items[i].t_start;
        e->value = ev->items[i].value;
        e->audible = (i == voiced);
        memcpy(e->detail, ev->items[i].detail, sizeof e->detail);
    }
    out->voiced = voiced >= 0 ? (int)ev->items[voiced].type : -1;
    out->active_mask = mask;
}

int dms_monitor_process(dms_monitor_t *m, const dms_frame_t *frame, dms_output_t *out)
{
    double t = frame->t;
    const float *gaze = NULL, *rot = NULL;
    int stale = 0;
    dms_features_empty(t, &m->feat);
    if (frame->face_present && frame->landmarks && gaze_inputs_compute(frame->landmarks, frame->width, frame->height, frame->focal_scale, &m->inputs) == 0) {
        if (!frame->skip_gaze && m->net) {
            float med[4], context7[7];
            stats_current(m, med);
            gaze_inputs_full_context(&m->inputs, med, context7);
            if (gazenet_run(m->net, m->inputs.cloud, context7, m->inputs.validity, m->last_gaze, m->last_rot) == 0) {
                m->has_last_gaze = 1;
                m->t_gaze = t;
            }
        }
        if (m->has_last_gaze) {
            gaze = m->last_gaze;
            rot = m->last_rot;
            stale = (t - m->t_gaze) > (double)DMS_FRONT_END_GAZE_MAX_AGE_S;
        }
        dms_features_from_inputs(t, &m->inputs, rot, DMS_DROWSINESS_EAR_NEAR_RATIO, &m->feat);
    }
    if (frame->vehicle_speed_kmh >= 0.0f) dms_monitor_set_vehicle_speed(m, frame->vehicle_speed_kmh);
    step(m, t, gaze, rot, &m->feat, stale, out);
    return 0;
}

int dms_monitor_process_prediction(dms_monitor_t *m, const dms_frame_t *frame, const float gaze[3], const float rotation[9], dms_output_t *out)
{
    double t = frame->t;
    dms_features_empty(t, &m->feat);
    if (frame->face_present && frame->landmarks && gaze_inputs_compute(frame->landmarks, frame->width, frame->height, frame->focal_scale, &m->inputs) == 0)
        dms_features_from_inputs(t, &m->inputs, rotation, DMS_DROWSINESS_EAR_NEAR_RATIO, &m->feat);
    if (gaze && m->feat.face_present) { memcpy(m->last_gaze, gaze, sizeof m->last_gaze); if (rotation) memcpy(m->last_rot, rotation, sizeof m->last_rot); m->has_last_gaze = 1; m->t_gaze = t; }
    if (frame->vehicle_speed_kmh >= 0.0f) dms_monitor_set_vehicle_speed(m, frame->vehicle_speed_kmh);
    step(m, t, m->feat.face_present ? gaze : NULL, rotation, &m->feat, 0, out);
    return 0;
}

int dms_monitor_process_features(dms_monitor_t *m, double t, const void *feat, const float *gaze, const float *rotation,
                                 float vehicle_speed_kmh, dms_output_t *out)
{
    const dms_features_t *f = (const dms_features_t *)feat;
    if (gaze && f->face_present) { memcpy(m->last_gaze, gaze, sizeof m->last_gaze); if (rotation) memcpy(m->last_rot, rotation, sizeof m->last_rot); m->has_last_gaze = 1; m->t_gaze = t; }
    if (vehicle_speed_kmh >= 0.0f) dms_monitor_set_vehicle_speed(m, vehicle_speed_kmh);
    step(m, t, f->face_present ? gaze : NULL, rotation, f, 0, out);
    return 0;
}
