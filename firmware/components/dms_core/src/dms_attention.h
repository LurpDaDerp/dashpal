/* Attention rules: the C twin of dms/attention.py (AttentionRules). */
#ifndef DMS_ATTENTION_H
#define DMS_ATTENTION_H

#include "dms_monitor.h"
#include "dms_util.h"

#define DMS_ATT_OFFROAD_CAP ((int)DMS_ATTENTION_VATS_WINDOW_S * (int)DMS_RING_FPS + 8)
#define DMS_ATT_PRC_CAP ((int)DMS_ATTENTION_PRC_WINDOW_S * (int)DMS_RING_FPS + 8)
#define DMS_ATT_EXPO_CAP ((int)DMS_ATTENTION_EXPOSURE_WINDOW_S * (int)DMS_RING_FPS + 8)
/* phone glances: each needs a phone_glance_min_s dwell plus a glance_gap_tolerance_s return,
 * so at most ~34 fit in the 30-s window */
#define DMS_ATT_PHONE_CAP 64
/* counted glance starts: a counted glance lasts >= glance_count_min_s and ends only after a
 * glance_gap_tolerance_s return, so at most window / 0.6 s = 100 (+1) fit in the 60-s window */
#define DMS_ATT_GLANCE_CAP 128
/* head-pitch median ring (attention.PITCH_FILTER_MAX: a look_filter_s window up to 64 fps) */
#define DMS_ATT_PITCH_FILTER_CAP 64

#define DMS_ZONE_UNKNOWN (-2)
#define DMS_ZONE_OTHER (-1)
/* head-pitch override zones (attention.LOOK_DOWN / LOOK_UP): kind FAR, not in DMS_ZONES */
#define DMS_ZONE_LOOK_DOWN (-3)
#define DMS_ZONE_LOOK_UP (-4)

/* glance classes, in increasing severity (attention.FORWARD .. CABIN); -1 = none */
#define DMS_GLANCE_NONE (-1)
#define DMS_GLANCE_FORWARD 0
#define DMS_GLANCE_DRIVING_TASK 1
#define DMS_GLANCE_LATERAL 2
#define DMS_GLANCE_CABIN 3

typedef struct {
    int has_t_last;
    double t_last;
    float max_dt;                 /* set by the monitor every frame */
    int usable;                   /* this frame's gaze usability (head rules are audible only when 0) */
    /* head-pitch override (median-filtered pitch, hysteresis; attention.TimeMedian) */
    int pf_head, pf_count;
    double pf_t[DMS_ATT_PITCH_FILTER_CAP];
    float pf_v[DMS_ATT_PITCH_FILTER_CAP];
    int look_down, look_up;
    /* A1 */
    int far_active;
    double far_since;
    int far_zone;                 /* zone index at the start of the far glance */
    int far_confirmed;
    dms_ecount_t phone_glances;
    double phone_times[DMS_ATT_PHONE_CAP];
    int phone_active;             /* a LAP / LOOK_DOWN dwell of the running glance */
    double phone_since;
    int phone_counted_this_glance;
    int has_phone_last_emit;
    double phone_last_emit;
    /* A2 */
    int glance_active;
    double glance_since;
    int glance_rank;              /* the most severe DMS_GLANCE_* class the running glance visited */
    int glance_counted;           /* pushed into glance_starts */
    double glance_head_sum;       /* lateral eye-head coupling guard: head deviation summed over the glance ... */
    int glance_head_n;            /* ... over this many frames */
    int road_active;
    double road_since;
    int has_glance_last_emit;
    double glance_last_emit;
    int glance_stare_emitted;
    int unusable_active;
    double unusable_since;
    /* A3 */
    dms_twin_t offroad;
    double offroad_ts[DMS_ATT_OFFROAD_CAP];
    float offroad_vals[DMS_ATT_OFFROAD_CAP];
    int mirror_dwell_active;
    double mirror_dwell_since;
    int has_vats_last_emit;
    double vats_last_emit;
    /* A4 */
    float buffer;
    int onroad_active;
    double onroad_since;
    int offroad_active;
    double offroad_since;
    int has_buffer_last_emit;
    double buffer_last_emit;
    int delay_zone_active;
    double delay_zone_since;
    /* A5: channels inside, usable, l, u, l2, u2 */
    dms_twin_t prc;
    double prc_ts[DMS_ATT_PRC_CAP];
    float prc_vals[DMS_ATT_PRC_CAP * 6];
    int has_prc_last_emit;
    double prc_last_emit;
    int has_last_mirror;
    double last_mirror_t;
    int has_mirror_check_last_emit;
    double mirror_check_last_emit;
    int has_enabled_since;
    double enabled_since;
    /* A6 */
    int head_turn_active;
    double head_turn_since;
    int head_down_active;
    double head_down_since;
    int has_head_turn_last_emit;
    double head_turn_last_emit;
    int has_head_down_last_emit;
    double head_down_last_emit;
    /* display: channels exposure (weighted off-road), forward, total over exposure_window_s
     * (attention.exposure / share_forward / share_total: one push per frame each, same timestamps) */
    dms_twin_t expo;
    double expo_ts[DMS_ATT_EXPO_CAP];
    float expo_vals[DMS_ATT_EXPO_CAP * 3];
    dms_ecount_t glance_starts;
    double glance_start_times[DMS_ATT_GLANCE_CAP];
} dms_attention_t;

typedef struct {
    int zone;                 /* index into DMS_ZONES, DMS_ZONE_OTHER, DMS_ZONE_UNKNOWN */
    int zone_kind;            /* dms_zone_kind_t, -1 unknown */
    float left_deg, up_deg;   /* NaN when unknown */
    float buffer_s;
    float offroad_30s;
    float glance_s;
    float far_glance_s;
    int has_prc;
    float prc, gaze_sd_deg;
    float head_turned_s, head_down_s;
    int enabled;
    int glance_class;         /* DMS_GLANCE_*; DMS_GLANCE_NONE without a calibrated reading */
    float exposure_60s;       /* severity-weighted off-road seconds over exposure_window_s (display) */
    int offroad_glances_60s;  /* non-forward glances >= glance_count_min_s started within the window */
    int has_road_share;       /* road_share_60s valid (half the window of calibrated reading time) */
    float road_share_60s;
    int look_down;            /* head-pitch LOOK_DOWN override active */
} dms_att_state_t;

void dms_attention_init(dms_attention_t *a);
void dms_attention_reset(dms_attention_t *a);
/* rel: (dyaw, dpitch) camera-relative deviation or NULL; head_dev / pitch_dev: NULL when unknown;
 * speed_kmh: vehicle speed, < 0 (or NaN) = unknown */
void dms_attention_update(dms_attention_t *a, double t, const float *rel, int usable, const float *head_dev, const float *pitch_dev,
                          dms_confidence_t confidence, float speed_kmh, dms_events_t *events, dms_att_state_t *st);
/* driver-relative angles and the zone classifier (attention.driver_relative / classify) */
void dms_driver_relative(float dyaw, float dpitch, float *left, float *up);
int dms_classify_zone(float left, float up, float provisional_margin);   /* zone index or DMS_ZONE_OTHER */
const char *dms_zone_name(int zone);   /* also "OTHER", "LOOK_DOWN", "LOOK_UP", "UNKNOWN" */
int dms_zone_kind(int zone);           /* dms_zone_kind_t, -1 unknown */
const char *dms_glance_class_name(int glance_class);   /* "none", "forward", "driving_task", "lateral", "cabin" */

#endif /* DMS_ATTENTION_H */
