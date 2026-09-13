/* Attention rules: the C twin of dms/attention.py (AttentionRules). */
#ifndef DMS_ATTENTION_H
#define DMS_ATTENTION_H

#include "dms_monitor.h"
#include "dms_util.h"

#define DMS_ATT_OFFROAD_CAP ((int)DMS_ATTENTION_VATS_WINDOW_S * (int)DMS_RING_FPS + 8)
#define DMS_ATT_PRC_CAP ((int)DMS_ATTENTION_PRC_WINDOW_S * (int)DMS_RING_FPS + 8)
#define DMS_ATT_PHONE_CAP 64

#define DMS_ZONE_UNKNOWN (-2)
#define DMS_ZONE_OTHER (-1)

typedef struct {
    int has_t_last;
    double t_last;
    float max_dt;                 /* set by the monitor every frame */
    int usable;                   /* this frame's gaze usability (head rules are audible only when 0) */
    /* A1 */
    int far_active;
    double far_since;
    int far_zone;                 /* zone index at the start of the far glance */
    int far_confirmed, far_audible;
    dms_ecount_t phone_glances;
    double phone_times[DMS_ATT_PHONE_CAP];
    int phone_counted_this_glance;
    int has_phone_last_emit;
    double phone_last_emit;
    /* A2 */
    int glance_active;
    double glance_since;
    int glance_mirror_only;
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
} dms_att_state_t;

void dms_attention_init(dms_attention_t *a);
void dms_attention_reset(dms_attention_t *a);
/* rel: (dyaw, dpitch) camera-relative deviation or NULL; head_dev / pitch_dev: NULL when unknown */
void dms_attention_update(dms_attention_t *a, double t, const float *rel, int usable, const float *head_dev, const float *pitch_dev,
                          dms_confidence_t confidence, dms_events_t *events, dms_att_state_t *st);
/* driver-relative angles and the zone classifier (attention.driver_relative / classify) */
void dms_driver_relative(float dyaw, float dpitch, float *left, float *up);
int dms_classify_zone(float left, float up, float provisional_margin);   /* zone index or DMS_ZONE_OTHER */
const char *dms_zone_name(int zone);
int dms_zone_kind(int zone);

#endif /* DMS_ATTENTION_H */
