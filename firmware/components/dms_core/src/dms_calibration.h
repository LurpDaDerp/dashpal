/* Forward-gaze calibration: the C twin of dms/calibration.py (ForwardReference). */
#ifndef DMS_CALIBRATION_H
#define DMS_CALIBRATION_H

#include "dms_features.h"
#include "dms_monitor.h"
#include "dms_util.h"

/* the per-frame gaze quality record (monitor.GazeQuality) */
typedef struct {
    int face_present;
    float in_frame_fraction;
    int eyes_open;
    float vis_right, vis_left;
    float head_speed_deg_s;
    int usable;
} dms_quality_t;

typedef struct {
    dms_hist2d_t hist_long, hist_short, head_hist;
    dms_hist1d_t iris_x_hist, iris_y_hist, aperture_hist, iod_hist, cx_hist, cy_hist;
    dms_dscalar_t usable_short, recent_admitted, recent_agree;
    float shift_mass;
    int has_reference;
    float reference[3];
    dms_confidence_t confidence;
    int has_t_last;
    double t_last;
    int has_t_mode;
    double t_mode;
    int has_prev_head;
    float prev_head_dir[3];
    double prev_head_t;
    int absent;
    double absent_since;
    int stale_marked;
    int shift_active;
    double shift_since;
    int geometry_off;
    double geometry_off_since;
    int has_pre_gap;
    float pre_gap_ap, pre_gap_iy;
    int post_gap_active;
    double post_gap_t;
    float post_gap_sum_ap, post_gap_sum_iy;
    int post_gap_n;
    int has_long_mode;
    float long_mode[3];     /* x, y, share */
    int has_short_mode;
    float short_mode[3];
    int has_head_mode;
    float head_mode_xy[2];
    float head_mode_vec[3];
    float concentration, short_concentration;
    int has_t_ref_move;
    double t_ref_move;
    int long_jump_active;
    double long_jump_since;
    int has_short_distance;
    float short_distance;
    float last_weight;
    float max_dt;           /* dt clip, set by the monitor every frame (frame-period-proof accumulators) */
    float *scratch;         /* 2 * nx * ny floats for the mode search (owned by the monitor) */
} dms_calib_t;

typedef struct {
    int has_reference;
    float reference[3];
    float yaw, pitch;
    dms_confidence_t confidence;
    float admitted_s;
    float concentration;
    int has_short_distance;
    float short_distance;
    int has_head_mode;
    float head_mode_xy[2];
    float head_mode_s;
    float weight;
} dms_ref_state_t;

int dms_calib_init(dms_calib_t *c, float *scratch);
void dms_calib_reset(dms_calib_t *c);
/* ``gaze`` NULL = no usable gaze this frame; ``feat`` may have face_present 0. */
void dms_calib_update(dms_calib_t *c, double t, const float *gaze, const dms_quality_t *q, const dms_features_t *feat,
                      dms_events_t *events, dms_ref_state_t *state);
int dms_calib_relative_angles(const dms_calib_t *c, const float gaze[3], float *dyaw, float *dpitch);
/* (angle, pitch deviation) of the head direction against the head mode; 0 when unknown */
int dms_calib_head_deviation(const dms_calib_t *c, const float *head_dir, float *angle, float *pitch_dev);

#endif /* DMS_CALIBRATION_H */
