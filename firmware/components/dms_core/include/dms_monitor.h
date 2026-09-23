/* Driver monitor: the C twin of dms/monitor.py (calibration + attention + drowsiness + arbiter).
 *
 * One call per camera frame.  Everything is time-based (seconds from a monotonic clock);
 * nothing assumes a frame rate.  The thresholds come from dms_config_gen.h (generated from
 * dms/config.py) and the event vocabulary from the same header.  Implemented in
 * src/dms_monitor.c (+ dms_calibration.c, dms_attention.c, dms_drowsiness.c); the host
 * parity test (tests/test_c_parity.py) replays the same recorded stream through this API and
 * through the Python reference and compares the outputs.
 */
#ifndef DMS_MONITOR_H
#define DMS_MONITOR_H

#include <stddef.h>
#include <stdint.h>

#include "dms_config_gen.h"
#include "gazenet.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DMS_MAX_EVENTS_PER_FRAME 8

/* dms_output_t.active_mask is a uint32 (bit 1 << dms_event_type_t): the event vocabulary must
 * fit.  C99 compile-time assert (a negative array size fails the build). */
typedef char dms_event_count_fits_active_mask[(DMS_EVENT_COUNT <= 32) ? 1 : -1];

typedef enum { DMS_CONF_NONE = 0, DMS_CONF_PROVISIONAL = 1, DMS_CONF_CONFIRMED = 2, DMS_CONF_STALE = 3 } dms_confidence_t;
typedef enum { DMS_LEVEL_ALERT = 0, DMS_LEVEL_DROWSY = 1, DMS_LEVEL_SEVERE = 2 } dms_drowsy_level_t;

typedef struct {
    dms_event_type_t type;
    float t;          /* emission time */
    float t_start;    /* when the condition began */
    float value;      /* duration s / PERCLOS / count ... (rule specific) */
    int audible;      /* 1 when the arbiter voices it this frame */
    char detail[16];  /* zone name, "alert", "repeat" ... */
} dms_event_t;

/* Per-frame input: the single-pass MediaPipe landmarks of the frame (or face_present 0). */
typedef struct {
    float t;                       /* seconds, monotonic */
    int face_present;
    const float *landmarks;        /* 478 x 3, MediaPipe normalized (x/W, y/H, z/W); NULL when no face */
    int width, height;             /* frame size in pixels */
    float focal_scale;             /* fx / width of the camera */
    float vehicle_speed_kmh;       /* < 0 = unknown (rules stay active) */
    int skip_gaze;                 /* 1: do not run the gaze network this frame - reuse the last gaze (the
                                      landmark rules still run); the gaze counts as unusable once older
                                      than DMS_FRONT_END_GAZE_MAX_AGE_S */
} dms_frame_t;

/* Per-frame output (a plain struct; the firmware prints it as JSON on the serial port). */
typedef struct {
    float t;
    int face_present;
    int gaze_usable;               /* eyes open, in frame, face present, gaze fresh */
    float gaze_age_s;              /* seconds since the gaze network last ran */
    float gaze[3];                 /* stored-convention unit vector (camera frame) */
    float gaze_yaw, gaze_pitch;    /* camera-frame degrees */
    float head_yaw, head_pitch, head_roll;
    dms_confidence_t confidence;
    float ref_yaw, ref_pitch;      /* forward reference, camera-frame degrees */
    float ref_seconds;             /* admitted seconds behind the reference */
    float ref_concentration;
    float rel_left, rel_up;        /* driver-relative deviation from the reference, degrees */
    int zone;                      /* index into DMS_ZONES, -1 = none (unusable / uncalibrated) */
    float attention_buffer_s;      /* AttenD buffer */
    float offroad_30s;             /* eyes-off-road seconds in the VATS window */
    float glance_s;                /* current off-road glance duration */
    float openness;                /* 0 closed .. 1 open */
    float perclos;                 /* < 0 when not yet valid */
    float blink_rate_per_min;
    int yawns_10min;
    float drowsiness_score;
    dms_drowsy_level_t drowsy_level;
    int n_events;
    dms_event_t events[DMS_MAX_EVENTS_PER_FRAME];
    int voiced;                    /* dms_event_type_t of the alert voiced this frame, or -1 */
    /* --- appended fields (the C port; append-only) --- */
    int zone_kind;                 /* dms_zone_kind_t of ``zone``; DMS_ZONE_KIND_OTHER when zone == -1 and the gaze was usable; -1 unknown */
    const char *zone_name;         /* "UNKNOWN", "OTHER" or DMS_ZONES[zone].name */
    uint32_t active_mask;          /* bit (1 << dms_event_type_t) for every alert type heard from in the last 3 s */
    float head_dev_deg;            /* head direction vs the resting head pose (NaN unknown) */
    float calib_weight;            /* admission weight of this frame into the calibration */
    float prc;                     /* percent road centre over the window (< 0 when not yet valid) */
    float gaze_sd_deg;
    float blink_mean_duration_s;
    int yawn_active;
    float closure_s;               /* current eye-closure duration */
    float head_mode_s;             /* admitted seconds behind the resting head pose */
    int gaze_stale;                /* 1 when a reused gaze prediction was older than DMS_FRONT_END_GAZE_MAX_AGE_S */
    /* --- behaviour rework (docs/DESIGN.md §5, §6; append-only) --- */
    int glance_class;              /* -1 none, 0 forward, 1 driving_task, 2 lateral, 3 cabin (the current glance's class) */
    float exposure_60s;            /* severity-weighted off-road seconds over the last 60 s (display) */
    int offroad_glances_60s;       /* non-forward glances started within the last 60 s */
    float road_share_60s;          /* forward share of the calibrated reading time over 60 s; < 0 = not yet valid */
    float head_pitch_dev;          /* head pitch relative to the resting head pose (+ up); NaN unknown */
    float perclos_long;            /* PERCLOS over the long window (180 s); < 0 = not yet valid */
    int eyes_readable;             /* 0 while the face is present but the eyes are unmeasurable */
} dms_output_t;

typedef struct dms_monitor dms_monitor_t;   /* opaque; allocate dms_monitor_sizeof() bytes (PSRAM ok) */

size_t dms_monitor_sizeof(void);
/* ``net`` may be NULL: then the caller supplies the gaze through dms_monitor_process_prediction. */
int dms_monitor_init(dms_monitor_t *m, gazenet_t *net);
void dms_monitor_reset(dms_monitor_t *m);                 /* new journey: everything cleared */
void dms_monitor_reset_calibration(dms_monitor_t *m);     /* the demo's C key */
void dms_monitor_acknowledge(dms_monitor_t *m, float t);  /* driver acknowledged: suppress the active alert for DMS_ALERTS_ACK_SUPPRESS_S */
/* Full pipeline: landmarks -> inputs -> gaze network -> rules. */
int dms_monitor_process(dms_monitor_t *m, const dms_frame_t *frame, dms_output_t *out);
/* Rules only, with a gaze vector + head rotation computed elsewhere (parity tests, replays). */
int dms_monitor_process_prediction(dms_monitor_t *m, const dms_frame_t *frame,
                                   const float gaze[3], const float rotation[9], dms_output_t *out);
/* Rules only, from precomputed features (synthetic streams, tests): ``feat`` must be a
 * dms_features_t (dms_features.h); ``gaze`` / ``rotation`` NULL = none this frame. */
struct dms_features;   /* forward declaration; the concrete type is dms_features_t */
int dms_monitor_process_features(dms_monitor_t *m, double t, const void *feat, const float *gaze, const float *rotation,
                                 float vehicle_speed_kmh, dms_output_t *out);
/* The training-population mean of the four subject statistics (the network context before the
 * driver's median exists).  Taken from the network blob in dms_monitor_init when ``net`` is
 * given; set it explicitly otherwise (the rules do not depend on it). */
void dms_monitor_set_training_mean(dms_monitor_t *m, const float mean[4]);
void dms_monitor_set_vehicle_speed(dms_monitor_t *m, float kmh);   /* < 0 = unknown */
size_t dms_output_sizeof(void);      /* sizeof(dms_output_t), for ctypes mirrors */
size_t dms_frame_sizeof(void);

#ifdef __cplusplus
}
#endif
#endif /* DMS_MONITOR_H */
