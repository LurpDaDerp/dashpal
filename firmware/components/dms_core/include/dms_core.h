/* dms-core: the driver-monitoring decision engine in portable C99 - the twin of dms/engine.py.
 *
 * One dms_input_t (per-frame features + vehicle context) in, one dms_output_t (state, events,
 * what to sound) out; it never sees pixels.  Every threshold is a field of dms_config_t
 * (dms_config_gen.h, generated from dms/config.py; override at run time with dms_config_set).
 * tests/test_c_core_parity.py replays the same feature streams through this engine and the
 * Python reference and requires the same events at the same frames.
 *
 * Conventions: angles in degrees; camera frame +x image right, +y down; gaze / head yaw + =
 * toward image right, pitch + = up; driver-relative yaw is POSITIVE TOWARD THE PASSENGER.
 * NaN marks an unknown input.  All time in seconds from a monotonic clock.
 *
 * Memory: dms_core_sizeof() bytes (a few hundred KB: rings sized by DMS_CAP_*), caller-owned
 * (PSRAM on the ESP32).  Nothing is allocated after dms_core_init. */
#ifndef DMS_CORE_H
#define DMS_CORE_H

#include <stddef.h>
#include <stdint.h>

#include "dms_config_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DMS_MAX_EVENTS 16

/* == dms/features.py FrameInput (field order = the CSV feature log's column order) */
typedef struct {
    double t;
    int face;                         /* 1 when a face was found this frame */
    double det_score;                 /* face-presence confidence 0..1 */
    double in_frame;                  /* share of the 478 landmarks inside the image */
    double gaze_yaw, gaze_pitch;      /* camera frame, deg; NaN = no gaze this frame */
    double gaze_age;                  /* seconds since the gaze network produced this gaze */
    double head_yaw, head_pitch, head_roll;   /* camera frame, deg (landmark Procrustes) */
    double ear_r, ear_l;              /* 6-point eye aspect ratios on the weak3d cloud */
    double eye_w_r, eye_w_l;          /* projected eye widths (the nearer eye is wider) */
    double vis_r, vis_l;              /* far-eye gate visibility 0..1 */
    double mar;                       /* inner-lip gap (13-14) / mouth width (61-291) */
    double mouth_w;                   /* mouth width / outer-eye-corner distance (3-D) */
    double iod;                       /* projected interocular distance, frame widths */
    double box_x, box_y;              /* eye midpoint, aspect-corrected frame-width units */
    double brightness, sharpness;     /* face-region mean luma 0-255 / Laplacian variance; NaN unknown */
    double sig[DMS_SIGNATURE_LEN];    /* face-shape signature (face_geometry.signature) */
    double speed_kmh;                 /* NaN = no speed source */
    double yaw_rate_dps;              /* + = turning left; NaN unknown */
    double local_min;                 /* local minutes since midnight; NaN unknown */
    double lower_lid_r, lower_lid_l;  /* lower-lid offset from the eye-corner line, eye widths, + = down (front end) */
    double closed_p_r, closed_p_l;    /* eye-closure probability 0..1 of an eye model head (closed vs looking down);
                                       * NaN = absent (the front end sets NaN: set them after dms_frontend_process) */
    double phone_handheld;            /* 1 on the frame the device's behaviour model + temporal rule saw a handheld phone at the
                                       * ear, 0 otherwise; NaN = no behaviour model (the front end sets NaN) */
    double phone_live;                /* 1 while a linked phone is live (its last STATE within its TTL), 0 with none; NaN =
                                       * no phone link known: the no-face rules go by the speed alone (copied from the context) */
    double scene_luma;                /* mean luma 0-255 of the whole frame (step 8) on every frame, with or without a face; NaN =
                                       * unknown: the no-face rule's too-dark / too-bright test is off (the front end sets NaN
                                       * whatever the context holds: set it after dms_frontend_process) */
    double iris_x, iris_y;            /* the pupils' place in the eyes in the head's own frame, eye widths, + toward image right /
                                       * down (features.py iris_in_head); NaN = no readable eye (the calibration's eye cue) */
    double aim_place;                 /* the camera's placement 0..1: the aim score without its light part (dms_aim_placement) */
    double aim_limit;                 /* which part set it: 0 frame, 1 size, 2 angle, 3 roll; -1 no face (the aim watch); NaN
                                       * not measured (a recording from before the placement: the watch counts nothing) */
} dms_input_t;

typedef struct {
    int type;                         /* dms_event_type_t */
    double t, t_start, value;
    char detail[24];
    unsigned char tier, audible, clip;
} dms_event_t;

typedef enum { DMS_Q_TRACKING = 0, DMS_Q_HEAD_ONLY = 1, DMS_Q_LOST = 2 } dms_quality_t;
typedef enum { DMS_G_VALID = 0, DMS_G_HEAD = 1, DMS_G_LOOK_BACK = 2, DMS_G_NONE = 3 } dms_gaze_mode_t;
typedef enum { DMS_CAL_NONE = 0, DMS_CAL_PROVISIONAL = 1, DMS_CAL_CALIBRATED = 2, DMS_CAL_LOW_CONFIDENCE = 3 } dms_calib_status_t;
typedef enum { DMS_SRC_NONE = 0, DMS_SRC_RECENTRE = 1, DMS_SRC_SEED = 2, DMS_SRC_RUNNING = 3, DMS_SRC_STAGE1 = 4, DMS_SRC_BUMP = 5 } dms_calib_source_t;
typedef enum { DMS_FATIGUE_ALERT = 0, DMS_FATIGUE_EARLY = 1, DMS_FATIGUE_DROWSY = 2, DMS_FATIGUE_SEVERE = 3 } dms_fatigue_level_t;

/* == dms/engine.py EngineOutput */
typedef struct {
    double t;
    int quality;                      /* dms_quality_t */
    int gaze_mode;                    /* dms_gaze_mode_t */
    double fps;
    double gaze_yaw, gaze_pitch;      /* smoothed camera-frame gaze */
    double head_yaw, head_pitch, head_roll;
    double head_rel_yaw, head_rel_pitch;
    double rel_yaw, rel_pitch;        /* driver-relative gaze (passenger +) from the road centre */
    int zone;                         /* index into cfg.zones, n_zones = OTHER, -1 = none */
    int zone_category;                /* dms_category_t, -1 = none */
    int calib_status, calib_source;   /* dms_calib_status_t, dms_calib_source_t */
    int calibrated;
    int ready;                        /* the initial calibration passed (DMS_EV_CALIBRATED): every rule may alert */
    int look_down;                    /* look-down evidence on this frame */
    int eyes_lowered;                 /* lids lowered by a downward look (not a closure) */
    int other_face;                   /* the face in view is not the driver's (treated as no face) */
    double centre_yaw, centre_pitch, radius, calib_progress;
    int warmup;
    double speed_kmh;
    int speed_known;
    double buffer_s, buffer_max_s, glance_s, vats_s, prc;
    double openness;
    int eyes_closed;
    double closure_s, perclos, blink_rate_pm, yawns_15min;
    double fatigue_score;
    int fatigue_level, fatigue_active;  /* dms_fatigue_level_t */
    int sound;                        /* DMS_SOUND_NONE / _WARNING / _CRITICAL / _NO_FACE: the continuous pattern */
    int chime;                        /* 1: play the advisory chime once, now */
    int critical_level;               /* 0..critical_levels-1: louder every 2 s */
    int aim_state;                    /* the aim watch: 0 undecided, 1 the camera placed well enough, 2 it needs re-aiming */
    int n_events;
    dms_event_t events[DMS_MAX_EVENTS];
} dms_output_t;

/* == DmsCore.trip_summary() (numbers only; the firmware formats the JSON) */
typedef struct {
    double trip_s, drive_s, calibrated_after_s;   /* NaN = never */
    int counts[DMS_EVENT_COUNT];
    int audible[DMS_EVENT_COUNT];
    int tags[DMS_EVENT_COUNT];
    double longest_glance_s;
    int longest_glance_zone;                      /* zone index, n_zones = OTHER, -1 none */
    int glances_over_2s;
    double eyes_off_road_share, non_driving_share, mirror_checks_per_min;   /* NaN = no data */
    double zone_s[DMS_MAX_ZONES + 1];
    double attention_score;
} dms_summary_t;

typedef struct dms_core dms_core_t;   /* opaque */

size_t dms_core_sizeof(void);
size_t dms_input_sizeof(void);
size_t dms_output_sizeof(void);
size_t dms_summary_sizeof(void);
size_t dms_config_sizeof(void);

/* Copies the config; returns 0, or -1 if dms_config_validate fails. */
int dms_core_init(dms_core_t *core, const dms_config_t *cfg);
/* A new trip (power-on, a new drive): everything cleared - every drive calibrates afresh; the
 * engine holds exactly one calibration (the current driver's) and nothing persists. */
void dms_core_reset(dms_core_t *core);
int dms_core_step(dms_core_t *core, const dms_input_t *in, dms_output_t *out);
/* Button long press / app: restart Stage 1 (baselines kept).  Logged on the next step. */
void dms_core_force_recalibration(dms_core_t *core, double t);
/* The driver says the last alert was wrong; 1 if there was one to tag (logged on the next step). */
int dms_core_tag_last_alert(dms_core_t *core, double t);
/* Trip end: final zone learning; ZONE_LEARNED events land in out (n_events). */
int dms_core_end_trip(dms_core_t *core, double t, dms_output_t *out);
void dms_core_summary(const dms_core_t *core, dms_summary_t *out);
const dms_config_t *dms_core_config(const dms_core_t *core);
/* The aim watch now (dms/aim_watch.py): its leaky buckets in seconds and its state (0 undecided, 1 placed well, 2 needs
 * re-aiming), for the console's status line. */
void dms_core_aim_watch(const dms_core_t *core, double *bad_s, double *good_s, int *state);

#ifdef __cplusplus
}
#endif
#endif /* DMS_CORE_H */
