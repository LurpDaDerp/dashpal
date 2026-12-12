/* DashPal 4.0 driver-monitoring engine, C twin of the Python reference dms/ (docs/ENGINE.md).
 *
 * One FRAME from the vision board (architecture section 6; its time already mapped to XIAO uptime seconds) plus the XIAO
 * context in, one dms_out_t out: BLE events in the frozen vocabulary (ids 0-32), the continuous sound, the advisory chime,
 * the critical level, eyes_closed for the LIVE bit, the aim state with its severity (aim_level) and the STATUS state.
 *
 *   static dms_engine_t eng;                       // or heap_caps_malloc(dms_engine_size(), MALLOC_CAP_SPIRAM) once at boot
 *   dms_engine_init(&eng, &dms_config_default);    // dms_engine_config.h, generated from dms/config_default.json
 *   dms_engine_step(&eng, &frame, &ctx, &out);     // every FRAME
 *   dms_engine_tick(&eng, t_now, &ctx, &out);      // at least every 0.5 s when no FRAME arrived (camera stall, pause)
 *   dms_engine_recalibrate(&eng, t_now);           // button hold, app COMMAND 2, end of an aiming stream
 *
 * The engine never allocates memory: every buffer is a fixed array inside dms_engine_t, sized from the configuration by the
 * generator (DMS_CAP_* in dms_engine_config.h). dms_engine_t holds no pointers, so a copy (memcpy) is a full snapshot.
 *
 * Time rule (as dms): a FRAME (or no-data slot) whose time is not finite, or not later than the last accepted one, is
 * dropped before it touches any state; the output repeats the last state with no events and dropped = 1.
 *
 * Precision: times and every timer or running sum are double (absolute uptimes reach 1e5 s while the timer edges are
 * tested with 1e-9 s tolerances, and the PERCLOS sums add and subtract for hours); the geometry is double as well, so the
 * host build reproduces dms frame by frame (tests/test_engine4_c_parity.py). The histogram blur, the only large loop, is
 * scanned in float32 and its top candidates are re-evaluated exactly in double (see dms_calib.c). Building with
 * DMS_ENGINE_FAST_GEOMETRY=1 runs the once-a-second centre loops (spherical median, centre refinement) in float32 instead;
 * README.md gives the measured parity cost of that option and the CPU estimates.
 */
#ifndef DMS_ENGINE_H
#define DMS_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#include "dms_engine_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* FRAME flag bits (architecture section 6) */
#define DMS_F_FACE (1u << 0)
#define DMS_F_GAZE (1u << 1)
#define DMS_F_HEAD_R (1u << 2)
#define DMS_F_EYE_OK_R (1u << 3)
#define DMS_F_EYE_OK_L (1u << 4)
#define DMS_F_LID (1u << 5)
#define DMS_F_R_DROWSY (1u << 6)
#define DMS_F_HEAD_PITCH (1u << 7)
#define DMS_F_DET_RAN (1u << 8)
#define DMS_F_IR (1u << 9)
#define DMS_F_GAZE_RAN (1u << 10)
#define DMS_F_MIRRORED (1u << 11)

/* frozen BLE event ids (docs/BLE_PROTOCOL.md 3.1). DMS_EV_FACE_LOST is reserved: the engine never raises it (a face out of
 * view is STATUS DMS_ST_NO_FACE, not an alert); the id is kept so it is never reused. */
enum {
    DMS_EV_MICROSLEEP = 0, DMS_EV_SLEEP = 1, DMS_EV_UNRESPONSIVE = 2, DMS_EV_LONG_GLANCE = 3, DMS_EV_VATS = 4, DMS_EV_FACE_LOST = 5,
    DMS_EV_FATIGUE_DROWSY = 6, DMS_EV_MONITORING_LIMITED = 11, DMS_EV_GLANCE = 12, DMS_EV_YAWN = 14, DMS_EV_CALIBRATED = 20,
    DMS_EV_CALIBRATION_RESET = 22, DMS_EV_CAMERA_BUMP = 23, DMS_EV_RECENTRED = 25, DMS_EV_NUISANCE_TAG = 28,
    DMS_EV_MONITORING_RESTORED = 29, DMS_EV_CRITICAL_STAND_DOWN = 31, DMS_EV_CAMERA_AIM = 32, DMS_EV_COUNT = 33
};

/* event detail texts (dms Event.detail); NUISANCE_TAG carries DMS_DETAIL_EVENT_BASE + the tagged event's id */
enum {
    DMS_DETAIL_NONE = 0, DMS_DETAIL_LEFT, DMS_DETAIL_RIGHT, DMS_DETAIL_UP, DMS_DETAIL_DOWN, DMS_DETAIL_NO_RETURN,
    DMS_DETAIL_EYES_CLOSED, DMS_DETAIL_NO_RETURN_CRITICAL, DMS_DETAIL_HEAD_ONLY, DMS_DETAIL_FACE_GONE, DMS_DETAIL_BUMP,
    DMS_DETAIL_GAP, DMS_DETAIL_YOUNG, DMS_DETAIL_SHIFT, DMS_DETAIL_FRAME, DMS_DETAIL_SIZE, DMS_DETAIL_ANGLE, DMS_DETAIL_ROLL,
    DMS_DETAIL_NO_FACE, DMS_DETAIL_COUNT, DMS_DETAIL_EVENT_BASE = 100
};
/* CAMERA_AIM detail: DMS_DETAIL_FRAME + the part that limited most bad seconds; DMS_DETAIL_FRAME means the face clipped at
 * the frame's edge (the clip band), the others the placement's size / angle / roll, or the face out of view at speed */

/* the continuous sound (dms_out_t.sound). DMS_SOUND_NO_FACE is reserved: the engine never asks for it; the number is kept so
 * it is never reused. */
enum { DMS_SOUND_NONE = 0, DMS_SOUND_CHIME = 1, DMS_SOUND_WARNING = 2, DMS_SOUND_CRITICAL = 3, DMS_SOUND_NO_FACE = 4 };
enum { DMS_ST_BOOTING = 0, DMS_ST_NO_FACE, DMS_ST_CALIBRATING, DMS_ST_MONITORING, DMS_ST_LIMITED, DMS_ST_PAUSED, DMS_ST_CAMERA_ERROR };
enum { DMS_LEVEL_BOTH = 0, DMS_LEVEL_ONE, DMS_LEVEL_HEAD, DMS_LEVEL_LOST, DMS_LEVEL_NONE };
enum { DMS_QUALITY_TRACKING = 0, DMS_QUALITY_HEAD_ONLY, DMS_QUALITY_LOST };
enum { DMS_ZONE_NONE = 0, DMS_ZONE_LEFT, DMS_ZONE_RIGHT, DMS_ZONE_UP, DMS_ZONE_DOWN };
enum { DMS_CAT_NONE = 0, DMS_CAT_MIRROR, DMS_CAT_CABIN };
enum { DMS_ALERT_OK = 0, DMS_ALERT_STARTUP, DMS_ALERT_FACE_LOST, DMS_ALERT_DROWSY, DMS_ALERT_DISTRACTED, DMS_ALERT_MICROSLEEP,
       DMS_ALERT_SLEEP, DMS_ALERT_UNRESPONSIVE, DMS_ALERT_COUNT };

/* dms_engine_init results */
enum { DMS_OK = 0, DMS_ERR_CONFIG = -1, DMS_ERR_CAPACITY = -2 };

typedef struct {
    double t;                  /* XIAO uptime seconds (t_cap_us mapped by the link's clock filter) */
    uint16_t flags;            /* DMS_F_* */
    float gaze[3];             /* unit gaze, camera frame (x right, y down, z away) */
    float ray[3];              /* camera -> face unit ray */
    float head_R[9];           /* row-major, X_cam = R X_head */
    float lid[2];              /* EAR [subject right, left] */
    float resid;
    float r_drowsy;            /* mean EAR */
    float head_pitch_deg;
    float face_box[4];
    float eye_px[2];
    float iod_px;
    float head_ypr_deg[3];     /* head yaw / pitch / roll against the camera (AIM) */
    float lm_box[4];           /* landmark box, normalised */
    float mar;                 /* mouth aspect ratio */
    float presence;
    float det_score;
    uint16_t img_w, img_h;
    uint8_t orient_k;          /* mount quarter-turn of the virtual camera; a change re-learns the centres */
} dms_frame_t;

typedef struct {
    double speed_kmh;          /* primary phone's fresh speed; NaN unknown */
    double phone_live;         /* 1 a phone's STATE is live, 0 none, NaN unknown */
    uint8_t muted;             /* mute / shadow: no sound, audible unchanged */
    uint8_t paused;            /* overheat or aiming stream (STATUS 5) */
    uint8_t link_up;           /* a HELLO from the WE2 was seen (0: STATUS 0 booting) */
} dms_ctx_t;

typedef struct {
    double t, t_start, value;
    uint8_t id;                /* DMS_EV_* */
    uint8_t tier;              /* 0-3 */
    uint8_t audible;
    uint8_t detail_code;       /* the BLE detail byte (ble_link.c detail_code) */
    uint16_t detail;           /* DMS_DETAIL_* (or DMS_DETAIL_EVENT_BASE + id) */
} dms_event_t;

typedef struct {
    double t;
    double dev_yaw, dev_pitch, head_yaw, head_pitch;     /* model / head degrees; NaN unknown */
    double glance_s, single_limit_s, vats_s;
    double eye_openness, closure_s, perclos, perclos_long, blink_rate_per_min;
    double centre[3];          /* the runtime's attentive centre (NaN before the first estimate) */
    int8_t offroad;            /* -1 unknown, 0 on the road, 1 off */
    int8_t eyes_closed;        /* 1 closed, 0 open, -1 no face / no lid reading (LIVE bit input) */
    uint8_t status, camera_ok, calibrated, quality, level, zone, category, alert, urgency, degraded, closed;
    uint8_t sound, chime, critical_level, aim_state, dropped, head_only_mode;
    uint8_t drowsy_armed;      /* closure alerts armed: the open-eye level rests on drowsy.arm_level_s of samples */
    uint8_t aim_level;         /* the re-aim severity while aim_state is 2: 1 gray (slightly clipped), 2 yellow (clipped past the
                                * gaze cut-off, or placement), 3 red (mostly off, or out of view at speed); 0 otherwise */
    int8_t clip_band;          /* the held face-clipping band 0-3 on a face frame with a usable landmark box, else -1 */
    uint8_t n_events;
    uint8_t events_lost;       /* events that did not fit in this step (never expected; capped at 255): beyond DMS_CAP_EVENTS
                                * here or in an internal per-step list, or queued recalibration / tag events beyond 16
                                * between two steps. dms_engine_events_lost() gives the total since init. */
    dms_event_t events[DMS_CAP_EVENTS];
} dms_out_t;

typedef struct dms_engine dms_engine_t;

size_t dms_engine_size(void);
size_t dms_config_size(void);
size_t dms_out_size(void);
size_t dms_frame_size(void);
int dms_engine_init(dms_engine_t *e, const dms_config_t *cfg);
void dms_engine_reset(dms_engine_t *e);
/* returns 1 when the frame was dropped by the time rule, else 0 */
int dms_engine_step(dms_engine_t *e, const dms_frame_t *f, const dms_ctx_t *ctx, dms_out_t *out);
/* replay only: a time slot with no observation at all */
int dms_engine_no_data(dms_engine_t *e, double t, const dms_ctx_t *ctx, dms_out_t *out);
void dms_engine_tick(dms_engine_t *e, double t, const dms_ctx_t *ctx, dms_out_t *out);
void dms_engine_recalibrate(dms_engine_t *e, double t);
/* NUISANCE_TAG for the last voiced alert; returns 1 and fills ev when there is one (the event is also sent with the next
 * output) */
int dms_engine_tag_last_alert(dms_engine_t *e, double t, dms_event_t *ev);
/* diagnostics since init: ring-buffer overflows (0 unless frames come faster than DMS_MAX_FPS; then the oldest ring entries
 * are dropped and the C output no longer matches dms: the glue should report this count), dropped inputs, lost events */
typedef struct {
    uint8_t calibrated, head_only_mode, aim_state, limited;
    double cal_face_s, head_cal_face_s, data_time, t_last_in;
} dms_probe_t;
void dms_engine_probe(const dms_engine_t *e, dms_probe_t *p);
uint32_t dms_engine_overflows(const dms_engine_t *e);
uint32_t dms_engine_dropped(const dms_engine_t *e);
uint32_t dms_engine_events_lost(const dms_engine_t *e);
const char *dms_event_name(int id);
const char *dms_detail_name(int detail);

#ifdef __cplusplus
}
#endif
#endif
