/* The tracking gate: one rule decides whether the dashcam tracks the driver (the engine gets the FRAMEs, calibrates and
 * alerts) or stands by (the engine is ticked paused, no sound, no event to a phone, STATUS 5).  In this order:
 *   0. Test mode (track_gate_set_test: five presses of the button, until the dashcam is turned off) -> track ("test"),
 *      whatever the pairing window, the phones or the camera's motion say.
 *   1. Bluetooth pairing active (a pairing window somebody opened on purpose: source button, console or a phone's "Add
 *      another phone"; or a setup hold) -> stand by ("pairing").  The silent window that opens by itself while no phone
 *      is paired does not count.
 *   2. The phones (ble_link_drive_state): a phone reports a drive -> track ("drive"); a connected phone reports no drive
 *      -> stand by ("no_drive").
 *   3. No phone reporting (none paired, Bluetooth off, the phone's drive state gone stale): the camera decides.  With a
 *      vision board that measures scene motion (HELLO DP_CAP_MOTION) the car counts as moving from the moment at least
 *      motion_on_frac of the motion samples of the last motion_window_ms "moved" (level >= motion_min_level), with at
 *      least TRACK_MIN_SAMPLES samples in that window, until motion_hold_ms pass without such a window: track ("moving")
 *      or stand by ("still").  Without the capability the camera cannot tell: track always ("always").
 * Starting to track again: a new trip when the phone's state went from no drive to a drive during the standby, or when the
 * standby lasted new_trip_idle_ms or more; a recalibration after a pairing pause (unless the aiming stream's end already
 * recalibrated during it); otherwise the same calibration goes on (a stop at a light keeps it).
 *
 * Pure C99 (no ESP-IDF): main.cpp's engine task calls it; tests/test_fw_track.py drives it on the host.  The motion samples
 * live in a fixed ring of TRACK_RING samples: above about 21 frames a second the window holds the last TRACK_RING. */
#ifndef TRACK_GATE_H
#define TRACK_GATE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRACK_RING 64
#define TRACK_MIN_SAMPLES 12

/* the phones' drive state (ble_link.h BLE_DRIVE_*, same values) */
enum { TRACK_DRIVE_NONE = 0, TRACK_DRIVE_IDLE = 1, TRACK_DRIVE_ACTIVE = 2 };

/* why the gate is on or off (track_gate_why_name) */
enum { TRACK_WHY_ALWAYS = 0, TRACK_WHY_MOVING, TRACK_WHY_DRIVE, TRACK_WHY_PAIRING, TRACK_WHY_NO_DRIVE, TRACK_WHY_STILL,
       TRACK_WHY_TEST };

/* the FRAME flag bits of the scene-motion level (dp_link.h DP_FF_MOTION_*, checked equal in main.cpp) */
#define TRACK_FF_MOTION_SHIFT 13
#define TRACK_FF_MOTION_MASK 0x6000u
#define TRACK_FF_MOTION_OK 0x8000u

typedef struct {
    int motion_min_level;        /* a sample "moved" at this level or more (1-3; settings track.motion_min_level) */
    double motion_on_frac;       /* this share of the window's samples moved: moving (track.motion_on_frac) */
    uint32_t motion_window_ms;   /* track.motion_window_s */
    uint32_t motion_hold_ms;     /* moving lasts this long after the last window that met the rule (track.motion_hold_s) */
    uint32_t new_trip_idle_ms;   /* a standby this long or longer: a new trip at the restart (track.new_trip_idle_s) */
} track_cfg_t;

/* the defaults: level 1, half of the samples, 3 s window, 30 s hold, 300 s for a new trip */
void track_cfg_defaults(track_cfg_t *c);

typedef struct {
    track_cfg_t cfg;
    uint32_t t_ms[TRACK_RING];
    uint8_t moved[TRACK_RING];
    uint8_t head, n;              /* the ring: n samples ending before head */
    uint8_t met;                  /* a window met the rule at least once */
    uint32_t met_ms;              /* ... last at this time */
    uint8_t level;                /* the last sample's level */
    uint8_t started, on, why;     /* the gate as last decided */
    uint32_t off_ms;              /* the standby's start */
    uint8_t off_pairing, off_idle, off_recal;   /* during this standby: a pairing pause, a phone with no drive, a recalibration */
    uint8_t test;                 /* test mode: rule 0, track always (track_gate_set_test) */
} track_gate_t;

/* What one update decided */
typedef struct {
    int on;                       /* 1 track, 0 stand by */
    int why;                      /* TRACK_WHY_* */
    int changed;                  /* on or why changed (the first update counts as a change): log it */
    int new_trip;                 /* tracking starts again: start a new trip (app_engine_new_trip) */
    int recalibrate;              /* tracking starts again after a pairing pause: recalibrate */
    uint32_t off_for_ms;          /* tracking starts again: the standby's length */
} track_step_t;

void track_gate_init(track_gate_t *g, const track_cfg_t *cfg);
/* The level of a FRAME's flags (0-3), or -1 when it carries none (no TRACK_FF_MOTION_OK) */
int track_gate_level_of(uint16_t flags);
/* One motion sample at now_ms (a FRAME's level 0-3; level < 0: not a sample, ignored) */
void track_gate_sample(track_gate_t *g, uint32_t now_ms, int level);
/* 1 while the camera says the car moves (the hold included) */
int track_gate_moving(const track_gate_t *g, uint32_t now_ms);
/* The share of the last window's samples that moved, x 100 (0 with no sample), and their count */
int track_gate_frac_x100(const track_gate_t *g, uint32_t now_ms, int *n_samples);
/* Decide now.  pairing: rule 1; drive: TRACK_DRIVE_*; cap: the vision board measures motion (HELLO DP_CAP_MOTION). */
void track_gate_update(track_gate_t *g, uint32_t now_ms, int pairing, int drive, int cap, track_step_t *out);
/* Test mode on (1) or off (0): while on, every update tracks ("test"), the other rules unread */
void track_gate_set_test(track_gate_t *g, int on);
/* The engine was recalibrated (the aiming stream's end) while standing by: no second recalibration at the restart */
void track_gate_note_recal(track_gate_t *g);
/* "always", "moving", "drive", "pairing", "no_drive", "still", "test" */
const char *track_gate_why_name(int why);

#ifdef __cplusplus
}
#endif
#endif
