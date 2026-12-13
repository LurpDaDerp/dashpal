/* Which buzzer sound an engine output asks for (device.alert_sounds).  The engine decides WHEN to
 * sound and how urgently (dms_output_t sound / chime / critical tier); this picks the rhythm:
 *   0 "tiers": the tier rhythms (advisory chime, warning double beep, escalating critical beeping);
 *   1 "typed" (development): one rhythm per kind of alert (buzzer_pattern.c) -
 *     looking away / distraction, drowsy (escalating staccato while eyes are closed or the driver
 *     does not respond), unsafe behaviour (phone use: PHONE_PATTERN, PHONE_HANDHELD), detection ready.
 * CAMERA_AIM and MONITORING_LIMITED play SOUND_CAMERA_AIM once (typed; the chime with tiers).
 * Pure C (no ESP-IDF): tests/test_fw_pure.py runs it on the host. */
#ifndef ALERT_SOUNDS_H
#define ALERT_SOUNDS_H

#include "alerts.h"
#include "dms_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ALERT_CAT_NONE = 0,      /* no sound of its own (log-only events) */
    ALERT_CAT_DISTRACTION,   /* eyes off the road: glances, VATS, look-back, scanning, repeated distraction */
    ALERT_CAT_DROWSY,        /* eye closure, fatigue, yawns, head nods */
    ALERT_CAT_CAMERA,        /* the camera cannot see the driver well: CAMERA_AIM, MONITORING_LIMITED */
    ALERT_CAT_UNSAFE,        /* unsafe behaviour: phone use */
    ALERT_CAT_SYSTEM,        /* calibration / device state */
    ALERT_CAT_COUNT
} alert_category_t;

alert_category_t alert_category_of(int event_type);   /* dms_event_type_t */

#define ALERT_SOUNDS_MAX_ONCE 4

typedef struct {
    int typed;                /* device.alert_sounds */
    int warn_type;            /* the event that started the current tier-2 distraction warning (-1 none) */
    double fatigue_until;     /* a drowsy tier-2 warning sounds until then */
    int ready_beep;           /* the engine's alerts.calib_done_beep: sound the detection-ready beep on CALIBRATED */
    int test_mode;            /* test mode (five presses): CALIBRATED plays SOUND_TEST_CALIB, whatever ready_beep says */
    int crit_on;              /* the last step asked for the critical sound */
    int crit_fast;            /* the newest critical began from the no-return escalation (its level steps every 1.5 s) */
} alert_sounds_t;

/* typed: device.alert_sounds; ready_beep: the engine config's alerts.calib_done_beep (default off) */
void alert_sounds_init(alert_sounds_t *a, int typed, int ready_beep);
/* alerts.calib_done_beep: 0 = CALIBRATED (detection ready) plays no sound */
void alert_sounds_set_ready_beep(alert_sounds_t *a, int on);
/* Test mode (main.cpp, five presses of the button): 1 = every CALIBRATED plays SOUND_TEST_CALIB (the 500-ms sweep from low
 * to high) in place of the detection-ready beep, in both sound modes */
void alert_sounds_set_test_mode(alert_sounds_t *a, int on);

/* 1 if the event may chime: an audible tier-1 advisory that is not one of the engine's log-only
 * advisories (FATIGUE_EARLY, REPEATED_DISTRACTION, MONITORING_LIMITED).  Tier-0 and non-audible events
 * never chime, whatever the output's chime flag says. */
int alert_sounds_chimes(const dms_event_t *e);

/* From one engine step: the continuous sound to request (SOUND_NONE stops) and the one-shots to
 * queue now.  When a critical alert starts, it sets the tier-3 level step (buzzer_critical_step_set): every
 * BUZZER_CRITICAL_STEP_NO_RETURN_MS if the first audible tier-3 event of the step that began it (or, after a muted start,
 * of the newest step with one) is UNRESPONSIVE detail no_return, the engine's rule; else BUZZER_CRITICAL_STEP_MS.  The
 * one-shots to queue now (at most ALERT_SOUNDS_MAX_ONCE, the count returned).  warning_beeps_s: the engine's
 * alerts.warning_beeps_s (how long a drowsy warning sounds).  A chime plays only when the engine
 * asked for one (out->chime) and an event of this step may chime (alert_sounds_chimes). */
int alert_sounds_select(alert_sounds_t *a, const dms_output_t *out, double warning_beeps_s, sound_t *continuous,
                        sound_t once[ALERT_SOUNDS_MAX_ONCE]);

/* The alert sound code of the same choice (ble_link.h BLE_SOUND_*, docs/BLE_PROTOCOL.md section 3.1; 6 is reserved,
 * never sent; COMMAND 6 test sounds use 1-5); the same in the tier and the typed sound modes. */
enum { ALERT_PHONE_NONE = 0, ALERT_PHONE_GLANCE = 1, ALERT_PHONE_DROWSY = 2, ALERT_PHONE_WAKE = 3, ALERT_PHONE_PHONE = 4,
       ALERT_PHONE_CHIME = 5 };
/* The continuous sound alert_sounds_select just chose for out (call right after it): 3 wake for a
 * critical alert, 2 drowsy during the fatigue warning, 4 phone
 * for an unsafe-behaviour warning, 1 glance for the other warnings (looking away, VATS), 0 none. */
int alert_sounds_phone_cont(const alert_sounds_t *a, const dms_output_t *out);
/* The buzzer sound a Bluetooth test of phone sound code (1-5) plays: one pass of the alert's own sound
 * (typed) or of its tier sound; SOUND_NONE for another code. */
sound_t alert_sounds_test_sound(int typed, int code);

#ifdef __cplusplus
}
#endif
#endif
