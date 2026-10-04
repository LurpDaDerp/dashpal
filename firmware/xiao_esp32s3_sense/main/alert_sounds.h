/* Which buzzer sound an engine output asks for (device.alert_sounds).  The engine decides WHEN to
 * sound and how urgently (dms_output_t sound / chime / critical tier); this picks the rhythm:
 *   0 "tiers": the tier rhythms (advisory chime, warning double beep, escalating critical beeping);
 *   1 "typed" (development): one rhythm per kind of alert (buzzer_pattern.c) -
 *     looking away / distraction, drowsy (escalating staccato while eyes are closed or the driver
 *     does not respond), tracking lost (no face), unsafe behaviour (phone use: PHONE_PATTERN, PHONE_HANDHELD),
 *     detection ready.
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
    ALERT_CAT_NO_FACE,       /* the face is not tracked: monitoring blocked */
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
} alert_sounds_t;

/* typed: device.alert_sounds; the ready beep starts on (alerts.calib_done_beep's default) */
void alert_sounds_init(alert_sounds_t *a, int typed);
/* alerts.calib_done_beep: 0 = CALIBRATED (detection ready) plays no sound */
void alert_sounds_set_ready_beep(alert_sounds_t *a, int on);

/* From one engine step: the continuous sound to request (SOUND_NONE stops) and the one-shots to
 * queue now (at most ALERT_SOUNDS_MAX_ONCE, the count returned).  warning_beeps_s: the engine's
 * alerts.warning_beeps_s (how long a drowsy warning sounds). */
int alert_sounds_select(alert_sounds_t *a, const dms_output_t *out, double warning_beeps_s, sound_t *continuous,
                        sound_t once[ALERT_SOUNDS_MAX_ONCE]);

#ifdef __cplusplus
}
#endif
#endif
