/* See alert_sounds.h.  The engine's alert manager (dms_core_alerts.c) holds a tier-2 warning while
 * a distraction warning (LONG_GLANCE / VATS, until the eyes are back on the road) or a drowsy
 * warning (FATIGUE_DROWSY / FATIGUE_SEVERE, for alerts.warning_beeps_s) is active, the no_face sound
 * while the face is out of view and the phone reports the car moving (FACE_LOST), and a tier-3
 * critical alert for eye closure (MICROSLEEP / SLEEP) and no response (UNRESPONSIVE); a tier-1
 * advisory is one chime.  This follows the same events to pick each sound's rhythm. */
#include "alert_sounds.h"

#include <math.h>

alert_category_t alert_category_of(int event_type)
{
    switch (event_type) {
    case DMS_EV_LONG_GLANCE:
    case DMS_EV_VATS:
    case DMS_EV_GLANCE:
    case DMS_EV_LOOK_BACK:
    case DMS_EV_REPEATED_DISTRACTION:
    case DMS_EV_GAZE_CONCENTRATION:
    case DMS_EV_NO_SCANNING:
        return ALERT_CAT_DISTRACTION;
    case DMS_EV_MICROSLEEP:
    case DMS_EV_SLEEP:
    case DMS_EV_UNRESPONSIVE:            /* no response to a warning: the most urgent rhythm */
    case DMS_EV_REPEAT_MICROSLEEP:
    case DMS_EV_FATIGUE_DROWSY:
    case DMS_EV_FATIGUE_SEVERE:
    case DMS_EV_FATIGUE_EARLY:
    case DMS_EV_FATIGUE_LEVEL:
    case DMS_EV_YAWN:
    case DMS_EV_HEAD_NOD:
        return ALERT_CAT_DROWSY;
    case DMS_EV_FACE_LOST:
    case DMS_EV_MONITORING_LIMITED:
    case DMS_EV_CAMERA_AIM:              /* the camera needs re-aiming: it cannot see the driver well */
        return ALERT_CAT_NO_FACE;
    case DMS_EV_PHONE_PATTERN:
    case DMS_EV_PHONE_HANDHELD:          /* the behaviour model: a handheld phone at the ear */
        return ALERT_CAT_UNSAFE;
    case DMS_EV_CALIBRATED:
    case DMS_EV_CALIBRATION_LOW_CONFIDENCE:
    case DMS_EV_CALIBRATION_RESET:
    case DMS_EV_CAMERA_BUMP:
    case DMS_EV_DRIVER_CHANGE:
    case DMS_EV_RECENTRED:
    case DMS_EV_POSTURE_CHANGE:
    case DMS_EV_ZONE_LEARNED:
    case DMS_EV_MONITORING_RESTORED:
        return ALERT_CAT_SYSTEM;
    default:
        return ALERT_CAT_NONE;
    }
}

void alert_sounds_init(alert_sounds_t *a, int typed, int ready_beep)
{
    a->typed = typed != 0;
    a->warn_type = -1;
    a->fatigue_until = -INFINITY;
    a->ready_beep = ready_beep != 0;
}

int alert_sounds_chimes(const dms_event_t *e)
{
    if (!e->audible || e->tier != 1) return 0;
    switch (e->type) {
    case DMS_EV_FATIGUE_EARLY:           /* logged, never sounded (dms/alerts.py LOG_ONLY) */
    case DMS_EV_REPEATED_DISTRACTION:
    case DMS_EV_MONITORING_LIMITED:
        return 0;
    default:
        return 1;
    }
}

void alert_sounds_set_ready_beep(alert_sounds_t *a, int on) { a->ready_beep = on != 0; }

static sound_t continuous_of(alert_category_t c)
{
    switch (c) {
    case ALERT_CAT_DROWSY: return SOUND_DROWSY;
    case ALERT_CAT_NO_FACE: return SOUND_NO_FACE;
    case ALERT_CAT_UNSAFE: return SOUND_UNSAFE;
    default: return SOUND_DISTRACTION;
    }
}

static sound_t once_of(alert_category_t c)
{
    switch (c) {
    case ALERT_CAT_DISTRACTION: return SOUND_DISTRACTION_ONCE;
    case ALERT_CAT_DROWSY: return SOUND_DROWSY_ONCE;
    case ALERT_CAT_NO_FACE: return SOUND_NO_FACE_ONCE;
    case ALERT_CAT_UNSAFE: return SOUND_UNSAFE_ONCE;
    default: return SOUND_CHIME;
    }
}

static int add_once(sound_t once[ALERT_SOUNDS_MAX_ONCE], int n, sound_t s)
{
    for (int i = 0; i < n; ++i)
        if (once[i] == s) return n;
    if (n < ALERT_SOUNDS_MAX_ONCE) once[n++] = s;
    return n;
}

int alert_sounds_select(alert_sounds_t *a, const dms_output_t *out, double warning_beeps_s, sound_t *continuous,
                        sound_t once[ALERT_SOUNDS_MAX_ONCE])
{
    int n_once = 0;
    for (int i = 0; i < out->n_events; ++i) {
        const dms_event_t *e = &out->events[i];
        if (e->type == DMS_EV_CALIBRATED) {   /* detection ready: a dev / diagnostic beep (alerts.calib_done_beep) */
            if (a->ready_beep) n_once = add_once(once, n_once, a->typed ? SOUND_READY : SOUND_SYSTEM);
            continue;
        }
        if (!e->audible) continue;
        alert_category_t c = alert_category_of(e->type);
        if (e->tier == 2) {
            if (e->type == DMS_EV_FATIGUE_DROWSY || e->type == DMS_EV_FATIGUE_SEVERE) a->fatigue_until = out->t + warning_beeps_s;
            else if (e->type != DMS_EV_FACE_LOST) a->warn_type = e->type;   /* FACE_LOST sounds as no_face, not a warning */
        } else if (out->chime && alert_sounds_chimes(e)) {   /* typed: the kind's one-shot; tiers: the chime */
            n_once = add_once(once, n_once, a->typed ? once_of(c) : SOUND_CHIME);
        }
    }

    if (out->sound == DMS_SOUND_CRITICAL) {
        *continuous = a->typed ? SOUND_DROWSY_CRITICAL : SOUND_CRITICAL;
    } else if (out->sound == DMS_SOUND_NO_FACE) {
        *continuous = SOUND_NO_FACE;   /* both sound modes */
    } else if (out->sound == DMS_SOUND_WARNING) {
        if (!a->typed) *continuous = SOUND_WARNING;
        else if (out->t < a->fatigue_until) *continuous = SOUND_DROWSY;
        else *continuous = continuous_of(a->warn_type >= 0 ? alert_category_of(a->warn_type) : ALERT_CAT_DISTRACTION);
    } else {
        *continuous = SOUND_NONE;
        a->warn_type = -1;
    }
    return n_once;
}

int alert_sounds_phone_cont(const alert_sounds_t *a, const dms_output_t *out)
{
    if (out->sound == DMS_SOUND_CRITICAL) return ALERT_PHONE_WAKE;
    if (out->sound == DMS_SOUND_NO_FACE) return ALERT_PHONE_NO_FACE;
    if (out->sound != DMS_SOUND_WARNING) return ALERT_PHONE_NONE;
    if (out->t < a->fatigue_until) return ALERT_PHONE_DROWSY;
    switch (a->warn_type >= 0 ? alert_category_of(a->warn_type) : ALERT_CAT_DISTRACTION) {
    case ALERT_CAT_DROWSY: return ALERT_PHONE_DROWSY;
    case ALERT_CAT_UNSAFE: return ALERT_PHONE_PHONE;
    default: return ALERT_PHONE_GLANCE;   /* looking away, VATS */
    }
}

int alert_sounds_phone_once(const dms_output_t *out, sound_t s)
{
    switch (s) {
    case SOUND_UNSAFE_ONCE: return ALERT_PHONE_PHONE;
    case SOUND_DISTRACTION_ONCE:
    case SOUND_DROWSY_ONCE:
    case SOUND_NO_FACE_ONCE: return ALERT_PHONE_CHIME;
    case SOUND_CHIME:
        for (int i = 0; i < out->n_events; ++i) {   /* the tier chime: phone use, if that is what chimed */
            const dms_event_t *e = &out->events[i];
            if (alert_sounds_chimes(e) && alert_category_of(e->type) == ALERT_CAT_UNSAFE) return ALERT_PHONE_PHONE;
        }
        return ALERT_PHONE_CHIME;
    default: return ALERT_PHONE_NONE;              /* detection ready, calibration: system sounds */
    }
}

sound_t alert_sounds_test_sound(int typed, int code)
{
    switch (code) {
    case ALERT_PHONE_GLANCE: return typed ? SOUND_DISTRACTION : SOUND_WARNING;
    case ALERT_PHONE_DROWSY: return typed ? SOUND_DROWSY : SOUND_WARNING;
    case ALERT_PHONE_WAKE: return typed ? SOUND_DROWSY_CRITICAL : SOUND_CRITICAL;
    case ALERT_PHONE_PHONE: return typed ? SOUND_UNSAFE_ONCE : SOUND_CHIME;
    case ALERT_PHONE_CHIME: return SOUND_CHIME;
    default: return SOUND_NONE;
    }
}
