/* The status LED's patterns (led_pattern.h). */
#include "led_pattern.h"

static uint32_t phase(int64_t now_ms, uint32_t period) { return (uint32_t)(((now_ms % period) + period) % period); }

uint32_t led_level(led_mode_t mode, int64_t now_ms, int64_t left_ms)
{
    switch (mode) {
    case LED_BOOT: return phase(now_ms, 1200) < 600 ? LED_LVL_MED : LED_LVL_OFF;   /* slow blink: loading */
    /* every running state a driver sees on the road is the same steady dim light: nothing blinks or fades while driving.
     * Learning the driver's centre, the face out of view and "the camera needs re-aiming" are told by the sounds and the
     * phone, not by the LED */
    case LED_CALIBRATING:
    case LED_MONITORING:
    case LED_NO_FACE:
    case LED_LIMITED: return LED_LVL_DIM;
    case LED_OVERHEAT: {
        const uint32_t t = phase(now_ms, 3000);
        return (t < 100 || (t >= 200 && t < 300) || (t >= 400 && t < 500)) ? LED_LVL_MED : LED_LVL_OFF;
    }
    case LED_ALERT: return phase(now_ms, 200) < 100 ? LED_LVL_BRIGHT : LED_LVL_OFF;
    case LED_ERROR: {
        const uint32_t t = phase(now_ms, 2000);
        return (t < 120 || (t >= 240 && t < 360)) ? LED_LVL_BRIGHT : LED_LVL_OFF;
    }
    case LED_IDENTIFY: return phase(now_ms, 100) < 50 ? LED_LVL_BRIGHT : LED_LVL_OFF;
    case LED_PAIRING: {   /* a triangle, squared so the fade looks even to the eye */
        const uint32_t t = phase(now_ms, LED_BREATHE_MS), half = LED_BREATHE_MS / 2u;
        const uint32_t x = t < half ? t : LED_BREATHE_MS - t;   /* 0 .. half */
        return LED_LVL_DIM + (uint32_t)((uint64_t)(LED_LVL_BRIGHT - LED_LVL_DIM) * x * x / ((uint64_t)half * half));
    }
    case LED_AIMING: {
        const uint32_t t = phase(now_ms, 1000);
        return (t < 600 || (t >= 750 && t < 850)) ? LED_LVL_MED : LED_LVL_OFF;
    }
    case LED_PAIRED: {    /* counts down: on for the first 80 ms of every 160 */
        if (left_ms <= 0) return LED_LVL_OFF;
        const int64_t gone = (int64_t)LED_PAIRED_MS - left_ms;
        return gone >= 0 && (gone % 160) < 80 ? LED_LVL_BRIGHT : LED_LVL_OFF;
    }
    case LED_OFF_ARMED: return LED_LVL_OFF;   /* dark: the 3-s hold reached, turning off */
    case LED_POWER_OFF:
        if (left_ms <= 0) return LED_LVL_OFF;
        if (left_ms >= (int64_t)LED_POWER_OFF_MS) return LED_LVL_BRIGHT;
        return (uint32_t)((uint64_t)LED_LVL_BRIGHT * (uint64_t)left_ms * (uint64_t)left_ms /
                          ((uint64_t)LED_POWER_OFF_MS * LED_POWER_OFF_MS));
    case LED_SLEEP:
    default: return LED_LVL_OFF;
    }
}
