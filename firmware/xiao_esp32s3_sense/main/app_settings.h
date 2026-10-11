/* Run-time settings of the dashcam: the engine's dms_config_t plus the device's own knobs, both
 * loaded at boot from config.json on the on-board flash file system (spec "Setup without an app";
 * edited over USB: the console's set / unset / put commands, tools/dms_device.py).  Any engine key can be set with
 * its dotted name ("distraction.buffer_highway_s": 3.2, or nested objects); the spec's install
 * settings also have short top-level names ("driver_side", "sensitivity", "tz_offset_min",
 * "units"); device keys live under "device". */
#ifndef APP_SETTINGS_H
#define APP_SETTINGS_H

#include <stddef.h>

#include "dms_config_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int gaze_every_n;          /* run the gaze network every Nth mesh frame (1 = every frame) */
    int redetect_every_n;      /* face detector cadence (1 = every frame, MediaPipe IMAGE mode) */
    double overheat_c;         /* pause inference at this chip temperature ... */
    double overheat_clear_c;   /* ... until it is below this */
    int clips;                 /* event clips on the flash file system */
    double clip_pre_s, clip_post_s;
    int clip_quality;
    double clip_fps;           /* frame-rate cap of the clip ring (JPEGs per second) */
    int log_features;          /* features.csv on the flash file system (a bounded ring per trip) */
    int serial_frames;         /* one JSON line per frame on USB: 0 off, 1 while a USB host is attached (the default), 2 always */
    int buzzer_gpio;           /* KY-012 signal pin (a free header GPIO, buzzer_gpio_ok), -1 = no buzzer */
    int buzzer_active_low;     /* 1: the module sounds while its pin is LOW */
    int buzzer_type;           /* 0: active buzzer (on/off rhythms), 1: passive (PWM tones; the passive firmware variant,
                                  CONFIG_DMS_BUZZER_PASSIVE; the active variant only clicks it); default: the variant's */
    int alert_sounds;          /* 0: one rhythm per alert tier; 1: one rhythm per kind of alert (development; alert_sounds.h) */
    int behavior;              /* 1: the phone-at-ear model runs (~1.25 Hz, behavior.h) and feeds PHONE_HANDHELD */
    int behavior_margin_q;     /* its hit margin in int8 logit steps: 32 strict (default), 12 balanced (esp-behavior REPORT.md) */
    int ble;                   /* 1: the Bluetooth link to the RoadWise phone app (docs/BLE_PROTOCOL.md); 0: off (buzzer only) */
    int ble_ack_ms;            /* a phone must acknowledge a routed alert within this (300-1500 ms), or the buzzer plays it */
} app_device_t;

typedef struct {
    dms_config_t engine;
    app_device_t device;
    int keys_applied;          /* config.json leaves accepted */
    int keys_rejected;         /* unknown keys / bad values (listed on the console) */
    const char *invalid;       /* dms_config_validate message after loading (NULL = valid) */
} app_settings_t;

void app_settings_defaults(app_settings_t *s);
/* Loads config.json (blocking: boot only).  Returns the number of keys applied, -1 when there is
 * no file (defaults stay).  An invalid result falls back to the defaults. */
int app_settings_load(app_settings_t *s);

/* The canonical name of a config.json key: the spec's install aliases ("driver_side") resolved to
 * their engine names ("vehicle.driver_side"); every other key is returned unchanged. */
const char *app_settings_canonical(const char *key);
/* Would config.json key = value be accepted (a known key, a valid value, and a valid engine
 * configuration when applied to the defaults)?  value is a cJSON number, bool or string.  Returns
 * 0 and the canonical name in canon, or -1 and the reason in err. */
struct cJSON;
int app_settings_check(const char *key, const struct cJSON *value, char *canon, size_t canon_cap, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif
#endif
