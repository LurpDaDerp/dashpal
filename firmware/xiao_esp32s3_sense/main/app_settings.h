/* Run-time settings of the dashcam: the engine's dms_config_t plus the device's own knobs, both
 * loaded from /sdcard/config.json (spec "Setup without an app").  Any engine key can be set with
 * its dotted name ("distraction.buffer_highway_s": 3.2, or nested objects); the spec's install
 * settings also have short top-level names ("driver_side", "sensitivity", "tz_offset_min",
 * "units"); device keys live under "device". */
#ifndef APP_SETTINGS_H
#define APP_SETTINGS_H

#include "dms_config_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int gaze_every_n;          /* run the gaze network every Nth mesh frame (1 = every frame) */
    int redetect_every_n;      /* face detector cadence (1 = every frame, MediaPipe IMAGE mode) */
    double sleep_after_s;      /* deep sleep after this long at GPS speed 0 with no face (0 = never) */
    double overheat_c;         /* pause inference at this chip temperature ... */
    double overheat_clear_c;   /* ... until it is below this */
    int clips;                 /* event clips on the card */
    double clip_pre_s, clip_post_s;
    int clip_quality;
    int ir_mode;               /* -1 auto, 0 off, 1 on */
    double ir_on_below, ir_off_above;
    int log_features;          /* features.csv on the card */
    int serial_frames;         /* one JSON line per frame on USB */
    double speed_override_kmh; /* bench testing without GPS: >= 0 replaces the GPS speed (NaN = off) */
    int gps_baud;
} app_device_t;

typedef struct {
    dms_config_t engine;
    app_device_t device;
    int keys_applied;          /* config.json leaves accepted */
    int keys_rejected;         /* unknown keys / bad values (listed on the console) */
    const char *invalid;       /* dms_config_validate message after loading (NULL = valid) */
} app_settings_t;

void app_settings_defaults(app_settings_t *s);
/* Loads /sdcard/config.json (blocking: boot only).  Returns the number of keys applied, -1 when
 * there is no card / file (defaults stay).  An invalid result falls back to the defaults. */
int app_settings_load(app_settings_t *s);

#ifdef __cplusplus
}
#endif
#endif
