/* config.json -> dms_config_t + device settings (see app_settings.h). */
#include "app_settings.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "ble_gatt.h"   /* BLE_IDLE_DROP_S_* */
#include "buzzer_pattern.h"
#include "buzzer_tones.h"   /* BUZZER_VOLUME_DEFAULT */
#include "cJSON.h"
#include "esp_log.h"
#include "storage.h"
#include <stdlib.h>

static const char *TAG = "settings";

void app_settings_defaults(app_settings_t *s)
{
    memset(s, 0, sizeof *s);
    dms_config_defaults(&s->engine);
    s->engine.front_end.focal_scale = APP_FOCAL_SCALE;   /* the OV2640's field of view (app_config.h) */
    app_device_t *d = &s->device;
    d->gaze_every_n = APP_GAZE_EVERY_N_FRAMES;
    d->redetect_every_n = APP_REDETECT_EVERY_N_FRAMES;
    d->overheat_c = APP_OVERHEAT_C;
    d->overheat_clear_c = APP_OVERHEAT_CLEAR_C;
    d->clips = 1;
    d->clip_pre_s = 10.0;           /* spec "Dashcam recording": 10 s before, 5 s after */
    d->clip_post_s = 5.0;
    d->clip_quality = 60;
    d->clip_fps = 1.0;              /* clips are evidence, not video: 1 JPEG/s keeps a 15 s clip ~150 KB of flash */
    d->log_features = 1;
    d->serial_frames = 1;
    d->buzzer_gpio = APP_BUZZER_GPIO;
    d->buzzer_volume = BUZZER_VOLUME_DEFAULT;
    d->buzzer_active_low = APP_BUZZER_ACTIVE_LOW;
    d->buzzer_type = APP_BUZZER_TYPE;   /* passive */
    d->alert_sounds = APP_ALERT_SOUNDS;
    d->behavior = APP_BEHAVIOR;
    d->behavior_margin_q = APP_BEHAVIOR_MARGIN_Q;
    d->ble = APP_BLE;
    d->ble_ack_ms = APP_BLE_ACK_MS;
    d->ble_idle_drop_s = BLE_IDLE_DROP_S_DEFAULT;
    d->we2_reset_pulse = APP_WE2_RESET_PULSE;
    app_track_t *k = &s->track;
    k->motion_min_level = APP_TRACK_MOTION_MIN_LEVEL;
    k->motion_on_frac = APP_TRACK_MOTION_ON_FRAC;
    k->motion_window_s = APP_TRACK_MOTION_WINDOW_S;
    k->motion_hold_s = APP_TRACK_MOTION_HOLD_S;
    k->new_trip_idle_s = APP_TRACK_NEW_TRIP_IDLE_S;
}

static double clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

/* track.*: a number, clamped to its range (a non-finite one is rejected) */
static int track_num(app_track_t *k, const char *key, double v)
{
    if (strncmp(key, "track.", 6) != 0 || !isfinite(v)) return -1;
    key += 6;
    if (!strcmp(key, "motion_min_level")) k->motion_min_level = (int)clampd(floor(v + 0.5), 1.0, 3.0);
    else if (!strcmp(key, "motion_on_frac")) k->motion_on_frac = clampd(v, 0.05, 1.0);
    else if (!strcmp(key, "motion_window_s")) k->motion_window_s = clampd(v, 1.0, 10.0);
    else if (!strcmp(key, "motion_hold_s")) k->motion_hold_s = clampd(v, 5.0, 600.0);
    else if (!strcmp(key, "new_trip_idle_s")) k->new_trip_idle_s = clampd(v, 30.0, 3600.0);
    else return -1;
    return 0;
}

/* the spec's short install names */
const char *app_settings_canonical(const char *key)
{
    static const char *const map[][2] = {
        {"driver_side", "vehicle.driver_side"}, {"sensitivity", "vehicle.sensitivity"},
        {"tz_offset_min", "vehicle.tz_offset_min"}, {"units", "vehicle.units"},
        {"camera_mirrored", "vehicle.camera_mirrored"}, {"shadow_mode", "alerts.shadow_mode"},
    };
    for (size_t i = 0; i < sizeof map / sizeof map[0]; ++i)
        if (strcmp(key, map[i][0]) == 0) return map[i][1];
    return key;
}

static int device_num(app_device_t *d, const char *key, double v)
{
    if (strncmp(key, "device.", 7) != 0) return -1;
    key += 7;
    if (!strcmp(key, "gaze_every_n")) d->gaze_every_n = v < 1 ? 1 : (int)v;
    else if (!strcmp(key, "redetect_every_n")) d->redetect_every_n = v < 0 ? 0 : (int)v;
    else if (!strcmp(key, "overheat_c")) {   /* a non-finite or absurd value would switch the protection off */
        if (!(v >= APP_OVERHEAT_MIN_C && v <= APP_OVERHEAT_MAX_C)) return -1;
        d->overheat_c = v;
    } else if (!strcmp(key, "overheat_clear_c")) {
        if (!(v >= APP_OVERHEAT_MIN_C - APP_OVERHEAT_GAP_C && v <= APP_OVERHEAT_MAX_C - APP_OVERHEAT_GAP_C)) return -1;
        d->overheat_clear_c = v;
    }
    else if (!strcmp(key, "clips")) d->clips = v != 0.0;
    else if (!strcmp(key, "clip_pre_s")) d->clip_pre_s = v;
    else if (!strcmp(key, "clip_post_s")) d->clip_post_s = v;
    else if (!strcmp(key, "clip_quality")) d->clip_quality = (int)v;
    else if (!strcmp(key, "clip_fps")) d->clip_fps = v > 0.0 ? v : 1.0;
    else if (!strcmp(key, "log_features")) d->log_features = v != 0.0;
    else if (!strcmp(key, "serial_frames")) d->serial_frames = v >= 2.0 ? 2 : v != 0.0;   /* 0 off, 1 (true) while a USB host is attached, 2 always */
    else if (!strcmp(key, "buzzer_volume")) {
        if (!(v >= 0.0 && v <= 100.0) || v != floor(v)) return -1;
        d->buzzer_volume = (int)v;
    }
    else if (!strcmp(key, "buzzer_gpio")) {
        if (!(v >= -1.0 && v <= 48.0) || v != floor(v) || (v != -1.0 && !buzzer_gpio_ok((int)v))) return -1;   /* only D0: D1 is the button, D2 the status LED, the others carry the WE2 link, its reset, I2C or SPI */
        d->buzzer_gpio = (int)v;
    }
    else if (!strcmp(key, "buzzer_active_low")) d->buzzer_active_low = v != 0.0;
    else if (!strcmp(key, "buzzer_type")) {
        if (v != 0.0 && v != 1.0) return -1;   /* 0 active, 1 passive */
        d->buzzer_type = (int)v;
    }
    else if (!strcmp(key, "alert_sounds")) {
        if (v != 0.0 && v != 1.0) return -1;
        d->alert_sounds = (int)v;
    }
    else if (!strcmp(key, "behavior")) d->behavior = v != 0.0;
    else if (!strcmp(key, "behavior_margin_q")) {
        if (!(v >= 1.0 && v <= 255.0) || v != floor(v)) return -1;   /* int8 logit steps: a margin of 1 .. 255 */
        d->behavior_margin_q = (int)v;
    }
    else if (!strcmp(key, "ble")) {
        if (v != 0.0 && v != 1.0) return -1;
        d->ble = (int)v;
    }
    else if (!strncmp(key, "lens_", 5)) {
        if (!isfinite(v)) return -1;
        if (!strcmp(key, "lens_fx")) { if (v < 0.0) return -1; d->lens_fx = v; }
        else if (!strcmp(key, "lens_fy")) { if (v < 0.0) return -1; d->lens_fy = v; }
        else if (!strcmp(key, "lens_cx")) d->lens_cx = v;
        else if (!strcmp(key, "lens_cy")) d->lens_cy = v;
        else if (!strcmp(key, "lens_k1")) d->lens_k1 = v;
        else if (!strcmp(key, "lens_k2")) d->lens_k2 = v;
        else return -1;
    }
    else if (!strcmp(key, "we2_reset_pulse")) {
        if (v != 0.0 && v != 1.0) return -1;
        d->we2_reset_pulse = (int)v;
    }
    else if (!strcmp(key, "ble_ack_ms")) {
        if (!(v >= APP_BLE_ACK_MS_MIN && v <= APP_BLE_ACK_MS_MAX) || v != floor(v)) return -1;
        d->ble_ack_ms = (int)v;
    }
    else if (!strcmp(key, "ble_idle_drop_s")) {   /* 0 off, else 60 s .. 1 day */
        if (v != floor(v) || !(v == 0.0 || (v >= BLE_IDLE_DROP_S_MIN && v <= BLE_IDLE_DROP_S_MAX))) return -1;
        d->ble_idle_drop_s = (int)v;
    }
    else return -1;
    return 0;
}

/* Does an accepted key change anything in firmware 4.0? The engine (firmware/components/dms_engine) always runs its
 * built-in defaults (dms/config_default.json) until it has a settings loader (T8b open issue 3), so of the old engine
 * keys only those the platform itself reads still act: shadow mode, the warning beeps and the calibration beep (main.cpp,
 * alert_sounds.c), and the aiming score (aim.*, vehicle.camera_mirrored: view_relay.c). Of the device keys, those of the
 * 3.x camera pipeline (app_device_t: kept so an old config.json still loads), log_features (no features.csv in 4.0) and
 * ble_ack_ms (no alert goes to a phone, so none is acknowledged) do nothing. Such keys are still accepted (an old
 * config.json loads, the console can set them) but counted apart. */
static int key_has_effect(const char *k)
{
    static const char *const used_engine[] = {"alerts.shadow_mode", "alerts.warning_beeps_s", "alerts.calib_done_beep", "vehicle.camera_mirrored"};
    static const char *const unused_device[] = {"device.gaze_every_n", "device.redetect_every_n", "device.clips", "device.clip_pre_s",
                                                "device.clip_post_s", "device.clip_quality", "device.clip_fps", "device.log_features",
                                                "device.serial_frames", "device.behavior", "device.behavior_margin_q",
                                                "device.ble_ack_ms"};
    if (strncmp(k, "device.", 7) == 0) {
        for (size_t i = 0; i < sizeof unused_device / sizeof unused_device[0]; ++i)
            if (strcmp(k, unused_device[i]) == 0) return 0;
        return 1;
    }
    if (strncmp(k, "aim.", 4) == 0 || strncmp(k, "track.", 6) == 0) return 1;
    for (size_t i = 0; i < sizeof used_engine / sizeof used_engine[0]; ++i)
        if (strcmp(k, used_engine[i]) == 0) return 1;
    return 0;
}

static void note_applied(app_settings_t *s, const char *key, const char *k)
{
    s->keys_applied++;
    if (!key_has_effect(k)) {
        s->keys_ignored++;
        ESP_LOGW(TAG, "config.json: %s is accepted but has no effect in firmware 4.0 (the engine runs its built-in defaults)", key);
    }
}

static void on_num(void *user, const char *key, double value)
{
    app_settings_t *s = (app_settings_t *)user;
    const char *k = app_settings_canonical(key);
    if (device_num(&s->device, k, value) == 0 || track_num(&s->track, k, value) == 0 || dms_config_set(&s->engine, k, value) == 0) {
        note_applied(s, key, k);
    } else {
        s->keys_rejected++;
        ESP_LOGW(TAG, "config.json: unknown key %s", key);
    }
}

/* device.buzzer_type also as a word: "active" / "passive" */
static int device_str(app_device_t *d, const char *key, const char *value)
{
    if (strcmp(key, "device.buzzer_type") != 0) return -1;
    if (!strcmp(value, "active")) d->buzzer_type = 0;
    else if (!strcmp(value, "passive")) d->buzzer_type = 1;
    else return -1;
    return 0;
}

static void on_str(void *user, const char *key, const char *value)
{
    app_settings_t *s = (app_settings_t *)user;
    const char *k = app_settings_canonical(key);
    if (device_str(&s->device, k, value) == 0 || dms_config_set_str(&s->engine, k, value) == 0) {
        note_applied(s, key, k);
    } else {
        s->keys_rejected++;
        ESP_LOGW(TAG, "config.json: bad key or value %s = \"%s\"", key, value);
    }
}

int app_settings_load(app_settings_t *s)
{
    int n = storage_load_config(on_num, on_str, s);
    if (n < 0) {
        ESP_LOGI(TAG, "no config.json: defaults");
        return -1;
    }
    if (!(s->device.overheat_clear_c <= s->device.overheat_c - APP_OVERHEAT_GAP_C)) {
        /* a resume level at or above the pause level would pause and resume the vision board on alternate HEALTHs */
        ESP_LOGW(TAG, "config.json: device.overheat_clear_c %.1f must be at least %.0f C below device.overheat_c %.1f: using %.0f / %.0f C",
                 s->device.overheat_clear_c, APP_OVERHEAT_GAP_C, s->device.overheat_c, APP_OVERHEAT_C, APP_OVERHEAT_CLEAR_C);
        s->device.overheat_c = APP_OVERHEAT_C;
        s->device.overheat_clear_c = APP_OVERHEAT_CLEAR_C;
        s->keys_rejected++;
    }
    s->invalid = dms_config_validate(&s->engine);
    if (s->invalid) {
        ESP_LOGE(TAG, "config.json gives an invalid engine config (%s): using the defaults", s->invalid);
        app_device_t keep = s->device;
        app_track_t keep_track = s->track;
        app_settings_defaults(s);
        s->device = keep;
        s->track = keep_track;
        s->invalid = "config.json rejected";
    }
    ESP_LOGI(TAG, "config.json: %d keys applied (%d of them have no effect in firmware 4.0), %d rejected", s->keys_applied,
             s->keys_ignored, s->keys_rejected);
    return s->keys_applied;
}

int app_settings_check(const char *key, const cJSON *value, char *canon, size_t canon_cap, char *err, size_t err_cap)
{
    snprintf(canon, canon_cap, "%s", app_settings_canonical(key));
    app_settings_t *s = (app_settings_t *)malloc(sizeof *s);
    if (!s) { snprintf(err, err_cap, "out of memory"); return -1; }
    app_settings_defaults(s);
    if (cJSON_IsBool(value)) on_num(s, key, cJSON_IsTrue(value) ? 1.0 : 0.0);
    else if (cJSON_IsNumber(value)) on_num(s, key, value->valuedouble);
    else if (cJSON_IsString(value)) on_str(s, key, value->valuestring);
    else s->keys_rejected++;
    int rc = 0;
    if (s->keys_rejected || !s->keys_applied) {
        snprintf(err, err_cap, "unknown key or bad value");
        rc = -1;
    } else {
        const char *invalid = dms_config_validate(&s->engine);
        if (invalid) { snprintf(err, err_cap, "invalid engine configuration: %s", invalid); rc = -1; }
    }
    free(s);
    return rc;
}
