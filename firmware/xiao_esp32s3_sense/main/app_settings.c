/* config.json -> dms_config_t + device settings (see app_settings.h). */
#include "app_settings.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "esp_log.h"
#include "storage.h"

static const char *TAG = "settings";

void app_settings_defaults(app_settings_t *s)
{
    memset(s, 0, sizeof *s);
    dms_config_defaults(&s->engine);
    s->engine.front_end.focal_scale = APP_FOCAL_SCALE;   /* the OV2640's field of view (app_config.h) */
    app_device_t *d = &s->device;
    d->gaze_every_n = APP_GAZE_EVERY_N_FRAMES;
    d->redetect_every_n = APP_REDETECT_EVERY_N_FRAMES;
    d->sleep_after_s = 300.0;       /* spec: deep sleep after 5 min of zero GPS speed and no face */
    d->overheat_c = 80.0;
    d->overheat_clear_c = 70.0;
    d->clips = 1;
    d->clip_pre_s = 10.0;           /* spec "Dashcam recording": 10 s before, 5 s after */
    d->clip_post_s = 5.0;
    d->clip_quality = 60;
    d->ir_mode = -1;
    d->ir_on_below = 45.0;
    d->ir_off_above = 80.0;
    d->log_features = 1;
    d->serial_frames = 1;
    d->speed_override_kmh = NAN;
    d->gps_baud = APP_GPS_BAUD;
}

/* the spec's short install names */
static const char *alias(const char *key)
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
    else if (!strcmp(key, "sleep_after_s")) d->sleep_after_s = v;
    else if (!strcmp(key, "overheat_c")) d->overheat_c = v;
    else if (!strcmp(key, "overheat_clear_c")) d->overheat_clear_c = v;
    else if (!strcmp(key, "clips")) d->clips = v != 0.0;
    else if (!strcmp(key, "clip_pre_s")) d->clip_pre_s = v;
    else if (!strcmp(key, "clip_post_s")) d->clip_post_s = v;
    else if (!strcmp(key, "clip_quality")) d->clip_quality = (int)v;
    else if (!strcmp(key, "ir_on_below")) d->ir_on_below = v;
    else if (!strcmp(key, "ir_off_above")) d->ir_off_above = v;
    else if (!strcmp(key, "log_features")) d->log_features = v != 0.0;
    else if (!strcmp(key, "serial_frames")) d->serial_frames = v != 0.0;
    else if (!strcmp(key, "speed_override_kmh")) d->speed_override_kmh = v < 0 ? NAN : v;
    else if (!strcmp(key, "gps_baud")) d->gps_baud = (int)v;
    else return -1;
    return 0;
}

static void on_num(void *user, const char *key, double value)
{
    app_settings_t *s = (app_settings_t *)user;
    const char *k = alias(key);
    if (device_num(&s->device, k, value) == 0 || dms_config_set(&s->engine, k, value) == 0) {
        s->keys_applied++;
    } else {
        s->keys_rejected++;
        ESP_LOGW(TAG, "config.json: unknown key %s", key);
    }
}

static void on_str(void *user, const char *key, const char *value)
{
    app_settings_t *s = (app_settings_t *)user;
    const char *k = alias(key);
    if (!strcmp(k, "device.ir_mode")) {
        s->device.ir_mode = !strcmp(value, "on") ? 1 : !strcmp(value, "off") ? 0 : -1;
        s->keys_applied++;
        return;
    }
    if (dms_config_set_str(&s->engine, k, value) == 0) {
        s->keys_applied++;
    } else {
        s->keys_rejected++;
        ESP_LOGW(TAG, "config.json: bad key or value %s = \"%s\"", key, value);
    }
}

int app_settings_load(app_settings_t *s)
{
    int n = storage_load_config(on_num, on_str, s);
    if (n < 0) {
        ESP_LOGI(TAG, "no /sdcard/config.json: defaults");
        return -1;
    }
    s->invalid = dms_config_validate(&s->engine);
    if (s->invalid) {
        ESP_LOGE(TAG, "config.json gives an invalid engine config (%s): using the defaults", s->invalid);
        app_device_t keep = s->device;
        app_settings_defaults(s);
        s->device = keep;
        s->invalid = "config.json rejected";
    }
    ESP_LOGI(TAG, "config.json: %d keys applied, %d rejected", s->keys_applied, s->keys_rejected);
    return s->keys_applied;
}
