/* config.json -> dms_config_t + device settings (see app_settings.h). */
#include "app_settings.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "buzzer_pattern.h"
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
    d->overheat_c = 80.0;
    d->overheat_clear_c = 70.0;
    d->clips = 1;
    d->clip_pre_s = 10.0;           /* spec "Dashcam recording": 10 s before, 5 s after */
    d->clip_post_s = 5.0;
    d->clip_quality = 60;
    d->clip_fps = 1.0;              /* clips are evidence, not video: 1 JPEG/s keeps a 15 s clip ~150 KB of flash */
    d->log_features = 1;
    d->serial_frames = 1;
    d->buzzer_gpio = APP_BUZZER_GPIO;
    d->buzzer_active_low = APP_BUZZER_ACTIVE_LOW;
    d->buzzer_type = APP_BUZZER_TYPE;   /* the firmware variant's buzzer */
    d->alert_sounds = APP_ALERT_SOUNDS;
    d->behavior = APP_BEHAVIOR;
    d->behavior_margin_q = APP_BEHAVIOR_MARGIN_Q;
    d->ble = APP_BLE;
    d->ble_ack_ms = APP_BLE_ACK_MS;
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
    else if (!strcmp(key, "overheat_c")) d->overheat_c = v;
    else if (!strcmp(key, "overheat_clear_c")) d->overheat_clear_c = v;
    else if (!strcmp(key, "clips")) d->clips = v != 0.0;
    else if (!strcmp(key, "clip_pre_s")) d->clip_pre_s = v;
    else if (!strcmp(key, "clip_post_s")) d->clip_post_s = v;
    else if (!strcmp(key, "clip_quality")) d->clip_quality = (int)v;
    else if (!strcmp(key, "clip_fps")) d->clip_fps = v > 0.0 ? v : 1.0;
    else if (!strcmp(key, "log_features")) d->log_features = v != 0.0;
    else if (!strcmp(key, "serial_frames")) d->serial_frames = v >= 2.0 ? 2 : v != 0.0;   /* 0 off, 1 (true) while a USB host is attached, 2 always */
    else if (!strcmp(key, "buzzer_gpio")) {
        if (!(v >= -1.0 && v <= 48.0) || v != floor(v) || (v != -1.0 && !buzzer_gpio_ok((int)v))) return -1;   /* camera / mic / USB / LED / BOOT pins */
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
    else if (!strcmp(key, "ble_ack_ms")) {
        if (!(v >= APP_BLE_ACK_MS_MIN && v <= APP_BLE_ACK_MS_MAX) || v != floor(v)) return -1;
        d->ble_ack_ms = (int)v;
    }
    else return -1;
    return 0;
}

static void on_num(void *user, const char *key, double value)
{
    app_settings_t *s = (app_settings_t *)user;
    const char *k = app_settings_canonical(key);
    if (device_num(&s->device, k, value) == 0 || dms_config_set(&s->engine, k, value) == 0) {
        s->keys_applied++;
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
        ESP_LOGI(TAG, "no config.json: defaults");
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
