/* Driver monitoring dashcam firmware for the Seeed XIAO ESP32S3 Sense.
 *
 * camera (OV2640) -> BlazeFace int8 + Face Mesh V2 int8 (TFLM / ESP-NN, pipeline.cc) -> 478
 * landmarks -> dms_frontend (gaze network in C, landmark head pose, eyes, mouth, face signature)
 * + vehicle context (GPS speed / time, IMU yaw rate) -> dms_core (road-centre calibration,
 * zones, distraction D1-D4, drowsiness F1-F4, fatigue score, alert tiers) -> piezo / status LED /
 * logs, driver profiles and event clips on the on-board flash (no microSD card) / USB-serial JSON
 * and file / settings commands.  Board setup and wiring: ../README.md. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "alerts.h"
#include "app_config.h"
#include "app_settings.h"
#include "camera_xiao.h"
#include "clips.h"
#include "dms_core.h"
#include "dms_frontend.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gazenet.h"
#include "gps.h"
#include "image_quality.h"
#include "imu.h"
#include "ir_led.h"
#include "models_store.h"
#include "pipeline.h"
#include "power.h"
#include "profile_store.h"
#include "serial_io.h"
#include "storage.h"
#include "tflm_models.h"
#include "trip_log.h"

static const char *TAG = "dms";
#define FIRMWARE_VERSION "dms-core 2.1 (design spec 2026-09-22, on-board flash storage)"

static app_settings_t s_settings;
static gazenet_t *s_net = nullptr;
static dms_core_t *s_core = nullptr;
static dms_frontend_t *s_fe = nullptr;
static dms_profile_t *s_profiles = nullptr;     /* PSRAM: DMS_MAX_PROFILES slots */
static int s_n_profiles = 0;
static float s_speed_override = NAN;             /* "speed <kmh>" bench command */
static bool s_muted = false;

static void log_heap(const char *when)
{
    ESP_LOGI(TAG, "[%s] free internal %u (largest %u), free PSRAM %u", when,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static int init_gazenet(void)
{
    models_entry_t w;
    if (models_store_get("gazenet_weights_f16.bin", &w) != 0) return -1;
    /* The network streams its 1.7 MB of float16 weights ~5x per pass (once per 32-token block):
     * ~9 MB per frame through the cache.  A PSRAM copy (octal, 80 MHz DDR) refills cache lines
     * ~3x faster than the QIO flash mapping - same bytes, so bit-identical results.  Only when
     * enough PSRAM stays free for the camera buffer, the engine and the profiles. */
    const void *blob = w.data;
    const char *blob_where = "memory-mapped from flash";
    if (heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) >= w.size + APP_PSRAM_RESERVE_BYTES) {
        void *copy = heap_caps_aligned_alloc(16, w.size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (copy) {
            memcpy(copy, w.data, w.size);
            blob = copy;
            blob_where = "copied to PSRAM";
        }
    }
    size_t ws_bytes = gazenet_workspace_bytes(GAZENET_KV_BF16);
    void *ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    const char *where = "internal RAM";
    if (!ws) {
        ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        where = "PSRAM (slower)";
    }
    s_net = static_cast<gazenet_t *>(heap_caps_malloc(gazenet_sizeof(), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!ws || !s_net) {
        ESP_LOGE(TAG, "gazenet: out of memory (workspace %u bytes)", (unsigned)ws_bytes);
        return -1;
    }
    int rc = gazenet_init(s_net, blob, w.size, ws, ws_bytes, GAZENET_KV_BF16);
    if (rc != GAZENET_OK) {
        ESP_LOGE(TAG, "gazenet_init failed (%d): stale weight blob?", rc);
        return -1;
    }
    ESP_LOGI(TAG, "gazenet: %u-byte float16 blob %s, %u-byte workspace in %s, %" PRIu32 " MACs per pass",
             (unsigned)w.size, blob_where, (unsigned)ws_bytes, where, gazenet_mac_count());
    return 0;
}

/* ---------------------------------------------------------------- trip control */
static double wall_unix(void)
{
    double u = gps_unix_time_now();
    return u > 1.6e9 ? u : -1.0;
}

static void save_profile(double t)
{
    static dms_profile_t p;   /* 16 KB: static, not on the stack */
    if (dms_core_export_profile(s_core, (double)storage_trip_index() + t / 1e6, &p) == 0 && p.id > 0) {
        profile_store_save(&p, s_profiles, &s_n_profiles);
        dms_core_set_profiles(s_core, s_profiles, s_n_profiles);
    }
}

static void write_summary(void)
{
    static dms_summary_t sum;
    dms_core_summary(s_core, &sum);
    trip_log_summary(&sum, dms_core_config(s_core));
}

static void end_trip_and_sleep(double t, const imu_state_t *imu)
{
    static dms_output_t out;
    ESP_LOGI(TAG, "trip end: parked with no driver -> deep sleep");
    dms_core_end_trip(s_core, t, &out);
    for (int i = 0; i < out.n_events; ++i) { serial_io_print_event(&out.events[i]); trip_log_event(&out.events[i], wall_unix()); }
    save_profile(t);
    write_summary();
    alerts_set_continuous(SOUND_NONE);
    alerts_set_led(LED_SLEEP);
    storage_flush_all_blocking(3000);
    if (imu->present) imu_arm_wake_on_motion(0.0f);
    alerts_prepare_sleep();
    ir_led_prepare_sleep();
    power_deep_sleep(imu->present ? APP_IMU_INT_GPIO : -1, APP_BUTTON_GPIO);   /* does not return */
}

static void new_trip(void)
{
    dms_core_reset(s_core);
    dms_frontend_reset(s_fe);
    pipeline_reset();
}

static void handle_commands(double t, const imu_state_t *imu)
{
    float value = 0.0f;
    for (;;) {
        serial_cmd_t cmd = serial_io_poll(&value);
        if (cmd == CMD_NONE) break;
        switch (cmd) {
        case CMD_RESET: new_trip(); printf("{\"ok\":\"new trip\"}\n"); break;
        case CMD_CALIB: dms_core_force_recalibration(s_core, t); printf("{\"ok\":\"recalibrating\"}\n"); break;
        case CMD_TAG: printf("{\"ok\":\"tag\",\"tagged\":%d}\n", dms_core_tag_last_alert(s_core, t)); break;
        case CMD_SPEED: s_speed_override = value >= 0.0f ? value : NAN; printf("{\"ok\":\"speed\",\"kmh\":%.1f}\n", value); break;
        case CMD_MUTE: s_muted = true; alerts_set_muted(true); printf("{\"ok\":\"muted (shadow mode)\"}\n"); break;
        case CMD_UNMUTE: s_muted = false; alerts_set_muted(false); printf("{\"ok\":\"unmuted\"}\n"); break;
        case CMD_SUMMARY: { static dms_summary_t s; dms_core_summary(s_core, &s); serial_io_print_summary(&s); break; }
        case CMD_SLEEP: end_trip_and_sleep(t, imu); break;
        case CMD_STATS: {
            storage_stats_t ss; gps_state_t g; clips_stats_t cs;
            storage_get_stats(&ss); gps_get(&g); clips_get_stats(&cs);
            printf("{\"stats\":{\"heap_internal\":%u,\"heap_psram\":%u,\"storage\":%d,\"trip\":%d,\"storage_kb\":%.0f,\"storage_free_kb\":%.0f,"
                   "\"storage_low\":%d,\"log_dropped\":%u,\"files_deleted\":%u,"
                   "\"gps\":{\"present\":%d,\"fix\":%d,\"sats\":%d},\"imu\":{\"present\":%d,\"chip\":\"%s\"},\"clips\":%u,\"profiles\":%d,"
                   "\"temp\":%.1f,\"reset\":\"%s\",\"wake\":\"%s\"}}\n",
                   (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                   ss.mounted, ss.trip_index, (double)ss.total_bytes / 1024.0, (double)ss.free_bytes / 1024.0, ss.low_space,
                   (unsigned)ss.dropped_bytes, (unsigned)ss.files_deleted, g.present, g.fix, g.sats,
                   imu->present, imu->chip, (unsigned)cs.clips_written, s_n_profiles, power_temperature_c(),
                   power_reset_reason_str(), power_wakeup_cause_str());
            break;
        }
        default: break;
        }
    }
}

/* ---------------------------------------------------------------- the frame loop */
static led_mode_t led_for(const dms_output_t *o, bool overheated)
{
    if (overheated) return LED_OVERHEAT;
    if (o->sound != DMS_SOUND_NONE) return LED_ALERT;
    if (o->quality == DMS_Q_LOST) return LED_NO_FACE;
    if (o->quality == DMS_Q_HEAD_ONLY) return LED_LIMITED;
    if (!o->calibrated) return LED_CALIBRATING;
    return LED_MONITORING;
}

static void face_box(const float *lm, int *x0, int *y0, int *x1, int *y1)
{
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (int i = 0; i < 468; ++i) {
        float x = lm[i * 3], y = lm[i * 3 + 1];
        minx = x < minx ? x : minx; maxx = x > maxx ? x : maxx;
        miny = y < miny ? y : miny; maxy = y > maxy ? y : maxy;
    }
    *x0 = (int)(minx * APP_FRAME_W); *x1 = (int)(maxx * APP_FRAME_W);
    *y0 = (int)(miny * APP_FRAME_H); *y1 = (int)(maxy * APP_FRAME_H);
}

static void pipeline_task(void *arg)
{
    (void)arg;
    static pipeline_result_t result;   /* 6 KB: static, not on the stack */
    static dms_input_t in, ctx;
    static dms_output_t out;
    const app_device_t *dev = &s_settings.device;
    const dms_config_t *cfg = dms_core_config(s_core);
    uint32_t frame_index = 0;
    double parked_since = NAN, last_summary_t = 0.0, last_profile_t = 0.0;
    bool overheated = false;
    for (;;) {
        int64_t t_cap = esp_timer_get_time();
        camera_fb_t *fb = camera_xiao_capture();
        if (!fb) { vTaskDelay(pdMS_TO_TICKS(50)); continue; }
        double t = (double)esp_timer_get_time() * 1e-6;
        float cap_ms = (float)(esp_timer_get_time() - t_cap) * 1e-3f;

        gps_state_t gps; imu_state_t imu;
        gps_get(&gps);
        imu_get(&imu);
        handle_commands(t, &imu);

        /* a hot cabin: pause inference until the chip cools (spec "Power from the 12 V socket") */
        overheated = power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c);
        if (overheated) {
            alerts_set_continuous(SOUND_NONE);
            alerts_set_led(LED_OVERHEAT);
            esp_camera_fb_return(fb);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        if (pipeline_process(fb, &result) != 0) {
            esp_camera_fb_return(fb);
            ESP_LOGE(TAG, "pipeline error on frame %" PRIu32, frame_index);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        /* image quality of the face region (quality gate + IR illuminator) */
        float luma = NAN, sharp = NAN;
        {
            int x0 = 0, y0 = 0, x1 = APP_FRAME_W - 1, y1 = APP_FRAME_H - 1;
            if (result.face) face_box(result.landmarks, &x0, &y0, &x1, &y1);
            iq_luma_stats_rgb565((const uint16_t *)fb->buf, APP_FRAME_W, APP_FRAME_H, x0, y0, x1, y1, result.face ? 2 : 8, &luma, &sharp);
            if (dev->ir_mode < 0) ir_led_update(luma);
        }
        if (dev->clips) clips_push_frame(fb, t);

        /* vehicle context: GPS speed and clock, IMU yaw rate (GPS course rate without an IMU) */
        memset(&ctx, 0, sizeof ctx);
        double speed = isfinite(s_speed_override) ? (double)s_speed_override
                     : isfinite(dev->speed_override_kmh) ? dev->speed_override_kmh
                     : (gps.fix && gps.speed_kmh >= 0.0f) ? (double)gps.speed_kmh : NAN;
        ctx.speed_kmh = speed;
        ctx.yaw_rate_dps = imu.present ? (double)imu.yaw_rate_dps : (isfinite(gps.cog_rate_dps) ? (double)gps.cog_rate_dps : NAN);
        int local_min = gps_local_minutes_now((int)cfg->vehicle.tz_offset_min);
        ctx.local_min = local_min >= 0 ? (double)local_min : NAN;
        ctx.brightness = result.face ? (double)luma : NAN;
        ctx.sharpness = result.face ? (double)sharp : NAN;
        if (isfinite(speed)) imu_set_speed_hint((float)speed);

        int run_gaze = (dev->gaze_every_n <= 1) || (frame_index % (uint32_t)dev->gaze_every_n == 0);
        int64_t t0 = esp_timer_get_time();
        int gaze_ran = dms_frontend_process(s_fe, t, result.face ? result.landmarks : nullptr, APP_FRAME_W, APP_FRAME_H,
                                            result.presence, run_gaze, nullptr, &ctx, &in);
        int64_t t1 = esp_timer_get_time();
        dms_core_step(s_core, &in, &out);
        int64_t t2 = esp_timer_get_time();
        dms_frontend_set_openness(s_fe, out.openness);

        /* sounds and LED: the continuous tier pattern + a one-shot advisory chime */
        alerts_set_continuous(out.sound == DMS_SOUND_CRITICAL ? SOUND_CRITICAL : out.sound == DMS_SOUND_WARNING ? SOUND_WARNING : SOUND_NONE);
        if (out.chime) alerts_play_once(SOUND_CHIME);
        alerts_set_led(led_for(&out, overheated));

        for (int i = 0; i < out.n_events; ++i) {
            const dms_event_t *e = &out.events[i];
            serial_io_print_event(e);
            trip_log_event(e, wall_unix());
            if (e->clip && dev->clips) clips_request(DMS_EVENT_NAMES[e->type], e->t);
            if (e->type == DMS_EV_CALIBRATED) { alerts_play_once(SOUND_SYSTEM); save_profile(t); last_profile_t = t; }
        }
        trip_log_frame(&in);
        if (dev->serial_frames) {
            serial_frame_extra_t x = {cap_ms, result.times.detect_ms, result.times.crop_ms, result.times.mesh_ms,
                                      gaze_ran ? (float)(t1 - t0) * 1e-3f : 0.0f, (float)(t2 - t1) * 1e-3f,
                                      gaze_ran, result.tracked, result.presence, power_temperature_c(), ir_led_is_on() ? 1 : 0,
                                      gps.fix ? 1 : 0, imu.present ? 1 : 0, ctx.yaw_rate_dps};
            serial_io_print_frame(&out, cfg, &x);
        }

        /* the button: short press tags the last alert as wrong (when parked), long press recalibrates */
        for (button_event_t b = alerts_button_poll(); b != BUTTON_NONE; b = alerts_button_poll()) {
            bool parked = !isfinite(speed) || speed < cfg->context.stationary_kmh;
            if (b == BUTTON_LONG) {
                dms_core_force_recalibration(s_core, t);
                alerts_play_once(SOUND_TAG_ACK);
            } else if (parked && dms_core_tag_last_alert(s_core, t)) {
                alerts_play_once(SOUND_TAG_ACK);
            }
        }

        /* periodic saves (power can vanish at any moment) */
        if (t - last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); last_summary_t = t; }
        if (out.calibrated && t - last_profile_t >= 600.0) { save_profile(t); last_profile_t = t; }

        /* parked with nobody in the seat: sleep until the IMU feels motion (or the button) */
        bool parked_empty = gps.fix && gps.speed_kmh >= 0.0f && gps.speed_kmh < 1.0f && !result.face;
        if (!parked_empty) parked_since = NAN;
        else if (!isfinite(parked_since)) parked_since = t;
        if (dev->sleep_after_s > 0.0 && isfinite(parked_since) && t - parked_since >= dev->sleep_after_s)
            end_trip_and_sleep(t, &imu);

        /* the single frame buffer goes back only now (CAMERA_GRAB_WHEN_EMPTY: the next capture is fresh) */
        esp_camera_fb_return(fb);
        frame_index++;
        vTaskDelay(1);
    }
}

/* ---------------------------------------------------------------- boot */
extern "C" void app_main(void)
{
    power_init();
    esp_chip_info_t info;
    esp_chip_info(&info);
    ESP_LOGI(TAG, "XIAO ESP32S3 Sense driver monitor, %s: %d cores, rev %d, reset %s, wake %s", FIRMWARE_VERSION, info.cores,
             info.revision, power_reset_reason_str(), power_wakeup_cause_str());
    log_heap("boot");
    if (serial_io_init() != 0) ESP_LOGW(TAG, "serial commands unavailable");
    storage_init(nullptr);
    if (alerts_init() != 0) ESP_LOGW(TAG, "alerts unavailable");
    alerts_set_led(LED_BOOT);

    app_settings_defaults(&s_settings);
    app_settings_load(&s_settings);
    const app_device_t *dev = &s_settings.device;
    s_muted = s_settings.engine.alerts.shadow_mode != 0.0;
    alerts_set_muted(s_muted);

    gps_init(dev->gps_baud);
    imu_init();
    ir_led_init(APP_IR_LED_GPIO);
    ir_led_set_thresholds((float)dev->ir_on_below, (float)dev->ir_off_above);
    if (dev->ir_mode >= 0) ir_led_set_mode(dev->ir_mode ? IR_FORCE_ON : IR_FORCE_OFF);
    if (dev->clips) {
        clips_init(0, (float)dev->clip_pre_s, (float)dev->clip_post_s);
        clips_set_quality(dev->clip_quality);
        clips_set_max_fps((float)dev->clip_fps);
    }

    if (models_store_init() != 0) { ESP_LOGE(TAG, "halted: models partition missing (flash the merged image)"); alerts_set_led(LED_NO_FACE); return; }
    if (tflm_models_init() != 0) { ESP_LOGE(TAG, "halted: TFLM models failed to load"); return; }
    if (init_gazenet() != 0) { ESP_LOGE(TAG, "halted: gaze network failed to load"); return; }

    s_core = static_cast<dms_core_t *>(heap_caps_malloc(dms_core_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_fe = static_cast<dms_frontend_t *>(heap_caps_malloc(dms_frontend_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_profiles = static_cast<dms_profile_t *>(heap_caps_calloc(DMS_MAX_PROFILES, sizeof(dms_profile_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_core || !s_fe || !s_profiles || dms_core_init(s_core, &s_settings.engine) != 0 ||
        dms_frontend_init(s_fe, s_net, &s_settings.engine, nullptr) != 0) {
        ESP_LOGE(TAG, "halted: engine init failed");
        return;
    }
    s_n_profiles = profile_store_load(s_profiles, DMS_MAX_PROFILES);
    dms_core_set_profiles(s_core, s_profiles, s_n_profiles);
    dms_core_reset(s_core);
    ESP_LOGI(TAG, "engine: %u bytes, front end %u bytes (PSRAM), %d profile(s)", (unsigned)dms_core_sizeof(),
             (unsigned)dms_frontend_sizeof(), s_n_profiles);

    if (camera_xiao_init() != 0) { ESP_LOGE(TAG, "halted: camera init failed"); return; }
    pipeline_init();
    pipeline_set_redetect_every(dev->redetect_every_n);
    log_heap("after init");

    char boot[384];
    snprintf(boot, sizeof boot,
             "{\"firmware\":\"%s\",\"reset\":\"%s\",\"wake\":\"%s\",\"brownout\":%s,\"config_keys\":%d,\"config_rejected\":%d,"
             "\"profiles\":%d,\"frame\":[%d,%d],\"focal_scale\":%.3f,\"gaze_every_n\":%d}\n",
             FIRMWARE_VERSION, power_reset_reason_str(), power_wakeup_cause_str(), power_was_brownout() ? "true" : "false",
             s_settings.keys_applied, s_settings.keys_rejected, s_n_profiles, APP_FRAME_W, APP_FRAME_H,
             s_settings.engine.front_end.focal_scale, dev->gaze_every_n);
    trip_log_open(dev->log_features, s_settings.engine.log.feature_rate_hz, boot);
    serial_io_print_ready(storage_mounted() ? 1 : 0, storage_trip_index());
    alerts_play_once(SOUND_BOOT);
    xTaskCreatePinnedToCore(pipeline_task, "pipeline", APP_PIPELINE_STACK, nullptr, APP_PIPELINE_PRIORITY, nullptr, APP_PIPELINE_CORE);
}
