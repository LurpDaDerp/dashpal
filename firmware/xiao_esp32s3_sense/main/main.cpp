/* Driver monitoring dashcam firmware for the Seeed XIAO ESP32S3 Sense.
 *
 * camera (OV2640) -> BlazeFace int8 + Face Mesh V2 int8 (TFLM / ESP-NN, pipeline.cc) -> 478
 * landmarks -> dms_frontend (gaze network in C, landmark head pose, eyes, mouth, face signature)
 * -> dms_core (road-centre calibration,
 * zones, distraction D1-D4, drowsiness F1-F4, fatigue score, alert tiers) -> KY-012 buzzer +
 * on-board LED / logs and event clips on the on-board flash (no microSD card) / USB-serial JSON
 * and file / settings commands.  The USB console also carries the human-readable progress log:
 * numbered boot steps, state changes, a status line every APP_STATUS_LOG_S and stall reports
 * (status_log.h; "log" replays it).  Board setup and wiring: ../README.md. */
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
#include "image_quality.h"
#include "models_store.h"
#include "pipeline.h"
#include "power.h"
#include "serial_io.h"
#include "status_log.h"
#include "stream.h"
#include "storage.h"
#include "tflm_models.h"
#include "trip_log.h"

static const char *TAG = "dms";
#define FIRMWARE_VERSION "dms-core 2.6 (camera + KY-012 buzzer, on-board flash, fresh calibration per drive, console progress log, USB camera viewer)"

static app_settings_t s_settings;
static gazenet_t *s_net = nullptr;
static dms_core_t *s_core = nullptr;
static dms_frontend_t *s_fe = nullptr;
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
     * enough PSRAM stays free for the camera buffer and the engine. */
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
static void write_summary(void)
{
    static dms_summary_t sum;
    dms_core_summary(s_core, &sum);
    trip_log_summary(&sum, dms_core_config(s_core));
}

static void end_trip_and_sleep(double t)
{
    static dms_output_t out;
    ESP_LOGI(TAG, "trip end: explicit sleep command -> deep sleep");
    dms_core_end_trip(s_core, t, &out);
    for (int i = 0; i < out.n_events; ++i) { serial_io_print_event(&out.events[i]); trip_log_event(&out.events[i], -1.0); }
    write_summary();
    alerts_set_continuous(SOUND_NONE);
    alerts_set_led(LED_SLEEP);
    storage_flush_all_blocking(3000);
    alerts_prepare_sleep();
    power_deep_sleep(APP_BUTTON_GPIO);   /* does not return */
}

static void new_trip(void)
{
    dms_core_reset(s_core);
    dms_frontend_reset(s_fe);
    pipeline_reset();
}

static void handle_commands(double t)
{
    for (;;) {
        serial_cmd_t cmd = serial_io_poll();
        if (cmd == CMD_NONE) break;
        switch (cmd) {
        case CMD_RESET: new_trip(); ESP_LOGI(TAG, "new trip: calibration and all trip state cleared"); printf("{\"ok\":\"new trip\"}\n"); break;
        case CMD_CALIB: dms_core_force_recalibration(s_core, t); ESP_LOGI(TAG, "recalibrating: look at the road ahead"); printf("{\"ok\":\"recalibrating\"}\n"); break;
        case CMD_TAG: printf("{\"ok\":\"tag\",\"tagged\":%d}\n", dms_core_tag_last_alert(s_core, t)); break;
        case CMD_MUTE: s_muted = true; alerts_set_muted(true); ESP_LOGI(TAG, "muted: alerts computed and logged, buzzer silent"); printf("{\"ok\":\"muted (shadow mode)\"}\n"); break;
        case CMD_UNMUTE: s_muted = false; alerts_set_muted(false); ESP_LOGI(TAG, "unmuted: the buzzer sounds alerts"); printf("{\"ok\":\"unmuted\"}\n"); break;
        case CMD_SUMMARY: { static dms_summary_t s; dms_core_summary(s_core, &s); serial_io_print_summary(&s); break; }
        case CMD_SLEEP: end_trip_and_sleep(t); break;
        case CMD_STATS: {
            storage_stats_t ss; clips_stats_t cs;
            storage_get_stats(&ss); clips_get_stats(&cs);
            printf("{\"stats\":{\"heap_internal\":%u,\"heap_psram\":%u,\"storage\":%d,\"trip\":%d,\"storage_kb\":%.0f,\"storage_free_kb\":%.0f,"
                   "\"storage_low\":%d,\"log_dropped\":%u,\"files_deleted\":%u,"
                   "\"sensor_mode\":\"camera_only\",\"buzzer_gpio\":%d,\"muted\":%d,\"clips\":%u,"
                   "\"temp\":%.1f,\"reset\":\"%s\",\"wake\":\"%s\"}}\n",
                   (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                   ss.mounted, ss.trip_index, (double)ss.total_bytes / 1024.0, (double)ss.free_bytes / 1024.0, ss.low_space,
                   (unsigned)ss.dropped_bytes, (unsigned)ss.files_deleted, alerts_buzzer_gpio(), s_muted ? 1 : 0,
                   (unsigned)cs.clips_written, power_temperature_c(),
                   power_reset_reason_str(), power_wakeup_cause_str());
            break;
        }
        default: break;
        }
    }
}

/* ---------------------------------------------------------------- the frame loop */
static const char *const QUALITY_TXT[] = {"TRACKING (face and eyes readable)", "HEAD_ONLY (face found, eyes not readable)",
                                           "LOST (no face in view)"};
static const char *const QUALITY_NAME[] = {"TRACKING", "HEAD_ONLY", "LOST"};
static const char *const CAL_TXT[] = {"NONE", "PROVISIONAL", "CALIBRATED", "LOW_CONFIDENCE"};
static const char *const SOUND_TXT[] = {"none", "chime", "warning", "critical"};
static const char *const LED_TXT[LED_MODE_COUNT] = {
    "solid = booting", "fast blink = no face", "double blink = calibrating (look at the road ahead)",
    "short blink every 2 s = monitoring", "long on / short off = monitoring limited (eyes not readable)",
    "triple blink = overheated, paused", "solid = alert", "off = sleep", "slow blink = error (see the log)"};

static const char *quality_txt(int q) { return QUALITY_TXT[(q >= 0 && q < 3) ? q : 2]; }

/* One line every APP_STATUS_LOG_S: what the board is doing, for a person watching the terminal. */
static void log_status(uint32_t frames, double window_s, float frame_ms, float cap_ms, const pipeline_result_t *r, float gaze_ms,
                       float core_ms, int gaze_ran, const dms_output_t *o, const dms_config_t *cfg, led_mode_t led)
{
    char gaze[48] = "gaze -", gaze_ms_txt[16] = "skipped";
    if (gaze_ran) snprintf(gaze_ms_txt, sizeof gaze_ms_txt, "%.0f", gaze_ms);
    if (isfinite(o->gaze_yaw) && isfinite(o->gaze_pitch))
        snprintf(gaze, sizeof gaze, "gaze yaw %.1f pitch %.1f", o->gaze_yaw, o->gaze_pitch);
    const char *zone = o->zone < 0 ? "-" : (o->zone < cfg->n_zones ? cfg->zones[o->zone].name : "OTHER");
    ESP_LOGI(TAG, "status: up %.0f s | %" PRIu32 " frames, %.2f fps over %.0f s | last frame %.1f s = camera %.0f + detect %.0f "
                  "+ crop %.0f + mesh %.0f + gaze %s + engine %.1f ms",
             (double)esp_timer_get_time() * 1e-6, frames, window_s > 0 ? frames / window_s : 0.0, window_s, frame_ms * 1e-3,
             cap_ms, r->times.detect_ms, r->times.crop_ms, r->times.mesh_ms, gaze_ms_txt, core_ms);
    ESP_LOGI(TAG, "        face %s%s (presence %.2f) | %s | %s, zone %s | calibration %s %.0f%% | sound %s%s | LED %s | %.1f C | "
                  "free RAM %u KB internal, %u KB PSRAM",
             r->face ? "yes" : "no", r->face ? (r->tracked ? ", tracked" : ", detected") : "", r->presence, quality_txt(o->quality), gaze,
             zone, CAL_TXT[o->calib_status & 3], o->calib_progress * 100.0, SOUND_TXT[o->sound & 3], s_muted ? " (muted)" : "",
             LED_TXT[led], power_temperature_c(), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

static led_mode_t led_for(const dms_output_t *o, bool overheated)
{
    if (overheated) return LED_OVERHEAT;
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
    double last_summary_t = 0.0;
    bool overheated = false;
    /* the last logged state: a line is printed when one changes */
    int prev_quality = -1, prev_cal = -1, prev_sound = DMS_SOUND_NONE;
    led_mode_t prev_led = LED_BOOT;
    int cam_fails = 0;
    stream_mode_t prev_stream = STREAM_OFF;
    double status_t = -1e9, status_window_t = 0.0;
    uint32_t status_frames = 0;
    ESP_LOGI(TAG, "pipeline running on core %d: camera -> face detector -> face mesh -> gaze network -> engine -> buzzer / LED / logs",
             xPortGetCoreID());
    for (;;) {
        status_log_stage("camera capture");
        int64_t t_cap = esp_timer_get_time();
        camera_fb_t *fb = camera_xiao_capture();
        if (!fb) {
            if (++cam_fails == APP_CAMERA_FAIL_ALARM) {
                ESP_LOGE(TAG, "camera: %d captures in a row failed - reseat the Sense camera board / its ribbon cable; retrying", cam_fails);
                alerts_set_led(LED_ERROR);
                prev_led = LED_ERROR;
            }
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        if (cam_fails >= APP_CAMERA_FAIL_ALARM) ESP_LOGI(TAG, "camera: frames arriving again after %d failed captures", cam_fails);
        else if (frame_index == 0) ESP_LOGI(TAG, "camera: first frame %ux%u received", (unsigned)fb->width, (unsigned)fb->height);
        cam_fails = 0;
        double t = (double)esp_timer_get_time() * 1e-6;
        float cap_ms = (float)(esp_timer_get_time() - t_cap) * 1e-3f;

        handle_commands(t);

        /* a hot cabin: pause inference until the chip cools (spec "Power from the 12 V socket") */
        overheated = power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c);
        if (overheated) {
            alerts_set_continuous(SOUND_NONE);
            alerts_set_led(LED_OVERHEAT);
            prev_led = LED_OVERHEAT;
            status_log_frame_done(frame_index);
            esp_camera_fb_return(fb);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        /* the PC viewer's camera preview (stream.h): monitoring pauses, the bare camera goes out */
        const stream_mode_t sm = stream_mode();
        if (sm != prev_stream) {
            if (sm == STREAM_PREVIEW) {
                ESP_LOGW(TAG, "monitoring PAUSED: camera preview for the USB viewer (no alerts until it ends)");
            } else if (prev_stream == STREAM_PREVIEW) {
                ESP_LOGI(TAG, "monitoring resumed after the camera preview");
                pipeline_reset();
            }
            prev_stream = sm;
        }
        if (sm == STREAM_PREVIEW) {
            alerts_set_continuous(SOUND_NONE);
            stream_offer(fb, nullptr);
            status_log_frame_done(frame_index);
            esp_camera_fb_return(fb);
            vTaskDelay(1);
            continue;
        }

        if (pipeline_process(fb, &result) != 0) {
            esp_camera_fb_return(fb);
            ESP_LOGE(TAG, "pipeline error on frame %" PRIu32, frame_index);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        /* image quality of the face region (camera-only quality gate) */
        float luma = NAN, sharp = NAN;
        {
            int x0 = 0, y0 = 0, x1 = APP_FRAME_W - 1, y1 = APP_FRAME_H - 1;
            if (result.face) face_box(result.landmarks, &x0, &y0, &x1, &y1);
            iq_luma_stats_rgb565((const uint16_t *)fb->buf, APP_FRAME_W, APP_FRAME_H, x0, y0, x1, y1, result.face ? 2 : 8, &luma, &sharp);
        }
        if (dev->clips) clips_push_frame(fb, t);

        /* No vehicle sensors: preserve unknowns in the log and use the core's existing
         * no-sensor policy (default 3-s budget). Never infer vehicle motion from a face. */
        memset(&ctx, 0, sizeof ctx);
        ctx.speed_kmh = NAN;
        ctx.yaw_rate_dps = NAN;
        ctx.local_min = NAN;
        ctx.brightness = result.face ? (double)luma : NAN;
        ctx.sharpness = result.face ? (double)sharp : NAN;

        int run_gaze = (dev->gaze_every_n <= 1) || (frame_index % (uint32_t)dev->gaze_every_n == 0);
        status_log_stage(run_gaze ? "gaze network" : "landmark features");
        int64_t t0 = esp_timer_get_time();
        int gaze_ran = dms_frontend_process(s_fe, t, result.face ? result.landmarks : nullptr, APP_FRAME_W, APP_FRAME_H,
                                            result.presence, run_gaze, nullptr, &ctx, &in);
        int64_t t1 = esp_timer_get_time();
        status_log_stage("engine");
        dms_core_step(s_core, &in, &out);
        int64_t t2 = esp_timer_get_time();
        dms_frontend_set_openness(s_fe, out.openness);

        /* KY-012 buzzer + LED: the warning / critical rhythm while the engine requests it, one beep per advisory */
        alerts_set_continuous(out.sound == DMS_SOUND_CRITICAL ? SOUND_CRITICAL : out.sound == DMS_SOUND_WARNING ? SOUND_WARNING : SOUND_NONE);
        if (out.chime) alerts_play_once(SOUND_CHIME);
        led_mode_t led = led_for(&out, overheated);
        alerts_set_led(led);
        status_log_stage("logs and outputs");

        /* the PC viewer's stream: this frame and what the pipeline saw in it (skipped while the
         * previous frame is still going out) */
        if (sm == STREAM_ON && !stream_busy()) {
            stream_overlay_t ov = {};
            ov.t = t;
            ov.face = result.face;
            ov.tracked = result.tracked;
            ov.presence = result.presence;
            ov.landmarks = result.face ? result.landmarks : nullptr;
            ov.gaze_yaw = out.gaze_yaw;
            ov.gaze_pitch = out.gaze_pitch;
            ov.head_yaw = out.head_yaw;
            ov.head_pitch = out.head_pitch;
            ov.head_roll = out.head_roll;
            ov.openness = out.openness;
            ov.eyes_closed = out.eyes_closed;
            ov.quality = QUALITY_NAME[(out.quality >= 0 && out.quality < 3) ? out.quality : 2];
            ov.calibration = CAL_TXT[out.calib_status & 3];
            ov.zone = out.zone < 0 ? "" : (out.zone < cfg->n_zones ? cfg->zones[out.zone].name : "OTHER");
            ov.sound = SOUND_TXT[out.sound & 3];
            ov.calib_progress = out.calib_progress;
            ov.fps = out.fps;
            ov.frame_ms = (double)(esp_timer_get_time() - t_cap) * 1e-3;
            stream_offer(fb, &ov);
        }

        /* state changes, in words */
        if (out.quality != prev_quality) {
            ESP_LOGI(TAG, "face: %s", quality_txt(out.quality));
            prev_quality = out.quality;
        }
        if (out.calib_status != prev_cal) {
            if (prev_cal < 0)
                ESP_LOGI(TAG, "calibration: %s (%.0f%%)", CAL_TXT[out.calib_status & 3], out.calib_progress * 100.0);
            else
                ESP_LOGI(TAG, "calibration: %s -> %s (%.0f%%)", CAL_TXT[prev_cal & 3], CAL_TXT[out.calib_status & 3], out.calib_progress * 100.0);
            prev_cal = out.calib_status;
        }
        if (led != prev_led) {
            ESP_LOGI(TAG, "LED: %s", LED_TXT[led]);
            prev_led = led;
        }
        if (out.sound != prev_sound) {
            if (out.sound == DMS_SOUND_NONE) ESP_LOGI(TAG, "buzzer: %s alert stopped", SOUND_TXT[prev_sound & 3]);
            else ESP_LOGW(TAG, "buzzer: %s alert sounding%s", SOUND_TXT[out.sound & 3], s_muted ? " (muted: silent)" : "");
            prev_sound = out.sound;
        }
        if (out.chime) ESP_LOGI(TAG, "buzzer: advisory chime%s", s_muted ? " (muted: silent)" : "");

        for (int i = 0; i < out.n_events; ++i) {
            const dms_event_t *e = &out.events[i];
            const bool known = e->type >= 0 && e->type < DMS_EVENT_COUNT;
            const char *msg = known ? DMS_EVENT_MESSAGE[e->type] : "";
            ESP_LOGI(TAG, "event %s: tier %d%s%s%s%s", known ? DMS_EVENT_NAMES[e->type] : "?", e->tier, e->audible ? ", audible" : "",
                     e->clip && dev->clips ? ", clip saved" : "", msg[0] ? " - " : "", msg);
            serial_io_print_event(e);
            trip_log_event(e, -1.0);
            if (e->clip && dev->clips) clips_request(DMS_EVENT_NAMES[e->type], e->t);
            if (e->type == DMS_EV_CALIBRATED) alerts_play_once(SOUND_SYSTEM);
        }
        trip_log_frame(&in);
        if (dev->serial_frames) {
            serial_frame_extra_t x = {cap_ms, result.times.detect_ms, result.times.crop_ms, result.times.mesh_ms,
                                      gaze_ran ? (float)(t1 - t0) * 1e-3f : 0.0f, (float)(t2 - t1) * 1e-3f,
                                      gaze_ran, result.tracked, result.presence, power_temperature_c()};
            serial_io_print_frame(&out, cfg, &x);
        }

        /* BOOT: short press tags the last alert; long press recalibrates.
         * The user operates it while parked; the camera cannot determine vehicle speed. */
        for (button_event_t b = alerts_button_poll(); b != BUTTON_NONE; b = alerts_button_poll()) {
            if (b == BUTTON_LONG) {
                ESP_LOGI(TAG, "button: long press -> recalibrating (look at the road ahead)");
                dms_core_force_recalibration(s_core, t);
                alerts_play_once(SOUND_TAG_ACK);
            } else if (dms_core_tag_last_alert(s_core, t)) {
                ESP_LOGI(TAG, "button: short press -> the last alert is tagged as wrong");
                alerts_play_once(SOUND_TAG_ACK);
            } else {
                ESP_LOGI(TAG, "button: short press -> no recent alert to tag");
            }
        }

        /* periodic saves (power can vanish at any moment) */
        if (t - last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); last_summary_t = t; }

        /* the status line: after the first frame, then every APP_STATUS_LOG_S */
        status_frames++;
        if (t - status_t >= APP_STATUS_LOG_S) {
            float frame_ms = (float)(esp_timer_get_time() - t_cap) * 1e-3f;
            log_status(status_frames, frame_index == 0 ? frame_ms * 1e-3 : t - status_window_t, frame_ms, cap_ms, &result,
                       (float)(t1 - t0) * 1e-3f, (float)(t2 - t1) * 1e-3f, gaze_ran, &out, cfg, led);
            status_t = t;
            status_window_t = t;
            status_frames = 0;
        }

        /* Keep monitoring through face loss. Sleep is explicit because the camera cannot
         * distinguish a parked vehicle from an occluded or absent driver. */

        /* the single frame buffer goes back only now (CAMERA_GRAB_WHEN_EMPTY: the next capture is fresh) */
        esp_camera_fb_return(fb);
        status_log_frame_done(frame_index);
        frame_index++;
        vTaskDelay(1);
    }
}

/* ---------------------------------------------------------------- boot */
#define BOOT_STEPS 10

extern "C" void app_main(void)
{
    status_log_init();   /* first: every later line is also kept for the "log" command */
    power_init();
    esp_chip_info_t info;
    esp_chip_info(&info);
    ESP_LOGI(TAG, "XIAO ESP32S3 Sense driver monitor, %s: %d cores, rev %d, reset %s, wake %s", FIRMWARE_VERSION, info.cores,
             info.revision, power_reset_reason_str(), power_wakeup_cause_str());
    log_heap("boot");

    status_log_boot_step(1, BOOT_STEPS, "USB console");
    if (serial_io_init() != 0) ESP_LOGW(TAG, "serial commands unavailable");

    status_log_boot_step(2, BOOT_STEPS, "flash file system and settings");
    if (storage_init(nullptr) != 0) ESP_LOGW(TAG, "no flash storage: default settings, no trip logs or clips (monitoring still runs)");
    app_settings_defaults(&s_settings);
    app_settings_load(&s_settings);
    const app_device_t *dev = &s_settings.device;
    s_muted = s_settings.engine.alerts.shadow_mode != 0.0;

    status_log_boot_step(3, BOOT_STEPS, "buzzer, LED and BOOT button");
    alerts_set_muted(s_muted);   /* before the task starts: a shadow-mode boot never beeps */
    if (alerts_init(dev->buzzer_gpio, dev->buzzer_active_low != 0) != 0) ESP_LOGW(TAG, "alerts unavailable");
    alerts_set_led(LED_BOOT);
    if (s_muted) ESP_LOGI(TAG, "shadow_mode is on: alerts are logged, the buzzer stays silent");

    status_log_boot_step(4, BOOT_STEPS, "event clip recorder");
    if (dev->clips) {
        clips_init(0, (float)dev->clip_pre_s, (float)dev->clip_post_s);
        clips_set_quality(dev->clip_quality);
        clips_set_max_fps((float)dev->clip_fps);
    } else {
        ESP_LOGI(TAG, "clips off (device.clips)");
    }

    status_log_boot_step(5, BOOT_STEPS, "models partition");
    if (models_store_init() != 0) status_log_halt("models partition missing or damaged - flash the merged release image");
    status_log_boot_step(6, BOOT_STEPS, "face detector and face mesh models (TFLM)");
    if (tflm_models_init() != 0) status_log_halt("the face detector / face mesh models failed to load (see the lines above)");
    status_log_boot_step(7, BOOT_STEPS, "gaze network");
    if (init_gazenet() != 0) status_log_halt("the gaze network failed to load (see the lines above)");

    status_log_boot_step(8, BOOT_STEPS, "driver-monitoring engine");
    s_core = static_cast<dms_core_t *>(heap_caps_malloc(dms_core_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_fe = static_cast<dms_frontend_t *>(heap_caps_malloc(dms_frontend_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_core || !s_fe) status_log_halt("out of PSRAM for the engine");
    if (dms_core_init(s_core, &s_settings.engine) != 0 || dms_frontend_init(s_fe, s_net, &s_settings.engine, nullptr) != 0)
        status_log_halt("engine init failed (config.json values?  'defaults' then 'reboot' restores the defaults)");
    /* every power-up calibrates afresh: the engine holds one calibration (this driver's, in RAM),
     * keeps adapting it while driving, and nothing is stored between trips */
    ESP_LOGI(TAG, "engine: %u bytes, front end %u bytes (PSRAM)", (unsigned)dms_core_sizeof(), (unsigned)dms_frontend_sizeof());

    status_log_boot_step(9, BOOT_STEPS, "camera (OV2640)");
    if (camera_xiao_init() != 0) status_log_halt("camera init failed - reseat the Sense camera board and its ribbon cable");

    status_log_boot_step(10, BOOT_STEPS, "frame pipeline and trip log");
    pipeline_init();
    pipeline_set_redetect_every(dev->redetect_every_n);
    log_heap("after init");

    char boot[384];
    snprintf(boot, sizeof boot,
             "{\"firmware\":\"%s\",\"reset\":\"%s\",\"wake\":\"%s\",\"brownout\":%s,\"config_keys\":%d,\"config_rejected\":%d,"
             "\"frame\":[%d,%d],\"focal_scale\":%.3f,\"gaze_every_n\":%d}\n",
             FIRMWARE_VERSION, power_reset_reason_str(), power_wakeup_cause_str(), power_was_brownout() ? "true" : "false",
             s_settings.keys_applied, s_settings.keys_rejected, APP_FRAME_W, APP_FRAME_H,
             s_settings.engine.front_end.focal_scale, dev->gaze_every_n);
    trip_log_open(dev->log_features, s_settings.engine.log.feature_rate_hz, boot);
    status_log_boot_done();
    ESP_LOGI(TAG, "a frame takes several seconds; a status line follows the first one, then one every %d s", APP_STATUS_LOG_S);
    serial_io_print_ready(storage_mounted() ? 1 : 0, storage_trip_index());
    alerts_play_once(SOUND_BOOT);
    if (xTaskCreatePinnedToCore(pipeline_task, "pipeline", APP_PIPELINE_STACK, nullptr, APP_PIPELINE_PRIORITY, nullptr, APP_PIPELINE_CORE) != pdPASS)
        status_log_halt("pipeline task creation failed (out of internal RAM)");
}
