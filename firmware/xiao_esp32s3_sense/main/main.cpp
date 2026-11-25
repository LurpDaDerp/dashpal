/* Driver monitoring dashcam firmware for the Seeed XIAO ESP32S3 Sense.
 *
 * camera (OV3660 / OV2640, VGA, 20.8 fps, captured continuously: camera_xiao.h) ->
 * core 1: compact int8 face model + compact int8 eye model (with its eye-state head: P(closed) per
 * eye), the left eye's on core 0 at the same time (TFLM / ESP-NN, pipeline.cc; the compact int8
 * detector only to acquire a face) -> 478 landmarks;
 * core 0, the back end, on that frame while core 1 runs the next one: image quality, the phone-at-ear
 * model ~1.25 Hz (behavior.c), the int8 egaze gaze model on the two eye crops (gaze_worker.c) -> dms_frontend
 * (landmark head pose, eyes, mouth, face signature) -> dms_core (road-centre calibration, zones,
 * distraction D1-D4, drowsiness F1-F4, fatigue score, alert tiers) -> passive buzzer + on-board LED /
 * logs and event clips on the on-board flash (no microSD card) / USB-serial JSON and file /
 * settings commands / the Bluetooth link to the RoadWise phone app (ble_gatt.h: the link routes every alert to
 * the connected phone, which acknowledges each one and plays it, the buzzer being the fallback; the phone gets every
 * event and sends GPS speed and local time for the engine's context).  The USB console also carries the human-readable progress log: numbered boot
 * steps, state changes, a status line every APP_STATUS_LOG_S and stall reports (status_log.h; "log"
 * replays it).  Board setup and wiring: ../README.md. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "aim_flag.h"
#include "alert_sounds.h"
#include "alerts.h"
#include "behavior.h"
#include "bhv_config.h"
#include "bhv_preproc.h"
#include "bhv_preproc_fast.h"
#include "app_config.h"
#include "esp_attr.h"
#include "app_settings.h"
#include "ble_gatt.h"
#include "bootloader_random.h"
#include "camcheck.h"
#include "camera_xiao.h"
#include "clips.h"
#include "dms_aim.h"
#include "dms_core.h"
#include "dms_frontend.h"
#include "driver/usb_serial_jtag.h"
#include "esp_chip_info.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "gaze_worker.h"
#include "hil.h"   /* HIL: dataset replay over USB (HIL_INTEGRATION.md) */
#include "image_quality.h"
#include "models_store.h"
#include "nvs_flash.h"
#include "pipeline.h"
#include "power.h"
#include "serial_io.h"
#include "status_log.h"
#include "stream.h"
#include "storage.h"
#include "tflm_models.h"
#include "trip_log.h"

static const char *TAG = "dms";
#define FIRMWARE_VERSION "dms-core 3.6 (compact int8 face + eye models with the eye-state head, int8 egaze gaze + phone-at-ear model on core 0 every 2nd frame, compact detector, crop split across both cores; passive buzzer (PWM tones), Bluetooth link to the RoadWise app, on-board flash, USB viewer, HIL replay)"

EXT_RAM_BSS_ATTR static app_settings_t s_settings;
static dms_core_t *s_core = nullptr;
static dms_frontend_t *s_fe = nullptr;
static bool s_muted = false;
static alert_sounds_t s_alert_sounds;   /* device.alert_sounds: the rhythm per alert (alert_sounds.h) */
static uint32_t s_boot_id = 1;          /* random, non-zero, every boot: the Bluetooth link's event key (boot_id, seq) */
EXT_RAM_BSS_ATTR static ble_live_t s_live;   /* STATUS "live": a blink in the last 60 s (ble_link.h) */
/* The camera's re-aim flag (aim_flag.h, STATUS bit 7): kept in NVS across power cycles, about the camera, not the driver */
#define AIM_NVS_NS "dms_aim"
#define AIM_NVS_KEY "need"
static aim_flag_t s_aim;

static void aim_flag_load(void)
{
    uint8_t v = 0;
    nvs_handle_t h;
    if (nvs_open(AIM_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_u8(h, AIM_NVS_KEY, &v) != ESP_OK) v = 0;
        nvs_close(h);
    }
    aim_flag_init(&s_aim, v);
    if (v) ESP_LOGW(TAG, "the camera needs re-aiming (kept from an earlier drive)");
}

/* the flag changed (the back end, on a change only: a few times a drive at most) */
static void aim_flag_store(uint8_t needed)
{
    nvs_handle_t h;
    if (nvs_open(AIM_NVS_NS, NVS_READWRITE, &h) != ESP_OK) return;
    if (nvs_set_u8(h, AIM_NVS_KEY, needed) == ESP_OK) nvs_commit(h);
    nvs_close(h);
    if (needed) ESP_LOGW(TAG, "the camera needs re-aiming");
    else ESP_LOGI(TAG, "the camera's re-aim flag cleared");
}
/* set by the back end's command handler, applied by the pipeline task before its next frame */
static volatile bool s_pipeline_reset_req = false;

static void log_heap(const char *when)
{
    ESP_LOGI(TAG, "[%s] free internal %u (largest %u, lowest so far %u), free PSRAM %u", when,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

/* ---------------------------------------------------------------- sounds */
/* Every buzzer sound change goes through here, so the Bluetooth link sees it first: it routes every alert to
 * the connected phone, which acknowledges it (the gate is set before the buzzer hears of a new sound, and a
 * one-shot advisory is held for the phone); an ending sound is cleared on the buzzer first, so opening the gate cannot let the
 * last of its rhythm sound there; whatever must sound on the buzzer now is queued to it.  route = 0 (HIL / replay
 * frames, monitoring paused): nothing goes to the phone, an alert it showed is stopped, the buzzer
 * plays as before.  phone / tier / level: the phone's sound code, the alert tier and the critical step. */
static void app_sound_set(sound_t cont, uint8_t phone, uint8_t tier, uint8_t level, const sound_t *once, const uint8_t *once_phone,
                          int n_once, bool route)
{
    ble_once_t bo[ALERT_SOUNDS_MAX_ONCE];
    int n = 0;
    for (int i = 0; i < n_once && i < ALERT_SOUNDS_MAX_ONCE; ++i) bo[n++] = {(int)once[i], once_phone ? once_phone[i] : (uint8_t)0};
    /* the no-face alert sounds only through a live phone link (ble_link.c): a frame that is not routed (camera
     * check, replay) never sounds it on the buzzer */
    if (cont == SOUND_NO_FACE && !route) cont = SOUND_NONE;
    if (cont == SOUND_NONE) alerts_set_continuous(SOUND_NONE);   /* before the gate can open */
    int gate;
    if (route) {
        gate = ble_gatt_on_sound(cont == SOUND_NONE ? 0 : phone, tier, level, bo, n);   /* plays (or holds) the one-shots */
    } else {
        gate = ble_gatt_on_sound(0, 0, 0, nullptr, 0);
        if (gate >= 0)
            for (int i = 0; i < n; ++i) alerts_play_once(once[i]);
    }
    if (gate < 0) {   /* no Bluetooth link state (device.ble 0): the buzzer, as always - except the no-face alert */
        alerts_set_cont_gate(false);
        for (int i = 0; i < n; ++i) alerts_play_once(once[i]);
        if (cont == SOUND_NO_FACE) cont = SOUND_NONE;
    }
    alerts_set_continuous(cont);
}

static void app_sound_off(void) { app_sound_set(SOUND_NONE, 0, 0, 0, nullptr, nullptr, 0, false); }

/* the Bluetooth link's view of the dashcam (STATUS state, docs/BLE_PROTOCOL.md 3.1) when monitoring is not running: at
 * boot and while paused the kept re-aim flag (bit 7) still goes out, so a phone never reads it cleared */
static void ble_state_paused(uint8_t state)
{
    ble_gatt_set_device(state, s_aim.needed ? BLE_SF_REAIM : 0, 0, (int8_t)fmaxf(-128.0f, fminf(127.0f, power_temperature_c())));
}

/* an engine event for events.jsonl's "unix" and the phone: its wall time once a phone has sent the time */
static double event_unix(const dms_event_t *e)
{
    int64_t ms;
    return ble_gatt_epoch_ms((uint32_t)(uint64_t)llround(e->t * 1000.0), &ms) ? (double)ms * 1e-3 : -1.0;
}

static void ble_event(const dms_event_t *e)
{
    const ble_event_rec_t r = ble_link_make_event(e->type, e->tier, e->audible, e->detail, e->t, e->t_start, e->value);
    ble_gatt_on_event(&r);
}

/* ---------------------------------------------------------------- trip control */
static void write_summary(void)
{
    EXT_RAM_BSS_ATTR static dms_summary_t sum;
    dms_core_summary(s_core, &sum);
    trip_log_summary(&sum, dms_core_config(s_core));
}

static void end_trip_and_sleep(double t)
{
    EXT_RAM_BSS_ATTR static dms_output_t out;
    ESP_LOGI(TAG, "trip end: explicit sleep command -> deep sleep");
    dms_core_end_trip(s_core, t, &out);
    for (int i = 0; i < out.n_events; ++i) {
        serial_io_print_event(&out.events[i]);
        trip_log_event(&out.events[i], event_unix(&out.events[i]));
        ble_event(&out.events[i]);
    }
    write_summary();
    app_sound_off();
    alerts_set_led(LED_SLEEP);
    vTaskDelay(pdMS_TO_TICKS(200));   /* the trip-end events to a connected phone */
    ble_gatt_stop();                  /* Bluetooth off before deep sleep */
    storage_flush_all_blocking(3000);
    alerts_prepare_sleep();
    power_deep_sleep(APP_BUTTON_GPIO);   /* does not return */
}

static void new_trip(void)
{
    dms_core_reset(s_core);
    dms_frontend_reset(s_fe);
    behavior_reset();
    s_pipeline_reset_req = true;
}

/* ---------------------------------------------------------------- "bench" */
static volatile bool s_bench_pending = false;
static void bench_landmarks(void);

/* Runs on the pipeline task between frames (no frame held, the back end idle): camera
 * period, the crops, a profiled invoke of each model on the real camera image, one gaze-network
 * pass.  One JSON line per measurement, so a PC script can tabulate them.  "bench 0x2MP" first
 * sets the OV3660 PLL (multiplier M, PCLK divider P), "bench 0x1NN" times framesize NN. */
static void run_bench(void)
{
    int arg = serial_io_bench_arg();
    sensor_t *s = esp_camera_sensor_get();
    int framesize = -1;
    if (s && arg >= 0x200) {
        int mult = (arg >> 4) & 0x1f, pdiv = arg & 0xf;
        int r = s->set_pll ? s->set_pll(s, false, mult, 1, 0, false, 2, true, pdiv) : -1;
        printf("{\"bench\":\"pll\",\"mult\":%d,\"pclk_div\":%d,\"rc\":%d}\n", mult, pdiv, r);
    } else if (s && arg >= 0x100) {
        framesize = arg & 0xff;
        int r = s->set_framesize(s, (framesize_t)framesize);
        printf("{\"bench\":\"framesize\",\"value\":%d,\"rc\":%d}\n", framesize, r);
    }
    for (int i = 0; i < 4; ++i) { camera_fb_t *f = esp_camera_fb_get(); if (f) esp_camera_fb_return(f); }
    /* camera: back-to-back grabs; the driver's timestamps give the sensor period */
    int64_t tc = esp_timer_get_time();
    int got = 0;
    int64_t ts_first = 0, ts_last = 0;
    int fw = 0, fh = 0;
    for (int i = 0; i < 12; ++i) {
        camera_fb_t *f = esp_camera_fb_get();
        if (!f) continue;
        int64_t ts = (int64_t)f->timestamp.tv_sec * 1000000 + f->timestamp.tv_usec;
        if (!got) ts_first = ts;
        ts_last = ts;
        fw = f->width; fh = f->height;
        got++;
        esp_camera_fb_return(f);
    }
    printf("{\"bench\":\"camera\",\"frames\":%d,\"ms_per_get\":%.1f,\"ms_between_frames\":%.1f,\"size\":[%d,%d],\"sensor\":\"0x%04x\"}\n", got,
           (double)(esp_timer_get_time() - tc) * 1e-3 / 12, got > 1 ? (ts_last - ts_first) * 1e-3 / (got - 1) : 0.0, fw, fh,
           s ? s->id.PID : 0);
    if (s && framesize >= 0) {
        s->set_framesize(s, APP_FRAME_SIZE);
        for (int i = 0; i < 4; ++i) { camera_fb_t *f = esp_camera_fb_get(); if (f) esp_camera_fb_return(f); }
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) { printf("{\"bench\":\"error\",\"what\":\"no frame\"}\n"); return; }
    mp_image_t img = {fb->buf, (int)fb->width, (int)fb->height, MP_PIX_RGB565_BE};
    mp_roi_t pad = mp_letterbox_roi(img.width, img.height, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE);
    int64_t t0 = esp_timer_get_time();
    if (tflm_detector_compact()) {
        const mp_rect_t lb = {(float)pad.cx, (float)pad.cy, (float)pad.w, (float)pad.h, 0.0f, 0};
        mp_crop_compact(&img, &lb, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, 4, tflm_detector_input());
    } else {
        mp_crop_rotated_rect(&img, &pad, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, NULL, tflm_detector_input());
    }
    int64_t t1 = esp_timer_get_time();
    /* a face-sized ROI at the centre (the size a driver at the mount gives) and an eye-sized one */
    mp_rect_t fr = {img.width * 0.5f, img.height * 0.5f, 270.0f, 270.0f, 0.1f, 0};
    mp_crop_compact(&img, &fr, tflm_face_size(), tflm_face_size(), tflm_face_s2d(), tflm_face_input());
    int64_t t2 = esp_timer_get_time();
    mp_rect_t er = {img.width * 0.45f, img.height * 0.45f, 70.0f, 35.0f, 0.1f, 1};
    mp_crop_compact(&img, &er, MP_EYE_W, MP_EYE_H, tflm_eye_s2d(), tflm_eye_input());
    int64_t t3 = esp_timer_get_time();
    printf("{\"bench\":\"crop\",\"detector_ms\":%.2f,\"face_ms\":%.2f,\"eye_ms\":%.2f}\n", (t1 - t0) * 1e-3, (t2 - t1) * 1e-3, (t3 - t2) * 1e-3);
    {
        /* where the crop time goes: the same 64 x 32 eye-size crop from a small image in internal
         * RAM / in PSRAM, into internal RAM / the eye tensor; and plain PSRAM read throughput */
        const int sw = 96, sh = 72;
        uint8_t *si = static_cast<uint8_t *>(heap_caps_malloc(sw * sh * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        uint8_t *sp = static_cast<uint8_t *>(heap_caps_malloc(sw * sh * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        int8_t *oi = static_cast<int8_t *>(heap_caps_malloc(64 * 32 * 3, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (si && sp && oi) {
            for (int y = 0; y < sh; ++y) memcpy(si + y * sw * 2, fb->buf + (size_t)(y + 200) * img.width * 2 + 270 * 2, sw * 2);
            memcpy(sp, si, sw * sh * 2);
            mp_rect_t r = {48.0f, 36.0f, 70.0f, 35.0f, 0.1f, 1};
            mp_image_t ii = {si, sw, sh, MP_PIX_RGB565_BE}, ip = {sp, sw, sh, MP_PIX_RGB565_BE};
            int64_t a0 = esp_timer_get_time();
            mp_crop_compact(&ii, &r, 64, 32, 4, oi);
            int64_t a1 = esp_timer_get_time();
            mp_crop_compact(&ip, &r, 64, 32, 4, oi);
            int64_t a2 = esp_timer_get_time();
            mp_crop_compact(&ii, &r, 64, 32, 4, tflm_eye_input());
            int64_t a3 = esp_timer_get_time();
            mp_crop_compact(&ip, &r, 64, 32, 4, tflm_eye_input());
            int64_t a4 = esp_timer_get_time();
            /* PSRAM read throughput: 32-bit sum over the camera frame; memcpy PSRAM -> internal */
            uint32_t sum = 0;
            const uint32_t *w = reinterpret_cast<const uint32_t *>(fb->buf);
            int64_t b0 = esp_timer_get_time();
            for (size_t k = 0; k < (size_t)APP_FRAME_W * APP_FRAME_H / 2; ++k) sum += w[k];
            int64_t b1 = esp_timer_get_time();
            for (int k = 0; k < 40; ++k) memcpy(si, fb->buf + (size_t)k * 13824, 13824);
            int64_t b2 = esp_timer_get_time();
            printf("{\"bench\":\"crop_where\",\"int_to_int\":%.3f,\"psram_to_int\":%.3f,\"int_to_tensor\":%.3f,\"psram_to_tensor\":%.3f,"
                   "\"psram_read_MBps\":%.1f,\"psram_memcpy_MBps\":%.1f,\"sum\":%u}\n",
                   (a1 - a0) * 1e-3, (a2 - a1) * 1e-3, (a3 - a2) * 1e-3, (a4 - a3) * 1e-3, 614400.0 / (b1 - b0), 40 * 13824.0 / (b2 - b1), (unsigned)(sum & 1));
        } else {
            printf("{\"bench\":\"crop_where\",\"error\":\"alloc\",\"largest_internal\":%u}\n", (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        }
        heap_caps_free(si);
        heap_caps_free(sp);
        heap_caps_free(oi);
    }
    esp_camera_fb_return(fb);
    fflush(stdout);
    tflm_bench();
    bench_landmarks();
    printf("{\"bench\":\"done\"}\n");
    fflush(stdout);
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
        case CMD_MUTE: s_muted = true; alerts_set_muted(true); ble_gatt_set_muted(true); ESP_LOGI(TAG, "muted: alerts computed and logged, buzzer silent"); printf("{\"ok\":\"muted (shadow mode)\"}\n"); break;
        case CMD_UNMUTE: s_muted = false; alerts_set_muted(false); ble_gatt_set_muted(false); ESP_LOGI(TAG, "unmuted: the buzzer sounds alerts"); printf("{\"ok\":\"unmuted\"}\n"); break;
        case CMD_SUMMARY: { static dms_summary_t s; dms_core_summary(s_core, &s); serial_io_print_summary(&s); break; }
        case CMD_SLEEP: end_trip_and_sleep(t); break;
        case CMD_BENCH: s_bench_pending = true; break;
        case CMD_STATS: {
            storage_stats_t ss; clips_stats_t cs;
            storage_get_stats(&ss); clips_get_stats(&cs);
            char ble[160];
            ble_gatt_stats_json(ble, sizeof ble);
            printf("{\"stats\":{\"heap_internal\":%u,\"heap_psram\":%u,\"storage\":%d,\"trip\":%d,\"storage_kb\":%.0f,\"storage_free_kb\":%.0f,"
                   "\"storage_low\":%d,\"log_dropped\":%u,\"files_deleted\":%u,"
                   "\"sensor_mode\":\"camera_only\",\"buzzer_gpio\":%d,\"buzzer_fw\":\"passive\",\"buzzer_drive\":\"%s\",\"muted\":%d,\"clips\":%u,"
                   "\"temp\":%.1f,\"reset\":\"%s\",\"wake\":\"%s\",\"ble\":{%s}}}\n",
                   (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                   ss.mounted, ss.trip_index, (double)ss.total_bytes / 1024.0, (double)ss.free_bytes / 1024.0, ss.low_space,
                   (unsigned)ss.dropped_bytes, (unsigned)ss.files_deleted, alerts_buzzer_gpio(), alerts_buzzer_drive(), s_muted ? 1 : 0,
                   (unsigned)cs.clips_written, power_temperature_c(),
                   power_reset_reason_str(), power_wakeup_cause_str(), ble);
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
#define SOUND_TXT(s) DMS_SOUND_NAMES[(unsigned)(s) < (unsigned)DMS_SOUND_COUNT ? (s) : 0]
static const char *const LED_TXT[LED_MODE_COUNT] = {
    "solid = booting", "fast blink = no face", "double blink = calibrating (look at the road ahead)",
    "short blink every 2 s = monitoring", "long on / short off = monitoring limited (eyes not readable)",
    "triple blink = overheated, paused", "solid = alert", "off = sleep", "slow blink = error (see the log)",
    "flicker = identify (Bluetooth)", "quick flash every 250 ms = Bluetooth pairing window open",
    "dash-dot every 1 s = camera picture going to the phone (aiming)"};

static const char *quality_txt(int q) { return QUALITY_TXT[(q >= 0 && q < 3) ? q : 2]; }

/* A captured frame on its way through the two stages: landmarks (core 1, the pipeline task) and the
 * back end (core 0: gaze, front end, engine, outputs) while core 1 runs the next frame. */
typedef struct {
    camera_fb_t *fb;        /* the image the pipeline processes: cam, or the replay frame */
    camera_fb_t *cam;       /* the camera's buffer (held until the back end has finished the frame) */
    uint32_t index;
    double t;
    int64_t t_cap;          /* the frame's capture start (esp_timer) */
    float cap_ms;           /* core 1 waiting for the frame */
    stream_mode_t stream;
    pipeline_result_t res;
    float luma, sharp;      /* the face region's mean luma and Laplacian variance (the whole frame without a face) */
    float scene_luma;       /* the whole frame's mean luma (step 8) on every frame: the no-face rule's dark / bright test */
    int want_gaze;          /* a face, and gaze_every_n selects this frame */
    float post_ms;          /* image-quality statistics (core 0, before the engine) */
    float wait_ms;          /* core 1 waiting for the back end to finish the previous frame */
    float period_ms;        /* core 1: from the previous frame's grab to this one's */
    int is_hil;             /* HIL: a replayed dataset frame (written into the grabbed camera buffer), not the camera's */
    int reset_engine;       /* HIL: the back end resets the engine before this frame (a replay starts / ends) */
    hil_frame_info_t hil;   /* HIL: its seq, dataset time, first flag */
    double phone_handheld;  /* the behaviour model's temporal rule (behavior.h): the engine's input for this frame */
    behavior_frame_t bhv;   /* its run on this frame, if any */
} frame_t;

static TaskHandle_t s_pipeline_task = nullptr, s_backend_task = nullptr;

/* the back end's state (the pipeline task writes prev_led only while the back end is idle) */
typedef struct {
    int prev_quality, prev_cal, prev_sound;
    led_mode_t prev_led;
    double status_t, status_window_t, last_summary_t;
    uint32_t status_frames;
    /* sums over the status window, for its average timings */
    double sum_period, sum_cap, sum_lm, sum_iq, sum_wait, sum_backend, sum_gaze, sum_engine;
    double sum_stream, sum_log, sum_json, sum_clips;   /* the back end's outputs */
    double sum_bhv;                                    /* the phone-at-ear model (one run in ~14 frames) */
    uint32_t n_period, n_backend;
} finish_state_t;

static finish_state_t s_fin;

/* One line every APP_STATUS_LOG_S: what the board is doing, for a person watching the terminal. */
static void log_status(uint32_t frames, double window_s, const frame_t *f, float gaze_ms, float core_ms, int gaze_ran, const dms_output_t *o,
                       const dms_config_t *cfg, led_mode_t led, const finish_state_t *st)
{
    const pipeline_result_t *r = &f->res;
    char gaze[48] = "gaze -", gaze_ms_txt[16] = "skipped";
    if (gaze_ran) snprintf(gaze_ms_txt, sizeof gaze_ms_txt, "%.0f", gaze_ms);
    if (isfinite(o->gaze_yaw) && isfinite(o->gaze_pitch))
        snprintf(gaze, sizeof gaze, "gaze yaw %.1f pitch %.1f", o->gaze_yaw, o->gaze_pitch);
    const char *zone = o->zone < 0 ? "-" : (o->zone < cfg->n_zones ? cfg->zones[o->zone].name : "OTHER");
    ESP_LOGI(TAG, "status: up %.0f s | %" PRIu32 " frames, %.2f fps over %.0f s | last frame: camera %.0f + %scrop %.1f + face %.1f + eyes %.1f ms "
                  "(core 1; crop rows on core 0 %.1f ms) | gaze %s ms (core 0) | engine %.1f ms",
             (double)esp_timer_get_time() * 1e-6, frames, window_s > 0 ? frames / window_s : 0.0, window_s, f->cap_ms,
             r->ran_detector ? "DETECTOR + " : "", r->times.crop_ms, r->times.face_ms, r->times.eye_ms, r->times.crop_core0_ms, gaze_ms_txt, core_ms);
    if (st->n_period && st->n_backend) {   /* the window's averages: where each core's frame time goes */
        const double np = st->n_period, nb = st->n_backend;
        const double period = st->sum_period / np, cap = st->sum_cap / np, lm = st->sum_lm / np, iq = st->sum_iq / np, wait = st->sum_wait / np;
        ESP_LOGI(TAG, "        window averages: frame period %.1f ms (core 1) = camera wait %.1f + landmarks %.1f + waiting for core 0 %.1f + "
                      "other %.1f | core 0 back end %.1f ms per frame = image quality %.1f + gaze %.1f + phone model %.1f + engine %.1f + "
                      "outputs %.1f (stream %.1f, events / trip log %.1f, JSON %.1f, clip frame %.1f)",
                 period, cap, lm, wait, period - cap - lm - wait, st->sum_backend / nb, iq, st->sum_gaze / nb, st->sum_bhv / nb,
                 st->sum_engine / nb, (st->sum_backend - st->sum_gaze - st->sum_engine - st->sum_bhv) / nb - iq, st->sum_stream / nb,
                 st->sum_log / nb, st->sum_json / nb, st->sum_clips / nb);
    }
    if (behavior_active()) {
        behavior_stats_t b;
        behavior_take_stats(&b);
        ESP_LOGI(TAG, "        phone-at-ear model: %u runs in the window, crop %.1f + model %.1f ms per run (longest %.1f), last margin %d "
                      "(fires at %d of %d runs >= %d), fired %u",
                 b.runs, b.runs ? b.sum_pre_ms / b.runs : 0.0, b.runs ? b.sum_run_ms / b.runs : 0.0, b.max_ms, b.last_margin, BHV_RULE_K,
                 BHV_RULE_N, s_settings.device.behavior_margin_q, b.fired);
    }
    if (r->ran_detector) ESP_LOGI(TAG, "        face detector %.0f ms (only to find a face; tracking needs none)", r->times.detect_ms);
    {
        uint32_t d[4];
        camera_xiao_drops(d);
        if (d[0] || d[1] || d[2] || d[3])
            ESP_LOGI(TAG, "        camera frames dropped since boot: %" PRIu32 " copy task stalled, %" PRIu32 " copy overtaken, %" PRIu32
                          " wrong size; %" PRIu32 " captures waited for a free buffer", d[0], d[1], d[2], d[3]);
    }
    ESP_LOGI(TAG, "        face %s%s (presence %.2f) | %s | %s, zone %s | calibration %s %.0f%% | sound %s%s | LED %s | %.1f C | "
                  "free RAM %u KB internal (lowest since boot %u), %u KB PSRAM, stack free %u B pipeline / %u B back end",
             r->face ? "yes" : "no", r->face ? (r->kept_other ? ", another face (re-detecting)" : r->tracked ? ", tracked" : ", detected") : "",
             r->presence, quality_txt(o->quality), gaze,
             zone, CAL_TXT[o->calib_status & 3], o->calib_progress * 100.0, SOUND_TXT(o->sound), s_muted ? " (muted)" : "",
             LED_TXT[led], power_temperature_c(), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024), (unsigned)uxTaskGetStackHighWaterMark(s_pipeline_task),
             (unsigned)uxTaskGetStackHighWaterMark(s_backend_task));
    {   /* the aim watch's leaky buckets (bench tuning of aim.watch_*) and the camera's kept re-aim flag */
        static const char *const AIM_TXT[] = {"undecided", "placed well", "needs re-aiming"};
        double bad, good;
        int ast;
        dms_core_aim_watch(s_core, &bad, &good, &ast);
        ESP_LOGI(TAG, "        aim watch %s: bad %.0f of %.0f s, good %.0f of %.0f s | re-aim flag %s",
                 AIM_TXT[ast >= 0 && ast <= 2 ? ast : 0], bad, cfg->aim.watch_raise_s, good, cfg->aim.watch_clear_s,
                 s_aim.needed ? "set" : "clear");
    }
}

static led_mode_t led_for(const dms_output_t *o, bool overheated)
{
    if (overheated) return LED_OVERHEAT;
    if (o->quality == DMS_Q_LOST) return LED_NO_FACE;
    if (o->quality == DMS_Q_HEAD_ONLY) return LED_LIMITED;
    if (!o->calibrated) return LED_CALIBRATING;
    return LED_MONITORING;
}

/* "replay on": the stored test frame (models partition bench_face.rgb565: a driver at the mount's
 * size, tools/make_bench_frame.py) replaces the camera image - the whole pipeline's speed with a
 * face in view when nobody sits in front of the camera. */
static camera_fb_t s_replay_fb;
static bool s_have_replay = false;
static const uint8_t *s_replay_src = nullptr;

static void load_replay_frame(void)
{
    models_entry_t e;
    if (models_store_get("bench_face.rgb565", &e) != 0 || e.size != (size_t)APP_FRAME_W * APP_FRAME_H * 2) return;
    memset(&s_replay_fb, 0, sizeof s_replay_fb);
    s_replay_src = e.data;   /* copied to PSRAM at the first "replay on" (replay_frame) */
    s_replay_fb.len = e.size;
    s_replay_fb.width = APP_FRAME_W;
    s_replay_fb.height = APP_FRAME_H;
    s_replay_fb.format = PIXFORMAT_RGB565;
    s_have_replay = true;
    ESP_LOGI(TAG, "replay frame available (console \"replay on\": the pipeline processes it instead of the camera image)");
}

/* The replay frame in PSRAM like a camera buffer (the flash mapping reads slower), or nullptr. */
static camera_fb_t *replay_frame(void)
{
    if (!s_have_replay) return nullptr;
    if (!s_replay_fb.buf) {
        uint8_t *buf = static_cast<uint8_t *>(heap_caps_malloc(s_replay_fb.len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!buf) {
            ESP_LOGW(TAG, "replay: no PSRAM for the frame");
            s_have_replay = false;
            return nullptr;
        }
        memcpy(buf, s_replay_src, s_replay_fb.len);
        s_replay_fb.buf = buf;
    }
    return &s_replay_fb;
}

/* "bench": the replay frame's landmarks through the whole pipeline (detector, then tracked twice):
 * a hash of the landmark floats, to show a change left the results bit for bit the same */
static void bench_landmarks(void)
{
    camera_fb_t *rf = replay_frame();
    if (!rf) return;
    pipeline_result_t *rp = static_cast<pipeline_result_t *>(heap_caps_malloc(sizeof(pipeline_result_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!rp) return;
    pipeline_result_t &r = *rp;
    pipeline_reset();
    for (int i = 0; i < 3; ++i) {
        rf->timestamp.tv_sec = 0;
        if (pipeline_process(rf, NAN, &r) != 0) { printf("{\"bench\":\"lmcheck\",\"error\":1}\n"); break; }
        uint32_t h = 2166136261u;
        const uint8_t *p = (const uint8_t *)r.landmarks;
        for (size_t k = 0; k < sizeof r.landmarks; ++k) h = (h ^ p[k]) * 16777619u;
        printf("{\"bench\":\"lmcheck\",\"i\":%d,\"face\":%d,\"det\":%d,\"presence\":%.6f,\"hash\":\"%08" PRIx32 "\",\"lm1\":[%.6f,%.6f,%.6f],"
               "\"lm468\":[%.6f,%.6f],\"lm473\":[%.6f,%.6f],\"closed_p\":[%.4f,%.4f],\"crop_ms\":%.2f,\"face_ms\":%.2f,\"eye_ms\":%.2f,\"det_ms\":%.1f}\n",
               i, r.face, r.ran_detector, (double)r.presence, h, (double)r.landmarks[3], (double)r.landmarks[4], (double)r.landmarks[5],
               (double)r.landmarks[468 * 3], (double)r.landmarks[468 * 3 + 1], (double)r.landmarks[473 * 3], (double)r.landmarks[473 * 3 + 1],
               (double)r.closed_p[0], (double)r.closed_p[1], (double)r.times.crop_ms, (double)r.times.face_ms, (double)r.times.eye_ms, (double)r.times.detect_ms);
    }
    if (r.face) {
        /* the gaze model on the last (tracked) result, and its inputs for a host parity check:
         * {"bench":"gaze", gaze, ms, rects, landmarks (float32 LE), eye crops (int8), base64} */
        float gaze[3] = {0, 0, 0}, ms = 0.0f;
        const int ok = gaze_worker_compute(&r, APP_FRAME_W, APP_FRAME_H, (float)s_settings.engine.front_end.focal_scale, gaze, &ms);
        static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const size_t nb = sizeof r.landmarks + sizeof r.eye_input;
        char *txt = static_cast<char *>(heap_caps_malloc(nb / 3 * 4 + 16, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        uint8_t *raw = static_cast<uint8_t *>(heap_caps_malloc(nb + 3, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (txt && raw) {
            memcpy(raw, r.landmarks, sizeof r.landmarks);
            memcpy(raw + sizeof r.landmarks, r.eye_input, sizeof r.eye_input);
            size_t o = 0;
            for (size_t k = 0; k < nb; k += 3) {
                const uint32_t v = (uint32_t)raw[k] << 16 | (k + 1 < nb ? (uint32_t)raw[k + 1] << 8 : 0) | (k + 2 < nb ? raw[k + 2] : 0);
                txt[o++] = B64[(v >> 18) & 63];
                txt[o++] = B64[(v >> 12) & 63];
                txt[o++] = k + 1 < nb ? B64[(v >> 6) & 63] : '=';
                txt[o++] = k + 2 < nb ? B64[v & 63] : '=';
            }
            txt[o] = 0;
            printf("{\"bench\":\"gaze\",\"ok\":%d,\"ms\":%.2f,\"gaze\":[%.9g,%.9g,%.9g],\"focal_scale\":%.9g,\"rects\":[[%.9g,%.9g,%.9g,%.9g,%.9g],"
                   "[%.9g,%.9g,%.9g,%.9g,%.9g]],\"payload\":\"",
                   ok, (double)ms, (double)gaze[0], (double)gaze[1], (double)gaze[2], (double)(float)s_settings.engine.front_end.focal_scale,
                   (double)r.eye_rect[0].cx, (double)r.eye_rect[0].cy, (double)r.eye_rect[0].w, (double)r.eye_rect[0].h,
                   (double)r.eye_rect[0].rotation, (double)r.eye_rect[1].cx, (double)r.eye_rect[1].cy, (double)r.eye_rect[1].w,
                   (double)r.eye_rect[1].h, (double)r.eye_rect[1].rotation);
            fwrite(txt, 1, o, stdout);
            printf("\"}\n");
        }
        heap_caps_free(txt);
        heap_caps_free(raw);
    }
    if (r.face && tflm_bhv_input()) {
        /* the phone-at-ear model on the same (tracked) result: its crop and invoke times and logits
         * (the bench frame is a driver looking ahead: phone_ear must stay well below the margin) */
        const mp_roi_t roi = mp_landmarks_to_roi(r.landmarks, APP_FRAME_W, APP_FRAME_H);
        const int64_t b0 = esp_timer_get_time();
        const int rc = bhv_preprocess(rf->buf, APP_FRAME_W, APP_FRAME_H, (float)roi.cx, (float)roi.cy, (float)roi.w, tflm_bhv_input());
        const int64_t b1 = esp_timer_get_time();
        /* behavior_preprocess (the one the back end runs) must write exactly the reference's tensor */
        int same = -1;
        float fast_ms = 0.0f;
        if (int8_t *chk = static_cast<int8_t *>(heap_caps_malloc(BHV_INPUT_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT))) {
            const int64_t f0 = esp_timer_get_time();
            behavior_preprocess(rf->buf, APP_FRAME_W, APP_FRAME_H, (float)roi.cx, (float)roi.cy, (float)roi.w, chk);
            fast_ms = (float)(esp_timer_get_time() - f0) * 1e-3f;
            same = memcmp(chk, tflm_bhv_input(), BHV_INPUT_BYTES) == 0;
            heap_caps_free(chk);
        }
        const int8_t *q = nullptr;
        int n = 0;
        const int rr = rc == 0 ? tflm_bhv_run(&q, &n) : -1;
        const int64_t b2 = esp_timer_get_time();
        if (rr == 0 && n == BHV_N_OUT) {
            int best = -1000;
            for (int c = 0; c < n; ++c)
                if (c != BHV_PHONE_EAR && q[c] > best) best = q[c];
            printf("{\"bench\":\"behavior\",\"crop_ms\":%.2f,\"model_ms\":%.2f,\"roi\":[%.2f,%.2f,%.2f],\"logits\":[%d,%d,%d,%d,%d,%d,%d,%d,%d],"
                   "\"margin\":%d,\"margin_q\":%d,\"fast_crop_ms\":%.2f,\"fast_crop_identical\":%d}\n",
                   (b1 - b0) * 1e-3, (b2 - b1) * 1e-3, roi.cx, roi.cy, roi.w, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8],
                   (int)q[BHV_PHONE_EAR] - best, s_settings.device.behavior_margin_q, (double)fast_ms, same);
        } else {
            printf("{\"bench\":\"behavior\",\"error\":%d}\n", rc ? 1 : 2);
        }
    }
    heap_caps_free(rp);
    pipeline_reset();
    fflush(stdout);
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

/* The setup's aiming picture (ble_view.h, docs/BLE_PROTOCOL.md section 3.5), while a phone's setup streams it: this frame's
 * aim score (dms_aim.h, the aim.* settings) for the AIM frame and, when the stream wants a picture, the frame for its
 * encoder.  The score never feeds the engine, which runs on as always; no value of it is logged. */
static void aim_frame(const frame_t *f, const dms_input_t *in, const dms_config_t *cfg)
{
    const pipeline_result_t *r = &f->res;
    dms_aim_input_t ai;
    memset(&ai, 0, sizeof ai);
    ai.face = r->face && !r->kept_other;   /* a face with landmarks, and the driver's (not another face the pipeline kept) */
    double box[4];
    dms_aim_box(ai.face ? r->landmarks : nullptr, APP_FRAME_W, APP_FRAME_H, box);
    ai.x0 = box[0];
    ai.x1 = box[1];
    ai.y0 = box[2];
    ai.y1 = box[3];
    ai.aspect = (double)APP_FRAME_H / (double)APP_FRAME_W;
    ai.iod = in->iod;
    ai.yaw = in->head_yaw;
    ai.pitch = in->head_pitch;
    ai.roll = in->head_roll;
    ai.luma = r->face ? (double)f->luma : NAN;
    ai.mirrored = cfg->vehicle.camera_mirrored != 0.0;
    dms_aim_result_t res;
    dms_aim_score(&ai, cfg, &res);
    const bool face = res.hint != DMS_AIM_NO_FACE;
    const auto deg = [](double v) { return (int8_t)(isfinite(v) ? fmax(-127.0, fmin(127.0, round(v))) : 0.0); };
    ble_view_aim_t a;
    a.seq = (uint8_t)(f->index & 0xffu);
    a.score = ble_view_score_byte(res.score, cfg->aim.good_score);   /* at or above the good byte exactly with the flag */
    a.hint = (uint8_t)res.hint;   /* its edges are the sent picture's: the sensor applies APP_CAM_VFLIP to this very frame */
    a.flags = (uint8_t)((face ? BLE_AIM_F_FACE : 0) | (res.fully_in_frame ? BLE_AIM_F_IN_FRAME : 0) |
                        (face && res.score >= cfg->aim.good_score ? BLE_AIM_F_GOOD : 0));
    a.iod = (uint8_t)(face && isfinite(ai.iod) ? fmax(0.0, fmin(255.0, round(500.0 * ai.iod))) : 0.0);
    a.yaw = face ? deg(ai.yaw) : 0;
    a.pitch = face ? deg(ai.pitch) : 0;
    ble_gatt_aim_put(&a);
    ble_gatt_view_offer((const uint8_t *)f->fb->buf, APP_FRAME_W, APP_FRAME_H);   /* downscaled now, when a picture is wanted */
}

/* Frame f's second stage (the back end, core 0): its gaze, the front end and the engine, the
 * buzzer / LED, the viewer stream, logs and events.  The frame buffer is returned by the caller. */
static void finish_frame(frame_t *f, finish_state_t *st)
{
    EXT_RAM_BSS_ATTR static dms_input_t in;
    EXT_RAM_BSS_ATTR static dms_input_t ctx;
    EXT_RAM_BSS_ATTR static dms_output_t out;
    const app_device_t *dev = &s_settings.device;
    const dms_config_t *cfg = dms_core_config(s_core);
    const pipeline_result_t *r = &f->res;
    const double t = f->t;

    float gaze[3], gaze_ms = 0.0f;
    int gaze_ran = 0;
    if (f->want_gaze) {
        /* egaze: the eye CNN on the two eye crops core 1 kept, then the head and the geometry */
        gaze_ran = gaze_worker_compute(r, APP_FRAME_W, APP_FRAME_H, (float)s_settings.engine.front_end.focal_scale, gaze, &gaze_ms);
        if (!gaze_ran) ESP_LOGW(TAG, "gaze model failed on frame %" PRIu32, f->index);
    }

    /* No vehicle sensors: the phone's GPS speed and local time over Bluetooth while it sends them
     * (ble_link.h: unknown = NaN, the engine's camera-only policy); never inferred from a face.  phone_live: 1 while
     * the phone's STATEs are within their TTL, else 0 (the no-face rules sound nothing without it).  A HIL
     * dataset replay runs on unknowns only (it must match its host twin). */
    const bool live_frame = !f->is_hil && f->fb == f->cam;   /* not a HIL / "replay on" frame */
    memset(&ctx, 0, sizeof ctx);
    ctx.speed_kmh = NAN;
    ctx.yaw_rate_dps = NAN;
    ctx.local_min = NAN;
    ctx.phone_live = NAN;
    if (!f->is_hil) ble_gatt_context(&ctx.speed_kmh, &ctx.local_min, &ctx.phone_live);
    ctx.brightness = r->face ? (double)f->luma : NAN;
    ctx.sharpness = r->face ? (double)f->sharp : NAN;

    int64_t t1 = esp_timer_get_time();
    dms_frontend_process(s_fe, t, r->face ? r->landmarks : nullptr, APP_FRAME_W, APP_FRAME_H, r->presence, 0, gaze_ran ? gaze : nullptr,
                         &ctx, &in);
    in.phone_handheld = f->phone_handheld;   /* the behaviour model's rule (NaN: no model) */
    in.scene_luma = (double)f->scene_luma;   /* the whole frame's mean luma (the front end leaves it NaN) */
    /* the eye model's eye-state head: P(closed) per eye (the front end leaves them NaN = unknown) */
    if (r->face) {
        in.closed_p_r = (double)r->closed_p[0];
        in.closed_p_l = (double)r->closed_p[1];
    }
    dms_core_step(s_core, &in, &out);
    int64_t t2 = esp_timer_get_time();
    dms_frontend_set_openness(s_fe, out.openness);

    /* buzzer + LED: the warning / critical rhythm while the engine requests it, one beep per advisory;
     * through the Bluetooth link, which may route them to the phone (app_sound_set) */
    const bool monitoring = live_frame && !camcheck_active();
    {
        sound_t cont, once[ALERT_SOUNDS_MAX_ONCE];
        uint8_t once_phone[ALERT_SOUNDS_MAX_ONCE];
        const int n_once = alert_sounds_select(&s_alert_sounds, &out, cfg->alerts.warning_beeps_s, &cont, once);
        for (int i = 0; i < n_once; ++i) once_phone[i] = (uint8_t)alert_sounds_phone_once(&out, once[i]);
        const uint8_t tier = out.sound == DMS_SOUND_CRITICAL ? 3
                             : (out.sound == DMS_SOUND_WARNING || out.sound == DMS_SOUND_NO_FACE) ? 2 : 0;
        const uint8_t level = out.sound == DMS_SOUND_CRITICAL ? (uint8_t)out.critical_level : 0;
        app_sound_set(cont, (uint8_t)alert_sounds_phone_cont(&s_alert_sounds, &out), tier, level, once, once_phone, n_once, monitoring);
    }
    led_mode_t led = led_for(&out, false);
    alerts_set_led(led);
    /* the camera's re-aim flag: the aim watch's edges on monitored frames, cleared once an aiming stream stopped; that stop
     * also recalibrates (the camera may have moved), here in the engine's own task */
    const int view_ended = ble_gatt_take_view_ended();
    if (view_ended) {
        dms_core_force_recalibration(s_core, t);
        ESP_LOGI(TAG, "the camera view stopped: recalibrating, look at the road ahead");
        printf("{\"ok\":\"recalibrating\"}\n");
    }
    if (aim_flag_update(&s_aim, monitoring ? out.aim_state : -1, view_ended)) aim_flag_store(s_aim.needed);
    {   /* STATUS for the phone: monitoring state, detection ready, a live face (a blink in the last 60 s), re-aim */
        const int live = monitoring && ble_live_update(&s_live, t, r->face ? out.eyes_closed : -1);
        const uint8_t st = !monitoring ? BLE_STATE_PAUSED
                           : out.quality == DMS_Q_LOST ? BLE_STATE_NO_FACE
                           : out.quality == DMS_Q_HEAD_ONLY ? BLE_STATE_LIMITED
                           : !out.calibrated ? BLE_STATE_CALIBRATING : BLE_STATE_MONITORING;
        const double fps10 = isfinite(out.fps) ? out.fps * 10.0 : 0.0;
        ble_gatt_set_device(st, (uint8_t)((out.calibrated ? BLE_SF_CALIBRATED : 0) | (live ? BLE_SF_LIVE : 0) |
                                          (s_aim.needed ? BLE_SF_REAIM : 0)),
                            (uint8_t)fmax(0.0, fmin(255.0, fps10 + 0.5)), (int8_t)fmaxf(-128.0f, fminf(127.0f, power_temperature_c())));
    }
    {   /* a tracked face's time: the boot pairing window closes once a driver has been watched for 5 minutes (ble_link.h) */
        static double face_prev_t = -1.0;
        const double dt = face_prev_t >= 0.0 ? t - face_prev_t : 0.0;
        face_prev_t = t;
        if (monitoring && r->face && out.quality != DMS_Q_LOST && dt > 0.0 && dt < 1.0) ble_gatt_note_face((uint32_t)(dt * 1000.0 + 0.5));
    }
    /* the setup's aiming picture: only from live camera frames the engine monitors, never beside the USB viewer */
    ble_gatt_view_device(monitoring ? 1 : 0, stream_mode() != STREAM_OFF);
    if (monitoring && ble_gatt_view_on()) aim_frame(f, &in, cfg);

    /* the PC viewer's stream: this frame and what the pipeline saw in it (skipped while the
     * previous frame is still going out) */
    const int64_t t_out0 = esp_timer_get_time();
    if (f->stream == STREAM_ON && !stream_busy()) {
        stream_overlay_t ov = {};
        ov.t = t;
        ov.face = r->face;
        ov.tracked = r->tracked;
        ov.presence = r->presence;
        ov.landmarks = r->face ? r->landmarks : nullptr;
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
        ov.sound = SOUND_TXT(out.sound);
        ov.calib_progress = out.calib_progress;
        ov.fps = out.fps;
        ov.frame_ms = (double)(esp_timer_get_time() - f->t_cap) * 1e-3;
        stream_offer(f->fb, &ov);
    }

    const int64_t t_out1 = esp_timer_get_time();
    /* state changes, in words */
    if (out.quality != st->prev_quality) {
        ESP_LOGI(TAG, "face: %s", quality_txt(out.quality));
        st->prev_quality = out.quality;
    }
    if (out.calib_status != st->prev_cal) {
        if (st->prev_cal < 0)
            ESP_LOGI(TAG, "calibration: %s (%.0f%%)", CAL_TXT[out.calib_status & 3], out.calib_progress * 100.0);
        else
            ESP_LOGI(TAG, "calibration: %s -> %s (%.0f%%)", CAL_TXT[st->prev_cal & 3], CAL_TXT[out.calib_status & 3], out.calib_progress * 100.0);
        st->prev_cal = out.calib_status;
    }
    if (led != st->prev_led) {
        ESP_LOGI(TAG, "LED: %s", LED_TXT[led]);
        st->prev_led = led;
    }
    if (out.sound != st->prev_sound) {
        if (out.sound == DMS_SOUND_NONE) ESP_LOGI(TAG, "buzzer: %s alert stopped", SOUND_TXT(st->prev_sound));
        else ESP_LOGW(TAG, "buzzer: %s alert sounding%s", SOUND_TXT(out.sound), s_muted ? " (muted: silent)" : "");
        st->prev_sound = out.sound;
    }
    if (out.chime) ESP_LOGI(TAG, "buzzer: advisory chime%s", s_muted ? " (muted: silent)" : "");

    for (int i = 0; i < out.n_events; ++i) {
        const dms_event_t *e = &out.events[i];
        const bool known = e->type >= 0 && e->type < DMS_EVENT_COUNT;
        const char *msg = known ? DMS_EVENT_MESSAGE[e->type] : "";
        ESP_LOGI(TAG, "event %s: tier %d%s%s%s%s", known ? DMS_EVENT_NAMES[e->type] : "?", e->tier, e->audible ? ", audible" : "",
                 e->clip && dev->clips ? ", clip saved" : "", msg[0] ? " - " : "", msg);
        serial_io_print_event(e);
        if (!f->is_hil) trip_log_event(e, event_unix(e));   /* HIL: replays stay out of the trip log */
        if (monitoring) ble_event(e);                      /* the phone: live monitoring only (no HIL / replay / camcheck) */
        if (e->clip && dev->clips && !f->is_hil) clips_request(DMS_EVENT_NAMES[e->type], e->t);   /* HIL: no clips of replays */
        if (e->type == DMS_EV_DRIVER_CHANGE || e->type == DMS_EV_CAMERA_BUMP) behavior_reset();   /* esp-behavior INTEGRATION.md 6 */
    }
    if (!f->is_hil) trip_log_frame(&in);   /* HIL: replays stay out of the trip log */
    const int64_t t_out2 = esp_timer_get_time();
    /* the per-frame JSON line only while a USB host reads it (a PC: SOF packets; in the car the port only
     * powers the board): formatting it costs the back end ~0.6 ms a frame and the USB writer task its time */
    if (dev->serial_frames == 2 || (dev->serial_frames == 1 && usb_serial_jtag_is_connected())) {
        serial_frame_extra_t x = {f->cap_ms, r->times.detect_ms, r->times.crop_ms, r->times.face_ms, r->times.eye_ms,
                                  gaze_ran ? gaze_ms : 0.0f, (float)(t2 - t1) * 1e-3f, gaze_ran, r->tracked, r->presence, power_temperature_c(),
                                  (float)in.iris_x, (float)in.iris_y, (float)in.aim_place, s_aim.needed};
        serial_io_print_frame(&out, cfg, &x);
    }
    /* HIL: the replay's result line (seq, landmarks, gaze, engine state, events, timings) */
    if (f->is_hil) hil_report_frame(&f->hil, r, &out, cfg, gaze_ran, gaze, f->luma, f->sharp, gaze_ran ? gaze_ms : 0.0f, (float)(t2 - t1) * 1e-3f,
                                    f->bhv.ran, f->bhv.margin, f->bhv.fired);
    st->sum_stream += (double)(t_out1 - t_out0) * 1e-3;
    st->sum_log += (double)(t_out2 - t_out1) * 1e-3;
    st->sum_json += (double)(esp_timer_get_time() - t_out2) * 1e-3;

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
    if (!f->is_hil && t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); st->last_summary_t = t; }   /* HIL: not of replays */

    /* the status line: after the first frame, then every APP_STATUS_LOG_S */
    st->status_frames++;
    st->sum_gaze += gaze_ms;
    st->sum_engine += (double)(t2 - t1) * 1e-3;
    if (f->period_ms > 0.0f) {
        st->sum_period += f->period_ms;
        st->sum_cap += f->cap_ms;
        st->sum_lm += r->times.crop_ms + r->times.face_ms + r->times.eye_ms + r->times.detect_ms;
        st->sum_iq += f->post_ms;
        st->sum_wait += f->wait_ms;
        st->n_period++;
    }
    if (t - st->status_t >= APP_STATUS_LOG_S) {
        log_status(st->status_frames, f->index == 0 ? (esp_timer_get_time() - f->t_cap) * 1e-6 : t - st->status_window_t, f, gaze_ms,
                   (float)(t2 - t1) * 1e-3f, gaze_ran, &out, cfg, led, st);
        st->status_t = t;
        st->status_window_t = t;
        st->status_frames = 0;
        st->sum_period = st->sum_cap = st->sum_lm = st->sum_iq = st->sum_wait = st->sum_backend = st->sum_gaze = st->sum_engine = 0.0;
        st->sum_stream = st->sum_log = st->sum_json = st->sum_clips = st->sum_bhv = 0.0;
        st->n_period = st->n_backend = 0;
    }
}

/* ---------------------------------------------------------------- the back end (core 0) */
/* Up to APP_BACKEND_QUEUE frames wait for / are in the back end while the pipeline task fills the
 * next slot: a slow back-end frame (a gaze pass, a flash write) no longer holds core 1 up. */
#define FRAME_SLOTS (APP_BACKEND_QUEUE + 1)
static QueueHandle_t s_backend_q = nullptr;          /* frames for the back end, in order */
static SemaphoreHandle_t s_free_slots = nullptr;     /* frame slots the pipeline task may fill */
static SemaphoreHandle_t s_backend_done = nullptr;   /* given after each finished frame */
static volatile uint32_t s_submitted = 0, s_finished = 0;

/* Serves the console commands (at least every APP_BACKEND_POLL_MS) and finishes each frame the
 * pipeline task hands over, then gives its camera buffer and its slot back. */
static void backend_task(void *arg)
{
    (void)arg;
    for (;;) {
        frame_t *f = nullptr;
        xQueueReceive(s_backend_q, &f, pdMS_TO_TICKS(APP_BACKEND_POLL_MS));
        handle_commands(f ? f->t : hil_clock((double)esp_timer_get_time() * 1e-6));   /* HIL: the dataset clock between frames */
        if (!f) continue;
        int64_t t0 = esp_timer_get_time();
        if (f->reset_engine) {   /* HIL: a replay starts (dataset time from ~0) or ends (the wall clock again): a fresh trip */
            app_sound_off();
            dms_core_reset(s_core);
            dms_frontend_reset(s_fe);
            alert_sounds_init(&s_alert_sounds, s_settings.device.alert_sounds, s_settings.engine.alerts.calib_done_beep != 0.0);
            s_fin.last_summary_t = f->t;
            s_fin.status_t = s_fin.status_window_t = f->t;   /* the status window restarts on the new clock */
            s_fin.status_frames = 0;
            s_fin.sum_period = s_fin.sum_cap = s_fin.sum_lm = s_fin.sum_iq = s_fin.sum_wait = s_fin.sum_backend = s_fin.sum_gaze = s_fin.sum_engine = 0.0;
            s_fin.sum_stream = s_fin.sum_log = s_fin.sum_json = s_fin.sum_clips = s_fin.sum_bhv = 0.0;
            behavior_reset();
            s_fin.n_period = s_fin.n_backend = 0;
            ESP_LOGI(TAG, "engine reset: %s", f->is_hil ? "a dataset replay starts (engine on the dataset's clock)" : "the replay ended (camera, wall clock)");
        }
        /* image quality of the face region (camera-only quality gate: the engine's context), and the whole frame's
         * mean luma at step 8 on every frame (the no-face rule's too-dark / too-bright test): the same call without a
         * face; with one, a second pass over the whole frame for its mean only (iq_luma_mean_rgb565: the stats call's
         * samples and integer sum, without the Laplacian's neighbour reads) */
        {
            int x0 = 0, y0 = 0, x1 = APP_FRAME_W - 1, y1 = APP_FRAME_H - 1;
            if (f->res.face) face_box(f->res.landmarks, &x0, &y0, &x1, &y1);
            iq_luma_stats_rgb565((const uint16_t *)f->fb->buf, APP_FRAME_W, APP_FRAME_H, x0, y0, x1, y1, f->res.face ? 2 : 8, &f->luma, &f->sharp);
            f->scene_luma = f->luma;
            if (f->res.face)
                iq_luma_mean_rgb565((const uint16_t *)f->fb->buf, APP_FRAME_W, APP_FRAME_H, 0, 0, APP_FRAME_W - 1, APP_FRAME_H - 1, 8,
                                    &f->scene_luma);
        }
        f->post_ms = (float)(esp_timer_get_time() - t0) * 1e-3f;
        /* the phone-at-ear model when due (~1.25 Hz, with a face): this frame's engine input */
        const int64_t t_bhv = esp_timer_get_time();
        f->phone_handheld = behavior_frame(f->fb, &f->res, f->t, &f->bhv);
        s_fin.sum_bhv += (double)(esp_timer_get_time() - t_bhv) * 1e-3;
        finish_frame(f, &s_fin);
        const int64_t t_clip = esp_timer_get_time();
        if (s_settings.device.clips && !f->is_hil) clips_push_frame(f->fb, f->t);   /* 1 frame/s by default: a 2x2 average into the encoder's staging */
        s_fin.sum_clips += (double)(esp_timer_get_time() - t_clip) * 1e-3;
        camera_xiao_release(f->cam);
        f->cam = nullptr;
        s_fin.sum_backend += (double)(esp_timer_get_time() - t0) * 1e-3;
        s_fin.n_backend++;
        s_finished++;
        xSemaphoreGive(s_free_slots);
        xSemaphoreGive(s_backend_done);
    }
}

/* The pipeline task: wait until the back end has finished every frame handed to it. */
static void backend_wait_idle(void)
{
    while (s_finished != s_submitted) xSemaphoreTake(s_backend_done, pdMS_TO_TICKS(50));
}

/* The pipeline task: hand frame f (its slot taken with take_slot) to the back end. */
static void backend_submit(frame_t *f)
{
    s_submitted++;
    xQueueSend(s_backend_q, &f, portMAX_DELAY);   /* never blocks: the slots bound the queue */
}

/* ---------------------------------------------------------------- the pipeline (core 1) */
/* FRAME_SLOTS frames in rotation: the pipeline task fills one while the back end works through the
 * others (PSRAM: the landmarks are 5.7 KB each and internal RAM is short) */
static frame_t *s_frames = nullptr;
static bool s_hil_was_active = false;   /* HIL: the previous frame was a replay frame */

static void pipeline_task(void *arg)
{
    (void)arg;
    frame_t *const frames = s_frames;
    const app_device_t *dev = &s_settings.device;
    uint32_t frame_index = 0;
    uint32_t gaze_phase = 0;   /* frames since the last engine reset: device.gaze_every_n counts these (as the HIL twin does) */
    int slot = 0;
    int64_t last_grab = 0;
    int cam_fails = 0;
    stream_mode_t prev_stream = STREAM_OFF;
    ESP_LOGI(TAG, "pipeline running: camera -> face model -> eye model (core %d) | gaze network -> engine -> buzzer / LED / logs "
                  "(core %d, on each frame while core %d runs the next)", xPortGetCoreID(), APP_BACKEND_CORE, xPortGetCoreID());

    for (;;) {
        /* a free frame slot (the back end has finished the frame that used it last) */
        status_log_stage("waiting for the back end (core 0: gaze, engine, outputs)");
        const int64_t t_slot = esp_timer_get_time();
        xSemaphoreTake(s_free_slots, portMAX_DELAY);
        const float slot_wait_ms = (float)(esp_timer_get_time() - t_slot) * 1e-3f;
        /* the newest complete camera frame (the camera captures continuously; camera_xiao.h): this
         * task holds it for the landmarks, the back end until it has finished it */
        status_log_stage("camera: waiting for a new frame");
        const int64_t t_grab = esp_timer_get_time();
        camera_fb_t *cam = camera_xiao_grab();
        int64_t t_got = esp_timer_get_time();
        if (!cam) {
            xSemaphoreGive(s_free_slots);
            if (++cam_fails == APP_CAMERA_FAIL_ALARM) {
                ESP_LOGE(TAG, "camera: %d captures in a row failed - reseat the Sense camera board / its ribbon cable; retrying", cam_fails);
                alerts_set_led(LED_ERROR);
                s_fin.prev_led = LED_ERROR;
                ble_state_paused(BLE_STATE_CAMERA_ERROR);
                ble_gatt_view_device(0, stream_mode() != STREAM_OFF);   /* no camera: no aiming picture */
            }
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        if (cam_fails >= APP_CAMERA_FAIL_ALARM) ESP_LOGI(TAG, "camera: frames arriving again after %d failed captures", cam_fails);
        else if (frame_index == 0) ESP_LOGI(TAG, "camera: first frame %ux%u received", (unsigned)cam->width, (unsigned)cam->height);
        cam_fails = 0;
        frame_t *f = &frames[slot];   /* the slot just taken: frames are finished in order */
        /* HIL: while a dataset replay runs, its next frame is copied into this camera buffer (no extra
         * PSRAM: the slot owns the buffer until the back end has finished it); none within 100 ms:
         * the buffer and the slot go back and the loop serves again (the PC may pause) */
        const bool hil = hil_active();
        if (hil) {
            status_log_stage("waiting for a replay frame (USB)");
            if (hil_take_frame(cam, &f->hil, 100) != 0) {
                camera_xiao_release(cam);
                xSemaphoreGive(s_free_slots);
                continue;
            }
            t_got = esp_timer_get_time();
        } else {
            camcheck_frame(cam);   /* test equipment, idle unless "camcheck N" */
        }
        f->is_hil = hil ? 1 : 0;
        /* HIL: tracking and engine restart on a replay's first frame and on the first camera frame after one */
        f->reset_engine = hil ? f->hil.first : (s_hil_was_active ? 1 : 0);
        if (f->reset_engine) {
            s_pipeline_reset_req = true;   /* -> pipeline_reset() before this frame's landmarks */
            gaze_phase = 0;
        }
        s_hil_was_active = hil;
        slot = (slot + 1) % FRAME_SLOTS;
        f->cam = cam;
        f->fb = cam;
        if (!hil && serial_io_replay()) {   /* "replay on" only for camera frames */
            if (camera_fb_t *rf = replay_frame()) {
                rf->timestamp = cam->timestamp;
                f->fb = rf;
            }
        }
        f->index = frame_index;
        f->t = hil ? f->hil.t : (double)t_got * 1e-6;   /* HIL: the engine runs on the dataset's clock */
        f->t_cap = (int64_t)cam->timestamp.tv_sec * 1000000 + cam->timestamp.tv_usec;   /* the frame's capture start (HIL: its hand-over) */
        f->cap_ms = (float)(t_got - t_grab) * 1e-3f;
        f->want_gaze = 0;
        f->wait_ms = slot_wait_ms;
        f->period_ms = last_grab ? (float)(t_slot - last_grab) * 1e-3f : 0.0f;
        last_grab = t_slot;

        if (s_pipeline_reset_req) {   /* "reset" (a new trip) on the console */
            s_pipeline_reset_req = false;
            pipeline_reset();
        }

        /* a hot cabin: pause inference until the chip cools (spec "Power from the 12 V socket") */
        if (power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c)) {
            camera_xiao_release(cam);
            xSemaphoreGive(s_free_slots);
            backend_wait_idle();
            app_sound_off();
            ble_state_paused(BLE_STATE_PAUSED);
            ble_gatt_view_device(0, stream_mode() != STREAM_OFF);   /* paused: no aiming picture */
            alerts_set_led(LED_OVERHEAT);
            s_fin.prev_led = LED_OVERHEAT;
            status_log_frame_done(frame_index++);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        /* the PC viewer's camera preview (stream.h): monitoring pauses, the bare camera goes out */
        const stream_mode_t sm = stream_mode();
        f->stream = sm;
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
            backend_wait_idle();
            app_sound_off();
            ble_state_paused(BLE_STATE_PAUSED);
            ble_gatt_view_device(0, 1);   /* the USB viewer has the camera */
            stream_offer(cam, nullptr);   /* copies the frame */
            camera_xiao_release(cam);
            xSemaphoreGive(s_free_slots);
            status_log_frame_done(frame_index++);
            vTaskDelay(1);
            continue;
        }

        /* stage 1 (core 1): landmarks */
        if (pipeline_process(f->fb, f->t, &f->res) != 0) {
            camera_xiao_release(cam);
            xSemaphoreGive(s_free_slots);
            ESP_LOGE(TAG, "pipeline error on frame %" PRIu32, frame_index++);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        /* stage 2 on core 0 (once it has finished the previous frame), while this task takes the
         * next frame's landmarks */
        f->want_gaze = f->res.face && ((dev->gaze_every_n <= 1) || (gaze_phase % (uint32_t)dev->gaze_every_n == 0));
        gaze_phase++;
        backend_submit(f);
        status_log_frame_done(frame_index++);

        if (s_bench_pending) {
            /* the bench times the models on its own frames */
            backend_wait_idle();
            s_bench_pending = false;
            app_sound_off();
            ble_state_paused(BLE_STATE_PAUSED);
            ble_gatt_view_device(0, stream_mode() != STREAM_OFF);   /* the bench has the camera */
            status_log_stage("bench");
            run_bench();
            pipeline_reset();
        }
    }
}

/* ---------------------------------------------------------------- boot */
#ifdef DASHPAL_SOUND_CYCLE
#include "buzzer_pattern.h"
#include "buzzer_tones.h"
/* Bench debug build (DASHPAL_SOUND_CYCLE): every sound_t in turn, forever.  Continuous sounds run long
 * enough to reach their last escalation level; one-shots play one pass.  Never returns. */
[[noreturn]] static void sound_cycle_forever(void)
{
    static const char *const names[SOUND_COUNT] = {
        "NONE", "CHIME", "WARNING", "CRITICAL", "SYSTEM", "BOOT", "TAG_ACK", "TEST", "DISTRACTION", "DROWSY",
        "DROWSY_CRITICAL", "NO_FACE", "UNSAFE", "DISTRACTION_ONCE", "DROWSY_ONCE", "NO_FACE_ONCE", "UNSAFE_ONCE",
        "READY", "TEST_TYPES", "IDENTIFY", "PAIRED", "VIEW"};
    alerts_set_muted(false);
    alerts_set_cont_gate(false);
    const bool tones = strcmp(alerts_buzzer_drive(), "tones") == 0;
    ESP_LOGW(TAG, "SOUND CYCLE debug firmware: buzzer pin %d, drive %s", alerts_buzzer_gpio(), alerts_buzzer_drive());
    for (uint32_t round = 1;; ++round) {
        for (int i = 1; i < SOUND_COUNT; ++i) {
            const sound_t s = (sound_t)i;
            const uint32_t pass = tones ? buzzer_tone_ms(s) : buzzer_pattern_ms(s);
            alerts_set_led(LED_MONITORING);
            if (alerts_sound_is_continuous(s)) {
                uint32_t hold = 2 * pass;
                const uint32_t esc = tones ? buzzer_tone_levels(s) * buzzer_tone_level_ms(s)
                                           : (alerts_sound_is_critical(s) ? 4 * BUZZER_CRITICAL_STEP_MS : 0);
                if (esc + pass > hold) hold = esc + pass;
                if (hold < 4000) hold = 4000;
                ESP_LOGW(TAG, "round %" PRIu32 " sound %d/%d %s (continuous, %" PRIu32 " ms)", round, i, SOUND_COUNT - 1,
                         names[i], hold);
                alerts_set_continuous(s);
                vTaskDelay(pdMS_TO_TICKS(hold));
                alerts_set_continuous(SOUND_NONE);
            } else {
                ESP_LOGW(TAG, "round %" PRIu32 " sound %d/%d %s (one pass, %" PRIu32 " ms)", round, i, SOUND_COUNT - 1,
                         names[i], pass);
                alerts_play_system(s);
                vTaskDelay(pdMS_TO_TICKS(pass + 50));
            }
            alerts_set_led(LED_SLEEP);
            vTaskDelay(pdMS_TO_TICKS(1500));   /* a gap between sounds */
        }
        vTaskDelay(pdMS_TO_TICKS(3000));       /* a longer gap between rounds */
    }
}
#endif

#define BOOT_STEPS 10

extern "C" void app_main(void)
{
    /* the boot id first, while nothing uses the RF or the ADC: the hardware RNG on the SAR ADC's noise */
    bootloader_random_enable();
    while (!s_boot_id || s_boot_id == 1) esp_fill_random(&s_boot_id, sizeof s_boot_id);
    bootloader_random_disable();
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
    {   /* NVS: the paired phones (dp_pair) and the radio's calibration (a merged-image flash erases it) */
        esp_err_t e = nvs_flash_init();
        if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
            ESP_LOGW(TAG, "NVS: %s - erasing it (the paired phones are forgotten)", esp_err_to_name(e));
            if (nvs_flash_erase() == ESP_OK) e = nvs_flash_init();
        }
        if (e != ESP_OK) ESP_LOGE(TAG, "NVS unavailable (%s): paired phones will not survive a reboot", esp_err_to_name(e));
    }
    aim_flag_load();
    if (storage_init(nullptr) != 0) ESP_LOGW(TAG, "no flash storage: default settings, no trip logs or clips (monitoring still runs)");
    app_settings_defaults(&s_settings);
    app_settings_load(&s_settings);
    storage_reserve_trip_space();   /* after the settings: its deletions may keep the flash writer busy for a few seconds */
    const app_device_t *dev = &s_settings.device;
    s_muted = s_settings.engine.alerts.shadow_mode != 0.0;

    status_log_boot_step(3, BOOT_STEPS, "buzzer, LED and BOOT button");
    alerts_set_muted(s_muted);   /* before the task starts: a shadow-mode boot never beeps */
    alerts_set_typed(dev->alert_sounds != 0);
    alert_sounds_init(&s_alert_sounds, dev->alert_sounds, s_settings.engine.alerts.calib_done_beep != 0.0);
    if (alerts_init(dev->buzzer_gpio, dev->buzzer_active_low != 0, dev->buzzer_type) != 0) ESP_LOGW(TAG, "alerts unavailable");
    alerts_set_led(LED_BOOT);
#ifdef DASHPAL_SOUND_CYCLE
    sound_cycle_forever();
#endif
    if (s_muted) ESP_LOGI(TAG, "shadow_mode is on: alerts are logged, the buzzer stays silent");
    ble_live_init(&s_live);

    status_log_boot_step(4, BOOT_STEPS, "event clip recorder");
    if (dev->clips) {
        clips_init(0, (float)dev->clip_pre_s, (float)dev->clip_post_s);
        clips_set_quality(dev->clip_quality);
        clips_set_max_fps((float)dev->clip_fps);
    } else {
        ESP_LOGI(TAG, "clips off (device.clips)");
    }

    log_heap("before models");
    status_log_boot_step(5, BOOT_STEPS, "models partition");
    if (models_store_init() != 0) status_log_halt("models partition missing or damaged - flash the merged release image");
    load_replay_frame();
    /* internal RAM in order of need: the camera's 30 KB DMA ring (it must be internal), then the
     * per-frame models' arenas (tflm_models.cc: internal when they leave APP_INTERNAL_RESERVE_BYTES),
     * then the gaze network's workspace (internal if it still fits, else PSRAM) */
    status_log_boot_step(6, BOOT_STEPS, "camera");
    if (camera_xiao_init() != 0) status_log_halt("camera init failed - reseat the Sense camera board and its ribbon cable");
    log_heap("after camera");
    status_log_boot_step(7, BOOT_STEPS, "face detector, face and eye models (TFLM)");
    /* with Bluetooth on, the arenas leave its internal RAM free too: the same placement whether or not it
     * then starts (app_config.h APP_BLE_INTERNAL_BUDGET) */
    tflm_models_set_internal_reserve(APP_INTERNAL_RESERVE_BYTES + (dev->ble ? APP_BLE_INTERNAL_BUDGET : 0));
    if (tflm_models_init() != 0) status_log_halt("the face detector / face / eye models failed to load (see the lines above)");
    log_heap("after TFLM");
    status_log_boot_step(8, BOOT_STEPS, "gaze network");
    if (gaze_worker_init() != 0) status_log_halt("the gaze network failed to load (see the lines above)");
    behavior_init(dev->behavior, dev->behavior_margin_q);   /* optional: the phone-at-ear model */

    status_log_boot_step(9, BOOT_STEPS, "driver-monitoring engine");
    s_core = static_cast<dms_core_t *>(heap_caps_malloc(dms_core_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_fe = static_cast<dms_frontend_t *>(heap_caps_malloc(dms_frontend_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_core || !s_fe) status_log_halt("out of PSRAM for the engine");
    /* the front end runs without a network: the back end passes it the compact gaze network's output */
    if (dms_core_init(s_core, &s_settings.engine) != 0 || dms_frontend_init(s_fe, nullptr, &s_settings.engine, gaze_worker_training_mean()) != 0)
        status_log_halt("engine init failed (config.json values?  'defaults' then 'reboot' restores the defaults)");
    /* every power-up calibrates afresh: the engine holds one calibration (this driver's, in RAM),
     * keeps adapting it while driving, and nothing is stored between trips */
    ESP_LOGI(TAG, "engine: %u bytes, front end %u bytes (PSRAM)", (unsigned)dms_core_sizeof(), (unsigned)dms_frontend_sizeof());

    status_log_boot_step(10, BOOT_STEPS, "frame pipeline and trip log");
    s_frames = static_cast<frame_t *>(heap_caps_calloc(FRAME_SLOTS, sizeof(frame_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_frames) status_log_halt("out of PSRAM for the pipeline's frame slots");
    pipeline_init();
    pipeline_set_redetect_every(dev->redetect_every_n);
    /* driver-first re-acquisition: the engine's other-face numbers (before the pipeline task starts) */
    pipeline_set_face_rule(s_settings.engine.quality.other_face_box, s_settings.engine.quality.other_face_iod_ratio,
                           s_settings.engine.quality.other_face_accept_s);
    log_heap("after init");

    char boot[512];
    snprintf(boot, sizeof boot,
             "{\"firmware\":\"%s\",\"reset\":\"%s\",\"wake\":\"%s\",\"brownout\":%s,\"config_keys\":%d,\"config_rejected\":%d,"
             "\"frame\":[%d,%d],\"focal_scale\":%.3f,\"gaze_every_n\":%d,\"ble\":%d,\"boot_id\":\"%08x\"}\n",
             FIRMWARE_VERSION, power_reset_reason_str(), power_wakeup_cause_str(), power_was_brownout() ? "true" : "false",
             s_settings.keys_applied, s_settings.keys_rejected, APP_FRAME_W, APP_FRAME_H,
             s_settings.engine.front_end.focal_scale, dev->gaze_every_n, dev->ble, (unsigned)s_boot_id);
    trip_log_open(dev->log_features, s_settings.engine.log.feature_rate_hz, boot);
    status_log_boot_done();
    ESP_LOGI(TAG, "a status line follows the first frame, then one every %d s", APP_STATUS_LOG_S);
    serial_io_print_ready(storage_mounted() ? 1 : 0, storage_trip_index());
    alerts_play_once(SOUND_BOOT);
    s_fin.prev_quality = -1;
    s_fin.prev_cal = -1;
    s_fin.prev_sound = DMS_SOUND_NONE;
    s_fin.prev_led = LED_BOOT;
    s_fin.status_t = -1e9;
    /* the Bluetooth link's state before the back end starts (it routes every sound through it); the radio
     * itself comes up at the end of the boot */
    if (dev->ble) {
        const ble_gatt_config_t bc = {s_boot_id, (uint32_t)dev->ble_ack_ms, dev->alert_sounds};
        if (ble_gatt_prepare(&bc) == 0) {
            ble_gatt_set_muted(s_muted);
            alerts_set_pair_hook(ble_gatt_open_window);   /* 5 presses of the BOOT button */
            alerts_set_wipe_hook(ble_gatt_wipe_and_open); /* 10 presses: forget every phone, then the window */
        }
    } else {
        ESP_LOGI(TAG, "Bluetooth off (device.ble 0): alerts on the buzzer only");
    }
    s_backend_q = xQueueCreate(APP_BACKEND_QUEUE, sizeof(frame_t *));
    s_free_slots = xSemaphoreCreateCounting(FRAME_SLOTS, FRAME_SLOTS);
    s_backend_done = xSemaphoreCreateBinary();
    if (!s_backend_q || !s_free_slots || !s_backend_done) status_log_halt("out of internal RAM for the back end");
    /* the radio before the frame tasks: then the models' arenas left in PSRAM for its sake (the boot
     * kept APP_BLE_INTERNAL_BUDGET free) move to internal RAM if what Bluetooth really took leaves room,
     * while no task runs a model yet */
    if (dev->ble && ble_gatt_prepared()) {   /* only with enough internal RAM; any failure leaves the buzzer in charge */
        log_heap("before Bluetooth");
        if (ble_gatt_start(APP_BLE_INTERNAL_BUDGET, APP_BLE_INTERNAL_FLOOR) == 0) {
            log_heap("after Bluetooth");
            ble_state_paused(BLE_STATE_BOOTING);   /* booting, with the kept re-aim flag, until the first frame */
        }
    }
    if (tflm_models_promote(APP_INTERNAL_RESERVE_BYTES) > 0) log_heap("after moving model arenas to internal RAM");
    /* static stacks (.bss, internal RAM): reserved at link time, so the models' arenas placed
     * before can never leave too little for them (the boot used to halt here) */
    static StackType_t backend_stack[APP_BACKEND_STACK / sizeof(StackType_t)], pipeline_stack[APP_PIPELINE_STACK / sizeof(StackType_t)];
    static StaticTask_t backend_tcb, pipeline_tcb;
    s_backend_task = xTaskCreateStaticPinnedToCore(backend_task, "backend", APP_BACKEND_STACK, nullptr, APP_BACKEND_PRIORITY, backend_stack,
                                                   &backend_tcb, APP_BACKEND_CORE);
    s_pipeline_task = xTaskCreateStaticPinnedToCore(pipeline_task, "pipeline", APP_PIPELINE_STACK, nullptr, APP_PIPELINE_PRIORITY, pipeline_stack,
                                                    &pipeline_tcb, APP_PIPELINE_CORE);
    if (!s_backend_task || !s_pipeline_task) status_log_halt("pipeline / back-end task creation failed");
    stream_boot_done();
    /* the status line's "lowest" internal RAM counts from here: the boot's transients are over */
    heap_caps_monitor_local_minimum_free_size_start();
}
