/* Driver monitoring dashcam firmware for the Seeed XIAO ESP32S3 Sense.
 *
 * core 1: camera (OV3660 / OV2640, VGA) -> compact int8 face model + compact int8 eye model (TFLM /
 * ESP-NN, pipeline.cc; BlazeFace only to acquire a face) -> 478 landmarks;
 * core 0, the back end, on that frame while core 1 runs the next one: compact gaze network
 * (gaze_worker.c) -> dms_frontend
 * (landmark head pose, eyes, mouth, face signature) -> dms_core (road-centre calibration, zones,
 * distraction D1-D4, drowsiness F1-F4, fatigue score, alert tiers) -> KY-012 buzzer + on-board LED /
 * logs and event clips on the on-board flash (no microSD card) / USB-serial JSON and file /
 * settings commands.  The USB console also carries the human-readable progress log: numbered boot
 * steps, state changes, a status line every APP_STATUS_LOG_S and stall reports (status_log.h; "log"
 * replays it).  Board setup and wiring: ../README.md. */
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
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "gaze_worker.h"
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
#define FIRMWARE_VERSION "dms-core 3.0 (compact int8 face + eye models, compact gaze network on core 0, ~5 fps; camera + KY-012 buzzer, on-board flash, USB camera viewer)"

static app_settings_t s_settings;
static dms_core_t *s_core = nullptr;
static dms_frontend_t *s_fe = nullptr;
static bool s_muted = false;
/* set by the back end's command handler, applied by the pipeline task before its next frame */
static volatile bool s_pipeline_reset_req = false;

static void log_heap(const char *when)
{
    ESP_LOGI(TAG, "[%s] free internal %u (largest %u), free PSRAM %u", when,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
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
    s_pipeline_reset_req = true;
}

/* ---------------------------------------------------------------- "bench" */
static volatile bool s_bench_pending = false;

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
    mp_crop_rotated_rect(&img, &pad, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, NULL, tflm_detector_input());
    int64_t t1 = esp_timer_get_time();
    /* a face-sized ROI at the centre (the size a driver at the mount gives) and an eye-sized one */
    mp_rect_t fr = {img.width * 0.5f, img.height * 0.5f, 270.0f, 270.0f, 0.1f, 0};
    mp_crop_compact(&img, &fr, tflm_face_size(), tflm_face_size(), tflm_face_s2d(), tflm_face_input());
    int64_t t2 = esp_timer_get_time();
    mp_rect_t er = {img.width * 0.45f, img.height * 0.45f, 70.0f, 35.0f, 0.1f, 1};
    mp_crop_compact(&img, &er, MP_EYE_W, MP_EYE_H, tflm_eye_s2d(), tflm_eye_input());
    int64_t t3 = esp_timer_get_time();
    printf("{\"bench\":\"crop\",\"detector_ms\":%.2f,\"face_ms\":%.2f,\"eye_ms\":%.2f}\n", (t1 - t0) * 1e-3, (t2 - t1) * 1e-3, (t3 - t2) * 1e-3);
    esp_camera_fb_return(fb);
    fflush(stdout);
    tflm_bench();
    printf("{\"bench\":\"gaze\",\"ms\":%.1f,\"core\":%d}\n", gaze_worker_bench(), xPortGetCoreID());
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
        case CMD_MUTE: s_muted = true; alerts_set_muted(true); ESP_LOGI(TAG, "muted: alerts computed and logged, buzzer silent"); printf("{\"ok\":\"muted (shadow mode)\"}\n"); break;
        case CMD_UNMUTE: s_muted = false; alerts_set_muted(false); ESP_LOGI(TAG, "unmuted: the buzzer sounds alerts"); printf("{\"ok\":\"unmuted\"}\n"); break;
        case CMD_SUMMARY: { static dms_summary_t s; dms_core_summary(s_core, &s); serial_io_print_summary(&s); break; }
        case CMD_SLEEP: end_trip_and_sleep(t); break;
        case CMD_BENCH: s_bench_pending = true; break;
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

/* A captured frame on its way through the two stages: landmarks (core 1, the pipeline task) and the
 * back end (core 0: gaze, front end, engine, outputs) while core 1 runs the next frame. */
typedef struct {
    camera_fb_t *fb;        /* the image the pipeline processes: &img, or the replay frame */
    camera_fb_t img;        /* this frame's copy of the camera image (its own PSRAM buffer) */
    uint32_t index;
    double t;
    int64_t t_cap;
    float cap_ms;
    stream_mode_t stream;
    pipeline_result_t res;
    float luma, sharp;
    int want_gaze;          /* a face, and gaze_every_n selects this frame */
    float post_ms;          /* image-quality statistics (core 1, after the landmarks) */
    float wait_ms;          /* core 1 waiting for the back end to finish the previous frame */
    float period_ms;        /* from the previous frame's capture to this one's */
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
                  "(core 1) | gaze %s ms (core 0) | engine %.1f ms",
             (double)esp_timer_get_time() * 1e-6, frames, window_s > 0 ? frames / window_s : 0.0, window_s, f->cap_ms,
             r->ran_detector ? "DETECTOR + " : "", r->times.crop_ms, r->times.face_ms, r->times.eye_ms, gaze_ms_txt, core_ms);
    if (st->n_period && st->n_backend) {   /* the window's averages: where each core's frame time goes */
        const double np = st->n_period, nb = st->n_backend;
        const double period = st->sum_period / np, cap = st->sum_cap / np, lm = st->sum_lm / np, iq = st->sum_iq / np, wait = st->sum_wait / np;
        ESP_LOGI(TAG, "        window averages: frame period %.1f ms (core 1) = camera wait %.1f + landmarks %.1f + image quality %.1f + "
                      "waiting for core 0 %.1f + other %.1f | core 0 back end %.1f ms per frame = gaze %.1f + engine %.1f + outputs %.1f",
                 period, cap, lm, iq, wait, period - cap - lm - iq - wait, st->sum_backend / nb, st->sum_gaze / nb, st->sum_engine / nb,
                 (st->sum_backend - st->sum_gaze - st->sum_engine) / nb);
    }
    if (r->ran_detector) ESP_LOGI(TAG, "        face detector %.0f ms (only to find a face; tracking needs none)", r->times.detect_ms);
    ESP_LOGI(TAG, "        face %s%s (presence %.2f) | %s | %s, zone %s | calibration %s %.0f%% | sound %s%s | LED %s | %.1f C | "
                  "free RAM %u KB internal (lowest %u), %u KB PSRAM, stack free %u B pipeline / %u B back end",
             r->face ? "yes" : "no", r->face ? (r->tracked ? ", tracked" : ", detected") : "", r->presence, quality_txt(o->quality), gaze,
             zone, CAL_TXT[o->calib_status & 3], o->calib_progress * 100.0, SOUND_TXT[o->sound & 3], s_muted ? " (muted)" : "",
             LED_TXT[led], power_temperature_c(), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024), (unsigned)uxTaskGetStackHighWaterMark(s_pipeline_task),
             (unsigned)uxTaskGetStackHighWaterMark(s_backend_task));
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

/* Frame f's second stage (the back end, core 0): its gaze, the front end and the engine, the
 * buzzer / LED, the viewer stream, logs and events.  The frame buffer is returned by the caller. */
static void finish_frame(frame_t *f, finish_state_t *st)
{
    static dms_input_t in, ctx;
    static dms_output_t out;
    const app_device_t *dev = &s_settings.device;
    const dms_config_t *cfg = dms_core_config(s_core);
    const pipeline_result_t *r = &f->res;
    const double t = f->t;

    float gaze[3], gaze_ms = 0.0f;
    int gaze_ran = 0;
    if (f->want_gaze) {
        float med[4];
        dms_frontend_stat_median(s_fe, med);
        gaze_ran = gaze_worker_compute(r->landmarks, APP_FRAME_W, APP_FRAME_H, (float)s_settings.engine.front_end.focal_scale, med, gaze,
                                       &gaze_ms);
        if (!gaze_ran) ESP_LOGW(TAG, "gaze network failed on frame %" PRIu32, f->index);
    }

    /* No vehicle sensors: preserve unknowns in the log and use the core's existing
     * no-sensor policy (default 3-s budget). Never infer vehicle motion from a face. */
    memset(&ctx, 0, sizeof ctx);
    ctx.speed_kmh = NAN;
    ctx.yaw_rate_dps = NAN;
    ctx.local_min = NAN;
    ctx.brightness = r->face ? (double)f->luma : NAN;
    ctx.sharpness = r->face ? (double)f->sharp : NAN;

    int64_t t1 = esp_timer_get_time();
    dms_frontend_process(s_fe, t, r->face ? r->landmarks : nullptr, APP_FRAME_W, APP_FRAME_H, r->presence, 0, gaze_ran ? gaze : nullptr,
                         &ctx, &in);
    dms_core_step(s_core, &in, &out);
    int64_t t2 = esp_timer_get_time();
    dms_frontend_set_openness(s_fe, out.openness);

    /* KY-012 buzzer + LED: the warning / critical rhythm while the engine requests it, one beep per advisory */
    alerts_set_continuous(out.sound == DMS_SOUND_CRITICAL ? SOUND_CRITICAL : out.sound == DMS_SOUND_WARNING ? SOUND_WARNING : SOUND_NONE);
    if (out.chime) alerts_play_once(SOUND_CHIME);
    led_mode_t led = led_for(&out, false);
    alerts_set_led(led);

    /* the PC viewer's stream: this frame and what the pipeline saw in it (skipped while the
     * previous frame is still going out) */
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
        ov.sound = SOUND_TXT[out.sound & 3];
        ov.calib_progress = out.calib_progress;
        ov.fps = out.fps;
        ov.frame_ms = (double)(esp_timer_get_time() - f->t_cap) * 1e-3;
        stream_offer(f->fb, &ov);
    }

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
        if (out.sound == DMS_SOUND_NONE) ESP_LOGI(TAG, "buzzer: %s alert stopped", SOUND_TXT[st->prev_sound & 3]);
        else ESP_LOGW(TAG, "buzzer: %s alert sounding%s", SOUND_TXT[out.sound & 3], s_muted ? " (muted: silent)" : "");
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
        trip_log_event(e, -1.0);
        if (e->clip && dev->clips) clips_request(DMS_EVENT_NAMES[e->type], e->t);
        if (e->type == DMS_EV_CALIBRATED) alerts_play_once(SOUND_SYSTEM);
    }
    trip_log_frame(&in);
    if (dev->serial_frames) {
        serial_frame_extra_t x = {f->cap_ms, r->times.detect_ms, r->times.crop_ms, r->times.face_ms, r->times.eye_ms,
                                  gaze_ran ? gaze_ms : 0.0f, (float)(t2 - t1) * 1e-3f, gaze_ran, r->tracked, r->presence, power_temperature_c()};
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
    if (t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); st->last_summary_t = t; }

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
        st->n_period = st->n_backend = 0;
    }
}

/* ---------------------------------------------------------------- the back end (core 0) */
static SemaphoreHandle_t s_backend_idle = nullptr;   /* given while no frame is in the back end */
static frame_t *volatile s_handoff = nullptr;         /* the frame in the back end */

/* Serves the console commands (at least every APP_BACKEND_POLL_MS) and finishes each frame the
 * pipeline task hands over. */
static void backend_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(APP_BACKEND_POLL_MS));
        frame_t *f = s_handoff;
        handle_commands(f ? f->t : (double)esp_timer_get_time() * 1e-6);
        if (!f) continue;
        int64_t t0 = esp_timer_get_time();
        finish_frame(f, &s_fin);
        if (s_settings.device.clips) clips_push_frame(f->fb, f->t);   /* 1 frame/s by default: a 2x2 average into the encoder's staging */
        s_fin.sum_backend += (double)(esp_timer_get_time() - t0) * 1e-3;
        s_fin.n_backend++;
        s_handoff = nullptr;
        xSemaphoreGive(s_backend_idle);
    }
}

/* The pipeline task: wait until the back end has finished its frame. */
static void backend_wait_idle(void)
{
    xSemaphoreTake(s_backend_idle, portMAX_DELAY);
    xSemaphoreGive(s_backend_idle);
}

/* The pipeline task: hand frame f to the back end once it has finished the previous one. */
static void backend_submit(frame_t *f)
{
    int64_t t0 = esp_timer_get_time();
    xSemaphoreTake(s_backend_idle, portMAX_DELAY);
    f->wait_ms += (float)(esp_timer_get_time() - t0) * 1e-3f;
    s_handoff = f;
    xTaskNotifyGive(s_backend_task);
}

/* ---------------------------------------------------------------- the pipeline (core 1) */
static frame_t s_frames[2];   /* alternate: the back end finishes one while the pipeline task fills the other */

static void pipeline_task(void *arg)
{
    (void)arg;
    frame_t *const frames = s_frames;
    const app_device_t *dev = &s_settings.device;
    uint32_t frame_index = 0;
    int slot = 0;
    int64_t last_cap = 0;
    int cam_fails = 0;
    stream_mode_t prev_stream = STREAM_OFF;
    frame_t *pending = nullptr;        /* landmarks done: to the back end once the next frame is captured */
    ESP_LOGI(TAG, "pipeline running: camera -> face model -> eye model (core %d) | gaze network -> engine -> buzzer / LED / logs "
                  "(core %d, on each frame while core %d runs the next)", xPortGetCoreID(), APP_BACKEND_CORE, xPortGetCoreID());

    for (;;) {
        /* the frame used is captured while neither core runs a model (app_config.h
         * APP_CAM_FB_COUNT): the back end finishes its frame, the camera captures the next one into
         * this slot (the pending frame is in the other), and only then the pending frame goes to the
         * back end */
        status_log_stage("waiting for the back end (core 0: gaze, engine, outputs)");
        const int64_t t_wait = esp_timer_get_time();
        backend_wait_idle();
        const float wait_ms = (float)(esp_timer_get_time() - t_wait) * 1e-3f;
        status_log_stage("camera capture");
        int64_t t_cap = esp_timer_get_time();
        camera_quiet_lock();   /* no flash write or JPEG encode while the DMA runs (camera_xiao.h) */
        const int captured = camera_xiao_capture_into(&frames[slot].img, esp_timer_get_time());
        camera_quiet_unlock();
        if (pending) {
            pending->wait_ms = wait_ms;
            backend_submit(pending);
            pending = nullptr;
        }
        if (captured != 0) {
            backend_wait_idle();
            if (++cam_fails == APP_CAMERA_FAIL_ALARM) {
                ESP_LOGE(TAG, "camera: %d captures in a row failed - reseat the Sense camera board / its ribbon cable; retrying", cam_fails);
                alerts_set_led(LED_ERROR);
                s_fin.prev_led = LED_ERROR;
            }
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        if (cam_fails >= APP_CAMERA_FAIL_ALARM) ESP_LOGI(TAG, "camera: frames arriving again after %d failed captures", cam_fails);
        else if (frame_index == 0) ESP_LOGI(TAG, "camera: first frame %ux%u received", (unsigned)frames[slot].img.width, (unsigned)frames[slot].img.height);
        cam_fails = 0;
        frame_t *f = &frames[slot];
        slot ^= 1;
        f->fb = &f->img;
        if (serial_io_replay()) {
            if (camera_fb_t *rf = replay_frame()) {
                rf->timestamp = f->img.timestamp;
                f->fb = rf;
            }
        }
        f->index = frame_index;
        f->t = (double)esp_timer_get_time() * 1e-6;
        f->t_cap = t_cap;
        f->cap_ms = (float)(esp_timer_get_time() - t_cap) * 1e-3f;
        f->want_gaze = 0;
        f->period_ms = last_cap ? (float)(t_cap - last_cap) * 1e-3f : 0.0f;
        last_cap = t_cap;

        if (s_pipeline_reset_req) {   /* "reset" (a new trip) on the console */
            s_pipeline_reset_req = false;
            pipeline_reset();
        }

        /* a hot cabin: pause inference until the chip cools (spec "Power from the 12 V socket") */
        if (power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c)) {
            backend_wait_idle();
            alerts_set_continuous(SOUND_NONE);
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
            alerts_set_continuous(SOUND_NONE);
            stream_offer(&f->img, nullptr);
            status_log_frame_done(frame_index++);
            vTaskDelay(1);
            continue;
        }

        /* stage 1 (core 1): landmarks */
        if (pipeline_process(f->fb, &f->res) != 0) {
            ESP_LOGE(TAG, "pipeline error on frame %" PRIu32, frame_index++);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        /* image quality of the face region (camera-only quality gate); the dashcam ring takes the
         * frame on the back end */
        int64_t t_post = esp_timer_get_time();
        {
            int x0 = 0, y0 = 0, x1 = APP_FRAME_W - 1, y1 = APP_FRAME_H - 1;
            if (f->res.face) face_box(f->res.landmarks, &x0, &y0, &x1, &y1);
            iq_luma_stats_rgb565((const uint16_t *)f->fb->buf, APP_FRAME_W, APP_FRAME_H, x0, y0, x1, y1, f->res.face ? 2 : 8, &f->luma, &f->sharp);
        }
        f->post_ms = (float)(esp_timer_get_time() - t_post) * 1e-3f;

        /* stage 2 on core 0 once the next frame is captured, while this task runs that one's landmarks */
        f->want_gaze = f->res.face && ((dev->gaze_every_n <= 1) || (frame_index % (uint32_t)dev->gaze_every_n == 0));
        pending = f;
        status_log_frame_done(frame_index++);

        if (s_bench_pending) {
            /* the bench times the models on its own frames: the pending frame is dropped */
            backend_wait_idle();
            pending = nullptr;
            s_bench_pending = false;
            status_log_stage("bench");
            run_bench();
            pipeline_reset();
        }
        vTaskDelay(1);
    }
}

/* ---------------------------------------------------------------- boot */
#define BOOT_STEPS 10

extern "C" void app_main(void)
{
    status_log_init();   /* first: every later line is also kept for the "log" command */
    camera_quiet_init();   /* before the storage writer and the encoders, which take it */
    gaze_worker_reserve(APP_GAZE_WS_RESERVE_BYTES);   /* before the heap fragments: the gaze workspace's internal RAM */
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
    load_replay_frame();
    /* the gaze network first: its workspace gets the internal RAM (it runs on core 0 while core 1's
     * models and the camera DMA load PSRAM, where PSRAM traffic costs it the most) */
    status_log_boot_step(6, BOOT_STEPS, "gaze network");
    if (gaze_worker_init() != 0) status_log_halt("the gaze network failed to load (see the lines above)");
    status_log_boot_step(7, BOOT_STEPS, "face detector, face and eye models (TFLM)");
    if (tflm_models_init() != 0) status_log_halt("the face detector / face / eye models failed to load (see the lines above)");

    status_log_boot_step(8, BOOT_STEPS, "driver-monitoring engine");
    s_core = static_cast<dms_core_t *>(heap_caps_malloc(dms_core_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    s_fe = static_cast<dms_frontend_t *>(heap_caps_malloc(dms_frontend_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_core || !s_fe) status_log_halt("out of PSRAM for the engine");
    /* the front end runs without a network: the back end passes it the compact gaze network's output */
    if (dms_core_init(s_core, &s_settings.engine) != 0 || dms_frontend_init(s_fe, nullptr, &s_settings.engine, gaze_worker_training_mean()) != 0)
        status_log_halt("engine init failed (config.json values?  'defaults' then 'reboot' restores the defaults)");
    /* every power-up calibrates afresh: the engine holds one calibration (this driver's, in RAM),
     * keeps adapting it while driving, and nothing is stored between trips */
    ESP_LOGI(TAG, "engine: %u bytes, front end %u bytes (PSRAM)", (unsigned)dms_core_sizeof(), (unsigned)dms_frontend_sizeof());

    status_log_boot_step(9, BOOT_STEPS, "camera");
    if (camera_xiao_init() != 0) status_log_halt("camera init failed - reseat the Sense camera board and its ribbon cable");

    status_log_boot_step(10, BOOT_STEPS, "frame pipeline and trip log");
    for (frame_t &fr : s_frames) {   /* the pipeline's copies of the camera image (camera_xiao_capture_into); aligned like the camera's */
        fr.img.buf = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, (size_t)APP_FRAME_W * APP_FRAME_H * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!fr.img.buf) status_log_halt("out of PSRAM for the pipeline's frame copies");
    }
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
    ESP_LOGI(TAG, "a status line follows the first frame, then one every %d s", APP_STATUS_LOG_S);
    serial_io_print_ready(storage_mounted() ? 1 : 0, storage_trip_index());
    alerts_play_once(SOUND_BOOT);
    s_fin.prev_quality = -1;
    s_fin.prev_cal = -1;
    s_fin.prev_sound = DMS_SOUND_NONE;
    s_fin.prev_led = LED_BOOT;
    s_fin.status_t = -1e9;
    s_backend_idle = xSemaphoreCreateBinary();
    if (!s_backend_idle) status_log_halt("out of internal RAM for the back end");
    xSemaphoreGive(s_backend_idle);
    if (xTaskCreatePinnedToCore(backend_task, "backend", APP_BACKEND_STACK, nullptr, APP_BACKEND_PRIORITY, &s_backend_task, APP_BACKEND_CORE) != pdPASS)
        status_log_halt("back-end task creation failed (out of internal RAM)");
    if (xTaskCreatePinnedToCore(pipeline_task, "pipeline", APP_PIPELINE_STACK, nullptr, APP_PIPELINE_PRIORITY, &s_pipeline_task, APP_PIPELINE_CORE) != pdPASS)
        status_log_halt("pipeline task creation failed (out of internal RAM)");
    stream_boot_done();
}
