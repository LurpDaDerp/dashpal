#include "stream.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "ble_gatt.h"
#include "esp_attr.h"
#include "camera_xiao.h"
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_jpeg_enc.h"
#include "img_converters.h"
#include "sdkconfig.h"

static const char *TAG = "stream";

#define LM_N 478
#define JPEG_CAP (160 * 1024)       /* a VGA frame at quality APP_STREAM_JPEG_QUALITY is ~30-60 KB */
#define OUT_CHUNK 1024

static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static stream_mode_t s_mode = STREAM_OFF;
static int64_t s_deadline_us = 0;
static bool s_half = true;
static TaskHandle_t s_task = NULL;
static volatile bool s_booted = false;
static volatile bool s_busy = false;
static uint8_t *s_stage = NULL, *s_jpeg = NULL;

/* the frame being sent (owned by the task while s_busy) */
static int s_w, s_h;
static double s_t;
static stream_mode_t s_frame_mode;
static bool s_has_ov;
static stream_overlay_t s_ov;
static bool s_has_lm;
EXT_RAM_BSS_ATTR static uint16_t s_lm[LM_N * 2];
static uint32_t s_seq = 0;

static const char *mode_name(stream_mode_t m) { return m == STREAM_ON ? "on" : m == STREAM_PREVIEW ? "preview" : "off"; }

/* ---- mode and keepalive ------------------------------------------------------------------ */
stream_mode_t stream_mode(void)
{
    int64_t now = esp_timer_get_time();
    bool expired = false;
    portENTER_CRITICAL(&s_mux);
    if (s_mode != STREAM_OFF && now > s_deadline_us) {
        s_mode = STREAM_OFF;
        expired = true;
    }
    stream_mode_t m = s_mode;
    portEXIT_CRITICAL(&s_mux);
    if (expired) ESP_LOGW(TAG, "stopped: no viewer keepalive for %d s", APP_STREAM_KEEPALIVE_S);
    return m;
}

bool stream_busy(void) { return s_busy; }

/* ---- output: the USB port in large chunks (a char-by-char console write is ~10x slower) ---- */
typedef struct {
    char buf[OUT_CHUNK];
    size_t n, sent;
    bool failed;
} writer_t;

static void w_flush(writer_t *w)
{
    if (!w->n || w->failed) { w->n = 0; return; }
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    if (usb_serial_jtag_is_driver_installed()) {
        /* the port's ring drains as the PC reads: a full ring for 500 ms = no reader, give up */
        if (usb_serial_jtag_write_bytes(w->buf, w->n, pdMS_TO_TICKS(500)) <= 0) w->failed = true;
    } else
#endif
    {
        if (fwrite(w->buf, 1, w->n, stdout) != w->n) w->failed = true;
    }
    w->sent += w->n;
    w->n = 0;
}

static void w_bytes(writer_t *w, const char *s, size_t n)
{
    while (n) {
        size_t k = sizeof w->buf - w->n;
        if (k > n) k = n;
        memcpy(w->buf + w->n, s, k);
        w->n += k;
        s += k;
        n -= k;
        if (w->n == sizeof w->buf) w_flush(w);
    }
}

static void w_str(writer_t *w, const char *s) { w_bytes(w, s, strlen(s)); }

static void w_b64(writer_t *w, const uint8_t *p, size_t n)
{
    static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char q[4];
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        q[0] = A[(v >> 18) & 63];
        q[1] = A[(v >> 12) & 63];
        q[2] = i + 1 < n ? A[(v >> 6) & 63] : '=';
        q[3] = i + 2 < n ? A[v & 63] : '=';
        w_bytes(w, q, 4);
    }
}

static void num(char *b, size_t cap, double v, const char *fmt)
{
    if (isfinite(v)) snprintf(b, cap, fmt, v);
    else snprintf(b, cap, "null");
}

/* ---- the encoder / sender task (core 0) ---------------------------------------------------- */
typedef struct { uint8_t *buf; size_t len; bool overflow; } jpeg_sink_t;

static size_t jpeg_out(void *arg, size_t index, const void *data, size_t len)
{
    jpeg_sink_t *s = arg;
    if (!data) return 0;
    if (index + len > JPEG_CAP) { s->overflow = true; return 0; }
    memcpy(s->buf + index, data, len);
    if (index + len > s->len) s->len = index + len;
    return len;
}

static void send_frame(writer_t *w, size_t jpeg_len)
{
    char head[768];
    int k = snprintf(head, sizeof head, "{\"frame\":{\"seq\":%" PRIu32 ",\"t\":%.2f,\"mode\":\"%s\",\"w\":%d,\"h\":%d,\"bytes\":%u",
                     s_seq, s_t, mode_name(s_frame_mode), s_w, s_h, (unsigned)jpeg_len);
    w_bytes(w, head, (size_t)k);
    if (s_has_ov) {
        const stream_overlay_t *o = &s_ov;
        char gy[16], gp[16], hy[16], hp[16], hr[16], op[16], cp[16], fp[16], ms[16];
        num(gy, sizeof gy, o->gaze_yaw, "%.1f"); num(gp, sizeof gp, o->gaze_pitch, "%.1f");
        num(hy, sizeof hy, o->head_yaw, "%.1f"); num(hp, sizeof hp, o->head_pitch, "%.1f"); num(hr, sizeof hr, o->head_roll, "%.1f");
        num(op, sizeof op, o->openness, "%.2f"); num(cp, sizeof cp, o->calib_progress, "%.2f");
        num(fp, sizeof fp, o->fps, "%.2f"); num(ms, sizeof ms, o->frame_ms, "%.0f");
        k = snprintf(head, sizeof head,
                     ",\"ov\":{\"face\":%d,\"tracked\":%d,\"presence\":%.2f,\"q\":\"%s\",\"gaze\":[%s,%s],\"head\":[%s,%s,%s],"
                     "\"open\":%s,\"closed\":%d,\"cal\":\"%s\",\"cal_progress\":%s,\"zone\":\"%s\",\"sound\":\"%s\",\"fps\":%s,\"frame_ms\":%s",
                     o->face, o->tracked, (double)o->presence, o->quality ? o->quality : "", gy, gp, hy, hp, hr, op, o->eyes_closed,
                     o->calibration ? o->calibration : "", cp, o->zone ? o->zone : "", o->sound ? o->sound : "", fp, ms);
        w_bytes(w, head, (size_t)k);
        if (s_has_lm) {
            w_str(w, ",\"lm\":\"");
            w_b64(w, (const uint8_t *)s_lm, sizeof s_lm);   /* the ESP32-S3 is little-endian */
            w_str(w, "\"");
        }
        w_str(w, "}");
    }
    w_str(w, "},\"jpeg\":\"");
    w_b64(w, s_jpeg, jpeg_len);
    w_str(w, "\"}\n");
}

/* esp_new_jpeg (ESP32-S3 SIMD, ~2x faster than fmt2jpg), opened for each frame: its work buffers
 * prefer internal RAM, which the board is short of, so they are held only while encoding.  fmt2jpg
 * when it cannot open. */
static bool encode(jpeg_sink_t *sink)
{
    jpeg_enc_config_t cfg = DEFAULT_JPEG_ENC_CONFIG();
    cfg.width = s_w;
    cfg.height = s_h;
    cfg.src_type = JPEG_PIXEL_FORMAT_RGB565_BE;   /* the camera's byte order */
    cfg.subsampling = JPEG_SUBSAMPLE_420;
    cfg.quality = APP_STREAM_JPEG_QUALITY;
    /* esp_new_jpeg's work buffers: its allocations below CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL (16 KB)
     * land in internal RAM - measured 38,816 B at 320 x 240 and 8-29 KB at 640 x 480.  It is used
     * only while that leaves APP_STREAM_MIN_INTERNAL_BYTES free, else fmt2jpg (its buffers PSRAM:
     * the project's esp32-camera copy; ~3x slower, it runs in core 0's idle time anyway).  Preset,
     * not probed: a probing open dipped the free internal RAM to 9 KB. */
    static const size_t need[2] = {40 * 1024, 32 * 1024};
    const int k = s_w == APP_FRAME_W ? 1 : 0;
    const size_t free_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    jpeg_enc_handle_t enc = NULL;
    if (free_before >= need[k] + APP_STREAM_MIN_INTERNAL_BYTES && jpeg_enc_open(&cfg, &enc) == JPEG_ERR_OK) {
        int out = 0;
        jpeg_error_t err = jpeg_enc_process(enc, s_stage, s_w * s_h * 2, sink->buf, JPEG_CAP, &out);
        jpeg_enc_close(enc);
        if (err != JPEG_ERR_OK || out <= 0) return false;
        sink->len = (size_t)out;
        return true;
    }
    static bool warned[2] = {false, false};
    if (!warned[k]) {
        warned[k] = true;
        ESP_LOGW(TAG, "%dx%d: esp_new_jpeg would leave too little internal RAM (%u B free): fmt2jpg instead, ~3x slower", s_w, s_h,
                 (unsigned)free_before);
    }
    return fmt2jpg_cb(s_stage, (size_t)s_w * s_h * 2, (uint16_t)s_w, (uint16_t)s_h, PIXFORMAT_RGB565, APP_STREAM_JPEG_QUALITY, jpeg_out, sink);
}

static void stream_task(void *arg)
{
    (void)arg;
    static writer_t w;
    uint32_t n = 0, fails = 0;
    double enc_ms = 0.0, send_ms = 0.0, bytes = 0.0;
    int64_t window_start = esp_timer_get_time();
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        int64_t t0 = esp_timer_get_time();
        jpeg_sink_t sink = {s_jpeg, 0, false};
        bool ok = encode(&sink);
        int64_t t1 = esp_timer_get_time();
        if (ok && !sink.overflow && sink.len) {
            s_seq++;
            w.n = w.sent = 0;
            w.failed = false;
            flockfile(stdout);   /* one uninterrupted line: other output waits */
            fflush(stdout);
            send_frame(&w, sink.len);
            w_flush(&w);
            if (w.failed && w.sent) {   /* end the cut line so the next one parses */
                w.failed = false;
                w_str(&w, "\n");
                w_flush(&w);
                fails++;
            }
            funlockfile(stdout);
            int64_t t2 = esp_timer_get_time();
            n++;
            enc_ms += (double)(t1 - t0) * 1e-3;
            send_ms += (double)(t2 - t1) * 1e-3;
            bytes += (double)w.sent;
        }
        s_busy = false;
        int64_t now = esp_timer_get_time();
        double span = (double)(now - window_start) * 1e-6;
        if (span >= APP_STATUS_LOG_S) {
            if (n)
                ESP_LOGI(TAG, "%" PRIu32 " frames in %.0f s (%.1f fps), %.0f KB each on the wire, encode %.0f ms + USB %.0f ms (%.0f KB/s)%s", n,
                         span, n / span, bytes / n / 1024.0, enc_ms / n, send_ms / n, send_ms > 0 ? bytes / 1024.0 / (send_ms * 1e-3) : 0.0,
                         fails ? ", some cut short: is the viewer reading?" : "");
            n = fails = 0;
            enc_ms = send_ms = bytes = 0.0;
            window_start = now;
        }
    }
}

/* ---- the pipeline side ------------------------------------------------------------------- */
bool stream_offer(const camera_fb_t *fb, const stream_overlay_t *ov)
{
    static int64_t last_us = 0;
    if (s_busy || !s_task || !fb || fb->format != PIXFORMAT_RGB565 || fb->width != APP_FRAME_W || fb->height != APP_FRAME_H) return false;
    portENTER_CRITICAL(&s_mux);
    stream_mode_t m = s_mode;
    bool half = s_half;
    portEXIT_CRITICAL(&s_mux);
    if (m == STREAM_OFF) return false;
    /* the rate cap while monitoring (the encode shares core 0 with the back end); the preview pauses it */
    const int64_t now_us = esp_timer_get_time();
    if (m == STREAM_ON && now_us - last_us < (int64_t)(1e6f / APP_STREAM_MAX_FPS)) return false;
    if (half) {   /* every other pixel of every other row (RGB565 is copied as 16-bit words) */
        s_w = APP_FRAME_W / 2;
        s_h = APP_FRAME_H / 2;
        const uint16_t *src = (const uint16_t *)fb->buf;
        uint16_t *dst = (uint16_t *)s_stage;
        for (int y = 0; y < s_h; ++y) {
            const uint16_t *r = src + (size_t)(2 * y) * APP_FRAME_W;
            for (int x = 0; x < s_w; ++x) dst[x] = r[2 * x];
            dst += s_w;
        }
    } else {
        s_w = APP_FRAME_W;
        s_h = APP_FRAME_H;
        memcpy(s_stage, fb->buf, (size_t)APP_FRAME_W * APP_FRAME_H * 2);
    }
    s_frame_mode = m;
    s_has_ov = ov != NULL;
    s_has_lm = false;
    if (ov) {
        s_ov = *ov;
        s_t = ov->t;
        if (ov->face && ov->landmarks) {
            for (int i = 0; i < LM_N; ++i) {
                float x = ov->landmarks[i * 3], y = ov->landmarks[i * 3 + 1];
                s_lm[2 * i] = (uint16_t)lrintf(fminf(1.0f, fmaxf(0.0f, x)) * 65535.0f);
                s_lm[2 * i + 1] = (uint16_t)lrintf(fminf(1.0f, fmaxf(0.0f, y)) * 65535.0f);
            }
            s_has_lm = true;
        }
    } else {
        s_t = (double)esp_timer_get_time() * 1e-6;
    }
    s_busy = true;
    last_us = now_us;
    xTaskNotifyGive(s_task);
    return true;
}

/* ---- the console command ----------------------------------------------------------------- */
void stream_boot_done(void) { s_booted = true; }

/* The PSRAM buffers at once; the task (its stack is internal RAM) only once boot is done: a viewer
 * left open across a reset sends "stream on" during boot, and a stream stack taken then leaves no
 * block big enough for the pipeline task (boot halted at step 10).  The viewer repeats its command
 * every few seconds, and the first one after boot creates the task - only this (console) task
 * ever creates it, so there is no race with the boot. */
static const char *start_task(void)
{
    if (s_task) return NULL;
    if (!s_stage) {
        /* 16-byte aligned: the esp_new_jpeg encoder's input */
        s_stage = heap_caps_aligned_alloc(16, (size_t)APP_FRAME_W * APP_FRAME_H * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        s_jpeg = heap_caps_malloc(JPEG_CAP, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!s_stage || !s_jpeg) {
            heap_caps_free(s_stage);
            heap_caps_free(s_jpeg);
            s_stage = s_jpeg = NULL;
            return "out of PSRAM for the frame buffers";
        }
    }
    if (!s_booted) return NULL;
    /* stack in PSRAM: the stream task only encodes and writes to USB, never to the flash */
    if (xTaskCreatePinnedToCoreWithCaps(stream_task, "stream", 4096, NULL, APP_STREAM_TASK_PRIORITY, &s_task, APP_STREAM_CORE,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        s_task = NULL;
        return "out of internal RAM for the stream task";
    }
    return NULL;
}

void stream_command(const char *args)
{
    stream_mode_t want = STREAM_ON;
    int half = -1;
    char a[48];
    snprintf(a, sizeof a, "%s", args ? args : "");
    for (char *save = NULL, *tok = strtok_r(a, " ", &save); tok; tok = strtok_r(NULL, " ", &save)) {
        if (!strcmp(tok, "on")) want = STREAM_ON;
        else if (!strcmp(tok, "preview")) want = STREAM_PREVIEW;
        else if (!strcmp(tok, "off")) want = STREAM_OFF;
        else if (!strcmp(tok, "full")) half = 0;
        else if (!strcmp(tok, "half")) half = 1;
        else {
            printf("{\"error\":\"stream: unknown option '%.16s'\",\"usage\":\"stream [on|preview|off] [full|half]\"}\n", tok);
            return;
        }
    }
    /* the phone's aiming picture and the viewer never run at once: whichever started first keeps the camera picture */
    const char *err = want != STREAM_OFF && ble_gatt_view_on() ? "the phone's aiming picture is on (setup)"
                      : want != STREAM_OFF ? start_task() : NULL;
    if (err) {
        printf("{\"error\":\"stream: %s\"}\n", err);
        return;
    }
    portENTER_CRITICAL(&s_mux);
    stream_mode_t was = s_mode;
    s_mode = want;
    if (half >= 0) s_half = half != 0;
    s_deadline_us = esp_timer_get_time() + (int64_t)APP_STREAM_KEEPALIVE_S * 1000000;
    bool now_half = s_half;
    portEXIT_CRITICAL(&s_mux);
    int w = now_half ? APP_FRAME_W / 2 : APP_FRAME_W, h = now_half ? APP_FRAME_H / 2 : APP_FRAME_H;
    if (want != was)
        ESP_LOGI(TAG, "%s -> %s (%dx%d)%s", mode_name(was), mode_name(want), w, h,
                 want == STREAM_PREVIEW ? ": monitoring paused, camera only" : want == STREAM_ON ? ": frames with the pipeline's overlay" : "");
    printf("{\"ok\":\"stream\",\"mode\":\"%s\",\"size\":[%d,%d],\"keepalive_s\":%d}\n", mode_name(want), w, h, APP_STREAM_KEEPALIVE_S);
}
