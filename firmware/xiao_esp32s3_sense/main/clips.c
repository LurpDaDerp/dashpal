/* Dashcam event clips on the on-board flash.  Three stages so the pipeline never waits:
 *   pipeline (core 1)   clips_push_frame: 2x2-average the VGA RGB565 frame into a 150 KB staging
 *                       buffer (dropped if the encoder is still busy), clips_request: mark a window;
 *   encoder task (core 0, idle priority) JPEG-encode the staging frame (esp32-camera fmt2jpg_cb, quality 60) into
 *                       a PSRAM byte ring of variable-size frames, evicting the oldest;
 *   storage writer (core 0) the "pump" job first makes room on the flash (storage_make_room: the
 *                       oldest data goes), then streams the window's frames to the file as they
 *                       arrive (pre-event frames first, so the ring never has to hold the whole
 *                       window), then writes the JSON sidecar.
 * The frame the pump will write next is pinned: eviction stops there and new frames are dropped
 * instead, so a slow write loses the newest frames, never a frame inside the clip.  A clip is
 * capped at MAX_CLIP_BYTES (the flash file system is 1.44 MB): at the default 1 JPEG/s a 15 s
 * clip is ~150 KB. */
#include "clips.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "app_config.h"
#include "camera_xiao.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "img_converters.h"
#include "storage.h"

static const char *TAG = "clips";

#define OUT_W 320
#define OUT_H 240
#define STAGE_BYTES (OUT_W * OUT_H * 2)
#define JPEG_MAX_BYTES (48 * 1024)
#define MAX_DESC 512
#define MAX_CLIP_FRAMES 640
#define MAX_CLIP_BYTES (256 * 1024)
#define DEFAULT_RING_BYTES (384 * 1024)  /* >= 15 s at 1 fps even at the 48 KB JPEG cap */
#define MAX_CLIP_S 60.0
#define RATE_LIMIT_S 20.0
#define END_TIMEOUT_S 2.0        /* finish a clip this long after t_end even if no newer frame came */
#define MAX_TAGS 6
#define SIDECAR_BYTES (24 * 1024)
#define ENCODER_STACK 6144
#define NO_PIN UINT32_MAX

typedef struct { uint32_t seq, off, len; double t; } frame_desc_t;

typedef struct {
    bool active, force_end;
    bool finalizing;             /* closed, sidecar being written (the struct is still in use) */
    uint32_t number;             /* clip_<number> within the trip */
    char name[64];               /* base name without extension */
    double t_start, t_end;
    double t_events[MAX_TAGS];
    char tags[MAX_TAGS][24];
    int n_tags;
    uint32_t next_seq;           /* first ring frame not yet examined */
    int fd;
    int64_t last_sync_us;
    uint32_t n_frames;
    uint32_t bytes;              /* JPEG bytes written (capped at MAX_CLIP_BYTES) */
    float frame_t[MAX_CLIP_FRAMES];
    uint32_t frame_bytes[MAX_CLIP_FRAMES];
} clip_session_t;

static bool s_enabled = false;
static SemaphoreHandle_t s_lock = NULL;
static TaskHandle_t s_task = NULL;
static uint8_t *s_ring = NULL, *s_stage = NULL, *s_jpeg = NULL;
static char *s_sidecar = NULL;
static uint32_t s_cap = 0, s_wpos = 0;
static frame_desc_t *s_desc = NULL;
static uint32_t s_first = 0, s_count = 0, s_next_seq = 1, s_pin = NO_PIN;
static clip_session_t *s_clip = NULL;
static uint32_t s_clip_number = 0;
static double s_last_clip_event = -1e9;
static float s_pre_s = 10.0f, s_post_s = 5.0f, s_max_fps = 1.0f;
static int s_quality = 60;
static volatile int s_stage_full = 0;
static double s_stage_t = 0.0, s_last_push_t = -1e9;
static uint32_t s_stage_len = 0;
static bool s_stage_is_jpeg = false;
static volatile bool s_pump_queued = false;
static clips_stats_t s_stats;

static double now_s(void) { return (double)esp_timer_get_time() * 1e-6; }
static void clips_pump_job(void *arg);

void clips_set_quality(int q) { s_quality = q < 1 ? 1 : (q > 100 ? 100 : q); }
void clips_set_max_fps(float fps) { s_max_fps = fps > 0.1f ? fps : 0.1f; }

void clips_get_stats(clips_stats_t *out)
{
    if (s_lock) xSemaphoreTake(s_lock, portMAX_DELAY);
    *out = s_stats;
    out->ring_frames = s_count;
    uint32_t bytes = 0;
    for (uint32_t i = 0; i < s_count; i++) bytes += s_desc[(s_first + i) % MAX_DESC].len;
    out->ring_bytes = bytes;
    out->ring_span_s = s_count > 1 ? (float)(s_desc[(s_first + s_count - 1) % MAX_DESC].t - s_desc[s_first].t) : 0.0f;
    if (s_lock) xSemaphoreGive(s_lock);
}

/* ---- ring (caller holds s_lock) ---------------------------------------------------------- */

static void evict_oldest(void)
{
    s_first = (s_first + 1) % MAX_DESC;
    s_count--;
}

/* offset for len contiguous bytes, evicting unpinned old frames; -1 if impossible now */
static int64_t ring_alloc(uint32_t len)
{
    if (len > s_cap) return -1;
    for (;;) {
        if (s_count == 0) return 0;
        if (s_count == MAX_DESC) {
            if (s_desc[s_first].seq >= s_pin) return -1;
            evict_oldest();
            continue;
        }
        uint32_t o = s_desc[s_first].off;
        if (s_wpos > o) {                       /* live frames in [o, wpos): free tail, then [0, o) */
            if (s_wpos + len <= s_cap) return s_wpos;
            if (len <= o) return 0;
        } else if (s_wpos + len <= o) {         /* wrapped: free space is [wpos, o) */
            return s_wpos;
        }
        if (s_desc[s_first].seq >= s_pin) return -1;
        evict_oldest();
    }
}

static void ring_store(const uint8_t *data, uint32_t len, double t)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    int64_t off = ring_alloc(len);
    if (off < 0) {
        s_stats.frames_dropped_ring++;
    } else {
        memcpy(s_ring + off, data, len);
        frame_desc_t *d = &s_desc[(s_first + s_count) % MAX_DESC];
        d->seq = s_next_seq++;
        d->off = (uint32_t)off;
        d->len = len;
        d->t = t;
        s_count++;
        s_wpos = (uint32_t)off + len;
        s_stats.frames_encoded++;
    }
    bool pump = s_clip->active && !s_pump_queued;
    if (pump) s_pump_queued = true;
    xSemaphoreGive(s_lock);
    if (pump && storage_submit(clips_pump_job, NULL) != 0) s_pump_queued = false;
}

/* ---- the pump (storage writer task) ------------------------------------------------------- */

static int write_all(int fd, const uint8_t *p, size_t n)
{
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static void write_sidecar(const clip_session_t *c)
{
    char path[128];
    snprintf(path, sizeof(path), "%s/%s.json", storage_trip_dir(), c->name);
    size_t cap = SIDECAR_BYTES, n = 0;
    char *b = s_sidecar;
#define APPEND(...) do { if (n < cap) n += (size_t)snprintf(b + n, cap - n, __VA_ARGS__); } while (0)
    APPEND("{\"clip\":\"%s.mjpg\",\"format\":\"mjpeg\",\"width\":%d,\"height\":%d,\"clock\":\"seconds since boot\",", c->name, OUT_W, OUT_H);
    APPEND("\"t_start\":%.3f,\"t_end\":%.3f,\"events\":[", c->t_start, c->t_end);
    for (int i = 0; i < c->n_tags; i++) APPEND("%s{\"tag\":\"%s\",\"t\":%.3f}", i ? "," : "", c->tags[i], c->t_events[i]);
    APPEND("],\"frames\":%u,\"t\":[", (unsigned)c->n_frames);
    for (uint32_t i = 0; i < c->n_frames; i++) APPEND("%s%.3f", i ? "," : "", c->t_start + c->frame_t[i]);
    APPEND("],\"bytes\":[");
    for (uint32_t i = 0; i < c->n_frames; i++) APPEND("%s%u", i ? "," : "", (unsigned)c->frame_bytes[i]);
    APPEND("]}\n");
#undef APPEND
    if (n >= cap) { n = cap - 1; ESP_LOGW(TAG, "%s: sidecar truncated", c->name); }
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (fd < 0 || write_all(fd, (const uint8_t *)b, n) != 0 || fsync(fd) != 0) ESP_LOGW(TAG, "%s: sidecar write failed", c->name);
    if (fd >= 0) close(fd);
}

static void clips_pump_job(void *arg)
{
    (void)arg;
    clip_session_t *c = s_clip;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_pump_queued = false;
    if (!c->active) { xSemaphoreGive(s_lock); return; }
    if (c->fd < 0) {
        char path[128];
        snprintf(path, sizeof(path), "%s/%s.mjpg", storage_trip_dir(), c->name);
        xSemaphoreGive(s_lock);
        int fd = (storage_low_space() || storage_make_room(MAX_CLIP_BYTES + SIDECAR_BYTES) != 0) ? -1 : open(path, O_WRONLY | O_CREAT | O_TRUNC, 0664);
        xSemaphoreTake(s_lock, portMAX_DELAY);
        c->fd = fd;
        if (fd < 0) {
            ESP_LOGW(TAG, "cannot create %s: clip abandoned", path);
            c->active = false;
            s_pin = NO_PIN;
            xSemaphoreGive(s_lock);
            return;
        }
        c->last_sync_us = esp_timer_get_time();
    }
    bool done = c->force_end;
    bool io_error = false;
    for (;;) {
        /* the next unwritten frame of the ring (frames are in seq order) */
        const frame_desc_t *d = NULL;
        for (uint32_t i = 0; i < s_count; i++) {
            const frame_desc_t *x = &s_desc[(s_first + i) % MAX_DESC];
            if (x->seq >= c->next_seq) { d = x; break; }
        }
        if (!d) break;
        if (d->t > c->t_end) { done = true; break; }
        c->next_seq = d->seq + 1;
        if (d->t < c->t_start) continue;
        if (c->n_frames >= MAX_CLIP_FRAMES || c->bytes + d->len > MAX_CLIP_BYTES) { done = true; break; }
        s_pin = d->seq;                  /* this frame stays put while it is written unlocked */
        const uint8_t *p = s_ring + d->off;
        uint32_t len = d->len;
        float ft = (float)(d->t - c->t_start);
        xSemaphoreGive(s_lock);
        io_error = write_all(c->fd, p, len) != 0;
        xSemaphoreTake(s_lock, portMAX_DELAY);
        s_pin = c->next_seq;
        if (io_error) { done = true; break; }
        c->frame_t[c->n_frames] = ft;
        c->frame_bytes[c->n_frames] = len;
        c->bytes += len;
        c->n_frames++;
    }
    if (!done) {
        xSemaphoreGive(s_lock);
        if (esp_timer_get_time() - c->last_sync_us > 1000000) { fsync(c->fd); c->last_sync_us = esp_timer_get_time(); }
        return;
    }
    /* finished: close, sidecar, unpin */
    int fd = c->fd;
    c->fd = -1;
    c->active = false;
    c->finalizing = true;
    s_pin = NO_PIN;
    s_stats.clips_written++;
    xSemaphoreGive(s_lock);
    fsync(fd);
    close(fd);
    write_sidecar(c);
    ESP_LOGI(TAG, "%s.mjpg: %u frames, %.1f s%s", c->name, (unsigned)c->n_frames, c->t_end - c->t_start, io_error ? " (write error: truncated)" : "");
    xSemaphoreTake(s_lock, portMAX_DELAY);
    c->finalizing = false;
    xSemaphoreGive(s_lock);
}

/* flush hook (storage_flush_all_blocking, e.g. before deep sleep): finish the open clip now */
static void clips_flush_hook(void)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    bool active = s_clip->active;
    if (active) s_clip->force_end = true;
    xSemaphoreGive(s_lock);
    if (active) clips_pump_job(NULL);
}

/* ---- requests ---------------------------------------------------------------------------- */

static void sanitize(const char *in, char *out, size_t cap)
{
    size_t n = 0;
    for (; in && *in && n + 1 < cap; in++) {
        char c = *in;
        out[n++] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') ? c : '_';
    }
    if (!n) out[n++] = 'x';
    out[n] = 0;
}

int clips_request(const char *tag, double t_event)
{
    if (!s_enabled || storage_low_space()) return -1;
    char clean[24];
    sanitize(tag, clean, sizeof(clean));
    xSemaphoreTake(s_lock, portMAX_DELAY);
    clip_session_t *c = s_clip;
    int rc = 0;
    if (c->active && t_event - s_pre_s <= c->t_end) {
        /* overlapping window: extend the clip being recorded */
        double end = t_event + s_post_s;
        if (end > c->t_start + MAX_CLIP_S) end = c->t_start + MAX_CLIP_S;
        if (end > c->t_end) c->t_end = end;
        if (c->n_tags < MAX_TAGS) {
            snprintf(c->tags[c->n_tags], sizeof(c->tags[0]), "%s", clean);
            c->t_events[c->n_tags++] = t_event;
        }
        s_stats.requests_merged++;
    } else if (c->active || c->finalizing || t_event - s_last_clip_event < RATE_LIMIT_S) {
        s_stats.requests_rate_limited++;
        rc = -1;
    } else {
        memset(c->tags, 0, sizeof(c->tags));
        c->active = true;
        c->force_end = false;
        c->number = ++s_clip_number;
        snprintf(c->name, sizeof(c->name), "clip_%04u_%s", (unsigned)c->number, clean);
        c->t_start = t_event - s_pre_s;
        c->t_end = t_event + s_post_s;
        snprintf(c->tags[0], sizeof(c->tags[0]), "%s", clean);
        c->t_events[0] = t_event;
        c->n_tags = 1;
        c->next_seq = 0;
        c->fd = -1;
        c->n_frames = 0;
        c->bytes = 0;
        s_last_clip_event = t_event;
        /* pin the first frame of the window at once so the pre-event frames survive */
        s_pin = s_next_seq;
        for (uint32_t i = 0; i < s_count; i++) {
            const frame_desc_t *x = &s_desc[(s_first + i) % MAX_DESC];
            if (x->t >= c->t_start) { s_pin = x->seq; break; }
        }
    }
    bool pump = rc == 0 && !s_pump_queued;
    if (pump) s_pump_queued = true;
    xSemaphoreGive(s_lock);
    if (pump && storage_submit(clips_pump_job, NULL) != 0) s_pump_queued = false;
    return rc;
}

/* ---- capture side ------------------------------------------------------------------------ */

/* 2x2 box average of big-endian RGB565 (esp32-camera byte order), per channel in 5/6/5 space.
 * One 32-bit load per pixel pair; red + blue and green are summed as packed fields (the 4-pixel
 * sums need 7 / 8 bits: red lands in bits 11-17, blue in 0-6, clear of each other). */
static void downsample_2x2(const uint8_t *src, int src_w, uint8_t *dst)
{
    const size_t stride = (size_t)src_w * 2;
    for (int y = 0; y < OUT_H; y++) {
        const uint32_t *r0 = (const uint32_t *)(src + (size_t)(2 * y) * stride), *r1 = (const uint32_t *)((const uint8_t *)r0 + stride);
        uint16_t *o = (uint16_t *)(dst + (size_t)y * OUT_W * 2);
        for (int x = 0; x < OUT_W; x++) {
            uint32_t u = __builtin_bswap32(r0[x]), w = __builtin_bswap32(r1[x]);   /* pixel pairs, native order */
            uint32_t a = u >> 16, b = u & 0xffff, c = w >> 16, d = w & 0xffff;
            uint32_t rb = (a & 0xf81f) + (b & 0xf81f) + (c & 0xf81f) + (d & 0xf81f);
            uint32_t g = (a & 0x07e0) + (b & 0x07e0) + (c & 0x07e0) + (d & 0x07e0);
            uint32_t v = (((rb >> 11) + 2) >> 2) << 11 | (((g >> 5) + 2) >> 2) << 5 | (((rb & 0x7f) + 2) >> 2);
            o[x] = (uint16_t)(v >> 8 | v << 8);   /* back to big-endian bytes */
        }
    }
}

void clips_push_frame(const camera_fb_t *fb, double t)
{
    if (!s_enabled || !fb || !fb->buf) return;
    if (t - s_last_push_t < 1.0 / s_max_fps - 1e-3) return;
    s_stats.frames_pushed++;
    if (s_stage_full) { s_stats.frames_dropped_busy++; return; }
    if (fb->format == PIXFORMAT_RGB565 && fb->width == 2 * OUT_W && fb->height == 2 * OUT_H && fb->len >= (size_t)fb->width * fb->height * 2) {
        downsample_2x2(fb->buf, fb->width, s_stage);
        s_stage_is_jpeg = false;
    } else if (fb->format == PIXFORMAT_RGB565 && fb->width == OUT_W && fb->height == OUT_H && fb->len >= STAGE_BYTES) {
        memcpy(s_stage, fb->buf, STAGE_BYTES);
        s_stage_is_jpeg = false;
    } else if (fb->format == PIXFORMAT_JPEG && fb->len <= STAGE_BYTES) {
        memcpy(s_stage, fb->buf, fb->len);
        s_stage_len = (uint32_t)fb->len;
        s_stage_is_jpeg = true;
    } else {
        static bool warned = false;
        if (!warned) { warned = true; ESP_LOGW(TAG, "unsupported frame %ux%u format %d: clips need RGB565 640x480 / 320x240 or JPEG", (unsigned)fb->width, (unsigned)fb->height, (int)fb->format); }
        return;
    }
    s_stage_t = t;
    s_last_push_t = t;
    s_stage_full = 1;
    xTaskNotifyGive(s_task);
}

typedef struct { uint8_t *buf; size_t cap, len; bool overflow; } jpeg_sink_t;

static size_t jpeg_out(void *arg, size_t index, const void *data, size_t len)
{
    jpeg_sink_t *s = arg;
    (void)index;
    if (s->len + len > s->cap) { s->overflow = true; return len; }
    memcpy(s->buf + s->len, data, len);
    s->len += len;
    return len;
}

static void encoder_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(500));
        if (s_stage_full) {
            int64_t t0 = esp_timer_get_time();
            if (s_stage_is_jpeg) {
                ring_store(s_stage, s_stage_len, s_stage_t);
            } else {
                jpeg_sink_t sink = {s_jpeg, JPEG_MAX_BYTES, 0, false};
                /* fmt2jpg, not esp_new_jpeg: ~3x slower, but its work memory is PSRAM (esp_new_jpeg's
                 * takes ~38 KB of internal RAM while it encodes) and this task only runs in core 0's
                 * idle time anyway */
                bool ok = fmt2jpg_cb(s_stage, STAGE_BYTES, OUT_W, OUT_H, PIXFORMAT_RGB565, (uint8_t)s_quality, jpeg_out, &sink);
                if (ok && !sink.overflow) ring_store(s_jpeg, (uint32_t)sink.len, s_stage_t);
                else s_stats.frames_dropped_ring++;
            }
            s_stats.last_encode_ms = (float)(esp_timer_get_time() - t0) * 1e-3f;
            s_stage_full = 0;
        }
        /* end a clip whose window closed without a newer frame (pipeline stalled / no face loop) */
        xSemaphoreTake(s_lock, portMAX_DELAY);
        bool kick = s_clip->active && now_s() > s_clip->t_end + END_TIMEOUT_S && !s_pump_queued;
        if (kick) { s_clip->force_end = true; s_pump_queued = true; }
        xSemaphoreGive(s_lock);
        if (kick && storage_submit(clips_pump_job, NULL) != 0) s_pump_queued = false;
    }
}

int clips_init(size_t capacity_bytes, float pre_s, float post_s)
{
    if (s_enabled) return 0;
    if (!storage_mounted()) {
        ESP_LOGI(TAG, "no flash file system: event clips disabled");
        return -1;
    }
    s_cap = (uint32_t)(capacity_bytes ? capacity_bytes : DEFAULT_RING_BYTES);
    if (pre_s > 0.0f) s_pre_s = pre_s;
    if (post_s > 0.0f) s_post_s = post_s;
    const uint32_t caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    s_ring = heap_caps_malloc(s_cap, caps);
    s_stage = heap_caps_malloc(STAGE_BYTES, caps);
    s_jpeg = heap_caps_malloc(JPEG_MAX_BYTES, caps);
    s_sidecar = heap_caps_malloc(SIDECAR_BYTES, caps);
    s_desc = heap_caps_calloc(MAX_DESC, sizeof(frame_desc_t), caps);
    s_clip = heap_caps_calloc(1, sizeof(clip_session_t), caps);
    s_lock = xSemaphoreCreateMutex();
    if (!s_ring || !s_stage || !s_jpeg || !s_sidecar || !s_desc || !s_clip || !s_lock) {
        ESP_LOGE(TAG, "out of PSRAM for the %u-byte clip ring: clips disabled", (unsigned)s_cap);
        heap_caps_free(s_ring); heap_caps_free(s_stage); heap_caps_free(s_jpeg);
        heap_caps_free(s_sidecar); heap_caps_free(s_desc); heap_caps_free(s_clip);
        if (s_lock) vSemaphoreDelete(s_lock);
        s_ring = s_stage = s_jpeg = NULL;
        s_sidecar = NULL; s_desc = NULL; s_clip = NULL; s_lock = NULL;
        return -1;
    }
    s_clip->fd = -1;
    /* stack in PSRAM (internal RAM is kept for Bluetooth and the models): the encoder never touches the
     * flash itself - the clip files are written by the storage writer (clips_pump_job) */
    if (xTaskCreatePinnedToCoreWithCaps(encoder_task, "clip_enc", ENCODER_STACK, NULL, APP_CLIPS_TASK_PRIORITY, &s_task, APP_PERIPH_CORE,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        ESP_LOGE(TAG, "encoder task creation failed: clips disabled");
        return -1;
    }
    storage_register_flush_hook(clips_flush_hook);
    s_enabled = true;
    ESP_LOGI(TAG, "clip ring %u KB PSRAM (+%u KB staging), %.0f s before / %.0f s after an event, JPEG q%d, <= %.0f fps",
             (unsigned)(s_cap >> 10), (unsigned)((STAGE_BYTES + JPEG_MAX_BYTES + SIDECAR_BYTES) >> 10), s_pre_s, s_post_s, s_quality, s_max_fps);
    return 0;
}
