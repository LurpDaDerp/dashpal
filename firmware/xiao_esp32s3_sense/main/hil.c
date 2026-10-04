/* Hardware-in-the-loop dataset replay (see hil.h and hil_proto.h). */
#include "hil.h"

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

#include "app_config.h"
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_jpeg_dec.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "hil_proto.h"
#include "miniz.h"   /* the ROM's tinfl (esp_rom/include/miniz.h) */
#include "sdkconfig.h"

static const char *TAG = "hil";

#define FRAME_BYTES ((size_t)APP_FRAME_W * APP_FRAME_H * 2)
#define MAX_PAYLOAD (FRAME_BYTES + 8192)   /* deflate of an incompressible frame grows by ~0.03 % */
#define RX_GAP_MS 1000                     /* a payload byte must arrive within this of the previous one */
#define DRAIN_GAP_MS 200                   /* after a refusal: discard input until it is quiet this long */
#define SLOT_WAIT_MS 15000                 /* the pipeline must take the previous frame within this */

/* internal RAM: the state below (~150 bytes of .bss); the semaphores (~270 bytes of heap) only from the
 * first "hil start" on, long after the boot placed its task stacks; everything large is PSRAM */
static SemaphoreHandle_t s_lock = NULL, s_ready = NULL, s_empty = NULL;
static volatile bool s_active = false;
static volatile int s_slot_ready = 0;
static hil_frame_info_t s_slot_info;
static uint8_t *s_rx = NULL, *s_slot = NULL;   /* PSRAM, "hil start" .. "hil stop" */
static tinfl_decompressor *s_inflate = NULL;    /* PSRAM, kept (11 KB) */
static char *s_line = NULL;                     /* PSRAM, kept: the result line */
static int s_crc_rom = -1;                      /* 1: the ROM CRC-32 matches zlib's (checked once) */
static uint32_t s_next_seq = 0;
static int64_t s_last_t_us = 0;
static bool s_have_frame = false, s_first_pending = true;
static volatile double s_clock = 0.0;
static struct {
    uint32_t accepted, taken, reported, naks, dups, timeouts, crc_errors;
    uint64_t bytes, rx_us, dec_us;
} s_st;

/* ---- output: one line straight to the USB driver (stdout's VFS writes a character at a time) ---- */
static void out_bytes(const char *s, size_t n)
{
    flockfile(stdout);   /* one uninterrupted line next to printf / the frame-line writer */
    fflush(stdout);
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    if (usb_serial_jtag_is_driver_installed()) {
        while (n) {
            /* at most 1 KB per call: the driver queues a write as one ring-buffer item and refuses
             * (returns 0 at once) one larger than its TX ring (serial_io.c: 4 KB) - a result line
             * with landmarks is ~4.4 KB */
            int w = usb_serial_jtag_write_bytes(s, n < 1024 ? n : 1024, pdMS_TO_TICKS(500));
            if (w <= 0) break;   /* nobody reading for 500 ms: drop the rest */
            s += w;
            n -= (size_t)w;
        }
    } else
#endif
    {
        fwrite(s, 1, n, stdout);
        fflush(stdout);
    }
    funlockfile(stdout);
}

static void reply(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void reply(const char *fmt, ...)
{
    char buf[384];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf - 1, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof buf - 2) n = (int)sizeof buf - 2;
    buf[n++] = '\n';
    out_bytes(buf, (size_t)n);
}

/* ---- helpers -------------------------------------------------------------------------------- */
static uint32_t crc32(const uint8_t *p, size_t n)
{
    if (s_crc_rom < 0) {   /* the ROM's CRC-32 is zlib's (esp_rom_crc.h: the ~ are inside); verify once */
        static const char probe[] = "hil crc probe 0123456789";
        s_crc_rom = esp_rom_crc32_le(0, (const uint8_t *)probe, sizeof probe - 1) == hil_crc32_soft(0, probe, sizeof probe - 1);
    }
    return s_crc_rom ? esp_rom_crc32_le(0, p, (uint32_t)n) : hil_crc32_soft(0, p, n);
}

static bool sync_objects(void)
{
    /* the console task is the only caller: no race; s_lock last, it gates hil_take_frame */
    if (!s_ready) s_ready = xSemaphoreCreateBinary();
    if (!s_empty) s_empty = xSemaphoreCreateBinary();
    if (!s_lock && s_ready && s_empty) s_lock = xSemaphoreCreateMutex();
    return s_lock && s_ready && s_empty;
}

/* discard input until DRAIN_GAP_MS pass without a byte (resynchronises after a refusal) */
static void drain_input(void)
{
    uint8_t junk[128];
    while (usb_serial_jtag_read_bytes(junk, sizeof junk, pdMS_TO_TICKS(DRAIN_GAP_MS)) > 0) {}
}

/* read exactly len payload bytes into dst (dst NULL: discard them); with chunk > 0 acknowledge every
 * chunk bytes.  0, or -1 on a gap longer than RX_GAP_MS (*got = bytes received). */
static int rx_payload(uint8_t *dst, uint32_t len, uint32_t chunk, uint32_t seq, uint32_t *got_out)
{
    uint8_t junk[256];
    uint32_t got = 0, next_ack = chunk ? chunk : UINT32_MAX;
    while (got < len) {
        uint32_t want = len - got;
        if (chunk && want > next_ack - got) want = next_ack - got;
        if (!dst && want > sizeof junk) want = sizeof junk;
        int n = usb_serial_jtag_read_bytes(dst ? dst + got : junk, want, pdMS_TO_TICKS(RX_GAP_MS));
        if (n <= 0) {
            *got_out = got;
            return -1;
        }
        got += (uint32_t)n;
        if (chunk && got == next_ack && got < len) {
            reply("{\"hil\":\"c\",\"seq\":%" PRIu32 ",\"off\":%" PRIu32 "}", seq, got);
            next_ack += chunk;
        }
    }
    *got_out = got;
    return 0;
}

/* payload -> the slot; 0, or a reason */
static const char *decode(int codec, const uint8_t *src, uint32_t len, uint8_t *dst)
{
    switch (codec) {
    case HIL_CODEC_RAW:
        if (len != FRAME_BYTES) return "size";
        memcpy(dst, src, FRAME_BYTES);
        return NULL;
    case HIL_CODEC_ZLIB: {
        tinfl_init(s_inflate);
        size_t in = len, out = FRAME_BYTES;
        tinfl_status st = tinfl_decompress(s_inflate, src, &in, dst, dst, &out,
                                           TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
        if (st != TINFL_STATUS_DONE || out != FRAME_BYTES) return "decode";
        hil_unfilter_sub16(dst, APP_FRAME_W, APP_FRAME_H);
        return NULL;
    }
    case HIL_CODEC_JPEG: {
        jpeg_dec_config_t cfg = DEFAULT_JPEG_DEC_CONFIG();
        cfg.output_type = JPEG_PIXEL_FORMAT_RGB565_BE;   /* the camera's byte order */
        jpeg_dec_handle_t dec = NULL;
        /* opened per frame like the viewer's encoder: its ~10 KB work buffers prefer internal RAM */
        if (jpeg_dec_open(&cfg, &dec) != JPEG_ERR_OK) return "jpeg_open";
        jpeg_dec_io_t io;
        memset(&io, 0, sizeof io);
        io.inbuf = (uint8_t *)src;
        io.inbuf_len = (int)len;
        jpeg_dec_header_info_t info;
        const char *why = NULL;
        int out_len = 0;
        if (jpeg_dec_parse_header(dec, &io, &info) != JPEG_ERR_OK) why = "decode";
        else if (info.width != APP_FRAME_W || info.height != APP_FRAME_H) why = "size";
        else if (jpeg_dec_get_outbuf_len(dec, &out_len) != JPEG_ERR_OK || out_len != (int)FRAME_BYTES) why = "size";
        else {
            io.outbuf = dst;
            if (jpeg_dec_process(dec, &io) != JPEG_ERR_OK) why = "decode";
        }
        jpeg_dec_close(dec);
        return why;
    }
    default:
        return "codec";
    }
}

static void free_buffers(void)
{
    if (s_lock) xSemaphoreTake(s_lock, portMAX_DELAY);
    heap_caps_free(s_rx);
    heap_caps_free(s_slot);
    s_rx = s_slot = NULL;
    s_slot_ready = 0;
    if (s_lock) xSemaphoreGive(s_lock);
}

/* ---- console commands ------------------------------------------------------------------------ */
static void cmd_start(void)
{
    if (!usb_serial_jtag_is_driver_installed()) {
        reply("{\"hil\":\"error\",\"what\":\"the USB-serial-JTAG driver is not installed\"}");
        return;
    }
    if (!sync_objects()) {
        reply("{\"hil\":\"error\",\"what\":\"no semaphores\"}");
        return;
    }
    s_active = false;   /* a restart: the pipeline drops back to waiting while the state resets */
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_slot_ready = 0;
    if (!s_rx) s_rx = heap_caps_malloc(MAX_PAYLOAD, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    /* 16-byte aligned: the JPEG decoder's output */
    if (!s_slot) s_slot = heap_caps_aligned_alloc(16, FRAME_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_inflate) s_inflate = heap_caps_malloc(sizeof(tinfl_decompressor), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_line) s_line = heap_caps_malloc(HIL_RESULT_MAX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    const bool ok = s_rx && s_slot && s_inflate && s_line;
    xSemaphoreGive(s_lock);
    if (!ok) {
        free_buffers();
        reply("{\"hil\":\"error\",\"what\":\"out of PSRAM for the replay buffers\",\"need\":%u,\"psram_free\":%u}",
              (unsigned)(MAX_PAYLOAD + FRAME_BYTES), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        return;
    }
    xSemaphoreTake(s_ready, 0);   /* no stale "frame ready" from a previous replay */
    s_next_seq = 0;
    s_have_frame = false;
    s_first_pending = true;
    memset(&s_st, 0, sizeof s_st);
    (void)crc32((const uint8_t *)"", 0);   /* settles s_crc_rom for the reply */
    s_active = true;
    ESP_LOGI(TAG, "replay started: the pipeline takes frames from the USB console instead of the camera");
    reply("{\"hil\":\"start\",\"ok\":1,\"version\":%d,\"w\":%d,\"h\":%d,\"max_payload\":%u,\"codecs\":[\"raw\",\"zlib\",\"jpeg\"],"
          "\"crc\":\"%s\",\"next_seq\":0,\"psram_free\":%u}",
          HIL_PROTO_VERSION, APP_FRAME_W, APP_FRAME_H, (unsigned)MAX_PAYLOAD, s_crc_rom ? "rom" : "soft",
          (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static void cmd_status(void)
{
    reply("{\"hil\":\"status\",\"active\":%d,\"next_seq\":%" PRIu32 ",\"slot\":\"%s\",\"accepted\":%" PRIu32 ",\"taken\":%" PRIu32
          ",\"reported\":%" PRIu32 ",\"naks\":%" PRIu32 ",\"dups\":%" PRIu32 ",\"last_t_us\":%" PRId64 "}",
          s_active ? 1 : 0, s_next_seq, s_slot_ready ? "ready" : "empty", s_st.accepted, s_st.taken, s_st.reported, s_st.naks, s_st.dups,
          s_have_frame ? s_last_t_us : (int64_t)-1);
}

static void cmd_stop(void)
{
    const bool was = s_active;
    s_active = false;
    free_buffers();
    if (s_ready) xSemaphoreGive(s_ready);   /* wake a waiting hil_take_frame: it sees the replay ended */
    if (was) ESP_LOGI(TAG, "replay stopped after %" PRIu32 " frames: the camera again", s_st.accepted);
    const uint32_t n = s_st.accepted ? s_st.accepted : 1;
    reply("{\"hil\":\"stop\",\"ok\":1,\"was_active\":%d,\"accepted\":%" PRIu32 ",\"taken\":%" PRIu32 ",\"reported\":%" PRIu32
          ",\"naks\":%" PRIu32 ",\"dups\":%" PRIu32 ",\"timeouts\":%" PRIu32 ",\"crc_errors\":%" PRIu32 ",\"bytes\":%" PRIu64
          ",\"rx_us_mean\":%" PRIu64 ",\"dec_us_mean\":%" PRIu64 "}",
          was ? 1 : 0, s_st.accepted, s_st.taken, s_st.reported, s_st.naks, s_st.dups, s_st.timeouts, s_st.crc_errors, s_st.bytes,
          s_st.rx_us / n, s_st.dec_us / n);
}

static void nak(uint32_t seq, const char *why, uint32_t got)
{
    s_st.naks++;
    reply("{\"hil\":\"nak\",\"seq\":%" PRIu32 ",\"why\":\"%s\",\"got\":%" PRIu32 ",\"next_seq\":%" PRIu32 "}", seq, why, got, s_next_seq);
}

/* after a refusal: the rest of the payload and anything else in flight is discarded, then "ready" */
static void resync(void)
{
    drain_input();
    reply("{\"hil\":\"ready\",\"next_seq\":%" PRIu32 "}", s_next_seq);
}

static void cmd_frame(const char *line)
{
    hil_header_t h;
    if (hil_parse_header(line, &h) != 0) {
        nak(0, "header", 0);
        resync();
        return;
    }
    uint32_t got = 0;
    const bool dup = s_have_frame && h.seq + 1 == s_next_seq;
    const char *why = NULL;
    if (!s_active || !s_rx) why = "inactive";
    else if (h.len == 0 || h.len > MAX_PAYLOAD) why = "size";
    else if (!dup && h.seq != s_next_seq) why = "seq";
    else if (!dup && s_have_frame && h.t_us <= s_last_t_us) why = "time";
    if (why) {   /* refused before the payload: discard it */
        nak(h.seq, why, 0);
        if (h.len <= MAX_PAYLOAD) rx_payload(NULL, h.len, h.chunk, h.seq, &got);
        resync();
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    if (rx_payload(s_rx, h.len, h.chunk, h.seq, &got) != 0) {
        s_st.timeouts++;
        nak(h.seq, "timeout", got);
        resync();
        return;
    }
    const int64_t t1 = esp_timer_get_time();
    if (crc32(s_rx, h.len) != h.crc) {
        s_st.crc_errors++;
        nak(h.seq, "crc", got);
        resync();
        return;
    }
    if (dup) {   /* the PC missed our ack: acknowledge again, do not queue it twice */
        s_st.dups++;
        reply("{\"hil\":\"ack\",\"seq\":%" PRIu32 ",\"dup\":1,\"next_seq\":%" PRIu32 "}", h.seq, s_next_seq);
        return;
    }
    /* the slot: free once the pipeline has copied the previous frame */
    const int64_t tw = esp_timer_get_time();
    while (s_slot_ready && s_active && esp_timer_get_time() - tw < (int64_t)SLOT_WAIT_MS * 1000) xSemaphoreTake(s_empty, pdMS_TO_TICKS(50));
    if (!s_active || s_slot_ready) {
        /* busy: the pipeline is not taking replay frames (is the hook integrated?  HIL_INTEGRATION.md) */
        nak(h.seq, s_active ? "busy" : "inactive", got);
        resync();
        return;
    }
    const int64_t t2 = esp_timer_get_time();
    why = decode(h.codec, s_rx, h.len, s_slot);
    const int64_t t3 = esp_timer_get_time();
    if (why) {
        nak(h.seq, why, got);
        resync();
        return;
    }
    const uint32_t img_crc = crc32(s_slot, FRAME_BYTES);
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_slot_info.seq = h.seq;
    s_slot_info.t = (double)h.t_us * 1e-6;
    s_slot_info.first = s_first_pending ? 1 : 0;
    s_slot_info.rx_ms = (float)(t1 - t0) * 1e-3f;
    s_slot_info.dec_ms = (float)(t3 - t2) * 1e-3f;
    s_slot_ready = 1;
    xSemaphoreGive(s_lock);
    xSemaphoreGive(s_ready);
    s_first_pending = false;
    s_have_frame = true;
    s_last_t_us = h.t_us;
    s_next_seq = h.seq + 1;
    s_st.accepted++;
    s_st.bytes += h.len;
    s_st.rx_us += (uint64_t)(t1 - t0);
    s_st.dec_us += (uint64_t)(t3 - t2);
    reply("{\"hil\":\"ack\",\"seq\":%" PRIu32 ",\"t_us\":%" PRId64 ",\"rx_us\":%" PRId64 ",\"dec_us\":%" PRId64 ",\"wait_us\":%" PRId64
          ",\"img_crc\":\"%08" PRIx32 "\"}",
          h.seq, h.t_us, t1 - t0, t3 - t2, t2 - tw, img_crc);
}

int hil_console_line(char *line)
{
    if (!line || strncmp(line, "hil", 3) != 0) return 0;
    if (line[3] == 'f' && (line[4] == ' ' || line[4] == 0)) {
        cmd_frame(line);
        return 1;
    }
    if (line[3] != ' ' && line[3] != 0) return 0;
    const char *arg = line[3] ? line + 4 : "";
    while (*arg == ' ') arg++;
    if (!strncmp(arg, "start", 5)) cmd_start();
    else if (!strncmp(arg, "stop", 4)) cmd_stop();
    else if (!strncmp(arg, "status", 6) || !*arg) cmd_status();
    else reply("{\"hil\":\"error\",\"what\":\"usage: hil start|status|stop, hilf <seq> <t_us> <raw|zlib|jpeg> <len> <crc32> [chunk]\"}");
    return 1;
}

/* ---- the pipeline and the back end ------------------------------------------------------------ */
bool hil_active(void) { return s_active; }

double hil_clock(double fallback) { return s_active && s_st.taken ? s_clock : fallback; }

int hil_take_frame(camera_fb_t *dst, hil_frame_info_t *info, int timeout_ms)
{
    if (!s_active || !s_lock || !dst || !dst->buf) return -1;
    if (xSemaphoreTake(s_ready, pdMS_TO_TICKS(timeout_ms > 0 ? timeout_ms : 0)) != pdTRUE && !s_slot_ready) return -1;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    const bool ok = s_active && s_slot_ready && s_slot;
    if (ok) {
        memcpy(dst->buf, s_slot, FRAME_BYTES);
        dst->len = FRAME_BYTES;
        dst->width = APP_FRAME_W;
        dst->height = APP_FRAME_H;
        dst->format = PIXFORMAT_RGB565;
        const int64_t now = esp_timer_get_time();
        dst->timestamp.tv_sec = (time_t)(now / 1000000);
        dst->timestamp.tv_usec = (suseconds_t)(now % 1000000);
        if (info) *info = s_slot_info;
        s_clock = s_slot_info.t;
        s_slot_ready = 0;
        s_st.taken++;
    }
    xSemaphoreGive(s_lock);
    if (ok) xSemaphoreGive(s_empty);
    return ok ? 0 : -1;
}

void hil_report_frame(const hil_frame_info_t *info, const pipeline_result_t *res, const dms_output_t *out, const dms_config_t *cfg,
                      int gaze_ran, const float *gaze, float luma, float sharp, float gaze_ms, float core_ms, int bhv_ran, int bhv_margin,
                      int bhv_fired)
{
    if (!info || !res || !out || !cfg || !s_line) return;
    hil_result_t r;
    memset(&r, 0, sizeof r);
    r.seq = info->seq;
    r.t = info->t;
    r.face = res->face;
    r.tracked = res->tracked;
    r.ran_detector = res->ran_detector;
    r.presence = res->presence;
    r.landmarks = res->face ? res->landmarks : NULL;
    r.send_landmarks = 1;
    r.width = APP_FRAME_W;
    r.height = APP_FRAME_H;
    r.gaze_ran = gaze_ran;
    r.gaze = gaze_ran ? gaze : NULL;
    r.luma = luma;
    r.sharp = sharp;
    r.closed_p[0] = res->face ? res->closed_p[0] : NAN;
    r.closed_p[1] = res->face ? res->closed_p[1] : NAN;
    r.bhv_ran = bhv_ran;
    r.bhv_margin = bhv_margin;
    r.bhv_fired = bhv_fired;
    r.out = out;
    r.cfg = cfg;
    r.ms_detect = res->times.detect_ms;
    r.ms_crop = res->times.crop_ms;
    r.ms_face = res->times.face_ms;
    r.ms_eye = res->times.eye_ms;
    r.ms_gaze = gaze_ms;
    r.ms_core = core_ms;
    r.ms_rx = info->rx_ms;
    r.ms_dec = info->dec_ms;
    const size_t n = hil_format_result(s_line, HIL_RESULT_MAX, &r);
    if (n) out_bytes(s_line, n);
    else ESP_LOGW(TAG, "result line of seq %u did not fit its buffer", (unsigned)info->seq);
    s_st.reported++;
}
