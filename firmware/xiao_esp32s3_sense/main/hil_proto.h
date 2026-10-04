/* Hardware-in-the-loop dataset replay (hil.h): the portable C99 parts - the frame header line,
 * the codec names, the lossless codec's pixel filter and the per-frame result line - shared by the
 * firmware (hil.c) and the host twin (firmware/host/hil_host.c), host-tested by tests/test_hil.py
 * against tools/hil_proto.py (the PC side of the protocol).
 *
 * Wire protocol (host -> device lines end in a single '\n'; never "\r\n"):
 *
 *   hil start                      {"hil":"start","ok":1,"version":1,"w":640,"h":480,"max_payload":..,"codecs":[..],"next_seq":0,..}
 *   hil status                     {"hil":"status","active":1,"next_seq":N,"slot":"empty|ready",..}
 *   hil stop                       {"hil":"stop","ok":1,"frames":N,..}
 *   hilf <seq> <t_us> <codec> <len> <crc32 hex> [<chunk>]\n<len payload bytes>
 *        -> {"hil":"ack","seq":N,"t_us":..,"rx_ms":..,"dec_ms":..,"wait_ms":..,"img_crc":"%08x"}
 *        or {"hil":"nak","seq":N,"why":"crc|timeout|decode|size|seq|time|inactive|header","next_seq":N,..}
 *        with <chunk> > 0 the device also answers {"hil":"c","seq":N,"off":X} after every <chunk>
 *        payload bytes and the host sends the next chunk only then (stop-and-wait flow control).
 *   one result line per processed frame, from the back end:
 *        {"hil":"r","seq":N,"t":..,"face":1,...}   (hil_format_result)
 *
 * seq counts from 0 (or the "next_seq" a resumed run continues from); a frame whose seq is the last
 * accepted one is acknowledged again without being queued (a lost ack), any other seq is refused
 * with the expected one.  t_us is the dataset timestamp in microseconds, strictly increasing: the
 * engine's clock.  crc32 = zlib.crc32 of the payload as sent.
 *
 * Codecs (payload -> APP_FRAME_W x APP_FRAME_H RGB565, high byte first: the camera's format):
 *   raw   the frame itself (614,400 bytes at VGA)
 *   zlib  zlib stream (RFC 1950) of the frame after hil_filter_sub16 - lossless, ~5-7x smaller on
 *         dataset frames (tools/hil_proto.py encode_zlib)
 *   jpeg  baseline JPEG, decoded on the device by esp_new_jpeg straight to RGB565 (lossy) */
#ifndef HIL_PROTO_H
#define HIL_PROTO_H

#include <stddef.h>
#include <stdint.h>

#include "dms_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HIL_PROTO_VERSION 1

typedef enum { HIL_CODEC_RAW = 0, HIL_CODEC_ZLIB = 1, HIL_CODEC_JPEG = 2, HIL_CODEC_COUNT } hil_codec_t;

typedef struct {
    uint32_t seq;
    int64_t t_us;       /* dataset time, microseconds */
    int codec;          /* hil_codec_t */
    uint32_t len;       /* payload bytes that follow the line */
    uint32_t crc;       /* zlib crc32 of the payload */
    uint32_t chunk;     /* 0 = the payload in one go; else acknowledge every chunk bytes */
} hil_header_t;

/* "hilf <seq> <t_us> <codec> <len> <crc32 hex> [<chunk>]" (trailing spaces / CR tolerated) -> 0,
 * or -1 when malformed (h is then undefined). */
int hil_parse_header(const char *line, hil_header_t *h);
/* "raw" / "zlib" / "jpeg"; "?" for an unknown value. */
const char *hil_codec_name(int codec);
/* the codec of a name, -1 when unknown */
int hil_codec_from_name(const char *name);

/* The lossless codec's filter on a width x height frame of big-endian 16-bit pixels, in place:
 * every pixel but a row's first becomes (pixel - left neighbour) mod 2^16.  unfilter inverts it. */
void hil_filter_sub16(uint8_t *frame, int width, int height);
void hil_unfilter_sub16(uint8_t *frame, int width, int height);

/* zlib-compatible CRC-32 (fs_proto.c's bitwise one: the reference the device checks its ROM CRC against). */
uint32_t hil_crc32_soft(uint32_t crc, const void *data, size_t n);

/* What the back end made of one replayed frame. */
typedef struct {
    uint32_t seq;
    double t;                       /* the dataset time the engine ran at (s) */
    int face, tracked, ran_detector;
    float presence;
    const float *landmarks;         /* 478 x 3 normalized (x/W, y/H, z/W); NULL = none */
    int send_landmarks;             /* 1: append "lm" (see hil_format_result) */
    int width, height;              /* the frame size the landmarks are normalized to */
    int gaze_ran;
    const float *gaze;              /* the network's unit gaze (stored convention), NULL = none */
    float luma, sharp;              /* face-box image-quality statistics */
    float closed_p[2];              /* the eye model's P(closed), right / left eye; NaN = unknown (-> null) */
    int bhv_ran;                    /* the behaviour (phone at the ear) model ran on this frame */
    int bhv_margin;                 /* its phone_ear logit margin in output steps (q[1] - max other q) */
    int bhv_fired;                  /* the temporal rule fired on this frame (the engine's phone_handheld input) */
    const dms_output_t *out;        /* the engine's output for this frame */
    const dms_config_t *cfg;        /* zone names */
    float ms_detect, ms_crop, ms_face, ms_eye, ms_gaze, ms_core;   /* device timings (0 on the host twin) */
    float ms_rx, ms_dec;            /* receive / decode of this frame's payload */
} hil_result_t;

/* One JSON line (with '\n', NUL-terminated) for r into buf: returns its length, or 0 when cap is too
 * small (HIL_RESULT_MAX always suffices).  Keys:
 *   seq, t, face, pres, trk, det, q (TRACKING / HEAD_ONLY / LOST), mode, gaze_ran,
 *   gv [x,y,z] network unit gaze (stored convention) or null, g [yaw,pitch] engine gaze (deg),
 *   head [yaw,pitch,roll], hrel [yaw,pitch] head relative to the calibrated centre, rel [yaw,pitch]
 *   driver-relative gaze, zone, cat, cal (NONE / PROVISIONAL / CALIBRATED / LOW_CONFIDENCE), calp,
 *   cen [yaw,pitch], r, warm, open, closed, closure, perclos, fat [score,level,active], glance, vats,
 *   buf, sound, chime, crit, ev [event names], evt [[name,t,t_start,tier,audible,detail],..],
 *   luma, sharp, cp [P closed right, left] (null = unknown), bhv [ran, margin or null, fired],
 *   ms {det,crop,face,eye,gaze,core,rx,dec},
 *   lm (send_landmarks and a face): base64 of 478 x (x, y, z) little-endian int16 in 1/32 pixel
 *   (x * width * 32, y * height * 32, z * width * 32), saturated. */
#define HIL_RESULT_MAX 8192
size_t hil_format_result(char *buf, size_t cap, const hil_result_t *r);

#ifdef __cplusplus
}
#endif
#endif
