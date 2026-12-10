/*
 * dp_link: the link between the vision board (WE2) and the XIAO ESP32-S3, version 1.
 *
 * Contract: docs/rewrite/ARCHITECTURE.md section 6. Wire format: docs/LINK_PROTOCOL.md.
 * Python twin: dms/dp_link.py (same rules, tested against this code by tests/test_dp_link.py).
 *
 * C99, no heap, no dependency beyond <stdint.h>, <stddef.h> and <string.h>. Every message is written and read
 * field by field in little-endian order, so struct padding and host byte order never reach the wire.
 *
 * Wire frame (called a "packet" in this API, so it is not confused with the FRAME message):
 *   A5 5A | ver u8 (=1) | type u8 | seq u8 | len u16 LE (<= 1024) | payload[len] | crc u16 LE
 *   crc = CRC-16/CCITT-FALSE over ver..payload.
 */
#ifndef DP_LINK_H
#define DP_LINK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- framing constants ---- */
#define DP_LINK_VERSION 1u
#define DP_SYNC0 0xA5u
#define DP_SYNC1 0x5Au
#define DP_HDR_LEN 7u                 /* sync(2) ver type seq len(2) */
#define DP_CRC_LEN 2u
#define DP_OVERHEAD (DP_HDR_LEN + DP_CRC_LEN)
#define DP_MAX_PAYLOAD 1024u
#define DP_MAX_PACKET (DP_MAX_PAYLOAD + DP_OVERHEAD)   /* 1033 */

/* ---- message types ---- */
#define DP_T_HELLO 0x01u    /* WE2 -> XIAO */
#define DP_T_FRAME 0x02u    /* WE2 -> XIAO */
#define DP_T_HEALTH 0x03u   /* WE2 -> XIAO */
#define DP_T_VIEW 0x04u     /* WE2 -> XIAO */
#define DP_T_LOG 0x05u      /* WE2 -> XIAO */
#define DP_T_ACK 0x06u      /* WE2 -> XIAO */
#define DP_T_CONTROL 0x81u  /* XIAO -> WE2 */

/* ---- exact payload sizes ---- */
#define DP_HELLO_LEN 36u
#define DP_FRAME_LEN 171u
#define DP_HEALTH_LEN 23u
#define DP_VIEW_HDR_LEN 8u
#define DP_VIEW_CHUNK_MAX 1000u
#define DP_VIEW_MAX_BYTES 6144u
#define DP_ACK_LEN 2u
#define DP_LOG_MAX DP_MAX_PAYLOAD

/* ---- return codes (decoders and encoders) ---- */
#define DP_OK 0
#define DP_E_TYPE (-1)   /* packet type does not match the decoder */
#define DP_E_LEN (-2)    /* payload length wrong for this message */
#define DP_E_RANGE (-3)  /* a field is out of its allowed range */
#define DP_E_OP (-4)     /* unknown CONTROL op */
#define DP_E_BUF (-5)    /* caller buffer too small, or payload over 1024 bytes */
#define DP_E_ORDER (-6)  /* VIEW chunk out of order or not matching the picture being collected */

/* ---- CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no final xor. check("123456789") = 0x29B1 ---- */
#define DP_CRC_INIT 0xFFFFu
uint16_t dp_crc16_update(uint16_t crc, const uint8_t *data, size_t n);
uint16_t dp_crc16(const uint8_t *data, size_t n);

/* ---- packet encoder ----
 * dp_packet_encode writes a whole packet into out (payload may overlap out, it is moved safely).
 * dp_packet_finish completes a packet whose payload the caller already wrote at out + DP_HDR_LEN.
 * Both return the packet length, or 0 if len > 1024 or cap < len + 9. */
size_t dp_packet_encode(uint8_t *out, size_t cap, uint8_t type, uint8_t seq, const uint8_t *payload, size_t len);
size_t dp_packet_finish(uint8_t *out, size_t cap, uint8_t type, uint8_t seq, size_t len);

/* ---- wipe ----
 * dp_wipe overwrites n bytes with zeros through a volatile pointer, so the compiler cannot drop it. Use it for every
 * buffer that held aiming-picture bytes: the WE2 wipes its JPEG buffer and the packet buffer it passed to
 * dp_view_encode_chunk at VIEW_STOP (ARCHITECTURE.md section 8: picture buffers are wiped at every stop). */
void dp_wipe(void *p, size_t n);

/* ---- streaming decoder ----
 * Feed every received byte with dp_rx_push, then call dp_rx_poll until it returns 0:
 *
 *     dp_rx_push(&rx, b);
 *     while (dp_rx_poll(&rx, &pkt)) handle(&pkt);
 *
 * Rules (contract section 6): scan for A5 5A; read ver (must be 1), type, seq, len (must be <= 1024); wait for the
 * payload and the CRC; on any error (bad ver, bad len, bad CRC) restart the scan at the byte after the failed sync,
 * so bytes already buffered are scanned again and a real packet hidden behind a false sync is still found. One
 * failure can therefore uncover more than one packet, which is why dp_rx_poll is called in a loop.
 *
 * Rules for the caller (both firmware tracks):
 * - One context only. dp_rx_push, dp_rx_poll, dp_rx_idle and dp_rx_reset share the buffer, and dp_rx_push may move
 *   it. Call them all from the same task (for example the task that drains the UART driver's FIFO or DMA buffer);
 *   never call dp_rx_push from a UART interrupt while a task polls. The decoder has no locks.
 * - pkt.payload points into the decoder. It stays valid until the next dp_rx_* call on the same decoder; that call
 *   also wipes the packet's bytes. Copy what you need first.
 * - No picture bytes stay behind: every byte the decoder is done with is overwritten with zeros (a returned packet at
 *   the next call, skipped bytes at once), and dp_rx_reset wipes the whole buffer. The XIAO still calls dp_rx_reset
 *   (together with dp_view_rx_reset) at every view stop, after the last VIEW packet, so a half-received chunk is
 *   wiped too.
 *
 * dp_rx_idle (quiet-line rule; receiver only, the wire format does not change): call it when the line has been quiet
 * for a while (suggested: 2 ms, about 180 byte times at 921600) and dp_rx_pending() is non-zero, then poll again.
 * If the candidate at the head of the buffer is still incomplete, it fails it (counted in err_timeout) so the
 * buffered bytes after its sync are scanned again. A candidate that is already complete is left for dp_rx_poll, so
 * calling dp_rx_idle before dp_rx_poll never loses a packet. If bytes are still pending afterwards, the next quiet
 * period calls it again. Without it a false sync with a large len (for example in boot noise) would hold back a short
 * packet that follows it until about 1 KB more bytes arrive.
 * - Measure the quiet time from the arrival of the last byte on the wire: the UART's receive-timeout or idle-line
 *   event (WE2: UART DMA with idle detection; XIAO: the ESP-IDF driver's RX timeout, UART_RX_TOUT). Never derive it
 *   from gaps in task scheduling or FIFO delivery: a late task would then see a "quiet" line inside a packet that is
 *   still arriving and fail it.
 * - The sender must write each packet in one piece (one DMA transfer or one uart_write_bytes call) so the line is
 *   never quiet inside a packet for longer than the idle time. A packet with such a pause is failed (by design). */
typedef struct {
    uint8_t ver;
    uint8_t type;
    uint8_t seq;
    uint16_t len;
    const uint8_t *payload;
} dp_pkt_t;

typedef struct {
    uint32_t packets;      /* valid packets returned */
    uint32_t err_ver;      /* sync followed by ver != 1 (growing with no packets: link version mismatch, see LINK_PROTOCOL.md section 6) */
    uint32_t err_len;      /* len > 1024 */
    uint32_t err_crc;      /* CRC mismatch */
    uint32_t err_timeout;  /* candidates failed by dp_rx_idle */
    uint32_t skipped;      /* bytes dropped while hunting for a sync */
} dp_rx_stats_t;

typedef struct {
    uint8_t buf[DP_MAX_PACKET];
    uint16_t head;       /* first unconsumed byte */
    uint16_t tail;       /* one past the last buffered byte */
    uint16_t consumed;   /* length of the packet last returned by dp_rx_poll, dropped at the next call */
    dp_rx_stats_t stats;
} dp_rx_t;

void dp_rx_init(dp_rx_t *rx);   /* wipes the buffer and clears the statistics */
void dp_rx_reset(dp_rx_t *rx);  /* drops and wipes buffered bytes, keeps the statistics */
void dp_rx_push(dp_rx_t *rx, uint8_t byte);
int dp_rx_poll(dp_rx_t *rx, dp_pkt_t *out);   /* 1 = *out holds a valid packet, 0 = need more bytes */
void dp_rx_idle(dp_rx_t *rx);                 /* fails the head candidate only if it is still incomplete */
size_t dp_rx_pending(const dp_rx_t *rx);      /* bytes buffered and not yet decided */

/* ---- messages ----
 * For each message: _pack writes the payload (returns its length, or 0 if cap is too small), _unpack reads a
 * payload (DP_OK or a DP_E_ code), _encode writes a whole packet (returns its length or 0), _decode checks the
 * packet type and unpacks. Floats are IEEE-754 binary32; their bit patterns are carried unchanged (NaN = invalid). */

/* HELLO 0x01: at boot, then every 1 s until a CONTROL arrives. 36 bytes. */
#define DP_HASH_LEN 8u
#define DP_CAP_GAZE 0x00000001u     /* gaze model present */
#define DP_CAP_VIEW 0x00000002u     /* aiming picture (VIEW) available */
#define DP_CAP_ORIENT 0x00000004u   /* automatic mount-orientation search */
#define DP_CAP_LENS 0x00000008u     /* accepts SET_LENS */
#define DP_CAP_AIM_FAST 0x00000010u /* while VIEW runs: detector-only aiming frames (DP_FF_AIM) and a square picture */
#define DP_CAP_MOTION 0x00000020u   /* every FRAME that is not an aiming frame carries the scene-motion level (DP_FF_MOTION_*) */
typedef struct {
    uint8_t fw_major, fw_minor, fw_patch;
    uint8_t link_ver;                       /* DP_LINK_VERSION */
    uint8_t hash_det[DP_HASH_LEN];          /* first 8 bytes of SHA-256 of the detector model */
    uint8_t hash_lm[DP_HASH_LEN];           /* landmark model */
    uint8_t hash_gaze[DP_HASH_LEN];         /* gaze model */
    uint16_t img_w, img_h;                  /* camera frame size, px */
    uint32_t caps;                          /* DP_CAP_* bits; others 0 */
} dp_hello_t;

/* FRAME 0x02: one per processed camera frame. 171 bytes. Field order is the contract's. */
#define DP_FF_FACE 0x0001u
#define DP_FF_GAZE 0x0002u
#define DP_FF_HEAD_R 0x0004u
#define DP_FF_EYE_OK_R 0x0008u
#define DP_FF_EYE_OK_L 0x0010u
#define DP_FF_LID 0x0020u
#define DP_FF_R_DROWSY 0x0040u
#define DP_FF_HEAD_PITCH 0x0080u
#define DP_FF_DET_RAN 0x0100u
#define DP_FF_IR 0x0200u
#define DP_FF_GAZE_RAN 0x0400u
#define DP_FF_MIRRORED 0x0800u
#define DP_FF_AIM 0x1000u        /* a detector-only aiming frame (sent while VIEW runs, DP_CAP_AIM_FAST): no landmarks, lids,
                                  * gaze or head angles; face_box, lm_box, eye_px, iod_px and the roll come from the face
                                  * detector. Never given to the engine. */
#define DP_FF_MOTION_SHIFT 13    /* bits 13-14: the scene-motion level 0-3 of this frame against the last one, measured on
                                  * the picture outside the driver (0 none, 3 strong); read only with DP_FF_MOTION_OK */
#define DP_FF_MOTION_MASK 0x6000u
#define DP_FF_MOTION_OK 0x8000u  /* the scene-motion level is valid (DP_CAP_MOTION; clear on the first frame after a start,
                                  * a pause, an orientation change or an aiming stream, and on every aiming frame) */
typedef struct {
    uint32_t frame_id;
    uint64_t t_cap_us;        /* WE2 capture time */
    uint16_t flags;           /* DP_FF_* */
    float gaze[3];            /* camera frame: x right, y down, z away from the camera */
    float ray[3];
    float head_R[9];          /* row-major */
    float lid[2];             /* subject right, left */
    float resid;
    float r_drowsy;
    float head_pitch_deg;
    float face_box[4];        /* x0, y0, x1, y1 px */
    float eye_px[2];
    float iod_px;
    float head_ypr_deg[3];
    float lm_box[4];          /* normalised */
    float mar;
    float presence;
    float det_score;
    uint8_t face_luma;
    uint8_t scene_luma;
    uint8_t orient_k;
    uint16_t img_w, img_h;
    uint16_t proc_ms;
} dp_frame_t;

/* HEALTH 0x03: 1 Hz. 23 bytes. Model times in units of 0.1 ms. */
typedef struct {
    int8_t temp_c;
    uint16_t fps_x10;
    uint16_t t_det_x10, t_lm_x10, t_gaze_x10;
    uint32_t frames_dropped;
    uint32_t err_flags;
    uint8_t orient_k;
    uint8_t orient_locked;
    uint32_t uptime_s;
} dp_health_t;

/* VIEW 0x04: one chunk of the aiming picture (greyscale 4:3 JPEG, <= 6144 bytes in total).
 * 8-byte header + 1..1000 data bytes. data points into the payload on decode (no copy). */
typedef struct {
    uint16_t pic_id;
    uint8_t chunk;            /* 0 .. nchunks-1 */
    uint8_t nchunks;          /* >= 1 */
    uint32_t frame_id;        /* the frame whose FRAME carries the AIM inputs */
    uint16_t data_len;        /* 1 .. 1000 */
    const uint8_t *data;
} dp_view_t;

/* LOG 0x05: plain text, not NUL-terminated on the wire, 0..1024 bytes. text points into the payload on decode. */
typedef struct {
    uint16_t len;
    const char *text;
} dp_log_t;

/* ACK 0x06: answer to a CONTROL. */
#define DP_ACK_OK 0u
#define DP_ACK_UNKNOWN_OP 1u
#define DP_ACK_BAD_ARG 2u
#define DP_ACK_BUSY 3u
typedef struct {
    uint8_t ack_seq;          /* seq of the CONTROL packet being answered */
    uint8_t status;           /* DP_ACK_* */
} dp_ack_t;

/* CONTROL 0x81: op u8, then the op's arguments. */
#define DP_OP_RUN 1u
#define DP_OP_PAUSE 2u
#define DP_OP_VIEW_START 3u      /* rate u8: pictures per second, 1..30 */
#define DP_OP_VIEW_STOP 4u
#define DP_OP_SET_ORIENT 5u      /* k u8: 0..3, or 255 = auto */
#define DP_OP_SET_LENS 6u        /* fx, fy, cx, cy, k1, k2 f32 for the 640x480 frame */
#define DP_OP_RESET_TRACKER 7u
#define DP_OP_HELLO_REQ 8u
#define DP_VIEW_RATE_MAX 30u
#define DP_ORIENT_AUTO 255u
#define DP_CONTROL_MAX_LEN 25u
typedef struct {
    float fx, fy, cx, cy, k1, k2;
} dp_lens_t;
typedef struct {
    uint8_t op;
    uint8_t view_rate;        /* VIEW_START only */
    uint8_t orient_k;         /* SET_ORIENT only */
    dp_lens_t lens;           /* SET_LENS only: all finite, fx > 0, fy > 0 */
} dp_control_t;
size_t dp_control_len(uint8_t op);   /* payload length for op, 0 if the op is unknown */

size_t dp_hello_pack(const dp_hello_t *m, uint8_t *p, size_t cap);
int dp_hello_unpack(const uint8_t *p, size_t len, dp_hello_t *m);
size_t dp_hello_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_hello_t *m);
int dp_hello_decode(const dp_pkt_t *pkt, dp_hello_t *m);

size_t dp_frame_pack(const dp_frame_t *m, uint8_t *p, size_t cap);
int dp_frame_unpack(const uint8_t *p, size_t len, dp_frame_t *m);
size_t dp_frame_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_frame_t *m);
int dp_frame_decode(const dp_pkt_t *pkt, dp_frame_t *m);

size_t dp_health_pack(const dp_health_t *m, uint8_t *p, size_t cap);
int dp_health_unpack(const uint8_t *p, size_t len, dp_health_t *m);
size_t dp_health_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_health_t *m);
int dp_health_decode(const dp_pkt_t *pkt, dp_health_t *m);

size_t dp_view_pack(const dp_view_t *m, uint8_t *p, size_t cap);           /* 0 also if the chunk fields are invalid */
int dp_view_unpack(const uint8_t *p, size_t len, dp_view_t *m);
size_t dp_view_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_view_t *m);
int dp_view_decode(const dp_pkt_t *pkt, dp_view_t *m);

size_t dp_log_pack(const dp_log_t *m, uint8_t *p, size_t cap);
int dp_log_unpack(const uint8_t *p, size_t len, dp_log_t *m);
size_t dp_log_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_log_t *m);
int dp_log_decode(const dp_pkt_t *pkt, dp_log_t *m);

size_t dp_ack_pack(const dp_ack_t *m, uint8_t *p, size_t cap);
int dp_ack_unpack(const uint8_t *p, size_t len, dp_ack_t *m);
size_t dp_ack_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_ack_t *m);
int dp_ack_decode(const dp_pkt_t *pkt, dp_ack_t *m);

size_t dp_control_pack(const dp_control_t *m, uint8_t *p, size_t cap);     /* 0 also for an unknown op or bad args */
int dp_control_unpack(const uint8_t *p, size_t len, dp_control_t *m);    /* DP_E_OP, DP_E_LEN or DP_E_RANGE on error */
size_t dp_control_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_control_t *m);
int dp_control_decode(const dp_pkt_t *pkt, dp_control_t *m);
uint8_t dp_control_ack_status(int unpack_rc);   /* maps a dp_control_unpack result to DP_ACK_* */

/* ---- VIEW sender helpers ----
 * A picture of n bytes (1..6144) is sent as ceil(n / 1000) chunks; chunk i carries bytes [1000 i, min(n, 1000 (i+1))). */
uint8_t dp_view_nchunks(size_t jpeg_len);   /* 0 if jpeg_len is 0 or over 6144 */
size_t dp_view_encode_chunk(uint8_t *out, size_t cap, uint8_t seq, uint16_t pic_id, uint32_t frame_id,
                            const uint8_t *jpeg, size_t jpeg_len, uint8_t chunk);

/* ---- VIEW reassembler (XIAO side) ----
 * Rules: chunk 0 starts a picture (an unfinished one is dropped); every next chunk must carry the same pic_id,
 * nchunks and frame_id and the next chunk number, else the picture is dropped; the total may not pass 6144 bytes;
 * the picture is complete after chunk nchunks-1. A dropped picture is wiped at once. dp_view_rx_reset wipes the
 * whole buffer (call it on every view stop). A completed picture stays until dp_view_rx_release (which wipes it) or
 * the next push. dp_view_rx_push returns 1 when a picture is complete, 0 when the chunk was taken, or a negative
 * DP_E_ code when the chunk was refused (the picture being collected, if any, is then dropped). */
typedef struct {
    uint8_t buf[DP_VIEW_MAX_BYTES];
    uint16_t len;
    uint16_t pic_id;
    uint32_t frame_id;
    uint8_t nchunks;
    uint8_t next_chunk;
    uint8_t state;            /* 0 idle, 1 collecting, 2 complete */
    uint32_t completed;       /* pictures completed */
    uint32_t dropped;         /* pictures (or stray chunks) dropped */
} dp_view_rx_t;

void dp_view_rx_init(dp_view_rx_t *v);    /* wipes and clears the counters */
void dp_view_rx_reset(dp_view_rx_t *v);   /* wipes, keeps the counters */
int dp_view_rx_push(dp_view_rx_t *v, const dp_view_t *chunk);
const uint8_t *dp_view_rx_picture(const dp_view_rx_t *v, size_t *len, uint32_t *frame_id, uint16_t *pic_id);  /* NULL unless complete */
void dp_view_rx_release(dp_view_rx_t *v);

#ifdef __cplusplus
}
#endif

#endif /* DP_LINK_H */
