/* The aiming stream (docs/BLE_PROTOCOL.md sections 3.4 and 3.5): the one way the camera picture leaves the board.  To the
 * setup hold's link (a setup stream), or to a paired phone while no setup hold lasts (a re-aim stream: the device plays the
 * camera-view sound at its start), while no connected phone reports the car moving or a drive, for at most
 * BLE_AIM_BUDGET_MS of aiming per boot (a button gesture or "ble pair" gives it again), the dashcam sends the vision board's
 * grey JPEG at most every BLE_VIEW_MIN_PERIOD_MS with at most BLE_VIEW_CREDITS images unacknowledged, cut into VIEW records
 * (a whole JPEG, or for a phone that asked for them with COMMAND 10 arg 3 a compact picture: the JPEG without the header
 * the phone already has), and the newest aim score in an AIM frame at most every BLE_AIM_PERIOD_MS.
 *
 * Pure C99 (no ESP-IDF, no logs): the stream's state, its gates (whose inputs the link core passes in), the image credits
 * and pacing, the records, the AIM pacing, the aiming budget, the stream's diagnostics, and the wipe of the image buffer
 * and the stored JPEG header at every stop.  The link core (ble_link.c) owns one, dispatches COMMAND 10 / 11 to it and
 * queues its AIM and VIEW_STATE frames; the device glue (ble_gatt.c) feeds it the vision board's pictures and drains its
 * records onto the VIEW characteristic, sealed in direction 3.  Nothing here is ever stored or logged: an image lives in the
 * caller's buffer, and the last whole picture's header in this struct, until the stream stops, which zeroes both. */
#ifndef BLE_VIEW_H_INCLUDED
#define BLE_VIEW_H_INCLUDED

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLE_AIM_BUDGET_MS 600000u      /* aiming per boot; given again only by the button's double press or 10-s hold, or "ble pair" */
#define BLE_AIM_MOVING_CMS 139u        /* 5 km/h: a fresh STATE with speed_valid at or above this refuses / stops it */
#define BLE_AIM_PERIOD_MS 200u         /* AIM frames at most this often (and at once when the face comes or goes) */
#define BLE_VIEW_STATE_FRESH_MS 3000u  /* the gates' STATE age (the phone sends STATE every 900 ms during setup) */
#define BLE_VIEW_GRACE_MS 5000u        /* a running stream rides out a stale own STATE (NO_STATE) or a camera gap (CAMERA)
                                        * this long before it stops; every other gate stops it at once (ble_view_tick) */
#define BLE_VIEW_W 160                 /* the picture: a 4 x 4 box mean of VGA (2 x 2 of QVGA), grey */
#define BLE_VIEW_H 120
#define BLE_VIEW_Q0 40                 /* JPEG quality (esp32-camera scale) at every stream start ... */
#define BLE_VIEW_Q_MIN 15              /* ... adapted toward BLE_VIEW_JPEG_TARGET within these */
#define BLE_VIEW_Q_MAX 60
#define BLE_VIEW_JPEG_TARGET 3072u
#define BLE_VIEW_MAX_JPEG 6144u        /* an image above this is dropped */
#define BLE_VIEW_MIN_PERIOD_MS 28u     /* a gate clearly below the vision board's 33 ms (30/s sets the rate); at or just above it aliases: 80 ms pictures, 83 ms gate = 6.2/s */
#define BLE_VIEW_CREDITS 4             /* images sent (or being sent) and not yet acknowledged (COMMAND 11); a picture that finds
                                        * none free waits in the buffer, where a newer one replaces it */
#define BLE_VIEW_ACK_WAIT_MS 1500u     /* an image unacknowledged this long after its last record counts as lost */
#define BLE_VIEW_ENCODE_WAIT_MS 1000u  /* an image the encoder never handed back is given up after this long */
#define BLE_VIEW_MIN_MTU 100u          /* 69 image bytes a record */
#define BLE_VIEW_MAX_MTU 511u          /* records sized for at most this MTU (a sealed record of 508 bytes) */
#define BLE_VIEW_HDR 8                 /* [kind 1][ver 1][frame u8][orient u8][total u16][offset u16] */
#define BLE_VIEW_ORIENT_KNOWN 0x80u    /* the orient byte: 0x80 | k (k = 0-3, the quarter turns the picture was made at), 0 unknown */
#define BLE_VIEW_REC_MAX (BLE_VIEW_MAX_MTU - 3u - 20u)   /* 488 = BLE_AUTH_VIEW_MAX */
#define BLE_VIEW_MSYS_FREE_MIN 10      /* device glue: records only while NimBLE keeps this many mbufs free ... */
#define BLE_VIEW_BURST 6               /* ... at most this many a link-task round, after every TX frame */
#define BLE_VIEW_KIND_JPEG 0x01        /* a record of a whole JPEG */
#define BLE_VIEW_KIND_COMPACT 0x02     /* a record of a compact picture: the JPEG without its header (total / offset: body bytes) */
#define BLE_VIEW_JPEG_HDR_MAX 1024u    /* a header (SOI up to the end of the SOS segment) longer than this goes whole */
#define BLE_VIEW_WHOLE_EVERY 16        /* compact stream: at least every 16th picture goes whole (a phone that lost the header) */
#define BLE_VIEW_FPS_RING 192          /* the acknowledgement times kept for the pictures-a-second of the last ... */
#define BLE_VIEW_FPS_WINDOW_MS 5000u   /* ... 5 s (the 28 ms gate allows at most 179 in 5 s) */

/* VIEW_STATE reasons, in docs/BLE_PROTOCOL.md section 3.5's table (the gates are checked in the order
 * NOT_ALLOWED, HOLD_ENDED, MTU, NO_STATE, DRIVE, MOVING, BUDGET, BUSY, CAMERA, MEMORY) */
enum {
    BLE_VIEW_R_OK = 0,           /* on; or stopped by COMMAND 10 arg 0 */
    BLE_VIEW_R_NOT_ALLOWED = 1,  /* a setup hold lasts and this is not its link (or its window was "Add another phone"
                                  * opened); or, with no hold, the link is not a paired phone */
    BLE_VIEW_R_MOVING = 2,       /* a fresh STATE reports speed_valid with BLE_AIM_MOVING_CMS or more */
    BLE_VIEW_R_DRIVE = 3,        /* a fresh STATE reports drive_active */
    BLE_VIEW_R_BUDGET = 4,       /* BLE_AIM_BUDGET_MS of aiming used */
    BLE_VIEW_R_BUSY = 5,         /* another link streams, or the USB viewer is on */
    BLE_VIEW_R_CAMERA = 6,       /* the camera is not delivering (paused, HIL, bench, camcheck, replay, overheat, error) */
    BLE_VIEW_R_MEMORY = 7,       /* the image buffer or the encoder could not be set up */
    BLE_VIEW_R_NO_STATE = 8,     /* the requesting link's own last STATE is older than BLE_VIEW_STATE_FRESH_MS */
    BLE_VIEW_R_HOLD_ENDED = 9,   /* the setup hold ended (committed or undone) */
    BLE_VIEW_R_MTU = 10,         /* the link's ATT MTU is below BLE_VIEW_MIN_MTU */
    BLE_VIEW_R_COUNT
};
/* COMMAND 10 arg: 1 start (whole pictures only), 3 start and the phone takes compact pictures; on a running stream either
 * switches the stream to its mode */
enum { BLE_VIEW_STOP = 0, BLE_VIEW_START = 1, BLE_VIEW_QUERY = 2, BLE_VIEW_START_COMPACT = 3 };
/* a stream's kind, fixed at its start: the setup hold's link, or a paired phone with no hold (BLE_DO_VIEW arg 1 / 2) */
enum { BLE_VIEW_KIND_SETUP = 1, BLE_VIEW_KIND_REAIM = 2 };

/* What the link core knows when it asks (for the requesting or the streaming link). */
typedef struct {
    int hold_live;       /* a setup hold lasts */
    int hold_link;       /* the link is the hold's link */
    int hold_command;    /* the hold was taken in a window COMMAND 3 ("Add another phone") opened */
    uint32_t hold_left_ms;
    int paired;          /* the link is a paired phone: authenticated, not ending, not a setup hold's provisional one */
    uint16_t mtu;        /* the link's ATT MTU */
    int own_fresh;       /* the link's own last STATE is younger than BLE_VIEW_STATE_FRESH_MS */
    int drive;           /* any authenticated link's fresh STATE has drive_active */
    int moving;          /* ... has speed_valid with speed_cms >= BLE_AIM_MOVING_CMS */
    uint32_t budget_gen; /* ble_link_budget_gen: a change gives the whole budget again */
} ble_view_gates_t;

/* The newest aim result (the AIM frame's fields, docs/BLE_PROTOCOL.md section 3.1) */
typedef struct {
    uint8_t seq, score, hint, flags, iod;
    int8_t yaw, pitch;
} ble_view_aim_t;
#define BLE_AIM_F_FACE 0x01
#define BLE_AIM_F_IN_FRAME 0x02
#define BLE_AIM_F_GOOD 0x04

typedef struct {
    uint32_t starts, stops, refused[BLE_VIEW_R_COUNT], ended[BLE_VIEW_R_COUNT];   /* ended[reason]: stops by reason */
    uint32_t images, records, bytes, acks, lost, dropped, aims;
    uint32_t whole, compact, hdr_saved;   /* images sent whole / compact, the header bytes the compact ones left out */
    uint32_t replaced;                    /* pictures a newer one replaced before their first record */
} ble_view_stats_t;

/* One stream's diagnostics (the current one, or the last one after its stop): counts only, nothing of a picture.  offered:
 * pictures the vision board handed over (ble_view_begin_frame) while on; gated: of those, refused by the BLE_VIEW_MIN_PERIOD_MS
 * gate; busy: refused because the buffer's image was being sent (its records waiting for NimBLE: the radio); taken: copied in;
 * replaced: taken over a waiting one; credit_waits: images that waited for a free credit; sent: images whose last record
 * NimBLE took; whole_b / compact_b: their record data bytes; ack_ms_sum / ack_n: from the last record to COMMAND 11 */
typedef struct {
    uint32_t t0, t1;        /* start; stop (t1 valid when !on) */
    uint16_t mtu;
    uint32_t offered, gated, busy, taken, replaced, credit_waits, sent, acked, lost;
    uint32_t whole, compact, whole_b, compact_b, records, hdr_saved, ack_ms_sum, ack_n;
} ble_view_run_t;

/* ble_view_run_info: the run's means and rates */
typedef struct {
    ble_view_run_t r;
    int on;
    uint32_t dur_ms;
    uint32_t whole_mean_b, compact_mean_b;   /* data bytes a picture */
    uint32_t rec_x10;                        /* records a picture x 10 */
    uint32_t ack_ms_mean;
    uint32_t fps5_x10, fps_x10;              /* acknowledged pictures a second x 10: the last 5 s, the whole stream */
} ble_view_run_info_t;

typedef struct {
    int on;
    int conn;               /* the streaming link's handle, -1 off */
    unsigned unacked;       /* images sent (or being sent) and not acknowledged */
    uint32_t used_ms;       /* aiming used of BLE_AIM_BUDGET_MS */
    uint32_t left_s;        /* VIEW_STATE left_s now (for the streaming link) */
} ble_view_info_t;

typedef struct {
    uint8_t on, frame, encoding, img_ready, img_started, aim_new, aim_sent, last_face, have_capture;
    uint8_t compact;        /* the phone takes compact pictures (COMMAND 10 arg 3) */
    uint8_t force_whole;    /* the next picture goes whole (a whole one lost, the mode switched to compact) */
    uint8_t since_whole;    /* pictures sent compact since the last whole one */
    uint8_t img_kind;       /* the image being sent: BLE_VIEW_KIND_JPEG or _COMPACT (decided at its first record) */
    uint8_t img_waited;     /* the waiting image found no free credit (counted once) */
    uint8_t last_stop;      /* the reason of the last stop (BLE_VIEW_R_*) */
    uint8_t kind;           /* BLE_VIEW_KIND_* of the stream on (or the last one) */
    uint16_t conn, mtu;
    uint32_t acct_ms, used_ms, gen, last_capture_ms, encode_ms, last_aim_ms, token, enc_token;
    uint8_t *img;           /* the caller's image buffer (PSRAM on the device), at least BLE_VIEW_MAX_JPEG bytes */
    size_t img_cap;
    uint16_t img_len, img_off, pend_len;
    uint16_t img_base;      /* where the records' data starts: 0 whole, the header's length compact */
    uint16_t hdr_len;       /* the last whole picture's header (ble_view_jpeg_header_len), 0 none; wiped at every stop */
    uint8_t hdr[BLE_VIEW_JPEG_HDR_MAX];
    uint8_t img_frame, pend_frame, img_orient;   /* img_orient: the image's orient byte (BLE_VIEW_ORIENT_KNOWN | k, or 0) */
    uint8_t transient;      /* a running stream's NO_STATE or CAMERA gate failing since transient_ms (BLE_VIEW_GRACE_MS) */
    uint32_t transient_ms;
    struct { uint8_t used, done, frame, kind; uint32_t at; } unacked[BLE_VIEW_CREDITS];
    int device_camera, device_usb, device_memory;
    ble_view_aim_t aim;
    ble_view_stats_t st;
    ble_view_run_t run;
    uint32_t ack_at[BLE_VIEW_FPS_RING];   /* the run's acknowledgement times, a ring */
    uint16_t ack_head, ack_count;
} ble_view_t;

void ble_view_init(ble_view_t *V, uint8_t *img, size_t img_cap);
/* The device's part of the gates: the camera delivering, the USB viewer on, the encoder set up */
void ble_view_set_device(ble_view_t *V, int camera_ok, int usb_busy, int memory_ok);
/* The first failing gate for conn (BLE_VIEW_R_*, BLE_VIEW_R_OK when it may stream); streaming: conn is the streaming link
 * (inside its BLE_VIEW_GRACE_MS of a failing NO_STATE or CAMERA it is answered by the gates behind those two) */
int ble_view_reason(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g);
/* VIEW_STATE left_s in whole seconds: the budget left, capped by the hold's time left while a hold lasts (0 for a setup
 * stream whose hold has ended) */
uint32_t ble_view_left_s(ble_view_t *V, uint32_t now, const ble_view_gates_t *g);
/* Start on conn: BLE_VIEW_R_OK (on, or already on for conn) or the reason it was refused (counted); a setup stream while
 * a hold lasts, else a re-aim stream (ble_view_kind) */
int ble_view_start(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g);
/* The same with the mode: compact 1 (COMMAND 10 arg 3) lets pictures go compact, 0 (arg 1) sends whole pictures only; a
 * start on the stream already on for conn switches it to that mode (an image already being sent finishes as it began) */
int ble_view_start_mode(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g, int compact);
/* Stop (no-op when off): the image buffer is zeroed, the credits and the AIM dropped; returns 1 when it was on */
int ble_view_stop(ble_view_t *V, uint32_t now, int reason);
/* Timers (the link core's tick): budget accounting and the images' acknowledgement waits.  Returns the reason the stream
 * must stop now (the gates for its link), or BLE_VIEW_R_OK.  NO_STATE and CAMERA stop it only once they have failed for
 * BLE_VIEW_GRACE_MS in a row (a late STATE, a vision-board stall); every other gate, checked also while one of those two
 * fails, stops it at once. */
int ble_view_tick(ble_view_t *V, uint32_t now, const ble_view_gates_t *g);
int ble_view_on(const ble_view_t *V);
int ble_view_kind(const ble_view_t *V);   /* BLE_VIEW_KIND_* of the stream on (or the last one), 0 before any */
int ble_view_conn(const ble_view_t *V);   /* -1 off */
void ble_view_set_mtu(ble_view_t *V, uint16_t conn, uint16_t mtu);
/* COMMAND 11: that image is complete or given up (an unknown number is ignored) */
void ble_view_ack(ble_view_t *V, uint32_t now, uint8_t frame);

/* --- images (the device glue) --- */
/* 1 when the stream wants a picture now: on, the encoder idle, the buffer's image not being sent (an image waiting for a
 * credit is replaced by the newer one) and BLE_VIEW_MIN_PERIOD_MS since the last capture */
int ble_view_wants_frame(const ble_view_t *V, uint32_t now);
/* The vision board offers a picture: a non-zero token for ble_view_put_image when it is wanted, else 0 (counted in the
 * run's offered, and gated or busy) */
uint32_t ble_view_begin_frame(ble_view_t *V, uint32_t now);
/* The encoder's JPEG (copied into the image buffer), or jpeg NULL / len 0 when it dropped it: the image's frame number
 * (1-255; a picture that replaces a waiting one takes its number), 0 when it was dropped, too long, or not this stream's
 * (token).  Whole or compact is decided at its first record (ble_view_next). */
int ble_view_put_image(ble_view_t *V, uint32_t now, uint32_t token, const uint8_t *jpeg, size_t len);
/* The same with the picture's orientation: k = 0-3 (the quarter turns of the FRAME the picture was made from), any other
 * value unknown; every record of the image carries it (byte 3: BLE_VIEW_ORIENT_KNOWN | k, or 0) */
int ble_view_put_image_k(ble_view_t *V, uint32_t now, uint32_t token, const uint8_t *jpeg, size_t len, int k);
/* The next VIEW record for the streaming link (its length, 0 none) and *conn; it stays the next one until ble_view_sent.
 * An image's first record takes a credit (none free: 0, the image waits) and decides its kind: compact when the phone takes
 * them, its header parses (ble_view_jpeg_header_len) and equals the last whole picture's byte for byte, fewer than
 * BLE_VIEW_WHOLE_EVERY - 1 compact ones went since that one and nothing forces a whole one; else whole (its header kept) */
int ble_view_next(ble_view_t *V, uint32_t now, uint8_t *out, size_t cap, uint16_t *conn);
/* NimBLE took that record (ok 1: the next one follows; the image's acknowledgement wait starts at its last) or refused it
 * (ok 0: the same record is offered again, sealed with a new counter) */
void ble_view_sent(ble_view_t *V, uint32_t now, int ok);

/* --- aim --- */
/* The newest aim result (the back end, every frame while on); 1 when an AIM is due now (the face came or went) */
int ble_view_put_aim(ble_view_t *V, uint32_t now, const ble_view_aim_t *a);
/* 1 and *a when an AIM frame is due: a result newer than the last sent, BLE_AIM_PERIOD_MS after the last or at once when the
 * face changed */
int ble_view_aim_due(ble_view_t *V, uint32_t now, ble_view_aim_t *a);

void ble_view_info(ble_view_t *V, uint32_t now, const ble_view_gates_t *g, ble_view_info_t *info);
/* The current (or last) stream's diagnostics, with its means and its pictures a second (now: the end of the window) */
void ble_view_run_info(const ble_view_t *V, uint32_t now, ble_view_run_info_t *o);

/* --- pure helpers --- */
/* The length of a JPEG's header: from FF D8, segments FF xx len_hi len_lo ... up to and including the SOS (FF DA) segment,
 * whose 2-byte length gives its end.  0 when it does not parse (another marker where a segment starts, a marker without a
 * length, a length below 2, the image ending first), when it is longer than BLE_VIEW_JPEG_HDR_MAX, or when no body byte
 * follows it */
size_t ble_view_jpeg_header_len(const uint8_t *jpeg, size_t len);
/* The next JPEG quality after an image of len bytes (overflow: the encoder ran out of room): over BLE_VIEW_MAX_JPEG or
 * overflow -15 (the image is dropped), over BLE_VIEW_JPEG_TARGET -8, under 60 % of it +4, clamped to Q_MIN..Q_MAX */
int ble_view_quality(int q, size_t len, int overflow);
/* Box-mean grey downscale of a big-endian RGB565 frame (w x h, w = 4 x 160 or 2 x 160, h = w * 3 / 4) into
 * BLE_VIEW_W x BLE_VIEW_H bytes of luma ((77 r + 150 g + 29 b) >> 8, as image_quality.c); 0, or -1 for another size */
int ble_view_downscale(const uint8_t *rgb565_be, int w, int h, uint8_t *gray);
/* The AIM frame's score byte for an aim score (0-1; NaN 0): floor(100 x score), 0-100, held on the good flag's side of
 * ceil(100 x good_score), so the byte is at or above it exactly when score >= good_score (the flag and the GOOD hint) */
uint8_t ble_view_score_byte(double score, double good_score);

#ifdef __cplusplus
}
#endif
#endif
