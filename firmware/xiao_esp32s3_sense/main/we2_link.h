/* The XIAO side of the WE2-XIAO link (dp_link v1, docs/LINK_PROTOCOL.md, docs/rewrite/ARCHITECTURE.md section 6):
 * everything that is not hardware access, so the host tests run it (tests/test_xiao_link.py).
 *
 *   receive   bytes -> dp_link stream decoder -> HELLO / FRAME / HEALTH / VIEW / LOG / ACK handlers
 *   HELLO     version and model hashes kept for the console; link version checked; the clock filter reset; the boot
 *             CONTROLs sent (SET_ORIENT, SET_LENS, RUN or PAUSE, VIEW_START while a view is on)
 *   FRAME     t_cap_us mapped to XIAO uptime (link_clock.h), then handed on with the mapped time
 *   HEALTH    kept (temp_c, fps_x10, err_flags); the overheat pause (80 / 70 C by default) from the HX6538 temperature;
 *             camera error from the err_flags mask; a newly locked orientation reported for NVS (not while a SET_ORIENT
 *             is queued or waits for its ACK: a HEALTH sent before the WE2 handled it still reports the old k); a fall in
 *             uptime_s (a WE2 reboot whose HELLO was lost) asks for a HELLO, as does a t_cap backstep in a FRAME
 *   VIEW      chunks reassembled (dp_view_rx_t) only while a view is on; a complete picture is handed on with the AIM
 *             record of the same frame_id (noted by the frame handler), or dropped and wiped when there is none
 *   CONTROL   one at a time, in order; acknowledged by ACK; resent with a new seq after WE2_CTL_ACK_US, at most
 *             WE2_CTL_TRIES sends; the result reported to the caller
 *   liveness  1 s without a valid FRAME = camera stall; 5 s = reset pulse request (WE2 RESETN); while paused (our PAUSE)
 *             any valid packet (HEALTH comes at 1 Hz) counts instead of a FRAME, so a pause is not a stall. The stall is
 *             measured from the last FRAME (or packet while paused) and the end of a pause only: a reset pulse restarts
 *             the reset timer, never the stall. While no FRAME comes back, each further pulse waits twice as long as the
 *             one before (5, 10, 20, 40, then every 60 s). A HELLO restarts the reset timer (a booting WE2 gets the full
 *             interval to its first FRAME). No pulse while a fresh HEALTH reports a camera-path error: the WE2 is up and
 *             retries its camera itself (T6: no reboot loop after one watchdog reset).
 *   state     the WE2's state is checked against the wanted one: a FRAME while the XIAO wants it paused sends PAUSE again;
 *             a fresh HEALTH with no FRAMEs while it should run sends RUN again; a VIEW chunk with no view on sends
 *             VIEW_STOP again (each at most once per WE2_FIX_US, and only when no such CONTROL is queued). A CONTROL that
 *             got no ACK is therefore not the end of it.
 *
 * Link version mismatch (LINK_PROTOCOL.md section 6, proposal (b)): bytes arrive, the decoder's ver errors keep growing
 * (at least WE2_MISMATCH_MIN_ERR since the first one, the last within WE2_MISMATCH_RECENT_US) and no packet passes for
 * WE2_MISMATCH_US, or a HELLO reports another link version. The XIAO then reports it (console, STATUS camera error) and
 * stops the reset pulses, which could not help. A valid packet with link version 1 clears it; so do WE2_MISMATCH_US with
 * no new ver error (a silent line is a stall again and leads to the reset pulse).
 *
 * Privacy (ARCHITECTURE.md section 8): no picture byte is logged; at every view stop the reassembler and the stream
 * decoder are wiped at once and again when the VIEW_STOP is acknowledged (after the last VIEW packet); chunks that
 * arrive while no view is on are refused (the decoder wipes them at the next call).
 *
 * Single context: every function is called from the link task only. Pure C99, no allocation. */
#ifndef WE2_LINK_H
#define WE2_LINK_H

#include <stddef.h>
#include <stdint.h>

#include "ble_view.h"   /* ble_view_aim_t: the AIM record the phone gets */
#include "dp_link.h"
#include "link_clock.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WE2_STALL_US 1000000LL      /* no valid FRAME for 1 s = camera stall (STATUS 6) */
#define WE2_RESET_US 5000000LL      /* 5 s = pulse WE2 RESETN */
#define WE2_MISMATCH_US 2000000LL   /* ver errors and no packet for 2 s = link version mismatch */
#define WE2_MISMATCH_MIN_ERR 3u     /* ... with at least this many ver errors since the first one */
#define WE2_MISMATCH_RECENT_US 1000000LL   /* ... the last of them at most this old (the count is still growing) */
#define WE2_RESET_MAX_US 60000000LL  /* the reset back-off: 5, 10, 20, 40 s between pulses, then this */
#define WE2_HEALTH_FRESH_US 3000000LL   /* a HEALTH older than this no longer sets camera error, holds back pulses or gives fps */
#define WE2_TEMP_FRESH_US 30000000LL    /* STATUS temp_c shows the last HEALTH's temperature at most this long */
#define WE2_TEMP_LOST_N 30u         /* this many unreadable temperatures in a row while overheated = camera error (still paused) */
#define WE2_FIX_US 1000000LL        /* the wanted state is sent again at most this often when the WE2 contradicts it */
#define WE2_CTL_ACK_US 250000LL     /* resend a CONTROL with no ACK after this */
#define WE2_CTL_TRIES 3             /* sends per CONTROL */
#define WE2_CTL_QUEUE 8
#define WE2_AIM_RING 16             /* AIM records kept for the pictures (frame_id keyed) */
#define WE2_VIEW_RATE 30u           /* pictures per second asked for (the vision board sets the BLE view's rate; its gate is 28 ms) */
#define WE2_VIEW_RATE_MID 12u       /* ... asked for instead when 30 is refused (an older dp_link: the encoder refuses it, or
                                     * the WE2 answers BAD_ARG), then */
#define WE2_VIEW_RATE_OLD 4u        /* ... this when 12 is refused too; each step once per vision-board boot (HELLO: 30 again) */
#define WE2_CTL_TIMEOUT 0xFFu       /* on_ctl_done status: no ACK after the last send */
#define WE2_HELLO_REQ_US 2000000LL  /* FRAMEs but no HELLO yet: ask again this often (the HELLO carries the capabilities) */

/* HEALTH err_flags that mean the camera path is broken (the WE2 app's DPV_ERR_*, docs/LINK_PROTOCOL.md section 5): bit 0
 * camera init, 1 camera stall, 3 NPU init, 5 a detector or landmark model missing, not as expected or failing its SHA-256,
 * 7 the detector or landmark model does not fit its arena, 18 NPU fault (Invokes failing frame after frame). Not bit 13
 * (gaze stage off: the front end still runs, head-only) and not bit 6 alone (its model also sets bit 5 when it matters).
 * tests/test_audit_fw.py pairs this mask with dpv_core.h. */
#define WE2_CAMERA_ERR_MASK 0x000400ABu
/* the subset for which the XIAO holds back its RESETN pulses: the WE2 retries its camera itself, or a reset cannot help (a
 * missing model, a too-small arena). Not bit 18: a stuck NPU sends no FRAMEs, and a RESETN pulse may bring it back. */
#define WE2_RESET_HOLD_MASK 0x000000ABu

/* reasons for PAUSE (the WE2 runs while none is set) */
#define WE2_PAUSE_OVERHEAT 0x01u
#define WE2_PAUSE_SLEEP 0x02u
#define WE2_PAUSE_CONSOLE 0x04u

typedef struct {
    void *user;
    /* one whole packet in one write (the receiver's quiet-line rule) */
    void (*write)(void *user, const uint8_t *buf, size_t n);
    void (*on_hello)(void *user, const dp_hello_t *h, int link_ok);
    /* a valid FRAME; t_us = its capture time in XIAO uptime microseconds */
    void (*on_frame)(void *user, const dp_frame_t *f, int64_t t_us);
    void (*on_health)(void *user, const dp_health_t *h);
    void (*on_log)(void *user, const char *text, size_t n);
    /* a CONTROL finished: DP_ACK_* status, or WE2_CTL_TIMEOUT after the last send */
    void (*on_ctl_done)(void *user, uint8_t op, uint8_t status, uint8_t sends);
    /* a complete aiming picture and the AIM record of its frame (both only for the duration of the call) */
    void (*on_picture)(void *user, const uint8_t *jpeg, size_t len, uint32_t frame_id, const ble_view_aim_t *aim, uint8_t orient_k);
    /* the WE2 locked a mount orientation that differs from the stored one, or an aiming stream set it back to auto
     * (DP_ORIENT_AUTO): store k in NVS */
    void (*on_orient)(void *user, uint8_t k);
    /* request a WE2 RESETN pulse now (the liveness rule); the reason is a short text for the log */
    void (*on_reset)(void *user, const char *why);
} we2_link_ops_t;

typedef struct {
    dp_control_t c;
    uint8_t sends;
    uint8_t seqs[WE2_CTL_TRIES];
    int64_t t_sent_us;
} we2_ctl_slot_t;

typedef struct {
    uint32_t frames, healths, hellos, logs, acks, views;
    uint32_t pictures, pictures_no_aim, view_refused;   /* complete pictures handed on / dropped for want of their AIM / chunks refused */
    uint32_t ctl_sent, ctl_retries, ctl_failed, ctl_dropped;   /* sends, resends, CONTROLs with no ACK, refused (queue full) */
    uint32_t bad_msgs;       /* valid packets whose message did not decode (wrong size, unknown type) */
    uint32_t resets;         /* RESETN pulses requested */
    uint32_t resets_held;    /* pulses held back because a fresh HEALTH reported a camera-path error (once per hold) */
    uint32_t stalls;         /* camera stalls entered */
    uint32_t state_fixes;    /* PAUSE / RUN / VIEW_STOP sent again because the WE2 contradicted the wanted state */
    uint32_t hello_reqs;     /* HELLO_REQ sent after a WE2 reboot seen without its HELLO (t_cap backstep, uptime fell) */
    uint32_t view_rate_fallbacks;   /* VIEW_START at WE2_VIEW_RATE refused (encoder or BAD_ARG): asked again at WE2_VIEW_RATE_OLD */
} we2_link_counts_t;

/* What the rest of the firmware reads (a snapshot; the glue copies it out of the link task). */
typedef struct {
    uint8_t hello_seen;      /* a HELLO or a FRAME arrived since boot (STATUS leaves 0 booting) */
    uint8_t stall;           /* camera stall: no valid FRAME for 1 s while running, or the WE2 silent while paused */
    uint8_t camera_err;      /* the last fresh HEALTH reports a camera-path error, or the temperature is lost while overheated */
    uint8_t temp_lost;       /* overheated and WE2_TEMP_LOST_N unreadable temperatures in a row */
    uint8_t reset_held;      /* the reset pulses are held back: a fresh HEALTH reports a camera-path error */
    uint8_t mismatch;        /* link version mismatch */
    uint8_t pause_reasons;   /* WE2_PAUSE_* */
    uint8_t overheated;      /* the HX6538 above the trip temperature (until below the clear temperature) */
    uint8_t view_on;         /* the view is requested (VIEW_START sent or queued) */
    uint8_t health_valid;    /* a HEALTH has arrived */
    dp_health_t health;      /* the last HEALTH */
    dp_hello_t hello;        /* the last HELLO (valid when hello_seen and hellos > 0) */
    int64_t last_frame_us;   /* XIAO uptime of the last valid FRAME (-1 none) */
    int64_t health_age_us;   /* age of the last HEALTH at the snapshot (-1 none) */
    int64_t clock_offset_us; /* the clock filter's offset (INT64_MIN: none) */
    uint32_t clock_resets;
    dp_rx_stats_t rx;        /* the decoder's counters */
    we2_link_counts_t n;
} we2_link_status_t;

typedef struct {
    we2_link_ops_t ops;
    dp_rx_t rx;
    dp_view_rx_t view;
    link_clock_t clock;
    uint8_t tx_seq;
    uint8_t tx_buf[DP_OVERHEAD + DP_CONTROL_MAX_LEN];
    /* CONTROL queue: slot[0] is the outstanding one when ctl_n > 0 and slot[0].sends > 0 */
    we2_ctl_slot_t ctl[WE2_CTL_QUEUE];
    uint8_t ctl_n;
    /* liveness */
    int64_t t_start_us, last_frame_us, last_packet_us, last_reset_us, pause_end_us, last_health_us, last_hello_us;
    uint8_t reset_level;        /* pulses since the last FRAME (the back-off) */
    uint8_t reset_held;
    int64_t first_ver_err_us;   /* when ver errors started with no packet since (-1 none) */
    int64_t last_ver_err_us;    /* the last new ver error (-1 none) */
    int64_t hello_req_us;       /* when the last HELLO_REQ was queued */
    uint32_t ver_err_seen;      /* the decoder's err_ver at the last check */
    uint32_t ver_err_base;      /* err_ver before the first ver error of the current run */
    uint8_t hello_seen, stall, mismatch, hello_mismatch, ver_mismatch;
    /* the wanted state sent again when the WE2 contradicts it */
    int64_t run_fix_us, view_fix_us;   /* last time (-1 none) */
    int64_t run_done_us;        /* the last RUN / PAUSE finished (ACK or no ACK) (-1 none) */
    uint32_t last_uptime_s;     /* the last HEALTH's uptime_s (a fall = the WE2 rebooted) */
    uint8_t temp_lost_n;        /* unreadable temperatures in a row while overheated */
    /* run state */
    uint8_t pause_reasons;      /* wanted */
    uint8_t run_sent;           /* 1 = RUN last queued, 0 = PAUSE last queued, 0xFF none yet */
    double overheat_c, overheat_clear_c;
    uint8_t overheated;
    /* configuration sent at every HELLO */
    uint8_t orient_k;           /* stored orientation 0-3, or DP_ORIENT_AUTO */
    uint8_t have_lens;
    dp_lens_t lens;
    /* view */
    uint8_t view_on;            /* wanted */
    uint8_t view_stopping;      /* a VIEW_STOP is not acknowledged yet */
    uint8_t view_rate;          /* the VIEW_START rate: WE2_VIEW_RATE, or WE2_VIEW_RATE_OLD after a refusal (until the next HELLO) */
    uint32_t aim_frame[WE2_AIM_RING];
    ble_view_aim_t aim[WE2_AIM_RING];
    uint8_t aim_valid[WE2_AIM_RING];
    uint8_t aim_orient[WE2_AIM_RING];   /* the orient_k of each AIM's FRAME (0-3; 0xFF unknown) */
    uint8_t aim_next;
    uint32_t rx_frame_id;               /* the FRAME being handed to on_frame, and its orient_k (for we2_link_note_aim) */
    uint8_t rx_orient_k;
    /* last messages */
    dp_hello_t hello;
    dp_health_t health;
    uint8_t health_valid;
    we2_link_counts_t n;
} we2_link_t;

/* Wipes the state; ops are copied. orient_k: the stored orientation (0-3) or DP_ORIENT_AUTO; lens: the lens record from
 * the settings, or NULL for the WE2's default; overheat_c / clear_c: the pause hysteresis (device.overheat_c, _clear_c).
 * Queues HELLO_REQ: a WE2 that has already heard a CONTROL from an earlier XIAO boot sends no HELLO by itself. */
void we2_link_init(we2_link_t *L, const we2_link_ops_t *ops, int64_t now_us, uint8_t orient_k, const dp_lens_t *lens, double overheat_c,
                   double overheat_clear_c);
/* Received bytes (the UART driver's buffer). */
void we2_link_rx(we2_link_t *L, int64_t now_us, const uint8_t *data, size_t n);
/* The line has been quiet (the UART receive timeout): the decoder's quiet-line rule. */
void we2_link_rx_idle(we2_link_t *L, int64_t now_us);
/* Timers: CONTROL resends, liveness, reset requests. Call at least every 100 ms. */
void we2_link_tick(we2_link_t *L, int64_t now_us);

/* Queue a CONTROL (0, or -1: queue full or invalid op / arguments). */
int we2_link_control(we2_link_t *L, int64_t now_us, const dp_control_t *c);
/* Set or clear a pause reason; RUN / PAUSE is queued when the wanted state changes. */
void we2_link_pause(we2_link_t *L, int64_t now_us, uint8_t reason, int on);
/* The aiming view requested by the phone (on) or ended (off): VIEW_START / VIEW_STOP, buffers wiped at every stop.
 * A start also sets the mount orientation back to auto (SET_ORIENT 255, reported through on_orient so NVS forgets the
 * stored k): aiming means the camera may have moved, and a locked k is never searched again on the WE2. VIEW_START is
 * sent again when a pause ends (the WE2 stops its view at every PAUSE). */
void we2_link_view(we2_link_t *L, int64_t now_us, int on);
/* Wipe every buffer that may hold picture bytes (the BLE view's stop, from any edge). */
void we2_link_view_wipe(we2_link_t *L);
/* The AIM record computed from the FRAME of frame_id (the frame handler, while the view is on); that FRAME's orient_k is
 * kept with it and handed to on_picture with the picture of the same frame_id. */
void we2_link_note_aim(we2_link_t *L, uint32_t frame_id, const ble_view_aim_t *aim);
/* A new stored orientation (console "we2 orient"): kept for the next HELLO and sent now. */
void we2_link_set_orient(we2_link_t *L, int64_t now_us, uint8_t k);
/* A reset pulse was made by hand (console "we2 reset"): the liveness clocks restart from now. */
void we2_link_note_reset(we2_link_t *L, int64_t now_us);

void we2_link_status(const we2_link_t *L, int64_t now_us, we2_link_status_t *st);

#ifdef __cplusplus
}
#endif
#endif
