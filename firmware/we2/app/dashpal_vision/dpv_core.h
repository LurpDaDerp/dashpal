/*
 * dashpal_vision core: everything between the platform (camera, UART, NPU, JPEG, temperature, watchdog) and the link,
 * written as portable C so the host tests drive exactly the code that runs on the WE2.
 *
 *   - dp_link receive: bytes from the UART receive ring -> dp_rx decoder (resyncs after the XIAO's ROM boot text, quiet-line
 *     rule with DPV_RX_IDLE_US) -> CONTROL handling -> ACK.
 *   - CONTROL ops: RUN, PAUSE (camera and NPU idle), VIEW_START / VIEW_STOP (picture buffers and queued VIEW packets wiped),
 *     SET_ORIENT, SET_LENS, RESET_TRACKER, HELLO_REQ. VIEW_START puts the pipeline in aim mode (dpv_pipe.h: detector only,
 *     DP_FF_AIM FRAMEs, square picture; HELLO caps DP_CAP_AIM_FAST); VIEW_STOP and PAUSE end it (the quarter-turn lock rule,
 *     the tracker reset).
 *   - transmit: HELLO at boot and every 1 s until a CONTROL arrives; FRAME per processed frame; VIEW chunks right after the
 *     FRAME of the same frame; HEALTH at 1 Hz (mean detector, landmark and gaze times over the second); LOG (rate-limited),
 *     including a per-stage timing line every DPV_TIMING_LOG_MS (dpv_core_timing_line); ACK.
 *   - pipeline stall watchdog: running and no camera frame for DPV_STALL_MS = camera stall (error flag, camera restart);
 *     after DPV_STALL_RESTARTS failed restarts the main loop stops feeding the hardware watchdog, which resets the chip,
 *     but only once: after that reset (wdt_reset_allowed = 0, set by dpv_main.c from the reset marker) the app stays up
 *     with DPV_ERR_CAM_INIT set and retries the camera every DPV_STALL_SLOW_RETRY_MS, so a dead camera cannot make a
 *     reboot loop. A frame clears DPV_ERR_CAM_INIT.
 *   - CONTROL latency: CONTROLs are handled in dpv_core_poll, between frames (handling them inside a frame is not safe:
 *     a PAUSE + RUN pair would restart the capture into the frame the pipeline is reading). An ACK therefore waits for the
 *     rest of the current frame (estimate 170-240 ms with the detector, a second detector while searching, the landmark
 *     model, the CPU front end and up to DPV_JPEG_TIMEOUT_MS of JPEG wait) plus the packets queued before it (at most 15
 *     slots of 1033 B at 92 kB/s, about 170 ms; usually a FRAME and up to 7 VIEW chunks, about 80 ms). The XIAO resends a
 *     CONTROL after 250 ms (we2_link.h WE2_CTL_ACK_US) up to 3 times and accepts the ACK of any of its sends
 *     (we2_link.c, DP_T_ACK), so a CONTROL fails only without an ACK within about 750 ms. Every op is idempotent, so a
 *     resend handled twice is harmless. All these times are estimates until measured on the board.
 *
 * Threading on the WE2: every function here runs in the main loop, except that the UART interrupts touch the TX queue's
 * consumer side and the RX ring's producer side only (see dpv_linkio.h).
 */
#ifndef DPV_CORE_H
#define DPV_CORE_H

#include <stdint.h>

#include "dp_link.h"
#include "dpv_linkio.h"
#include "dpv_pipe.h"
#include "dpv_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/* HEALTH err_flags (WE2-defined). "state" bits stay set while the condition lasts; "event" bits are set when something
 * happened since the previous HEALTH and are cleared once reported. */
enum {
    DPV_ERR_CAM_INIT = 1u << 0,       /* state: camera or datapath initialisation failed */
    DPV_ERR_CAM_STALL = 1u << 1,      /* event: running and no frame for DPV_STALL_MS */
    DPV_ERR_CAM_DMA = 1u << 2,        /* event: xDMA / datapath abnormal interrupt, or a frame-ready nobody asked for */
    DPV_ERR_NPU_INIT = 1u << 3,       /* state: Ethos-U55 initialisation failed */
    DPV_ERR_NPU_INVOKE = 1u << 4,     /* event: a model Invoke failed */
    DPV_ERR_MODEL = 1u << 5,          /* state: a model is missing at its flash address or its I/O is not as expected */
    DPV_ERR_MODEL_HASH = 1u << 6,     /* state: a model's SHA-256 differs from the build's models_info.h */
    DPV_ERR_ARENA = 1u << 7,          /* state: AllocateTensors failed (arena too small) */
    DPV_ERR_JPEG = 1u << 8,           /* event: aiming-picture encode failed or timed out */
    DPV_ERR_TX_FULL = 1u << 9,        /* event: a packet was dropped because the transmit queue was full */
    DPV_ERR_RX_OVERFLOW = 1u << 10,   /* event: receive ring overflow */
    DPV_ERR_CAM_RESTART = 1u << 11,   /* event: the stall watchdog restarted the camera */
    DPV_ERR_TEMP = 1u << 12,          /* state: temperature sensor not readable */
    DPV_ERR_GAZE_OFF = 1u << 13,      /* state: the gaze stage is off (a gaze graph missing, its I/O not as in
                                       * gaze_manifest.json, or its arena use over the limit; gaze_runner.h) */
    DPV_ERR_LINK_RX = 1u << 14,       /* event: dp_link receive errors (ver, len, CRC, timeout) or UART line errors */
    DPV_ERR_WDT_RESET = 1u << 15,     /* state: this boot follows the stall watchdog's deliberate hardware-watchdog reset
                                       * (marker in the AON register APP Used1, dpv_main.c); no further reset this run */
    DPV_ERR_RX_REARM = 1u << 16,      /* event: the UART receive path had to be armed again (failed arm or UART error) */
    DPV_ERR_NPU_FAULT = 1u << 18,     /* state: DPV_NPU_FAULT_FRAMES frames in a row had a failed detector or landmark
                                       * Invoke (no FRAME is sent for such a frame); a frame whose Invokes succeed clears
                                       * it. The XIAO counts it as a camera-path error (STATUS 6) but keeps its RESETN
                                       * rule: with no FRAMEs it pulses RESETN after 5 s */
    DPV_ERR_RESET_RUNNING = 1u << 17  /* state: this boot follows a reset while the app was running that was not the
                                       * stall watchdog's (hardware watchdog after a hang, or a RESETN pulse), not a
                                       * power-up; the XIAO knows its own RESETN pulses */
};
#define DPV_ERR_EVENT_MASK                                                                                              \
    (DPV_ERR_CAM_STALL | DPV_ERR_CAM_DMA | DPV_ERR_NPU_INVOKE | DPV_ERR_JPEG | DPV_ERR_TX_FULL | DPV_ERR_RX_OVERFLOW |     \
     DPV_ERR_CAM_RESTART | DPV_ERR_LINK_RX | DPV_ERR_RX_REARM)

typedef struct {
    void *ctx;
    uint64_t (*now_us)(void *ctx);                /* monotonic microseconds since boot */
    void (*tx_kick)(void *ctx);                   /* a packet was queued: start the UART DMA if it is idle */
    void (*lock)(void *ctx);                      /* interrupts off (queue edits shared with the UART interrupt) */
    void (*unlock)(void *ctx);
    int (*camera_run)(void *ctx, int on);         /* 1 = stream, 0 = sensor and datapath stopped; 0 on success */
    int (*camera_restart)(void *ctx);             /* stall recovery; 0 on success */
    void (*release_frame)(void *ctx);             /* the camera buffer is free: start the next capture */
    dpv_jpeg_encode_fn jpeg_encode;               /* NULL = no aiming picture */
    int (*temp_c)(void *ctx, int8_t *out);        /* 0 on success */
    void (*console)(void *ctx, const char *s);    /* debug console (WE2 UART0 / host stdout), may be NULL */
    void (*dma_wiped)(void *ctx, void *p, uint32_t n);   /* a DMA buffer was wiped by the CPU (WE2: D-cache clean), may be NULL */
} dpv_platform_t;

typedef struct {
    dpv_txslot_t *tx_slots;   /* DPV_TXQ_SLOTS */
    uint8_t *rx_buf;          /* DPV_RX_RING_BYTES */
    uint8_t *aim_src;         /* DPV_AIM_SRC_BYTES */
    uint8_t *jpeg;            /* DPV_JPEG_BUF_BYTES */
} dpv_core_mem_t;

typedef struct {
    dpv_platform_t plat;
    dpv_txq_t txq;
    dpv_rxring_t rx;
    dp_rx_t dec;
    dpv_view_t view;
    dpv_pipe_t *pipe;
    dp_hello_t hello;
    /* control state */
    uint8_t running;
    uint8_t control_seen;
    uint32_t controls, acks;
    /* timers */
    uint32_t t_boot_ms, t_next_hello_ms, t_next_health_ms;
    /* health */
    uint32_t win_frames, t_win_ms;
    uint32_t frames_processed, frames_dropped;
    uint32_t err_state, err_events;
    uint32_t rx_err_seen, rx_overflow_seen, tx_dropped_seen;
    uint16_t fps_x10;
    /* stall watchdog */
    uint32_t t_last_frame_ms, t_last_restart_ms, stall_restarts;
    uint8_t wdt_feed;
    uint8_t wdt_reset_allowed;   /* 1 at init; 0 after a boot that follows the stall watchdog's reset (dpv_main.c); 1 again
                                  * once frames still arrive DPV_WDT_REARM_MS after boot (a later, unrelated lockup may
                                  * use it; a camera dead after the reset never gets there, so no reset loop) */
    uint32_t fe_fail_run;        /* frames in a row with a failed detector or landmark Invoke (DPV_ERR_NPU_FAULT) */
    /* log */
    uint32_t t_last_log_ms, logs_dropped;
    /* per-stage timing: capture wait clock and the 10 s timing LOG (dpv_pipe.h DPV_ST_*) */
    uint32_t t_frame_end_us, t_next_timing_ms;
    uint8_t have_frame_end;
    dpv_stage_stats_t last_timing;   /* the window the last timing LOG reported (tests) */
    /* last HEALTH, for tests */
    dp_health_t last_health;
#if defined(DPV_CONSOLE) && DPV_CONSOLE
    dp_frame_t last_fr;   /* the last frame's FRAME fields (console: injected-face results) */
    uint32_t last_pic_len;   /* JPEG bytes of the picture sent with the last frame, 0 = none (console 'aim' report) */
#endif
} dpv_core_t;

void dpv_core_init(dpv_core_t *c, const dpv_platform_t *plat, const dpv_core_mem_t *mem, dpv_pipe_t *pipe,
                   const uint8_t hash_det[8], const uint8_t hash_lm[8], const uint8_t hash_gaze[8]);
/* Current time in ms (from plat.now_us). */
uint32_t dpv_core_ms(const dpv_core_t *c);
/* Called once after init (sends the first HELLO and a boot LOG). */
void dpv_core_start(dpv_core_t *c);
/* One camera frame is ready: run the pipeline and queue FRAME (+ VIEW chunks). */
void dpv_core_on_frame(dpv_core_t *c, dpv_camframe_t *f);
/* Main-loop service: receive, controls, timers, watchdog. Returns 1 if the hardware watchdog may be fed. */
int dpv_core_poll(dpv_core_t *c);
/* A camera frame was skipped (could not be processed). */
void dpv_core_frame_dropped(dpv_core_t *c);
/* Error reporting from the platform. */
void dpv_core_set_err(dpv_core_t *c, uint32_t bits);     /* state bits */
void dpv_core_clear_err(dpv_core_t *c, uint32_t bits);
void dpv_core_event(dpv_core_t *c, uint32_t bits);       /* event bits */
/* Recompute the HELLO capabilities and the gaze-off error bit after the gaze stage was (re)initialised. */
void dpv_core_refresh_caps(dpv_core_t *c);
/* Format the timing LOG line of a stage window (dpv_pipe.h) into buf; returns its length. */
int dpv_core_timing_line(const dpv_stage_stats_t *s, uint32_t window_ms, char *buf, int cap);
/* LOG packet (rate-limited, truncated to DPV_LOG_MAX_CHARS) and console line. */
void dpv_core_log(dpv_core_t *c, const char *text);
/* UART receive interrupt hook. */
static inline void dpv_core_rx_isr(dpv_core_t *c, uint8_t b, uint32_t now_us)
{
    dpv_rxring_push(&c->rx, b, now_us);
}

#ifdef __cplusplus
}
#endif

#endif /* DPV_CORE_H */
