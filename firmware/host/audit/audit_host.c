/* Host checks of the audit fixes that live in firmware C outside the engine (docs/rewrite/tracks/AUDIT.md). Built and run by
 * tests/test_audit_fw.py; each case prints "ok <name>" or "FAIL <name>: ...", and the exit code is the number of failures.
 *
 *   err_mask_pairs_with_we2_bits   WE2_CAMERA_ERR_MASK / WE2_RESET_HOLD_MASK (XIAO) against the WE2's DPV_ERR_* (dpv_core.h)
 *   gaze_off_is_not_camera_error   a HEALTH with only bit 13 (gaze stage off) and head-only FRAMEs: no camera error
 *   npu_fault_is_camera_error      bit 18 is a camera error, but the RESETN rule stays armed
 *   models_hash_before_load        dpv_models.c: a mismatching model is never loaded; gaze failures give no bit 5 / 7
 *   locked_k_needs_a_long_roll     dpv_orient.c: a locked k does not move on a 1.2 s roll, only after DPV_ORIENT_ROLL_LOCKED_MS
 *   uart_drain_survives_lost_event uart_drain.c: one dropped UART event loses no FRAME
 *   engine_clock_never_backwards   engine_clock.c: FRAME and tick outputs keep one increasing time base
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dp_link.h"
#include "dpv_config.h"
#include "dpv_core.h"
#include "dpv_models.h"
#include "dpv_orient.h"
#include "dpv_tflm.h"
#include "engine_clock.h"
#include "uart_drain.h"
#include "we2_link.h"

static int g_fail;
#define CHECK(name, cond, ...)                         \
    do {                                               \
        if (cond) {                                    \
            printf("ok %s\n", name);                   \
        } else {                                       \
            printf("FAIL %s: ", name);                 \
            printf(__VA_ARGS__);                       \
            printf("\n");                              \
            g_fail++;                                  \
        }                                              \
    } while (0)

/* ------------------------------------------------------------------ masks */
static void err_mask_pairs_with_we2_bits(void)
{
    const uint32_t cam = DPV_ERR_CAM_INIT | DPV_ERR_CAM_STALL | DPV_ERR_NPU_INIT | DPV_ERR_MODEL | DPV_ERR_ARENA | DPV_ERR_NPU_FAULT;
    const uint32_t hold = DPV_ERR_CAM_INIT | DPV_ERR_CAM_STALL | DPV_ERR_NPU_INIT | DPV_ERR_MODEL | DPV_ERR_ARENA;
    CHECK("err_mask_pairs_with_we2_bits",
          WE2_CAMERA_ERR_MASK == cam && WE2_RESET_HOLD_MASK == hold && !(WE2_CAMERA_ERR_MASK & DPV_ERR_GAZE_OFF) &&
              !(WE2_CAMERA_ERR_MASK & DPV_ERR_MODEL_HASH) && !(WE2_CAMERA_ERR_MASK & DPV_ERR_NPU_INVOKE),
          "camera mask 0x%08X (want 0x%08X), hold mask 0x%08X (want 0x%08X)", (unsigned)WE2_CAMERA_ERR_MASK, (unsigned)cam,
          (unsigned)WE2_RESET_HOLD_MASK, (unsigned)hold);
}

/* ------------------------------------------------------------------ XIAO link with a given HEALTH */
static void w_write(void *u, const uint8_t *b, size_t n) { (void)u; (void)b; (void)n; }
static int g_frames, g_resets;
static void w_frame(void *u, const dp_frame_t *f, int64_t t) { (void)u; (void)f; (void)t; g_frames++; }
static void w_reset(void *u, const char *why) { (void)u; (void)why; g_resets++; }

/* 10 s of HEALTH with err_flags each second; send_frames: head-only FRAMEs at 5 fps. Returns the final status. */
static void run_link(uint32_t err_flags, int send_frames, we2_link_status_t *st)
{
    static we2_link_t L;
    we2_link_ops_t ops;
    memset(&ops, 0, sizeof ops);
    ops.write = w_write;
    ops.on_frame = w_frame;
    ops.on_reset = w_reset;
    we2_link_init(&L, &ops, 0, DP_ORIENT_AUTO, NULL, 80.0, 70.0);
    uint8_t buf[DP_MAX_PACKET];
    uint8_t seq = 0;
    dp_hello_t h;
    memset(&h, 0, sizeof h);
    h.link_ver = DP_LINK_VERSION;
    h.img_w = 640;
    h.img_h = 480;
    h.caps = DP_CAP_VIEW | DP_CAP_ORIENT | DP_CAP_LENS;
    we2_link_rx(&L, 1000, buf, dp_hello_encode(buf, sizeof buf, seq++, &h));
    int64_t t = 1000;
    uint32_t id = 0;
    g_frames = g_resets = 0;
    for (int s = 0; s < 10; ++s) {
        for (int i = 0; i < 5; ++i) {
            t += 200000;
            if (send_frames) {
                dp_frame_t f;
                memset(&f, 0, sizeof f);
                f.frame_id = id++;
                f.t_cap_us = (uint64_t)t;
                f.flags = DP_FF_FACE | DP_FF_HEAD_R;
                f.img_w = 640;
                f.img_h = 480;
                we2_link_rx(&L, t, buf, dp_frame_encode(buf, sizeof buf, seq++, &f));
            }
            we2_link_tick(&L, t);
        }
        dp_health_t hh;
        memset(&hh, 0, sizeof hh);
        hh.temp_c = 45;
        hh.fps_x10 = 50;
        hh.err_flags = err_flags;
        hh.uptime_s = (uint32_t)(s + 1);
        we2_link_rx(&L, t, buf, dp_health_encode(buf, sizeof buf, seq++, &hh));
        we2_link_tick(&L, t);
    }
    we2_link_status(&L, t, st);
}

static void gaze_off_is_not_camera_error(void)
{
    we2_link_status_t st;
    run_link(DPV_ERR_GAZE_OFF, 1, &st);
    CHECK("gaze_off_is_not_camera_error", !st.camera_err && !st.reset_held && !st.stall, "camera_err %u reset_held %u stall %u",
          st.camera_err, st.reset_held, st.stall);
}

static void npu_fault_is_camera_error(void)
{
    we2_link_status_t st;
    run_link(DPV_ERR_NPU_FAULT, 0, &st);   /* the WE2 sends no FRAME for a frame whose Invokes failed */
    CHECK("npu_fault_is_camera_error", st.camera_err && !st.reset_held && st.stall && g_resets >= 1,
          "camera_err %u reset_held %u stall %u resets %d", st.camera_err, st.reset_held, st.stall, g_resets);
}

/* ------------------------------------------------------------------ WE2 model bring-up */
typedef struct {
    int bad_hash[4], load_rc[4], loads[4];
} mm_t;

static int mm_hash(void *u, int which, uint8_t out[32])
{
    mm_t *m = (mm_t *)u;
    memset(out, which + 1, 32);
    if (m->bad_hash[which]) out[0] ^= 0xFF;
    return 0;
}

static int mm_load(void *u, int which)
{
    mm_t *m = (mm_t *)u;
    m->loads[which]++;
    return m->load_rc[which];
}

static uint32_t mm_run(mm_t *m, uint8_t loaded[4])
{
    uint8_t want[4][32], out8[4][8];
    for (int i = 0; i < 4; ++i) memset(want[i], i + 1, 32);
    dpv_models_ops_t ops = {mm_hash, mm_load, m};
    return dpv_models_bringup(&ops, (const uint8_t(*)[32])want, 4, DPV_MODEL_GAZE_A, out8, loaded);
}

static void models_hash_before_load(void)
{
    uint8_t loaded[4];
    mm_t a;
    memset(&a, 0, sizeof a);
    a.bad_hash[DPV_MODEL_LMK] = 1;
    const uint32_t e1 = mm_run(&a, loaded);
    const int ok1 = a.loads[DPV_MODEL_LMK] == 0 && !loaded[DPV_MODEL_LMK] && (e1 & DPV_ERR_MODEL) && (e1 & DPV_ERR_MODEL_HASH) &&
                    loaded[DPV_MODEL_DET] && loaded[DPV_MODEL_GAZE_A];
    mm_t b;
    memset(&b, 0, sizeof b);
    b.load_rc[DPV_MODEL_GAZE_A] = DPV_TFLM_ALLOC;   /* a gaze graph does not fit: only the gaze stage goes off */
    b.bad_hash[DPV_MODEL_GAZE_B] = 1;
    const uint32_t e2 = mm_run(&b, loaded);
    const int ok2 = (e2 & (DPV_ERR_ARENA | DPV_ERR_MODEL)) == 0 && (e2 & DPV_ERR_MODEL_HASH) && b.loads[DPV_MODEL_GAZE_B] == 0 &&
                    dpv_models_over_limit_err(DPV_MODEL_GAZE_A, DPV_MODEL_GAZE_A) == 0 &&
                    dpv_models_over_limit_err(DPV_MODEL_DET, DPV_MODEL_GAZE_A) == DPV_ERR_ARENA;
    mm_t c;
    memset(&c, 0, sizeof c);
    c.load_rc[DPV_MODEL_DET] = DPV_TFLM_ALLOC;
    const uint32_t e3 = mm_run(&c, loaded);
    CHECK("models_hash_before_load", ok1 && ok2 && (e3 & DPV_ERR_ARENA), "landmark mismatch: loads %d err 0x%X; gaze: err 0x%X; det alloc err 0x%X",
          a.loads[DPV_MODEL_LMK], (unsigned)e1, (unsigned)e2, (unsigned)e3);
}

/* ------------------------------------------------------------------ WE2 orientation */
static void locked_k_needs_a_long_roll(void)
{
    const float r65 = 65.0f * 3.14159265f / 180.0f;
    dpv_orient_t o;
    dpv_orient_init(&o, 0);
    dpv_orient_set(&o, 0, 0);   /* SET_ORIENT 0 from the XIAO's NVS: locked */
    int knew = -1;
    uint32_t t;
    for (t = 0; t <= 1400 && knew < 0; t += 200) knew = dpv_orient_roll(&o, r65, t);
    const int short_ok = knew < 0;
    for (; t <= DPV_ORIENT_ROLL_LOCKED_MS + 400u && knew < 0; t += 200) knew = dpv_orient_roll(&o, r65, t);
    const int long_ok = knew == 1;
    dpv_orient_t u;   /* not locked (boot, auto): the 1 s rule */
    dpv_orient_init(&u, 0);
    int ku = -1;
    for (t = 0; t <= 1400 && ku < 0; t += 200) ku = dpv_orient_roll(&u, r65, t);
    CHECK("locked_k_needs_a_long_roll", short_ok && long_ok && ku == 1, "locked: 1.2 s %s, long hold -> %d; unlocked -> %d",
          short_ok ? "kept" : "moved", knew, ku);
}

/* ------------------------------------------------------------------ XIAO UART drain */
static uint8_t g_ring[1 << 16];
static size_t g_rh, g_rt;
static dp_rx_t g_rx;
static int g_rx_frames;

static int p_buffered(void *u, size_t *n) { (void)u; *n = g_rt - g_rh; return 0; }
static int p_read(void *u, uint8_t *b, size_t n)
{
    (void)u;
    if (n > g_rt - g_rh) n = g_rt - g_rh;
    memcpy(b, g_ring + g_rh, n);
    g_rh += n;
    return (int)n;
}
static void p_sink(void *u, const uint8_t *b, size_t n)
{
    (void)u;
    for (size_t i = 0; i < n; ++i) {
        dp_pkt_t p;
        dp_rx_push(&g_rx, b[i]);
        while (dp_rx_poll(&g_rx, &p))
            if (p.type == DP_T_FRAME) g_rx_frames++;
    }
}

static void uart_drain_survives_lost_event(void)
{
    const ud_port_t port = {p_buffered, p_read, p_sink, NULL};
    uint8_t pkt[1100], scratch[256];
    dp_frame_t f;
    memset(&f, 0, sizeof f);
    dp_rx_init(&g_rx);
    g_rh = g_rt = 0;
    g_rx_frames = 0;
    for (int i = 0; i < 20; ++i) {
        f.frame_id = (uint32_t)i;
        const size_t n = dp_frame_encode(pkt, sizeof pkt, (uint8_t)i, &f);
        size_t off = 0;
        int k = 0;
        while (off < n) {   /* ISR: 64-byte chunks into the ring, an event per chunk, the last with the timeout flag */
            const size_t c = n - off > 64 ? 64 : n - off;
            memcpy(g_ring + g_rt, pkt + off, c);
            g_rt += c;
            off += c;
            if (i == 5 && k++ == 0) continue;   /* event queue full: the event is lost, the bytes stay in the ring */
            if (ud_on_data_event(&port, scratch, sizeof scratch, off == n)) {
                while (dp_rx_pending(&g_rx)) {
                    const uint32_t before = g_rx.stats.err_timeout;
                    dp_pkt_t p;
                    dp_rx_idle(&g_rx);
                    while (dp_rx_poll(&g_rx, &p))
                        if (p.type == DP_T_FRAME) g_rx_frames++;
                    if (g_rx.stats.err_timeout == before) break;
                }
            }
        }
    }
    CHECK("uart_drain_survives_lost_event", g_rx_frames == 20 && g_rt == g_rh && g_rx.stats.err_timeout == 0,
          "FRAMEs decoded %d of 20, ring backlog %zu B, err_timeout %u", g_rx_frames, g_rt - g_rh, (unsigned)g_rx.stats.err_timeout);
}

/* ------------------------------------------------------------------ XIAO engine clock */
static void engine_clock_never_backwards(void)
{
    /* FRAMEs captured every 0.2 s, arriving 0.2 s later; the engine task polls every 0.1 s and ticks after 0.25 s */
    engine_clock_t c;
    engine_clock_init(&c, 0.0);
    double last = -1.0;
    int back = 0, ticks = 0, frames = 0;
    for (int k = 1; k <= 400; ++k) {
        const double now = k * 0.1;
        const int stalled = now > 20.0 && now < 22.0;   /* 2 s without FRAMEs */
        if (!stalled && k % 2 == 0) {
            const double t = engine_clock_frame(&c, now - 0.2, now);
            back += t <= last;
            last = t;
            frames++;
        } else {
            double t;
            if (engine_clock_tick(&c, now, 0.25, &t)) {
                back += t <= last;
                last = t;
                ticks++;
            }
        }
    }
    CHECK("engine_clock_never_backwards", back == 0 && ticks >= 6 && ticks <= 10 && frames > 0,
          "%d outputs went back, %d ticks (only in the 2 s stall expected), %d frames", back, ticks, frames);
}

int main(void)
{
    err_mask_pairs_with_we2_bits();
    gaze_off_is_not_camera_error();
    npu_fault_is_camera_error();
    models_hash_before_load();
    locked_k_needs_a_long_roll();
    uart_drain_survives_lost_event();
    engine_clock_never_backwards();
    return g_fail;
}
