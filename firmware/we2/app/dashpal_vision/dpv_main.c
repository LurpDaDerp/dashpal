/*
 * dashpal_vision: the WE2 (HX6538, Grove Vision AI V2) application of DashPal 4.0.
 *
 * Bare-metal super-loop, as the SDK's camera apps: interrupts (camera frame ready, UART1 DMA, NPU) set flags or move bytes;
 * the main loop runs one camera frame at a time through the pipeline (dpv_core_on_frame) and services the link, the timers
 * and the watchdog (dpv_core_poll). Everything that is not hardware lives in the portable core (dpv_core.c and friends,
 * host-tested). Nothing here has run on hardware yet: the device is not assembled.
 *
 * Pins: UART0 PB0/PB1 = USB console (debug text only), UART1 PB6 = RX from XIAO D6, PB7 = TX to XIAO D7 (921600 8N1),
 * PA0 = AON GPIO0 input without pull (wired to the XIAO buzzer pin D0). PB7 is the SWD clock by default: after boot the
 * debugger cannot attach (flashing uses the UART0 bootloader, which is unaffected).
 */
#if (defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)
/* The console twins do not fit the 256 KiB ITCM at -O2 beside aim mode. In those builds only, this file, dpv_core.c,
 * dpv_console.c, dpv_models.c, dpv_linkio.c, dpv_sha256.c (boot-time hashes), dpv_orient.c (a few compares per frame),
 * dpv_acq.c (a few window choices per frame),
 * dpv_view.c (console builds) and the aim-mode functions (dpv_pipe.c DPV_AIM_FN) are compiled for size; none of them does
 * the per-frame arithmetic of the normal path (pipeline, landmarks, gaze stay at -O2), and production builds never see this.
 * The F4 console twin with the aim-mode probe: ITCM 262,136 of 262,144 bytes. */
#pragma GCC optimize("Os")
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "WE2_core.h"
#include "WE2_device.h"
#include "board.h"
#include "common_config.h"
#include "dp_link.h"
#include "dpv_cam.h"
#include "dpv_clock.h"
#include "dpv_config.h"
#include "dpv_core.h"
#include "dpv_l0_probe.h"
#include "dpv_mark.h"
#include "dpv_stagedbg.h"
#include "dpv_models.h"
#include "dpv_models_info.h"
#include "dpv_pipe.h"
#include "dpv_sha256.h"
#include "dpv_tflm.h"
#include "gaze_runner.h"
#include "hx_drv_pmu.h"
#include "hx_drv_pmu_export.h"
#include "hx_drv_scu.h"
#include "hx_drv_scu_export.h"
#include "hx_drv_swreg_aon.h"
#include "hx_drv_ts.h"
#include "hx_drv_uart.h"
#include "hx_drv_watchdog.h"
#include "powermode.h"
#include "powermode_export.h"
#include "spi_eeprom_comm.h"
#include "xprintf.h"
#if DPV_CONSOLE
#include "dpv_console.h"
#include "hx_drv_spi.h"
#endif
#if DPV_F4
#include "dpv_f4.h"
#include "dpv_f4_parts.h"
#endif

/* ------------------------------------------------------------------------------------------------ SRAM
 * Every SRAM buffer is a static array in the NOLOAD output section .dpv_sram (dashpal_vision.ld, region CM55M_S_SRAM), so the
 * linker places them, the map file shows them and an over-full plan fails the link. Contents are not initialised at boot
 * (NOLOAD); the code initialises what it needs. Layout per landmark variant: dpv_config.h. */
#define DPV_SRAM(name) __attribute__((section(".dpv_sram." name), aligned(32)))
static uint8_t s_arena[DPV_ALIGN32(DPV_ARENA_BYTES)] DPV_SRAM("arena");
#if !DPV_FRAME_IN_ARENA
static uint8_t s_frame[DPV_FRAME_BUF_BYTES] DPV_SRAM("frame");
#if DPV_FRAME_SPLIT
#define s_frame_uv (s_frame + DPV_FRAME_Y_MAIN * DPV_FRAME_Y_BYTES)   /* U then V (split frame) */
#endif
#endif
static uint8_t s_pers_det[DPV_ALIGN32(DPV_PERSIST_DET_BYTES)] DPV_SRAM("pers_det");
static uint8_t s_pers_lmk[DPV_ALIGN32(DPV_PERSIST_LMK_BYTES)] DPV_SRAM("pers_lmk");
static uint8_t s_pers_gaze_a[DPV_ALIGN32(DPV_PERSIST_GAZE_A_BYTES)] DPV_SRAM("pers_gaze_a");
static uint8_t s_pers_gaze_b[DPV_ALIGN32(DPV_PERSIST_GAZE_B_BYTES)] DPV_SRAM("pers_gaze_b");
static uint8_t s_aim[DPV_ALIGN32(DPV_AIM_SRC_BYTES * 3u / 2u)] DPV_SRAM("aim");
static uint8_t s_jpeg[DPV_ALIGN32(DPV_JPEG_BUF_BYTES)] DPV_SRAM("jpeg");
static dpv_txslot_t s_txq[DPV_TXQ_SLOTS] DPV_SRAM("txq");
static uint8_t s_rx_ring[DPV_ALIGN32(DPV_RX_RING_BYTES)] DPV_SRAM("rx_ring");
static uint8_t s_dma_small[64] DPV_SRAM("dma_small");   /* UART1 receive byte (32 B block) and the datapath autofill word */
#if DPV_F4
static uint8_t s_pers_f4[4][DPV_ALIGN32(DPV_F4_PERSIST_BYTES)] DPV_SRAM("pers_f4");   /* parts a, b, h, eye network */
#endif
#if DPV_CON_RING_IN_SRAM
static uint8_t s_con_ring[DPV_ALIGN32(DPV_CON_RING_BYTES)] DPV_SRAM("con_ring");
#define DPV_CON_RING_PTR s_con_ring
#else
#define DPV_CON_RING_PTR ((uint8_t *)DPV_CON_RING_ADDR)
#endif

/* ------------------------------------------------------------------------------------------------ time
 * Microseconds since boot from SysTick (reload 0xFFFFFF) and the SDK's wrap counter g_time_loop. Called from the main
 * loop and from the camera and UART interrupts, so a wrap whose SysTick handler is still pending is added (dpv_clock.h). */
extern volatile unsigned long g_time_loop;   /* system_WE2_ARMCM55.c */
static uint32_t clk_loops(void)
{
    return (uint32_t)g_time_loop;
}
static uint32_t clk_val(void)
{
    return SysTick->VAL;
}
static uint32_t clk_pending(void)
{
    return SCB->ICSR & SCB_ICSR_PENDSTSET_Msk;
}
static const dpv_clock_src_t s_clk = {clk_loops, clk_val, clk_pending};

static uint64_t now_us64(void)
{
    return dpv_clock_cycles(&s_clk) / (uint64_t)(SystemCoreClock / 1000000u);
}

static uint64_t plat_now_us(void *ctx)
{
    (void)ctx;
    return now_us64();
}

static uint32_t pipe_now_us(void *ctx)
{
    (void)ctx;
    return (uint32_t)now_us64();
}

static uint32_t tflm_now_us(void)
{
    return (uint32_t)now_us64();
}

/* ------------------------------------------------------------------------------------------------ globals */
static dpv_core_t g_core;
static dpv_pipe_t g_pipe;
static dpv_net_t g_net[DPV_TFLM_SLOTS];   /* the shipped models, then (F4) R192 a, b, h and the eye network */
static gaze_runner_t g_gaze;
static uint8_t *g_frame;      /* camera frame (I420): top of the arena (a16w8) or its own buffer (qat8) */
static uint8_t *g_stage;      /* landmark crop staging buffer, below the frame (a16w8 only) */
static uint8_t *g_aim;        /* grey picture + neutral chroma planes for the TPG */
static uint8_t *g_jpeg;
static volatile uint32_t g_frame_t_lo;
static uint64_t g_frame_t_us;
static volatile int g_paused;
static uint8_t *g_pipe_stage;     /* g_stage when the landmark input overlaps the frame, else NULL (direct crop) */
static uint32_t g_shared_limit;   /* arena bytes below the frame (and the staging buffer when used) */

void dpv_cam_on_frame_isr(void)
{
    g_frame_t_lo = (uint32_t)now_us64();
}

/* ------------------------------------------------------------------------------------------------ UART1 (dp_link)
 * Receive, two ways (DPV_UART1_RX_INT picks one at build time; neither has run on hardware, T6.md open issue 1):
 *   0 (default)  1-byte DMA re-armed from its own completion callback, as built first. The return value of every arm is
 *                checked: a failed arm (or a UART error callback) sets s_rx_rearm and the main loop arms again, at most
 *                every DPV_RX_REARM_MS, and raises HEALTH bit 16 (receive re-armed).
 *   1            interrupt mode with the UART FIFO (UART_CMD_SET_RXCB with no buffer, UART_CMD_SET_RXINT): the callback
 *                drains every available byte with uart_read_nonblock. The bring-up fallback if the DMA re-arm misbehaves.
 * The SDK's own UART1 example (evt_uartcomm) re-arms from its event loop, not from the callback; the driver is binary only. */
#ifndef DPV_UART1_RX_INT
#define DPV_UART1_RX_INT 0
#endif
#define DPV_RX_REARM_MS 10u
static DEV_UART_PTR s_uart1;
static uint8_t *s_rx_dma;              /* 32-byte block in SRAM; byte 0 receives (DMA mode) */
static volatile uint8_t s_tx_busy;
static volatile uint8_t s_rx_rearm;    /* the receive path must be armed again from the main loop */
static volatile uint32_t s_rx_uart_errors, s_rx_rearms;

static void uart1_tx_start(void);

#if DPV_UART1_RX_INT
static void uart1_rx_cb(void *status)
{
    uint8_t buf[32];
    int32_t avail = 0;
    const uint32_t t = (uint32_t)now_us64();
    (void)status;
    while (s_uart1->uart_control(UART_CMD_GET_RXAVAIL, (void *)&avail) >= 0 && avail > 0) {
        const int32_t n = s_uart1->uart_read_nonblock(buf, (uint32_t)(avail > (int32_t)sizeof(buf) ? (int32_t)sizeof(buf) : avail));
        int32_t i;
        if (n <= 0) break;
        for (i = 0; i < n; ++i) dpv_core_rx_isr(&g_core, buf[i], t);
    }
}

static int uart1_rx_arm(void)
{
    if (s_uart1->uart_control(UART_CMD_SET_RXINT_BUF, NULL) < 0) return -1;   /* no buffer: callback on data available */
    if (s_uart1->uart_control(UART_CMD_SET_RXCB, (void *)uart1_rx_cb) < 0) return -1;
    return s_uart1->uart_control(UART_CMD_SET_RXINT, (void *)1) < 0 ? -1 : 0;
}
#else
static void uart1_rx_cb(uint32_t status)
{
    (void)status;
    hx_InvalidateDCache_by_Addr((volatile void *)s_rx_dma, 32);
    dpv_core_rx_isr(&g_core, s_rx_dma[0], (uint32_t)now_us64());
    if (s_uart1->uart_read_udma(s_rx_dma, 1, (void *)uart1_rx_cb) < 0) s_rx_rearm = 1;   /* re-arm for the next byte */
}

static int uart1_rx_arm(void)
{
    return s_uart1->uart_read_udma(s_rx_dma, 1, (void *)uart1_rx_cb) < 0 ? -1 : 0;
}
#endif

/* UART error callback (framing, overrun, break: the XIAO's ROM boot text arrives at 115200 on a 921600 line) */
static void uart1_err_cb(void *status)
{
    (void)status;
    s_rx_uart_errors++;
    s_rx_rearm = 1;   /* the main loop arms the receive path again in case the error stopped it */
}

/* Main loop: arm the receive path again after a failed arm or a UART error. Returns 1 if it re-armed. */
static int uart1_rx_service(uint32_t t_ms)
{
    static uint32_t t_last;
    if (!s_rx_rearm || !s_uart1 || (uint32_t)(t_ms - t_last) < DPV_RX_REARM_MS) return 0;
    t_last = t_ms;
    __disable_irq();
    s_rx_rearm = 0;
    __enable_irq();
#if !DPV_UART1_RX_INT
    {   /* a DMA that is still waiting for its byte is fine: only arm when the channel is idle */
        int32_t done = 0;
        if (s_uart1->uart_control(UART_CMD_GET_RX_DMA_DONE, (void *)&done) >= 0 && done == -1) return 0;
    }
#endif
    if (uart1_rx_arm() != 0) {
        s_rx_rearm = 1;   /* try again later */
        return 0;
    }
    s_rx_rearms++;
    return 1;
}

static void uart1_tx_cb(uint32_t status)
{
    (void)status;
    dpv_txq_pop(&g_core.txq);
    s_tx_busy = 0;
    uart1_tx_start();   /* chain the next packet so the queue drains while the main loop runs a model */
}

static void uart1_tx_start(void)
{
    uint16_t len;
    const uint8_t *p;
    if (s_tx_busy) return;
    p = dpv_txq_front(&g_core.txq, &len);
    if (!p) return;
    s_tx_busy = 1;
    hx_CleanDCache_by_Addr((volatile void *)p, (int32_t)len);
    if (s_uart1->uart_write_udma(p, len, (void *)uart1_tx_cb) < 0) {   /* one DMA per packet: no gap inside a packet */
        dpv_txq_pop(&g_core.txq);
        s_tx_busy = 0;
    }
}

static int uart1_init(void)
{
    s_uart1 = hx_drv_uart_get_dev(USE_DW_UART_1);
    if (!s_uart1) return -1;
    if (s_uart1->uart_open(UART_BAUDRATE_921600) < 0) return -1;
    s_uart1->uart_control(UART_CMD_SET_ERRCB, (void *)uart1_err_cb);
    if (uart1_rx_arm() != 0) s_rx_rearm = 1;   /* the main loop keeps trying */
    return 0;
}

/* ------------------------------------------------------------------------------------------------ platform callbacks */
static void plat_tx_kick(void *ctx)
{
    (void)ctx;
    __disable_irq();
    uart1_tx_start();
    __enable_irq();
}

static void plat_lock(void *ctx)
{
    (void)ctx;
    __disable_irq();
}

static void plat_unlock(void *ctx)
{
    (void)ctx;
    __enable_irq();
}

static int camera_up(void)
{
    if (dpv_cam_sensor_init() != 0) return -1;
    if (dpv_cam_dp_setup(1) != 0) return -1;
    return dpv_cam_start();   /* the first capture starts with the sensor control */
}

static int plat_camera_run(void *ctx, int on)
{
    (void)ctx;
    if (on) {
        g_paused = 0;
        return camera_up();
    }
    g_paused = 1;
    dpv_cam_stop();   /* sensor stream off, datapath stopped; the NPU is idle because no frame arrives */
    return 0;
}

static int plat_camera_restart(void *ctx)
{
    (void)ctx;
    {   /* stall diagnosis: datapath event counters and, in split-frame builds, where WDMA3 points now */
        uint32_t a[3] = {0u, 0u, 0u};
#if DPV_FRAME_SPLIT
        dpv_cam_wdma3_addrs(a);
#endif
        xprintf("cam diag frames=%lu spurious=%lu dma_err=%lu other=%lu last_event=%lu uv_reapplied=%lu "
                "wdma3=0x%08lx/0x%08lx/0x%08lx\r\n",
                (unsigned long)g_dpv_cam_ev.frames, (unsigned long)g_dpv_cam_ev.spurious,
                (unsigned long)g_dpv_cam_ev.dma_errors, (unsigned long)g_dpv_cam_ev.other,
                (unsigned long)g_dpv_cam_ev.last_event, (unsigned long)g_dpv_cam_ev.uv_reapplied, (unsigned long)a[0], (unsigned long)a[1], (unsigned long)a[2]);
    }
    dpv_cam_stop();
    return camera_up();
}

static void plat_release_frame(void *ctx)
{
    (void)ctx;
    if (!g_paused) dpv_cam_capture();   /* called after the landmark model's Invoke: the next frame is captured while the
                                         * CPU does this frame's measurements, gaze stage and link traffic */
}

static int plat_jpeg(void *ctx, const uint8_t *grey, int w, int h, int qtable, uint8_t *out, uint32_t cap, uint32_t *len)
{
    (void)ctx;
    return dpv_cam_jpeg((uint32_t)grey, w, h, qtable, out, cap, len, DPV_JPEG_TIMEOUT_MS * 1000u, now_us64);
}

static int plat_temp(void *ctx, int8_t *out)
{
    const int8_t t = hx_drv_ts_analog_get_temperature();
    (void)ctx;
    if (t < -40 || t > 125) return -1;
    *out = t;
    return 0;
}

static void plat_dma_wiped(void *ctx, void *p, uint32_t n)
{
    (void)ctx;
    hx_CleanDCache_by_Addr((volatile void *)p, (int32_t)n);   /* the zeros reach SRAM, where DMA reads and writes */
}

static void plat_console(void *ctx, const char *s)
{
    (void)ctx;
    xprintf("%s\r\n", s);
}

#if DPV_F4
/* ---- F4 two-stage landmark stage (dpv_f4.h, dpv_config.h DPV_F4): boot check and load, and the run-time switch ---- */
static dpv_chain_t g_chain;
static dpv_eye_t g_eye;
static uint8_t s_f4_ok;      /* parts hashed, copied, loaded and within the arena limit */
static uint8_t s_f4_on;      /* 192 mode */
static uint8_t s_f4_hash_ok[DPV_F4_NPARTS];

static int f4_copy(int part, uint8_t *dst)
{
    const dpv_f4_part_t *pt = &DPV_F4_PARTS[part];
    const void *src = (const void *)(DPV_XIP_BASE + pt->flash_off);
    memcpy(dst, src, pt->bytes);
    hx_CleanDCache_by_Addr((volatile void *)dst, (int32_t)pt->bytes);   /* the NPU reads SRAM, not the CPU cache */
    hx_InvalidateDCache_by_Addr((volatile void *)dst, (int32_t)pt->bytes);   /* the check below reads SRAM */
    return memcmp(dst, src, pt->bytes) == 0 ? 0 : -1;
}

static void f4_boot(void)
{
    static const int slot[DPV_F4_NPARTS] = {DPV_MODEL_F4_A, DPV_MODEL_F4_B, DPV_MODEL_F4_H, DPV_MODEL_F4_EYE};
    uint8_t *const eye_copy = s_arena + DPV_F4_EYE_COPY_OFF;
    uint32_t addr[DPV_F4_NPARTS];
    int k, ok = 1;
    s_f4_ok = 0;
    for (k = 0; k < DPV_F4_NPARTS; ++k) {   /* hash before TFLM sees a part (as the shipped models) */
        uint8_t h[32];
        dpv_sha256((const void *)(DPV_XIP_BASE + DPV_F4_PARTS[k].flash_off), DPV_F4_PARTS[k].bytes, h);
        hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
        s_f4_hash_ok[k] = memcmp(h, DPV_F4_PARTS[k].sha256, 32) == 0;
        ok &= s_f4_hash_ok[k];
        addr[k] = DPV_XIP_BASE + DPV_F4_PARTS[k].flash_off;
    }
    if (ok && (DPV_F4_PARTS[DPV_F4P_B].bytes > DPV_F4_B_MAX || DPV_F4_PARTS[DPV_F4P_EYE].bytes > DPV_F4_EYE_COPY_BYTES)) ok = 0;
    if (ok && f4_copy(DPV_F4P_B, (uint8_t *)0x36000000u) != 0) ok = 0;   /* part b: SRAM2, once */
    if (ok && f4_copy(DPV_F4P_EYE, eye_copy) != 0) ok = 0;               /* E64m: again on every switch to 192 */
    addr[DPV_F4P_B] = 0x36000000u;
    addr[DPV_F4P_EYE] = (uint32_t)(uintptr_t)eye_copy;
    if (ok) {
        dpv_tflm_set_arena(s_arena, DPV_F4_ARENA_LIMIT);   /* every 192-mode model below the band, the copy and the frame */
        for (k = 0; k < DPV_F4_NPARTS && ok; ++k) {
            const int rc = dpv_tflm_load(slot[k], addr[k], s_pers_f4[k], DPV_F4_PERSIST_BYTES, &g_net[slot[k]]);
            const uint32_t used = dpv_tflm_arena_used(slot[k]);
            xprintf("f4 part=%s off=0x%06lx bytes=%lu at=0x%08lx load=%d arena_used=%lu\r\n", DPV_F4_PARTS[k].name,
                    (unsigned long)DPV_F4_PARTS[k].flash_off, (unsigned long)DPV_F4_PARTS[k].bytes, (unsigned long)addr[k], rc,
                    (unsigned long)used);
            if (rc != DPV_TFLM_OK || used > DPV_F4_ARENA_LIMIT) ok = 0;
        }
        dpv_tflm_set_arena(s_arena, DPV_ARENA_BYTES);
    }
    if (ok && dpv_chain_init(&g_chain, &g_net[DPV_MODEL_F4_A], &g_net[DPV_MODEL_F4_B], &g_net[DPV_MODEL_F4_H]) != 0) ok = 0;
    if (ok && (dpv_tflm_arena_used(DPV_MODEL_DET) > DPV_F4_ARENA_LIMIT || dpv_tflm_arena_used(DPV_MODEL_GAZE_A) > DPV_F4_ARENA_LIMIT ||
               dpv_tflm_arena_used(DPV_MODEL_GAZE_B) > DPV_F4_ARENA_LIMIT))
        ok = 0;
    g_chain.now_us = pipe_now_us;
    memset(&g_eye, 0, sizeof(g_eye));
    g_eye.net = &g_net[DPV_MODEL_F4_EYE];
    g_eye.buf = s_arena + DPV_F4_BAND_OFF;
    g_eye.cap = DPV_F4_BAND_BYTES;
    g_eye.now_us = pipe_now_us;
    s_f4_ok = (uint8_t)ok;
    xprintf("f4 ready=%d hash=%d%d%d%d limit=%lu band=0x%08lx/%lu eye_copy=0x%08lx frame=0x%08lx sram2_b=0x36000000 "
#if DPV_CONSOLE
            "con_y=0x%08lx (console 'x lm 192|256')"
#endif
            "\r\n",
            ok, s_f4_hash_ok[0], s_f4_hash_ok[1], s_f4_hash_ok[2], s_f4_hash_ok[3], (unsigned long)DPV_F4_ARENA_LIMIT,
            (unsigned long)(uintptr_t)g_eye.buf, (unsigned long)g_eye.cap, (unsigned long)(uintptr_t)eye_copy,
            (unsigned long)(uintptr_t)g_frame
#if DPV_CONSOLE
            , (unsigned long)DPV_CON_Y_ADDR
#endif
            );
}

/* Between frames: 192 = the F4 stage (frame released before the landmark Invoke), 256 = configuration C. */
static int f4_set(int on)
{
    if (on && !s_f4_ok) return -1;
    if (on && !s_f4_on && f4_copy(DPV_F4P_EYE, s_arena + DPV_F4_EYE_COPY_OFF) != 0) return -1;
    s_f4_on = (uint8_t)on;
    g_pipe.lmk = on ? &g_chain.net : &g_net[DPV_MODEL_LMK];
    g_pipe.eye = on ? &g_eye : NULL;
    g_pipe.lmk_stage = on ? NULL : g_pipe_stage;
    g_pipe.release_before_lmk = (uint8_t)(on ? 1 : 0);
    if (dpv_pipe_check_nets(&g_pipe) != 0) {   /* cannot happen for a part set that loaded; back to C */
        s_f4_on = 0;
        g_pipe.lmk = &g_net[DPV_MODEL_LMK];
        g_pipe.eye = NULL;
        g_pipe.lmk_stage = g_pipe_stage;
        g_pipe.release_before_lmk = 0;
        (void)dpv_pipe_check_nets(&g_pipe);
        return -1;
    }
    mpg_track_reset(&g_pipe.tr);   /* a clean start: the next frame runs the detector */
    g_pipe.have_wlast = 0;
    memset(g_chain.t_sum, 0, sizeof(g_chain.t_sum));
    memset(g_chain.t_max, 0, sizeof(g_chain.t_max));
    g_chain.n = 0;
    return 0;
}
#endif

#if DPV_CONSOLE
#if DPV_L0_PROBE
#error "DPV_CONSOLE uses SRAM2: not with DPV_L0_PROBE"
#endif
/* ------------------------------------------------------------------------------------------------ UART0 console
 * (track L items 6 and 7, dpv_console.h). Receive: UART0 data-available interrupt into a ring in SRAM2, drained by the main
 * loop; the console's replies go out with xprintf like every other line. */
static int models_hash(void *user, int which, uint8_t out[32]);
static DEV_UART_PTR s_uart0;
static volatile uint32_t s_con_head, s_con_tail, s_con_drops;
static dpv_console_t g_con;
static uint8_t s_con_uv[DPV_CAM_W / 2];   /* one chroma row of 128: U and V of the injected frame (stride 0) */
static SCU_PDHSC_CLK_CFG_T s_clk_boot;
static int s_clk_boot_ok;
static mpg_lens_t s_con_lens;
static dpv_orient_t s_con_orient;
static uint8_t s_con_rate;
static uint32_t s_con_up_sum, s_con_up_max, s_con_up_n;   /* DPV_CON_HALF: upsample time per injected frame (us) */

#if DPV_CON_HALF
/* The half-resolution injected face, 2 x 2 nearest, over the camera's Y plane (dst, 640 x 480), then written back to SRAM
 * (D-cache clean) so no dirty line can land on the next capture. */
static void con_upsample(uint8_t *dst)
{
    const uint8_t *src = (const uint8_t *)DPV_CON_Y_ADDR;
    const uint32_t t0 = (uint32_t)now_us64();
    int y, x;
    for (y = 0; y < 240; ++y) {
        const uint8_t *s = src + 320 * y;
        uint16_t *d0 = (uint16_t *)(void *)(dst + 640 * (2 * y)), *d1 = (uint16_t *)(void *)(dst + 640 * (2 * y + 1));
        for (x = 0; x < 320; ++x) d0[x] = (uint16_t)(s[x] * 0x0101u);
        for (x = 0; x < 320; ++x) d1[x] = d0[x];
    }
    hx_CleanDCache_by_Addr((volatile void *)dst, (int32_t)DPV_FRAME_Y_BYTES);
    {
        const uint32_t dt = (uint32_t)now_us64() - t0;
        s_con_up_sum += dt;
        s_con_up_n++;
        if (dt > s_con_up_max) s_con_up_max = dt;
    }
}
#endif

static void uart0_rx_cb(void *status)
{
    uint8_t buf[32];
    int32_t avail = 0;
    uint8_t *const ring = DPV_CON_RING_PTR;
    (void)status;
    while (s_uart0->uart_control(UART_CMD_GET_RXAVAIL, (void *)&avail) >= 0 && avail > 0) {
        const int32_t n = s_uart0->uart_read_nonblock(buf, (uint32_t)(avail > (int32_t)sizeof(buf) ? (int32_t)sizeof(buf) : avail));
        int32_t i;
        if (n <= 0) break;
        for (i = 0; i < n; ++i) {
            const uint32_t h = s_con_head;
            if (h - s_con_tail >= DPV_CON_RING_BYTES) {
                s_con_drops++;
                continue;
            }
            ring[h & (DPV_CON_RING_BYTES - 1u)] = buf[i];
            s_con_head = h + 1u;
        }
    }
}

static void con_print(void *ctx, const char *s)
{
    (void)ctx;
    xprintf("%s\r\n", s);
}

static uint32_t con_now_ms(void *ctx)
{
    (void)ctx;
    return (uint32_t)(now_us64() / 1000u);
}

#if !DPV_TWIN_CAM   /* the camera twin has no clock experiments (fclk): ITCM room */
static uint32_t con_spi_hz(void)
{
    uint32_t hz = 0;
    DEV_SPI_PTR d = hx_drv_spi_mst_get_dev(USE_DW_SPI_MST_Q);
    if (d) d->spi_control(SPI_CMD_MST_GET_CURRENT_FREQ, (SPI_CTRL_PARAM)&hz);
    return hz;
}

static int con_fclk_get(void *ctx, uint32_t *src, uint32_t *div, uint32_t *qhz, uint32_t *shz)
{
    SCU_PDHSC_CLK_CFG_T cfg;
    uint32_t f = 0;
    (void)ctx;
    if (hx_drv_scu_get_pdhsc_clk_cfg(&cfg) != SCU_NO_ERROR) return -1;
    hx_drv_scu_get_freq(SCU_CLK_FREQ_TYPE_HSC_QSPI_CLK, &f);
    *src = (uint32_t)cfg.qspiclksrc;
    *div = cfg.qspiclkdiv;
    *qhz = f;
    *shz = con_spi_hz();
    return 0;
}

/* The QSPI source clock and divider (SCU), then the SPI master and XIP set up again exactly as at boot. Only reads: the flash
 * never sees a write, erase or status-register command here. Runs from SRAM with the NPU idle (main loop), so nothing reads
 * XIP while it changes. */
static int con_clock_apply(SCU_PDHSC_CLK_CFG_T cfg, uint32_t spi_hz)
{
    if (hx_drv_scu_set_pdhsc_clk_cfg(cfg, 0, 0, 0, 0, 1, 0) != SCU_NO_ERROR) return -1;
    if ((spi_hz ? hx_lib_spi_eeprom_open_speed(USE_DW_SPI_MST_Q, spi_hz) : hx_lib_spi_eeprom_open(USE_DW_SPI_MST_Q)) != 0) return -2;
    if (hx_lib_spi_eeprom_enable_XIP(USE_DW_SPI_MST_Q, true, FLASH_QUAD, true) != 0) return -3;
    return 0;
}

static int con_fclk_set(void *ctx, uint32_t src, uint32_t div, uint32_t spi_hz)
{
    SCU_PDHSC_CLK_CFG_T cfg;
    (void)ctx;
    if (src > (uint32_t)SCU_QSPICLKSRC_PLL || div > 255u) return -1;
    if (!s_clk_boot_ok) return -1;
    cfg = s_clk_boot;
    cfg.qspiclksrc = (SCU_QSPICLKSRC_E)src;
    cfg.qspiclkdiv = (uint8_t)div;
    return con_clock_apply(cfg, spi_hz);
}

static int con_fclk_restore(void *ctx)
{
    (void)ctx;
    return s_clk_boot_ok ? con_clock_apply(s_clk_boot, 0) : -1;
}

static int con_model_ok(void *ctx)
{
    uint8_t out[32];
    (void)ctx;
    if (models_hash(NULL, DPV_MODEL_LMK, out) != 0) return 0;
    return memcmp(out, DPV_MODEL_INFO[DPV_MODEL_LMK].sha256, 32) == 0;
}

static int con_bench(void *ctx, int n, uint32_t *med, uint32_t *mn, uint32_t *mx)
{
    uint32_t t[32];
    int i, j;
    dpv_net_t *net = &g_net[DPV_MODEL_LMK];
    (void)ctx;
    if (!net->ready || n < 1 || n > 32) return -1;
    for (i = 0; i < n; ++i) {
        const uint64_t t0 = now_us64();
        if (net->invoke(net) != 0) return -2;
        t[i] = (uint32_t)(now_us64() - t0);
        hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
    }
    for (i = 1; i < n; ++i)   /* insertion sort */
        for (j = i; j > 0 && t[j - 1] > t[j]; --j) {
            const uint32_t x = t[j];
            t[j] = t[j - 1];
            t[j - 1] = x;
        }
    *med = t[n / 2];
    *mn = t[0];
    *mx = t[n - 1];
    return 0;
}

#endif
static int plat_camera_run(void *ctx, int on);
static int con_run(void *ctx)
{
    (void)ctx;
    if (g_core.running) return 0;
    if (plat_camera_run(NULL, 1) != 0) return -1;
    g_core.running = 1;
    g_core.t_last_frame_ms = dpv_core_ms(&g_core);
    g_core.t_last_restart_ms = g_core.t_last_frame_ms;
    return 0;
}

static void con_still_begin(void *ctx, const float lens[6])
{
    (void)ctx;
    s_con_lens = g_pipe.lens_phys;
    s_con_orient = g_pipe.orient;
    s_con_rate = g_gaze.rate_mode;
    dpv_pipe_reset_tracker(&g_pipe);
    dpv_orient_set(&g_pipe.orient, 0, dpv_core_ms(&g_core));
    dpv_pipe_set_lens(&g_pipe, lens[0], lens[1], lens[2], lens[3], lens[4], lens[5]);
    g_pipe.orient.roll_correct = 0;
    g_pipe.orient.search_when_locked = 0;
    g_gaze.rate_mode = DPV_GZ_RATE_EVERY;
}

static void con_hex_f32(char *o, const float *v, int n)
{
    int i;
    for (i = 0; i < n; ++i) {
        uint32_t b;
        memcpy(&b, &v[i], 4);
        o += sprintf(o, i ? ",%08lx" : "%08lx", (unsigned long)b);
    }
}

/* Result of one still: the FRAME fields in float32 hex bits, then the 478 landmarks (x, y, z as the pipeline holds them) in
 * lines of 32 values, then a CRC-32 over the landmark bytes. Parsed by tools/hw/inject_face.py. Console builds only. */
static void con_still_end(void *ctx, int frames, int face_at)
{
    static char line[600];
    const dp_frame_t *fr = &g_core.last_fr;
    const int face = (fr->flags & DP_FF_FACE) != 0;
    char *o = line;
    int i;
    (void)ctx;
    o += sprintf(o, "inj n=%d face_at=%d flags=0x%04x why=%u det=", frames, face_at, (unsigned)fr->flags, (unsigned)g_pipe.last_gaze.why);
    con_hex_f32(o, &fr->det_score, 1);
    o += strlen(o);
    o += sprintf(o, " pres=");
    con_hex_f32(o, &fr->presence, 1);
    o += strlen(o);
    o += sprintf(o, " gaze=");
    con_hex_f32(o, fr->gaze, 3);
    o += strlen(o);
    o += sprintf(o, " ypr=");
    con_hex_f32(o, fr->head_ypr_deg, 3);
    o += strlen(o);
    o += sprintf(o, " iod=");
    con_hex_f32(o, &fr->iod_px, 1);
    o += strlen(o);
    o += sprintf(o, " lid=");   /* EAR per eye and their mean, as the FRAME carries them (DPV_F4_EAR_SRC) */
    con_hex_f32(o, fr->lid, 2);
    o += strlen(o);
    o += sprintf(o, " r_drowsy=");
    con_hex_f32(o, &fr->r_drowsy, 1);
    xprintf("%s\r\n", line);   /* at most 189 characters of the 600 */
    if (face) {
        for (i = 0; i < MPG_NUM_LANDMARKS * 3; i += 32) {
            const int n = MPG_NUM_LANDMARKS * 3 - i < 32 ? MPG_NUM_LANDMARKS * 3 - i : 32;
            o = line + sprintf(line, "inj lm %d ", i);
            con_hex_f32(o, &g_pipe.lm[i], n);
            xprintf("%s\r\n", line);
        }
        xprintf("inj end crc=%08lx\r\n", (unsigned long)dpv_crc32(0u, (const uint8_t *)g_pipe.lm, sizeof(g_pipe.lm)));
    } else {
        xprintf("inj end none\r\n");
    }
    g_pipe.lens_phys = s_con_lens;
    g_pipe.orient = s_con_orient;
    g_gaze.rate_mode = s_con_rate;
    dpv_pipe_reset_tracker(&g_pipe);
}


#if DPV_TWIN_CAM
#if !DPV_F4
#error "DPV_TWIN_CAM is a build of the F4 console twin: build it with DPV_F4=1"
#endif
/* ------------------------------------------------------------------------------------------------ camera twin
 * (DPV_TWIN_CAM, console twin only; dpv_console.h "Camera twin"). snap: the next camera frame is not processed, its Y plane
 * (or the raw INP output of one more frame) goes out as hex lines; lrun: one line per processed camera frame. */
static struct {
    volatile uint8_t pending;
    uint8_t raw;
    int x, y, w, h;
} s_snap;
static uint8_t s_lrun_on;
static int s_lrun_k = 1;
static uint32_t s_lrun_rows;
static uint64_t s_lrun_prev_us;

static int con_snap(void *ctx, int raw, int x, int y, int w, int h)
{
    const int mode = dpv_cam_twin_mode();
    (void)ctx;
    if (raw) {   /* checks the region only; the raw path is installed at the snap */
        if (dpv_cam_twin_set(mode, 1, x, y, w, h) != 0) return -1;
        (void)dpv_cam_twin_set(mode, 0, 0, 0, 0, 0);
    }
    s_snap.raw = (uint8_t)raw;
    s_snap.x = x;
    s_snap.y = y;
    s_snap.w = w;
    s_snap.h = h;
    s_snap.pending = 1;
    return 0;
}

static int con_cam_mode(void *ctx, int mode)
{
    int rc;
    (void)ctx;
    if (dpv_cam_twin_set(mode, 0, 0, 0, 0, 0) != 0) return -1;
    dpv_cam_stop();
    rc = g_paused ? 0 : camera_up();   /* sensor table of the new mode, datapath (binning), streaming */
    if (g_paused) rc = dpv_cam_sensor_init();
    g_core.t_last_frame_ms = dpv_core_ms(&g_core);
    dpv_pipe_reset_tracker(&g_pipe);
    return rc;
}

/* the region in raster order as "inj <tag> <off> <hex> <crc32>" lines of 1024 bytes; returns the CRC-32 of all of it */
static uint32_t con_dump_region(const char *tag, const uint8_t *base, uint32_t stride, int x, int y, int w, int h)
{
    static uint8_t blk[1024] DPV_SRAM("twin_blk");   /* twin buffers in SRAM: DTCM has no room (written before each use) */
    static char line[2 * 1024 + 48] DPV_SRAM("twin_line");
    static const char hx[] = "0123456789abcdef";
    uint32_t off = 0, k = 0, crc_all = 0;
    int r, i;
    for (r = 0; r < h; ++r) {
        const uint8_t *row = base + (uint32_t)(y + r) * stride + (uint32_t)x;
        for (i = 0; i < w; ++i) {
            blk[k++] = row[i];
            if (k == sizeof(blk) || (r == h - 1 && i == w - 1)) {
                char *q;
                uint32_t j;
                xsprintf(line, "inj %s %lu ", tag, (unsigned long)off);
                q = line + strlen(line);
                for (j = 0; j < k; ++j) {
                    *q++ = hx[blk[j] >> 4];
                    *q++ = hx[blk[j] & 15u];
                }
                xsprintf(q, " %08lx", (unsigned long)dpv_crc32(0u, blk, k));
                xprintf("%s\r\n", line);
                crc_all = dpv_crc32(crc_all, blk, k);
                off += k;
                k = 0;
                hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);   /* a full frame takes about 7 s */
            }
        }
    }
    return crc_all;
}

/* called with a camera frame just in (no capture outstanding): the snap instead of processing it */
static void con_snap_run(void)
{
    const int mode = dpv_cam_twin_mode();
    const int x = s_snap.x, y = s_snap.y, w = s_snap.w, h = s_snap.h;
    const unsigned long frame = (unsigned long)g_dpv_cam_ev.frames;
    uint32_t crc;
    s_snap.pending = 0;
    if (!s_snap.raw) {
        xprintf("snap y mode=%d x=%d y=%d w=%d h=%d frame=%lu t_ms=%lu\r\n", mode, x, y, w, h, frame,
                (unsigned long)(g_frame_t_us / 1000u));
        crc = con_dump_region("sy", g_frame, DPV_CAM_W, x, y, w, h);
        xprintf("snap end bytes=%lu crc=%08lx\r\n", (unsigned long)(w * h), (unsigned long)crc);
        g_core.t_last_frame_ms = dpv_core_ms(&g_core);
        if (!g_paused) dpv_cam_capture();
        return;
    }
    {
        int ok;
        const uint64_t t0 = now_us64();
        dpv_cam_stop();
        ok = dpv_cam_twin_set(mode, 1, x, y, w, h) == 0 && dpv_cam_dp_setup(1) == 0 && dpv_cam_start() == 0;
        while (ok && !g_dpv_cam_ev.frame_ready) {
            if (now_us64() - t0 > 2000000u) {
                ok = 0;
                break;
            }
            hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
        }
        if (ok) {
            g_dpv_cam_ev.frame_ready = 0;
            hx_InvalidateDCache_by_Addr((volatile void *)g_frame, (int32_t)(((uint32_t)(w * h) + 31u) & ~31u));
            xprintf("snap raw mode=%d x=%d y=%d w=%d h=%d frame=%lu t_ms=%lu bpp=8\r\n", mode, x, y, w, h,
                    (unsigned long)g_dpv_cam_ev.frames, (unsigned long)(now_us64() / 1000u));
            crc = con_dump_region("sr", g_frame, (uint32_t)w, 0, 0, w, h);
            xprintf("snap end bytes=%lu crc=%08lx\r\n", (unsigned long)(w * h), (unsigned long)crc);
        } else {
            xprintf("snap err raw (no frame in 2 s)\r\n");
        }
        dpv_cam_stop();
        (void)dpv_cam_twin_set(mode, 0, 0, 0, 0, 0);
        if (dpv_cam_dp_setup(1) != 0 || (!g_paused && dpv_cam_start() != 0)) xprintf("snap err camera restart\r\n");
        g_core.t_last_frame_ms = dpv_core_ms(&g_core);
        dpv_pipe_reset_tracker(&g_pipe);
    }
}

static void con_lrun(void *ctx, int on, int k)
{
    (void)ctx;
    if (on) {
        char lens[6 * 9 + 1];
        const float lv[6] = {g_pipe.lens_phys.fx, g_pipe.lens_phys.fy, g_pipe.lens_phys.cx, g_pipe.lens_phys.cy,
                             g_pipe.lens_phys.k[0], g_pipe.lens_phys.k[1]};
        con_hex_f32(lens, lv, 6);
        s_lrun_k = k;
        s_lrun_rows = 0;
        s_lrun_prev_us = 0;
        s_lrun_on = 1;
        xprintf("lrun on k=%d w=%d h=%d lm_scale=16 mode=%d lens=%s\r\n", k, DPV_CAM_W, DPV_CAM_H, dpv_cam_twin_mode(), lens);
    } else {
        s_lrun_on = 0;
        xprintf("lrun off rows=%lu\r\n", (unsigned long)s_lrun_rows);
    }
}

static char *con_b64(char *o, const uint8_t *p, uint32_t n)
{
    static const char t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint32_t i;
    for (i = 0; i + 2u < n; i += 3u) {
        const uint32_t v = ((uint32_t)p[i] << 16) | ((uint32_t)p[i + 1] << 8) | p[i + 2];
        *o++ = t[(v >> 18) & 63u];
        *o++ = t[(v >> 12) & 63u];
        *o++ = t[(v >> 6) & 63u];
        *o++ = t[v & 63u];
    }
    if (n - i == 1u) {
        const uint32_t v = (uint32_t)p[i] << 16;
        *o++ = t[(v >> 18) & 63u];
        *o++ = t[(v >> 12) & 63u];
        *o++ = '=';
        *o++ = '=';
    } else if (n - i == 2u) {
        const uint32_t v = ((uint32_t)p[i] << 16) | ((uint32_t)p[i + 1] << 8);
        *o++ = t[(v >> 18) & 63u];
        *o++ = t[(v >> 12) & 63u];
        *o++ = t[(v >> 6) & 63u];
        *o++ = '=';
    }
    *o = '\0';
    return o;
}

/* one lrun row after a processed camera frame: the board's own outputs (dp_frame_t), the E1 eye-head flag and, on every
 * k-th row with a face, the merged landmarks x, y as int16 pixels x 16 (little-endian, base64); CRC-32 of the text */
static void con_lrun_row(const dpv_camframe_t *f)
{
    static char line[3300] DPV_SRAM("twin_lrow");   /* SRAM, as con_dump_region's */
    static int16_t q[MPG_NUM_LANDMARKS * 2] DPV_SRAM("twin_lq");
    const dp_frame_t *fr = &g_core.last_fr;
    const uint32_t per = s_lrun_prev_us ? (uint32_t)(f->t_cap_us - s_lrun_prev_us) : 0u;
    char *o = line;
    int i;
    s_lrun_prev_us = f->t_cap_us;
    o += sprintf(o, "lr %lu %lu %lu %lu %04x %u %u g=", (unsigned long)s_lrun_rows, (unsigned long)f->frame_id,
                 (unsigned long)f->t_ms, (unsigned long)per, (unsigned)fr->flags, (unsigned)g_pipe.last_gaze.why,
                 (unsigned)g_gaze.e1_eye_ok);
    con_hex_f32(o, fr->gaze, 3);
    o += strlen(o);
    o += sprintf(o, " ypr=");
    con_hex_f32(o, fr->head_ypr_deg, 3);
    o += strlen(o);
    o += sprintf(o, " iod=");
    con_hex_f32(o, &fr->iod_px, 1);
    o += strlen(o);
    o += sprintf(o, " lid=");
    con_hex_f32(o, fr->lid, 2);
    o += strlen(o);
    o += sprintf(o, " pres=");
    con_hex_f32(o, &fr->presence, 1);
    o += strlen(o);
    if ((fr->flags & DP_FF_FACE) && (s_lrun_rows % (uint32_t)s_lrun_k) == 0u) {
        for (i = 0; i < MPG_NUM_LANDMARKS; ++i) {
            const float vx = g_pipe.lm[3 * i] * (float)DPV_CAM_W * 16.0f, vy = g_pipe.lm[3 * i + 1] * (float)DPV_CAM_H * 16.0f;
            q[2 * i] = (int16_t)(vx > 32767.0f ? 32767 : vx < -32768.0f ? -32768 : (int)(vx + (vx >= 0.0f ? 0.5f : -0.5f)));
            q[2 * i + 1] = (int16_t)(vy > 32767.0f ? 32767 : vy < -32768.0f ? -32768 : (int)(vy + (vy >= 0.0f ? 0.5f : -0.5f)));
        }
        o += sprintf(o, " lm=");
        o = con_b64(o, (const uint8_t *)q, (uint32_t)sizeof(q));
    }
    sprintf(o, " c=%08lx", (unsigned long)dpv_crc32(0u, (const uint8_t *)line, (uint32_t)(o - line)));
    xprintf("%s\r\n", line);
    s_lrun_rows++;
}
#endif /* DPV_TWIN_CAM */

static int con_cam_rd(void *ctx, uint16_t reg, uint8_t *v)
{
    (void)ctx;
    return dpv_cam_reg_read(reg, v);
}

static int con_cam_wr(void *ctx, uint16_t reg, uint8_t v)
{
    (void)ctx;
    return dpv_cam_reg_write(reg, v);
}

static void con_cam_stats(void *ctx, uint32_t *luma, uint32_t *frames)
{
    (void)ctx;
    *luma = g_core.last_fr.scene_luma;
    *frames = g_core.frames_processed;
}

static void con_sd_on(void *ctx, int on)
{
    (void)ctx;
    g_dpv_sd.on = (uint8_t)on;
}

/* after an injected frame with fdbg on: every stage's CRC-32 / bytes / calls (dpv_stagedbg.h) */
static void con_sd_print(void)
{
    char line[DPV_SD_N * 32 + 16];
    int i;
    strcpy(line, "inj sd");
    for (i = 0; i < DPV_SD_N; ++i)
        xsprintf(line + strlen(line), " %s=%08lx/%lu/%lu", dpv_sd_name(i), (unsigned long)g_dpv_sd.crc[i],
                 (unsigned long)g_dpv_sd.bytes[i], (unsigned long)g_dpv_sd.calls[i]);
    xprintf("%s\r\n", line);
}

/* fdump: hex chunks of one buffer, "inj <tag> <off> <hex> <crc32>" per 1024 bytes */
static void con_dump_chunks(const char *tag, const uint8_t *p, uint32_t n)
{
    static char line[2 * 1024 + 48];
    uint32_t off, i, k;
    static const char hx[] = "0123456789abcdef";
    for (off = 0; off < n; off += 1024u) {
        k = n - off < 1024u ? n - off : 1024u;
        xsprintf(line, "inj %s %lu ", tag, (unsigned long)off);
        {
            char *q = line + strlen(line);
            for (i = 0; i < k; ++i) {
                *q++ = hx[p[off + i] >> 4];
                *q++ = hx[p[off + i] & 15u];
            }
            xsprintf(q, " %08lx", (unsigned long)dpv_crc32(0u, p + off, k));
        }
        xprintf("%s\r\n", line);
    }
}

static void con_tdump(void *ctx)
{
    const dpv_net_t *n = g_pipe.lmk;   /* the landmark model in use (F4 192: the R192 chain) */
    const dpv_tensor_t *ti = &n->in[0];
    const uint32_t sd = g_dpv_sd.crc[DPV_SD_LMK_IN];
    const uint8_t *src = (const uint8_t *)ti->data;
    const char *name = "tensor";
    uint32_t crc = dpv_crc32(0u, src, ti->bytes);
    int k;
    (void)ctx;
    if (crc != sd && g_pipe_stage && dpv_crc32(0u, g_pipe_stage, ti->bytes) == sd) {
        src = g_pipe_stage;   /* the Invoke reused the tensor's bytes; the staging buffer still holds the crop */
        name = "stage";
        crc = sd;
    } else if (crc != sd) {
        name = "none";
    }
    xprintf("inj ti src=%s bytes=%lu crc=%08lx sd=%08lx\r\n", name, (unsigned long)ti->bytes, (unsigned long)crc,
            (unsigned long)sd);
    con_dump_chunks("ti", src, ti->bytes);
    for (k = 0; k < n->n_out; ++k) {
        const dpv_tensor_t *to = &n->out[k];
        xprintf("inj to %d bytes=%lu crc=%08lx\r\n", k, (unsigned long)to->bytes,
                (unsigned long)dpv_crc32(0u, (const uint8_t *)to->data, to->bytes));
        con_dump_chunks("to", (const uint8_t *)to->data, to->bytes);
    }
    xprintf("inj tdump end\r\n");
}

/* frun histograms: quantile = the upper edge of the bin where the count reaches it */
static uint32_t rh_quant(const uint16_t *b, int nb, uint32_t bin_us, uint32_t n, uint32_t num, uint32_t den)
{
    uint32_t need = (n * num + den - 1u) / den, acc = 0;
    int i;
    if (need == 0u) need = 1u;
    for (i = 0; i < nb; ++i) {
        acc += b[i];
        if (acc >= need) return (uint32_t)(i + 1) * bin_us;
    }
    return (uint32_t)nb * bin_us;
}

static void rh_print(const char *name, const uint16_t *b, int nb, uint32_t bin_us, uint32_t mx)
{
    static char line[64 * 12 + 32];
    uint32_t n = 0;
    int i, m = 0, len = 0;
    for (i = 0; i < nb; ++i) n += b[i];
    xprintf("fh %s n=%lu p50=%lu p95=%lu max=%lu bin=%lu ovf=%u ceil=%lu\r\n", name, (unsigned long)n,
            (unsigned long)rh_quant(b, nb, bin_us, n, 1u, 2u), (unsigned long)rh_quant(b, nb, bin_us, n, 95u, 100u),
            (unsigned long)mx, (unsigned long)bin_us, (unsigned)b[nb - 1], (unsigned long)(nb - 1) * bin_us);
    for (i = 0; i < nb; ++i) {
        if (!b[i]) continue;
        if (m == 0) {
            xsprintf(line, "fh %s b ", name);
            len = (int)strlen(line);
        }
        xsprintf(line + len, "%s%d:%u", m ? "," : "", i, (unsigned)b[i]);
        len += (int)strlen(line + len);
        if (++m == 64) {
            xprintf("%s\r\n", line);
            m = 0;
        }
    }
    if (m) xprintf("%s\r\n", line);
}

static void con_run_hist(void *ctx, int on)
{
    static const char *const nm[DPV_ST_PERIOD] = {"wait", "det", "crop", "lmk", "meas", "gA", "mm", "gB", "tx", "jpg"};
    int k;
    (void)ctx;
    if (on) {
        dpv_run_hist_reset(1);
        return;
    }
    g_dpv_rh.on = 0;
    xprintf("fh frames=%lu staged=%lu\r\n", (unsigned long)g_dpv_rh.frames, (unsigned long)g_dpv_rh.n_st);
    rh_print("per", g_dpv_rh.per, DPV_RH_PER_BINS, DPV_RH_PER_BIN_US, g_dpv_rh.per_max);
    for (k = 0; k < DPV_ST_PERIOD; ++k) rh_print(nm[k], g_dpv_rh.st[k], DPV_RH_ST_BINS, DPV_RH_ST_BIN_US, g_dpv_rh.st_max[k]);
    xprintf("fh end\r\n");
}

/* x: run-time experiment switches (dpv_console.h). Nothing is stored; a reset boots the build's defaults. */

#if DPV_F4
#define F4_ON s_f4_on
#else
#define F4_ON 0
#endif

static int con_xset(void *ctx, const char *key, int32_t val, char *out, int cap)
{
    mpg_tracker_t *tr = &g_pipe.tr;
    int rc = 0;
    (void)ctx;
    if (key) {
        if (strcmp(key, "trk") == 0 && (val == 0 || val == 1)) {
            tr->opt.track_only = (int)val;
            tr->redetect = 1;   /* the next frame runs the detector either way (a clean start for the new mode) */
        } else if (strcmp(key, "trk_ms") == 0 && val >= 0 && val <= 600000) {
            tr->opt.redetect_ms = (uint32_t)val;
        } else if (strcmp(key, "roi") == 0 && (val == 0 || val == 1)) {
            tr->opt.roi_mode = (int)val;   /* tracking ROI: 0 MediaPipe's landmark box, 1 detector-equivalent (build's deq) */
        } else if (strcmp(key, "fs") == 0 && (val == 0 || (val == 1 && (!DPV_FRAME_IN_ARENA || F4_ON)))) {
            g_pipe.release_before_lmk = (uint8_t)val;   /* between frames: the next frame follows the new order */
#if DPV_F4
        } else if (strcmp(key, "lm") == 0 && (val == 192 || val == 256) && f4_set(val == 192) == 0) {
            /* F4 two-stage landmark stage (192, frame released before the landmark Invoke) or configuration C (256) */
        } else if (strcmp(key, "f4clr") == 0) {
            memset(g_chain.t_sum, 0, sizeof(g_chain.t_sum));
            memset(g_chain.t_max, 0, sizeof(g_chain.t_max));
            g_chain.n = 0;
            g_eye.n_band = g_eye.n_late = g_eye.n_run = g_eye.n_fail = g_eye.n_clip = g_eye.n_skip = 0;
            g_eye.band_us = g_eye.crop_us = g_eye.net_us = g_eye.net_max_us = 0;
#endif
        } else if (strcmp(key, "fit") == 0 && (val == 0 || val == 1)) {
            g_pipe.fit_every = (uint8_t)val;
            g_pipe.fit_sum = g_pipe.fit_max = g_pipe.fit_n = 0;
        } else if (strcmp(key, "relief") == 0 && val >= 500 && val <= 1500) {
            g_pipe.mopts.fit_relief = (float)val / 1000.0f;   /* mesh fit: z scaled about the rigid mesh's mean z */
        } else if (strcmp(key, "gzr") == 0 && (val == 0 || val == 1)) {
            g_gaze.rate_mode = val ? DPV_GZ_RATE_EVERY : DPV_GZ_RATE_AUTO;   /* gaze on every face frame, or AUTO */
        } else if (strcmp(key, "hr") == 0 && (val == 0 || val == 1)) {
            g_gaze.head_rfit = (uint8_t)val;
#if DPV_CLIP_GATE
        } else if (strcmp(key, "cg") == 0 && (val == 0 || val == 1)) {
            g_pipe.clip_on = (uint8_t)val;   /* face clipping gate (dpv_clip.h) */
            dpv_clip_reset(&g_pipe.clip);
        } else if (strcmp(key, "cgh") == 0 && (val == 0 || val == 1)) {
            g_pipe.clip_head = (uint8_t)val;   /* its head gate (head_R / head pitch past the head cut-off) */
#endif
        } else if (strcmp(key, "gz") == 0 && gaze_runner_set_head(&g_gaze, (int)val) == 0) {
            dpv_core_refresh_caps(&g_core);
        } else {
            rc = -1;
        }
    }
    snprintf(out, (size_t)cap, "x trk=%d roi=%d trk_ms=%lu redet=%lu/%lu/%lu/%lu/%lu/%lu tf=%lu dr=%lu gz=%d gzp=%d fs=%d up=%lu/%lu fit=%d:%lu/%lu/%lu relief=%d hr=%d gzr=%d cg=%d cgh=%d clip=%lu/%lu/%lu/%lu/%lu/%lu",
             tr->opt.track_only, tr->opt.roi_mode,
             (unsigned long)tr->opt.redetect_ms, (unsigned long)tr->n_redet[0], (unsigned long)tr->n_redet[1],
             (unsigned long)tr->n_redet[2], (unsigned long)tr->n_redet[3], (unsigned long)tr->n_redet[4],
             (unsigned long)tr->n_redet[5], (unsigned long)tr->n_track_frames, (unsigned long)tr->n_det_frames, (int)g_gaze.head_sel,
             (int)g_gaze.present, (int)g_pipe.release_before_lmk,
             (unsigned long)(s_con_up_n ? s_con_up_sum / s_con_up_n : 0u), (unsigned long)s_con_up_max, (int)g_pipe.fit_every,
             (unsigned long)(g_pipe.fit_n ? g_pipe.fit_sum / g_pipe.fit_n : 0u), (unsigned long)g_pipe.fit_max,
             (unsigned long)g_pipe.fit_n, (int)(g_pipe.mopts.fit_relief * 1000.0f + 0.5f), (int)g_gaze.head_rfit,
             (int)(g_gaze.rate_mode == DPV_GZ_RATE_EVERY), (int)g_pipe.clip_on, (int)g_pipe.clip_head,
             (unsigned long)g_pipe.clip.frames, (unsigned long)g_pipe.clip.n_gaze, (unsigned long)g_pipe.clip.n_lid,
             (unsigned long)g_pipe.clip.n_head, (unsigned long)g_pipe.clip.n_shrink, (unsigned long)g_pipe.clip.n_iris);
#if DPV_F4
    {   /* F4 and camera line before the x line: per-part means/maxima (us), eye stage, datapath event counters */
        const uint32_t n = g_chain.n ? g_chain.n : 1u, r = g_eye.n_run ? g_eye.n_run : 1u, b = g_eye.n_band ? g_eye.n_band : 1u;
        xprintf("xf4 lm=%d ok=%d n=%lu a=%lu/%lu b=%lu/%lu h=%lu/%lu eyes=%lu/%lu ecrop=%lu band=%lu runs=%lu bands=%lu late=%lu "
                "clip=%lu skip=%lu fail=%lu cam frames=%lu dma_err=%lu spurious=%lu other=%lu last_event=%ld\r\n",
                s_f4_on ? 192 : 256, (int)s_f4_ok, (unsigned long)g_chain.n, (unsigned long)(g_chain.t_sum[0] / n),
                (unsigned long)g_chain.t_max[0], (unsigned long)(g_chain.t_sum[1] / n), (unsigned long)g_chain.t_max[1],
                (unsigned long)(g_chain.t_sum[2] / n), (unsigned long)g_chain.t_max[2], (unsigned long)(g_eye.net_us / r),
                (unsigned long)g_eye.net_max_us, (unsigned long)(g_eye.crop_us / r), (unsigned long)(g_eye.band_us / b),
                (unsigned long)g_eye.n_run, (unsigned long)g_eye.n_band, (unsigned long)g_eye.n_late, (unsigned long)g_eye.n_clip,
                (unsigned long)g_eye.n_skip, (unsigned long)g_eye.n_fail, (unsigned long)g_dpv_cam_ev.frames,
                (unsigned long)g_dpv_cam_ev.dma_errors, (unsigned long)g_dpv_cam_ev.spurious, (unsigned long)g_dpv_cam_ev.other,
                (long)(int32_t)g_dpv_cam_ev.last_event);
    }
#endif
    return rc;
}

static void console_init(void)
{
    dpv_console_env_t env;
    memset(s_con_uv, 128, sizeof(s_con_uv));
    s_clk_boot_ok = hx_drv_scu_get_pdhsc_clk_cfg(&s_clk_boot) == SCU_NO_ERROR;
    memset(&env, 0, sizeof(env));
    env.print = con_print;
    env.now_ms = con_now_ms;
    env.buf = (uint8_t *)DPV_CON_Y_ADDR;
    env.buf_bytes = DPV_CON_Y_BYTES;
#if !DPV_TWIN_CAM
    env.fclk_get = con_fclk_get;
    env.fclk_set = con_fclk_set;
    env.fclk_restore = con_fclk_restore;
    env.model_ok = con_model_ok;
    env.bench = con_bench;
#endif
    env.run = con_run;
    env.still_begin = con_still_begin;
    env.still_end = con_still_end;
    env.cam_rd = con_cam_rd;
    env.cam_wr = con_cam_wr;
    env.cam_stats = con_cam_stats;
    env.sd_on = con_sd_on;
    env.tdump = con_tdump;
    env.run_hist = con_run_hist;
    env.xset = con_xset;
#if DPV_TWIN_CAM
    env.snap = con_snap;
    env.cam_mode = con_cam_mode;
    env.lrun = con_lrun;
#endif
    dpv_console_init(&g_con, &env);
    memset((void *)DPV_CON_Y_ADDR, 0, DPV_CON_Y_BYTES);
    s_uart0 = hx_drv_uart_get_dev(USE_DW_UART_0);
    if (!s_uart0 || s_uart0->uart_control(UART_CMD_SET_RXINT_BUF, NULL) < 0 ||
        s_uart0->uart_control(UART_CMD_SET_RXCB, (void *)uart0_rx_cb) < 0 || s_uart0->uart_control(UART_CMD_SET_RXINT, (void *)1) < 0) {
        xprintf("console: UART0 receive not available\r\n");
        return;
    }
    xprintf("console ready (help): y=0x%08lx ring=0x%08lx clk_boot=%d half=%d\r\n", (unsigned long)DPV_CON_Y_ADDR,
            (unsigned long)(uintptr_t)DPV_CON_RING_PTR, s_clk_boot_ok, DPV_CON_HALF);
    dpv_console_line(&g_con, "cam");   /* the sensor as booted: exposure, gain, frame length (luma once frames come) */
}

static void console_poll(void)
{
    static uint8_t chunk[256];
    const uint8_t *const ring = DPV_CON_RING_PTR;
    static uint32_t drops_seen;
    while (s_con_head != s_con_tail) {
        uint32_t n = 0;
        while (n < sizeof(chunk) && s_con_head != s_con_tail) {
            chunk[n++] = ring[s_con_tail & (DPV_CON_RING_BYTES - 1u)];
            s_con_tail++;
        }
        dpv_console_feed(&g_con, chunk, n);
        hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
    }
    dpv_console_poll(&g_con);
    if (s_con_drops != drops_seen) {
        drops_seen = s_con_drops;
        xprintf("console: receive ring full, %lu bytes dropped\r\n", (unsigned long)drops_seen);
    }
}
#endif

/* ------------------------------------------------------------------------------------------------ pin mux */
void pinmux_init(void)
{
    SCU_PINMUX_CFG_T cfg;
    hx_drv_scu_get_all_pinmux_cfg(&cfg);
    cfg.pin_pb0 = SCU_PB0_PINMUX_UART0_RX_1;    /* USB console */
    cfg.pin_pb1 = SCU_PB1_PINMUX_UART0_TX_1;
    cfg.pin_pb6 = SCU_PB6_PINMUX_UART1_RX;      /* XIAO D6 (GPIO43) -> WE2 */
    cfg.pin_pb7 = SCU_PB7_PINMUX_UART1_TX;      /* WE2 -> XIAO D7 (GPIO44); not PB5 as in the SDK's evt_uartcomm */
    cfg.pin_pa0 = SCU_PA0_PINMUX_AON_GPIO0_0;   /* input only: shares the net with the XIAO buzzer PWM */
    hx_drv_scu_set_all_pinmux_cfg(&cfg, 1);
    hx_drv_scu_set_PB6_pinmux(SCU_PB6_PINMUX_UART1_RX, 1);     /* driver pull set-up: UART pull-up */
    hx_drv_scu_set_PB7_pinmux(SCU_PB7_PINMUX_UART1_TX, 1);
    hx_drv_scu_set_PA0_pinmux(SCU_PA0_PINMUX_AON_GPIO0_0, 1);  /* driver pull set-up for PA0: pull disabled */
}

/* ------------------------------------------------------------------------------------------------ reset cause
 * The SDK has no reset-cause register API. The app keeps a marker in the AON software register "APP Used1"
 * (hx_drv_swreg_aon_set_appused1; no particular use in the SDK, used only by the SDK's PMU sleep examples, which this app
 * does not run): DPV_MARK_RUN while running, DPV_MARK_STALL while the stall watchdog lets the hardware watchdog expire.
 * At boot: DPV_MARK_STALL = the deliberate watchdog reset happened (HEALTH bit 15, and no second one this run);
 * DPV_MARK_RUN = some other reset while running (watchdog after a hang, or a RESETN pulse; bit 17); anything else = a
 * power-up. To check at bring-up: that the register keeps its value over a watchdog reset and a RESETN pulse and reads
 * something else after a power cycle. */
#define DPV_MARK_RUN 0x44505652u     /* "DPVR" */
#define DPV_MARK_STALL 0x44505753u   /* "DPWS" */
#define DPV_MARK_RAM_MAGIC 0x4D41524Bu   /* "MARK" */

/* the DTCM copy (dpv_mark.h) */
static volatile struct {
    uint32_t magic, v, nv;
} s_mark_ram __attribute__((section(".noinit")));

void dpv_mark_set(uint32_t v)
{
    hx_drv_swreg_aon_set_appused1(v);
    s_mark_ram.v = v;
    s_mark_ram.nv = ~v;
    s_mark_ram.magic = DPV_MARK_RAM_MAGIC;
    __DSB();
}

uint32_t dpv_mark_get(int *src)
{
    uint32_t a = 0;
    hx_drv_swreg_aon_get_appused1(&a);
    if (a != 0u) {
        *src = DPV_MARK_SRC_AON;
        return a;
    }
    if (s_mark_ram.magic == DPV_MARK_RAM_MAGIC && s_mark_ram.nv == ~s_mark_ram.v && s_mark_ram.v != 0u) {
        *src = DPV_MARK_SRC_RAM;
        return s_mark_ram.v;
    }
    *src = DPV_MARK_SRC_NONE;
    return 0;
}

const char *dpv_mark_src_name(int src)
{
    return src == DPV_MARK_SRC_AON ? "aon" : src == DPV_MARK_SRC_RAM ? "ram" : "none";
}

static uint32_t reset_cause_at_boot(void)
{
    int src = DPV_MARK_SRC_NONE;
    const uint32_t mark = dpv_mark_get(&src);
    xprintf("boot mark=0x%08lx src=%s\r\n", (unsigned long)mark, dpv_mark_src_name(src));
    dpv_mark_set(DPV_MARK_RUN);
    if (mark == DPV_MARK_STALL) return DPV_ERR_WDT_RESET;
    if (mark == DPV_MARK_RUN) return DPV_ERR_RESET_RUNNING;
    return 0;
}

/* ------------------------------------------------------------------------------------------------ models */
/* dpv_models.c: each model is hashed before TFLM sees it, and a mismatch is never loaded */
static int models_hash(void *user, int which, uint8_t out[32])
{
    const dpv_model_info_t *mi = &DPV_MODEL_INFO[which];
    (void)user;
    if (mi->bytes == 0u) return -1;   /* unknown size: presence is checked by the loader */
    dpv_sha256((const void *)(DPV_XIP_BASE + mi->flash_off), mi->bytes, out);
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);   /* about 2.6 MB of XIP reads in all (estimate 0.1-0.2 s) */
    return 0;
}

static int models_load(void *user, int which)
{
    static const char *names[DPV_MODEL_COUNT] = {"detector", "landmarks", "gaze A", "gaze B"};
    uint8_t *pers[DPV_MODEL_COUNT] = {s_pers_det, s_pers_lmk, s_pers_gaze_a, s_pers_gaze_b};
    const uint32_t pbytes[DPV_MODEL_COUNT] = {DPV_PERSIST_DET_BYTES, DPV_PERSIST_LMK_BYTES, DPV_PERSIST_GAZE_A_BYTES,
                                              DPV_PERSIST_GAZE_B_BYTES};
    char line[128];
    const int rc = dpv_tflm_load(which, DPV_XIP_BASE + DPV_MODEL_INFO[which].flash_off, pers[which], pbytes[which], &g_net[which]);
    (void)user;
    if (rc == DPV_TFLM_OK) {
        uint32_t ops, pr, eu;
        dpv_tflm_op_counts(which, &ops, &pr, &eu);
        snprintf(line, sizeof(line), "%s: arena used %lu B, %lu ops (%lu ethos-u, %lu DP_PRELU)", names[which],
                 (unsigned long)dpv_tflm_arena_used(which), (unsigned long)ops, (unsigned long)eu, (unsigned long)pr);
    } else {
        snprintf(line, sizeof(line), "%s: load failed (%d)", names[which], rc);
    }
    xprintf("%s\r\n", line);
    return rc;
}

static uint32_t bring_up_models(uint8_t h_det[8], uint8_t h_lmk[8], uint8_t h_gaze[8])
{
    uint8_t want[DPV_MODEL_COUNT][32], out8[DPV_MODEL_COUNT][8], loaded[DPV_MODEL_COUNT];
    dpv_models_ops_t ops;
    uint32_t err;
    int i;
    for (i = 0; i < DPV_MODEL_COUNT; ++i) memcpy(want[i], DPV_MODEL_INFO[i].sha256, 32);
    ops.hash = models_hash;
    ops.load = models_load;
    ops.user = NULL;
    err = dpv_models_bringup(&ops, (const uint8_t(*)[32])want, DPV_MODEL_COUNT, DPV_MODEL_GAZE_A, out8, loaded);
    for (i = 0; i < DPV_MODEL_COUNT; ++i)
        if (!loaded[i] && (err & DPV_ERR_MODEL_HASH) && memcmp(out8[i], want[i], 8) != 0)
            xprintf("model %d: SHA-256 differs from the build's models_info.h: not loaded\r\n", i);
    memcpy(h_det, out8[DPV_MODEL_DET], 8);
    memcpy(h_lmk, out8[DPV_MODEL_LMK], 8);
    memcpy(h_gaze, out8[DPV_MODEL_GAZE_A], 8);   /* HELLO carries one gaze hash: graph A identifies the gaze model */
    return err;
}

/* ------------------------------------------------------------------------------------------------ main */
int app_main(void)
{
    uint32_t wake0 = 0, wake1 = 0, err = 0, dma_seen = 0, spurious_seen = 0, uart_err_seen = 0, reset_cause;
    int starving = 0;
    dpv_platform_t plat;
    dpv_core_mem_t mem;
    uint8_t h_det[8], h_lmk[8], h_gaze[8];
    uint8_t *arena, *autofill;
    WATCHDOG_CFG_T wdg;

    hx_drv_pmu_get_ctrl(PMU_pmu_wakeup_EVT, &wake0);
    hx_drv_pmu_get_ctrl(PMU_pmu_wakeup_EVT1, &wake1);
    if (!((wake0 == PMU_WAKEUP_NONE) && (wake1 == PMU_WAKEUPEVENT1_NONE))) hx_lib_pm_ctrl_fromPMUtoCPU(NULL);
    xprintf("dashpal_vision %d.%d.%d\r\n", DPV_FW_MAJOR, DPV_FW_MINOR, DPV_FW_PATCH);
#if DPV_L0_PROBE
    dpv_l0_boot_check();   /* L0 probe build only: reads the probe's marker before reset_cause_at_boot() replaces it */
#endif
    reset_cause = reset_cause_at_boot();
    if (reset_cause) xprintf("reset cause: %s\r\n", reset_cause == DPV_ERR_WDT_RESET ? "stall watchdog" : "reset while running");

    /* models run in place from the QSPI flash */
    hx_lib_spi_eeprom_open(USE_DW_SPI_MST_Q);
    hx_lib_spi_eeprom_enable_XIP(USE_DW_SPI_MST_Q, true, FLASH_QUAD, true);

    /* hardware watchdog: reset after DPV_WDT_PERIOD_MS without a feed from the main loop */
    wdg.period = DPV_WDT_PERIOD_MS;
    wdg.ctrl = WATCHDOG_CTRL_CPU;
    wdg.state = WATCHDOG_STATE_DC;
    wdg.type = WATCHDOG_RESET;
    hx_drv_watchdog_start(WATCHDOG_ID_0, &wdg, NULL);

    /* temperature sensor: the controller block sits 0x40 above the analog block (TS_CTRL_BASEADDR, WE2_device_addr.h;
     * the usage the driver header documents) */
    hx_drv_ts_ctrl_init(TS_CTRL_BASEADDR);
    hx_drv_ts_ctrl_set_enable(1);

    /* SRAM (linker-placed, see above): a16w8 puts the camera frame and the landmark staging buffer at the top of the arena
     * (dpv_config.h explains the rule that keeps them apart from the detector's activations); qat8 has a separate frame */
    arena = s_arena;
#if DPV_FRAME_IN_ARENA
    g_frame = arena + DPV_ARENA_BYTES - DPV_ALIGN32(DPV_FRAME_BYTES);
    g_stage = g_frame - DPV_ALIGN32(DPV_LMK_STAGE_BYTES);
#elif DPV_FRAME_SPLIT
#if DPV_FRAME_Y_MAIN
    g_frame = s_frame;                          /* Y, then U and V, in main SRAM (outside the arena) */
#else
    g_frame = (uint8_t *)DPV_FRAME_Y_SRAM2;   /* Y in SRAM2; U and V in s_frame */
#endif
    g_stage = NULL;
#else
    g_frame = s_frame;
    g_stage = NULL;
#endif
    mem.tx_slots = s_txq;
    mem.rx_buf = s_rx_ring;
    s_rx_dma = s_dma_small;
    autofill = s_dma_small + 32;
    g_aim = s_aim;
    g_jpeg = s_jpeg;
    memset(g_aim + DPV_AIM_SRC_BYTES, 128, DPV_AIM_SRC_BYTES / 2u);   /* neutral chroma for the TPG (dpv_cam.h) */
    mem.aim_src = g_aim;
    mem.jpeg = g_jpeg;
#if DPV_CROP_PROF
    {   /* crop profile build: is the D-cache on, and how does the MPU map the code, the arena (SRAM0/1) and SRAM2? */
        uint32_t i, nreg = (MPU->TYPE >> MPU_TYPE_DREGION_Pos) & 0xFFu;
        xprintf("crp boot ccr=0x%08lx dc=%d ic=%d mpu_ctrl=0x%08lx regions=%lu mair0=0x%08lx mair1=0x%08lx arena=0x%08lx\r\n",
                (unsigned long)SCB->CCR, (SCB->CCR & SCB_CCR_DC_Msk) != 0u, (SCB->CCR & SCB_CCR_IC_Msk) != 0u,
                (unsigned long)MPU->CTRL, (unsigned long)nreg, (unsigned long)MPU->MAIR0, (unsigned long)MPU->MAIR1,
                (unsigned long)(uintptr_t)s_arena);
        for (i = 0; i < nreg && i < 16u; ++i) {
            MPU->RNR = i;
            if (MPU->RLAR & 1u)
                xprintf("crp mpu r=%lu rbar=0x%08lx rlar=0x%08lx\r\n", (unsigned long)i, (unsigned long)MPU->RBAR,
                        (unsigned long)MPU->RLAR);
        }
    }
#endif
    xprintf("landmark variant %s; SRAM plan %lu of %lu B\r\n", DPV_LMK_VARIANT_NAME, (unsigned long)DPV_SRAM_TOTAL_BYTES,
            (unsigned long)DPV_SRAM_REGION_BYTES);

    /* NPU and models */
    dpv_tflm_set_arena(arena, DPV_ARENA_BYTES);
    dpv_tflm_set_clock(tflm_now_us);
    memset(h_det, 0, sizeof(h_det));
    memset(h_lmk, 0, sizeof(h_lmk));
    memset(h_gaze, 0, sizeof(h_gaze));
    if (dpv_tflm_npu_init() != 0) {
        err |= DPV_ERR_NPU_INIT;
        xprintf("Ethos-U55 init failed\r\n");
    } else {
        err |= bring_up_models(h_det, h_lmk, h_gaze);   /* hash, then load only what matches */
    }
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
#if DPV_L0_PROBE
    /* L0 probe build only: invoke times from flash, then the detector from an SRAM2 copy (reloaded from flash after) */
    dpv_l0_models(g_net, now_us64);
    if (g_net[DPV_MODEL_DET].ready)
        dpv_l0_sram_model(&g_net[DPV_MODEL_DET], DPV_XIP_BASE + DPV_MODEL_INFO[DPV_MODEL_DET].flash_off,
                          DPV_MODEL_INFO[DPV_MODEL_DET].bytes, s_pers_det, DPV_PERSIST_DET_BYTES, now_us64);
#if DPV_L0_CAND
    {
        uint8_t *const cp[3] = {s_pers_lmk, s_pers_gaze_a, s_pers_gaze_b};
        const uint32_t cb[3] = {DPV_PERSIST_LMK_BYTES, DPV_PERSIST_GAZE_A_BYTES, DPV_PERSIST_GAZE_B_BYTES};
        dpv_l0_cands(g_net, arena, DPV_ARENA_BYTES, cp, cb, now_us64);   /* L0 candidate build only (dpv_l0_probe.h) */
    }
#endif
#endif

#if DPV_FRAME_IN_ARENA
    /* a16w8 landmark crop: straight into the input tensor when the tensor does not overlap the camera frame (T1's model:
     * the TFLM plan puts it low in the arena), else through the staging buffer below the frame (memmove after the last
     * frame read). Without staging the staging area is free, so the models that run while the frame is alive (detector)
     * or while the next frame is captured (gaze graphs) may use everything below the frame. */
    {
        const dpv_net_t *lm = &g_net[DPV_MODEL_LMK];
        const uint8_t *in = lm->ready ? (const uint8_t *)lm->in[0].data : NULL;
        const int overlap = in && in < g_frame + DPV_FRAME_BYTES && in + lm->in[0].bytes > g_frame;
        g_pipe_stage = overlap ? g_stage : NULL;
        g_shared_limit = overlap ? DPV_ARENA_SHARED_LIMIT : DPV_ARENA_BYTES - DPV_ALIGN32(DPV_FRAME_BYTES);
        if (lm->ready && overlap && lm->in[0].bytes > DPV_LMK_STAGE_BYTES) err |= DPV_ERR_MODEL;
        xprintf("landmark crop: %s; arena below the frame: %lu B\r\n", overlap ? "staging buffer" : "direct",
                (unsigned long)g_shared_limit);
    }
#else
    g_pipe_stage = NULL;
    g_shared_limit = DPV_ARENA_BYTES;   /* qat8: the frame has its own buffer */
#endif

    /* the detector runs while the frame is alive and the gaze graphs while the next frame is captured: on a16w8 both must
     * stay below the frame; a gaze graph over the limit turns the gaze stage off */
    if (dpv_tflm_arena_used(DPV_MODEL_DET) > g_shared_limit) {
        err |= DPV_ERR_ARENA;
        xprintf("detector arena use %lu B exceeds %lu B (frame sharing)\r\n", (unsigned long)dpv_tflm_arena_used(DPV_MODEL_DET),
                (unsigned long)g_shared_limit);
    }
    g_gaze.graph_a = &g_net[DPV_MODEL_GAZE_A];
    g_gaze.graph_b = &g_net[DPV_MODEL_GAZE_B];
    {
        int i;
        for (i = DPV_MODEL_GAZE_A; i <= DPV_MODEL_GAZE_B; ++i)
            if (dpv_tflm_arena_used(i) > g_shared_limit) {
                err |= dpv_models_over_limit_err(i, DPV_MODEL_GAZE_A);   /* nothing: gaze off (bit 13) is not a camera error */
                g_gaze.graph_a = g_gaze.graph_b = NULL;
                xprintf("gaze graph arena use %lu B exceeds %lu B: gaze off\r\n", (unsigned long)dpv_tflm_arena_used(i),
                        (unsigned long)g_shared_limit);
            }
    }

    /* pipeline, gaze stage, core */
    g_gaze.arena_limit = g_shared_limit;
    g_gaze.now_us = pipe_now_us;
    g_gaze.rate_mode = DPV_GAZE_RATE_BOOT ? DPV_GZ_RATE_EVERY : DPV_GZ_RATE_AUTO;
    if (gaze_runner_init(&g_gaze) != 0) xprintf("gaze stage off (graphs missing or I/O not as in gaze_manifest.json)\r\n");
#if DPV_GAZE_CHEAD
    xprintf("gaze head at boot: %s; C head: %s (console 'x gz 0..3')\r\n", gaze_runner_head_name(), gaze_runner_chead_name());
#endif
    dpv_pipe_init(&g_pipe, &g_net[DPV_MODEL_DET], &g_net[DPV_MODEL_LMK], &g_gaze, (uint32_t)(now_us64() / 1000u));
    g_pipe.now_us = pipe_now_us;
    g_pipe.lmk_stage = g_pipe_stage;
    if (dpv_pipe_check_nets(&g_pipe) != 0) err |= DPV_ERR_MODEL;
#if DPV_F4
    f4_boot();   /* hash, copy and load the F4 parts */
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
#if DPV_F4_BOOT
    /* boot in the F4 stage (192, frame released before the landmark Invoke); configuration C if a part failed its hash,
     * copy or load (or did not fit the arena limit) */
    xprintf("f4 boot lm=%d\r\n", f4_set(1) == 0 ? 192 : 256);
#endif
#endif

    memset(&plat, 0, sizeof(plat));
    plat.now_us = plat_now_us;
    plat.tx_kick = plat_tx_kick;
    plat.lock = plat_lock;
    plat.unlock = plat_unlock;
    plat.camera_run = plat_camera_run;
    plat.camera_restart = plat_camera_restart;
    plat.release_frame = plat_release_frame;
    plat.jpeg_encode = plat_jpeg;
    plat.temp_c = plat_temp;
    plat.console = plat_console;
    plat.dma_wiped = plat_dma_wiped;
    dpv_core_init(&g_core, &plat, &mem, &g_pipe, h_det, h_lmk, h_gaze);
    dpv_core_set_err(&g_core, err | reset_cause);
    if (reset_cause == DPV_ERR_WDT_RESET) g_core.wdt_reset_allowed = 0;   /* one deliberate reset only (dpv_core.h) */
    if (uart1_init() != 0) xprintf("UART1 open failed\r\n");

    /* camera */
    dpv_cam_set_buffers((uint32_t)g_frame, (uint32_t)g_jpeg, (uint32_t)autofill);
#if DPV_FRAME_SPLIT
    dpv_cam_set_uv((uint32_t)s_frame_uv, (uint32_t)(s_frame_uv + DPV_FRAME_Y_BYTES / 4u));
#endif
    if (camera_up() != 0) {
        dpv_core_set_err(&g_core, DPV_ERR_CAM_INIT);
        xprintf("camera init failed\r\n");
    }
#if DPV_SENSOR_VTS && DPV_SENSOR_32FPS
#error "DPV_SENSOR_VTS or DPV_SENSOR_32FPS, not both"
#endif
#if DPV_SENSOR_VTS
    else {   /* frame length and AEC maximum exposure as the console's 'cam vts' / 'cam aec'; night bit per DPV_SENSOR_NIGHT */
        static const uint16_t r16[3] = {0x380E, 0x3A02, 0x3A14};
        static const uint16_t v16[3] = {DPV_SENSOR_VTS, DPV_SENSOR_AEC * 16u, DPV_SENSOR_AEC * 16u};
        uint8_t hi = 0, lo = 0, a00 = 0;
        int i, ok = 1;
        for (i = 0; i < 3; ++i) {
            ok &= dpv_cam_reg_write(r16[i], (uint8_t)(v16[i] >> 8)) == 0 && dpv_cam_reg_write((uint16_t)(r16[i] + 1u), (uint8_t)v16[i]) == 0;
            ok &= dpv_cam_reg_read(r16[i], &hi) == 0 && dpv_cam_reg_read((uint16_t)(r16[i] + 1u), &lo) == 0 &&
                  (uint16_t)((hi << 8) | lo) == v16[i];
        }
        ok &= dpv_cam_reg_read(0x3A00, &a00) == 0;
#if DPV_SENSOR_NIGHT >= 0
        a00 = (uint8_t)(DPV_SENSOR_NIGHT ? (a00 | 0x04u) : (a00 & ~0x04u));
        ok &= dpv_cam_reg_write(0x3A00, a00) == 0 && dpv_cam_reg_read(0x3A00, &hi) == 0 && hi == a00;
#endif
        xprintf("sensor vts=%u aec=%u night=%d ok=%d\r\n", (unsigned)DPV_SENSOR_VTS, (unsigned)DPV_SENSOR_AEC, (a00 >> 2) & 1, ok);
    }
#endif
#if DPV_SENSOR_32FPS
    else {   /* track L item 5: 32 fps (VTS 0x3D8 = 984 lines, 31.2 ms measured), longest exposure that keeps it */
        static const uint16_t r16[3] = {0x3A02, 0x3A14, 0x380E};   /* AEC max exposure 60 Hz, 50 Hz (lines), VTS */
        static const uint16_t v16[3] = {0x03D8 - 4u, 0x03D8 - 4u, 0x03D8};
        uint8_t a00 = 0, hi = 0, lo = 0;
        uint16_t was[3];
        int i, ok = dpv_cam_reg_read(0x3A00, &a00) == 0 && dpv_cam_reg_write(0x3A00, (uint8_t)(a00 & ~0x04u)) == 0;
        for (i = 0; i < 3; ++i) {   /* the values in force before (the sensor's defaults: the init table writes none) */
            ok &= dpv_cam_reg_read(r16[i], &hi) == 0 && dpv_cam_reg_read((uint16_t)(r16[i] + 1u), &lo) == 0;
            was[i] = (uint16_t)((hi << 8) | lo);
            ok &= dpv_cam_reg_write(r16[i], (uint8_t)(v16[i] >> 8)) == 0 && dpv_cam_reg_write((uint16_t)(r16[i] + 1u), (uint8_t)v16[i]) == 0;
        }
        xprintf("sensor 32fps vts=0x03D8 aec_max=0x03D4 night_ext=off ok=%d (was 3a00=0x%02x aec60=0x%04x aec50=0x%04x vts=0x%04x)\r\n",
                ok, a00, was[0], was[1], was[2]);
    }
#endif
#if DPV_FRAME_SPLIT
    {
        uint32_t a[3];
        dpv_cam_wdma3_addrs(a);
        xprintf("frame split y=0x%08lx u=0x%08lx v=0x%08lx (library had 0x%08lx 0x%08lx 0x%08lx) arena=%lu\r\n", (unsigned long)a[0],
                (unsigned long)a[1], (unsigned long)a[2], (unsigned long)g_dpv_cam_wdma3_lib[0], (unsigned long)g_dpv_cam_wdma3_lib[1],
                (unsigned long)g_dpv_cam_wdma3_lib[2], (unsigned long)DPV_ARENA_BYTES);
    }
#endif
#if DPV_L0_PROBE
    else {
        dpv_l0_camera(g_frame, &g_frame_t_lo, now_us64);   /* L0 probe build only: frame cadence, WDMA3 into SRAM2 */
    }
    dpv_l0_end();
#endif
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
    dpv_core_start(&g_core);
#if DPV_CONSOLE
    console_init();   /* after the boot lines; never changes a clock by itself */
#endif

    for (;;) {
        if (g_dpv_cam_ev.frame_ready) {
            dpv_camframe_t f;
            g_dpv_cam_ev.frame_ready = 0;
#if DPV_FRAME_SPLIT
            hx_InvalidateDCache_by_Addr((volatile void *)g_frame, (int32_t)DPV_FRAME_Y_BYTES);
            hx_InvalidateDCache_by_Addr((volatile void *)s_frame_uv, (int32_t)DPV_FRAME_UV_BYTES);
#else
            hx_InvalidateDCache_by_Addr((volatile void *)g_frame, (int32_t)DPV_FRAME_BYTES);
#endif
            {   /* widen the interrupt's 32-bit stamp to 64 bits */
                const uint64_t now = now_us64();
                g_frame_t_us = now - (uint64_t)((uint32_t)now - g_frame_t_lo);
            }
            memset(&f, 0, sizeof(f));
            f.img.fmt = MPG_FMT_YUV420;
            f.img.w = DPV_CAM_W;
            f.img.h = DPV_CAM_H;
            f.img.p0 = g_frame;
            f.img.stride0 = DPV_CAM_W;
#if DPV_FRAME_SPLIT
            f.img.u = s_frame_uv;
            f.img.v = s_frame_uv + DPV_FRAME_Y_BYTES / 4u;
#else
            f.img.u = g_frame + DPV_FRAME_U_OFFSET;
            f.img.v = g_frame + DPV_FRAME_V_OFFSET;
#endif
            f.img.stride_uv = DPV_FRAME_UV_STRIDE;
            f.img.uv_step = 1;
            f.img.yuv_matrix = DPV_YUV_MATRIX;
            f.img.yuv_fast = 1;
            f.frame_id = g_dpv_cam_ev.frames;
            f.t_cap_us = g_frame_t_us;
            f.t_ms = (uint32_t)(g_frame_t_us / 1000u);
#if DPV_TWIN_CAM
            if (s_snap.pending) {   /* this frame goes out as the snap and is not processed */
                con_snap_run();
                continue;
            }
#endif
#if DPV_CONSOLE
            if (dpv_console_inject(&g_con)) {   /* injected face: grey I420 (Y in SRAM2, U = V = 128 by a stride-0 row) */
#if DPV_CON_HALF
                con_upsample(g_frame);   /* over the camera's own Y plane (split frame: SRAM2) */
                f.img.p0 = g_frame;
#else
                f.img.p0 = (uint8_t *)DPV_CON_Y_ADDR;
#endif
                f.img.u = s_con_uv;
                f.img.v = s_con_uv;
                f.img.stride_uv = 0;
                dpv_core_on_frame(&g_core, &f);
                if (g_dpv_sd.on) con_sd_print();
                dpv_console_after_frame(&g_con, (g_core.last_fr.flags & DP_FF_FACE) != 0);
            } else {
                dpv_core_on_frame(&g_core, &f);
#if DPV_TWIN_CAM
                if (s_lrun_on) con_lrun_row(&f);
#endif
            }
#else
            dpv_core_on_frame(&g_core, &f);
#endif
        }
        if (g_dpv_cam_ev.dma_errors != dma_seen || g_dpv_cam_ev.spurious != spurious_seen) {
            dma_seen = g_dpv_cam_ev.dma_errors;
            spurious_seen = g_dpv_cam_ev.spurious;
            dpv_core_event(&g_core, DPV_ERR_CAM_DMA);
        }
        if (s_rx_uart_errors != uart_err_seen) {
            uart_err_seen = s_rx_uart_errors;
            dpv_core_event(&g_core, DPV_ERR_LINK_RX);
        }
        if (uart1_rx_service(dpv_core_ms(&g_core))) dpv_core_event(&g_core, DPV_ERR_RX_REARM);
        if (dpv_core_poll(&g_core)) {
            if (starving) dpv_mark_set(DPV_MARK_RUN);   /* a frame came back before the reset */
            starving = 0;
            hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
        } else if (!starving) {
            starving = 1;
            dpv_mark_set(DPV_MARK_STALL);   /* the coming reset is the stall watchdog's */
        }
        plat_tx_kick(NULL);
#if DPV_CONSOLE
        console_poll();
#endif
    }
    return 0;
}

/** main entry (the SDK's app/main.c has no block for this app) */
int main(void)
{
    board_init();
    app_main();
    return 0;
}
