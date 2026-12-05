/* L0 probe: see dpv_l0_probe.h. Pure parts first (host-tested), device parts only in DPV_L0_PROBE=1 builds. */
#include "dpv_l0_probe.h"

#include <string.h>

void dpv_l0_stats(const uint32_t *v, uint32_t n, dpv_l0_stats_t *out)
{
    uint32_t s[64] = {0};
    uint32_t i, j;
    memset(out, 0, sizeof(*out));
    if (n == 0u) return;
    if (n > 64u) n = 64u;
    for (i = 0; i < n; ++i) {   /* insertion sort of a copy */
        const uint32_t x = v[i];
        for (j = i; j > 0u && s[j - 1u] > x; --j) s[j] = s[j - 1u];
        s[j] = x;
    }
    out->n = n;
    out->min = s[0];
    out->max = s[n - 1u];
    out->med = (n & 1u) ? s[n / 2u] : (uint32_t)(((uint64_t)s[n / 2u - 1u] + s[n / 2u]) / 2u);
}

void dpv_l0_ycheck(const uint8_t *buf, uint32_t y_bytes, uint32_t total, uint8_t fill, dpv_l0_ycheck_t *out)
{
    uint32_t hist[16];
    uint64_t sum = 0;
    uint32_t i, mn = 255u, mx = 0u;
    memset(out, 0, sizeof(*out));
    memset(hist, 0, sizeof(hist));
    if (y_bytes == 0u || total < y_bytes) return;
    for (i = 0; i < y_bytes; ++i) {
        const uint32_t y = buf[i];
        if (y != fill) out->written++;
        sum += y;
        if (y < mn) mn = y;
        if (y > mx) mx = y;
        hist[y >> 4]++;
    }
    for (i = y_bytes; i < total; ++i)
        if (buf[i] != fill) out->tail_changed++;
    for (i = 0; i < 16u; ++i)
        if (hist[i]) out->bins++;
    out->ymin = mn;
    out->ymax = mx;
    out->ymean = (uint32_t)(sum / y_bytes);
    out->plausible = out->written >= (uint32_t)((uint64_t)y_bytes * 9u / 10u) && out->tail_changed == 0u && mx > mn + 8u &&
                     out->bins >= 3u;
}

#if DPV_L0_PROBE && !defined(DPV_L0_HOST)
#include "WE2_core.h"
#include "WE2_device.h"
#include "common_config.h"
#include "dpv_cam.h"
#include "dpv_config.h"
#include "dpv_tflm.h"
#include "hx_drv_swreg_aon.h"
#include "hx_drv_watchdog.h"
#include "xprintf.h"

#define L0_MARK_SRAM 0x44504C30u   /* "DPL0": the SRAM-model run is in progress (AON software register APP Used1) */
#define L0_FRAME_TIMEOUT_US 500000u

static int s_hung_last_boot;

static void feed(void)
{
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
}

void dpv_l0_boot_check(void)
{
    uint32_t mark = 0;
    hx_drv_swreg_aon_get_appused1(&mark);
    s_hung_last_boot = (mark == L0_MARK_SRAM);
    xprintf("l0 begin fw=%d.%d.%d n=%lu frames=%lu\r\n", DPV_FW_MAJOR, DPV_FW_MINOR, DPV_FW_PATCH, (unsigned long)DPV_L0_N_INVOKE,
            (unsigned long)DPV_L0_N_FRAMES);
}

static void print_stats(const char *what, const dpv_l0_stats_t *st, uint32_t fail)
{
    xprintf("%s n=%lu med_us=%lu min_us=%lu max_us=%lu fail=%lu\r\n", what, (unsigned long)st->n, (unsigned long)st->med,
            (unsigned long)st->min, (unsigned long)st->max, (unsigned long)fail);
}

static void time_invokes(dpv_net_t *net, uint64_t (*now_us)(void), dpv_l0_stats_t *st, uint32_t *fail)
{
    uint32_t t[DPV_L0_N_INVOKE];
    uint32_t i;
    *fail = 0;
    for (i = 0; i < DPV_L0_N_INVOKE; ++i) {
        const uint64_t t0 = now_us();
        if (net->invoke(net) != 0) (*fail)++;
        t[i] = (uint32_t)(now_us() - t0);
        feed();
    }
    dpv_l0_stats(t, DPV_L0_N_INVOKE, st);
}

static const char *const k_names[DPV_MODEL_COUNT] = {"detector", "landmarks", "gaze_a", "gaze_b"};

void dpv_l0_models(dpv_net_t *nets, uint64_t (*now_us)(void))
{
    int m;
    for (m = 0; m < DPV_MODEL_COUNT; ++m) {
        dpv_l0_stats_t st;
        uint32_t fail;
        char what[48];
        if (!nets[m].ready || !nets[m].invoke) {
            xprintf("l0 model=%s src=flash status=skipped reason=not_loaded\r\n", k_names[m]);
            continue;
        }
        time_invokes(&nets[m], now_us, &st, &fail);
        xsprintf(what, "l0 model=%s src=flash", k_names[m]);
        print_stats(what, &st, fail);
    }
}

void dpv_l0_sram_model(dpv_net_t *net, uint32_t flash_addr, uint32_t bytes, uint8_t *pers, uint32_t pers_bytes,
                       uint64_t (*now_us)(void))
{
    uint8_t *const dst = (uint8_t *)DPV_L0_SRAM2_ADDR;
    dpv_l0_stats_t st;
    uint32_t fail;
    int rc;
    char what[80];
    if (s_hung_last_boot) {   /* the previous boot reset during this run: not again (no reset loop) */
        hx_drv_swreg_aon_set_appused1(0u);
        xprintf("l0 model=detector src=sram status=hung_last_boot reason=watchdog_during_sram_run\r\n");
        return;
    }
    if (bytes == 0u || bytes > DPV_L0_SRAM2_BYTES) {
        xprintf("l0 model=detector src=sram status=skipped reason=size_%lu\r\n", (unsigned long)bytes);
        return;
    }
    memcpy(dst, (const void *)flash_addr, bytes);   /* XIP read, SRAM2 write */
    hx_CleanDCache_by_Addr((volatile void *)dst, (int32_t)bytes);   /* the NPU reads SRAM, not the CPU cache */
    if (memcmp(dst, (const void *)flash_addr, bytes) != 0) {
        xprintf("l0 model=detector src=sram status=skipped reason=copy_differs\r\n");
        return;
    }
    feed();
    hx_drv_swreg_aon_set_appused1(L0_MARK_SRAM);
    rc = dpv_tflm_load(DPV_MODEL_DET, DPV_L0_SRAM2_ADDR, pers, pers_bytes, net);
    if (rc != DPV_TFLM_OK) {
        xprintf("l0 model=detector src=sram status=load_failed reason=rc_%d\r\n", rc);
    } else {
        time_invokes(net, now_us, &st, &fail);
        xsprintf(what, "l0 model=detector src=sram addr=0x%08lx bytes=%lu", (unsigned long)DPV_L0_SRAM2_ADDR, (unsigned long)bytes);
        print_stats(what, &st, fail);
    }
    hx_drv_swreg_aon_set_appused1(0x44505652u);   /* DPV_MARK_RUN (dpv_main.c) */
    rc = dpv_tflm_load(DPV_MODEL_DET, flash_addr, pers, pers_bytes, net);   /* the pipeline runs the detector from flash */
    xprintf("l0 model=detector src=flash reload rc=%d\r\n", rc);
}

/* ---------------------------------------------------------------------------------------------- camera */
static int wait_frame(volatile uint32_t *t_lo, uint64_t (*now_us)(void), uint32_t *t)
{
    const uint64_t t0 = now_us();
    while (!g_dpv_cam_ev.frame_ready)
        if (now_us() - t0 > L0_FRAME_TIMEOUT_US) return -1;
    g_dpv_cam_ev.frame_ready = 0;
    *t = *t_lo;
    return 0;
}

static int rd16(uint16_t hi, uint32_t *v)
{
    uint8_t a = 0, b = 0;
    if (dpv_cam_reg_read(hi, &a) != 0 || dpv_cam_reg_read((uint16_t)(hi + 1u), &b) != 0) return -1;
    *v = ((uint32_t)a << 8) | b;
    return 0;
}

static int wr16(uint16_t hi, uint32_t v)
{
    return (dpv_cam_reg_write(hi, (uint8_t)(v >> 8)) | dpv_cam_reg_write((uint16_t)(hi + 1u), (uint8_t)v)) ? -1 : 0;
}

/* Frame-ready to frame-ready with the capture re-triggered straight away (the probe does no work between frames). */
static void cadence(const char *cfg, volatile uint32_t *t_lo, uint64_t (*now_us)(void))
{
    uint32_t dt[DPV_L0_N_FRAMES], prev = 0, t = 0, vts = 0, expo = 0, i, n = 0, timeouts = 0;
    dpv_l0_stats_t st;
    for (i = 0; i < DPV_L0_WARMUP_FRAMES + DPV_L0_N_FRAMES + 1u && n < DPV_L0_N_FRAMES; ++i) {
        if (wait_frame(t_lo, now_us, &t) != 0) {
            timeouts++;
            dpv_cam_capture();
            continue;
        }
        dpv_cam_capture();
        feed();
        if (i > DPV_L0_WARMUP_FRAMES) dt[n++] = t - prev;
        prev = t;
    }
    dpv_l0_stats(dt, n, &st);
    (void)rd16(0x380E, &vts);
    (void)rd16(0x3A02, &expo);
    xprintf("l0 cam cfg=%s vts=0x%04lx expo_max=0x%04lx n=%lu med_us=%lu min_us=%lu max_us=%lu timeouts=%lu\r\n", cfg,
            (unsigned long)vts, (unsigned long)expo, (unsigned long)st.n, (unsigned long)st.med, (unsigned long)st.min,
            (unsigned long)st.max, (unsigned long)timeouts);
}

void dpv_l0_camera(uint8_t *frame, volatile uint32_t *t_lo, uint64_t (*now_us)(void))
{
    /* registers changed here, read first and written back afterwards: VTS (0x380E/F), AEC maximum exposure 60 Hz
     * (0x3A02/03) and 50 Hz (0x3A14/15) in lines, AEC control 0x3A00 (bit 2 night mode: frame extension) */
    static const uint16_t regs[] = {0x380E, 0x380F, 0x3A02, 0x3A03, 0x3A14, 0x3A15, 0x3A00};
    uint8_t saved[sizeof(regs) / sizeof(regs[0])], v = 0;
    uint8_t *const sram2 = (uint8_t *)DPV_L0_SRAM2_ADDR;
    dpv_l0_ycheck_t yc;
    uint32_t t = 0, i;
    int ok = 1;
    for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i)
        if (dpv_cam_reg_read(regs[i], &saved[i]) != 0) ok = 0;
    if (!ok) xprintf("l0 cam status=reg_read_failed\r\n");

    cadence("table", t_lo, now_us);
    if (ok) {
        (void)wr16(0x380E, 0x03D8);
        cadence("vts_03d8", t_lo, now_us);
        (void)dpv_cam_reg_write(0x3A00, (uint8_t)(saved[6] & ~0x04u));   /* no night-mode frame extension */
        (void)wr16(0x3A02, 0x01F8 - 4u);                                  /* exposure at most VTS - 4 lines */
        (void)wr16(0x3A14, 0x01F8 - 4u);
        (void)wr16(0x380E, 0x01F8);
        cadence("vts_01f8_aeccap", t_lo, now_us);
        for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i) (void)dpv_cam_reg_write(regs[i], saved[i]);
        for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i)
            if (dpv_cam_reg_read(regs[i], &v) != 0 || v != saved[i]) ok = 0;
        xprintf("l0 cam restore ok=%d vts=0x%02x%02x\r\n", ok, saved[0], saved[1]);
    }

    /* (d) one frame with WDMA3 writing the Y plane only (HW5x5 YUV400) into SRAM2, between two captures */
    if (wait_frame(t_lo, now_us, &t) != 0) {
        xprintf("l0 wdma3 status=no_frame\r\n");
    } else {
        memset(sram2, DPV_L0_FILL, DPV_L0_SRAM2_BYTES);
        hx_CleanDCache_by_Addr((volatile void *)sram2, (int32_t)DPV_L0_SRAM2_BYTES);
        dpv_cam_dp_setup_at(DPV_L0_SRAM2_ADDR, 1);
        dpv_cam_capture();
        if (wait_frame(t_lo, now_us, &t) != 0) {
            xprintf("l0 wdma3 status=timeout\r\n");
        } else {
            hx_InvalidateDCache_by_Addr((volatile void *)sram2, (int32_t)DPV_L0_SRAM2_BYTES);
            dpv_l0_ycheck(sram2, DPV_CAM_W * DPV_CAM_H, DPV_L0_SRAM2_BYTES, DPV_L0_FILL, &yc);
            xprintf("l0 wdma3 addr=0x%08lx y_bytes=%lu written=%lu tail_changed=%lu ymin=%lu ymax=%lu ymean=%lu bins=%lu "
                    "plausible=%d\r\n",
                    (unsigned long)DPV_L0_SRAM2_ADDR, (unsigned long)(DPV_CAM_W * DPV_CAM_H), (unsigned long)yc.written,
                    (unsigned long)yc.tail_changed, (unsigned long)yc.ymin, (unsigned long)yc.ymax, (unsigned long)yc.ymean,
                    (unsigned long)yc.bins, yc.plausible);
        }
        feed();
    }
    (void)frame;
    dpv_cam_dp_setup(0);   /* the normal datapath (YUV420 into the frame buffer) and one capture for the pipeline */
    dpv_cam_capture();
}

void dpv_l0_end(void)
{
    xprintf("l0 end\r\n");
}
#endif
