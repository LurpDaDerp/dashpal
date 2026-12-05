/* L0 probe (bring-up measurements, firmware/we2/README.md "L0 probe"). Built only with DPV_L0_PROBE=1
 * (firmware/we2/tools/build.sh with DPV_L0_PROBE=1 -> build/output_l0.img); the default build compiles none of the device
 * code. The pure parts (statistics, Y-plane check) also build on the host with DPV_L0_HOST (tests/test_we2_l0probe.py).
 *
 * Output on UART0 (the USB console, 921600 Bd), one line per result, parsed by tools/hw/l0_parse.py:
 *   l0 begin fw=<maj.min.patch> n=<invokes> frames=<frames>
 *   l0 model=<detector|landmarks|gaze_a|gaze_b> src=flash n=20 med_us=.. min_us=.. max_us=.. fail=..
 *   l0 model=detector src=sram addr=0x36000000 bytes=.. n=20 med_us=.. min_us=.. max_us=.. fail=..
 *   l0 model=detector src=sram status=<skipped|load_failed|hung_last_boot> reason=..
 *   l0 cam cfg=<table|vts_03d8|vts_01f8_aeccap> vts=0x.... expo_max=0x.... n=60 med_us=.. min_us=.. max_us=.. timeouts=..
 *   l0 cam restore ok=<0|1>
 *   l0 wdma3 addr=0x36000000 y_bytes=307200 written=.. tail_changed=.. ymin=.. ymax=.. ymean=.. bins=.. plausible=<0|1>
 *   l0 end
 * The probe never configures PA0 and never writes or erases flash (XIP reads only). */
#ifndef DPV_L0_PROBE_H
#define DPV_L0_PROBE_H
#include <stdint.h>

#ifndef DPV_L0_PROBE
#define DPV_L0_PROBE 0
#endif
#ifndef DPV_L0_CAND
#define DPV_L0_CAND 0   /* 1 (with DPV_L0_PROBE=1): also time the landmark student candidates of dpv_l0_cand.h */
#endif
#if DPV_L0_CAND && !DPV_L0_PROBE
#error "DPV_L0_CAND needs DPV_L0_PROBE=1"
#endif

#define DPV_L0_N_INVOKE 20u           /* invokes per model */
#define DPV_L0_N_FRAMES 60u           /* frame intervals per sensor setting */
#define DPV_L0_WARMUP_FRAMES 5u       /* frames dropped after each register change */
#define DPV_L0_SRAM2_ADDR 0x36000000u /* BASE_ADDR_SRAM2_ALIAS (WE2_device_addr.h) */
#define DPV_L0_SRAM2_BYTES 0x60000u   /* SRAM2_SIZE */
#define DPV_L0_FILL 0xA5u             /* SRAM2 fill before the WDMA3 write */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t n, med, min, max;
} dpv_l0_stats_t;

/* Median (mean of the two middle values for even n), min and max of v[0..n-1] (n <= 64; v is left unchanged). */
void dpv_l0_stats(const uint32_t *v, uint32_t n, dpv_l0_stats_t *out);

typedef struct {
    uint32_t written;        /* bytes of the Y area that differ from the fill byte */
    uint32_t tail_changed;   /* bytes after the Y area (up to total) that differ from the fill byte: a write past the plane */
    uint32_t ymin, ymax, ymean;
    uint32_t bins;           /* 16-level histogram bins in use */
    int plausible;           /* written >= 90 % of the plane, no tail write, ymax > ymin + 8, at least 3 bins */
} dpv_l0_ycheck_t;

/* Checks a Y plane of y_bytes written by DMA over a buffer of total bytes filled with `fill` beforehand. */
void dpv_l0_ycheck(const uint8_t *buf, uint32_t y_bytes, uint32_t total, uint8_t fill, dpv_l0_ycheck_t *out);

#if DPV_L0_PROBE && !defined(DPV_L0_HOST)
#include "dpv_pipe.h"
/* Before reset_cause_at_boot(): notes a watchdog reset during the SRAM-model run of the previous boot. */
void dpv_l0_boot_check(void);
/* (a) every loaded model, N invokes each, from flash (XIP). nets: DPV_MODEL_COUNT entries. */
void dpv_l0_models(dpv_net_t *nets, uint64_t (*now_us)(void));
/* (b) the detector from a copy in SRAM2, then loaded again from flash (net, pers: the detector's). */
void dpv_l0_sram_model(dpv_net_t *net, uint32_t flash_addr, uint32_t bytes, uint8_t *pers, uint32_t pers_bytes,
                       uint64_t (*now_us)(void));
/* (c) frame cadence for three sensor settings, then the table's values back; (d) one WDMA3 Y-plane write into SRAM2.
 * The camera must be streaming (camera_up() done, one capture outstanding); leaves the normal datapath installed and one
 * capture outstanding. frame: the normal frame buffer; t_lo: the frame-ready interrupt's 32-bit microsecond stamp. */
void dpv_l0_camera(uint8_t *frame, volatile uint32_t *t_lo, uint64_t (*now_us)(void));
#if DPV_L0_CAND
/* (e) landmark student candidates (dpv_l0_cand.h, tools/we2/l2_candidates.py), each in three parts a, b, h at their flash
 * offsets (0x600000 and up; the shipped models' slots are not touched). Each part's SHA-256 is checked first. Per
 * candidate three placements, DPV_L0_N_INVOKE runs of a -> b -> h each:
 *   flash    a, b, h read from flash;
 *   sram     b copied to SRAM2, h to the top of the arena (above every part's arena use), a from flash;
 *   allsram  as sram, a also at the top of the arena below h (when the arena has room).
 * Parts run in the LMK, GAZE_A and GAZE_B slots with those slots' persistent arenas; the shipped models are loaded back
 * into the slots afterwards. Flash is only read. Before the camera starts (the frame's place in the arena is free). */
void dpv_l0_cands(dpv_net_t *nets, uint8_t *arena, uint32_t arena_bytes, uint8_t *const pers[3], const uint32_t pers_bytes[3],
                  uint64_t (*now_us)(void));
#endif
void dpv_l0_end(void);
#endif

#ifdef __cplusplus
}
#endif
#endif /* DPV_L0_PROBE_H */
