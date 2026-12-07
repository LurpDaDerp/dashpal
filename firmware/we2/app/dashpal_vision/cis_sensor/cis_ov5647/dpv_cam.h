/*
 * OV5647 camera and datapath for dashpal_vision (WE2 only). Adapted from the Himax SDK's
 * app/scenario_app/tflm_fd_fm/cis_sensor/cis_ov5647/cisdp_sensor.c (MIT, Himax Technologies) and the memory-to-memory JPEG
 * flow of app/scenario_app/allon_jpeg_encode (app_mem_to_jpg, library tpgdp).
 *
 * Datapath: sensor (MIPI 2 lanes, 640 x 480 binned, register table OV5647_mipi_2lane_640x480.i with sensor AEC/AGC on,
 * 0x3503 = 0x00) -> INP (no crop, no subsample) -> HW5x5 demosaic, YUV420 -> WDMA3 -> SRAM. One capture per
 * dpv_cam_capture() call (frame-ready interrupt, then the application re-triggers), so the buffer is never written while
 * the pipeline reads it. Layout of the frame buffer: dpv_config.h (planar I420, Y stride 640, U and V stride 320).
 *
 * Aiming picture: grey Y (plus neutral chroma planes right after it, in case the TPG reads them) -> RDMA -> TPG -> JPEG
 * encoder (YUV400, 4X or 10X table) -> WDMA2 -> JPEG buffer. The JPEG path borrows the datapath between two captures:
 * dpv_cam_jpeg() must run after a frame is ready and before dpv_cam_capture() re-arms the sensor path (it re-installs the
 * sensor datapath itself before returning).
 */
#ifndef DPV_CAM_DRIVER_H
#define DPV_CAM_DRIVER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Datapath events seen by the interrupt callback. */
typedef struct {
    volatile uint32_t frames;        /* frame-ready interrupts */
    volatile uint32_t dma_errors;    /* xDMA / datapath abnormal events */
    volatile uint32_t other;
    volatile uint32_t uv_reapplied;  /* split frame: retriggers after which WDMA3 channel 2/3 no longer held our U/V */
    volatile uint32_t last_event;    /* the last abnormal / other datapath event code (SENSORDPLIB_STATUS_E), 0 = none */
    volatile uint32_t spurious;      /* frame-ready events with no capture outstanding (ignored) */
    volatile uint8_t frame_ready;    /* set by the interrupt, cleared by the main loop */
    volatile uint32_t t_ready_lo;    /* low 32 bits of the microsecond clock at frame-ready (filled by the app hook) */
} dpv_cam_events_t;

extern dpv_cam_events_t g_dpv_cam_ev;
/* Called from the frame-ready interrupt (the application stamps the capture time here). */
extern void dpv_cam_on_frame_isr(void);

/* Sensor power-up and register table. 0 on success. */
int dpv_cam_sensor_init(void);
/* Buffers (all in SRAM, 32-byte aligned): frame (460800 B), jpeg (DPV_JPEG_BUF_BYTES), autofill (32 B). */
void dpv_cam_set_buffers(uint32_t frame_addr, uint32_t jpeg_addr, uint32_t autofill_addr);
/* Install the sensor datapath (INP + HW5x5 -> WDMA3). inp_init = 1 the first time. 0 on success. */
int dpv_cam_dp_setup(int inp_init);
/* Sensor streaming on (first capture) / off (PAUSE). */
int dpv_cam_start(void);
void dpv_cam_stop(void);
/* Capture the next frame into the frame buffer (re-trigger). */
void dpv_cam_capture(void);
#if defined(DPV_FRAME_SPLIT) && DPV_FRAME_SPLIT
/* Split frame (track L item 5): U and V plane addresses (before dpv_cam_dp_setup); the WDMA3 channel addresses now set,
 * and those sensordplib had set before the override (read back for the boot line). */
void dpv_cam_set_uv(uint32_t u_addr, uint32_t v_addr);
void dpv_cam_wdma3_addrs(uint32_t a[3]);
extern uint32_t g_dpv_cam_wdma3_lib[3];
#endif
/* Grey picture -> JPEG (q: 0 = 4X table, 1 = 10X). src: w*h grey followed by w*h/2 bytes of 128. Blocking with a timeout.
 * Re-installs the sensor datapath afterwards. 0 on success, -1 on timeout or error. */
int dpv_cam_jpeg(uint32_t src_addr, int w, int h, int q, uint8_t *out, uint32_t cap, uint32_t *len, uint32_t timeout_us,
                 uint64_t (*now_us)(void));

#if defined(DPV_L0_PROBE) && DPV_L0_PROBE
/* L0 probe builds only (dpv_l0_probe.c): one sensor register over I2C (0 on success), and the sensor datapath with WDMA3
 * at another address, Y plane only (HW5x5 YUV400) when y_only; dpv_cam_dp_setup(0) puts the normal datapath back. */
int dpv_cam_dp_setup_at(uint32_t wdma3_addr, int y_only);
#endif
#if (defined(DPV_L0_PROBE) && DPV_L0_PROBE) || (defined(DPV_FAST_FRAME) && DPV_FAST_FRAME) || (defined(DPV_CONSOLE) && DPV_CONSOLE) || \
    (defined(DPV_SENSOR_VTS) && DPV_SENSOR_VTS)
/* sensor register access over I2C (L0 probe; the 32 fps settings of the DPV_FAST_FRAME build) */
int dpv_cam_reg_read(uint16_t addr, uint8_t *val);
int dpv_cam_reg_write(uint16_t addr, uint8_t val);
#endif
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
/* Console twin only. Sensor mode (1: 640 x 480 table, the product's; 2: 1280 x 960 2 x 2 binned + INP 4-to-2 binning to the
 * same 640 x 480 datapath) and, raw = 1, one raw capture: INP crop (x, y, w, h even, in the mode's sensor output, no
 * binning; w * h <= 460800 = DPV_FRAME_BYTES) -> WDMA2 at the frame address, 8 bits per pixel. Takes effect at the next
 * dpv_cam_sensor_init (mode) / dpv_cam_dp_setup(1) (raw, crop, binning). 0 on success, -1 on a bad argument. */
int dpv_cam_twin_set(int mode, int raw, int x, int y, int w, int h);
int dpv_cam_twin_mode(void);
#endif
#ifdef __cplusplus
}
#endif
#endif /* DPV_CAM_DRIVER_H */
