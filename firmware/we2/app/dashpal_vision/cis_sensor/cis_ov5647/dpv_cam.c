/*
 * OV5647 camera and datapath for dashpal_vision: see dpv_cam.h.
 * Sensor bring-up, MIPI receiver set-up and the datapath configuration follow the Himax SDK's tflm_fd_fm
 * cis_sensor/cis_ov5647/cisdp_sensor.c (MIT); the memory-to-memory JPEG follows allon_jpeg_encode's app_mem_to_jpg.
 */
#include "dpv_cam.h"

#include <math.h>
#include <string.h>

#include "WE2_core.h"
#include "WE2_device.h"
#include "cisdp_cfg.h"
#include "driver_interface.h"
#include "hx_drv_CIS_common.h"
#include "hx_drv_jpeg.h"
#include "hx_drv_scu.h"
#include "hx_drv_scu_export.h"
#include "hx_drv_swreg_aon.h"
#include "hx_drv_timer.h"
#include "hx_drv_xdma.h"
#include "sensor_dp_lib.h"
#include "tpgdp_lib.h"

#ifdef TRUSTZONE_SEC
#define CSIRX_REGS_BASE BASE_ADDR_MIPI_RX_CTRL_ALIAS
#else
#define CSIRX_REGS_BASE BASE_ADDR_MIPI_RX_CTRL
#endif

dpv_cam_events_t g_dpv_cam_ev;

static uint32_t s_frame_addr, s_jpeg_addr, s_autofill_addr;
static volatile uint8_t s_jpeg_done, s_jpeg_err;
static volatile uint8_t s_capture_pending;   /* a capture was started (start or re-trigger) and its frame is not in yet */

static HX_CIS_SensorSetting_t OV5647_init_setting[] = {
#include "OV5647_mipi_2lane_640x480.i"
};

#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
/* Mode 2 (console twin): 2 x 2 binned 1280 x 960 from the sensor, INP 4-to-2 binning to the same 640 x 480 datapath. The
 * soft reset first: the SDK table does not reset, and Mode 1's registers (lock, AEC limits) must not leak into Mode 2. */
static HX_CIS_SensorSetting_t OV5647_mode2_setting[] = {
    {HX_CIS_I2C_Action_W, 0x0103, 0x01},
    {HX_CIS_I2C_Action_S, 0x0005, 0x00},
#include "OV5647_mipi_2lane_1280x960.i"
};
static int s_twin_mode = 1;      /* 1: the product's 640 x 480 table; 2: 1280 x 960 + INP 4-to-2 */
static int s_twin_raw;           /* 1: INP (crop, no binning) -> WDMA2 raw at the frame address, for one snap */
static INP_CROP_T s_twin_crop;
static uint16_t s_twin_w, s_twin_h;
#define DPV_CAM_HSIZE() (s_twin_mode == 2 ? 1280u : (uint32_t)OV5647_SENSOR_WIDTH)
#define DPV_CAM_VSIZE() (s_twin_mode == 2 ? 960u : (uint32_t)OV5647_SENSOR_HEIGHT)
#else
#define DPV_CAM_HSIZE() ((uint32_t)OV5647_SENSOR_WIDTH)
#endif

static HX_CIS_SensorSetting_t OV5647_stream_on[] = {
    {HX_CIS_I2C_Action_W, 0x4800, OV5647_MIPI_CTRL_ON},
    {HX_CIS_I2C_Action_W, 0x4202, 0x00},
};

static HX_CIS_SensorSetting_t OV5647_stream_off[] = {
    {HX_CIS_I2C_Action_W, 0x4800, OV5647_MIPI_CTRL_OFF},
    {HX_CIS_I2C_Action_W, 0x4202, 0x0F},
};

/* ------------------------------------------------------------------------------------------------ datapath events */
static void dp_cb(SENSORDPLIB_STATUS_E event)
{
    switch (event) {
    case SENSORDPLIB_STATUS_XDMA_FRAME_READY:
        /* only a frame the app asked for: a frame-ready from another path (TPG/JPEG, a datapath restart) would hand the
         * pipeline a buffer that is being written */
        if (!s_capture_pending) {
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
            if (s_twin_raw) break;   /* the raw snap's frame was already taken at its WDMA2 finish */
#endif
            g_dpv_cam_ev.spurious++;
            break;
        }
        s_capture_pending = 0;
        g_dpv_cam_ev.frames++;
        g_dpv_cam_ev.frame_ready = 1;
        dpv_cam_on_frame_isr();
        break;
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    case SENSORDPLIB_STATUS_XDMA_WDMA2_FINISH:   /* raw snap: WDMA2 is the only writer, its finish is the frame */
        if (s_twin_raw && s_capture_pending) {
            s_capture_pending = 0;
            g_dpv_cam_ev.frames++;
            g_dpv_cam_ev.frame_ready = 1;
        }
        break;
#else
    case SENSORDPLIB_STATUS_XDMA_WDMA2_FINISH:
#endif
    case SENSORDPLIB_STATUS_XDMA_WDMA1_FINISH:
    case SENSORDPLIB_STATUS_XDMA_WDMA3_FINISH:
    case SENSORDPLIB_STATUS_XDMA_RDMA_FINISH:
        break;
    default:
        /* xDMA / INP / CDM abnormal events and everything else: counted; the stall watchdog restarts the datapath */
        if (event >= SENSORDPLIB_STATUS_XDMA_WDMA1_ABNORMAL1 && event <= SENSORDPLIB_STATUS_XDMA_RDMA_ABNORMAL5)
            g_dpv_cam_ev.dma_errors++;
        else
            g_dpv_cam_ev.other++;
        g_dpv_cam_ev.last_event = (uint32_t)event;
        break;
    }
}

/* ------------------------------------------------------------------------------------------------ MIPI receiver */
static void mipi_rx_clock_rc96(void)
{
    SCU_PDHSC_DPCLK_CFG_T cfg;
    hx_drv_scu_get_pdhsc_dpclk_cfg(&cfg);
    cfg.mipiclk.hscmipiclksrc = SCU_HSCMIPICLKSRC_RC96M48M;
    cfg.mipiclk.hscmipiclkdiv = 0;
    hx_drv_scu_set_pdhsc_dpclk_cfg(cfg, 0, 1);
}

static void mipi_csirx_enable(void)
{
    const uint32_t bitrate_1lane = OV5647_MIPI_CLOCK_FEQ * 2;
    const uint32_t mipi_lnno = OV5647_MIPI_LANE_CNT;
    const uint32_t pixel_dpp = OV5647_MIPI_DPP;
    const uint32_t line_length = DPV_CAM_HSIZE();
    const uint32_t byte_clk = bitrate_1lane / 8;
    uint32_t mipi_pixel_clk = 96;
    const uint32_t n_preload = 15, l_header = 4, l_footer = 2;
    float t_input, t_output, t_preload, delta_t;
    uint16_t rx_fifo_fill = 0;
    SCU_DP_SWRESET_T dp_swrst;
    MIPIRX_DPHYHSCNT_CFG_T hscnt_cfg;

    mipi_rx_clock_rc96();
    hx_drv_scu_get_freq(SCU_CLK_FREQ_TYPE_HSC_MIPI_RXCLK, &mipi_pixel_clk);
    mipi_pixel_clk = mipi_pixel_clk / 1000000u;

    /* FIFO fill from the SDK's timing formula (cisdp_sensor.c set_mipi_csirx_enable), in float */
    t_input = (float)(l_header + line_length * pixel_dpp / 8u + l_footer) / (float)(mipi_lnno * byte_clk) + 0.06f;
    t_output = (float)line_length / (float)mipi_pixel_clk;
    t_preload = (float)(7u + (n_preload * 4u) / mipi_lnno) / (float)mipi_pixel_clk;
    delta_t = t_input - t_output - t_preload;
    if (delta_t > 0.0f)
        rx_fifo_fill = (uint16_t)(ceilf(delta_t * (float)byte_clk * (float)mipi_lnno / 4.0f / (float)(pixel_dpp / 2u)) *
                                  (float)(pixel_dpp / 2u));

    drv_interface_get_dp_swreset(&dp_swrst);
    dp_swrst.HSC_MIPIRX = 0;
    dp_swrst.HSC_MIPITX = 0;
    hx_drv_scu_set_DP_SWReset(dp_swrst);
    hx_drv_timer_cm55x_delay_us(50, TIMER_STATE_DC);
    dp_swrst.HSC_MIPIRX = 1;
    dp_swrst.HSC_MIPITX = 1;
    hx_drv_scu_set_DP_SWReset(dp_swrst);

    hscnt_cfg.mipirx_dphy_hscnt_clk_en = 0;
    hscnt_cfg.mipirx_dphy_hscnt_ln0_en = 1;
    hscnt_cfg.mipirx_dphy_hscnt_ln1_en = 1;
    if (mipi_pixel_clk == 200u) {
        hscnt_cfg.mipirx_dphy_hscnt_clk_val = 0x03;
        hscnt_cfg.mipirx_dphy_hscnt_ln0_val = 0x10;
        hscnt_cfg.mipirx_dphy_hscnt_ln1_val = 0x10;
    } else if (mipi_pixel_clk == 300u) {
        hscnt_cfg.mipirx_dphy_hscnt_clk_val = 0x03;
        hscnt_cfg.mipirx_dphy_hscnt_ln0_val = 0x18;
        hscnt_cfg.mipirx_dphy_hscnt_ln1_val = 0x18;
    } else {   /* rc96 */
        hscnt_cfg.mipirx_dphy_hscnt_clk_val = 0x03;
        hscnt_cfg.mipirx_dphy_hscnt_ln0_val = 0x06;
        hscnt_cfg.mipirx_dphy_hscnt_ln1_val = 0x06;
    }
    sensordplib_csirx_set_hscnt(hscnt_cfg);
    sensordplib_csirx_set_pixel_depth(pixel_dpp);
    sensordplib_csirx_set_deskew(0);
    sensordplib_csirx_set_fifo_fill(rx_fifo_fill);
    sensordplib_csirx_enable(mipi_lnno);
}

/* ------------------------------------------------------------------------------------------------ sensor */
int dpv_cam_sensor_init(void)
{
    hx_drv_cis_init((CIS_XHSHUTDOWN_INDEX_E)DEAULT_XHSUTDOWN_PIN, SENSORCTRL_MCLK_DIV3);
    /* Grove Vision AI V2: camera power enable on PA1 (AON_GPIO1), as the SDK app */
    hx_drv_gpio_set_output(AON_GPIO1, GPIO_OUT_HIGH);
    hx_drv_scu_set_PA1_pinmux(SCU_PA1_PINMUX_AON_GPIO1, 1);
    hx_drv_gpio_set_out_value(AON_GPIO1, GPIO_OUT_HIGH);
    hx_drv_cis_set_slaveID(CIS_I2C_ID);
    if (hx_drv_cis_setRegTable(OV5647_stream_off, HX_CIS_SIZE_N(OV5647_stream_off, HX_CIS_SensorSetting_t)) != HX_CIS_NO_ERROR)
        return -1;
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    if (s_twin_mode == 2)
        return hx_drv_cis_setRegTable(OV5647_mode2_setting, HX_CIS_SIZE_N(OV5647_mode2_setting, HX_CIS_SensorSetting_t)) ==
                       HX_CIS_NO_ERROR ? 0 : -1;
#endif
    if (hx_drv_cis_setRegTable(OV5647_init_setting, HX_CIS_SIZE_N(OV5647_init_setting, HX_CIS_SensorSetting_t)) != HX_CIS_NO_ERROR)
        return -1;
    return 0;
}

#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
int dpv_cam_twin_mode(void)
{
    return s_twin_mode;
}

int dpv_cam_twin_set(int mode, int raw, int x, int y, int w, int h)
{
    if (mode != 1 && mode != 2) return -1;
    if (raw) {
        const int fw = mode == 2 ? 1280 : 640, fh = mode == 2 ? 960 : 480;
        if (w < 2 || h < 2 || x < 0 || y < 0 || x + w > fw || y + h > fh || (uint32_t)(w * h) > 460800u ||
            ((x | y | w | h) & 1))
            return -1;
        s_twin_crop.start_x = (uint16_t)x;
        s_twin_crop.start_y = (uint16_t)y;
        s_twin_crop.last_x = (uint16_t)(x + w - 1);
        s_twin_crop.last_y = (uint16_t)(y + h - 1);
        s_twin_w = (uint16_t)w;
        s_twin_h = (uint16_t)h;
    }
    s_twin_mode = mode;
    s_twin_raw = raw ? 1 : 0;
    return 0;
}
#endif

#if defined(DPV_FRAME_SPLIT) && DPV_FRAME_SPLIT
/* Split frame (track L item 5): WDMA3 channel 1 (Y) at the frame address (SRAM2), channels 2 and 3 (U, V) in their own
 * buffer. sensordplib programs the three channels from one base address (planes back to back); these writes replace
 * channels 2 and 3 after it, and again around every retrigger in case the library re-applies its own addresses. */
#define DPV_CAM_Y_BYTES ((uint32_t)DP_HW5X5_1X_CROP_WIDTH * (uint32_t)DP_HW5X5_1X_CROP_HEIGHT)   /* 640 x 480 */
static uint32_t s_u_addr, s_v_addr;
uint32_t g_dpv_cam_wdma3_lib[3];   /* the channel addresses sensordplib had set, read back before the first override */

void dpv_cam_set_uv(uint32_t u_addr, uint32_t v_addr)
{
    s_u_addr = u_addr;
    s_v_addr = v_addr;
}

static void apply_uv(void)
{
    if (!s_u_addr) return;
    hx_drv_xdma_set_WDMA3Ch1AddrSize(s_frame_addr, DPV_CAM_Y_BYTES);
    hx_drv_xdma_set_WDMA3Ch2AddrSize(s_u_addr, DPV_CAM_Y_BYTES / 4u);
    hx_drv_xdma_set_WDMA3Ch3AddrSize(s_v_addr, DPV_CAM_Y_BYTES / 4u);
}

void dpv_cam_wdma3_addrs(uint32_t a[3])
{
    uint32_t sz;
    hx_drv_xdma_get_WDMA3Ch1AddrSize(&a[0], &sz);
    hx_drv_xdma_get_WDMA3Ch2AddrSize(&a[1], &sz);
    hx_drv_xdma_get_WDMA3Ch3AddrSize(&a[2], &sz);
}
#endif

void dpv_cam_set_buffers(uint32_t frame_addr, uint32_t jpeg_addr, uint32_t autofill_addr)
{
    s_frame_addr = frame_addr;
    s_jpeg_addr = jpeg_addr;
    s_autofill_addr = autofill_addr;
}

int dpv_cam_dp_setup(int inp_init)
{
    HW5x5_CFG_T hw5x5_cfg;
    memset(&hw5x5_cfg, 0, sizeof(hw5x5_cfg));
    hw5x5_cfg.hw5x5_path = DP_HW5X5_PATH;
    hw5x5_cfg.demos_bndmode = DP_HW5X5_DEMOS_BNDMODE;
    hw5x5_cfg.demos_color_mode = DEMOS_COLORMODE_YUV420;
    hw5x5_cfg.demos_pattern_mode = DP_HW5X5_DEMOS_PATTERN;
    hw5x5_cfg.demoslpf_roundmode = DP_HW5X5_DEMOSLPF_ROUNDMODE;
    hw5x5_cfg.hw55_crop_stx = 0;
    hw5x5_cfg.hw55_crop_sty = 0;
    hw5x5_cfg.hw55_in_width = DP_HW5X5_1X_CROP_WIDTH;     /* 640 */
    hw5x5_cfg.hw55_in_height = DP_HW5X5_1X_CROP_HEIGHT;   /* 480 */

    /* WDMA1 is unused by this path; WDMA2 (JPEG) and the JPEG size word belong to the aiming-picture path */
    sensordplib_set_xDMA_baseaddrbyapp(s_jpeg_addr, s_jpeg_addr, s_frame_addr);
    sensordplib_set_jpegfilesize_addrbyapp(s_autofill_addr);

    if (inp_init) {
        INP_CROP_T crop;
        crop.start_x = 0;
        crop.start_y = 0;
        crop.last_x = 0;
        crop.last_y = 0;
        mipi_csirx_enable();
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
        if (s_twin_raw) {   /* one raw snap: INP crop (no binning) -> WDMA2 at the frame address, 8 bits per pixel */
            sensordplib_set_xDMA_baseaddrbyapp(s_jpeg_addr, s_frame_addr, s_frame_addr);
            sensordplib_set_sensorctrl_inp_wi_crop(SENCTRL_SENSOR_TYPE, SENCTRL_STREAM_TYPE, (uint16_t)DPV_CAM_HSIZE(),
                                                   (uint16_t)DPV_CAM_VSIZE(), INP_SUBSAMPLE_DISABLE, s_twin_crop);
            sensordplib_set_raw_wdma2(s_twin_w, s_twin_h, dp_cb);
            return 0;
        }
        sensordplib_set_sensorctrl_inp_wi_crop_bin(SENCTRL_SENSOR_TYPE, SENCTRL_STREAM_TYPE, (uint16_t)DPV_CAM_HSIZE(),
                                                   (uint16_t)DPV_CAM_VSIZE(), INP_SUBSAMPLE_DISABLE, crop,
                                                   s_twin_mode == 2 ? INP_BINNING_4TO2_B : INP_BINNING_DISABLE);
#else
        sensordplib_set_sensorctrl_inp_wi_crop_bin(SENCTRL_SENSOR_TYPE, SENCTRL_STREAM_TYPE, SENCTRL_SENSOR_WIDTH,
                                                   SENCTRL_SENSOR_HEIGHT, INP_SUBSAMPLE_DISABLE, crop, INP_BINNING_DISABLE);
#endif
    }
    sensordplib_set_hw5x5_wdma3(hw5x5_cfg, dp_cb);
#if defined(DPV_FRAME_SPLIT) && DPV_FRAME_SPLIT
    dpv_cam_wdma3_addrs(g_dpv_cam_wdma3_lib);
    apply_uv();
#endif
    return 0;
}

#if (defined(DPV_L0_PROBE) && DPV_L0_PROBE) || (defined(DPV_FAST_FRAME) && DPV_FAST_FRAME) || (defined(DPV_CONSOLE) && DPV_CONSOLE) || \
    (defined(DPV_SENSOR_VTS) && DPV_SENSOR_VTS)
int dpv_cam_reg_read(uint16_t addr, uint8_t *val)
{
    return hx_drv_cis_get_reg(addr, val) == HX_CIS_NO_ERROR ? 0 : -1;
}

int dpv_cam_reg_write(uint16_t addr, uint8_t val)
{
    return hx_drv_cis_set_reg(addr, val, 0) == HX_CIS_NO_ERROR ? 0 : -1;
}

#endif
#if defined(DPV_L0_PROBE) && DPV_L0_PROBE
int dpv_cam_dp_setup_at(uint32_t wdma3_addr, int y_only)
{
    HW5x5_CFG_T hw5x5_cfg;
    memset(&hw5x5_cfg, 0, sizeof(hw5x5_cfg));
    hw5x5_cfg.hw5x5_path = DP_HW5X5_PATH;
    hw5x5_cfg.demos_bndmode = DP_HW5X5_DEMOS_BNDMODE;
    hw5x5_cfg.demos_color_mode = y_only ? DEMOS_COLORMODE_YUV400 : DEMOS_COLORMODE_YUV420;
    hw5x5_cfg.demos_pattern_mode = DP_HW5X5_DEMOS_PATTERN;
    hw5x5_cfg.demoslpf_roundmode = DP_HW5X5_DEMOSLPF_ROUNDMODE;
    hw5x5_cfg.hw55_crop_stx = 0;
    hw5x5_cfg.hw55_crop_sty = 0;
    hw5x5_cfg.hw55_in_width = DP_HW5X5_1X_CROP_WIDTH;
    hw5x5_cfg.hw55_in_height = DP_HW5X5_1X_CROP_HEIGHT;
    sensordplib_set_xDMA_baseaddrbyapp(s_jpeg_addr, s_jpeg_addr, wdma3_addr);
    sensordplib_set_jpegfilesize_addrbyapp(s_autofill_addr);
    sensordplib_set_hw5x5_wdma3(hw5x5_cfg, dp_cb);
    return 0;
}
#endif

int dpv_cam_start(void)
{
    g_dpv_cam_ev.frame_ready = 0;
    if (hx_drv_cis_setRegTable(OV5647_stream_on, HX_CIS_SIZE_N(OV5647_stream_on, HX_CIS_SensorSetting_t)) != HX_CIS_NO_ERROR)
        return -1;
    sensordplib_set_mclkctrl_xsleepctrl_bySCMode();
    s_capture_pending = 1;
    sensordplib_set_sensorctrl_start();
    return 0;
}

void dpv_cam_stop(void)
{
    s_capture_pending = 0;
    sensordplib_stop_capture();
    sensordplib_start_swreset();
    sensordplib_stop_swreset_WoSensorCtrl();
    hx_drv_cis_setRegTable(OV5647_stream_off, HX_CIS_SIZE_N(OV5647_stream_off, HX_CIS_SensorSetting_t));
    sensordplib_csirx_disable();
    g_dpv_cam_ev.frame_ready = 0;
}

void dpv_cam_capture(void)
{
    s_capture_pending = 1;
#if defined(DPV_FRAME_SPLIT) && DPV_FRAME_SPLIT
    apply_uv();
    sensordplib_retrigger_capture();
    {   /* did the library put its own (SRAM2-overrunning) U/V addresses back? */
        uint32_t a, sz;
        hx_drv_xdma_get_WDMA3Ch3AddrSize(&a, &sz);
        if (a != s_v_addr) g_dpv_cam_ev.uv_reapplied++;
    }
    apply_uv();   /* before the next frame start: the datapath writes nothing until then */
#else
    sensordplib_retrigger_capture();
#endif
}

/* ------------------------------------------------------------------------------------------------ JPEG (TPG path) */
static void jpeg_wdma2_cb(XDMA_WDMA2STATUS_E event)
{
    if (event == XDMA_WDMA2STATUS_NORMAL_FINISH) {
        hx_drv_xdma_WDMA2_clear_Normalint();
        s_jpeg_done = 1;
    } else {
        hx_drv_xdma_WDMA2_clear_AbNormalint();
        s_jpeg_err = 1;
    }
}

static void jpeg_rdma_cb(XDMA_RDMASTATUS_E event)
{
    if (event == XDMA_RDMASTATUS_NORMAL_FINISH) {
        hx_drv_xdma_RDMA_clear_Normalint();
    } else {
        hx_drv_xdma_RDMA_clear_AbNormalint();
        s_jpeg_err = 1;
    }
}

int dpv_cam_jpeg(uint32_t src_addr, int w, int h, int q, uint8_t *out, uint32_t cap, uint32_t *len, uint32_t timeout_us,
                 uint64_t (*now_us)(void))
{
    JPEG_CFG_T jpeg_cfg;
    TPGDPLIB_TPG_TIMING_CFG_T tpg_cfg;
    TPGDPLIB_WDMA2_CFG_T wdma2_cfg;
    TPGDPLIB_RDMA_CFG_T rdma_cfg;
    uint32_t wdma2_size = 0, real = 0;
    const uint32_t n = (uint32_t)(w * h);
    uint64_t t0;
    int rc = -1;

    if (hx_drv_jpeg_get_defCfg(&jpeg_cfg) != JPEG_NO_ERROR) return -1;
    jpeg_cfg.jpeg_path = JPEG_PATH_ENCODER_EN;
    jpeg_cfg.enc_width = (uint16_t)w;
    jpeg_cfg.enc_height = (uint16_t)h;
    jpeg_cfg.jpeg_enctype = JPEG_ENC_TYPE_YUV400;
    jpeg_cfg.jpeg_encqtable = q ? JPEG_ENC_QTABLE_10X : JPEG_ENC_QTABLE_4X;
    if (hx_drv_jpeg_get_EncOutMaxMEMSize(jpeg_cfg, &wdma2_size) != JPEG_NO_ERROR || wdma2_size > cap) return -1;

    memset(&tpg_cfg, 0, sizeof(tpg_cfg));
    tpg_cfg.tpg_width = (uint16_t)w;
    tpg_cfg.tpg_height = (uint16_t)h;
    tpg_cfg.blanking_autoset = 1;
    wdma2_cfg.dma_mode = XDMA_WDMA2_DMAMODE_SNAPSHOT;
    wdma2_cfg.wdma2_startaddr = (uint32_t)out;
    wdma2_cfg.wdma2_offset = wdma2_size;
    wdma2_cfg.wdma2_startcnt = 0;
    wdma2_cfg.wdma2_tgtloop = 10;
    wdma2_cfg.fin_mode = XDMA_WDMA2_SNAPSHOT_FINMODE_FE;
    rdma_cfg.rdma_ch1_startaddr = src_addr;
    rdma_cfg.rdma_ch1_size = n;
    rdma_cfg.rdma_ch2_startaddr = src_addr + n;           /* neutral chroma planes (128), see dpv_cam.h */
    rdma_cfg.rdma_ch2_size = n >> 2;
    rdma_cfg.rdma_ch3_startaddr = src_addr + n + (n >> 2);
    rdma_cfg.rdma_ch3_size = n >> 2;
    rdma_cfg.finmode = XDMA_RDMA_FINSRC_THR;

    hx_CleanDCache_by_Addr((volatile void *)src_addr, (int32_t)(n + (n >> 1)));
    /* The CPU wiped `out` (dp_wipe): dirty lines must not be evicted over the bytes WDMA2 writes. Clean (the zeros reach
     * SRAM) and invalidate (no stale line is read after the job) the whole buffer before the job starts. */
    hx_CleanInvalidateDCache_by_Addr((volatile void *)out, (int32_t)((cap + 31u) & ~31u));
    s_jpeg_done = 0;
    s_jpeg_err = 0;
    setup_tpgdp_jpegenc_wdma2(jpeg_cfg, tpg_cfg, wdma2_cfg, rdma_cfg, jpeg_wdma2_cb, jpeg_rdma_cb);
    t0 = now_us();
    while (!s_jpeg_done && !s_jpeg_err) {
        if (now_us() - t0 > timeout_us) break;
    }
    if (s_jpeg_done && !s_jpeg_err) {
        hx_drv_jpeg_get_EncOutRealMEMSize(&real);
        hx_InvalidateDCache_by_Addr((volatile void *)out, (int32_t)((real + 31u) & ~31u));
        if (real > 0 && real <= cap) {
            *len = real;
            rc = 0;
        }
    }
    /* hand the datapath back to the sensor path for the next capture (as allon_jpeg_encode does: datapath set-up without
     * INP init, then the caller re-triggers) */
    dpv_cam_dp_setup(0);
    return rc;
}
