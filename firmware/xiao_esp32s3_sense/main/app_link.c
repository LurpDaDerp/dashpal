/* See app_link.h. */
#include "app_link.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "ble_gatt.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_intr_alloc.h"
#include "esp_log.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs.h"
#include "uart_drain.h"
#include "view_relay.h"

static const char *TAG = "we2";

#define ORIENT_NVS_NS "dp_we2"
#define ORIENT_NVS_KEY "orient"

enum { REQ_PAUSE = 1, REQ_RESET, REQ_ORIENT, REQ_VIEW_TEST, REQ_HOLD_RESET };
typedef struct {
    uint8_t kind, a, b;
} req_t;

static we2_link_t *s_L;                    /* the link task's own (PSRAM) */
static const app_settings_t *s_settings;
static QueueHandle_t s_uart_q, s_req_q, s_frame_q;
static portMUX_TYPE s_snap_mux = portMUX_INITIALIZER_UNLOCKED;
static we2_link_status_t s_snap;
static volatile uint32_t s_frames_dropped;
static volatile uint32_t s_aim_frames;   /* aiming frames (DP_FF_AIM) kept from the engine (app_link_aim_frames) */
static bool s_view_test;
static uint32_t s_test_pictures, s_test_bytes_max;
static uint8_t s_running;

static int64_t now_us(void) { return esp_timer_get_time(); }

/* ---------------------------------------------------------------- RESETN and NVS */

static void resetn_input(void)
{
    gpio_reset_pin((gpio_num_t)APP_WE2_RESETN_GPIO);
    gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_INPUT);
    gpio_set_pull_mode((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_FLOATING);   /* the vision board pulls RESETN up (10 k) */
}

/* Open-drain style only: the pin is driven low or released, never driven high (the vision board's 10 k pull-up brings
 * RESETN back).  The output latch is set to 0 before the driver is enabled, and the driver is open-drain, so even a
 * stray latch of 1 could not source 3.3 V into the line.  Reached only through resetn_pulse_if_allowed(). */
static void resetn_pulse(void)
{
    gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 0);
    gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_OUTPUT_OD);
    vTaskDelay(pdMS_TO_TICKS(APP_WE2_RESETN_PULSE_MS));
    gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_INPUT);   /* released: an input again */
}

/* Turning off (app_link_hold_we2_reset): RESETN driven low, open-drain, and the pad held low through the XIAO's deep sleep, so
 * the vision board stays in reset (camera, NPU and M55 stopped) until a button wakes the XIAO (power_release_we2 lets it go).
 * Once held, no pulse may release it. */
static volatile int s_reset_held = 0;

static void resetn_hold_low(void)
{
    s_reset_held = 1;
    gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 0);
    gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_OUTPUT_OD);
    gpio_hold_en((gpio_num_t)APP_WE2_RESETN_GPIO);
}

/* device.we2_reset_pulse 0: never pulsed. Returns 0 when pulsed, -1 when the setting forbids it (or the board is being turned
 * off: RESETN is held low). */
static int resetn_pulse_if_allowed(void)
{
    if (s_reset_held) return -1;
    if (s_settings && !s_settings->device.we2_reset_pulse) return -1;
    resetn_pulse();
    return 0;
}

static uint8_t orient_load(void)
{
    uint8_t k = DP_ORIENT_AUTO;
    nvs_handle_t h;
    if (nvs_open(ORIENT_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_u8(h, ORIENT_NVS_KEY, &k) != ESP_OK) k = DP_ORIENT_AUTO;
        nvs_close(h);
    }
    return (k <= 3 || k == DP_ORIENT_AUTO) ? k : (uint8_t)DP_ORIENT_AUTO;
}

static void orient_store(uint8_t k)
{
    nvs_handle_t h;
    if (nvs_open(ORIENT_NVS_NS, NVS_READWRITE, &h) != ESP_OK) return;
    if (nvs_set_u8(h, ORIENT_NVS_KEY, k) == ESP_OK) nvs_commit(h);
    nvs_close(h);
}

/* ---------------------------------------------------------------- we2_link callbacks (link task) */

static void cb_write(void *user, const uint8_t *buf, size_t n)
{
    (void)user;
    uart_write_bytes(APP_WE2_UART, buf, n);   /* one call per packet: the WE2's quiet-line rule */
}

static void hex8(char *out, const uint8_t *h)
{
    for (int i = 0; i < 8; ++i) sprintf(out + 2 * i, "%02x", h[i]);
}

static void cb_hello(void *user, const dp_hello_t *h, int link_ok)
{
    (void)user;
    char d[17], l[17], g[17];
    hex8(d, h->hash_det);
    hex8(l, h->hash_lm);
    hex8(g, h->hash_gaze);
    if (link_ok) {
        ESP_LOGI(TAG, "vision board hello: firmware %u.%u.%u, link v%u, frame %ux%u, caps 0x%08" PRIx32 ", models det %s lm %s gaze %s",
                 h->fw_major, h->fw_minor, h->fw_patch, h->link_ver, h->img_w, h->img_h, h->caps, d, l, g);
    } else {
        ESP_LOGE(TAG, "vision board speaks link v%u, this firmware v%u: link version mismatch (reset pulses stop; update one board)",
                 h->link_ver, (unsigned)DP_LINK_VERSION);
    }
    view_relay_set_ready(link_ok && (h->caps & DP_CAP_VIEW) != 0);
}

static app_link_rx_window_t s_rxw;             /* written by the link task only */
static volatile bool s_rxw_reset = false;

static void rx_window_note(uint32_t id)
{
    if (s_rxw_reset) { memset(&s_rxw, 0, sizeof s_rxw); s_rxw_reset = false; }
    if (!s_rxw.frames) s_rxw.first_id = id;
    else if (id > s_rxw.last_id) s_rxw.id_missing += id - s_rxw.last_id - 1;
    else s_rxw.id_back++;
    s_rxw.last_id = id;
    s_rxw.frames++;
}

void app_link_rx_window(app_link_rx_window_t *w) { *w = s_rxw; if (s_rxw_reset) memset(w, 0, sizeof *w); }
void app_link_rx_window_reset(void) { s_rxw_reset = true; }

static void cb_frame(void *user, const dp_frame_t *f, int64_t t_us)
{
    (void)user;
    rx_window_note(f->frame_id);
    if (s_L->view_on) {   /* the AIM record of this frame, for the picture of the same frame_id and for the phone */
        ble_view_aim_t a;
        view_relay_aim(f, &s_settings->engine, &a);
        we2_link_note_aim(s_L, f->frame_id, &a);
        if (ble_gatt_view_on()) ble_gatt_aim_put(&a);
    }
    if (f->flags & DP_FF_AIM) {   /* a detector-only aiming frame: its AIM only, never the engine's */
        s_aim_frames++;
        return;
    }
    app_frame_t af;
    af.f = *f;
    af.t_us = t_us;
    if (xQueueSend(s_frame_q, &af, 0) != pdTRUE) {   /* the engine fell behind: the oldest frame goes */
        app_frame_t old;
        xQueueReceive(s_frame_q, &old, 0);
        xQueueSend(s_frame_q, &af, 0);
        s_frames_dropped++;
    }
}

static void cb_log(void *user, const char *text, size_t n)
{
    (void)user;
    ESP_LOGI(TAG, "vision board: %.*s", (int)(n > 200 ? 200 : n), text);
}

static void cb_ctl_done(void *user, uint8_t op, uint8_t status, uint8_t sends)
{
    (void)user;
    if (status == WE2_CTL_TIMEOUT) ESP_LOGW(TAG, "CONTROL op %u: no ACK after %u sends", op, sends);
    else if (status != DP_ACK_OK) ESP_LOGW(TAG, "CONTROL op %u: refused, status %u", op, status);
}

static void cb_picture(void *user, const uint8_t *jpeg, size_t len, uint32_t frame_id, const ble_view_aim_t *aim, uint8_t orient_k)
{
    (void)user;
    (void)frame_id;
    if (ble_gatt_view_on()) {
        ble_gatt_aim_put(aim);                     /* the AIM of the very frame the picture shows, then the picture */
        ble_gatt_view_offer(jpeg, len, orient_k);  /* copied into the view core's buffer, with its quarter turns */
    } else if (s_view_test) {
        s_test_pictures++;               /* "we2 view test": counted, never sent, kept or logged */
        if (len > s_test_bytes_max) s_test_bytes_max = (uint32_t)len;
    }
}

/* The NVS write of a locked orientation waits for the engine task (app_link_service): an NVS commit can block for tens of
 * milliseconds with the cache off, and the link task must keep draining the UART meanwhile. 0xFFFF = nothing to store. */
static volatile uint16_t s_orient_to_store = 0xFFFF;
static portMUX_TYPE s_orient_mux = portMUX_INITIALIZER_UNLOCKED;

static void orient_store_later(uint8_t k)
{
    portENTER_CRITICAL(&s_orient_mux);
    s_orient_to_store = k;
    portEXIT_CRITICAL(&s_orient_mux);
}

void app_link_service(void)
{
    portENTER_CRITICAL(&s_orient_mux);
    const uint16_t k = s_orient_to_store;
    s_orient_to_store = 0xFFFF;
    portEXIT_CRITICAL(&s_orient_mux);
    if (k != 0xFFFF) orient_store((uint8_t)k);
}

static void cb_orient(void *user, uint8_t k)
{
    (void)user;
    orient_store_later(k);
    if (k == DP_ORIENT_AUTO) ESP_LOGI(TAG, "aiming stream: mount orientation back to auto (the vision board searches and locks again)");
    else ESP_LOGI(TAG, "mount orientation locked at %u quarter turns: stored for the next boot", k);
}

static void cb_reset(void *user, const char *why)
{
    (void)user;
    if (s_settings && !s_settings->device.we2_reset_pulse) {
        ESP_LOGW(TAG, "%s (5 s, then a doubling wait up to 60 s while none comes back): RESETN pulse not sent (device.we2_reset_pulse 0)", why);
        return;
    }
    ESP_LOGW(TAG, "%s (5 s, then a doubling wait up to 60 s while none comes back): pulsing the vision board's RESETN", why);
    resetn_pulse_if_allowed();
}

/* ---------------------------------------------------------------- the link task */

static void serve_requests(int64_t t)
{
    req_t r;
    while (xQueueReceive(s_req_q, &r, 0) == pdTRUE) {
        switch (r.kind) {
        case REQ_PAUSE: we2_link_pause(s_L, t, r.a, r.b); break;
        case REQ_RESET:
            if (resetn_pulse_if_allowed() == 0) {
                ESP_LOGW(TAG, "console: pulsed the vision board's RESETN");
                we2_link_note_reset(s_L, now_us());
            } else {
                ESP_LOGW(TAG, "console: RESETN pulse not sent (device.we2_reset_pulse 0)");
            }
            break;
        case REQ_ORIENT:
            orient_store_later(r.a);
            we2_link_set_orient(s_L, t, r.a);
            break;
        case REQ_VIEW_TEST:
            s_view_test = r.a != 0;
            if (s_view_test) s_test_pictures = s_test_bytes_max = 0;
            break;
        case REQ_HOLD_RESET:
            resetn_hold_low();
            break;
        default: break;
        }
    }
}

/* uart_drain.h ports: the driver's ring and the link decoder */
static int port_buffered(void *user, size_t *n)
{
    (void)user;
    return uart_get_buffered_data_len(APP_WE2_UART, n) == ESP_OK ? 0 : -1;
}

static int port_read(void *user, uint8_t *buf, size_t n)
{
    (void)user;
    return uart_read_bytes(APP_WE2_UART, buf, (uint32_t)n, 0);
}

static void port_sink(void *user, const uint8_t *buf, size_t n)
{
    (void)user;
    we2_link_rx(s_L, now_us(), buf, n);
}

static void link_task(void *arg)
{
    (void)arg;
    static const ud_port_t port = {port_buffered, port_read, port_sink, NULL};
    esp_task_wdt_add(NULL);   /* the task watchdog: this loop runs at least every APP_WE2_TICK_MS */
    for (;;) {
        esp_task_wdt_reset();
        uart_event_t ev;
        uint8_t buf[256];
        if (xQueueReceive(s_uart_q, &ev, pdMS_TO_TICKS(APP_WE2_TICK_MS)) == pdTRUE) {
            if (ev.type == UART_DATA) {
                /* every buffered byte, not ev.size: a dropped event (full queue) must not leave the reader behind the wire.
                 * The driver's receive timeout (the line has been quiet, measured on the wire) runs the quiet-line rule
                 * only when the ring is empty after the drain. */
                if (ud_on_data_event(&port, buf, sizeof buf, ev.timeout_flag)) we2_link_rx_idle(s_L, now_us());
            } else if (ev.type == UART_FIFO_OVF || ev.type == UART_BUFFER_FULL) {
                ESP_LOGW(TAG, "UART receive overflow: input dropped");
                uart_flush_input(APP_WE2_UART);
                xQueueReset(s_uart_q);
            }
        }
        ud_drain(&port, buf, sizeof buf, UD_MAX_ROUNDS);   /* bytes whose events were dropped (wiped after use) */
        const int64_t t = now_us();
        serve_requests(t);
        /* the phone's aiming stream (or the console's view test) on / off: VIEW_START / VIEW_STOP */
        const int want_view = ble_gatt_view_on() || s_view_test;
        if (view_relay_take_wipe()) we2_link_view_wipe(s_L);   /* every BLE stop wipes, even one between two polls */
        if (want_view != s_L->view_on) we2_link_view(s_L, t, want_view);
        we2_link_tick(s_L, t);
        we2_link_status_t st;
        we2_link_status(s_L, t, &st);
        portENTER_CRITICAL(&s_snap_mux);
        s_snap = st;
        portEXIT_CRITICAL(&s_snap_mux);
    }
}

/* ---------------------------------------------------------------- API */

/* The UART driver's interrupt is allocated on the core that installs the driver: a short task on core 1 installs it, so
 * the ISR runs away from the Bluetooth controller and NimBLE on core 0. ESP_INTR_FLAG_IRAM with CONFIG_UART_ISR_IN_IRAM:
 * the ISR keeps draining the 128-byte FIFO while a flash write or erase (LittleFS, NVS) has the cache off. */
static TaskHandle_t s_starter;
static volatile int s_uart_rc = -1;

static void uart_install_task(void *arg)
{
    (void)arg;
    s_uart_rc = uart_driver_install(APP_WE2_UART, APP_WE2_RX_BUF, APP_WE2_TX_BUF, APP_WE2_EVQ_LEN, &s_uart_q, ESP_INTR_FLAG_IRAM) == ESP_OK ? 0 : -1;
    xTaskNotifyGive(s_starter);
    vTaskDelete(NULL);
}

static int uart_install_on_core1(void)
{
    s_starter = xTaskGetCurrentTaskHandle();
    if (xTaskCreatePinnedToCore(uart_install_task, "we2_uart", 3072, NULL, APP_WE2_TASK_PRIORITY, NULL, APP_WE2_TASK_CORE) != pdPASS) return -1;
    if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1000)) == 0) return -1;
    return s_uart_rc;
}

int app_link_start(const app_settings_t *settings)
{
    s_settings = settings;
    resetn_input();
    const uart_config_t uc = {
        .baud_rate = APP_WE2_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    if (uart_install_on_core1() != 0) return -1;
    if (uart_param_config(APP_WE2_UART, &uc) != ESP_OK) return -1;
    if (uart_set_pin(APP_WE2_UART, APP_WE2_TX_GPIO, APP_WE2_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE) != ESP_OK) return -1;
    if (uart_set_rx_timeout(APP_WE2_UART, APP_WE2_RX_TOUT_SYMBOLS) != ESP_OK)
        ESP_LOGW(TAG, "UART receive timeout of %d symbols refused: the driver's default is used", APP_WE2_RX_TOUT_SYMBOLS);
    if (uart_set_rx_full_threshold(APP_WE2_UART, APP_WE2_RX_FULL_THRESH) != ESP_OK)
        ESP_LOGW(TAG, "UART receive threshold of %d bytes refused: the driver's default is used", APP_WE2_RX_FULL_THRESH);
    s_req_q = xQueueCreate(8, sizeof(req_t));
    s_frame_q = xQueueCreate(APP_WE2_FRAME_QUEUE, sizeof(app_frame_t));
    s_L = (we2_link_t *)heap_caps_calloc(1, sizeof *s_L, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_req_q || !s_frame_q || !s_L) return -1;
    dp_lens_t lens;
    const app_device_t *d = &settings->device;
    const bool have_lens = d->lens_fx > 0.0 && d->lens_fy > 0.0;
    if (have_lens) {   /* a principal point left unset (0) is the frame centre, never (0, 0) */
        lens.fx = (float)d->lens_fx;
        lens.fy = (float)d->lens_fy;
        lens.cx = (float)(d->lens_cx > 0.0 ? d->lens_cx : APP_WE2_LENS_CX_DEFAULT);
        lens.cy = (float)(d->lens_cy > 0.0 ? d->lens_cy : APP_WE2_LENS_CY_DEFAULT);
        lens.k1 = (float)d->lens_k1;
        lens.k2 = (float)d->lens_k2;
    }
    const uint8_t k = orient_load();
    const we2_link_ops_t ops = {NULL, cb_write, cb_hello, cb_frame, NULL, cb_log, cb_ctl_done, cb_picture, cb_orient, cb_reset};
    we2_link_init(s_L, &ops, now_us(), k, have_lens ? &lens : NULL, d->overheat_c, d->overheat_clear_c);
    ESP_LOGI(TAG, "link on UART%d at %d baud (TX GPIO%d D6, RX GPIO%d D7), RESETN GPIO%d D3 (pulses %s); stored orientation %s%u, lens %s",
             (int)APP_WE2_UART, APP_WE2_BAUD, APP_WE2_TX_GPIO, APP_WE2_RX_GPIO, APP_WE2_RESETN_GPIO,
             d->we2_reset_pulse ? "on" : "off (device.we2_reset_pulse 0)", k == DP_ORIENT_AUTO ? "auto " : "",
             k == DP_ORIENT_AUTO ? 0u : (unsigned)k, have_lens ? "from config.json" : "the vision board's default");
    if (xTaskCreatePinnedToCore(link_task, "we2_link", APP_WE2_TASK_STACK, NULL, APP_WE2_TASK_PRIORITY, NULL, APP_WE2_TASK_CORE) != pdPASS)
        return -1;
    s_running = 1;
    return 0;
}

int app_link_take_frame(app_frame_t *out, uint32_t wait_ms)
{
    if (!s_frame_q) {
        vTaskDelay(pdMS_TO_TICKS(wait_ms));
        return 0;
    }
    return xQueueReceive(s_frame_q, out, pdMS_TO_TICKS(wait_ms)) == pdTRUE;
}

void app_link_status(we2_link_status_t *st)
{
    portENTER_CRITICAL(&s_snap_mux);
    *st = s_snap;
    portEXIT_CRITICAL(&s_snap_mux);
}

static int post(uint8_t kind, uint8_t a, uint8_t b)
{
    if (!s_req_q) return -1;
    const req_t r = {kind, a, b};
    return xQueueSend(s_req_q, &r, 0) == pdTRUE ? 0 : -1;
}

int app_link_pause(uint8_t reason, int on) { return post(REQ_PAUSE, reason, on ? 1 : 0); }
int app_link_reset_we2(void) { return post(REQ_RESET, 0, 0); }
int app_link_set_orient(uint8_t k) { return post(REQ_ORIENT, k, 0); }
int app_link_view_test(int on) { return post(REQ_VIEW_TEST, on ? 1 : 0, 0); }

int app_link_hold_we2_reset(uint32_t wait_ms)
{
    if (s_settings && !s_settings->device.we2_reset_pulse) return -1;   /* the user forbade driving RESETN at all */
    if (!s_running) {   /* no link task (a boot halted before step 7): nothing else drives the pin */
        resetn_hold_low();
        return 0;
    }
    if (post(REQ_HOLD_RESET, 0, 0) != 0) {
        resetn_hold_low();   /* the queue is full: the link task's pulse rule is blocked by s_reset_held from here on */
        return 0;
    }
    for (uint32_t waited = 0; !s_reset_held && waited < wait_ms; waited += 10) vTaskDelay(pdMS_TO_TICKS(10));
    if (!s_reset_held) resetn_hold_low();
    return 0;
}
uint32_t app_link_frames_dropped(void) { return s_frames_dropped; }
uint32_t app_link_aim_frames(void) { return s_aim_frames; }

void app_link_health_json(char *buf, size_t cap)
{
    we2_link_status_t st;
    app_link_status(&st);
    const dp_health_t *h = &st.health;
    const dp_hello_t *o = &st.hello;
    char d[17] = "", l[17] = "", g[17] = "";
    if (st.n.hellos) {
        hex8(d, o->hash_det);
        hex8(l, o->hash_lm);
        hex8(g, o->hash_gaze);
    }
    const int64_t age_ms = st.last_frame_us >= 0 ? (now_us() - st.last_frame_us) / 1000 : -1;
    snprintf(buf, cap,
             "{\"link\":%d,\"hello\":%d,\"fw\":\"%u.%u.%u\",\"link_ver\":%u,\"caps\":%" PRIu32 ",\"frame\":[%u,%u],"
             "\"models\":{\"det\":\"%s\",\"lm\":\"%s\",\"gaze\":\"%s\"},"
             "\"health\":%d,\"temp_c\":%d,\"fps\":%.1f,\"ms\":{\"det\":%.1f,\"lm\":%.1f,\"gaze\":%.1f},\"dropped\":%" PRIu32 ",\"err\":%" PRIu32 ","
             "\"orient\":%u,\"locked\":%u,\"uptime_s\":%" PRIu32 ","
             "\"stall\":%d,\"camera_err\":%d,\"mismatch\":%d,\"paused\":%u,\"overheated\":%d,\"view\":%d,\"last_frame_ms\":%" PRId64 ","
             "\"frames\":%" PRIu32 ",\"healths\":%" PRIu32 ",\"hellos\":%" PRIu32 ",\"stalls\":%" PRIu32 ",\"resets\":%" PRIu32 ","
             "\"reset_held\":%d,\"resets_held\":%" PRIu32 ",\"temp_lost\":%d,\"state_fixes\":%" PRIu32 ",\"hello_reqs\":%" PRIu32 ","
             "\"health_age_ms\":%" PRId64 ","
             "\"clock_offset_us\":%" PRId64 ",\"clock_resets\":%" PRIu32 ","
             "\"rx\":{\"packets\":%" PRIu32 ",\"ver\":%" PRIu32 ",\"len\":%" PRIu32 ",\"crc\":%" PRIu32 ",\"timeout\":%" PRIu32 ",\"skipped\":%" PRIu32 "},"
             "\"ctl\":{\"sent\":%" PRIu32 ",\"retries\":%" PRIu32 ",\"failed\":%" PRIu32 ",\"dropped\":%" PRIu32 "},"
             "\"pictures\":%" PRIu32 ",\"pictures_no_aim\":%" PRIu32 ",\"view_test\":{\"on\":%d,\"pictures\":%" PRIu32 ",\"max_bytes\":%" PRIu32 "},"
             "\"engine_queue_dropped\":%" PRIu32 ",\"aim_frames_not_to_engine\":%" PRIu32 "}",
             s_running, st.hello_seen, o->fw_major, o->fw_minor, o->fw_patch, o->link_ver, o->caps, o->img_w, o->img_h, d, l, g,
             st.health_valid, h->temp_c, h->fps_x10 / 10.0, h->t_det_x10 / 10.0, h->t_lm_x10 / 10.0, h->t_gaze_x10 / 10.0, h->frames_dropped,
             h->err_flags, h->orient_k, h->orient_locked, h->uptime_s, st.stall, st.camera_err, st.mismatch, st.pause_reasons, st.overheated,
             st.view_on, age_ms, st.n.frames, st.n.healths, st.n.hellos, st.n.stalls, st.n.resets, st.reset_held, st.n.resets_held,
             st.temp_lost, st.n.state_fixes, st.n.hello_reqs, st.health_age_us >= 0 ? st.health_age_us / 1000 : (int64_t)-1,
             st.clock_offset_us == INT64_MIN ? (int64_t)0 : st.clock_offset_us, st.clock_resets, st.rx.packets, st.rx.err_ver, st.rx.err_len,
             st.rx.err_crc, st.rx.err_timeout, st.rx.skipped, st.n.ctl_sent, st.n.ctl_retries, st.n.ctl_failed, st.n.ctl_dropped, st.n.pictures,
             st.n.pictures_no_aim, s_view_test ? 1 : 0, s_test_pictures, s_test_bytes_max, s_frames_dropped, s_aim_frames);
}
