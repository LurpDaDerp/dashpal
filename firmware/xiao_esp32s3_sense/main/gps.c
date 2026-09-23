/* GPS reader: UART1 -> nmea parser, snapshots under a spinlock.  The course-over-ground rate uses
 * successive course values at least 0.5 s apart (RMC and VTG of the same epoch carry the same
 * course) and only above 15 km/h, where the course is well defined; courses are clockwise, so the
 * rate is negated to match the IMU's counter-clockwise-positive yaw rate. */
#include "gps.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "gps";

#define RX_BUF 1024
#define TASK_STACK 3072
#define PRESENT_S 5.0
#define FIX_VALID_S 3.0
#define COG_MIN_KMH 15.0f
#define COG_MIN_DT_S 0.5
#define COG_MAX_DT_S 3.0

static nmea_parser_t s_parser;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static nmea_fix_t s_fix;             /* snapshot of s_parser.fix */
static float s_cog_rate = NAN;
static double s_cog_rate_s = -1.0;
static double s_prev_course_s = -1.0;
static float s_prev_course = 0.0f;
static int s_baud = 9600;

static double now_s(void) { return (double)esp_timer_get_time() * 1e-6; }

static void update_cog_rate(const nmea_fix_t *f)
{
    if (!f->valid || !f->has_course || f->last_course_s == s_prev_course_s) return;
    double t = f->last_course_s;
    if (s_prev_course_s >= 0.0 && t - s_prev_course_s < COG_MIN_DT_S) return;
    if (f->speed_kmh >= COG_MIN_KMH && s_prev_course_s >= 0.0 && t - s_prev_course_s <= COG_MAX_DT_S) {
        float d = f->course_deg - s_prev_course;
        if (d > 180.0f) d -= 360.0f;
        if (d < -180.0f) d += 360.0f;
        s_cog_rate = -d / (float)(t - s_prev_course_s);
        s_cog_rate_s = t;
    }
    s_prev_course = f->course_deg;
    s_prev_course_s = t;
}

static void reader_task(void *arg)
{
    (void)arg;
    uint8_t buf[128];
    bool announced = false, warned_silent = false, warned_garbage = false;
    uint32_t bytes = 0;
    double t0 = now_s();
    for (;;) {
        int n = uart_read_bytes(APP_GPS_UART_NUM, buf, sizeof(buf), pdMS_TO_TICKS(100));
        double t = now_s();
        if (n > 0) {
            bytes += (uint32_t)n;
            if (nmea_feed(&s_parser, (const char *)buf, (size_t)n, t) > 0) {
                portENTER_CRITICAL(&s_mux);
                s_fix = s_parser.fix;
                update_cog_rate(&s_fix);
                portEXIT_CRITICAL(&s_mux);
                if (!announced) { announced = true; ESP_LOGI(TAG, "NMEA stream detected at %d baud", s_baud); }
            }
        }
        /* diagnostics, once each: nothing at all vs bytes that never form a valid sentence (baud) */
        if (!announced && t - t0 > PRESENT_S) {
            if (!bytes && !warned_silent) { warned_silent = true; ESP_LOGW(TAG, "no data on GPIO%d: no GPS (speed unknown, speed-gated rules use their fallback)", APP_GPS_RX_GPIO); }
            if (bytes > 200 && !warned_garbage) { warned_garbage = true; ESP_LOGW(TAG, "%u bytes but no valid NMEA: wrong baud rate (%d)?", (unsigned)bytes, s_baud); }
        }
    }
}

int gps_init(int baud)
{
    s_baud = baud > 0 ? baud : APP_GPS_BAUD;
    nmea_init(&s_parser);
    s_fix = s_parser.fix;
    uart_config_t cfg = {
        .baud_rate = s_baud,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    esp_err_t err = uart_driver_install(APP_GPS_UART_NUM, RX_BUF, 0, 0, NULL, 0);
    if (err == ESP_OK) err = uart_param_config(APP_GPS_UART_NUM, &cfg);
    if (err == ESP_OK) err = uart_set_pin(APP_GPS_UART_NUM, APP_GPS_TX_GPIO, APP_GPS_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "UART%d setup failed (%s): no GPS", APP_GPS_UART_NUM, esp_err_to_name(err));
        return -1;
    }
    gpio_set_pull_mode(APP_GPS_RX_GPIO, GPIO_PULLUP_ONLY);   /* an unwired RX idles high instead of floating into noise */
    if (xTaskCreatePinnedToCore(reader_task, "gps", TASK_STACK, NULL, APP_GPS_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "reader task creation failed");
        return -1;
    }
    ESP_LOGI(TAG, "UART%d %d baud, RX GPIO%d, TX GPIO%d", APP_GPS_UART_NUM, s_baud, APP_GPS_RX_GPIO, APP_GPS_TX_GPIO);
    return 0;
}

void gps_get(gps_state_t *o)
{
    nmea_fix_t f;
    float cog;
    double cog_s;
    portENTER_CRITICAL(&s_mux);
    f = s_fix;
    cog = s_cog_rate;
    cog_s = s_cog_rate_s;
    portEXIT_CRITICAL(&s_mux);
    double t = now_s();
    memset(o, 0, sizeof(*o));
    o->present = f.last_sentence_s >= 0.0 && t - f.last_sentence_s < PRESENT_S;
    o->fix_age_s = f.last_valid_s >= 0.0 ? (float)(t - f.last_valid_s) : INFINITY;
    o->fix = f.valid && o->fix_age_s < FIX_VALID_S;
    o->speed_kmh = (o->fix && f.speed_kmh >= 0.0f && f.last_speed_s >= 0.0 && t - f.last_speed_s < FIX_VALID_S) ? f.speed_kmh : -1.0f;
    o->has_course = o->fix && f.has_course;
    o->course_deg = f.course_deg;
    o->cog_rate_dps = (o->fix && o->speed_kmh >= COG_MIN_KMH && cog_s >= 0.0 && t - cog_s < FIX_VALID_S) ? cog : NAN;
    o->sats = f.sats;
    o->fix_quality = f.fix_quality;
    o->hdop = f.hdop;
    o->lat_deg = f.lat_deg;
    o->lon_deg = f.lon_deg;
    o->has_position = f.has_position;
    o->utc = f.utc;
    o->utc_age_s = (f.utc.has_time && f.last_time_s >= 0.0) ? (float)(t - f.last_time_s) : INFINITY;
    o->sentences_ok = f.n_ok;
    o->sentences_bad = f.n_bad;
}

double gps_unix_time_now(void)
{
    gps_state_t g;
    gps_get(&g);
    int64_t s = nmea_unix_seconds(&g.utc);
    if (s < 0 || !isfinite(g.utc_age_s)) return -1.0;
    return (double)s + g.utc.millisecond * 1e-3 + g.utc_age_s;
}

int gps_local_minutes_now(int tz_offset_min)
{
    double u = gps_unix_time_now();
    if (u < 0.0) {
        gps_state_t g;
        gps_get(&g);
        return nmea_local_minutes(&g.utc, tz_offset_min);   /* time without a date: no extrapolation */
    }
    int64_t local = (int64_t)u + (int64_t)tz_offset_min * 60;
    int m = (int)((local / 60) % 1440);
    return m < 0 ? m + 1440 : m;
}
