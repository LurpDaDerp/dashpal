#include "status_log.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "alerts.h"
#include "app_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "status";
static void (*volatile s_halt_poll)(void) = NULL;   /* status_log_set_halt_poll */

/* ---- the retained log ------------------------------------------------------------------- */
/* s_lock guards the line buffer and both stores; the line is written to stdout while it is held,
 * so the stored order is the printed order.  The "log" dump never takes s_lock while it holds the
 * stdout lock (it copies first), so the two locks are always taken in the same order. */
static SemaphoreHandle_t s_lock = NULL;
static vprintf_like_t s_prev_vprintf = NULL;
static char s_line[384];
static char *s_start = NULL;   /* the first APP_LOG_BOOT_BYTES since power-up */
static size_t s_start_len = 0;
static char *s_ring = NULL;    /* then the most recent APP_LOG_RING_BYTES */
static size_t s_ring_total = 0;

static void store(const char *s, size_t n)
{
    if (s_start_len < APP_LOG_BOOT_BYTES) {
        size_t k = APP_LOG_BOOT_BYTES - s_start_len;
        if (k > n) k = n;
        memcpy(s_start + s_start_len, s, k);
        s_start_len += k;
        s += k;
        n -= k;
    }
    for (size_t i = 0; i < n; ++i) s_ring[(s_ring_total + i) % APP_LOG_RING_BYTES] = s[i];
    s_ring_total += n;
}

static int tee_vprintf(const char *fmt, va_list ap)
{
    /* before the scheduler runs or from an ISR a mutex cannot be taken: print without storing */
    if (xPortInIsrContext() || xTaskGetSchedulerState() != taskSCHEDULER_RUNNING) return s_prev_vprintf(fmt, ap);
    xSemaphoreTakeRecursive(s_lock, portMAX_DELAY);
    int n = vsnprintf(s_line, sizeof s_line, fmt, ap);
    size_t len = n < 0 ? 0 : (size_t)n;
    if (len >= sizeof s_line) {   /* truncated: keep the line a line */
        len = sizeof s_line - 1;
        memcpy(s_line + len - 4, "...\n", 4);
    }
    store(s_line, len);
    fputs(s_line, stdout);
    xSemaphoreGiveRecursive(s_lock);
    return n;
}

void status_log_dump(void)
{
    char *copy = s_prev_vprintf ? heap_caps_malloc(APP_LOG_BOOT_BYTES + APP_LOG_RING_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : NULL;
    if (!copy) {
        printf("{\"log_begin\":{\"bytes\":0,\"note\":\"log capture unavailable (no memory)\"}}\n{\"log_end\":0}\n");
        return;
    }
    xSemaphoreTakeRecursive(s_lock, portMAX_DELAY);
    size_t start_len = s_start_len;
    memcpy(copy, s_start, start_len);
    size_t ring_total = s_ring_total;
    size_t ring_len = ring_total < APP_LOG_RING_BYTES ? ring_total : APP_LOG_RING_BYTES;
    for (size_t i = 0; i < ring_len; ++i) copy[start_len + i] = s_ring[(ring_total - ring_len + i) % APP_LOG_RING_BYTES];
    xSemaphoreGiveRecursive(s_lock);

    char *ring = copy + start_len;
    size_t skipped = ring_total - ring_len;
    if (skipped) {   /* the ring wrapped: start at its first whole line */
        char *nl = memchr(ring, '\n', ring_len);
        size_t cut = nl ? (size_t)(nl - ring) + 1 : ring_len;
        ring += cut;
        ring_len -= cut;
        skipped += cut;
    }
    flockfile(stdout);   /* one uninterrupted block: other tasks' lines wait */
    printf("{\"log_begin\":{\"bytes\":%u,\"not_kept\":%u,\"uptime_s\":%.1f}}\n", (unsigned)(start_len + ring_len), (unsigned)skipped,
           (double)esp_timer_get_time() * 1e-6);
    fwrite(copy, 1, start_len, stdout);
    if (skipped) printf("... (%u bytes of log here were not kept) ...\n", (unsigned)skipped);
    fwrite(ring, 1, ring_len, stdout);
    printf("{\"log_end\":%u}\n", (unsigned)(start_len + ring_len));
    fflush(stdout);
    funlockfile(stdout);
    heap_caps_free(copy);
}

/* ---- boot steps and pipeline stages ----------------------------------------------------- */
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static int s_step = 0, s_steps = 0;
static const char *s_step_what = NULL;
static int64_t s_step_since = 0, s_boot_since = 0;
static bool s_boot_done = false, s_halted = false;
static const char *s_stage = NULL;
static int64_t s_stage_since = 0;
static uint32_t s_frames = 0;
static int64_t s_last_frame_us = 0;

static void close_step(void)
{
    if (s_step_what) ESP_LOGI(TAG, "boot %d/%d: ok (%lld ms)", s_step, s_steps, (long long)((esp_timer_get_time() - s_step_since) / 1000));
}

void status_log_boot_step(int n, int total, const char *what)
{
    close_step();
    int64_t now = esp_timer_get_time();
    portENTER_CRITICAL(&s_mux);
    s_step = n;
    s_steps = total;
    s_step_what = what;
    s_step_since = now;
    portEXIT_CRITICAL(&s_mux);
    ESP_LOGI(TAG, "boot %d/%d: %s ...", n, total, what);
}

void status_log_boot_done(void)
{
    close_step();
    int64_t now = esp_timer_get_time();
    portENTER_CRITICAL(&s_mux);
    s_boot_done = true;
    s_step_what = NULL;
    portEXIT_CRITICAL(&s_mux);
    ESP_LOGI(TAG, "boot complete in %.1f s (%.1f s since power-up)", (double)(now - s_boot_since) * 1e-6, (double)now * 1e-6);
}

void status_log_halt(const char *reason)
{
    portENTER_CRITICAL(&s_mux);
    s_halted = true;
    portEXIT_CRITICAL(&s_mux);
    alerts_set_continuous(SOUND_NONE);
    alerts_set_led(LED_ERROR);
    for (int n = 0;; n = (n + 1) % (APP_HALT_REPEAT_S * 10)) {
        if (n == 0) {
            ESP_LOGE(TAG, "HALTED at boot step %d/%d (%s): %s", s_step, s_steps, s_step_what ? s_step_what : "?", reason);
            ESP_LOGE(TAG, "  LED: two bright flashes every 2 s = halted.  The USB console still works: "
                          "'log' replays everything since power-up, 'reboot' restarts; the button still turns it off");
        }
        void (*poll)(void) = s_halt_poll;
        if (poll) poll();   /* the button: a halted dashcam can still be turned off (and on again: a reboot) */
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}

void status_log_set_halt_poll(void (*poll)(void)) { s_halt_poll = poll; }

void status_log_stage(const char *stage)
{
    int64_t now = esp_timer_get_time();
    portENTER_CRITICAL(&s_mux);
    s_stage = stage;
    s_stage_since = now;
    portEXIT_CRITICAL(&s_mux);
}

void status_log_frame_done(uint32_t frame_index)
{
    int64_t now = esp_timer_get_time();
    portENTER_CRITICAL(&s_mux);
    s_frames = frame_index + 1;
    s_last_frame_us = now;
    s_stage = NULL;
    portEXIT_CRITICAL(&s_mux);
}

/* Reports a boot step or a pipeline stage still running after APP_STALL_REPORT_S, then every
 * APP_STALL_REPORT_S while it lasts: a hang shows up in the log however late the terminal opens. */
static void watch_task(void *arg)
{
    (void)arg;
    const int64_t period = (int64_t)APP_STALL_REPORT_S * 1000000;
    int64_t last_report = 0;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(1000));
        int64_t now = esp_timer_get_time();
        portENTER_CRITICAL(&s_mux);
        bool halted = s_halted, boot_done = s_boot_done;
        int step = s_step, steps = s_steps;
        const char *what = s_step_what, *stage = s_stage;
        int64_t step_since = s_step_since, stage_since = s_stage_since, last_frame = s_last_frame_us;
        uint32_t frames = s_frames;
        portEXIT_CRITICAL(&s_mux);
        if (halted || now - last_report < period) continue;
        if (!boot_done) {
            if (what && now - step_since >= period) {
                ESP_LOGW(TAG, "boot %d/%d (%s) still running after %lld s", step, steps, what, (long long)((now - step_since) / 1000000));
                last_report = now;
            }
            continue;
        }
        if (stage && now - stage_since >= period) {
            if (frames)
                ESP_LOGW(TAG, "pipeline: frame %u still in '%s' after %lld s (the previous frame finished %lld s ago)", (unsigned)frames,
                         stage, (long long)((now - stage_since) / 1000000), (long long)((now - last_frame) / 1000000));
            else
                ESP_LOGW(TAG, "pipeline: the first frame is still in '%s' after %lld s", stage, (long long)((now - stage_since) / 1000000));
            last_report = now;
        }
    }
}

void status_log_init(void)
{
    s_boot_since = esp_timer_get_time();
    s_lock = xSemaphoreCreateRecursiveMutex();
    s_start = heap_caps_malloc(APP_LOG_BOOT_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_ring = heap_caps_malloc(APP_LOG_RING_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (s_lock && s_start && s_ring) s_prev_vprintf = esp_log_set_vprintf(tee_vprintf);
    else ESP_LOGW(TAG, "no memory for the retained log: the 'log' command is unavailable");
    /* stack in PSRAM: the watch task only reads state and logs (USB + the PSRAM rings), never the flash */
    if (xTaskCreatePinnedToCoreWithCaps(watch_task, "watch", 4096, NULL, 1, NULL, APP_PERIPH_CORE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS)
        ESP_LOGW(TAG, "stall watchdog task not started");
}
