#include "serial_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alerts.h"
#include "ble_gatt.h"
#include "camcheck.h"
#include "app_config.h"
#include "app_settings.h"
#include "console_fs.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/message_buffer.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "hil.h"   /* HIL replay: "hil ..." / "hilf ..." lines (hil.h) */
#include "status_log.h"
#include "storage.h"
#include "stream.h"

static const char *TAG = "serial";
static int out_init(void);
typedef struct { serial_cmd_t cmd; } cmd_msg_t;
static QueueHandle_t s_cmds = NULL;
static volatile int s_bench_arg = -1;
static volatile int s_replay = 0;

int serial_io_bench_arg(void) { return s_bench_arg; }
int serial_io_replay(void) { return s_replay; }

static const char ENGINE_COMMANDS[] = "\"reset\",\"calib\",\"tag\",\"stats\",\"summary\",\"mute\",\"unmute\",\"beep\",\"sleep\",\"reboot\",\"log\",\"bench [arg]\",\"replay [on|off]\",\"camcheck [frames]\",\"stream [on|preview|off] [full|half]\",\"ble [pair|unpair|on|off|label|keygen confirm|selftest]\"";

/* ---- the file / settings console on the flash file system (console_fs.c) ---- */
static void con_out(void *user, const char *line) { (void)user; printf("%s\n", line); }
static int con_run(void *user, void (*fn)(void *), void *arg) { (void)user; return storage_run_sync(fn, arg, 15000); }
static int con_check(void *user, const char *key, const cJSON *value, char *canon, size_t cc, char *err, size_t ec)
{
    (void)user;
    return app_settings_check(key, value, canon, cc, err, ec);
}
static int con_space(void *user, uint64_t *total, uint64_t *used) { (void)user; return storage_space(total, used); }
static int con_busy(void *user, const char *rel) { (void)user; return storage_is_current_trip(rel); }
static void *con_alloc(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }

static const console_env_t CONSOLE_ENV = {
    .root = APP_DATA_MOUNT_POINT,
    .user = NULL,
    .out = con_out,
    .run = con_run,
    .check = con_check,
    .canon = app_settings_canonical,
    .space = con_space,
    .busy = con_busy,
    .alloc = con_alloc,
    .release = heap_caps_free,
};

static void reader_task(void *arg)
{
    (void)arg;
    char *line = (char *)heap_caps_malloc(CONSOLE_FS_LINE_MAX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!line) { ESP_LOGE(TAG, "no memory for the console"); vTaskDelete(NULL); return; }
    for (;;) {
        if (!fgets(line, CONSOLE_FS_LINE_MAX, stdin)) { vTaskDelay(pdMS_TO_TICKS(20)); continue; }
        size_t n = strlen(line);
        if (n == CONSOLE_FS_LINE_MAX - 1 && line[n - 1] != '\n') {
            /* longer than any command: drain the rest of the line and refuse it */
            int c;
            while ((c = fgetc(stdin)) != EOF && c != '\n') {}
            printf("{\"error\":\"line too long\"}\n");
            continue;
        }
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
        if (!n) continue;
        /* HIL replay (hil.h): before anything else - "hilf" reads its binary payload right here */
        if (hil_console_line(line)) continue;
        if (!strcmp(line, "stream") || !strncmp(line, "stream ", 7)) {
            /* before console_fs_handle (it tokenizes the line in place), and here, not in the
             * pipeline loop: the viewer's keepalive must not wait for a frame */
            stream_command(line[6] ? line + 7 : "");
            continue;
        }
        if (!strcmp(line, "replay") || !strncmp(line, "replay ", 7)) {
            /* here, not in the pipeline loop: a switch the pipeline reads every frame */
            s_replay = strcmp(line, "replay off") != 0;
            printf("{\"ok\":\"replay\",\"on\":%d,\"note\":\"%s\"}\n", s_replay,
                   s_replay ? "the pipeline processes the stored test frame (models partition bench_face.rgb565) instead of the camera image"
                            : "camera image");
            continue;
        }
        if (!strncmp(line, "camcheck", 8)) {
            /* test equipment (camcheck.h): the pipeline checks the next N live frames */
            char *end = NULL;
            int n = line[8] ? (int)strtol(line + 9, &end, 0) : 300;
            int pattern = end && *end ? (int)strtol(end, NULL, 0) : 0;
            camcheck_request(n > 0 ? n : 300, pattern);
            printf("{\"ok\":\"camcheck\",\"frames\":%d}\n", n > 0 ? n : 300);
            continue;
        }
        if (!strcmp(line, "ble") || !strncmp(line, "ble ", 4)) {
            /* the Bluetooth link (ble_gatt.h): here, so it works while the pipeline is halted */
            const char *arg = line[3] ? line + 4 : "";
            if (!*arg) {
                char *js = (char *)heap_caps_malloc(3072, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);   /* the longest status is about 2.2 KB */
                if (js) {
                    ble_gatt_status_json(js, 3072);
                    printf("%s\n", js);
                    heap_caps_free(js);
                } else {
                    printf("{\"error\":\"out of memory\",\"cmd\":\"ble\"}\n");
                }
            } else if (!strcmp(arg, "pair")) {
                const bool up = !strcmp(ble_gatt_state(), "running");
                if (up) {
                    alerts_play_system(SOUND_SYSTEM);   /* the console is the power port: the owner hears it */
                    ble_gatt_open_window();
                }
                printf("{\"ok\":\"ble pair\",\"window_s\":%d,\"state\":\"%s\"}\n", up ? 120 : 0, ble_gatt_state());
            } else if (!strcmp(arg, "unpair")) {
                const bool up = !strcmp(ble_gatt_state(), "running");
                if (up) {
                    alerts_play_system(SOUND_SYSTEM);
                    ble_gatt_unpair_all();
                }
                printf("{\"ok\":\"ble unpair\",\"done\":%d,\"state\":\"%s\"}\n", up ? 1 : 0, ble_gatt_state());
            } else if (!strcmp(arg, "label") || !strcmp(arg, "keygen") || !strcmp(arg, "keygen confirm") || !strcmp(arg, "selftest")) {
                /* the pairing code (only while no phone is paired), its one-time burn, the cryptography check */
                char js[320];
                if (!strcmp(arg, "label")) ble_gatt_label_json(js, sizeof js);
                else if (!strcmp(arg, "selftest")) ble_gatt_selftest_json(js, sizeof js);
                else ble_gatt_keygen_json(!strcmp(arg, "keygen confirm"), js, sizeof js);
                printf("%s\n", js);
                memset(js, 0, sizeof js);
            } else if (!strcmp(arg, "on") || !strcmp(arg, "off")) {
                char set[32];   /* = "set device.ble 1|0": config.json, applied after "reboot" */
                snprintf(set, sizeof set, "set device.ble %d", !strcmp(arg, "on"));
                console_fs_handle(&CONSOLE_ENV, set);
            } else {
                printf("{\"error\":\"usage: ble [pair|unpair|on|off|label|keygen confirm|selftest]\",\"cmd\":\"ble\"}\n");
            }
            continue;
        }
        if (!strcmp(line, "bench") || !strncmp(line, "bench ", 6))   /* its argument, before console_fs_handle tokenizes the line */
            s_bench_arg = line[5] ? (int)strtol(line + 6, NULL, 0) : -1;
        if (console_fs_handle(&CONSOLE_ENV, line)) continue;
        cmd_msg_t m = {CMD_NONE};
        if (!strcmp(line, "reset")) m.cmd = CMD_RESET;
        else if (!strcmp(line, "calib")) m.cmd = CMD_CALIB;
        else if (!strcmp(line, "tag")) m.cmd = CMD_TAG;
        else if (!strcmp(line, "stats")) m.cmd = CMD_STATS;
        else if (!strcmp(line, "mute")) m.cmd = CMD_MUTE;
        else if (!strcmp(line, "unmute")) m.cmd = CMD_UNMUTE;
        else if (!strcmp(line, "sleep")) m.cmd = CMD_SLEEP;
        else if (!strcmp(line, "summary")) m.cmd = CMD_SUMMARY;
        else if (!strcmp(line, "bench")) m.cmd = CMD_BENCH;
        else if (!strcmp(line, "log")) {
            /* here, not in the pipeline loop: replays the boot even while the pipeline is halted */
            status_log_dump();
            continue;
        }
        else if (!strcmp(line, "beep")) {
            /* here, not in the pipeline loop: the wiring check works while the pipeline is halted */
            int gpio = alerts_buzzer_gpio();
            sound_t cont = alerts_continuous();
            if (gpio >= 0 && cont == SOUND_NONE) alerts_play_once(SOUND_TEST);
            const char *drive = alerts_buzzer_drive();
            const bool tones = !strcmp(drive, "tones");
            printf("{\"ok\":\"beep\",\"buzzer_gpio\":%d,\"buzzer_drive\":\"%s\",\"played\":%d,\"note\":\"%s\"}\n", gpio, drive,
                   gpio >= 0 && cont == SOUND_NONE,
                   gpio < 0 ? "no buzzer configured (device.buzzer_gpio)"
                   : cont != SOUND_NONE ? "an alert is sounding: that is the buzzer"
                   : !strcmp(drive, "click") ? "passive buzzer on the active-buzzer firmware: 50 Hz clicks only - flash the passive variant"
                   : tones && alerts_typed() ? "passive tones: boot, looking away, drowsy, eyes closed (4 levels), no face, unsafe behaviour, detection ready, button over ~21 s (also when muted)"
                   : tones ? "passive tones: tier 1, tier 2, tier 3 over ~5 s (also when muted)"
                   : alerts_typed() ? "looking away, drowsy, no face, unsafe behaviour, detection ready over ~13 s (also when muted)"
                   : "tier 1, tier 2, tier 3 over ~5 s (also when muted)");
            continue;
        }
        else if (!strcmp(line, "reboot")) {
            /* here, not in the pipeline loop: it must work while the pipeline is halted or slow */
            printf("{\"ok\":\"rebooting\"}\n");
            storage_flush_all_blocking(3000);
            fflush(stdout);
            vTaskDelay(pdMS_TO_TICKS(200));
            esp_restart();
        }
        else {
            if (strcmp(line, "help") != 0) {
                for (char *p = line; *p; ++p) if (*p == '"' || *p == '\\' || (unsigned char)*p < 32) *p = '?';
                if (n > 60) line[60] = 0;
                printf("{\"error\":\"unknown command\",\"line\":\"%s\",", line);
            } else {
                printf("{");
            }
            printf("\"commands\":[%s,%s]}\n", ENGINE_COMMANDS, console_fs_commands_json());
            continue;
        }
        ESP_LOGI(TAG, "command '%s' received: runs after the current frame", line);
        xQueueSend(s_cmds, &m, 0);
    }
}

void serial_io_print_ready(int storage_ok, int trip)
{
    printf("{\"ready\":1,\"storage\":%d,\"trip\":%d,\"commands\":[%s,%s]}\n", storage_ok, trip, ENGINE_COMMANDS, console_fs_commands_json());
}

int serial_io_init(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 4096;   /* a whole upload chunk ("pd <offset> <4096 base64 characters>") */
    cfg.tx_buffer_size = 4096;
    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGW(TAG, "usb_serial_jtag_driver_install: %s (commands unavailable)", esp_err_to_name(err));
    } else {
        usb_serial_jtag_vfs_use_driver();
    }
    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IOLBF, 512);
    s_cmds = xQueueCreate(4, sizeof(cmd_msg_t));
    if (!s_cmds || xTaskCreatePinnedToCore(reader_task, "console", 8192, NULL, APP_CONSOLE_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) return -1;
    if (out_init() != 0) ESP_LOGW(TAG, "no frame-line writer: the per-frame lines are printed directly");
    return 0;
}

int serial_io_inject(serial_cmd_t cmd)
{
    cmd_msg_t m = {cmd};
    return (s_cmds && xQueueSend(s_cmds, &m, 0) == pdTRUE) ? 0 : -1;
}

serial_cmd_t serial_io_poll(void)
{
    cmd_msg_t m;
    if (s_cmds && xQueueReceive(s_cmds, &m, 0) == pdTRUE) { return m.cmd; }
    return CMD_NONE;
}

static const char *QUALITY[] = {"TRACKING", "HEAD_ONLY", "LOST"};
static const char *MODE[] = {"VALID", "HEAD", "LOOK_BACK", "NONE"};
static const char *CAL[] = {"NONE", "PROVISIONAL", "CALIBRATED", "LOW_CONFIDENCE"};
static const char *LEVEL[] = {"ALERT", "EARLY", "DROWSY", "SEVERE"};

/* ---- the per-frame line: formatted without printf's software-double %f (~5 ms a line on the
 * ESP32-S3) and queued for a writer task, so the back end never waits for the USB port or for the
 * viewer stream's hold on stdout (a full queue drops the line) ---- */
#define FRAME_LINE_MAX 1024
#define OUT_QUEUE_BYTES 3072

typedef struct { char *p, *end; } jbuf_t;

static void j_str(jbuf_t *b, const char *s) { while (*s && b->p < b->end) *b->p++ = *s++; }

static void j_uint(jbuf_t *b, unsigned long long v)
{
    char t[24];
    int n = 0;
    do { t[n++] = (char)('0' + (int)(v % 10)); v /= 10; } while (v);
    while (n && b->p < b->end) *b->p++ = t[--n];
}

static void j_int(jbuf_t *b, long long v)
{
    if (v < 0) { j_str(b, "-"); v = -v; }
    j_uint(b, (unsigned long long)v);
}

/* v with dec (0-3) decimals, rounded half away from zero; null when not finite */
static void j_num(jbuf_t *b, double v, int dec)
{
    static const long long P10[] = {1, 10, 100, 1000};
    if (!isfinite(v) || fabs(v) >= 1e15) { j_str(b, "null"); return; }
    long long q = llround(v * (double)P10[dec]);
    if (q < 0) { j_str(b, "-"); q = -q; }
    j_uint(b, (unsigned long long)(q / P10[dec]));
    if (dec) {
        char t[4];
        long long f = q % P10[dec];
        for (int i = dec - 1; i >= 0; --i) { t[i] = (char)('0' + (int)(f % 10)); f /= 10; }
        t[dec] = 0;
        j_str(b, ".");
        j_str(b, t);
    }
}

static MessageBufferHandle_t s_out = NULL;
static StaticMessageBuffer_t s_out_struct;
static char *s_out_line = NULL;   /* the writer's receive buffer */

static void writer_task(void *arg)
{
    (void)arg;
    for (;;) {
        size_t n = xMessageBufferReceive(s_out, s_out_line, FRAME_LINE_MAX, portMAX_DELAY);
        if (!n) continue;
        flockfile(stdout);   /* one uninterrupted line next to the viewer stream's */
        fflush(stdout);
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
        /* the driver in one call: stdout's VFS hands it one character at a time (~4 ms a line) */
        if (usb_serial_jtag_is_driver_installed()) usb_serial_jtag_write_bytes(s_out_line, n, pdMS_TO_TICKS(100));
        else
#endif
        fwrite(s_out_line, 1, n, stdout);
        funlockfile(stdout);
    }
}

static int out_init(void)
{
    uint8_t *store = heap_caps_malloc(OUT_QUEUE_BYTES + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_out_line = heap_caps_malloc(FRAME_LINE_MAX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!store || !s_out_line) return -1;
    s_out = xMessageBufferCreateStatic(OUT_QUEUE_BYTES, store, &s_out_struct);
    /* stack in PSRAM: the writer only moves queued lines to the USB port, never touches the flash */
    if (!s_out || xTaskCreatePinnedToCoreWithCaps(writer_task, "serial_out", 2560, NULL, APP_SERIAL_OUT_PRIORITY, NULL, APP_PERIPH_CORE,
                                                  MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        s_out = NULL;
        return -1;
    }
    return 0;
}

void serial_io_print_frame(const dms_output_t *o, const dms_config_t *cfg, const serial_frame_extra_t *x)
{
    static char line[FRAME_LINE_MAX];   /* the back end's (one caller) */
    jbuf_t b = {line, line + FRAME_LINE_MAX - 2};
    const char *zone = o->zone < 0 ? "" : (o->zone < cfg->n_zones ? cfg->zones[o->zone].name : "OTHER");
    j_str(&b, "{\"t\":"); j_num(&b, o->t, 2);
    j_str(&b, ",\"q\":\""); j_str(&b, QUALITY[(o->quality >= 0 && o->quality < 3) ? o->quality : 2]);
    j_str(&b, "\",\"mode\":\""); j_str(&b, MODE[o->gaze_mode & 3]);
    j_str(&b, "\",\"fps\":"); j_num(&b, o->fps, 3);
    j_str(&b, ",\"ms\":{\"cap\":"); j_num(&b, x->cap_ms, 0);
    j_str(&b, ",\"det\":"); j_num(&b, x->det_ms, 0);
    j_str(&b, ",\"crop\":"); j_num(&b, x->crop_ms, 1);
    j_str(&b, ",\"face\":"); j_num(&b, x->face_ms, 1);
    j_str(&b, ",\"eye\":"); j_num(&b, x->eye_ms, 1);
    j_str(&b, ",\"gaze\":"); j_num(&b, x->gaze_ms, 1);
    j_str(&b, ",\"core\":"); j_num(&b, x->core_ms, 1);
    j_str(&b, "},\"gaze_ran\":"); j_int(&b, x->gaze_ran);
    j_str(&b, ",\"gaze\":["); j_num(&b, o->gaze_yaw, 1); j_str(&b, ","); j_num(&b, o->gaze_pitch, 1);
    j_str(&b, "],\"head\":["); j_num(&b, o->head_yaw, 1); j_str(&b, ","); j_num(&b, o->head_pitch, 1); j_str(&b, ","); j_num(&b, o->head_roll, 1);
    j_str(&b, "],\"rel\":["); j_num(&b, o->rel_yaw, 1); j_str(&b, ","); j_num(&b, o->rel_pitch, 1);
    j_str(&b, "],\"zone\":\""); j_str(&b, zone);
    j_str(&b, "\",\"cal\":\""); j_str(&b, CAL[o->calib_status & 3]);
    j_str(&b, "\",\"centre\":["); j_num(&b, o->centre_yaw, 1); j_str(&b, ","); j_num(&b, o->centre_pitch, 1);
    j_str(&b, "],\"r\":"); j_num(&b, o->radius, 1);
    j_str(&b, ",\"cal_progress\":"); j_num(&b, o->calib_progress, 2);
    j_str(&b, ",\"warmup\":"); j_int(&b, o->warmup);
    j_str(&b, ",\"buf\":["); j_num(&b, o->buffer_s, 2); j_str(&b, ","); j_num(&b, o->buffer_max_s, 2);
    j_str(&b, "],\"glance\":"); j_num(&b, o->glance_s, 1);
    j_str(&b, ",\"vats\":"); j_num(&b, o->vats_s, 1);
    j_str(&b, ",\"open\":"); j_num(&b, o->openness, 2);
    j_str(&b, ",\"closed\":"); j_int(&b, o->eyes_closed);
    j_str(&b, ",\"closure\":"); j_num(&b, o->closure_s, 1);
    j_str(&b, ",\"perclos\":"); j_num(&b, o->perclos, 3);
    j_str(&b, ",\"fatigue\":["); j_num(&b, o->fatigue_score, 0); j_str(&b, ",\""); j_str(&b, LEVEL[o->fatigue_level & 3]);
    j_str(&b, "\","); j_int(&b, o->fatigue_active);
    j_str(&b, "],\"speed\":["); j_num(&b, o->speed_kmh, 1); j_str(&b, ","); j_int(&b, o->speed_known);
    j_str(&b, "],\"sensor_mode\":\"camera_only\",\"sound\":\""); j_str(&b, DMS_SOUND_NAMES[(unsigned)o->sound < (unsigned)DMS_SOUND_COUNT ? o->sound : 0]);
    j_str(&b, "\",\"crit\":"); j_int(&b, o->critical_level);
    j_str(&b, ",\"temp\":"); j_num(&b, x->temp_c, 1);
    j_str(&b, "}");
    *b.p++ = '\n';
    const size_t n = (size_t)(b.p - line);
    if (s_out) {
        xMessageBufferSend(s_out, line, n, 0);   /* full (the port is not being read): dropped */
    } else {
        fwrite(line, 1, n, stdout);
        fflush(stdout);
    }
}

void serial_io_print_event(const dms_event_t *e)
{
    const char *name = (e->type >= 0 && e->type < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[e->type] : "?";
    const char *msg = (e->type >= 0 && e->type < DMS_EVENT_COUNT) ? DMS_EVENT_MESSAGE[e->type] : "";
    printf("{\"event\":\"%s\",\"t\":%.2f,\"t_start\":%.2f,\"value\":%.3g,\"detail\":\"%s\",\"tier\":%d,\"audible\":%d,\"clip\":%d,\"msg\":\"%s\"}\n",
           name, e->t, e->t_start, isfinite(e->value) ? e->value : 0.0, e->detail, e->tier, e->audible, e->clip, msg);
}

void serial_io_print_summary(const dms_summary_t *s)
{
    printf("{\"summary\":{\"trip_s\":%.0f,\"drive_s\":%.0f,\"attention_score\":%.1f,\"longest_glance_s\":%.1f,\"glances_over_2s\":%d,\"events\":{",
           s->trip_s, s->drive_s, s->attention_score, s->longest_glance_s, s->glances_over_2s);
    int first = 1;
    for (int i = 0; i < DMS_EVENT_COUNT; ++i) {
        if (!s->counts[i]) continue;
        printf("%s\"%s\":[%d,%d]", first ? "" : ",", DMS_EVENT_NAMES[i], s->counts[i], s->audible[i]);
        first = 0;
    }
    printf("}}}\n");
}
