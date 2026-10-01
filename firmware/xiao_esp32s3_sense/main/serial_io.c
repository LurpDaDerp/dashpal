#include "serial_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alerts.h"
#include "app_config.h"
#include "app_settings.h"
#include "console_fs.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "status_log.h"
#include "storage.h"
#include "stream.h"

static const char *TAG = "serial";
typedef struct { serial_cmd_t cmd; } cmd_msg_t;
static QueueHandle_t s_cmds = NULL;

static const char ENGINE_COMMANDS[] = "\"reset\",\"calib\",\"tag\",\"stats\",\"summary\",\"mute\",\"unmute\",\"beep\",\"sleep\",\"reboot\",\"log\",\"stream [on|preview|off] [full|half]\"";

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
        if (!strcmp(line, "stream") || !strncmp(line, "stream ", 7)) {
            /* before console_fs_handle (it tokenizes the line in place), and here, not in the
             * pipeline loop: the viewer's keepalive must not wait for a frame */
            stream_command(line[6] ? line + 7 : "");
            continue;
        }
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
            printf("{\"ok\":\"beep\",\"buzzer_gpio\":%d,\"played\":%d,\"note\":\"%s\"}\n", gpio,
                   gpio >= 0 && cont == SOUND_NONE,
                   gpio < 0 ? "no buzzer configured (device.buzzer_gpio)"
                   : cont != SOUND_NONE ? "an alert is sounding: that is the buzzer"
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
    return 0;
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
static const char *SOUND[] = {"none", "chime", "warning", "critical"};

/* JSON number or null */
static void num(char *buf, size_t cap, double v, const char *fmt)
{
    if (isfinite(v)) snprintf(buf, cap, fmt, v);
    else snprintf(buf, cap, "null");
}

void serial_io_print_frame(const dms_output_t *o, const dms_config_t *cfg, const serial_frame_extra_t *x)
{
    char gy[16], gp[16], hy[16], hp[16], hr[16], ry[16], rp[16], cy[16], cp[16], op[16], pc[16], spd[16], tc[16];
    num(gy, sizeof gy, o->gaze_yaw, "%.1f"); num(gp, sizeof gp, o->gaze_pitch, "%.1f");
    num(hy, sizeof hy, o->head_yaw, "%.1f"); num(hp, sizeof hp, o->head_pitch, "%.1f"); num(hr, sizeof hr, o->head_roll, "%.1f");
    num(ry, sizeof ry, o->rel_yaw, "%.1f"); num(rp, sizeof rp, o->rel_pitch, "%.1f");
    num(cy, sizeof cy, o->centre_yaw, "%.1f"); num(cp, sizeof cp, o->centre_pitch, "%.1f");
    num(op, sizeof op, o->openness, "%.2f"); num(pc, sizeof pc, o->perclos, "%.3f");
    num(spd, sizeof spd, o->speed_kmh, "%.1f"); num(tc, sizeof tc, x->temp_c, "%.1f");
    const char *zone = o->zone < 0 ? "" : (o->zone < cfg->n_zones ? cfg->zones[o->zone].name : "OTHER");
    printf("{\"t\":%.2f,\"q\":\"%s\",\"mode\":\"%s\",\"fps\":%.3f,"
           "\"ms\":{\"cap\":%.0f,\"det\":%.0f,\"crop\":%.0f,\"mesh\":%.0f,\"gaze\":%.0f,\"core\":%.1f},\"gaze_ran\":%d,"
           "\"gaze\":[%s,%s],\"head\":[%s,%s,%s],\"rel\":[%s,%s],\"zone\":\"%s\","
           "\"cal\":\"%s\",\"centre\":[%s,%s],\"r\":%.1f,\"cal_progress\":%.2f,\"warmup\":%d,"
           "\"buf\":[%.2f,%.2f],\"glance\":%.1f,\"vats\":%.1f,\"open\":%s,\"closed\":%d,\"closure\":%.1f,\"perclos\":%s,"
           "\"fatigue\":[%.0f,\"%s\",%d],\"speed\":[%s,%d],\"sensor_mode\":\"camera_only\","
           "\"sound\":\"%s\",\"crit\":%d,\"temp\":%s}\n",
           o->t, QUALITY[(o->quality >= 0 && o->quality < 3) ? o->quality : 2], MODE[o->gaze_mode & 3], o->fps,
           x->cap_ms, x->det_ms, x->crop_ms, x->mesh_ms, x->gaze_ms, x->core_ms, x->gaze_ran,
           gy, gp, hy, hp, hr, ry, rp, zone,
           CAL[o->calib_status & 3], cy, cp, o->radius, o->calib_progress, o->warmup,
           o->buffer_s, o->buffer_max_s, o->glance_s, o->vats_s, op, o->eyes_closed, o->closure_s, pc,
           o->fatigue_score, LEVEL[o->fatigue_level & 3], o->fatigue_active, spd, o->speed_known,
           SOUND[o->sound & 3], o->critical_level, tc);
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
