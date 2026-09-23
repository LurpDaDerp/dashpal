#include "serial_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "app_config.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

static const char *TAG = "serial";
typedef struct { serial_cmd_t cmd; float value; } cmd_msg_t;
static QueueHandle_t s_cmds = NULL;

static void reader_task(void *arg)
{
    (void)arg;
    char line[64];
    for (;;) {
        if (!fgets(line, sizeof(line), stdin)) { vTaskDelay(pdMS_TO_TICKS(20)); continue; }
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
        if (!n) continue;
        cmd_msg_t m = {CMD_NONE, 0.0f};
        if (!strcmp(line, "reset")) m.cmd = CMD_RESET;
        else if (!strcmp(line, "calib")) m.cmd = CMD_CALIB;
        else if (!strcmp(line, "ack")) m.cmd = CMD_ACK;
        else if (!strcmp(line, "stats")) m.cmd = CMD_STATS;
        else if (!strncmp(line, "speed", 5)) { m.cmd = CMD_SPEED; m.value = (n > 5) ? strtof(line + 5, NULL) : -1.0f; }
        else { printf("{\"error\":\"unknown command\",\"line\":\"%s\",\"commands\":[\"reset\",\"calib\",\"ack\",\"stats\",\"speed <kmh|-1>\"]}\n", line); continue; }
        xQueueSend(s_cmds, &m, 0);
    }
}

int serial_io_init(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 256;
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
    if (!s_cmds || xTaskCreatePinnedToCore(reader_task, "serial_rx", 3072, NULL, 3, NULL, 0) != pdPASS) return -1;
    return 0;
}

serial_cmd_t serial_io_poll(float *value)
{
    cmd_msg_t m;
    if (s_cmds && xQueueReceive(s_cmds, &m, 0) == pdTRUE) { *value = m.value; return m.cmd; }
    return CMD_NONE;
}

static const char *conf_name(dms_confidence_t c)
{
    switch (c) { case DMS_CONF_PROVISIONAL: return "PROVISIONAL"; case DMS_CONF_CONFIRMED: return "CONFIRMED"; case DMS_CONF_STALE: return "STALE"; default: return "NONE"; }
}

static const char *level_name(dms_drowsy_level_t l)
{
    switch (l) { case DMS_LEVEL_DROWSY: return "DROWSY"; case DMS_LEVEL_SEVERE: return "SEVERE"; default: return "ALERT"; }
}

void serial_io_print_event(const dms_event_t *e)
{
    const char *name = ((int)e->type >= 0 && (int)e->type < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[e->type] : "?";
    printf("{\"event\":\"%s\",\"t\":%.3f,\"t_start\":%.3f,\"value\":%.3f,\"detail\":\"%s\",\"audible\":%d,\"msg\":\"%s\"}\n",
           name, e->t, e->t_start, e->value, e->detail, e->audible,
           ((int)e->type >= 0 && (int)e->type < DMS_EVENT_COUNT) ? DMS_EVENT_MESSAGE[e->type] : "");
}

static const char *glance_class_name(int c)
{
    switch (c) { case 0: return "forward"; case 1: return "driving_task"; case 2: return "lateral"; case 3: return "cabin"; default: return "none"; }
}

void serial_io_print_frame(const dms_output_t *out, const pipeline_result_t *pipe, float gaze_ms, float rules_ms, int gaze_ran)
{
    /* zone_name also covers OTHER and the head-pitch override zones LOOK_DOWN / LOOK_UP; "-" unknown */
    const char *zone = (out->zone_kind >= 0 && out->zone_name) ? out->zone_name : "-";
    char hpd[16];   /* head pitch deviation: JSON null while unknown (NaN is not JSON) */
    if (isfinite(out->head_pitch_dev)) snprintf(hpd, sizeof hpd, "%.1f", out->head_pitch_dev);
    else strcpy(hpd, "null");
    printf("{\"t\":%.3f,\"face\":%d,\"usable\":%d,\"tracked\":%d,\"presence\":%.2f,"
           "\"ms\":{\"cap\":%.1f,\"det\":%.1f,\"crop\":%.1f,\"mesh\":%.1f,\"gaze\":%.1f,\"rules\":%.1f},\"gaze_ran\":%d,"
           "\"gaze\":[%.1f,%.1f],\"head\":[%.1f,%.1f,%.1f],\"ref\":[%.1f,%.1f],\"conf\":\"%s\",\"ref_s\":%.0f,\"conc\":%.2f,"
           "\"zone\":\"%s\",\"rel\":[%.1f,%.1f],\"glance_s\":%.1f,\"buf\":%.2f,\"offroad30\":%.1f,"
           "\"class\":\"%s\",\"exposure\":%.1f,\"glances60\":%d,\"road60\":%.2f,\"hpd\":%s,\"eyes\":%d,"
           "\"open\":%.2f,\"perclos\":%.3f,\"perclos180\":%.3f,\"blink_pm\":%.1f,\"yawns\":%d,\"score\":%.0f,\"level\":\"%s\",\"voiced\":%s%s%s}\n",
           out->t, out->face_present, out->gaze_usable, pipe->tracked, pipe->presence,
           pipe->times.capture_ms, pipe->times.detect_ms, pipe->times.crop_ms, pipe->times.mesh_ms, gaze_ms, rules_ms, gaze_ran,
           out->gaze_yaw, out->gaze_pitch, out->head_yaw, out->head_pitch, out->head_roll, out->ref_yaw, out->ref_pitch,
           conf_name(out->confidence), out->ref_seconds, out->ref_concentration, zone, out->rel_left, out->rel_up, out->glance_s,
           out->attention_buffer_s, out->offroad_30s,
           glance_class_name(out->glance_class), out->exposure_60s, out->offroad_glances_60s, out->road_share_60s, hpd, out->eyes_readable,
           out->openness, out->perclos, out->perclos_long, out->blink_rate_per_min, out->yawns_10min,
           out->drowsiness_score, level_name(out->drowsy_level),
           out->voiced >= 0 ? "\"" : "null", out->voiced >= 0 && out->voiced < DMS_EVENT_COUNT ? DMS_EVENT_NAMES[out->voiced] : "",
           out->voiced >= 0 ? "\"" : "");
}

void serial_io_print_stats(void)
{
    printf("{\"stats\":{\"free_internal\":%u,\"free_psram\":%u,\"min_free_internal\":%u,\"largest_internal\":%u}}\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
}
