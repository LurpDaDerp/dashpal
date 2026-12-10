/* Host build of the dashcam's USB file / settings console (firmware/xiao_esp32s3_sense/main:
 * console_fs.c, config_edit.c, fs_proto.c, app_settings.c, buzzer_pattern.c) against a directory standing in for
 * the flash file system, driven over stdin / stdout exactly like the board's USB port - so
 * tests/test_fw_console.py can run tools/dms_device.py against the device's own code.
 *
 *   console_host <root> [--noise]      --noise: a fake per-frame JSON line after every reply
 *
 * Host-only extra command: "__load" loads <root>/config.json with the firmware's loader
 * (app_settings_load -> config_walk) and prints what it applied. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>

#include "app_settings.h"
#include "cJSON.h"
#include "config_edit.h"
#include "console_fs.h"
#include "storage.h"

static const char *s_root;
static int s_noise;
static unsigned s_frame;

/* the firmware's storage_load_config, minus the writer task */
int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user)
{
    char path[512];
    snprintf(path, sizeof path, "%s/config.json", s_root);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    static char buf[32 * 1024 + 1];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    cJSON *root = cJSON_ParseWithLength(buf, n);
    if (!root || !cJSON_IsObject(root)) { cJSON_Delete(root); return -1; }
    int count = config_walk(root, num_cb, str_cb, user);
    cJSON_Delete(root);
    return count;
}

static void out(void *user, const char *line)
{
    (void)user;
    printf("%s\n", line);
    if (s_noise) printf("{\"t\":%u.00,\"q\":\"TRACKING\",\"zone\":\"ROAD_CENTRE\",\"note\":\"get pd ls config\"}\nI (123) dms: log line\n", s_frame++);
    fflush(stdout);
}

static int run(void *user, void (*fn)(void *), void *arg) { (void)user; fn(arg); return 0; }

static int check(void *user, const char *key, const cJSON *value, char *canon, size_t cc, char *err, size_t ec)
{
    (void)user;
    return app_settings_check(key, value, canon, cc, err, ec);
}

static int space(void *user, uint64_t *total, uint64_t *used)
{
    (void)user;
    *total = 1507328;   /* the storage partition */
    *used = 0;
    return 0;
}

static int busy(void *user, const char *rel)
{
    (void)user;
    if (*rel == '/') rel++;
    return strncmp(rel, "dms/trip_0009", 13) == 0 && (rel[13] == 0 || rel[13] == '/');   /* "the current trip" */
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: console_host <root> [--noise]\n"); return 2; }
    s_root = argv[1];
    s_noise = argc > 2 && !strcmp(argv[2], "--noise");
    console_env_t env = {s_root, NULL, out, run, check, app_settings_canonical, space, busy, malloc, free};
    static char line[CONSOLE_FS_LINE_MAX];
    printf("{\"ready\":1,\"storage\":1,\"trip\":9}\n");
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
        if (!n) continue;
        if (console_fs_handle(&env, line)) continue;
        if (!strcmp(line, "__load")) {
            app_settings_t s;
            app_settings_defaults(&s);
            int applied = app_settings_load(&s);
            printf("{\"load\":%d,\"ignored\":%d,\"rejected\":%d,\"invalid\":%s,\"driver_side\":%g,\"sensitivity\":%g,\"buffer_highway_s\":%g,"
                   "\"gaze_every_n\":%d,\"clip_fps\":%g,\"serial_frames\":%d,\"buzzer_gpio\":%d,\"buzzer_active_low\":%d,\"buzzer_type\":%d,"
                   "\"ble\":%d,\"ble_ack_ms\":%d,\"ble_idle_drop_s\":%d,\"overheat_c\":%g,\"overheat_clear_c\":%g,"
                   "\"track\":[%d,%g,%g,%g,%g],\"buzzer_volume\":%d}\n",
                   applied, s.keys_ignored, s.keys_rejected, s.invalid ? "true" : "false", s.engine.vehicle.driver_side, s.engine.vehicle.sensitivity,
                   s.engine.distraction.buffer_highway_s, s.device.gaze_every_n, s.device.clip_fps, s.device.serial_frames,
                   s.device.buzzer_gpio, s.device.buzzer_active_low, s.device.buzzer_type, s.device.ble, s.device.ble_ack_ms, s.device.ble_idle_drop_s,
                   s.device.overheat_c, s.device.overheat_clear_c, s.track.motion_min_level, s.track.motion_on_frac,
                   s.track.motion_window_s, s.track.motion_hold_s, s.track.new_trip_idle_s, s.device.buzzer_volume);
        } else if (!strcmp(line, "reboot")) {
            printf("{\"ok\":\"rebooting\"}\n");
        } else {
            printf("{\"error\":\"unknown command\"}\n");
        }
        fflush(stdout);
    }
    return 0;
}
