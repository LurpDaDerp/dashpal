/* Trip logs (see trip_log.h).  Everything goes through storage.c's PSRAM rings: nothing here
 * touches the flash or blocks the pipeline. */
#include "trip_log.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "storage.h"

static storage_log_t *s_features, *s_events;
static double s_rate_hz = 10.0, s_last_feature_t = -1e18;
static int s_log_features = 1;
#define FEATURE_SEGMENTS 4

/* the CSV header: dms/features.py FIELDS (replay_csv.py matches columns by name) */
static const char *const FIELDS[] = {
    "t", "face", "det_score", "in_frame", "gaze_yaw", "gaze_pitch", "gaze_age", "head_yaw", "head_pitch", "head_roll",
    "ear_r", "ear_l", "eye_w_r", "eye_w_l", "vis_r", "vis_l", "mar", "mouth_w", "iod", "box_x", "box_y",
    "brightness", "sharpness", "sig0", "sig1", "sig2", "sig3", "sig4", "sig5", "sig6", "sig7", "sig8", "sig9",
    "speed_kmh", "yaw_rate_dps", "local_min", "lower_lid_r", "lower_lid_l", "closed_p_r", "closed_p_l",
    "phone_handheld", "phone_live", "scene_luma", "iris_x", "iris_y", "aim_place", "aim_limit",
};

void trip_log_open(int log_features, double feature_rate_hz, const char *boot_json)
{
    s_log_features = log_features;
    s_rate_hz = feature_rate_hz > 0 ? feature_rate_hz : 5.0;
    s_events = storage_log_open("events.jsonl");
    storage_log_set_limits(s_events, 1.0f, 0, NULL);   /* rare and precious: on the flash within a second, never dropped */
    if (log_features) {
        s_features = storage_log_open("features.csv");
        char line[512];
        size_t n = 0;
        for (size_t i = 0; i < sizeof FIELDS / sizeof FIELDS[0]; ++i)
            n += (size_t)snprintf(line + n, sizeof line - n, "%s%s", i ? "," : "", FIELDS[i]);
        snprintf(line + n, sizeof line - n, "\n");
        /* a ring of FEATURE_SEGMENTS x 64 KB per trip (the newest ~1-2 h at today's frame rate), each
         * segment a complete CSV (features.csv, features.csv.1, ...: replay_csv.py takes them all) */
        storage_log_set_limits(s_features, 0.0f, FEATURE_SEGMENTS, line);
    }
    if (boot_json && storage_mounted()) {
        char path[96];
        snprintf(path, sizeof path, "%s/trip.json", storage_trip_dir());
        storage_write_atomic(path, boot_json, strlen(boot_json));
    }
}

void trip_log_frame(const dms_input_t *in)
{
    if (!s_features || in->t - s_last_feature_t < 1.0 / s_rate_hz) return;
    s_last_feature_t = in->t;
    char line[768];
    int n = snprintf(line, sizeof line, "%.4f,%d,%.4g,%.4g,%.6g,%.6g,%.4g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.4g,%.6g,%.6g,%.6g,%.6g,%.6g,%.5g,%.5g",
                     in->t, in->face, in->det_score, in->in_frame, in->gaze_yaw, in->gaze_pitch, in->gaze_age, in->head_yaw,
                     in->head_pitch, in->head_roll, in->ear_r, in->ear_l, in->eye_w_r, in->eye_w_l, in->vis_r, in->vis_l, in->mar,
                     in->mouth_w, in->iod, in->box_x, in->box_y, in->brightness, in->sharpness);
    for (int k = 0; k < DMS_SIGNATURE_LEN && n < (int)sizeof line; ++k) n += snprintf(line + n, sizeof line - (size_t)n, ",%.6g", in->sig[k]);
    if (n < (int)sizeof line)
        n += snprintf(line + n, sizeof line - (size_t)n, ",%.4g,%.4g,%.5g,%.6g,%.6g,%.6g,%.6g,%.3g,%.3g,%.4g,%.5g,%.5g,%.4g,%.1g\n",
                      in->speed_kmh, in->yaw_rate_dps, in->local_min, in->lower_lid_r, in->lower_lid_l, in->closed_p_r, in->closed_p_l,
                      in->phone_handheld, in->phone_live, in->scene_luma, in->iris_x, in->iris_y, in->aim_place, in->aim_limit);
    if (n > 0 && n < (int)sizeof line) storage_log_write(s_features, line, (size_t)n);
}

static void json_string(char *dst, size_t cap, const char *src)
{
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; ++i) {
        char c = src[i];
        if (c == '"' || c == '\\') dst[j++] = '\\';
        dst[j++] = (c >= 32) ? c : ' ';
    }
    dst[j] = 0;
}

void trip_log_event(const dms_event_t *e, double wall_unix)
{
    if (!s_events) return;
    char detail[48];
    json_string(detail, sizeof detail, e->detail);
    storage_log_printf(s_events, "{\"type\":\"%s\",\"t\":%.3f,\"t_start\":%.3f,\"value\":%.4g,\"detail\":\"%s\",\"tier\":%d,\"audible\":%s%s,\"unix\":%.0f}\n",
                       (e->type >= 0 && e->type < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[e->type] : "?", e->t, e->t_start,
                       isfinite(e->value) ? e->value : 0.0, detail, e->tier, e->audible ? "true" : "false",
                       e->clip ? ",\"clip\":true" : "", wall_unix > 0 ? wall_unix : -1.0);
}

void trip_log_summary(const dms_summary_t *s, const dms_config_t *cfg)
{
    if (!storage_mounted()) return;
    size_t cap = 8192;
    char *buf = (char *)heap_caps_malloc(cap, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) return;
    size_t n = 0;
#define PUT(...) do { if (n < cap) n += (size_t)snprintf(buf + n, cap - n, __VA_ARGS__); } while (0)
    PUT("{\n \"trip_s\": %.1f,\n \"drive_s\": %.1f,\n \"calibrated_after_s\": ", s->trip_s, s->drive_s);
    if (isfinite(s->calibrated_after_s)) PUT("%.1f", s->calibrated_after_s); else PUT("null");
    PUT(",\n \"attention_score\": %.1f,\n \"longest_glance_s\": %.2f,\n \"longest_glance_zone\": \"%s\",\n \"glances_over_2s\": %d,\n",
        s->attention_score, s->longest_glance_s,
        s->longest_glance_zone >= 0 && s->longest_glance_zone < cfg->n_zones ? cfg->zones[s->longest_glance_zone].name
                                                                            : (s->longest_glance_zone == cfg->n_zones ? "OTHER" : ""),
        s->glances_over_2s);
    PUT(" \"eyes_off_road_share\": %.4f,\n \"non_driving_share\": %.4f,\n \"mirror_checks_per_min\": %.3f,\n",
        isfinite(s->eyes_off_road_share) ? s->eyes_off_road_share : -1.0, isfinite(s->non_driving_share) ? s->non_driving_share : -1.0,
        isfinite(s->mirror_checks_per_min) ? s->mirror_checks_per_min : -1.0);
    const char *keys[3] = {"events", "audible", "nuisance_tags"};
    const int *arrays[3] = {s->counts, s->audible, s->tags};
    for (int a = 0; a < 3; ++a) {
        PUT(" \"%s\": {", keys[a]);
        int first = 1;
        for (int i = 0; i < DMS_EVENT_COUNT; ++i) {
            if (!arrays[a][i]) continue;
            PUT("%s\"%s\": %d", first ? "" : ", ", DMS_EVENT_NAMES[i], arrays[a][i]);
            first = 0;
        }
        PUT("},\n");
    }
    PUT(" \"zone_seconds\": {");
    for (int i = 0; i <= cfg->n_zones; ++i)
        PUT("%s\"%s\": %.1f", i ? ", " : "", i < cfg->n_zones ? cfg->zones[i].name : "OTHER", s->zone_s[i]);
    PUT("}\n}\n");
#undef PUT
    char path[96];
    snprintf(path, sizeof path, "%s/summary.json", storage_trip_dir());
    if (n < cap) storage_write_atomic(path, buf, n);
    heap_caps_free(buf);
}
