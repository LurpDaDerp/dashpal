/* Host build of the dashcam's trip-log writers (firmware/xiao_esp32s3_sense/main/trip_log.c: events.jsonl,
 * summary.json, trip.json, features.csv) over an in-memory stand-in for storage.c, so tests/test_fw_trip_log.py can
 * check the exact records the board writes for an engine event and a trip summary.
 *
 * The stand-in keeps every log's bytes (a log segment's header first, as storage.c writes it) and the last content
 * of every atomically written file, in memory.  storage_log_printf formats into 512 bytes like the firmware's. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "storage.h"

#define HOST_LOGS 4
#define HOST_FILES 4

struct storage_log {
    char name[32];
    char *buf;
    size_t len, cap;
};

static struct storage_log s_logs[HOST_LOGS];
static struct {
    char path[96];
    char *data;
} s_files[HOST_FILES];
static bool s_mounted = true;

static void append(struct storage_log *l, const void *data, size_t n)
{
    if (l->len + n + 1 > l->cap) {
        size_t cap = l->cap ? l->cap : 1024;
        while (l->len + n + 1 > cap) cap *= 2;
        char *b = (char *)realloc(l->buf, cap);
        if (!b) return;
        l->buf = b;
        l->cap = cap;
    }
    memcpy(l->buf + l->len, data, n);
    l->len += n;
    l->buf[l->len] = 0;
}

/* ---- test controls ---- */
void trip_log_host_reset(int mounted)
{
    for (int i = 0; i < HOST_LOGS; ++i) {
        free(s_logs[i].buf);
        memset(&s_logs[i], 0, sizeof s_logs[i]);
    }
    for (int i = 0; i < HOST_FILES; ++i) {
        free(s_files[i].data);
        memset(&s_files[i], 0, sizeof s_files[i]);
    }
    s_mounted = mounted != 0;
}

/* everything written to log "name" ("" when none) */
const char *trip_log_host_log(const char *name)
{
    for (int i = 0; i < HOST_LOGS; ++i)
        if (s_logs[i].name[0] && !strcmp(s_logs[i].name, name)) return s_logs[i].buf ? s_logs[i].buf : "";
    return "";
}

/* the last content written to path (NULL when never written) */
const char *trip_log_host_file(const char *path)
{
    for (int i = 0; i < HOST_FILES; ++i)
        if (s_files[i].path[0] && !strcmp(s_files[i].path, path)) return s_files[i].data;
    return NULL;
}

/* ---- the storage.c functions trip_log.c uses ---- */
bool storage_mounted(void) { return s_mounted; }

const char *storage_trip_dir(void) { return s_mounted ? "/data/dms/trip_0001" : ""; }

storage_log_t *storage_log_open(const char *name)
{
    if (!s_mounted) return NULL;
    for (int i = 0; i < HOST_LOGS; ++i)
        if (!s_logs[i].name[0] || !strcmp(s_logs[i].name, name)) {
            snprintf(s_logs[i].name, sizeof s_logs[i].name, "%s", name);
            return &s_logs[i];
        }
    return NULL;
}

void storage_log_set_limits(storage_log_t *h, float flush_s, uint32_t keep_segments, const char *header)
{
    (void)flush_s;
    (void)keep_segments;
    if (h && header && h->len == 0) append(h, header, strlen(header));   /* the first segment's header */
}

int storage_log_write(storage_log_t *h, const void *data, size_t len)
{
    if (!h) return -1;
    append(h, data, len);
    return 0;
}

int storage_log_printf(storage_log_t *h, const char *fmt, ...)
{
    if (!h) return -1;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    if (n >= (int)sizeof buf) n = (int)sizeof buf - 1;
    return storage_log_write(h, buf, (size_t)n);
}

int storage_write_atomic(const char *path, const void *data, size_t len)
{
    int slot = -1;
    for (int i = 0; i < HOST_FILES && slot < 0; ++i)
        if (!s_files[i].path[0] || !strcmp(s_files[i].path, path)) slot = i;
    if (slot < 0) return -1;
    char *d = (char *)malloc(len + 1);
    if (!d) return -1;
    memcpy(d, data, len);
    d[len] = 0;
    free(s_files[slot].data);
    snprintf(s_files[slot].path, sizeof s_files[slot].path, "%s", path);
    s_files[slot].data = d;
    return 0;
}
