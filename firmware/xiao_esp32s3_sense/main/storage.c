/* On-board flash storage (see storage.h): LittleFS on the "storage" partition with one writer task.
 * Power can vanish at any instant (the 12 V socket, engine cranking); LittleFS is copy-on-write, so
 * a cut never corrupts the file system - an interrupted append loses only the bytes since the last
 * sync.  Logs are append-only, synced at least every flush_interval_s (10 s; the event log every
 * 1 s), split into bounded segments, and small files are replaced by write-tmp / sync / rename.
 *
 * Producers (any task, typically the pipeline on core 1) only copy into per-log PSRAM rings under
 * a short mutex; the writer task on core 0 drains them.  Every file access after the mount goes
 * through that task (jobs), so the file system is single-threaded and the pipeline never waits on
 * the flash.  The 1.44 MB are managed: when free space falls under min_free_bytes the oldest
 * optional data goes first - older trips' feature logs, then their clips, then whole older trips,
 * then the current trip's oldest clips; config.json is never deleted.  No driver calibration is
 * stored: every drive calibrates afresh (driver profiles of firmware <= 2.1 are removed at boot). */
#include "storage.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "app_config.h"
#include "cJSON.h"
#include "config_edit.h"
#include "esp_attr.h"
#include "retention.h"
#include "esp_heap_caps.h"
#include "esp_littlefs.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "storage";

#define MAX_LOGS 8
#define MAX_HOOKS 4
#define JOB_QUEUE_LEN 16
#define WRITER_STACK 6144
#define PATH_MAX_LEN 128
/* The free-space walk (esp_littlefs_info -> lfs_fs_size traverses every block of the file system)
 * reads ~2 MB on a full flash.  As SPI reads with the cache off it took 3.5-6.3 s with ~150 trips and
 * cost a 10-s window ~3-4 fps (firmware 3.2); LittleFS now reads through the partition's memory
 * mapping (CONFIG_LITTLEFS_MMAP_PARTITION), which stops neither core, but the walk is still core 0's
 * time.  So the writer
 * makes room for the trip's bounded feature ring once at boot (TRIP_RESERVE_BYTES above
 * min_free_bytes), and afterwards walks at most every SPACE_CHECK_US, only when the bytes written
 * since the last walk (minus the log segments the bounded rings deleted) come within
 * SPACE_WALK_MARGIN of the space left above min_free_bytes, or SPACE_WALK_MAX_US has passed. */
#define SPACE_CHECK_US (60LL * 1000000)
#define SPACE_WALK_MAX_US (15LL * 60 * 1000000)
#define SPACE_WALK_MARGIN (48 * 1024)
#define TRIP_RESERVE_BYTES (5u * 64u * 1024u)   /* trip_log.c's feature ring: 4 x 64 KB segments + the one being written */
#define CONFIG_MAX_BYTES (32 * 1024)
#define HEADER_MAX 512

struct storage_log {
    char name[32];
    uint8_t *ring;               /* PSRAM, power-of-two size */
    uint32_t cap;
    uint32_t head, tail;         /* free-running byte counters (head - tail = pending) */
    SemaphoreHandle_t lock;
    int fd;                      /* -1 = not open */
    uint32_t seg;                /* 0 = "name", k = "name.k" */
    uint32_t file_bytes;
    int64_t last_flush_us;
    int64_t flush_us;            /* this log's flush interval */
    uint32_t keep_segments;      /* 0 = keep all; else a bounded ring (paused on low space) */
    char *header;                /* written at the start of every segment (PSRAM copy) */
    bool used;
};

typedef struct { storage_job_fn fn; void *arg; } job_t;

static storage_config_t s_cfg;
static volatile bool s_mounted = false;
static volatile bool s_low_space = false;
static char s_trip_dir[48] = "";
static char s_trip_rel[24] = "";           /* "dms/trip_0007" */
static int s_trip_index = -1;
static struct storage_log s_logs[MAX_LOGS];
static SemaphoreHandle_t s_reg_lock = NULL;
static QueueHandle_t s_jobs = NULL;
static TaskHandle_t s_writer = NULL;
static void (*s_hooks[MAX_HOOKS])(void);
static volatile uint32_t s_dropped = 0, s_write_errors = 0, s_files_deleted = 0;
static uint64_t s_total = 0, s_free = 0;
static int64_t s_next_space_check_us = 0;
/* PSRAM: internal RAM is so tight that 16 bytes of .bss moved the egaze arena out of it (boot step 7) */
EXT_RAM_BSS_ATTR static int64_t s_next_space_walk_us;
EXT_RAM_BSS_ATTR static volatile int64_t s_net_written;   /* bytes written minus ring segments deleted, since the last walk (writer task) */

/* synchronous jobs: one at a time; a generation number lets a timed-out job be cancelled safely */
static SemaphoreHandle_t s_sync_mutex = NULL, s_sync_done = NULL;
static portMUX_TYPE s_sync_mux = portMUX_INITIALIZER_UNLOCKED;
static struct { storage_job_fn fn; void *arg; uint32_t gen; int state; } s_sync;   /* state 0 queued, 1 running, 2 done, 3 cancelled */

void storage_default_config(storage_config_t *c)
{
    c->flush_interval_s = 10.0f;
    c->flush_bytes = 8 * 1024;
    c->log_ring_bytes = 16 * 1024;
    c->rotate_bytes = 64u * 1024;
    c->min_free_bytes = 192u * 1024;
}

bool storage_mounted(void) { return s_mounted; }
const char *storage_root(void) { return APP_DATA_MOUNT_POINT; }
const char *storage_trip_dir(void) { return s_trip_dir; }
int storage_trip_index(void) { return s_trip_index; }
bool storage_low_space(void) { return s_low_space; }
bool storage_in_writer_task(void) { return s_writer && xTaskGetCurrentTaskHandle() == s_writer; }

void storage_get_stats(storage_stats_t *o)
{
    memset(o, 0, sizeof(*o));
    o->mounted = s_mounted;
    o->trip_index = s_trip_index;
    o->total_bytes = s_total;
    o->free_bytes = s_free;
    o->dropped_bytes = s_dropped;
    o->write_errors = s_write_errors;
    o->files_deleted = s_files_deleted;
    o->low_space = s_low_space;
}

int storage_space(uint64_t *total, uint64_t *used)
{
    size_t t = 0, u = 0;
    if (!s_mounted || esp_littlefs_info(APP_DATA_PARTITION, &t, &u) != ESP_OK) return -1;
    *total = t;
    *used = u;
    return 0;
}

int storage_is_current_trip(const char *rel)
{
    if (*rel == '/') rel++;
    size_t n = strlen(s_trip_rel);
    return n && strncmp(rel, s_trip_rel, n) == 0 && (rel[n] == 0 || rel[n] == '/');
}

static void resolve_path(const char *in, char *out, size_t cap)
{
    if (in[0] == '/') snprintf(out, cap, "%s", in);
    else snprintf(out, cap, "%s/%s", APP_DATA_MOUNT_POINT, in);
}

/* mkdir -p of the directories above `path` (below the mount point) */
static void make_parents(const char *path)
{
    char tmp[PATH_MAX_LEN];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + strlen(APP_DATA_MOUNT_POINT) + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0775);
        *p = '/';
    }
}

/* write all, retrying short writes; 0 on success */
static int write_all(int fd, const uint8_t *p, size_t n)
{
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        s_net_written += w;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

/* ---- trips and free space ------------------------------------------------------------------ */

static void update_space(void)
{
    uint64_t total = 0, used = 0;
    if (storage_space(&total, &used) == 0) {
        s_total = total;
        s_free = total > used ? total - used : 0;
    }
}

/* one step of the retention policy (retention.c); 1 when something was deleted */
static int delete_oldest(void)
{
    char what[80];
    if (!retention_delete_oldest(APP_DATA_MOUNT_POINT, s_trip_index, what, sizeof what)) return 0;
    s_files_deleted++;
    ESP_LOGI(TAG, "low flash space: deleted %s", what);
    return 1;
}

static void manage_space(void)
{
    s_net_written = 0;
    s_next_space_walk_us = esp_timer_get_time() + SPACE_WALK_MAX_US;
    update_space();
    for (int guard = 0; guard < 64 && s_free < s_cfg.min_free_bytes && delete_oldest(); ++guard) update_space();
    bool low = s_free < s_cfg.min_free_bytes / 2;
    if (low && !s_low_space) ESP_LOGE(TAG, "flash nearly full (%llu KB free, nothing left to delete): feature log and clips paused", (unsigned long long)(s_free >> 10));
    if (!low && s_low_space) ESP_LOGI(TAG, "free space recovered (%llu KB)", (unsigned long long)(s_free >> 10));
    s_low_space = low;
}

static void reserve_job(void *arg)
{
    (void)arg;
    if (storage_make_room(TRIP_RESERVE_BYTES) != 0)
        ESP_LOGW(TAG, "flash: %llu KB free, less than this trip's feature log may use (%u KB above the %u KB floor)",
                 (unsigned long long)(s_free >> 10), (unsigned)(TRIP_RESERVE_BYTES >> 10), (unsigned)(s_cfg.min_free_bytes >> 10));
    s_next_space_walk_us = esp_timer_get_time() + SPACE_WALK_MAX_US;
}

void storage_reserve_trip_space(void)
{
    if (s_mounted) storage_submit(reserve_job, NULL);
}

int storage_make_room(uint32_t bytes)
{
    if (!s_mounted) return -1;
    s_net_written = 0;
    update_space();
    for (int guard = 0; guard < 64 && s_free < bytes + s_cfg.min_free_bytes && delete_oldest(); ++guard) update_space();
    return s_free >= bytes + s_cfg.min_free_bytes ? 0 : -1;
}

/* firmware <= 2.1 kept driver profiles (dms/profile_N.bin); every drive now calibrates afresh */
static void remove_stale_profiles(void)
{
    DIR *d = opendir(APP_DATA_MOUNT_POINT "/dms");
    if (!d) return;
    struct dirent *e;
    char path[PATH_MAX_LEN];
    int n = 0;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, "profile_", 8) != 0) continue;
        if (snprintf(path, sizeof path, APP_DATA_MOUNT_POINT "/dms/%s", e->d_name) >= (int)sizeof path) continue;
        if (unlink(path) == 0) n++;
    }
    closedir(d);
    if (n) ESP_LOGI(TAG, "removed %d stored driver profile(s) of an older firmware", n);
}

static int create_trip_dir(void)
{
    mkdir(APP_DATA_MOUNT_POINT "/dms", 0775);
    int trips[RETENTION_MAX_TRIPS];
    int n = retention_list_trips(APP_DATA_MOUNT_POINT, trips, RETENTION_MAX_TRIPS);
    int max_n = n ? trips[n - 1] : 0;
    for (int attempt = 1; attempt <= 16; attempt++) {
        int t = max_n + attempt;
        snprintf(s_trip_dir, sizeof(s_trip_dir), APP_DATA_MOUNT_POINT "/dms/trip_%04d", t);
        if (mkdir(s_trip_dir, 0775) == 0) {
            s_trip_index = t;
            snprintf(s_trip_rel, sizeof s_trip_rel, "dms/trip_%04d", t);
            return 0;
        }
        if (errno != EEXIST) break;
    }
    ESP_LOGE(TAG, "cannot create a trip directory under %s/dms (errno %d)", APP_DATA_MOUNT_POINT, errno);
    s_trip_dir[0] = 0;
    return -1;
}

/* ---- logs ---------------------------------------------------------------------------------- */

static void log_close(struct storage_log *l)
{
    if (l->fd >= 0) { fsync(l->fd); close(l->fd); }
    l->fd = -1;
}

static void segment_path(const struct storage_log *l, uint32_t seg, char *path, size_t cap)
{
    if (seg == 0) snprintf(path, cap, "%s/%s", s_trip_dir, l->name);
    else snprintf(path, cap, "%s/%s.%u", s_trip_dir, l->name, (unsigned)seg);
}

static int log_open_segment(struct storage_log *l)
{
    char path[PATH_MAX_LEN];
    segment_path(l, l->seg, path, sizeof path);
    l->fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0664);
    if (l->fd < 0) return -1;
    struct stat st;
    l->file_bytes = (fstat(l->fd, &st) == 0) ? (uint32_t)st.st_size : 0;
    if (l->file_bytes == 0 && l->header) {
        size_t hl = strlen(l->header);
        if (write_all(l->fd, (const uint8_t *)l->header, hl) == 0) l->file_bytes += (uint32_t)hl;
    }
    /* a bounded log keeps only its newest keep_segments segments */
    if (l->keep_segments && l->seg >= l->keep_segments) {
        segment_path(l, l->seg - l->keep_segments, path, sizeof path);
        struct stat old;
        const int64_t old_bytes = stat(path, &old) == 0 ? (int64_t)old.st_size : 0;
        if (unlink(path) == 0) {
            s_files_deleted++;
            s_net_written -= old_bytes;
        }
    }
    return 0;
}

/* Write the pending bytes of one log and sync.  Runs on the writer task only. */
static void log_flush(struct storage_log *l, bool force)
{
    int64_t now = esp_timer_get_time();
    xSemaphoreTake(l->lock, portMAX_DELAY);
    uint32_t tail = l->tail, pending = l->head - l->tail;
    xSemaphoreGive(l->lock);
    if (!pending) { l->last_flush_us = now; return; }
    if (!force && pending < s_cfg.flush_bytes && now - l->last_flush_us < l->flush_us) return;

    int ok = 0;
    if (l->fd >= 0 && l->file_bytes >= s_cfg.rotate_bytes) { log_close(l); l->seg++; }
    if (l->fd >= 0 || log_open_segment(l) == 0) {
        uint32_t off = tail & (l->cap - 1);
        uint32_t first = (pending < l->cap - off) ? pending : l->cap - off;
        ok = write_all(l->fd, l->ring + off, first) == 0 && (first == pending || write_all(l->fd, l->ring, pending - first) == 0) &&
             fsync(l->fd) == 0;
        if (ok) l->file_bytes += pending;
    }
    if (!ok) {
        /* flash full or failing: drop this chunk (the ring must not jam) and reopen next time */
        s_write_errors++;
        s_dropped += pending;
        if (s_write_errors == 1 || s_write_errors % 100 == 0) ESP_LOGW(TAG, "write to %s failed (errno %d; %u errors)", l->name, errno, (unsigned)s_write_errors);
        if (l->fd >= 0) close(l->fd);
        l->fd = -1;
    }
    xSemaphoreTake(l->lock, portMAX_DELAY);
    l->tail = tail + pending;
    xSemaphoreGive(l->lock);
    l->last_flush_us = now;
}

static void flush_logs(bool force)
{
    for (int i = 0; i < MAX_LOGS; i++)
        if (s_logs[i].used) log_flush(&s_logs[i], force);
}

storage_log_t *storage_log_open(const char *name)
{
    if (!s_mounted || !name || !name[0]) return NULL;
    xSemaphoreTake(s_reg_lock, portMAX_DELAY);
    struct storage_log *l = NULL;
    for (int i = 0; i < MAX_LOGS; i++) {
        if (s_logs[i].used && !strcmp(s_logs[i].name, name)) { l = &s_logs[i]; break; }   /* same name = same handle */
    }
    for (int i = 0; !l && i < MAX_LOGS; i++) {
        if (s_logs[i].used) continue;
        struct storage_log *c = &s_logs[i];
        uint32_t cap = 1024;
        while (cap < s_cfg.log_ring_bytes) cap <<= 1;
        c->ring = heap_caps_malloc(cap, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        c->lock = xSemaphoreCreateMutex();
        if (!c->ring || !c->lock) {
            ESP_LOGE(TAG, "log %s: out of memory", name);
            if (c->ring) heap_caps_free(c->ring);
            if (c->lock) vSemaphoreDelete(c->lock);
            c->ring = NULL;
            c->lock = NULL;
            break;
        }
        snprintf(c->name, sizeof(c->name), "%s", name);
        c->cap = cap;
        c->head = c->tail = 0;
        c->fd = -1;
        c->seg = 0;
        c->file_bytes = 0;
        c->last_flush_us = esp_timer_get_time();
        c->flush_us = (int64_t)(s_cfg.flush_interval_s * 1e6f);
        c->keep_segments = 0;
        c->header = NULL;
        c->used = true;
        l = c;
    }
    xSemaphoreGive(s_reg_lock);
    if (!l) ESP_LOGW(TAG, "log %s: no free handle", name);
    return l;
}

void storage_log_set_limits(storage_log_t *l, float flush_s, uint32_t keep_segments, const char *header)
{
    if (!l) return;
    char *copy = NULL;
    if (header && *header) {
        size_t n = strlen(header);
        if (n < HEADER_MAX && (copy = heap_caps_malloc(n + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)) != NULL) memcpy(copy, header, n + 1);
    }
    xSemaphoreTake(l->lock, portMAX_DELAY);
    l->flush_us = (int64_t)((flush_s > 0.0f ? flush_s : s_cfg.flush_interval_s) * 1e6f);
    l->keep_segments = keep_segments;
    char *old = l->header;
    l->header = copy;
    xSemaphoreGive(l->lock);
    if (old) heap_caps_free(old);
}

int storage_log_write(storage_log_t *l, const void *data, size_t len)
{
    if (!l || !len) return l ? 0 : -1;
    /* low space pauses the bounded (optional) logs; the event log keeps going */
    if ((s_low_space && l->keep_segments) || xSemaphoreTake(l->lock, pdMS_TO_TICKS(5)) != pdTRUE) { s_dropped += len; return -1; }
    uint32_t pending = l->head - l->tail;
    if (len > l->cap - pending) {
        xSemaphoreGive(l->lock);
        s_dropped += len;
        return -1;
    }
    uint32_t off = l->head & (l->cap - 1);
    uint32_t first = (len < l->cap - off) ? (uint32_t)len : l->cap - off;
    memcpy(l->ring + off, data, first);
    if (first < len) memcpy(l->ring, (const uint8_t *)data + first, len - first);
    l->head += (uint32_t)len;
    pending += (uint32_t)len;
    int64_t flush_us = l->flush_us;
    xSemaphoreGive(l->lock);
    /* a full-enough ring, or a log that must reach the flash within a second (events) */
    if ((pending >= s_cfg.flush_bytes || flush_us <= 1000000) && s_writer) xTaskNotifyGive(s_writer);
    return 0;
}

int storage_log_printf(storage_log_t *l, const char *fmt, ...)
{
    if (!l) return -1;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    if (n >= (int)sizeof(buf)) n = sizeof(buf) - 1;
    return storage_log_write(l, buf, (size_t)n);
}

/* ---- jobs ---------------------------------------------------------------------------------- */

int storage_submit(storage_job_fn fn, void *arg)
{
    if (!s_mounted || !s_jobs || !fn) return -1;
    job_t j = {fn, arg};
    return xQueueSend(s_jobs, &j, 0) == pdTRUE ? 0 : -1;
}

static void sync_wrapper(void *arg)
{
    uint32_t gen = (uint32_t)(uintptr_t)arg;
    portENTER_CRITICAL(&s_sync_mux);
    bool run = (s_sync.gen == gen && s_sync.state == 0);
    if (run) s_sync.state = 1;
    portEXIT_CRITICAL(&s_sync_mux);
    if (!run) return;
    s_sync.fn(s_sync.arg);
    portENTER_CRITICAL(&s_sync_mux);
    s_sync.state = 2;
    portEXIT_CRITICAL(&s_sync_mux);
    xSemaphoreGive(s_sync_done);
}

int storage_run_sync(storage_job_fn fn, void *arg, uint32_t timeout_ms)
{
    if (!s_mounted || !fn) return -1;
    if (storage_in_writer_task()) { fn(arg); return 0; }
    xSemaphoreTake(s_sync_mutex, portMAX_DELAY);
    xSemaphoreTake(s_sync_done, 0);   /* clear a stale give */
    portENTER_CRITICAL(&s_sync_mux);
    uint32_t gen = ++s_sync.gen;
    s_sync.fn = fn;
    s_sync.arg = arg;
    s_sync.state = 0;
    portEXIT_CRITICAL(&s_sync_mux);
    job_t j = {sync_wrapper, (void *)(uintptr_t)gen};
    int rc = -1;
    if (xQueueSend(s_jobs, &j, pdMS_TO_TICKS(timeout_ms)) == pdTRUE) {
        if (xSemaphoreTake(s_sync_done, pdMS_TO_TICKS(timeout_ms)) == pdTRUE) {
            rc = 0;
        } else {
            portENTER_CRITICAL(&s_sync_mux);
            bool started = (s_sync.state == 1);
            if (!started) s_sync.state = 3;
            portEXIT_CRITICAL(&s_sync_mux);
            /* a job already running owns the caller's buffers: it must finish before we return */
            if (started) { xSemaphoreTake(s_sync_done, portMAX_DELAY); rc = 0; }
        }
    } else {
        portENTER_CRITICAL(&s_sync_mux);
        s_sync.state = 3;
        portEXIT_CRITICAL(&s_sync_mux);
    }
    xSemaphoreGive(s_sync_mutex);
    return rc;
}

void storage_register_flush_hook(void (*fn)(void))
{
    for (int i = 0; i < MAX_HOOKS; i++) {
        if (s_hooks[i] == fn) return;
        if (!s_hooks[i]) { s_hooks[i] = fn; return; }
    }
}

static void flush_all_job(void *arg)
{
    (void)arg;
    for (int i = 0; i < MAX_HOOKS; i++)
        if (s_hooks[i]) s_hooks[i]();
    flush_logs(true);
}

int storage_flush_all_blocking(uint32_t timeout_ms)
{
    if (!s_mounted) return 0;
    return storage_run_sync(flush_all_job, NULL, timeout_ms);
}

typedef struct { const char *path; void *buf; size_t cap; int result; } read_job_t;

static int read_whole(const char *path, void *buf, size_t cap)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    struct stat st;
    int n = -1;
    if (fstat(fileno(f), &st) == 0 && (size_t)st.st_size <= cap) n = (int)fread(buf, 1, (size_t)st.st_size, f);
    fclose(f);
    return n;
}

static void read_job(void *arg)
{
    read_job_t *r = arg;
    char path[PATH_MAX_LEN], tmp[PATH_MAX_LEN + 4];
    resolve_path(r->path, path, sizeof(path));
    r->result = read_whole(path, r->buf, r->cap);
    if (r->result < 0 && errno == ENOENT) {
        snprintf(tmp, sizeof(tmp), "%s.tmp", path);
        r->result = read_whole(tmp, r->buf, r->cap);
    }
}

int storage_read_file(const char *path, void *buf, size_t cap)
{
    read_job_t r = {path, buf, cap, -1};
    if (!path || !buf || storage_run_sync(read_job, &r, 5000) != 0) return -1;
    return r.result;
}

typedef struct { size_t len; char path[PATH_MAX_LEN]; uint8_t data[]; } atomic_job_t;

static void atomic_job(void *arg)
{
    atomic_job_t *a = arg;
    char tmp[PATH_MAX_LEN + 4];
    snprintf(tmp, sizeof(tmp), "%s.tmp", a->path);
    make_parents(a->path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0664);
    int ok = fd >= 0 && write_all(fd, a->data, a->len) == 0 && fsync(fd) == 0;
    if (fd >= 0) close(fd);
    /* LittleFS renames over an existing file atomically: the old or the new version survives */
    if (ok) ok = rename(tmp, a->path) == 0;
    if (!ok) unlink(tmp);
    if (!ok) { s_write_errors++; ESP_LOGW(TAG, "atomic write of %s failed (errno %d)", a->path, errno); }
    heap_caps_free(a);
}

int storage_write_atomic(const char *path, const void *data, size_t len)
{
    if (!s_mounted || !path || (!data && len)) return -1;
    atomic_job_t *a = heap_caps_malloc(sizeof(atomic_job_t) + len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!a) return -1;
    a->len = len;
    resolve_path(path, a->path, sizeof(a->path));
    if (len) memcpy(a->data, data, len);
    if (storage_submit(atomic_job, a) != 0) { heap_caps_free(a); return -1; }
    return 0;
}

/* ---- config.json --------------------------------------------------------------------------- */

int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user)
{
    if (!s_mounted) return -1;
    char *buf = heap_caps_malloc(CONFIG_MAX_BYTES + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) return -1;
    int n = storage_read_file("config.json", buf, CONFIG_MAX_BYTES);
    if (n < 0) {
        ESP_LOGI(TAG, "no %s/config.json (or larger than %d bytes): defaults", APP_DATA_MOUNT_POINT, CONFIG_MAX_BYTES);
        heap_caps_free(buf);
        return -1;
    }
    buf[n] = 0;
    cJSON *root = cJSON_ParseWithLength(buf, (size_t)n);
    if (!root || !cJSON_IsObject(root)) {
        const char *err = cJSON_GetErrorPtr();
        ESP_LOGE(TAG, "config.json: parse error near byte %d: defaults", err ? (int)(err - buf) : -1);
        cJSON_Delete(root);
        heap_caps_free(buf);
        return -1;
    }
    int count = config_walk(root, num_cb, str_cb, user);
    cJSON_Delete(root);
    heap_caps_free(buf);
    ESP_LOGI(TAG, "config.json: %d settings", count);
    return count;
}

/* ---- writer task and mount ----------------------------------------------------------------- */

static void writer_task(void *arg)
{
    (void)arg;
    manage_space();
    s_next_space_check_us = esp_timer_get_time() + SPACE_CHECK_US;
    for (;;) {
        job_t j;
        /* jobs first; a producer notification or the 100 ms tick services the logs */
        bool have = xQueueReceive(s_jobs, &j, 0) == pdTRUE;
        if (!have) {
            ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));
            have = xQueueReceive(s_jobs, &j, 0) == pdTRUE;
        }
        if (have) {
            j.fn(j.arg);
        }
        flush_logs(false);
        const int64_t t2 = esp_timer_get_time();
        if (t2 >= s_next_space_check_us) {
            s_next_space_check_us = t2 + SPACE_CHECK_US;
            const int64_t headroom = s_free > s_cfg.min_free_bytes ? (int64_t)(s_free - s_cfg.min_free_bytes) : 0;
            if (t2 >= s_next_space_walk_us || s_net_written >= headroom - SPACE_WALK_MARGIN) manage_space();
        }
    }
}

int storage_init(const storage_config_t *cfg)
{
    if (s_mounted) return 0;
    if (cfg) s_cfg = *cfg;
    else storage_default_config(&s_cfg);

    esp_vfs_littlefs_conf_t conf = {
        .base_path = APP_DATA_MOUNT_POINT,
        .partition_label = APP_DATA_PARTITION,
        .format_if_mount_failed = true,   /* our own partition: blank (first boot) or foreign data -> format */
        .dont_mount = false,
    };
    int64_t t0 = esp_timer_get_time();
    esp_err_t err = esp_vfs_littlefs_register(&conf);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "cannot mount the '%s' partition (%s): settings, logs and clips disabled - flash the release image", APP_DATA_PARTITION,
                 esp_err_to_name(err));
        return -1;
    }
    s_reg_lock = xSemaphoreCreateMutex();
    s_sync_mutex = xSemaphoreCreateMutex();
    s_sync_done = xSemaphoreCreateBinary();
    s_jobs = xQueueCreate(JOB_QUEUE_LEN, sizeof(job_t));
    s_mounted = true;   /* storage_space() needs it */
    remove_stale_profiles();
    if (!s_reg_lock || !s_sync_mutex || !s_sync_done || !s_jobs || create_trip_dir() != 0) {
        ESP_LOGE(TAG, "storage init failed after mount: unmounted");
        s_mounted = false;
        esp_vfs_littlefs_unregister(APP_DATA_PARTITION);
        return -1;
    }
    update_space();
    if (xTaskCreatePinnedToCore(writer_task, "fs_writer", WRITER_STACK, NULL, APP_STORAGE_TASK_PRIORITY, &s_writer, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "writer task creation failed: logs disabled");
        s_mounted = false;
        return -1;
    }
    ESP_LOGI(TAG, "flash file system %s: %llu KB (%llu KB free), mounted in %.0f ms, trip directory %s", APP_DATA_MOUNT_POINT,
             (unsigned long long)(s_total >> 10), (unsigned long long)(s_free >> 10), (double)(esp_timer_get_time() - t0) * 1e-3, s_trip_dir);
    return 0;
}
