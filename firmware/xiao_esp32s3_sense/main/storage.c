/* microSD storage (SDSPI + FAT32) with one writer task.  Power can vanish at any instant (the
 * 12 V socket, engine cranking), so logs are append-only, reach the card at least every
 * flush_interval_s with an fsync (directory entry + FAT updated), are split into bounded
 * segments, and small files are replaced by write-tmp / fsync / rename.  A brownout therefore loses
 * at most the last ~2 s of log lines; a supercapacitor on 5 V buys the extra seconds to lose none.
 *
 * Producers (any task, typically the pipeline on core 1) only copy into per-log PSRAM rings under
 * a short mutex; the writer task on core 0 drains them.  Every card access after the mount goes
 * through that task (jobs), so FATFS is single-threaded and the pipeline never waits on the card. */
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
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"

static const char *TAG = "storage";

#define MAX_LOGS 8
#define MAX_HOOKS 4
#define JOB_QUEUE_LEN 16
#define WRITER_STACK 6144
#define PATH_MAX_LEN 128
#define SPACE_CHECK_US (60LL * 1000000)
#define CONFIG_MAX_BYTES (32 * 1024)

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
    bool used;
};

typedef struct { storage_job_fn fn; void *arg; } job_t;

static storage_config_t s_cfg;
static sdmmc_card_t *s_card = NULL;
static volatile bool s_mounted = false;
static volatile bool s_bus_active = false;
static volatile bool s_low_space = false;
static char s_trip_dir[48] = "";
static int s_trip_index = -1;
static struct storage_log s_logs[MAX_LOGS];
static SemaphoreHandle_t s_reg_lock = NULL;
static QueueHandle_t s_jobs = NULL;
static TaskHandle_t s_writer = NULL;
static void (*s_hooks[MAX_HOOKS])(void);
static volatile uint32_t s_dropped = 0, s_write_errors = 0, s_trips_deleted = 0;
static uint64_t s_total = 0, s_free = 0;
static int64_t s_next_space_check_us = 0;

/* synchronous jobs: one at a time; a generation number lets a timed-out job be cancelled safely */
static SemaphoreHandle_t s_sync_mutex = NULL, s_sync_done = NULL;
static portMUX_TYPE s_sync_mux = portMUX_INITIALIZER_UNLOCKED;
static struct { storage_job_fn fn; void *arg; uint32_t gen; int state; } s_sync;   /* state 0 queued, 1 running, 2 done, 3 cancelled */

void storage_default_config(storage_config_t *c)
{
    c->flush_interval_s = 2.0f;
    c->flush_bytes = 16 * 1024;
    c->log_ring_bytes = 32 * 1024;
    c->rotate_bytes = 4u * 1024 * 1024;
    c->min_free_bytes = 512ull * 1024 * 1024;
}

bool storage_mounted(void) { return s_mounted; }
bool storage_sd_bus_active(void) { return s_bus_active; }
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
    o->trips_deleted = s_trips_deleted;
    o->low_space = s_low_space;
}

static void resolve_path(const char *in, char *out, size_t cap)
{
    if (in[0] == '/') snprintf(out, cap, "%s", in);
    else snprintf(out, cap, "%s/%s", APP_SD_MOUNT_POINT, in);
}

/* mkdir -p of the directories above `path` (below the mount point) */
static void make_parents(const char *path)
{
    char tmp[PATH_MAX_LEN];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + strlen(APP_SD_MOUNT_POINT) + 1; *p; p++) {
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
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

/* ---- trips and free space ------------------------------------------------------------------ */

static int parse_trip(const char *name)
{
    unsigned v;
    char tail;
    if (strncmp(name, "trip_", 5) != 0 || sscanf(name + 5, "%u%c", &v, &tail) != 1) return -1;
    return (int)v;
}

static int remove_tree(const char *path, int depth)
{
    DIR *d = opendir(path);
    if (!d) return unlink(path);
    struct dirent *e;
    char child[PATH_MAX_LEN];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (snprintf(child, sizeof(child), "%s/%s", path, e->d_name) >= (int)sizeof(child)) continue;
        if (e->d_type == DT_DIR && depth < 3) remove_tree(child, depth + 1);
        else unlink(child);
    }
    closedir(d);
    return rmdir(path);
}

static void update_space(void)
{
    uint64_t total = 0, freeb = 0;
    if (esp_vfs_fat_info(APP_SD_MOUNT_POINT, &total, &freeb) == ESP_OK) {
        s_total = total;
        s_free = freeb;
    }
}

/* delete the oldest trip directory (never the current one) while the card is below min_free */
static void manage_space(void)
{
    update_space();
    if (s_free >= s_cfg.min_free_bytes) {
        if (s_low_space) ESP_LOGI(TAG, "free space recovered (%llu MB)", (unsigned long long)(s_free >> 20));
        s_low_space = false;
        return;
    }
    int oldest = -1;
    DIR *d = opendir(APP_SD_MOUNT_POINT "/dms");
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            int n = parse_trip(e->d_name);
            if (n >= 0 && n != s_trip_index && (oldest < 0 || n < oldest)) oldest = n;
        }
        closedir(d);
    }
    if (oldest >= 0) {
        char path[PATH_MAX_LEN];
        snprintf(path, sizeof(path), APP_SD_MOUNT_POINT "/dms/trip_%04d", oldest);
        int64_t t0 = esp_timer_get_time();
        remove_tree(path, 0);
        s_trips_deleted++;
        update_space();
        ESP_LOGW(TAG, "card below %llu MB free: deleted %s (%.1f s), now %llu MB free", (unsigned long long)(s_cfg.min_free_bytes >> 20),
                 path, (double)(esp_timer_get_time() - t0) * 1e-6, (unsigned long long)(s_free >> 20));
        s_next_space_check_us = esp_timer_get_time() + 1000000;   /* re-check soon: maybe more to delete */
        return;
    }
    bool low = s_free < s_cfg.min_free_bytes / 4;
    if (low && !s_low_space) ESP_LOGE(TAG, "card nearly full (%llu MB free, nothing left to delete): logs and clips paused", (unsigned long long)(s_free >> 20));
    s_low_space = low;
}

static int create_trip_dir(void)
{
    mkdir(APP_SD_MOUNT_POINT "/dms", 0775);
    int max_n = 0;
    DIR *d = opendir(APP_SD_MOUNT_POINT "/dms");
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            int n = parse_trip(e->d_name);
            if (n > max_n) max_n = n;
        }
        closedir(d);
    }
    for (int attempt = 1; attempt <= 16; attempt++) {
        int n = max_n + attempt;
        snprintf(s_trip_dir, sizeof(s_trip_dir), APP_SD_MOUNT_POINT "/dms/trip_%04d", n);
        if (mkdir(s_trip_dir, 0775) == 0) { s_trip_index = n; return 0; }
        if (errno != EEXIST) break;
    }
    ESP_LOGE(TAG, "cannot create a trip directory under %s/dms (errno %d)", APP_SD_MOUNT_POINT, errno);
    s_trip_dir[0] = 0;
    return -1;
}

/* ---- logs ---------------------------------------------------------------------------------- */

static void log_close(struct storage_log *l)
{
    if (l->fd >= 0) { fsync(l->fd); close(l->fd); }
    l->fd = -1;
}

static int log_open_segment(struct storage_log *l)
{
    char path[PATH_MAX_LEN];
    if (l->seg == 0) snprintf(path, sizeof(path), "%s/%s", s_trip_dir, l->name);
    else snprintf(path, sizeof(path), "%s/%s.%u", s_trip_dir, l->name, (unsigned)l->seg);
    l->fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0664);
    if (l->fd < 0) return -1;
    struct stat st;
    l->file_bytes = (fstat(l->fd, &st) == 0) ? (uint32_t)st.st_size : 0;
    return 0;
}

/* Write the pending bytes of one log and fsync.  Runs on the writer task only. */
static void log_flush(struct storage_log *l, bool force)
{
    int64_t now = esp_timer_get_time();
    xSemaphoreTake(l->lock, portMAX_DELAY);
    uint32_t tail = l->tail, pending = l->head - l->tail;
    xSemaphoreGive(l->lock);
    if (!pending) { l->last_flush_us = now; return; }
    if (!force && pending < s_cfg.flush_bytes && now - l->last_flush_us < (int64_t)(s_cfg.flush_interval_s * 1e6f)) return;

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
        /* card pulled or failing: drop this chunk (the ring must not jam) and reopen next time */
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
        c->used = true;
        l = c;
    }
    xSemaphoreGive(s_reg_lock);
    if (!l) ESP_LOGW(TAG, "log %s: no free handle", name);
    return l;
}

int storage_log_write(storage_log_t *l, const void *data, size_t len)
{
    if (!l || !len) return l ? 0 : -1;
    if (s_low_space || xSemaphoreTake(l->lock, pdMS_TO_TICKS(5)) != pdTRUE) { s_dropped += len; return -1; }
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
    xSemaphoreGive(l->lock);
    if (pending >= s_cfg.flush_bytes && s_writer) xTaskNotifyGive(s_writer);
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
    /* FAT cannot rename over an existing file: remove it first (read_file falls back to .tmp) */
    if (ok) { unlink(a->path); ok = rename(tmp, a->path) == 0; }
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

typedef struct { storage_cfg_num_cb num; storage_cfg_str_cb str; void *user; int count; } cfg_walk_t;

static void walk(const cJSON *node, char *key, size_t len, size_t cap, cfg_walk_t *w)
{
    int index = 0;
    for (const cJSON *c = node->child; c; c = c->next, index++) {
        size_t n = len;
        int wrote = cJSON_IsArray(node) ? snprintf(key + n, cap - n, "%s%d", n ? "." : "", index)
                                        : snprintf(key + n, cap - n, "%s%s", n ? "." : "", c->string ? c->string : "");
        if (wrote < 0 || (size_t)wrote >= cap - n) continue;   /* key too long: skipped */
        size_t nl = n + (size_t)wrote;
        if (cJSON_IsObject(c) || cJSON_IsArray(c)) {
            walk(c, key, nl, cap, w);
        } else if (cJSON_IsNumber(c)) {
            if (w->num) w->num(w->user, key, c->valuedouble);
            w->count++;
        } else if (cJSON_IsBool(c)) {
            if (w->num) w->num(w->user, key, cJSON_IsTrue(c) ? 1.0 : 0.0);
            w->count++;
        } else if (cJSON_IsString(c)) {
            if (w->str) w->str(w->user, key, c->valuestring);
            w->count++;
        }
        key[n] = 0;
    }
}

int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user)
{
    if (!s_mounted) return -1;
    char *buf = heap_caps_malloc(CONFIG_MAX_BYTES + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) return -1;
    int n = storage_read_file("config.json", buf, CONFIG_MAX_BYTES);
    if (n < 0) {
        ESP_LOGI(TAG, "no %s/config.json (or larger than %d bytes): defaults", APP_SD_MOUNT_POINT, CONFIG_MAX_BYTES);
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
    char key[96] = "";
    cfg_walk_t w = {num_cb, str_cb, user, 0};
    walk(root, key, 0, sizeof(key), &w);
    cJSON_Delete(root);
    heap_caps_free(buf);
    ESP_LOGI(TAG, "config.json: %d settings", w.count);
    return w.count;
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
        if (xQueueReceive(s_jobs, &j, 0) == pdTRUE) {
            j.fn(j.arg);
        } else {
            ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));
            if (xQueueReceive(s_jobs, &j, 0) == pdTRUE) j.fn(j.arg);
        }
        flush_logs(false);
        if (esp_timer_get_time() >= s_next_space_check_us) {
            s_next_space_check_us = esp_timer_get_time() + SPACE_CHECK_US;
            manage_space();
        }
    }
}

int storage_init(const storage_config_t *cfg)
{
    if (s_mounted) return 0;
    if (cfg) s_cfg = *cfg;
    else storage_default_config(&s_cfg);
    s_bus_active = true;   /* from here GPIO21 is the card's chip select */
    vTaskDelay(pdMS_TO_TICKS(2 * 10));   /* let an alerts tick that still saw the LED as free finish its write */

    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = APP_SD_SPI_KHZ;
    spi_bus_config_t bus = {
        .mosi_io_num = APP_SD_MOSI_GPIO,
        .miso_io_num = APP_SD_MISO_GPIO,
        .sclk_io_num = APP_SD_SCK_GPIO,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 16 * 1024,
    };
    esp_err_t err = spi_bus_initialize(host.slot, &bus, SDSPI_DEFAULT_DMA);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "SPI bus init failed (%s): no microSD", esp_err_to_name(err));
        s_bus_active = false;
        return -1;
    }
    sdspi_device_config_t slot = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot.gpio_cs = APP_SD_CS_GPIO;
    slot.host_id = host.slot;
    esp_vfs_fat_sdmmc_mount_config_t mount = {
        .format_if_mount_failed = false,   /* never erase a card we cannot read */
        .max_files = MAX_LOGS + 4,
        .allocation_unit_size = 32 * 1024,
    };
    err = esp_vfs_fat_sdspi_mount(APP_SD_MOUNT_POINT, &host, &slot, &mount, &s_card);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "no microSD card mounted (%s): logs and clips disabled", esp_err_to_name(err));
        spi_bus_free(host.slot);
        s_card = NULL;
        s_bus_active = false;
        return -1;
    }
    s_reg_lock = xSemaphoreCreateMutex();
    s_sync_mutex = xSemaphoreCreateMutex();
    s_sync_done = xSemaphoreCreateBinary();
    s_jobs = xQueueCreate(JOB_QUEUE_LEN, sizeof(job_t));
    if (!s_reg_lock || !s_sync_mutex || !s_sync_done || !s_jobs || create_trip_dir() != 0) {
        ESP_LOGE(TAG, "storage init failed after mount: card unmounted");
        esp_vfs_fat_sdcard_unmount(APP_SD_MOUNT_POINT, s_card);
        spi_bus_free(host.slot);
        s_card = NULL;
        s_bus_active = false;
        return -1;
    }
    s_mounted = true;
    update_space();
    if (xTaskCreatePinnedToCore(writer_task, "sd_writer", WRITER_STACK, NULL, APP_STORAGE_TASK_PRIORITY, &s_writer, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "writer task creation failed: logs disabled");
        s_mounted = false;
        return -1;
    }
    ESP_LOGI(TAG, "microSD %s, %llu MB (%llu MB free), trip directory %s", s_card->cid.name, (unsigned long long)(s_total >> 20),
             (unsigned long long)(s_free >> 20), s_trip_dir);
    return 0;
}
