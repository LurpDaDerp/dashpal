/* On-board flash storage: LittleFS on the "storage" partition (1.44 MB, power-loss safe,
 * wear-levelled) mounted at /data - config.json, power-loss-safe append-only
 * logs in a per-boot trip directory, event clips, atomic small-file writes - and the single writer
 * task (core 0, low priority) that performs EVERY file-system access after boot.  No microSD card
 * is needed.  The space is small, so it is managed: bounded log segments, per-clip size caps and
 * oldest-first deletion (feature logs, then clips, then whole trips) when free space runs low.
 *
 * Threading: storage_log_write / storage_log_printf / storage_write_atomic / storage_submit never
 * touch the flash; they copy into PSRAM and return (safe from the pipeline on core 1).
 * storage_read_file / storage_load_config / storage_run_sync / storage_flush_all_blocking wait for
 * the writer task: call them at boot, from app tasks that may block, or before sleeping - never
 * from the per-frame path.  (A flash erase / program briefly pauses both cores' caches, ~10-50 ms
 * per 4 KB block; logs are therefore flushed every 10 s, not every frame.) */
#ifndef STORAGE_H
#define STORAGE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float flush_interval_s;     /* logs are written + synced at least this often (10 s; per log: storage_log_set_limits) */
    uint32_t flush_bytes;       /* ... or as soon as this much is pending (8 KB) */
    uint32_t log_ring_bytes;    /* PSRAM ring per log handle (16 KB; overflow drops and counts) */
    uint32_t rotate_bytes;      /* a log segment is closed at this size (64 KB): name, name.1, name.2, ... */
    uint64_t min_free_bytes;    /* below this the oldest data is deleted (192 KB) */
} storage_config_t;

typedef struct {
    bool mounted;
    int trip_index;             /* -1 when not mounted */
    uint64_t total_bytes, free_bytes;
    uint32_t dropped_bytes;     /* log bytes lost to full rings / low space / failed writes */
    uint32_t write_errors;
    uint32_t files_deleted;     /* by the space manager */
    bool low_space;             /* free < min_free / 2 even after cleanup: feature log and clips paused */
} storage_stats_t;

typedef struct storage_log storage_log_t;
typedef void (*storage_job_fn)(void *arg);
typedef void (*storage_cfg_num_cb)(void *user, const char *key, double value);
typedef void (*storage_cfg_str_cb)(void *user, const char *key, const char *value);

void storage_default_config(storage_config_t *cfg);
/* Mount /data (formatting the partition on the very first boot, when it holds no file system),
 * create /data/dms/trip_NNNN and start the writer task.  cfg = NULL for the defaults.  Returns 0,
 * or -1 when the partition is missing (everything else then no-ops).  Call once at boot. */
int storage_init(const storage_config_t *cfg);
bool storage_mounted(void);
/* "/data" */
const char *storage_root(void);
/* "/data/dms/trip_0007" ("" when not mounted) and its number (-1) */
const char *storage_trip_dir(void);
int storage_trip_index(void);
void storage_get_stats(storage_stats_t *out);
/* total and used bytes of the file system right now (thread-safe); 0 = ok */
int storage_space(uint64_t *total, uint64_t *used);

/* Read a whole file (path absolute "/data/..." or relative to /data) into buf; returns the byte
 * count, or -1 (missing / larger than cap).  If the file is missing but "<path>.tmp" exists that is
 * read instead.  Blocks until the writer task has done it. */
int storage_read_file(const char *path, void *buf, size_t cap);
/* Parse /data/config.json and report every leaf flattened with dots ("alerts.volume",
 * "zones.0.yaw"): numbers and booleans (0 / 1) to num_cb, strings to str_cb (either may be NULL;
 * null values are skipped).  Returns the number of leaves, or -1 (no file, bad JSON). */
int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user);

/* Append-only log "<trip dir>/<name>" (opened lazily by the writer).  NULL when not mounted. */
storage_log_t *storage_log_open(const char *name);
/* Per-log policy: flush at least every flush_s (<= 0: the default), keep only the newest
 * keep_segments segments of this trip (0 = all), and start every segment with header (a CSV
 * header line, copied; NULL = none) so each segment is a complete file on its own. */
void storage_log_set_limits(storage_log_t *h, float flush_s, uint32_t keep_segments, const char *header);
/* Copy into the log's PSRAM ring; 0 = queued, -1 = dropped (NULL handle, ring full, no space). */
int storage_log_write(storage_log_t *h, const void *data, size_t len);
/* printf-style line (formatted on the caller's stack, max 512 bytes). */
int storage_log_printf(storage_log_t *h, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/* Replace a small file atomically (write "<path>.tmp", sync, rename over).  Asynchronous: the data
 * is copied to PSRAM; returns 0 when queued. */
int storage_write_atomic(const char *path, const void *data, size_t len);
/* Write out every pending log byte (and the registered flush hooks, e.g. the open clip), sync.
 * Returns 0 when done within timeout_ms. */
int storage_flush_all_blocking(uint32_t timeout_ms);

/* For other modules: run fn(arg) on the writer task (asynchronous; -1 when not mounted or when the
 * job queue is full) or synchronously (-1 on timeout: the job is then cancelled if it has not
 * started).  storage_in_writer_task() tells a job helper whether it may touch the files directly. */
int storage_submit(storage_job_fn fn, void *arg);
int storage_run_sync(storage_job_fn fn, void *arg, uint32_t timeout_ms);
bool storage_in_writer_task(void);
/* Called on the writer task by storage_flush_all_blocking (up to 4 hooks). */
void storage_register_flush_hook(void (*fn)(void));
/* true when the flash is (nearly) full even after cleanup: skip optional writes */
bool storage_low_space(void);
/* Writer task only: delete the oldest optional data until bytes + the reserve are free.  Returns 0
 * when that much is free, -1 when it cannot be made. */
int storage_make_room(uint32_t bytes);
/* Asynchronously (writer task) delete the oldest trips' files until this trip's bounded feature log
 * fits above min_free_bytes: afterwards the slow free-space walk is rarely needed (storage.c).  Call
 * once after the settings are loaded (a deletion pass can keep the writer busy for seconds). */
void storage_reserve_trip_space(void);
/* 1 when rel (relative to /data) is the current trip directory or inside it (not deletable) */
int storage_is_current_trip(const char *rel);

#ifdef __cplusplus
}
#endif
#endif
