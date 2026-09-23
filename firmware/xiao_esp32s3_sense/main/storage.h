/* microSD storage: FAT32 on the Sense board's SDSPI slot, the config.json loader, power-loss-safe
 * append-only logs in a per-boot trip directory, atomic small-file writes, and the single writer
 * task (core 0, low priority) that performs EVERY card access after boot.  Everything is a no-op
 * without a card: handles come back NULL and writes are dropped silently.
 *
 * Threading: storage_log_write / storage_log_printf / storage_write_atomic / storage_submit never
 * touch the card; they copy into PSRAM and return (safe from the pipeline on core 1).
 * storage_read_file / storage_load_config / storage_run_sync / storage_flush_all_blocking wait for
 * the writer task: call them at boot, from app tasks that may block, or before sleeping - never
 * from the per-frame path. */
#ifndef STORAGE_H
#define STORAGE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float flush_interval_s;     /* logs are written + fsync'ed at least this often (2 s) */
    uint32_t flush_bytes;       /* ... or as soon as this much is pending (16 KB) */
    uint32_t log_ring_bytes;    /* PSRAM ring per log handle (32 KB; overflow drops and counts) */
    uint32_t rotate_bytes;      /* a log segment is closed at this size (4 MB): name, name.1, name.2, ... */
    uint64_t min_free_bytes;    /* below this the oldest trip directories are deleted (512 MB) */
} storage_config_t;

typedef struct {
    bool mounted;
    int trip_index;             /* -1 without a card */
    uint64_t total_bytes, free_bytes;
    uint32_t dropped_bytes;     /* log bytes lost to full rings / low space / failed writes */
    uint32_t write_errors;
    uint32_t trips_deleted;
    bool low_space;             /* free < min_free / 4 even after cleanup: logs and clips paused */
} storage_stats_t;

typedef struct storage_log storage_log_t;
typedef void (*storage_job_fn)(void *arg);
typedef void (*storage_cfg_num_cb)(void *user, const char *key, double value);
typedef void (*storage_cfg_str_cb)(void *user, const char *key, const char *value);

void storage_default_config(storage_config_t *cfg);
/* Mount the card at /sdcard (never formats), create /sdcard/dms/trip_NNNN and start the writer
 * task.  cfg = NULL for the defaults.  Returns 0 with a card, -1 without (logged once; everything
 * else then no-ops).  Call once at boot; the order relative to alerts_init() does not matter
 * (alerts drive the on-board LED, the card's CS line, only while storage_sd_bus_active() is false). */
int storage_init(const storage_config_t *cfg);
bool storage_mounted(void);
/* true from the start of the mount attempt while the SPI bus / GPIO21 belong to the card */
bool storage_sd_bus_active(void);
/* "/sdcard/dms/trip_0007" ("" without a card) and its number (-1) */
const char *storage_trip_dir(void);
int storage_trip_index(void);
void storage_get_stats(storage_stats_t *out);

/* Read a whole file (path absolute "/sdcard/..." or relative to the card root) into buf; returns
 * the byte count, or -1 (no card / missing / larger than cap).  If the file is missing but
 * "<path>.tmp" exists (power lost between the two steps of an atomic write) that is read instead.
 * Blocks until the writer task has done it. */
int storage_read_file(const char *path, void *buf, size_t cap);
/* Parse /sdcard/config.json and report every leaf flattened with dots ("alerts.volume",
 * "zones.0.yaw"): numbers and booleans (0 / 1) to num_cb, strings to str_cb (either may be NULL;
 * null values are skipped).  Returns the number of leaves, or -1 (no card, no file, bad JSON). */
int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user);

/* Append-only log "<trip dir>/<name>" (opened lazily by the writer).  NULL without a card. */
storage_log_t *storage_log_open(const char *name);
/* Copy into the log's PSRAM ring; 0 = queued, -1 = dropped (NULL handle, ring full, no space). */
int storage_log_write(storage_log_t *h, const void *data, size_t len);
/* printf-style line (formatted on the caller's stack, max 512 bytes). */
int storage_log_printf(storage_log_t *h, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/* Replace a small file atomically (write "<path>.tmp", fsync, rename).  Asynchronous: the data is
 * copied to PSRAM; returns 0 when queued. */
int storage_write_atomic(const char *path, const void *data, size_t len);
/* Write out every pending log byte (and the registered flush hooks, e.g. the open clip), fsync.
 * Returns 0 when done within timeout_ms (no card: returns 0 at once). */
int storage_flush_all_blocking(uint32_t timeout_ms);

/* For other modules: run fn(arg) on the writer task (asynchronous; -1 without a card or when the
 * job queue is full) or synchronously (-1 on timeout: the job is then cancelled if it has not
 * started).  storage_in_writer_task() tells a job helper whether it may touch the card directly. */
int storage_submit(storage_job_fn fn, void *arg);
int storage_run_sync(storage_job_fn fn, void *arg, uint32_t timeout_ms);
bool storage_in_writer_task(void);
/* Called on the writer task by storage_flush_all_blocking (up to 4 hooks). */
void storage_register_flush_hook(void (*fn)(void));
/* true when the card is (nearly) full even after deleting old trips: skip optional writes */
bool storage_low_space(void);

#ifdef __cplusplus
}
#endif
#endif
