/* Driver profiles on the flash file system (see profile_store.h). */
#include "profile_store.h"

#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "storage.h"

static const char *TAG = "profiles";
#define PROFILE_MAGIC 0x50534d44u   /* "DMSP" */
#define PROFILE_VERSION 1u

typedef struct {
    uint32_t magic, version, size, reserved;
} profile_header_t;

static int s_slot[DMS_MAX_PROFILES];   /* file slot of each loaded profile (RAM order is compacted) */

static void slot_path(int slot, char *path, size_t n) { snprintf(path, n, "dms/profile_%d.bin", slot); }

int profile_store_load(dms_profile_t *out, int cap)
{
    if (!storage_mounted()) return 0;
    size_t bytes = sizeof(profile_header_t) + sizeof(dms_profile_t);
    uint8_t *buf = (uint8_t *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) return 0;
    int n = 0;
    for (int slot = 0; slot < DMS_MAX_PROFILES && n < cap; ++slot) {
        char path[48];
        slot_path(slot, path, sizeof path);
        int got = storage_read_file(path, buf, bytes);
        if (got != (int)bytes) continue;
        profile_header_t h;
        memcpy(&h, buf, sizeof h);
        if (h.magic != PROFILE_MAGIC || h.version != PROFILE_VERSION || h.size != sizeof(dms_profile_t)) {
            ESP_LOGW(TAG, "%s: stale format, ignored", path);
            continue;
        }
        memcpy(&out[n], buf + sizeof h, sizeof(dms_profile_t));
        if (out[n].id > 0) s_slot[n++] = slot;
    }
    heap_caps_free(buf);
    ESP_LOGI(TAG, "%d driver profile(s) loaded", n);
    return n;
}

int profile_store_save(const dms_profile_t *p, dms_profile_t *loaded, int *n_loaded)
{
    if (!storage_mounted() || p->id <= 0) return -1;
    /* keep the RAM copy in step: same id -> replace, else append or evict the least recently used */
    int idx = -1;
    for (int i = 0; i < *n_loaded; ++i)
        if (loaded[i].id == p->id) idx = i;
    if (idx < 0) {
        if (*n_loaded < DMS_MAX_PROFILES) {
            idx = (*n_loaded)++;
            int used[DMS_MAX_PROFILES] = {0};
            for (int i = 0; i < idx; ++i) used[s_slot[i]] = 1;
            int free_slot = 0;
            while (free_slot < DMS_MAX_PROFILES - 1 && used[free_slot]) free_slot++;
            s_slot[idx] = free_slot;
        } else {
            idx = 0;
            for (int i = 1; i < *n_loaded; ++i)
                if (loaded[i].last_used < loaded[idx].last_used) idx = i;
        }
    }
    loaded[idx] = *p;
    int slot = s_slot[idx];
    size_t bytes = sizeof(profile_header_t) + sizeof(dms_profile_t);
    uint8_t *buf = (uint8_t *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) return -1;
    profile_header_t h = {PROFILE_MAGIC, PROFILE_VERSION, (uint32_t)sizeof(dms_profile_t), 0};
    memcpy(buf, &h, sizeof h);
    memcpy(buf + sizeof h, p, sizeof(dms_profile_t));
    char path[48];
    slot_path(slot, path, sizeof path);
    int rc = storage_write_atomic(path, buf, bytes);
    heap_caps_free(buf);
    return rc;
}
