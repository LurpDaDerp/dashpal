#include "models_store.h"

#include <stdbool.h>
#include <string.h>
#include "esp_log.h"
#include "esp_partition.h"

static const char *TAG = "models";

/* Layout written by tools/build_models_partition.py (little-endian):
 *   header 64 B: magic "DMSM", uint32 version (1), uint32 count, uint32 header_size (64),
 *                uint32 entry_size (64), uint32 total_size, reserved
 *   entries   : char name[32] (the first 31 bytes of the file name, NUL-terminated), uint32 offset (from partition start), uint32 size, uint8 sha256[24]
 *   data      : each file 16-byte aligned */
typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t version;
    uint32_t count;
    uint32_t header_size;
    uint32_t entry_size;
    uint32_t total_size;
    uint8_t reserved[40];
} store_header_t;

typedef struct __attribute__((packed)) {
    char name[32];
    uint32_t offset;
    uint32_t size;
    uint8_t sha256[24];
} store_entry_t;

static const uint8_t *s_base = NULL;
static size_t s_size = 0;
static const store_header_t *s_hdr = NULL;
static const store_entry_t *s_entries = NULL;

int models_store_init(void)
{
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "models");
    if (!part) {
        ESP_LOGE(TAG, "no 'models' partition in the partition table");
        return -1;
    }
    esp_partition_mmap_handle_t handle;
    const void *ptr = NULL;
    esp_err_t err = esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &ptr, &handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_partition_mmap failed: %s", esp_err_to_name(err));
        return -1;
    }
    s_base = (const uint8_t *)ptr;
    s_size = part->size;
    s_hdr = (const store_header_t *)s_base;
    if (memcmp(s_hdr->magic, "DMSM", 4) != 0 || s_hdr->version != 1 || s_hdr->entry_size != sizeof(store_entry_t)
        || s_hdr->header_size != sizeof(store_header_t) || s_hdr->total_size > s_size) {
        ESP_LOGE(TAG, "models partition is empty or has the wrong format: flash firmware/release/models_partition.bin at 0x%" PRIx32,
                 (uint32_t)part->address);
        s_base = NULL;
        return -1;
    }
    s_entries = (const store_entry_t *)(s_base + s_hdr->header_size);
    ESP_LOGI(TAG, "models partition at 0x%" PRIx32 " (%u bytes mapped at %p): %" PRIu32 " entries",
             (uint32_t)part->address, (unsigned)s_size, (const void *)s_base, s_hdr->count);
    for (uint32_t i = 0; i < s_hdr->count; i++) {
        ESP_LOGI(TAG, "  %-36s %8" PRIu32 " bytes @ +0x%" PRIx32, s_entries[i].name, s_entries[i].size, s_entries[i].offset);
    }
    return 0;
}

/* The stored name holds at most 31 bytes: a longer file name ("face_landmarks_detector_int8.tflite")
 * is stored cut to "face_landmarks_detector_int8.tf" and matches on those 31 bytes (the packer
 * refuses two names that share them). */
static bool name_matches(const char stored[32], const char *want)
{
    size_t n = strnlen(stored, 31);
    if (strncmp(stored, want, n) != 0) return false;
    return want[n] == 0 || n == 31;
}

int models_store_count(void) { return s_hdr ? (int)s_hdr->count : 0; }

int models_store_get(const char *name, models_entry_t *out)
{
    if (!s_hdr) return -1;
    for (uint32_t i = 0; i < s_hdr->count; i++) {
        if (name_matches(s_entries[i].name, name)) {
            if (s_entries[i].offset + s_entries[i].size > s_size) return -1;
            out->data = s_base + s_entries[i].offset;
            out->size = s_entries[i].size;
            strncpy(out->name, s_entries[i].name, sizeof(out->name) - 1);
            out->name[sizeof(out->name) - 1] = 0;
            return 0;
        }
    }
    ESP_LOGE(TAG, "entry '%s' not in the models partition", name);
    return -1;
}
