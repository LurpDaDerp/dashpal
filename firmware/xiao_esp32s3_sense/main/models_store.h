/* The memory-mapped "models" flash partition packed by tools/build_models_partition.py. */
#ifndef MODELS_STORE_H
#define MODELS_STORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const uint8_t *data;
    size_t size;
    char name[32];
} models_entry_t;
/* Map the partition; returns 0 or -1 (logged). */
int models_store_init(void);
/* Look an entry up by name (e.g. "face_detector_int8.tflite"); returns 0 or -1. */
int models_store_get(const char *name, models_entry_t *out);
int models_store_count(void);
#ifdef __cplusplus
}
#endif
#endif
