/* SHA-256 (FIPS 180-4), C99, no allocation. Used at boot to hash the models in flash for HELLO (first 8 bytes). */
#ifndef DPV_SHA256_H
#define DPV_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    uint32_t nbuf;
} dpv_sha256_t;

void dpv_sha256_init(dpv_sha256_t *s);
void dpv_sha256_update(dpv_sha256_t *s, const void *data, size_t n);
void dpv_sha256_final(dpv_sha256_t *s, uint8_t out[32]);
void dpv_sha256(const void *data, size_t n, uint8_t out[32]);

#ifdef __cplusplus
}
#endif

#endif /* DPV_SHA256_H */
