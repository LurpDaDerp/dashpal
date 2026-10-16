/* The cryptography of the DashPal link v2 (docs/BLE_PROTOCOL.md section 2.2 and 3.3): X25519 (RFC 7748), SHA-256,
 * HMAC-SHA-256, HKDF-SHA-256 (RFC 5869, built over HMAC so CONFIG_MBEDTLS_HKDF_C can stay off), AES-128-GCM with a
 * 12-byte nonce and a 16-byte tag, a constant-time compare and CRC-32.
 *
 * A pure C interface: one implementation, ble_crypto_mbedtls.c, over mbedTLS (the ESP-IDF tree's copy on the device and
 * in the host simulator; the only file that includes mbedTLS headers).  Every function is reentrant (no static state);
 * randomness comes from the caller's bc_rand_fn (esp_fill_random on the device, a seeded generator in tests). */
#ifndef BLE_CRYPTO_H
#define BLE_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* n random bytes into out */
typedef void (*bc_rand_fn)(void *u, uint8_t *out, size_t n);

/* X25519 key pair: priv = 32 random bytes from rand (used as the scalar, clamped as RFC 7748 says), pub = X25519(priv, 9).
 * 0, or -1 on an internal error. */
int bc_x25519_keypair(bc_rand_fn rand, void *rand_user, uint8_t priv[32], uint8_t pub[32]);
/* the public key of a given scalar: 0, or a negative value on an internal error */
int bc_x25519_public(const uint8_t priv[32], uint8_t pub[32]);
/* out = X25519(priv, peer): 0; -1 when the peer's key is refused (a low-order point, or an all-zero result); -2 on an
 * internal error (such as an allocation failure), which says nothing about the peer's key.  The peer's bit 255 is
 * ignored (RFC 7748). */
int bc_x25519(uint8_t out[32], const uint8_t priv[32], const uint8_t peer[32]);

void bc_sha256(const uint8_t *in, size_t n, uint8_t out[32]);
void bc_hmac_sha256(const uint8_t *key, size_t key_len, const uint8_t *in, size_t n, uint8_t out[32]);
/* HKDF-SHA-256 extract + expand (RFC 5869); len <= 255 * 32.  0 / -1 */
int bc_hkdf_sha256(const uint8_t *salt, size_t salt_len, const uint8_t *ikm, size_t ikm_len, const uint8_t *info, size_t info_len,
                   uint8_t *out, size_t len);

/* AES-128-GCM.  seal: out = ciphertext (n bytes), tag = 16 bytes.  open: out = plaintext, 0, or -1 when the tag does not
 * verify (out is then zeroed).  in and out may be the same buffer. */
int bc_gcm_seal(const uint8_t key[16], const uint8_t nonce[12], const uint8_t *aad, size_t aad_len, const uint8_t *in, size_t n,
                uint8_t *out, uint8_t tag[16]);
int bc_gcm_open(const uint8_t key[16], const uint8_t nonce[12], const uint8_t *aad, size_t aad_len, const uint8_t *in, size_t n,
                const uint8_t tag[16], uint8_t *out);

/* 1 when the n bytes of a and b are equal, in time independent of where they differ */
int bc_ct_eq(const uint8_t *a, const uint8_t *b, size_t n);
/* CRC-32 (IEEE 802.3, reflected, init and final xor 0xFFFFFFFF; "123456789" -> 0xCBF43926) */
uint32_t bc_crc32(const uint8_t *in, size_t n);
/* zero n bytes in a way the compiler keeps */
void bc_wipe(void *p, size_t n);

#ifdef __cplusplus
}
#endif
#endif
