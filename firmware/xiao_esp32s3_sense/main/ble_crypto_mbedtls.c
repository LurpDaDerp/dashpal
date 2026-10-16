/* ble_crypto.h over mbedTLS 3.6 (the ESP-IDF tree's copy, on the device and in the host build).  The only file of the
 * link that includes mbedTLS: ble_auth.c and the tests see ble_crypto.h alone. */
#include "ble_crypto.h"

#include <stdlib.h>
#include <string.h>

#include "mbedtls/bignum.h"
#include "mbedtls/ecdh.h"
#include "mbedtls/ecp.h"
#include "mbedtls/gcm.h"
#include "mbedtls/md.h"
#include "mbedtls/sha256.h"

/* ---- helpers ------------------------------------------------------------------------------------- */

void bc_wipe(void *p, size_t n)
{
    volatile uint8_t *v = (volatile uint8_t *)p;
    while (n--) *v++ = 0;
}

int bc_ct_eq(const uint8_t *a, const uint8_t *b, size_t n)
{
    volatile uint8_t d = 0;
    for (size_t i = 0; i < n; ++i) d = (uint8_t)(d | (a[i] ^ b[i]));
    return d == 0;
}

uint32_t bc_crc32(const uint8_t *in, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= in[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

/* The scalar multiplication's coordinate blinding needs an RNG (mbedTLS 3 refuses a NULL one).  The blinding never
 * changes a result, so a generator derived from the secret inputs is enough: SHA-256(seed || counter). */
typedef struct {
    uint8_t seed[32];
    uint32_t ctr;
} blind_t;

static int blind_rng(void *p, unsigned char *out, size_t n)
{
    blind_t *b = (blind_t *)p;
    while (n) {
        uint8_t in[36], h[32];
        memcpy(in, b->seed, 32);
        in[32] = (uint8_t)b->ctr;
        in[33] = (uint8_t)(b->ctr >> 8);
        in[34] = (uint8_t)(b->ctr >> 16);
        in[35] = (uint8_t)(b->ctr >> 24);
        b->ctr++;
        bc_sha256(in, sizeof in, h);
        const size_t k = n < 32 ? n : 32;
        memcpy(out, h, k);
        out += k;
        n -= k;
        bc_wipe(in, sizeof in);
        bc_wipe(h, sizeof h);
    }
    return 0;
}

static void blind_init(blind_t *b, const uint8_t *a, size_t na, const uint8_t *c, size_t nc)
{
    uint8_t in[64];
    memset(in, 0, sizeof in);
    memcpy(in, a, na > 32 ? 32 : na);
    if (c) memcpy(in + 32, c, nc > 32 ? 32 : nc);
    bc_sha256(in, sizeof in, b->seed);
    b->ctr = 0;
    bc_wipe(in, sizeof in);
}

/* ---- X25519 -------------------------------------------------------------------------------------- */

/* out = X25519(priv, point) with point given as 32 little-endian bytes (NULL: the base point 9): 0; -1 when the point
 * is refused (low order, or an all-zero result); -2 on an internal error (such as an allocation failure) */
static int x25519_mul(uint8_t out[32], const uint8_t priv[32], const uint8_t *point)
{
    mbedtls_ecp_group grp;
    mbedtls_ecp_keypair key;
    mbedtls_ecp_point P, R;
    blind_t bl;
    int ok = 0, refused = 0, rc;
    mbedtls_ecp_group_init(&grp);
    mbedtls_ecp_keypair_init(&key);
    mbedtls_ecp_point_init(&P);
    mbedtls_ecp_point_init(&R);
    blind_init(&bl, priv, 32, point, point ? 32 : 0);
    if (mbedtls_ecp_group_load(&grp, MBEDTLS_ECP_DP_CURVE25519) != 0) goto done;
    if (mbedtls_ecp_read_key(MBEDTLS_ECP_DP_CURVE25519, &key, priv, 32) != 0) goto done;   /* clamps the scalar */
    if (point) {
        if (mbedtls_ecp_point_read_binary(&grp, &P, point, 32) != 0) goto done;              /* masks bit 255 */
        if ((rc = mbedtls_ecp_check_pubkey(&grp, &P)) != 0) {                                 /* low-order points */
            refused = rc == MBEDTLS_ERR_ECP_INVALID_KEY;                                         /* else: allocation */
            goto done;
        }
    } else if (mbedtls_ecp_copy(&P, &grp.G) != 0) {
        goto done;
    }
    if ((rc = mbedtls_ecp_mul(&grp, &R, &key.MBEDTLS_PRIVATE(d), &P, blind_rng, &bl)) != 0) {
        refused = rc == MBEDTLS_ERR_ECP_INVALID_KEY;
        goto done;
    }
    if (mbedtls_mpi_write_binary_le(&R.MBEDTLS_PRIVATE(X), out, 32) != 0) goto done;
    {
        uint8_t z = 0;   /* an all-zero result: refused */
        for (int i = 0; i < 32; ++i) z = (uint8_t)(z | out[i]);
        ok = z != 0;
        refused = !ok;
    }
done:
    mbedtls_ecp_point_free(&R);
    mbedtls_ecp_point_free(&P);
    mbedtls_ecp_keypair_free(&key);
    mbedtls_ecp_group_free(&grp);
    bc_wipe(&bl, sizeof bl);
    if (!ok) bc_wipe(out, 32);
    return ok ? 0 : refused ? -1 : -2;
}

int bc_x25519_public(const uint8_t priv[32], uint8_t pub[32]) { return x25519_mul(pub, priv, NULL); }

int bc_x25519_keypair(bc_rand_fn rand, void *rand_user, uint8_t priv[32], uint8_t pub[32])
{
    rand(rand_user, priv, 32);
    if (bc_x25519_public(priv, pub) != 0) {
        bc_wipe(priv, 32);
        return -1;
    }
    return 0;
}

int bc_x25519(uint8_t out[32], const uint8_t priv[32], const uint8_t peer[32]) { return x25519_mul(out, priv, peer); }

/* ---- SHA-256, HMAC, HKDF --------------------------------------------------------------------------- */

void bc_sha256(const uint8_t *in, size_t n, uint8_t out[32]) { mbedtls_sha256(in, n, out, 0); }

void bc_hmac_sha256(const uint8_t *key, size_t key_len, const uint8_t *in, size_t n, uint8_t out[32])
{
    if (mbedtls_md_hmac(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), key, key_len, in, n, out) != 0) memset(out, 0, 32);
}

int bc_hkdf_sha256(const uint8_t *salt, size_t salt_len, const uint8_t *ikm, size_t ikm_len, const uint8_t *info, size_t info_len,
                   uint8_t *out, size_t len)
{
    static const uint8_t ZERO[32] = {0};
    const mbedtls_md_info_t *md = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (!md || len > 255u * 32u) return -1;
    uint8_t prk[32], t[32];
    if (!salt || !salt_len) {
        salt = ZERO;
        salt_len = sizeof ZERO;
    }
    if (mbedtls_md_hmac(md, salt, salt_len, ikm, ikm_len, prk) != 0) return -1;
    mbedtls_md_context_t ctx;
    mbedtls_md_init(&ctx);
    int rc = mbedtls_md_setup(&ctx, md, 1);
    size_t done = 0, t_len = 0;
    for (uint8_t i = 1; rc == 0 && done < len; ++i) {
        rc = mbedtls_md_hmac_starts(&ctx, prk, sizeof prk);
        if (!rc && t_len) rc = mbedtls_md_hmac_update(&ctx, t, t_len);
        if (!rc && info_len) rc = mbedtls_md_hmac_update(&ctx, info, info_len);
        if (!rc) rc = mbedtls_md_hmac_update(&ctx, &i, 1);
        if (!rc) rc = mbedtls_md_hmac_finish(&ctx, t);
        t_len = sizeof t;
        const size_t k = len - done < 32 ? len - done : 32;
        if (!rc) memcpy(out + done, t, k);
        done += k;
    }
    mbedtls_md_free(&ctx);
    bc_wipe(prk, sizeof prk);
    bc_wipe(t, sizeof t);
    if (rc) bc_wipe(out, len);
    return rc ? -1 : 0;
}

/* ---- AES-128-GCM ----------------------------------------------------------------------------------- */
/* the context on the heap: the NimBLE host task (RX open) has a 4 KB stack */

int bc_gcm_seal(const uint8_t key[16], const uint8_t nonce[12], const uint8_t *aad, size_t aad_len, const uint8_t *in, size_t n,
                uint8_t *out, uint8_t tag[16])
{
    mbedtls_gcm_context *g = (mbedtls_gcm_context *)calloc(1, sizeof *g);
    if (!g) return -1;
    mbedtls_gcm_init(g);
    int rc = mbedtls_gcm_setkey(g, MBEDTLS_CIPHER_ID_AES, key, 128);
    if (!rc) rc = mbedtls_gcm_crypt_and_tag(g, MBEDTLS_GCM_ENCRYPT, n, nonce, 12, aad, aad_len, in, out, 16, tag);
    mbedtls_gcm_free(g);
    free(g);
    return rc ? -1 : 0;
}

int bc_gcm_open(const uint8_t key[16], const uint8_t nonce[12], const uint8_t *aad, size_t aad_len, const uint8_t *in, size_t n,
                const uint8_t tag[16], uint8_t *out)
{
    mbedtls_gcm_context *g = (mbedtls_gcm_context *)calloc(1, sizeof *g);
    if (!g) return -1;
    mbedtls_gcm_init(g);
    int rc = mbedtls_gcm_setkey(g, MBEDTLS_CIPHER_ID_AES, key, 128);
    if (!rc) rc = mbedtls_gcm_auth_decrypt(g, n, nonce, 12, aad, aad_len, tag, 16, in, out);
    mbedtls_gcm_free(g);
    free(g);
    if (rc) bc_wipe(out, n);
    return rc ? -1 : 0;
}
