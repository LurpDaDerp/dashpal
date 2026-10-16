/* ble selftest's known answers (ble_selftest.h).  The v2 values are tests/ble_vectors.json "v2"; tests/test_ble_auth.py
 * checks that every string below is the vector file's. */
#include "ble_selftest.h"

#include <stdint.h>
#include <string.h>

#include "ble_auth.h"
#include "ble_crypto.h"

/* RFC 7748 section 6.1 */
#define X_ALICE_PRIV "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
#define X_BOB_PUB "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
#define X_SHARED "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
/* RFC 4231 case 2 */
#define HMAC_OUT "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
/* RFC 5869 case 1 */
#define HKDF_OKM "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
/* McGrew-Viega GCM test case 4 (AES-128) */
#define GCM_KEY "feffe9928665731c6d6a8f9467308308"
#define GCM_IV "cafebabefacedbaddecaf888"
#define GCM_AAD "feedfacedeadbeeffeedfacedeadbeefabaddad2"
#define GCM_PT "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"
#define GCM_CT "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
#define GCM_TAG "5bc94fbc3221a5db94fae95ae7121a47"
/* tests/ble_vectors.json v2 */
#define V2_S "000102030405060708090a0b0c0d0e0f"
#define V2_MAC "f412fa0c9e01"
#define V2_NC "606162636465666768696a6b6c6d6e6f"
#define V2_PAIR_REQ                                                                                                                    \
    "10020102030405060708000000000000000000000000000000000000000000000000358072d6365880d1aeea329adf9121383851ed21a28e3b75e965d0d2cd1662" \
    "54707172737475767778797a7b7c7d7e7fb3556a709c090138009bfeba75301302"
#define V2_B_PRIV "404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f"
#define V2_B_PUB "79a631eede1bf9c98f12032cdeadd0e7a079398fc786b88cc846ec89af85a51a"
#define V2_ND "808182838485868788898a8b8c8d8e8f"
#define V2_K_PAIR "cdc0ef2bf9ebc52c8afdc364d3ef3a92814a8fb0dfee709d7ea1389a89719bb5"
#define V2_PROOF_D "75587892f78eb05aacf4b5b8cb4b732f"
#define V2_ID_P "0102030405060708"
#define V2_NP "707172737475767778797a7b7c7d7e7f"
#define V2_K_DP "61a09d074be4b817e041545a87a6a28f"
#define V2_K_PD "5a2cdea5baad3e127df6903778c9b12f"
#define V2_SEALED_PLAIN "0101b979379e2a0000000000000040e20100"
#define V2_SEALED_WIRE "00000000d8118bd6c37da2f430b5ba2e70f97359f450956d1e2571e35943e5096f3ca3ed3c43"
#define V2_CODE_TEXT "000G-40R4-0M30-E209-185G-R38E-1W60"

static int nib(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; }

/* hex into out (exactly n bytes): 0, or -1 */
static int unhex(const char *s, uint8_t *out, size_t n)
{
    if (strlen(s) != 2 * n) return -1;
    for (size_t i = 0; i < n; ++i) {
        const int a = nib(s[2 * i]), b = nib(s[2 * i + 1]);
        if (a < 0 || b < 0) return -1;
        out[i] = (uint8_t)(a << 4 | b);
    }
    return 0;
}

static int same(const uint8_t *got, const char *want, size_t n)
{
    uint8_t w[128];
    return n <= sizeof w && unhex(want, w, n) == 0 && memcmp(got, w, n) == 0;
}

const char *ble_selftest_vectors(void)
{
    uint8_t a[64], b[64], c[64], d[64], e[128];
    /* X25519 */
    unhex(X_ALICE_PRIV, a, 32);
    unhex(X_BOB_PUB, b, 32);
    if (bc_x25519(c, a, b) != 0 || !same(c, X_SHARED, 32)) return "x25519";
    /* HMAC-SHA-256 */
    bc_hmac_sha256((const uint8_t *)"Jefe", 4, (const uint8_t *)"what do ya want for nothing?", 28, c);
    if (!same(c, HMAC_OUT, 32)) return "hmac";
    /* HKDF-SHA-256 */
    uint8_t salt[13], info[10], ikm[22];
    for (int i = 0; i < 13; ++i) salt[i] = (uint8_t)i;
    for (int i = 0; i < 10; ++i) info[i] = (uint8_t)(0xF0 + i);
    memset(ikm, 0x0B, sizeof ikm);
    if (bc_hkdf_sha256(salt, sizeof salt, ikm, sizeof ikm, info, sizeof info, e, 42) != 0 || !same(e, HKDF_OKM, 42)) return "hkdf";
    /* AES-128-GCM, both ways */
    uint8_t key[16], iv[12], aad[20], pt[60], tag[16];
    unhex(GCM_KEY, key, 16);
    unhex(GCM_IV, iv, 12);
    unhex(GCM_AAD, aad, 20);
    unhex(GCM_PT, pt, 60);
    if (bc_gcm_seal(key, iv, aad, 20, pt, 60, e, tag) != 0 || !same(e, GCM_CT, 60) || !same(tag, GCM_TAG, 16)) return "gcm_seal";
    if (bc_gcm_open(key, iv, aad, 20, e, 60, tag, e) != 0 || memcmp(e, pt, 60) != 0) return "gcm_open";
    tag[0] ^= 1;
    if (bc_gcm_open(key, iv, aad, 20, pt, 60, tag, e) == 0) return "gcm_bad_tag";
    /* the v2 pairing: the dashcam's keys and proof */
    uint8_t S[16], mac[6], nc[16], req[BLE_AUTH_PAIR_REQ_LEN], nd[16];
    unhex(V2_S, S, 16);
    unhex(V2_MAC, mac, 6);
    unhex(V2_NC, nc, 16);
    unhex(V2_ND, nd, 16);
    if (unhex(V2_PAIR_REQ, req, sizeof req) != 0) return "v2_pair_req";
    unhex(V2_B_PRIV, a, 32);
    if (bc_x25519_public(a, b) != 0 || !same(b, V2_B_PUB, 32)) return "v2_pair_B";
    uint8_t z[32], t[32], kp[32], kc[32], pd[16], pp[16];
    ble_auth_pair_tag(S, mac, nc, req, pd);
    if (memcmp(pd, req + 82, 16) != 0) return "v2_pair_tag";
    if (ble_auth_pair_keys(S, mac, nc, req, a, b, nd, z, t, kp, kc, pd, pp) != 0 || !same(kp, V2_K_PAIR, 32) || !same(pd, V2_PROOF_D, 16))
        return "v2_pair_keys";
    /* the v2 session keys */
    uint8_t id[8], np[16], kdp[16], kpd[16];
    unhex(V2_ID_P, id, 8);
    unhex(V2_NP, np, 16);
    ble_auth_session_keys(kp, mac, id, np, nd, t, kdp, kpd, kc, pd, pp);
    if (!same(kdp, V2_K_DP, 16) || !same(kpd, V2_K_PD, 16)) return "v2_session_keys";
    /* a sealed frame, both ways */
    uint8_t plain[18];
    unhex(V2_SEALED_PLAIN, plain, sizeof plain);
    if (ble_auth_seal_raw(kdp, 0x01, 0, plain, sizeof plain, e) != (int)sizeof plain + 20 || !same(e, V2_SEALED_WIRE, sizeof plain + 20))
        return "v2_sealed";
    uint32_t ctr = 1;
    if (ble_auth_open_raw(kdp, 0x01, e, sizeof plain + 20, d, &ctr) != (int)sizeof plain || memcmp(d, plain, sizeof plain) != 0 || ctr != 0)
        return "v2_opened";
    /* the code text */
    char text[BLE_AUTH_CODE_TEXT_LEN];
    ble_auth_code_text(S, BLE_AUTH_KIND_LABEL, 1, text);
    if (strcmp(text, V2_CODE_TEXT) != 0) return "v2_code_text";
    bc_wipe(a, sizeof a);
    bc_wipe(kp, sizeof kp);
    return NULL;
}
