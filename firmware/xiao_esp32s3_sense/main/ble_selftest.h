/* "ble selftest"'s known-answer part (docs/BLE_PROTOCOL.md section 8): the link's cryptography against published test
 * values (RFC 7748, RFC 4231, RFC 5869, the McGrew-Viega GCM case 4) and the shared v2 vectors (tests/ble_vectors.json
 * "v2": the pairing's keys and proof, the session keys, a sealed frame, the code text), compiled in.  Pure C99: the host
 * tests run the same function (tests/test_ble_auth.py), the device adds the timings (ble_gatt_selftest_json). */
#ifndef BLE_SELFTEST_H
#define BLE_SELFTEST_H

#ifdef __cplusplus
extern "C" {
#endif

/* NULL when every check passes, else the name of the first one that failed */
const char *ble_selftest_vectors(void);

#ifdef __cplusplus
}
#endif
#endif
