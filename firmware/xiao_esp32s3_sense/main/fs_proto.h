/* Framing helpers of the USB file console (console_fs.c): zlib-compatible CRC-32, RFC 4648 base64
 * and the relative-path check.  Pure C99: host-tested (tests/test_fw_console.py) against Python's
 * zlib / base64, which tools/dms_device.py uses on the other end. */
#ifndef FS_PROTO_H
#define FS_PROTO_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* crc = 0 to start; feed chunks by passing the previous result (zlib.crc32 semantics) */
uint32_t fsp_crc32(uint32_t crc, const void *data, size_t n);
/* out needs 4 * ceil(n / 3) + 1 bytes; returns the characters written (NUL-terminated) */
size_t fsp_b64_encode(const uint8_t *in, size_t n, char *out);
/* returns the decoded byte count, or -1 on a bad character / length or when it exceeds cap */
int fsp_b64_decode(const char *in, size_t len, uint8_t *out, size_t cap);
/* 1 when rel is a safe path below the storage root: [A-Za-z0-9._-] segments separated by '/', no
 * empty, "." or ".." segment, at most 96 characters (a leading '/' is allowed and ignored) */
int fsp_path_ok(const char *rel);

#ifdef __cplusplus
}
#endif
#endif
