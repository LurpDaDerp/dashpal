/* The DashPal's pairing code in eFuse (docs/BLE_PROTOCOL.md section 2, "Pairing code"): BLOCK_USR_DATA (BLOCK3) bytes 0-23
 * hold "DPK1", the 16-byte code and a CRC-32 (ble_auth_label_parse / ble_auth_label_build), burned once by
 * "ble keygen confirm" and then write-protected.  Device only (esp_efuse). */
#ifndef BLE_LABEL_H
#define BLE_LABEL_H

#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* the whole block (32 bytes, bits 0-255) */
esp_err_t ble_label_read(uint8_t out[32]);
/* 1 when the block is write-protected (WR_DIS bit 22, which also covers the unused custom-MAC field) */
int ble_label_write_protected(void);
/* One batch: bytes 0-23 of the block (192 bits) and its write protection, then commit.  BLOCK3 is Reed-Solomon coded: it can
 * be written once only. */
esp_err_t ble_label_burn(const uint8_t blk[24]);

#ifdef __cplusplus
}
#endif
#endif
