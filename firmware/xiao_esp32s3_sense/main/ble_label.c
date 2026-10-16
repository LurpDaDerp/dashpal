/* The pairing code in eFuse BLOCK_USR_DATA (ble_label.h). */
#include "ble_label.h"

#include "esp_efuse.h"
#include "esp_efuse_table.h"

esp_err_t ble_label_read(uint8_t out[32]) { return esp_efuse_read_field_blob(ESP_EFUSE_USER_DATA, out, 256); }

int ble_label_write_protected(void) { return esp_efuse_read_field_bit(ESP_EFUSE_WR_DIS_BLOCK_USR_DATA) ? 1 : 0; }

esp_err_t ble_label_burn(const uint8_t blk[24])
{
    esp_err_t e = esp_efuse_batch_write_begin();
    if (e != ESP_OK) return e;
    e = esp_efuse_write_field_blob(ESP_EFUSE_USER_DATA, blk, 192);
    if (e == ESP_OK) e = esp_efuse_set_write_protect(EFUSE_BLK3);
    if (e != ESP_OK) {
        esp_efuse_batch_write_cancel();
        return e;
    }
    return esp_efuse_batch_write_commit();
}
