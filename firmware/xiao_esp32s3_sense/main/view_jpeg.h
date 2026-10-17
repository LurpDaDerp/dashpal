/* The setup's aiming picture encoder (docs/BLE_PROTOCOL.md section 3.5): a camera frame offered by the back end becomes a
 * 160 x 120 grey box-mean downscale in PSRAM, which a low-priority task on core 0 encodes into a grey JPEG (esp32-camera's
 * fmt2jpg_cb, its buffers in PSRAM) and hands to the Bluetooth link (ble_gatt_view_put).  Its quality adapts toward 3 KB.
 * Nothing is stored or logged: both buffers are zeroed when the stream stops (view_jpeg_wipe) and after every image the link
 * did not take (dropped, or offered by a stream that stopped meanwhile). */
#ifndef VIEW_JPEG_H
#define VIEW_JPEG_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The PSRAM buffers and the encoder task (PSRAM stack, APP_VIEW_CORE, APP_VIEW_TASK_PRIORITY), once: 0, or -1 (the stream
 * then refuses with reason memory) */
int view_jpeg_init(void);
bool view_jpeg_ready(void);
/* The back end, non-blocking: when the encoder is idle, downscale this big-endian RGB565 frame and wake it with token (the
 * view core's); false when busy or not set up (the caller gives the token back empty) */
bool view_jpeg_offer(const uint8_t *rgb565_be, int w, int h, uint32_t token);
/* The stream stopped: wait at most 100 ms for the encoder to finish, then zero both buffers (or have the encoder zero them
 * when it finishes) and start the next stream at the first quality again */
void view_jpeg_wipe(void);

#ifdef __cplusplus
}
#endif
#endif
