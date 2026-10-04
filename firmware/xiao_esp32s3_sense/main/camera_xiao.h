/* The camera (esp32-camera, the project's patched copy in ../components/esp32-camera).
 *
 * The LCD_CAM DMA writes into a 30 KB ring in internal RAM and the driver's copy task (core 0,
 * high priority) moves each 12-line half into the PSRAM frame buffer: CPU writes go through the
 * cache, so PSRAM / flash traffic from the models, the JPEG encoders and the storage writer can no
 * longer make the camera lose bytes (they did with CONFIG_CAMERA_PSRAM_DMA, where the DMA wrote
 * PSRAM directly).  A copy the DMA overtook drops the frame; a stall the ISR notices abandons it.
 * The camera captures continuously; the newest complete frame waits for the pipeline, a newer one
 * replaces it (app_config.h APP_CAM_FB_COUNT). */
#ifndef CAMERA_XIAO_H
#define CAMERA_XIAO_H
#include <stdint.h>
#include "esp_camera.h"
#ifdef __cplusplus
extern "C" {
#endif
int camera_xiao_init(void);
/* Blocks until a complete frame the caller has not had yet is available and returns it (the newest:
 * older ones were replaced).  The caller owns the buffer until camera_xiao_release; it may hold up
 * to APP_CAM_FB_COUNT - 2 at a time without the camera ever stopping.  NULL on a timeout /
 * unexpected frame. */
camera_fb_t *camera_xiao_grab(void);
void camera_xiao_release(camera_fb_t *fb);
/* frames the driver dropped since boot: ISR event overflows (copy task stalled), copies the DMA
 * overtook, wrong-size frames, captures that waited for a free buffer */
void camera_xiao_drops(uint32_t out[4]);
#ifdef __cplusplus
}
#endif
#endif
