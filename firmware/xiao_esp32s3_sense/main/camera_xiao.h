#ifndef CAMERA_XIAO_H
#define CAMERA_XIAO_H
#include "esp_camera.h"
#ifdef __cplusplus
extern "C" {
#endif
int camera_xiao_init(void);
/* The camera's DMA writes each frame straight into PSRAM and loses bytes (rows shifted, false
 * colours) whenever PSRAM, or the flash on the same bus, is busy for long: the models, a JPEG
 * encode, a flash write.  The pipeline task holds this lock while the camera captures; the other
 * heavy PSRAM / flash work (the storage writer, the clip and viewer JPEG encoders) holds it while it
 * runs, so the two never overlap.  camera_quiet_init() first, before any of those tasks start. */
void camera_quiet_init(void);
void camera_quiet_lock(void);
void camera_quiet_unlock(void);
/* Blocks until a frame whose capture began at or after not_before_us (esp_timer time) is complete,
 * skipping older ones, and copies it into dst (dst->buf: APP_FRAME_W x APP_FRAME_H RGB565; the
 * other fields are set).  The camera buffer goes straight back to the driver.  0, or -1 (timeout,
 * unexpected frame). */
int camera_xiao_capture_into(camera_fb_t *dst, int64_t not_before_us);
#ifdef __cplusplus
}
#endif
#endif
