#ifndef CAMERA_XIAO_H
#define CAMERA_XIAO_H
#include "esp_camera.h"
#ifdef __cplusplus
extern "C" {
#endif
int camera_xiao_init(void);
/* Blocks until a frame is available; the caller returns it with esp_camera_fb_return(). */
camera_fb_t *camera_xiao_capture(void);
#ifdef __cplusplus
}
#endif
#endif
