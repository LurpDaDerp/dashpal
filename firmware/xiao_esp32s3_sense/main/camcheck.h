/* Camera-frame integrity test ("camcheck N [pattern]" on the console): the sensor switches to a digital
 * test pattern (default: OV3660 "square data", a coloured checkerboard a clean frame repeats bit for
 * bit; see camcheck.c), a reference frame is taken once two
 * consecutive frames agree exactly, and each of the next N live camera frames the pipeline task
 * gets is compared with it pixel by pixel while the models run as usual ("replay on": the models
 * see the stored face frame, the check still sees the camera image).  Any lost, shifted, garbled
 * or byte-swapped data shows up as differing pixels.  A JSON line per corrupted frame (and every
 * 50th), a summary ({"camcheck_done":{...}}); the test pattern goes off at the end.  Test
 * equipment: ~50 ms of core 1 per frame while on (two full-frame PSRAM reads). */
#ifndef CAMCHECK_H
#define CAMCHECK_H

#include "esp_camera.h"

#ifdef __cplusplus
extern "C" {
#endif

void camcheck_request(int frames, int pattern);   /* console task; pattern: OV3660 register 0x503D value (0: the default 0x82) */
int camcheck_active(void);
void camcheck_frame(const camera_fb_t *fb);   /* pipeline task, on each live camera frame */

#ifdef __cplusplus
}
#endif
#endif
