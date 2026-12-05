/* Per-stage CRC-32 of one frame's data (board-vs-twin localisation; DPV_STAGE_DBG builds: the console build and the host
 * library). The pipeline calls dpv_sd_add at each stage while g_dpv_sd.on; each stage's CRC chains every call of that frame
 * (the detector may run more than once), with the byte and call counts. The same portable code runs on the board and in the
 * host twin, so the first stage whose CRC differs is where the two paths part. Not in the default build. */
#ifndef DPV_STAGEDBG_H
#define DPV_STAGEDBG_H

#include <stdint.h>

enum {
    DPV_SD_Y = 0,       /* Y plane as the pipeline reads it (rows of the image width) */
    DPV_SD_UV,          /* U then V planes as read (stride 0: one row) */
    DPV_SD_DET_IN,      /* detector input tensor after the letterbox */
    DPV_SD_DET_OUT,     /* detector raw outputs (regressors, scores) after the Invoke */
    DPV_SD_LMK_IN,      /* landmark input tensor (the crop) just before the Invoke */
    DPV_SD_LMK_OUT,     /* landmark raw outputs (landmarks, presence) after the Invoke */
    DPV_SD_LM,          /* decoded landmarks (float, image pixels) */
    DPV_SD_MEAS,        /* measurement: head yaw, pitch, roll, IOD and the eye openings (float) */
    DPV_SD_GZ_IN,       /* every input tensor of each gaze graph before its Invoke */
    DPV_SD_GZ_OUT,      /* every output tensor of each gaze graph after its Invoke */
    DPV_SD_GAZE,        /* gaze_cam (float x3) */
    DPV_SD_N
};

typedef struct {
    uint8_t on;
    uint32_t crc[DPV_SD_N], bytes[DPV_SD_N], calls[DPV_SD_N];
} dpv_sd_t;

extern dpv_sd_t g_dpv_sd;

void dpv_sd_begin(void);   /* a new frame: every stage cleared (on stays) */
void dpv_sd_add(int stage, const void *p, uint32_t n);
void dpv_sd_add_rows(int stage, const uint8_t *p, int width, int stride, int rows);
const char *dpv_sd_name(int stage);

#endif /* DPV_STAGEDBG_H */
