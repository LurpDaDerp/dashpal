/* The setup's aim score (the C twin of dms/aim.py; docs/AIM_LIMITS.md): how well the camera is placed to follow the
 * driver's gaze, 0-1, the lowest of five linear ramps (room around the landmark box, face size, head yaw x pitch, roll,
 * face luma; the aim.* settings), with a hint naming what limits it.  It feeds the phone's aiming picture; its placement
 * part (dms_aim_placement, every part but the light) feeds the engine's aim watch through the front end.  C99, no allocation, double arithmetic; tests/test_aim.py holds it to the Python reference. */
#ifndef DMS_AIM_H
#define DMS_AIM_H

#include "dms_config_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* hint codes (the AIM frame's hint byte, docs/BLE_PROTOCOL.md section 3.1) */
enum {
    DMS_AIM_GOOD = 0,
    DMS_AIM_NO_FACE = 1,
    DMS_AIM_EDGE_LEFT = 2,     /* sides of the image as the board sends it */
    DMS_AIM_EDGE_RIGHT = 3,
    DMS_AIM_EDGE_TOP = 4,      /* the board swaps top and bottom when the sensor flips the picture vertically */
    DMS_AIM_EDGE_BOTTOM = 5,
    DMS_AIM_TOO_CLOSE = 6,
    DMS_AIM_TOO_FAR = 7,
    DMS_AIM_CAM_RIGHT = 8,     /* the camera too far to the driver's right (mirrored swaps the sign) */
    DMS_AIM_CAM_LEFT = 9,
    DMS_AIM_CAM_HIGH = 10,
    DMS_AIM_CAM_LOW = 11,
    DMS_AIM_TILTED = 12,
    DMS_AIM_TOO_DARK = 13,
};

typedef struct {
    int face;                  /* a tracked face this frame */
    double x0, x1;             /* the 478-landmark box, frame widths (0 = the image's left edge) */
    double y0, y1;             /* aspect-corrected frame-width units (0 = top, aspect = bottom) */
    double aspect;             /* H / W */
    double iod;                /* outer eye corners, frame widths */
    double yaw, pitch, roll;   /* head pose against the camera, deg (+ yaw = face toward image right, + pitch = up) */
    double luma;               /* mean face luma 0-255, NaN = unknown */
    int mirrored;              /* vehicle.camera_mirrored */
} dms_aim_input_t;

typedef struct {
    double score;              /* 0-1 */
    int hint;                  /* DMS_AIM_* */
    double s_frame, s_size, s_angle, s_roll, s_light;
    int fully_in_frame;        /* s_frame > 0 */
} dms_aim_result_t;

/* The landmark box of 478 x 3 MediaPipe-normalized landmarks (x/W, y/H, z/W): box = {x0, x1, y0 * H/W, y1 * H/W}; all
 * NaN when a coordinate is not finite or lm is NULL. */
void dms_aim_box(const float *lm, int w, int h, double box[4]);
/* The score and its hint (dms/aim.py aim_score). */
void dms_aim_score(const dms_aim_input_t *in, const dms_config_t *cfg, dms_aim_result_t *out);
/* The placement (dms/aim.py aim_placement): the score without its light part - the lowest of frame, size, angle and
 * roll - in *place, and which of them it is in *limit (0 frame, 1 size, 2 angle, 3 roll; the earlier on a tie); NaN and
 * -1 with no face.  The front end's aim_place / aim_limit, the engine's aim watch. */
void dms_aim_placement(const dms_aim_input_t *in, const dms_config_t *cfg, double *place, int *limit);

#ifdef __cplusplus
}
#endif
#endif /* DMS_AIM_H */
