/* MediaPipe normalized landmarks -> the gaze network's inputs and the landmark-derived
 * driver-monitoring features (docs/DESIGN.md sections 2 and 4).  Pure functions, no state. */
#ifndef GAZE_INPUTS_H
#define GAZE_INPUTS_H

#include <stdint.h>
#include "mp_topology.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* --- network inputs --- */
    float cloud[MP_NUM_LANDMARKS * 3];  /* weak3d: aspect-corrected, eye-midpoint centred, unit 2-D interocular */
    float context[3];                   /* ray_x, ray_y, iod / focal (principal point at the frame centre) */
    float validity[MP_NUM_LANDMARKS];   /* 1 = inside the frame, 0 = outside */
    float stats[4];                     /* per-frame subject statistics: aperture, iris_y_in_aperture, upper_lid_v, brow_v */
    /* --- rule features --- */
    float iris_x_in_eye;    /* signed lateral eye-in-head cue, corner widths, + = irises displaced toward image right (mean of both eyes) */
    float ear_right;        /* 6-point eye aspect ratios on the cloud */
    float ear_left;
    float mar;              /* mouth aspect ratio |13-14| / |78-308| */
    float vis_right;        /* far-eye gate visibilities (1 = fully read, 0 = off) */
    float vis_left;
    float eye_center_x;     /* eye midpoint, aspect-corrected frame units (width = 1, y in [0, H/W]) */
    float eye_center_y;
    float iod;              /* projected interocular distance, frame widths */
    int in_frame_count;     /* landmarks with validity 1 */
} gaze_inputs_t;

/* landmarks: 478 x (x/W, y/H, z/W) as MediaPipe emits them.  Returns 0, or -1 when the
 * interocular distance is degenerate (the frame must be dropped). */
int gaze_inputs_compute(const float *landmarks, int width, int height, float focal_scale, gaze_inputs_t *out);

/* The 7-wide network context: the camera scalars plus the driver's running median of the
 * four statistics (raw units; pass the training-population mean until the median exists). */
void gaze_inputs_full_context(const gaze_inputs_t *in, const float stat_median[4], float context7[7]);

/* Face-forward unit vector (stored convention) of the auxiliary head rotation R (row-major 3x3). */
void head_direction_from_rotation(const float rotation[9], float direction[3]);

/* Per-frame statistics of a weak3d cloud alone (the same four numbers as gaze_inputs_t.stats). */
void gaze_inputs_row_statistics(const float *cloud, float stats[4]);

#ifdef __cplusplus
}
#endif

#endif /* GAZE_INPUTS_H */
