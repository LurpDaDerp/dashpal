/* Per-frame landmark features for the C rule engine: the twin of dms/features.py
 * (FrameFeatures / compute_features / head_angles).  NaN marks a quantity that could not be
 * computed; ``face_present`` 0 means every field is undefined. */
#ifndef DMS_FEATURES_H
#define DMS_FEATURES_H

#include <stddef.h>
#include "gaze_inputs.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double t;
    int face_present;
    float ear_right, ear_left;
    float ear;            /* mean over the eyes the far-eye gate still reads (visibility >= 0.5) */
    float ear_near;       /* the near eye alone once the far eye's corner width < near_ratio of the near eye's */
    float mar;
    float iris_x_in_eye;
    float iris_y_in_aperture;
    float aperture;
    float stats[4];
    float vis_right, vis_left;
    float in_frame_fraction;
    float eye_center[2];  /* frame-width units */
    float iod;            /* frame widths */
    int has_head;         /* 1 when a head rotation was given */
    float head_dir[3];    /* stored-convention face-forward unit vector */
    float head_yaw, head_pitch, head_roll;   /* degrees; roll = atan2(-R01, R11) */
} dms_features_t;

/* The features of a frame without a face (everything NaN, face_present 0). */
void dms_features_empty(double t, dms_features_t *f);

/* Features from already-computed gaze inputs (gaze_inputs_compute) and the optional head
 * rotation (row-major 3 x 3, NULL = none). */
void dms_features_from_inputs(double t, const gaze_inputs_t *in, const float *rotation, float near_ratio, dms_features_t *f);

/* Landmarks -> inputs (into ``scratch``) -> features.  Returns 0, or -1 when the interocular
 * distance is degenerate (``f`` is then the empty features). */
int dms_features_compute(double t, const float *landmarks, int width, int height, float focal_scale,
                         const float *rotation, gaze_inputs_t *scratch, dms_features_t *f);

size_t dms_features_sizeof(void);   /* sizeof(dms_features_t), for ctypes mirrors */
/* (head_dir, yaw, pitch, roll) of the auxiliary rotation (features.head_angles). */
void dms_head_angles(const float rotation[9], float head_dir[3], float *yaw, float *pitch, float *roll);

#ifdef __cplusplus
}
#endif
#endif /* DMS_FEATURES_H */
