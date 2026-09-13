#include "dms_features.h"

#include <math.h>
#include <string.h>

#include "dms_math.h"
#include "dms_config_gen.h"

static const float DMS_NAN = NAN;

void dms_features_empty(double t, dms_features_t *f)
{
    memset(f, 0, sizeof *f);
    f->t = t;
    f->face_present = 0;
    f->ear_right = f->ear_left = f->ear = f->ear_near = f->mar = DMS_NAN;
    f->iris_x_in_eye = f->iris_y_in_aperture = f->aperture = DMS_NAN;
    for (int k = 0; k < 4; ++k) f->stats[k] = DMS_NAN;
    f->eye_center[0] = f->eye_center[1] = DMS_NAN;
    f->iod = DMS_NAN;
    f->head_yaw = f->head_pitch = f->head_roll = DMS_NAN;
}

void dms_head_angles(const float rotation[9], float head_dir[3], float *yaw, float *pitch, float *roll)
{
    head_direction_from_rotation(rotation, head_dir);
    dms_vector_to_angles_deg(head_dir, yaw, pitch);
    *roll = DMS_DEG(atan2f(-rotation[1], rotation[4]));
}

void dms_features_from_inputs(double t, const gaze_inputs_t *in, const float *rotation, float near_ratio, dms_features_t *f)
{
    dms_features_empty(t, f);
    f->face_present = 1;
    f->ear_right = in->ear_right;
    f->ear_left = in->ear_left;
    /* mean over the readable eyes (features.compute_features) */
    float sum = 0.0f;
    int n = 0;
    if (in->vis_right >= 0.5f && isfinite(in->ear_right)) { sum += in->ear_right; n++; }
    if (in->vis_left >= 0.5f && isfinite(in->ear_left)) { sum += in->ear_left; n++; }
    f->ear = n ? sum / (float)n : DMS_NAN;
    /* near-eye closure read: corner widths on the cloud's x, y */
    const float *c = in->cloud;
    float wr = hypotf(c[MP_RIGHT_OUTER * 3] - c[MP_RIGHT_INNER * 3], c[MP_RIGHT_OUTER * 3 + 1] - c[MP_RIGHT_INNER * 3 + 1]);
    float wl = hypotf(c[MP_LEFT_OUTER * 3] - c[MP_LEFT_INNER * 3], c[MP_LEFT_OUTER * 3 + 1] - c[MP_LEFT_INNER * 3 + 1]);
    f->ear_near = f->ear;
    if (wr > 1e-8f && wl > 1e-8f) {
        float lo = wr < wl ? wr : wl, hi = wr < wl ? wl : wr;
        if (lo / hi < near_ratio) {
            float near = wr >= wl ? in->ear_right : in->ear_left;
            f->ear_near = isfinite(near) ? near : DMS_NAN;
        }
    }
    f->mar = in->mar;
    f->iris_x_in_eye = in->iris_x_in_eye;
    f->iris_y_in_aperture = in->stats[1];
    f->aperture = in->stats[0];
    for (int k = 0; k < 4; ++k) f->stats[k] = in->stats[k];
    f->vis_right = in->vis_right;
    f->vis_left = in->vis_left;
    f->in_frame_fraction = (float)in->in_frame_count / (float)MP_NUM_LANDMARKS;
    f->eye_center[0] = in->eye_center_x;
    f->eye_center[1] = in->eye_center_y;
    f->iod = in->iod;
    if (rotation) {
        f->has_head = 1;
        dms_head_angles(rotation, f->head_dir, &f->head_yaw, &f->head_pitch, &f->head_roll);
    }
}

int dms_features_compute(double t, const float *landmarks, int width, int height, float focal_scale,
                         const float *rotation, gaze_inputs_t *scratch, dms_features_t *f)
{
    if (gaze_inputs_compute(landmarks, width, height, focal_scale, scratch) != 0) {
        dms_features_empty(t, f);
        return -1;
    }
    dms_features_from_inputs(t, scratch, rotation, DMS_DROWSINESS_EAR_NEAR_RATIO, f);
    return 0;
}

size_t dms_features_sizeof(void) { return sizeof(dms_features_t); }
