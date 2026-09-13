#include "gaze_inputs.h"
#include "dms_math.h"

#define X(p, i) ((p)[(i) * 3 + 0])
#define Y(p, i) ((p)[(i) * 3 + 1])
#define Z(p, i) ((p)[(i) * 3 + 2])

static float dist2d(const float *c, int a, int b)
{
    float dx = X(c, a) - X(c, b), dy = Y(c, a) - Y(c, b);
    return sqrtf(dx * dx + dy * dy);
}

/* Eye-local frame of one eye: centre = corner midpoint, u along the corners (a -> b), v = u rotated
 * +90 degrees; returns the corner width.  Matches geometry.row_statistics of the demo. */
static float eye_frame(const float *c, int a, int b, float centre[2], float u[2], float v[2])
{
    centre[0] = 0.5f * (X(c, a) + X(c, b));
    centre[1] = 0.5f * (Y(c, a) + Y(c, b));
    u[0] = X(c, b) - X(c, a);
    u[1] = Y(c, b) - Y(c, a);
    float width = sqrtf(u[0] * u[0] + u[1] * u[1]);
    float w = width < 1e-9f ? 1e-9f : width;
    u[0] /= w; u[1] /= w;
    v[0] = -u[1]; v[1] = u[0];
    return w;
}

static float along(const float *c, int i, const float centre[2], const float axis[2], float width, float sign)
{
    return ((X(c, i) - centre[0]) * axis[0] + (Y(c, i) - centre[1]) * axis[1]) / width * sign;
}

void gaze_inputs_row_statistics(const float *c, float stats[4])
{
    static const int eyes[2][5] = {{MP_RIGHT_OUTER, MP_RIGHT_INNER, 468, 159, 145}, {MP_LEFT_OUTER, MP_LEFT_INNER, 473, 386, 374}};
    static const int brows[2] = {105, 334};
    static const float signs[2] = {1.0f, -1.0f};
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < 2; ++e) {
        float centre[2], u[2], v[2];
        float width = eye_frame(c, eyes[e][0], eyes[e][1], centre, u, v);
        float up = along(c, eyes[e][3], centre, v, width, signs[e]);
        float lo = along(c, eyes[e][4], centre, v, width, signs[e]);
        float ir = along(c, eyes[e][2], centre, v, width, signs[e]);
        float br = along(c, brows[e], centre, v, width, signs[e]);
        out[0] += fabsf(up - lo);
        out[1] += ir - 0.5f * (up + lo);
        out[2] += up;
        out[3] += br;
    }
    for (int k = 0; k < 4; ++k) stats[k] = 0.5f * out[k];
}

static float ear6(const float *c, int p1, int p2, int p3, int p4, int p5, int p6)
{
    float h = 2.0f * dist2d(c, p1, p4);
    if (h < 1e-9f) h = 1e-9f;
    return (dist2d(c, p2, p6) + dist2d(c, p3, p5)) / h;
}

int gaze_inputs_compute(const float *lm, int width, int height, float focal_scale, gaze_inputs_t *out)
{
    const float ratio = (float)height / (float)width;
    float *c = out->cloud;
    /* aspect correction: (x/W, y/H, z/W) -> all axes in frame widths */
    for (int i = 0; i < MP_NUM_LANDMARKS; ++i) {
        X(c, i) = X(lm, i);
        Y(c, i) = Y(lm, i) * ratio;
        Z(c, i) = Z(lm, i);
    }
    float cx = 0.5f * (X(c, MP_RIGHT_OUTER) + X(c, MP_LEFT_OUTER));
    float cy = 0.5f * (Y(c, MP_RIGHT_OUTER) + Y(c, MP_LEFT_OUTER));
    float cz = 0.5f * (Z(c, MP_RIGHT_OUTER) + Z(c, MP_LEFT_OUTER));
    float iod = dist2d(c, MP_RIGHT_OUTER, MP_LEFT_OUTER);
    if (!(iod > 1e-8f) || !(focal_scale > 0.0f)) return -1;
    out->eye_center_x = cx;
    out->eye_center_y = cy;
    out->iod = iod;
    out->context[0] = (cx - 0.5f) / focal_scale;
    out->context[1] = (cy - 0.5f * ratio) / focal_scale;
    out->context[2] = iod / focal_scale;
    int inside = 0;
    for (int i = 0; i < MP_NUM_LANDMARKS; ++i) {
        float x = X(lm, i), y = Y(lm, i);
        int ok = (x >= 0.0f && x <= 1.0f && y >= 0.0f && y <= 1.0f);
        out->validity[i] = ok ? 1.0f : 0.0f;
        inside += ok;
        X(c, i) = (X(c, i) - cx) / iod;
        Y(c, i) = (Y(c, i) - cy) / iod;
        Z(c, i) = (Z(c, i) - cz) / iod;
    }
    out->in_frame_count = inside;
    gaze_inputs_row_statistics(c, out->stats);
    /* far-eye gate visibilities (features.eye_visibility_gate) */
    float wr = dist2d(c, MP_RIGHT_OUTER, MP_RIGHT_INNER);
    float wl = dist2d(c, MP_LEFT_OUTER, MP_LEFT_INNER);
    if (wr < 1e-6f) wr = 1e-6f;
    if (wl < 1e-6f) wl = 1e-6f;
    const float low = 0.45f, span = 0.65f - 0.45f;
    if (wr < 1e-8f || wl < 1e-8f) {        /* a degenerate eye is not visible (gaze_inputs.eye_visibility) */
        out->vis_right = out->vis_left = 0.0f;
    } else {
        out->vis_right = dms_clampf((wr / wl - low) / span, 0.0f, 1.0f);
        out->vis_left = dms_clampf((wl / wr - low) / span, 0.0f, 1.0f);
    }
    /* lateral iris cue: iris centre along the eye axis (outer -> inner corner), left eye sign flipped */
    {
        float centre[2], u[2], v[2], acc = 0.0f;
        float w = eye_frame(c, MP_RIGHT_OUTER, MP_RIGHT_INNER, centre, u, v);
        acc += along(c, MP_RIGHT_IRIS_CENTER, centre, u, w, 1.0f);
        w = eye_frame(c, MP_LEFT_OUTER, MP_LEFT_INNER, centre, u, v);
        acc += along(c, MP_LEFT_IRIS_CENTER, centre, u, w, -1.0f);
        out->iris_x_in_eye = 0.5f * acc;
    }
    out->ear_right = ear6(c, 33, 160, 158, 133, 153, 144);
    out->ear_left = ear6(c, 362, 385, 387, 263, 373, 380);
    {
        float w = dist2d(c, 78, 308);
        if (w < 1e-9f) w = 1e-9f;
        out->mar = dist2d(c, 13, 14) / w;
    }
    return 0;
}

void gaze_inputs_full_context(const gaze_inputs_t *in, const float stat_median[4], float context7[7])
{
    context7[0] = in->context[0];
    context7[1] = in->context[1];
    context7[2] = in->context[2];
    for (int k = 0; k < 4; ++k) context7[3 + k] = stat_median[k];
}

void head_direction_from_rotation(const float r[9], float d[3])
{
    /* (M R M) e_z with M = diag(1, 1, -1): column 2 of R with the first two rows negated */
    float v[3] = {-r[2], -r[5], r[8]};
    dms_normalize3(v, d);
}
