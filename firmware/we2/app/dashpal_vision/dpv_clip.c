/* Face clipping gate: see dpv_clip.h. */
#include "dpv_clip.h"

#include <math.h>
#include <string.h>

#include "dpv_config.h"

#define CLIP_MESH_N 468   /* face-mesh points (MPG_NUM_MESH): the iris points 468-477 never set the box edge */

/* each eye's 16 contour points, lids and corners (dpv_f4.c k_cont, tools/models/eye/build_data.py EYE_R / EYE_L) */
static const uint16_t k_eye[2][16] = {
    {33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173},
    {263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398},
};

void dpv_clip_default_cfg(dpv_clip_cfg_t *c)
{
    c->gaze[DPV_CLIP_L] = c->gaze[DPV_CLIP_R] = DPV_CLIP_GAZE_LR;
    c->gaze[DPV_CLIP_T] = DPV_CLIP_GAZE_TOP;
    c->gaze[DPV_CLIP_B] = DPV_CLIP_GAZE_BOTTOM;
    c->head[DPV_CLIP_L] = c->head[DPV_CLIP_R] = DPV_CLIP_HEAD_LR;
    c->head[DPV_CLIP_T] = DPV_CLIP_HEAD_TOP;
    c->head[DPV_CLIP_B] = DPV_CLIP_HEAD_BOTTOM;
    c->lid[DPV_CLIP_L] = c->lid[DPV_CLIP_R] = DPV_CLIP_LID_LR;
    c->lid[DPV_CLIP_T] = DPV_CLIP_LID_TOP;
    c->lid[DPV_CLIP_B] = DPV_CLIP_LID_BOTTOM;
    c->hyst = DPV_CLIP_HYST;
    c->shrink = DPV_CLIP_SHRINK;
    c->shrink_exit = DPV_CLIP_SHRINK_EXIT;
    c->shrink_edge = DPV_CLIP_SHRINK_EDGE;
    c->hold_ovh = DPV_CLIP_HOLD_OVH;
    c->hold_ew = DPV_CLIP_HOLD_EW;
    c->hold_min = DPV_CLIP_HOLD_MIN;
}

void dpv_clip_init(dpv_clip_t *s, const dpv_clip_cfg_t *cfg)
{
    memset(s, 0, sizeof(*s));
    if (cfg) s->cfg = *cfg;
    else dpv_clip_default_cfg(&s->cfg);
}

void dpv_clip_reset(dpv_clip_t *s)
{
    s->gaze_on = s->head_on = s->lid_on = s->shrink_on = 0;
    s->hold_n = 0;
    s->held = 0.0f;
    s->resets++;
}

int dpv_clip_box(const float *lm, int n, float box[4])
{
    float x0, y0, x1, y1;
    int i;
    box[0] = box[1] = box[2] = box[3] = NAN;
    if (!lm || n <= 0) return -1;
    x0 = x1 = lm[0];
    y0 = y1 = lm[1];
    for (i = 1; i < n; ++i) {   /* fminf / fmaxf: one VMINNM / VMAXNM each on the Cortex-M55 */
        const float x = lm[3 * i], y = lm[3 * i + 1];
        x0 = fminf(x0, x);
        x1 = fmaxf(x1, x);
        y0 = fminf(y0, y);
        y1 = fmaxf(y1, y);
    }
    /* the pipeline passes tracked landmarks, all finite (mpg_track_landmarks); an infinite point shows in the result, a NaN
     * one is ignored by fminf / fmaxf (unless every point is NaN) */
    if (!(isfinite(x0) && isfinite(x1) && isfinite(y0) && isfinite(y1))) return -1;
    box[0] = x0;
    box[1] = y0;
    box[2] = x1;
    box[3] = y1;
    return 0;
}

void dpv_clip_overhang(const float box[4], float o[4])
{
    const float w = box[2] - box[0], h = box[3] - box[1];
    if (!(w > 0.0f && h > 0.0f) || !isfinite(w) || !isfinite(h)) {
        o[0] = o[1] = o[2] = o[3] = NAN;
        return;
    }
    o[DPV_CLIP_L] = -box[0] / w;
    o[DPV_CLIP_R] = (box[2] - 1.0f) / w;
    o[DPV_CLIP_T] = -box[1] / h;
    o[DPV_CLIP_B] = (box[3] - 1.0f) / h;
}

static int outside(const float *lm, int i)
{
    const float x = lm[3 * i], y = lm[3 * i + 1];
    return !(x >= 0.0f && x < 1.0f && y >= 0.0f && y < 1.0f);
}

uint8_t dpv_clip_iris_out(const float *lm)
{
    uint8_t r = 0;
    int e, k;
    if (!lm) return 0;
    for (e = 0; e < 2; ++e) {
        for (k = 0; k < 16 && outside(lm, k_eye[e][k]); ++k) {
        }
        if (k == 16) r |= (uint8_t)(1u << e);
    }
    return r;
}

/* hysteresis on the per-side overhang: gated while any side is past its cut-off (less hyst once gated) */
static uint8_t ovh_gate(uint8_t on, const float o[4], const float cut[4], float hyst)
{
    const float d = on ? hyst : 0.0f;
    int i;
    for (i = 0; i < 4; ++i)
        if (o[i] > cut[i] - d) return 1;
    return 0;
}

void dpv_clip_step(dpv_clip_t *s, const float box[4], uint8_t iris, dpv_clip_res_t *r)
{
    const dpv_clip_cfg_t *c = &s->cfg;
    float omax;
    int i;
    memset(r, 0, sizeof(*r));
    dpv_clip_overhang(box, r->o);
    if (!isfinite(r->o[0])) {   /* no usable box: nothing to judge, the track's state is stale */
        r->size = NAN;
        dpv_clip_reset(s);
        return;
    }
    r->size = sqrtf((box[2] - box[0]) * (box[3] - box[1]));
    r->iris = iris;
    s->frames++;
    omax = r->o[0];
    for (i = 1; i < 4; ++i)
        if (r->o[i] > omax) omax = r->o[i];
    s->gaze_on = ovh_gate(s->gaze_on, r->o, c->gaze, c->hyst);
    s->head_on = ovh_gate(s->head_on, r->o, c->head, c->hyst);
    s->lid_on = ovh_gate(s->lid_on, r->o, c->lid, c->hyst);
    /* box shrink against the held size, only against an edge */
    if (s->hold_n >= c->hold_min && s->held > 0.0f && omax > -c->shrink_edge) {
        const float ratio = r->size / s->held;
        s->shrink_on = s->shrink_on ? (uint8_t)(ratio < c->shrink_exit) : (uint8_t)(ratio < c->shrink);
    } else {
        s->shrink_on = 0;
    }
    if (omax <= c->hold_ovh && !s->shrink_on) {   /* a clean frame feeds the held size */
        s->held = s->hold_n ? s->held + c->hold_ew * (r->size - s->held) : r->size;
        if (s->hold_n < 255u) s->hold_n++;
    }
    if (s->gaze_on) r->why |= DPV_CLIP_WHY_GAZE;
    if (s->lid_on) r->why |= DPV_CLIP_WHY_LID;
    if (s->head_on) r->why |= DPV_CLIP_WHY_HEAD;
    if (s->shrink_on) r->why |= DPV_CLIP_WHY_SHRINK;
    if (iris) r->why |= DPV_CLIP_WHY_IRIS;
    r->gaze = (uint8_t)(s->gaze_on || s->shrink_on || iris);
    r->lid = (uint8_t)(s->lid_on || iris);
    r->head = s->head_on;
    s->n_gaze += r->gaze;
    s->n_lid += r->lid;
    s->n_head += r->head;
    s->n_shrink += s->shrink_on;
    s->n_iris += iris ? 1u : 0u;
}

void dpv_clip_frame(dpv_clip_t *s, const float *lm, dpv_clip_res_t *r)
{
    float box[4];
    uint8_t iris = 0;
    if (dpv_clip_box(lm, CLIP_MESH_N, box) == 0) iris = dpv_clip_iris_out(lm);
    dpv_clip_step(s, box, iris, r);
}
