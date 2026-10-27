/* The setup's aim score (dms_aim.h; dms/aim.py is the reference). */
#include "dms_aim.h"

#include <math.h>
#include <string.h>

#define AIM_LANDMARKS 478

/* 0 at bad, 1 at good, linear between and clamped (bad may lie above good); NaN gives 0 */
static double ramp(double v, double bad, double good)
{
    if (!isfinite(v)) return 0.0;
    const double r = (v - bad) / (good - bad);
    return r < 0.0 ? 0.0 : r > 1.0 ? 1.0 : r;
}

void dms_aim_box(const float *lm, int w, int h, double box[4])
{
    box[0] = box[1] = box[2] = box[3] = NAN;
    if (!lm || w <= 0 || h <= 0) return;
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (int i = 0; i < AIM_LANDMARKS; ++i) {
        const double x = lm[3 * i], y = lm[3 * i + 1];
        if (!isfinite(x) || !isfinite(y)) return;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    const double k = (double)h / (double)w;
    box[0] = x0;
    box[1] = x1;
    box[2] = y0 * k;
    box[3] = y1 * k;
}

void dms_aim_score(const dms_aim_input_t *in, const dms_config_t *cfg, dms_aim_result_t *out)
{
    memset(out, 0, sizeof *out);
    out->hint = DMS_AIM_NO_FACE;
    if (!in->face || !(in->iod > 0.0) || !isfinite(in->x0) || !isfinite(in->x1) || !isfinite(in->y0) || !isfinite(in->y1) ||
        !isfinite(in->yaw) || !isfinite(in->pitch))
        return;
    const double iod = in->iod;
    const double s_left = ramp(in->x0 / iod, cfg->aim.side_bad_iod, cfg->aim.side_good_iod);
    const double s_right = ramp((1.0 - in->x1) / iod, cfg->aim.side_bad_iod, cfg->aim.side_good_iod);
    const double s_top = ramp(in->y0 / iod, cfg->aim.top_bad_iod, cfg->aim.top_good_iod);
    const double s_bottom = ramp((in->aspect - in->y1) / iod, cfg->aim.bottom_bad_iod, cfg->aim.bottom_good_iod);
    const double sides[4] = {s_left, s_right, s_top, s_bottom};
    double s_frame = s_left;
    for (int i = 1; i < 4; ++i)
        if (sides[i] < s_frame) s_frame = sides[i];
    const double s_size = ramp(iod, cfg->aim.iod_bad, cfg->aim.iod_good);
    const double s_yaw = ramp(fabs(in->yaw), cfg->aim.yaw_bad_deg, cfg->aim.yaw_good_deg);
    double s_pitch = 1.0;
    if (in->pitch > cfg->aim.pitch_up_good_deg) s_pitch = ramp(in->pitch, cfg->aim.pitch_up_bad_deg, cfg->aim.pitch_up_good_deg);
    else if (in->pitch < cfg->aim.pitch_down_good_deg) s_pitch = ramp(in->pitch, cfg->aim.pitch_down_bad_deg, cfg->aim.pitch_down_good_deg);
    const double s_angle = s_yaw * s_pitch;
    const double s_roll = isfinite(in->roll) ? ramp(fabs(in->roll), cfg->aim.roll_bad_deg, cfg->aim.roll_good_deg) : 1.0;
    const double s_light = isfinite(in->luma) ? ramp(in->luma, cfg->aim.luma_bad, cfg->aim.luma_good) : 1.0;
    /* the limiting part; on a tie the earlier of light, frame, size, angle, roll */
    const double parts[5] = {s_light, s_frame, s_size, s_angle, s_roll};
    int weakest = 0;
    for (int i = 1; i < 5; ++i)
        if (parts[i] < parts[weakest]) weakest = i;
    out->score = parts[weakest];
    out->s_frame = s_frame;
    out->s_size = s_size;
    out->s_angle = s_angle;
    out->s_roll = s_roll;
    out->s_light = s_light;
    out->fully_in_frame = s_frame > 0.0;
    out->hint = DMS_AIM_GOOD;
    if (out->score >= cfg->aim.good_score) return;
    switch (weakest) {
    case 0: out->hint = DMS_AIM_TOO_DARK; break;
    case 1: {
        const int too_wide = (in->x1 - in->x0) + 2.0 * cfg->aim.side_good_iod * iod > 1.0;
        const int too_tall = (in->y1 - in->y0) + (cfg->aim.top_good_iod + cfg->aim.bottom_good_iod) * iod > in->aspect;
        if (too_wide || too_tall) {
            out->hint = DMS_AIM_TOO_CLOSE;
        } else {
            int side = 0;
            for (int i = 1; i < 4; ++i)
                if (sides[i] < sides[side]) side = i;
            out->hint = DMS_AIM_EDGE_LEFT + side;
        }
        break;
    }
    case 2: out->hint = DMS_AIM_TOO_FAR; break;
    case 3:
        if (s_yaw <= s_pitch) out->hint = ((in->yaw > 0.0) != (in->mirrored != 0)) ? DMS_AIM_CAM_RIGHT : DMS_AIM_CAM_LEFT;
        else out->hint = in->pitch < 0.0 ? DMS_AIM_CAM_HIGH : DMS_AIM_CAM_LOW;
        break;
    default: out->hint = DMS_AIM_TILTED; break;
    }
}

void dms_aim_placement(const dms_aim_input_t *in, const dms_config_t *cfg, double *place, int *limit)
{
    dms_aim_result_t r;
    dms_aim_score(in, cfg, &r);
    if (r.hint == DMS_AIM_NO_FACE) {
        *place = NAN;
        *limit = -1;
        return;
    }
    const double parts[4] = {r.s_frame, r.s_size, r.s_angle, r.s_roll};
    int k = 0;
    for (int i = 1; i < 4; ++i)
        if (parts[i] < parts[k]) k = i;
    *place = parts[k];
    *limit = k;
}
