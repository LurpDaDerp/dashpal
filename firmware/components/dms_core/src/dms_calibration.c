#include "dms_calibration.h"

#include <math.h>
#include <string.h>

/* constants of the Python class (ForwardReference.*) */
#define GAP_CHECK_MIN_S 5.0
#define GAP_CHECK_COLLECT_S 20.0
#define GAP_APERTURE_JUMP 0.04f
#define MODE_INTERVAL_S 0.5
#define SHORT_MIN_MASS_S 10.0f
#define RECENT_TAU_S 10.0f

static void calib_reset_internal(dms_calib_t *c, int keep_short)
{
    /* no 64 KB stack copy: the scalar state is zeroed in place and the histograms re-initialised
     * one by one (hist_short is kept across a driver change) */
    float *scratch = c->scratch;
    memset(&c->shift_mass, 0, (size_t)((char *)(c + 1) - (char *)&c->shift_mass));
    c->scratch = scratch;
    dms_hist2d_init(&c->hist_long, DMS_CALIBRATION_YAW_RANGE_0, DMS_CALIBRATION_YAW_RANGE_1, DMS_CALIBRATION_PITCH_RANGE_0,
                    DMS_CALIBRATION_PITCH_RANGE_1, DMS_CALIBRATION_BIN_DEG, DMS_CALIBRATION_TAU_LONG_S);
    if (!keep_short)
        dms_hist2d_init(&c->hist_short, DMS_CALIBRATION_YAW_RANGE_0, DMS_CALIBRATION_YAW_RANGE_1, DMS_CALIBRATION_PITCH_RANGE_0,
                        DMS_CALIBRATION_PITCH_RANGE_1, DMS_CALIBRATION_BIN_DEG, DMS_CALIBRATION_TAU_SHORT_S);
    dms_hist2d_init(&c->head_hist, DMS_CALIBRATION_YAW_RANGE_0, DMS_CALIBRATION_YAW_RANGE_1, DMS_CALIBRATION_PITCH_RANGE_0,
                    DMS_CALIBRATION_PITCH_RANGE_1, DMS_CALIBRATION_BIN_DEG, DMS_CALIBRATION_TAU_HEAD_S);
    dms_hist1d_init(&c->iris_x_hist, -0.3f, 0.3f, 0.0025f, DMS_FRONT_END_STAT_WINDOW_S);
    dms_hist1d_init(&c->iris_y_hist, -0.3f, 0.3f, 0.0025f, DMS_FRONT_END_STAT_WINDOW_S);
    dms_hist1d_init(&c->aperture_hist, 0.0f, 0.8f, 0.0025f, DMS_FRONT_END_STAT_WINDOW_S);
    dms_hist1d_init(&c->iod_hist, 0.0f, 1.0f, 0.002f, 60.0f);
    dms_hist1d_init(&c->cx_hist, -0.5f, 1.5f, 0.005f, 60.0f);
    dms_hist1d_init(&c->cy_hist, -0.5f, 1.5f, 0.005f, 60.0f);
    dms_dscalar_init(&c->usable_short, DMS_CALIBRATION_TAU_SHORT_S);
    dms_dscalar_init(&c->recent_admitted, RECENT_TAU_S);
    dms_dscalar_init(&c->recent_agree, RECENT_TAU_S);
    c->confidence = DMS_CONF_NONE;
    c->max_dt = DMS_FRONT_END_MAX_DT_S;
}

int dms_calib_init(dms_calib_t *c, float *scratch)
{
    c->scratch = scratch;
    calib_reset_internal(c, 0);
    return 0;
}

void dms_calib_reset(dms_calib_t *c) { calib_reset_internal(c, 0); }

static void calib_state(const dms_calib_t *c, dms_ref_state_t *s)
{
    memset(s, 0, sizeof *s);
    s->has_reference = c->has_reference;
    if (c->has_reference) {
        memcpy(s->reference, c->reference, sizeof s->reference);
        dms_vector_to_angles_deg(c->reference, &s->yaw, &s->pitch);
    } else {
        s->yaw = s->pitch = NAN;
    }
    s->confidence = c->confidence;
    s->admitted_s = dms_hist2d_mass(&c->hist_long);
    s->concentration = c->concentration;
    s->has_short_distance = c->has_short_distance;
    s->short_distance = c->short_distance;
    s->has_head_mode = c->has_head_mode;
    s->head_mode_xy[0] = c->head_mode_xy[0];
    s->head_mode_xy[1] = c->head_mode_xy[1];
    s->head_mode_s = dms_hist2d_mass(&c->head_hist);
    s->weight = c->last_weight;
}

/* ((x, y, share), concentration) of a histogram; 0 when empty */
static int mode_of(dms_calib_t *c, const dms_hist2d_t *h, float m[3], float *conc)
{
    float mass = dms_hist2d_mass(h);
    *conc = 0.0f;
    if (mass <= 0.0f) return 0;
    if (!dms_hist2d_robust_mode(h, DMS_CALIBRATION_SEARCH_SIGMA_DEG, DMS_CALIBRATION_REFINE_RADIUS_DEG, c->scratch, &m[0], &m[1], &m[2])) return 0;
    *conc = dms_hist2d_mass_within(h, m[0], m[1], DMS_CALIBRATION_CONCENTRATION_RADIUS_DEG) / mass;
    return 1;
}

static void replace_with_short(dms_calib_t *c, double t, dms_events_t *events, const char *detail)
{
    float m[3], conc;
    if (!mode_of(c, &c->hist_short, m, &conc)) return;
    dms_hist2d_copy_from(&c->hist_long, &c->hist_short);
    dms_angles_to_vector(m[0], m[1], c->reference);
    c->has_reference = 1;
    memcpy(c->long_mode, m, sizeof c->long_mode);
    c->has_long_mode = 1;
    c->concentration = conc;
    c->confidence = DMS_CONF_PROVISIONAL;
    c->shift_active = 0;
    c->long_jump_active = 0;
    c->stale_marked = 0;
    c->t_ref_move = t;
    c->has_t_ref_move = 1;
    dms_events_push(events, DMS_EVENT_RECALIBRATED, t, t, 0.0f, detail, 1);
}

static void enter_revalidation(dms_calib_t *c)
{
    if (c->confidence == DMS_CONF_PROVISIONAL || c->confidence == DMS_CONF_CONFIRMED) c->confidence = DMS_CONF_STALE;
    dms_hist2d_reset(&c->hist_short);
    c->usable_short.value = 0.0f;
    c->usable_short.has_t = 0;
    c->shift_active = 0;
}

static void driver_change(dms_calib_t *c, double t)
{
    calib_reset_internal(c, 1);
    c->t_last = t;
    c->has_t_last = 1;
    dms_hist2d_copy_from(&c->hist_long, &c->hist_short);
}

static void toward(const float *current, int has_current, const float target[3], float max_deg, int has_max, float out[3])
{
    if (!has_current || !has_max) { memcpy(out, target, 3 * sizeof(float)); return; }
    float d = dms_angular_distance_deg(current, target);
    if (d <= max_deg || d < 1e-9f) { memcpy(out, target, 3 * sizeof(float)); return; }
    float f = max_deg / d, uc[3], ut[3], v[3];
    dms_unit3(current, uc);
    dms_unit3(target, ut);
    for (int i = 0; i < 3; ++i) v[i] = (1.0f - f) * uc[i] + f * ut[i];
    dms_unit3(v, out);
}

static void update_modes(dms_calib_t *c, double t, dms_events_t *events)
{
    float hm[3];
    if (dms_hist2d_mass(&c->head_hist) >= DMS_CALIBRATION_HEAD_MODE_MIN_S
        && dms_hist2d_mode(&c->head_hist, DMS_CALIBRATION_SMOOTH_SIGMA_BINS, c->scratch, &hm[0], &hm[1], &hm[2])) {
        c->head_mode_xy[0] = hm[0];
        c->head_mode_xy[1] = hm[1];
        dms_angles_to_vector(hm[0], hm[1], c->head_mode_vec);
        c->has_head_mode = 1;
    }
    float lm[3], sm[3], c_long, c_short;
    c->has_long_mode = mode_of(c, &c->hist_long, lm, &c_long);
    c->has_short_mode = mode_of(c, &c->hist_short, sm, &c_short);
    if (c->has_long_mode) memcpy(c->long_mode, lm, sizeof lm);
    if (c->has_short_mode) memcpy(c->short_mode, sm, sizeof sm);
    c->concentration = c_long;
    c->short_concentration = c_short;
    float mass_long = dms_hist2d_mass(&c->hist_long), mass_short = dms_hist2d_mass(&c->hist_short);
    c->has_short_distance = 0;
    if (!c->has_long_mode) return;
    float long_vec[3], short_vec[3];
    dms_angles_to_vector(lm[0], lm[1], long_vec);
    if (c->has_short_mode) dms_angles_to_vector(sm[0], sm[1], short_vec);
    if (c->has_short_mode && c->has_reference && mass_short >= SHORT_MIN_MASS_S) {
        c->short_distance = dms_angular_distance_deg(short_vec, c->reference);
        c->has_short_distance = 1;
    }
    float usable = c->usable_short.value > 1e-6f ? c->usable_short.value : 1e-6f;
    float admitted_fraction = mass_short / usable;

    if (c->confidence == DMS_CONF_NONE) {
        if (mass_long >= DMS_CALIBRATION_PROVISIONAL_MIN_S && c_long >= DMS_CALIBRATION_PROVISIONAL_MIN_CONCENTRATION) {
            memcpy(c->reference, long_vec, sizeof long_vec);
            c->has_reference = 1;
            c->confidence = DMS_CONF_PROVISIONAL;
            dms_events_push(events, DMS_EVENT_CALIBRATION_PROVISIONAL, t, t, mass_long, "", 1);
        }
        return;
    }

    if (c->confidence == DMS_CONF_STALE) {
        if (c->has_short_mode && mass_short >= DMS_CALIBRATION_FAST_REPLACE_MIN_S && c_short >= DMS_CALIBRATION_RECAL_MIN_CONCENTRATION) {
            float d = dms_angular_distance_deg(short_vec, c->reference);
            if (d <= DMS_CALIBRATION_STALE_AGREE_DEG) {
                if (mass_short >= DMS_CALIBRATION_STALE_REVALIDATE_S) {
                    c->confidence = DMS_CONF_PROVISIONAL;
                    c->t_ref_move = t;
                    c->has_t_ref_move = 1;
                    dms_events_push(events, DMS_EVENT_CALIBRATION_PROVISIONAL, t, t, mass_short, "revalidated", 1);
                }
            } else if (admitted_fraction >= DMS_CALIBRATION_RECAL_MIN_ADMITTED_FRACTION) {
                replace_with_short(c, t, events, "stale reference disagreed");
            }
        }
        /* the long histogram is the exit when the short mode never concentrates (wide scanning) */
        if (c->confidence == DMS_CONF_STALE && mass_long >= DMS_CALIBRATION_PROVISIONAL_MIN_S) {
            float d_long = dms_angular_distance_deg(long_vec, c->reference);
            if (d_long <= DMS_CALIBRATION_STALE_AGREE_DEG) {
                c->confidence = DMS_CONF_PROVISIONAL;
                c->t_ref_move = t;
                c->has_t_ref_move = 1;
                c->long_jump_active = 0;
                dms_events_push(events, DMS_EVENT_CALIBRATION_PROVISIONAL, t, t, mass_long, "revalidated (long mode)", 1);
            } else if (d_long > DMS_CALIBRATION_RECAL_SHIFT_DEG) {
                if (!c->long_jump_active) {
                    c->long_jump_active = 1;
                    c->long_jump_since = t;
                } else if (t - c->long_jump_since >= (double)DMS_CALIBRATION_LONG_JUMP_PERSIST_S) {
                    memcpy(c->reference, long_vec, sizeof long_vec);
                    c->long_jump_active = 0;
                    c->confidence = DMS_CONF_PROVISIONAL;
                    c->t_ref_move = t;
                    c->has_t_ref_move = 1;
                    dms_events_push(events, DMS_EVENT_RECALIBRATED, t, t - (double)DMS_CALIBRATION_LONG_JUMP_PERSIST_S, d_long, "stale: long mode moved", 1);
                }
            } else {
                c->long_jump_active = 0;
            }
        }
        return;
    }

    /* PROVISIONAL / CONFIRMED */
    float d_long = dms_angular_distance_deg(c->reference, long_vec);
    if (d_long > DMS_CALIBRATION_RECAL_SHIFT_DEG) {
        if (!c->long_jump_active) {
            c->long_jump_active = 1;
            c->long_jump_since = t;
        } else if (t - c->long_jump_since >= (double)DMS_CALIBRATION_LONG_JUMP_PERSIST_S) {
            memcpy(c->reference, long_vec, sizeof long_vec);
            c->long_jump_active = 0;
            c->confidence = DMS_CONF_PROVISIONAL;
            dms_events_push(events, DMS_EVENT_RECALIBRATED, t, t - (double)DMS_CALIBRATION_LONG_JUMP_PERSIST_S, d_long, "long mode moved", 1);
        }
    } else {
        c->long_jump_active = 0;
    }
    {
        float out[3];
        float max_deg = c->has_t_ref_move ? DMS_CALIBRATION_MAX_REFERENCE_RATE_DEG_S * (float)(t - c->t_ref_move) : 0.0f;
        toward(c->reference, 1, long_vec, max_deg, c->has_t_ref_move, out);
        memcpy(c->reference, out, sizeof out);
        c->t_ref_move = t;
        c->has_t_ref_move = 1;
    }
    if (c->confidence == DMS_CONF_PROVISIONAL && mass_long >= DMS_CALIBRATION_CONFIRMED_MIN_S && c_long >= DMS_CALIBRATION_CONFIRMED_MIN_CONCENTRATION
        && c->has_short_mode && mass_short >= SHORT_MIN_MASS_S
        && dms_angular_distance_deg(short_vec, long_vec) <= DMS_CALIBRATION_CONFIRMED_AGREEMENT_DEG) {
        c->confidence = DMS_CONF_CONFIRMED;
        dms_events_push(events, DMS_EVENT_CALIBRATION_CONFIRMED, t, t, mass_long, "", 1);
    }
    int shifted = c->has_short_mode && mass_short >= DMS_CALIBRATION_FAST_REPLACE_MIN_S && c_short >= DMS_CALIBRATION_RECAL_MIN_CONCENTRATION
                  && admitted_fraction >= DMS_CALIBRATION_RECAL_MIN_ADMITTED_FRACTION
                  && dms_angular_distance_deg(short_vec, c->reference) > DMS_CALIBRATION_RECAL_SHIFT_DEG;
    float recent = c->recent_admitted.value;
    float recent_agree_fraction = recent > 1e-6f ? c->recent_agree.value / recent : 0.0f;
    if (shifted) {
        if (!c->shift_active) {
            c->shift_active = 1;
            c->shift_since = t;
            c->shift_mass = 0.0f;
        } else if (recent >= 2.0f && recent_agree_fraction < 0.3f) {
            c->shift_active = 0;
        } else if (t - c->shift_since >= (double)DMS_CALIBRATION_RECAL_PERSIST_S && c->shift_mass >= 0.3f * DMS_CALIBRATION_RECAL_PERSIST_S) {
            replace_with_short(c, t, events, "persistent shift");
        }
    } else {
        c->shift_active = 0;
    }
}

void dms_calib_update(dms_calib_t *c, double t, const float *gaze, const dms_quality_t *q, const dms_features_t *feat,
                      dms_events_t *events, dms_ref_state_t *state)
{
    float dt = 0.0f;
    if (c->has_t_last) {
        double d = t - c->t_last;
        if (d < 0.0) d = 0.0;
        dt = (float)d;
        if (dt > c->max_dt) dt = c->max_dt;
    }
    c->t_last = t;
    c->has_t_last = 1;
    c->last_weight = 0.0f;
    int face_present = q->face_present;

    /* --- face gaps --- */
    if (!face_present) {
        if (!c->absent) {
            c->absent = 1;
            c->absent_since = t;
            c->has_pre_gap = 0;
            if (dms_hist1d_mass(&c->aperture_hist) >= 30.0f) {
                float ap, iy;
                if (dms_hist1d_median(&c->aperture_hist, &ap) && dms_hist1d_median(&c->iris_y_hist, &iy)) {
                    c->has_pre_gap = 1;
                    c->pre_gap_ap = ap;
                    c->pre_gap_iy = iy;
                }
            }
        } else if (t - c->absent_since >= (double)DMS_CALIBRATION_ABSENT_STALE_S && !c->stale_marked) {
            c->stale_marked = 1;
            if (c->confidence == DMS_CONF_PROVISIONAL || c->confidence == DMS_CONF_CONFIRMED) {
                enter_revalidation(c);
                dms_events_push(events, DMS_EVENT_REFERENCE_STALE, t, c->absent_since, (float)(t - c->absent_since), "face absent", 1);
            }
        }
        calib_state(c, state);
        return;
    }
    if (c->absent) {
        double gap = t - c->absent_since;
        c->absent = 0;
        if (gap >= GAP_CHECK_MIN_S && c->has_pre_gap) {
            c->post_gap_active = 1;
            c->post_gap_t = t;
            c->post_gap_sum_ap = c->post_gap_sum_iy = 0.0f;
            c->post_gap_n = 0;
        }
        if (gap >= (double)DMS_CALIBRATION_ABSENT_STALE_S) {
            dms_hist2d_reset(&c->head_hist);
            dms_hist1d_reset(&c->iris_x_hist);
            dms_hist1d_reset(&c->iris_y_hist);
            c->has_head_mode = 0;
            dms_hist1d_reset(&c->iod_hist);
            dms_hist1d_reset(&c->cx_hist);
            dms_hist1d_reset(&c->cy_hist);
            c->geometry_off = 0;
        }
        c->has_prev_head = 0;
    }
    c->stale_marked = 0;

    /* --- head speed --- */
    int has_head = feat->has_head;
    float head_speed = 0.0f;
    if (has_head && c->has_prev_head) {
        double hdt = t - c->prev_head_t;
        if (hdt > 1e-3) head_speed = dms_angular_distance_deg(feat->head_dir, c->prev_head_dir) / (float)hdt;
    }
    if (has_head) {
        memcpy(c->prev_head_dir, feat->head_dir, sizeof c->prev_head_dir);
        c->prev_head_t = t;
        c->has_prev_head = 1;
    }

    /* --- geometry (camera / seat moved) --- */
    float iod = feat->iod, cx = feat->eye_center[0], cy = feat->eye_center[1];
    int head_turned = 0;
    if (has_head) {
        float hd, hp;
        if (dms_calib_head_deviation(c, feat->head_dir, &hd, &hp)) head_turned = isfinite(hd) && hd >= 20.0f;   /* the projected IOD shrinks with yaw */
    }
    if (isfinite(iod) && isfinite(cx) && isfinite(cy) && !head_turned) {
        dms_hist1d_add(&c->iod_hist, iod, t, dt);
        dms_hist1d_add(&c->cx_hist, cx, t, dt);
        dms_hist1d_add(&c->cy_hist, cy, t, dt);
        if (dms_hist1d_mass(&c->iod_hist) >= 20.0f) {
            float iod_med, cx_med, cy_med;
            dms_hist1d_median(&c->iod_hist, &iod_med);
            dms_hist1d_median(&c->cx_hist, &cx_med);
            dms_hist1d_median(&c->cy_hist, &cy_med);
            float denom = iod_med > 1e-6f ? iod_med : 1e-6f;
            int off = fabsf(iod / denom - 1.0f) > DMS_CALIBRATION_GEOMETRY_IOD_CHANGE
                      || hypotf(cx - cx_med, cy - cy_med) > DMS_CALIBRATION_GEOMETRY_CENTER_SHIFT;
            if (off) {
                if (!c->geometry_off) {
                    c->geometry_off = 1;
                    c->geometry_off_since = t;
                } else if (t - c->geometry_off_since >= (double)DMS_CALIBRATION_GEOMETRY_PERSIST_S) {
                    dms_events_push(events, DMS_EVENT_CAMERA_MOVED, t, c->geometry_off_since, (float)(t - c->geometry_off_since), "", 1);
                    c->geometry_off = 0;
                    dms_hist1d_reset(&c->iod_hist);
                    dms_hist1d_reset(&c->cx_hist);
                    dms_hist1d_reset(&c->cy_hist);
                    dms_hist2d_reset(&c->head_hist);
                    enter_revalidation(c);
                }
            } else {
                c->geometry_off = 0;
            }
        }
    }

    /* --- admission --- */
    int usable = q->usable && q->eyes_open;
    float in_frame = q->in_frame_fraction;
    float ix = feat->iris_x_in_eye, iy = feat->iris_y_in_aperture, ap = feat->aperture;
    int eyes_open = q->eyes_open;
    if (eyes_open && isfinite(ap)) dms_hist1d_add(&c->aperture_hist, ap, t, dt);
    if (c->post_gap_active && eyes_open && isfinite(ap) && isfinite(iy)) {
        c->post_gap_sum_ap += ap;
        c->post_gap_sum_iy += iy;
        c->post_gap_n += 1;
        if (t - c->post_gap_t >= GAP_CHECK_COLLECT_S && c->post_gap_n >= 10) {
            float ap_new = c->post_gap_sum_ap / (float)c->post_gap_n, iy_new = c->post_gap_sum_iy / (float)c->post_gap_n;
            float ap_old = c->pre_gap_ap, iy_old = c->pre_gap_iy;
            c->post_gap_active = 0;
            float dap = fabsf(ap_new - ap_old), diy = fabsf(iy_new - iy_old);
            if (dap > GAP_APERTURE_JUMP || diy > DMS_CALIBRATION_STAT_JUMP_EYE_WIDTHS) {
                dms_events_push(events, DMS_EVENT_DRIVER_CHANGE, t, t - GAP_CHECK_COLLECT_S, dap > diy ? dap : diy, "statistics jump", 1);
                driver_change(c, t);
            }
        }
    }
    int admitted = 0;
    float w = 0.0f;
    if (gaze && usable && in_frame >= DMS_CALIBRATION_MIN_IN_FRAME_FRACTION && head_speed <= DMS_CALIBRATION_MAX_HEAD_SPEED_DEG_S
        && isfinite(ix) && isfinite(iy) && dt > 0.0f) {
        w = 1.0f;
        if (dms_hist1d_mass(&c->iris_x_hist) >= 10.0f) {
            float mx, my;
            dms_hist1d_median(&c->iris_x_hist, &mx);
            dms_hist1d_median(&c->iris_y_hist, &my);
            float ex = dms_maxf(0.0f, fabsf(ix - mx) - DMS_CALIBRATION_IRIS_BAND_X) / DMS_CALIBRATION_IRIS_SIGMA_X;
            float ey = dms_maxf(0.0f, fabsf(iy - my) - DMS_CALIBRATION_IRIS_BAND_Y) / DMS_CALIBRATION_IRIS_SIGMA_Y;
            w = expf(-0.5f * (ex * ex + ey * ey));
        }
        float floor_w = dms_maxf(w, 0.3f) * dt;
        dms_hist1d_add(&c->iris_x_hist, ix, t, floor_w);
        dms_hist1d_add(&c->iris_y_hist, iy, t, floor_w);
        float w3 = w;
        if (c->has_head_mode && has_head && dms_hist2d_mass(&c->head_hist) >= DMS_CALIBRATION_HEAD_MODE_MIN_S) {
            float d_head = dms_angular_distance_deg(feat->head_dir, c->head_mode_vec);
            float g = expf(-0.5f * (d_head / DMS_CALIBRATION_HEAD_SIGMA_DEG) * (d_head / DMS_CALIBRATION_HEAD_SIGMA_DEG));
            w *= dms_maxf(DMS_CALIBRATION_HEAD_WEIGHT_FLOOR, g);
        }
        if (w3 >= DMS_CALIBRATION_MIN_WEIGHT && has_head) {
            float hy, hp;
            dms_vector_to_angles_deg(feat->head_dir, &hy, &hp);
            dms_hist2d_add(&c->head_hist, hy, hp, t, w3 * dt);
        }
        if (w >= DMS_CALIBRATION_MIN_WEIGHT) {
            float gy, gp;
            dms_vector_to_angles_deg(gaze, &gy, &gp);
            dms_hist2d_add(&c->hist_long, gy, gp, t, w * dt);
            dms_hist2d_add(&c->hist_short, gy, gp, t, w * dt);
            admitted = 1;
            float agree = 0.0f;
            if (c->has_short_mode) {
                float sv[3];
                dms_angles_to_vector(c->short_mode[0], c->short_mode[1], sv);
                if (dms_angular_distance_deg(gaze, sv) <= DMS_CALIBRATION_RECAL_AGREE_DEG) agree = w * dt;
            }
            dms_dscalar_add(&c->recent_admitted, t, w * dt);
            dms_dscalar_add(&c->recent_agree, t, agree);
            if (c->shift_active) c->shift_mass += agree;
        }
    } else if (eyes_open && isfinite(ix) && isfinite(iy) && dt > 0.0f) {
        dms_hist1d_add(&c->iris_x_hist, ix, t, 0.3f * dt);
        dms_hist1d_add(&c->iris_y_hist, iy, t, 0.3f * dt);
    }
    if (usable && dt > 0.0f) dms_dscalar_add(&c->usable_short, t, dt);
    if (!admitted && dt > 0.0f) {
        dms_dscalar_add(&c->recent_admitted, t, 0.0f);
        dms_dscalar_add(&c->recent_agree, t, 0.0f);
    }
    c->last_weight = admitted ? w : 0.0f;

    if (!c->has_t_mode || t - c->t_mode >= MODE_INTERVAL_S) {
        c->t_mode = t;
        c->has_t_mode = 1;
        update_modes(c, t, events);
    }
    calib_state(c, state);
}

int dms_calib_relative_angles(const dms_calib_t *c, const float gaze[3], float *dyaw, float *dpitch)
{
    if (!c->has_reference) return 0;
    dms_relative_angles(gaze, c->reference, dyaw, dpitch);
    return 1;
}

int dms_calib_head_deviation(const dms_calib_t *c, const float *head_dir, float *angle, float *pitch_dev)
{
    if (!head_dir || !c->has_head_mode || dms_hist2d_mass(&c->head_hist) < DMS_CALIBRATION_HEAD_MODE_MIN_S) return 0;
    float dyaw;
    dms_relative_angles(head_dir, c->head_mode_vec, &dyaw, pitch_dev);
    *angle = dms_angular_distance_deg(head_dir, c->head_mode_vec);
    return 1;
}
