/* The per-frame vision pipeline: see dpv_pipe.h. */
#include "dpv_stagedbg.h"
#include "dpv_pipe.h"

#include <math.h>
#include <string.h>

#include "dpv_config.h"
#include "dpv_f4.h"

#define DPV_NMS_IOU 0.5f   /* MediaPipe min_suppression_threshold (note F section 2) */

uint32_t dpv_tensor_elems(const dpv_tensor_t *t)
{
    uint32_t n = 1;
    int i;
    for (i = 0; i < t->ndims && i < 4; ++i) n *= (uint32_t)(t->dims[i] > 0 ? t->dims[i] : 0);
    return n;
}

void dpv_pipe_default_lens(mpg_lens_t *L)
{
    static const float k0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    /* Estimate until the module is calibrated: Seeed's OV5647-62 camera (62 degrees field of view), read as diagonal,
     * binned to 640 x 480, pinhole without distortion. SET_LENS from the XIAO replaces it. */
    mpg_lens_from_fov(L, MPG_LENS_PINHOLE, 62.0f, DPV_CAM_W, DPV_CAM_H, k0);
}

void dpv_pipe_init(dpv_pipe_t *p, dpv_net_t *det, dpv_net_t *lmk, gaze_runner_t *gaze, uint32_t t_ms)
{
    mpg_track_opts_t to;
    memset(p, 0, sizeof(*p));
    p->det = det;
    p->lmk = lmk;
    p->gaze = gaze;
    p->interp = MPG_INTERP_CV8U;
    mpg_measure_default_opts(&p->mopts);
    dpv_pipe_default_lens(&p->lens_phys);
    mpg_track_default_opts(&to);
    to.det_refresh_ms = DPV_DET_EVERY_FRAME ? 0u : DPV_DET_REFRESH_MS;
    to.det_every_frame = DPV_DET_EVERY_FRAME;
    to.assoc_iou = DPV_TRACK_ASSOC_IOU;
    to.track_only = DPV_TRACK_ONLY;
    to.redetect_ms = DPV_TRACK_REDETECT_MS;
    to.roi_mode = DPV_TRACK_ROI_MODE;
    to.deq[0] = DPV_TRACK_DEQ0;
    to.deq[1] = DPV_TRACK_DEQ1;
    to.deq[2] = DPV_TRACK_DEQ2;
    to.deq[3] = DPV_TRACK_DEQ3;
    mpg_track_init(&p->tr, &to);
    dpv_acq_init(&p->acq, DPV_ACQ_ZOOM);
    dpv_orient_init(&p->orient, t_ms);
    mpg_anchors_blazeface_short(p->anchors);
    p->det_reg = p->det_cls = p->lmk_lm = p->lmk_presence = -1;
    p->have_wlast = 0;
    p->net_errors = DPV_NETERR_DET_MISSING | DPV_NETERR_LMK_MISSING;   /* until dpv_pipe_check_nets passes */
    p->fit_every = 1u;
    p->mopts.compute_resid = 0;
    p->mopts.fit_relief = DPV_FIT_RELIEF;   /* the every-frame fit runs below, separately timed (same function and inputs) */
    p->release_before_lmk = DPV_FRAME_IN_ARENA ? 0u : (DPV_RELEASE_EARLY_BOOT ? 1u : 0u);
    dpv_motion_init(&p->mot);
    if (DPV_CLIP_GATE) dpv_clip_init(&p->clip, NULL);   /* compiled out with the gate (WE2 console builds) */
    p->clip_on = DPV_CLIP_GATE ? 1u : 0u;
    p->clip_head = DPV_CLIP_HEAD_GATE ? 1u : 0u;
}

void dpv_pipe_set_lens(dpv_pipe_t *p, float fx, float fy, float cx, float cy, float k1, float k2)
{
    mpg_lens_t *L = &p->lens_phys;
    memset(L, 0, sizeof(*L));
    L->model = MPG_LENS_PINHOLE;
    L->width = DPV_CAM_W;
    L->height = DPV_CAM_H;
    L->fx = fx;
    L->fy = fy;
    L->cx = cx;
    L->cy = cy;
    L->k[0] = k1;
    L->k[1] = k2;
    mpg_lens_finish(L);
}

void dpv_pipe_reset_tracker(dpv_pipe_t *p)
{
    mpg_track_reset(&p->tr);
    dpv_acq_reset(&p->acq);
    dpv_motion_invalidate(&p->mot);   /* PAUSE, SET_ORIENT, RESET_TRACKER, the end of aim mode: the stored samples are stale */
    if (DPV_CLIP_GATE) dpv_clip_reset(&p->clip);   /* the clipping gate's hysteresis and held size belong to the track */
}

/* The largest of the n detections in p->proj that passes the tracker's score floor (the choice mpg_track_detections
 * makes); 1 and *out if there is one. */
static int pick_largest(const dpv_pipe_t *p, int n, int vw, int vh, mpg_detection_t *out)
{
    int i, k = -1;
    float best = -1.0f;
    for (i = 0; i < n; ++i) {
        const mpg_detection_t *d = &p->proj[i];
        float a;
        if (!(d->score >= p->tr.opt.min_det_score)) continue;
        a = (d->xmax - d->xmin) * (float)vw * (d->ymax - d->ymin) * (float)vh;
        if (a > best) {
            best = a;
            k = i;
        }
    }
    if (k < 0) return 0;
    *out = p->proj[k];
    return 1;
}

static int is_q8_or_f32(const dpv_tensor_t *t)
{
    return t->type == DPV_T_F32 || t->type == DPV_T_I8;
}

/* outputs may also be int16 (track T1's 16x8 models): dequantised into the pipeline's float scratch before decoding */
static int is_output_ok(const dpv_tensor_t *t)
{
    return t->type == DPV_T_F32 || t->type == DPV_T_I8 || t->type == DPV_T_I16;
}

static int name_has(const char *s, const char *sub)
{
    return s && strstr(s, sub) != NULL;
}

uint32_t dpv_pipe_check_nets(dpv_pipe_t *p)
{
    uint32_t e = 0;
    int i;
    p->det_reg = p->det_cls = p->lmk_lm = p->lmk_presence = -1;
    p->have_wlast = 0;
    if (!p->det || !p->det->ready) {
        e |= DPV_NETERR_DET_MISSING;
    } else {
        const dpv_net_t *n = p->det;
        if (n->n_in < 1 || !is_q8_or_f32(&n->in[0]) || dpv_tensor_elems(&n->in[0]) != MPG_DET_SIZE * MPG_DET_SIZE * 3u)
            e |= DPV_NETERR_DET_IN;
        for (i = 0; i < n->n_out; ++i) {
            const uint32_t el = dpv_tensor_elems(&n->out[i]);
            if (!is_output_ok(&n->out[i])) continue;
            if (el == MPG_NUM_ANCHORS * MPG_DET_COORDS && p->det_reg < 0) p->det_reg = i;
            else if (el == MPG_NUM_ANCHORS && p->det_cls < 0) p->det_cls = i;
        }
        if (p->det_reg < 0 || p->det_cls < 0) e |= DPV_NETERR_DET_OUT;
    }
    if (!p->lmk || !p->lmk->ready) {
        e |= DPV_NETERR_LMK_MISSING;
    } else {
        const dpv_net_t *n = p->lmk;
        /* the input is n x n x 3 (256 shipped, 192 for the R192 student): the crop and the decode follow it */
        p->lmk_n = 0;
        if (n->n_in >= 1 && is_q8_or_f32(&n->in[0])) {
            const uint32_t el = dpv_tensor_elems(&n->in[0]);
            uint32_t s;
            for (s = 16u; s <= MPG_LMK_SIZE; ++s)
                if (s * s * 3u == el) p->lmk_n = (int)s;
        }
        if (p->lmk_n == 0) e |= DPV_NETERR_LMK_IN;
        /* landmarks: the 1434-value output; presence: the 1-value output named Identity_1 (MediaPipe's presence logit),
         * else the first 1-value output after the landmarks (keep the stock output order: landmarks, presence, tongue) */
        for (i = 0; i < n->n_out; ++i)
            if (is_output_ok(&n->out[i]) && dpv_tensor_elems(&n->out[i]) == MPG_NUM_LANDMARKS * 3u) {
                p->lmk_lm = i;
                break;
            }
        for (i = 0; i < n->n_out; ++i)
            if (is_output_ok(&n->out[i]) && dpv_tensor_elems(&n->out[i]) == 1u && name_has(n->out[i].name, "Identity_1")) {
                p->lmk_presence = i;
                break;
            }
        if (p->lmk_presence < 0)
            for (i = 0; i < n->n_out; ++i)
                if (i != p->lmk_lm && is_output_ok(&n->out[i]) && dpv_tensor_elems(&n->out[i]) == 1u) {
                    p->lmk_presence = i;
                    break;
                }
        if (p->lmk_lm < 0 || p->lmk_presence < 0) e |= DPV_NETERR_LMK_OUT;
    }
    p->net_errors = e;
    return e;
}

/* A network output as an mpgraph tensor. int16 outputs are dequantised into scratch (n floats) first. With copy = 1 every
 * type is moved into scratch, so the result no longer points into the arena: int8 is dequantised with the expression
 * mpgraph itself uses (mpg_tensor_at: scale * (q - zero_point)), so the decoded values are the same bit for bit. */
static mpg_tensor_t as_mpg_copy(const dpv_tensor_t *t, float *scratch, uint32_t n, int copy)
{
    mpg_tensor_t m;
    m.f = NULL;
    m.q = NULL;
    m.scale = t->scale;
    m.zero_point = t->zero_point;
    if (t->type == DPV_T_F32) {
        if (copy) {
            memcpy(scratch, t->data, n * sizeof(float));
            m.f = scratch;
        } else {
            m.f = (const float *)t->data;
        }
    } else if (t->type == DPV_T_I8) {
        if (copy) {
            const int8_t *q = (const int8_t *)t->data;
            uint32_t i;
            for (i = 0; i < n; ++i) scratch[i] = t->scale * (float)((int32_t)q[i] - t->zero_point);
            m.f = scratch;
        } else {
            m.q = (const int8_t *)t->data;
        }
    } else {
        const int16_t *q = (const int16_t *)t->data;
        uint32_t i;
        for (i = 0; i < n; ++i) scratch[i] = t->scale * (float)((int32_t)q[i] - t->zero_point);
        m.f = scratch;
    }
    return m;
}

static mpg_tensor_t as_mpg(const dpv_tensor_t *t, float *scratch, uint32_t n)
{
    return as_mpg_copy(t, scratch, n, 0);
}

/* Detector input. MediaPipe feeds pixel / 127.5 - 1. A model quantised at scale 2/255 with zero point 0 lands every pixel
 * on a rounding tie (pixel - 127.5); track T1's detector is calibrated for int8 = pixel - 128 with the half-step folded
 * into its first bias (models_manifest.json, "input = pixel - 128 at 2/255"), so that mapping is written exactly here. */
static int detector_input(const dpv_pipe_t *p, const mpg_image_t *img, const dpv_tensor_t *ti, const mpg_roi_t *win,
                          mpg_roi_t *lb)
{
    int vw, vh;
    mpg_image_virtual_size(img, &vw, &vh);
    *lb = win ? *win : mpg_letterbox_roi(vw, vh);   /* track T11: a face or acquisition window instead of the letterbox */
    if (ti->type == DPV_T_I8 && ti->zero_point == 0 && fabsf(ti->scale - 2.0f / 255.0f) < 1e-7f) {
        mpg_warp_opts_t o;
        o.border = MPG_BORDER_ZERO;
        o.interp = p->interp;
        o.out_type = MPG_OUT_INT8;
        o.q_scale = 1.0f;
        o.q_zero_point = 0;
        o.alpha = 1.0f;     /* value = pixel - 128, exact for the 8-bit warp's integer output */
        o.beta = -128.0f;
        return mpg_warp(img, lb, MPG_DET_SIZE, MPG_DET_SIZE, &o, ti->data);
    }
    {   /* MediaPipe's [-1, 1] input (float, or int8 with the tensor's own quantisation), as mpg_warp_detector_input */
        mpg_warp_opts_t o;
        o.border = MPG_BORDER_ZERO;
        o.interp = p->interp;
        o.out_type = ti->type == DPV_T_I8 ? MPG_OUT_INT8 : MPG_OUT_FLOAT;
        o.alpha = 1.0f / 127.5f;
        o.beta = -1.0f;
        o.q_scale = ti->type == DPV_T_I8 ? ti->scale : 0.0f;
        o.q_zero_point = ti->zero_point;
        return mpg_warp(img, lb, MPG_DET_SIZE, MPG_DET_SIZE, &o, ti->data);
    }
}

static uint32_t now(const dpv_pipe_t *p)
{
    return p->now_us ? p->now_us(p->ctx) : 0u;
}

#if DPV_CROP_PROF
/* one warp of kind k (DPV_WIN_* or DPV_CRP_LMK): its time and the pixel paths it took (counters before: a) */
static void crp_add(dpv_stage_stats_t *s, int k, const mpg_warp_stats_t *a, uint32_t us)
{
    const mpg_warp_stats_t *b = &mpg_warp_stats;
    s->crp_n[k]++;
    s->crp_us[k] += us;
    s->crp_vec[k] += b->px_vec - a->px_vec;
    s->crp_fill[k] += b->px_fill - a->px_fill;
    s->crp_scal[k] += b->px_scalar - a->px_scalar;
    s->crp_bord[k] += b->px_border - a->px_border;
}
#endif

/* Detector on img (its orient_k), on the whole frame (win = NULL, letterbox) or on a square window (track T11, dpv_acq.h):
 * writes projected, image-normalised detections to p->proj; returns their number (>= 0) or -1 if the network failed.
 * *best gets the highest score. The letterbox time is added to *t_crop, the Invoke to *t_det. kind (DPV_WIN_*) is counted. */
static int run_detector(dpv_pipe_t *p, const mpg_image_t *img, const mpg_roi_t *win, int kind, float *best, uint32_t *t_crop,
                        uint32_t *t_det)
{
    dpv_net_t *n = p->det;
    const dpv_tensor_t *ti = &n->in[0];
    mpg_roi_t lb;
    mpg_tensor_t reg, cls;
    int vw, vh, nd, nm, i, wrc;
    uint32_t t0, t1;
    *best = NAN;
    mpg_image_virtual_size(img, &vw, &vh);
    p->acq.runs[kind & 3]++;
    p->st.det_runs[kind & 3]++;
#if DPV_CROP_PROF
    const mpg_warp_stats_t ws = mpg_warp_stats;
#endif
    t0 = now(p);
    wrc = detector_input(p, img, ti, win, &lb);
    t1 = now(p);
    *t_crop += t1 - t0;
#if DPV_CROP_PROF
    crp_add(&p->st, kind & 3, &ws, t1 - t0);
#endif
    if (wrc != MPG_OK) return -1;
#if DPV_STAGE_DBG
    dpv_sd_add(DPV_SD_DET_IN, ti->data, ti->bytes);
#endif
    if (n->invoke(n) != 0) {
        p->npu_errors++;
        p->npu_errors_since++;
        p->fe_invoke_failed = 1;
        return -1;
    }
    t0 = now(p);
    p->sum_det_us += t0 - t1;   /* HEALTH: the detector model's Invoke */
    p->n_det++;
#if DPV_STAGE_DBG
    dpv_sd_add(DPV_SD_DET_OUT, n->out[p->det_reg].data, n->out[p->det_reg].bytes);
    dpv_sd_add(DPV_SD_DET_OUT, n->out[p->det_cls].data, n->out[p->det_cls].bytes);
#endif
    reg = as_mpg(&n->out[p->det_reg], p->det_reg_f, MPG_NUM_ANCHORS * MPG_DET_COORDS);
    cls = as_mpg(&n->out[p->det_cls], p->det_cls_f, MPG_NUM_ANCHORS);
    nd = mpg_detector_decode(&reg, &cls, (const float(*)[2])p->anchors, p->tr.opt.min_det_score, p->dets, DPV_MAX_DETS);
    if (nd <= 0) {
        *t_det += now(p) - t1;   /* timing stage DET: Invoke + decode, NMS and projection */
        return 0;
    }
    nm = mpg_nms_weighted(p->dets, nd, DPV_NMS_IOU, p->idx_work, p->merged, DPV_MAX_DETS);
    for (i = 0; i < nm; ++i) {
        mpg_detection_project(&p->merged[i], &lb, vw, vh, &p->proj[i]);
        if (!(p->proj[i].score <= *best)) *best = p->proj[i].score;   /* NaN-safe max */
    }
    *t_det += now(p) - t1;
    return nm;
}

/* Mean |U - 128| + |V - 128| over the chroma planes (every 4th sample): low = near-monochrome = infrared-lit scene. */
static int ir_scene(const mpg_image_t *img)
{
    uint32_t sum = 0, n = 0;
    int x, y, cw, ch;
    if (img->fmt != MPG_FMT_YUV420) return img->fmt == MPG_FMT_GRAY8;
    cw = img->w / 2;
    ch = img->h / 2;
    for (y = 0; y < ch; y += 4) {
        const uint8_t *u = img->u + (long)y * img->stride_uv;
        const uint8_t *v = img->v + (long)y * img->stride_uv;
        for (x = 0; x < cw; x += 4) {
            const int du = (int)u[x * img->uv_step] - 128, dv = (int)v[x * img->uv_step] - 128;
            sum += (uint32_t)(du < 0 ? -du : du) + (uint32_t)(dv < 0 ? -dv : dv);
            ++n;
        }
    }
    return n && (float)sum / (float)n < DPV_IR_CHROMA_MAX;
}

static uint8_t to_u8(float v)
{
    if (!(v >= 0.0f)) return 0;   /* NaN or negative */
    if (v >= 255.0f) return 255;
    return (uint8_t)(v + 0.5f);
}

static void frame_defaults(dp_frame_t *o)
{
    int i;
    const float nanv = NAN;
    memset(o, 0, sizeof(*o));
    for (i = 0; i < 3; ++i) o->gaze[i] = o->ray[i] = o->head_ypr_deg[i] = nanv;
    for (i = 0; i < 9; ++i) o->head_R[i] = nanv;
    o->lid[0] = o->lid[1] = nanv;
    o->resid = o->r_drowsy = o->head_pitch_deg = nanv;
    for (i = 0; i < 4; ++i) o->face_box[i] = o->lm_box[i] = nanv;
    o->eye_px[0] = o->eye_px[1] = nanv;
    o->iod_px = o->mar = o->presence = o->det_score = nanv;
}


#if DPV_RUN_HIST
dpv_run_hist_t g_dpv_rh;

void dpv_run_hist_reset(int on)
{
    memset(&g_dpv_rh, 0, sizeof(g_dpv_rh));
    g_dpv_rh.on = (uint8_t)(on != 0);
}

static void rh_bin(uint16_t *b, uint32_t i, uint32_t nb)
{
    if (i >= nb) i = nb - 1u;
    if (b[i] != 0xFFFFu) b[i]++;
}

/* at a frame start: the period since the previous start, and the previous frame's per-stage times */
static void run_hist_frame(const dpv_stage_stats_t *st, uint32_t period)
{
    dpv_run_hist_t *h = &g_dpv_rh;
    int k;
    if (!h->on) return;
    if (h->have_snap) {   /* the first period after the start may span the switch from camera to injected frames */
        h->frames++;
        rh_bin(h->per, period / DPV_RH_PER_BIN_US, DPV_RH_PER_BINS);
        if (period > h->per_max) h->per_max = period;
        if (st->frames == h->snap_frames + 1u) {
            h->n_st++;
            for (k = 0; k < DPV_ST_PERIOD; ++k) {
                const uint32_t d = st->sum_us[k] - h->snap[k];
                rh_bin(h->st[k], d / DPV_RH_ST_BIN_US, DPV_RH_ST_BINS);
                if (d > h->st_max[k]) h->st_max[k] = d;
            }
        }
    }
    for (k = 0; k < DPV_ST_PERIOD; ++k) h->snap[k] = st->sum_us[k];
    h->snap_frames = st->frames;
    h->have_snap = 1;
}
#endif

void dpv_stage_add(dpv_stage_stats_t *s, int stage, uint32_t us)
{
    s->sum_us[stage] += us;
    s->n[stage]++;
    if (us > s->max_us[stage]) s->max_us[stage] = us;
}

/* Everything the pipeline reads from the camera frame besides the crops: aiming picture, scene luma with the scene-motion
 * samples (one read of the step-8 grid, dpv_motion.h; roi = this frame's tracker ROI or NULL), IR flag. */
static void frame_reads(dpv_pipe_t *p, const mpg_image_t *img, const dpv_camframe_t *f, dpv_view_t *view, dp_frame_t *out,
                        const mpg_roi_t *roi)
{
    if (view && dpv_view_want(view, f->t_ms)) {
#if DPV_TIM_AGE
        const uint32_t t0 = now(p);
        dpv_view_capture(view, img, f->frame_id, f->t_ms);
        p->st.view_cap_us += now(p) - t0;
        p->st.view_caps++;
#else
        dpv_view_capture(view, img, f->frame_id, f->t_ms);
#endif
    }
    out->scene_luma = to_u8(dpv_motion_sample(&p->mot, img, roi, f->t_ms));   /* = mpg_luma_mean(whole frame, step 8) */
    p->ir_last = (uint8_t)ir_scene(img);
}

/* Copy the measurements into the FRAME fields. */
static uint16_t frame_from_measure(const mpg_measure_t *m, dp_frame_t *out)
{
    uint16_t flags = DP_FF_FACE;
    int i;
    if (m->flags & MPG_M_HEAD_R) {
        flags |= DP_FF_HEAD_R;
        for (i = 0; i < 9; ++i) out->head_R[i] = m->head_R[i];
        for (i = 0; i < 3; ++i) out->head_ypr_deg[i] = m->head_ypr_deg[i];
    }
    if (m->flags & MPG_M_RAY)
        for (i = 0; i < 3; ++i) out->ray[i] = m->ray[i];
    if (m->eye_ok[0]) flags |= DP_FF_EYE_OK_R;
    if (m->eye_ok[1]) flags |= DP_FF_EYE_OK_L;
    if (m->flags & MPG_M_LID) {
        flags |= DP_FF_LID;
        out->lid[0] = m->lid[0];
        out->lid[1] = m->lid[1];
    }
    if (m->flags & MPG_M_R_DROWSY) {
        flags |= DP_FF_R_DROWSY;
        out->r_drowsy = m->r_drowsy;
    }
    if (m->flags & MPG_M_HEAD_PITCH) {
        flags |= DP_FF_HEAD_PITCH;
        out->head_pitch_deg = m->head_pitch_deg;
    }
    out->resid = m->resid;
    for (i = 0; i < 4; ++i) {
        out->face_box[i] = m->face_box[i];
        out->lm_box[i] = m->lm_box[i];
    }
    out->eye_px[0] = m->eye_px[0];
    out->eye_px[1] = m->eye_px[1];
    out->iod_px = m->iod_px;
    out->mar = m->mar;
    return flags;
}

int dpv_pipe_frame(dpv_pipe_t *p, const dpv_camframe_t *f, dpv_view_t *view, dp_frame_t *out)
{
    mpg_image_t img = f->img;
    const uint32_t t_ms = f->t_ms;
    const uint32_t t_start = now(p);
    uint32_t t0, t_crop = 0, t_det = 0;
    int vw, vh, rc = 0, released = 0, face = 0, det_ran = 0, det_src = DPV_WIN_FULL;
    int had_track, frame_done = 0, eye_hold = 0;   /* frame_reads done; F4: the eye stage still needs the live frame */
    int clip_judged = 0;                           /* the clipping gate judged this frame's face (p->clip_last) */
    float det_best = NAN, face_luma = NAN;
    uint16_t flags = 0;

    frame_defaults(out);
    out->frame_id = f->frame_id;
    out->t_cap_us = f->t_cap_us;
    p->frames++;
    p->st.frames++;
    memset(&p->last_gaze, 0, sizeof(p->last_gaze));
    memset(&p->clip_last, 0, sizeof(p->clip_last));
    p->clip_eye_skipped = 0;
    /* frame clock: the period since the previous frame's start feeds the gaze rate decision and the timing statistics */
    if (p->have_prev_start) {
        const uint32_t period = t_start - p->t_prev_start_us;
        dpv_stage_add(&p->st, DPV_ST_PERIOD, period);
        if (p->gaze) gaze_runner_note_frame(p->gaze, period, p->prev_gaze_us, p->prev_gaze_skipped);
#if DPV_RUN_HIST
        run_hist_frame(&p->st, period);
#endif
    }
    p->t_prev_start_us = t_start;
    p->have_prev_start = 1;
    p->prev_gaze_us = 0;
    p->prev_gaze_skipped = 0;
    img.orient_k = p->orient.k;
    mpg_image_virtual_size(&img, &vw, &vh);
#if DPV_STAGE_DBG
    dpv_sd_begin();
    dpv_sd_add_rows(DPV_SD_Y, img.p0, img.w, img.stride0, img.h);
    if (img.u && img.v) {
        dpv_sd_add_rows(DPV_SD_UV, img.u, img.w / 2, img.stride_uv, img.h / 2);
        dpv_sd_add_rows(DPV_SD_UV, img.v, img.w / 2, img.stride_uv, img.h / 2);
    }
#endif

    had_track = p->tr.has_roi;
    p->fe_invoke_failed = 0;
    if (p->net_errors == 0) {
        /* ---- detector: every frame (DPV_DET_EVERY_FRAME), or no track / lost track / refresh; orientation search ---- */
        if (mpg_track_need_detector(&p->tr, t_ms)) {
            mpg_roi_t win;
            int n;
            det_ran = 1;
            if (p->acq.enabled && p->tr.has_roi && dpv_acq_face_window(&p->acq, &p->tr.roi, vw, vh, &win)) {
                /* track T11: a small tracked face, detector on its face window. Every DPV_ACQ_REFRESH_MS the full frame
                 * INSTEAD of the window (one detector run per frame): its largest face is taken only when it is another
                 * face (centre outside the tracked ROI) larger than the last window detection; the tracked face found
                 * again, or missed by the letterbox, makes the frame a detector miss and the track carries on on the
                 * landmarks' own ROI */
                mpg_detection_t best;
                int has;
                if (dpv_acq_refresh_due(&p->acq, t_ms)) {
                    n = run_detector(p, &img, NULL, DPV_WIN_FULL, &det_best, &t_crop, &t_det);
                    if (n < 0) {
                        rc = -1;
                        n = 0;
                    }
                    has = pick_largest(p, n, vw, vh, &best);
                    /* the tracked face found again (centre inside the tracked ROI): the landmarks' own ROI stays, as
                     * the letterbox box of a small face is coarser than the window's; another face only when larger */
                    if (has && (dpv_acq_inside(&best, &p->tr.roi, vw, vh) ||
                                !dpv_acq_switch(&best, p->have_wlast ? &p->wlast : NULL, &p->tr.roi, vw, vh)))
                        has = 0;
                    det_src = DPV_WIN_FULL;
                } else {
                    n = run_detector(p, &img, &win, DPV_WIN_FACE, &det_best, &t_crop, &t_det);
                    if (n < 0) {
                        rc = -1;
                        n = 0;
                    }
                    has = pick_largest(p, n, vw, vh, &best);
                    if (has) {
                        p->wlast = best;
                        p->have_wlast = 1;
                    }
                    det_src = DPV_WIN_FACE;
                }
                n = has;
                if (has) p->proj[0] = best;
            } else {
                p->have_wlast = 0;
                const int tracking = p->tr.has_roi;
                n = run_detector(p, &img, NULL, DPV_WIN_FULL, &det_best, &t_crop, &t_det);
                if (n < 0) {
                    rc = -1;
                    n = 0;
                }
                det_src = DPV_WIN_FULL;
                if (n == 0 && !tracking && p->acq.enabled) {
                    /* track T11: no face in the full frame and no track: acquisition windows (last place, then the tile
                     * cycle), DPV_ACQ_TILES_PER_MISS per frame */
                    int k;
                    for (k = 0; k < DPV_ACQ_TILES_PER_MISS && n == 0; ++k) {
                        float best_t = NAN;
                        const int kind = dpv_acq_next(&p->acq, vw, vh, t_ms, &win);
                        int nt = run_detector(p, &img, &win, kind, &best_t, &t_crop, &t_det);
                        if (nt < 0) {
                            rc = -1;
                        } else if (nt > 0) {
                            int i, m = 0;   /* driver-size rule (dpv_acq.h): drop faces much smaller than the driver */
                            best_t = NAN;
                            for (i = 0; i < nt; ++i)
                                if (dpv_acq_size_ok(&p->acq, &p->proj[i], vw, vh, t_ms)) {
                                    p->proj[m] = p->proj[i];
                                    if (!(p->proj[m].score <= best_t)) best_t = p->proj[m].score;
                                    ++m;
                                }
                            nt = m;
                        }
                        if (nt > 0) {
                            n = nt;
                            det_best = best_t;
                            det_src = kind;
                        }
                    }
                }
            }
            if (n == 0 && dpv_orient_searching(&p->orient, t_ms)) {
                mpg_image_t alt = img;
                float best2 = NAN;
                int n2;
                alt.orient_k = dpv_orient_next_alternative(&p->orient);
                n2 = run_detector(p, &alt, NULL, DPV_WIN_FULL, &best2, &t_crop, &t_det);
                if (n2 > 0) {
                    dpv_orient_switch(&p->orient, (uint8_t)alt.orient_k, t_ms);
                    mpg_track_reset(&p->tr);
                    dpv_acq_reset(&p->acq);
                    det_src = DPV_WIN_FULL;
                    img = alt;
                    mpg_image_virtual_size(&img, &vw, &vh);
                    n = n2;
                    det_best = best2;
                } else if (n2 < 0) {
                    rc = -1;
                }
            }
            /* a hit sets the ROI from the largest detection; a miss keeps the tracked ROI of the previous landmarks */
            mpg_track_detections(&p->tr, p->proj, n, vw, vh, t_ms);
        }

        /* ---- landmark model on the detected (or, on a detector miss, tracked) ROI ---- */
        if (p->tr.has_roi) {
            dpv_net_t *n = p->lmk;
            const dpv_tensor_t *ti = &n->in[0];
            const mpg_roi_t roi = p->tr.roi;
            int inv;
#if DPV_CROP_PROF
            const mpg_warp_stats_t ws = mpg_warp_stats;
#endif
            t0 = now(p);
            /* with a staging buffer (a16w8 build: the camera frame shares SRAM with the arena) the crop goes there first and
             * is moved into the input tensor once the frame is no longer needed */
            mpg_warp_landmark_input_n(&img, &roi, p->lmk_n, p->interp, ti->type == DPV_T_I8 ? ti->scale : 0.0f, ti->zero_point,
                                      p->lmk_stage ? p->lmk_stage : ti->data);
#if DPV_CROP_PROF
            const uint32_t t_w = now(p);
            crp_add(&p->st, DPV_CRP_LMK, &ws, t_w - t0);
#endif
            /* face luma over the central part of the ROI (the ROI is 1.5 x the face, so +-w/3 is about the face box) */
            face_luma = mpg_luma_mean(&img, roi.cx - roi.w / 3.0f, roi.cy - roi.h / 3.0f, roi.cx + roi.w / 3.0f,
                                      roi.cy + roi.h / 3.0f, 4);
            frame_reads(p, &img, f, view, out, &roi);
            frame_done = 1;
            if (p->lmk_stage) memmove(ti->data, p->lmk_stage, ti->bytes);
            if (p->eye) {   /* F4: the eye crops come after the landmark model; with an early release they read a copy */
                eye_hold = 1;
                if (p->release_before_lmk && dpv_eye_band(p->eye, &img, &roi) == 0) eye_hold = 0;
                if (eye_hold) dpv_eye_no_band(p->eye);
            }
            t_crop += now(p) - t0;
#if DPV_CROP_PROF
            p->st.crp_fr_n++;
            p->st.crp_fr_us += now(p) - t_w;
#endif
            /* the camera frame is dead from here on */
            if (p->release_before_lmk && !eye_hold) {   /* own frame buffer: the next capture overlaps the landmark model */
                if (p->release_frame) p->release_frame(p->ctx);
                released = 1;
            }
#if DPV_STAGE_DBG
            dpv_sd_add(DPV_SD_LMK_IN, ti->data, ti->bytes);
#endif
            t0 = now(p);
            inv = n->invoke(n);
#if DPV_STAGE_DBG
            if (inv == 0) {
                dpv_sd_add(DPV_SD_LMK_OUT, n->out[p->lmk_lm].data, n->out[p->lmk_lm].bytes);
                dpv_sd_add(DPV_SD_LMK_OUT, n->out[p->lmk_presence].data, n->out[p->lmk_presence].bytes);
            }
#endif
            {
                const uint32_t t_lmk = now(p) - t0;
                mpg_tensor_t raw, pl;
                memset(&raw, 0, sizeof(raw));
                memset(&pl, 0, sizeof(pl));
                /* a16w8: the landmark outputs may lie anywhere in the arena, frame region included. They are moved out of
                 * the arena (dequantised into the pipeline's scratch) before the frame is released, because the release
                 * starts the next capture, whose DMA writes the frame region. */
                if (inv == 0) {
                    raw = as_mpg_copy(&n->out[p->lmk_lm], p->lmk_raw_f, MPG_NUM_LANDMARKS * 3u, !released);
                    pl = as_mpg_copy(&n->out[p->lmk_presence], p->lmk_pres_f, 1u, !released);
                }
                /* a16w8: the landmark model is done with the arena, the next capture may now overwrite the frame region
                 * (F4 without a band: after the eye crops) */
                if (!released && !eye_hold) {
                    if (p->release_frame) p->release_frame(p->ctx);
                    released = 1;
                }
                if (inv != 0) {
                    p->npu_errors++;
                    p->npu_errors_since++;
                    p->fe_invoke_failed = 1;
                    rc = -1;
                    mpg_track_reset(&p->tr);
                } else {
                    float presence = NAN;
                    uint32_t t_meas = 0;
                    p->sum_lmk_us += t_lmk;
                    p->n_lmk++;
                    dpv_stage_add(&p->st, DPV_ST_LMK, t_lmk);
                    t0 = now(p);
                    mpg_landmarks_decode_n(&raw, &pl, &roi, vw, vh, p->lmk_n, p->lm, &presence);
                    out->presence = presence;
#if DPV_STAGE_DBG
                    dpv_sd_add(DPV_SD_LM, p->lm, (uint32_t)(MPG_NUM_LANDMARKS * 3u * sizeof(float)));
#endif
                    const int kept = mpg_track_landmarks(&p->tr, p->lm, presence, vw, vh);
                    if (kept && !had_track) dpv_acq_found(&p->acq, det_src == DPV_WIN_FULL, t_ms);
                    if (!kept && had_track) dpv_acq_lost(&p->acq, &roi, t_ms);
                    if (kept) dpv_acq_tracked(&p->acq, &p->tr.roi, t_ms);
                    if (kept) {
                        const int knew = dpv_orient_roll(&p->orient, p->tr.roi.rotation, t_ms);
                        mpg_lens_t lv;
                        const float *mat;
                        if (knew >= 0) {   /* sideways face: the next frame runs upright at the corrected quarter-turn */
                            dpv_orient_switch(&p->orient, (uint8_t)knew, t_ms);
                            mpg_track_reset(&p->tr);
                            dpv_acq_reset(&p->acq);
                        }
                        /* face clipping gate (dpv_clip.h): on the mesh's own points, before the eye stage, so a face cut off
                         * by the frame edge costs neither the eye network nor the gaze stage; a new track starts afresh */
                        if (DPV_CLIP_GATE && p->clip_on) {
                            if (!had_track) dpv_clip_reset(&p->clip);
                            dpv_clip_frame(&p->clip, p->lm, &p->clip_last);
                            clip_judged = 1;
                        }
                        if (p->eye) {   /* F4: eye network on both eyes; Invokes count as landmark time, crops as crop time */
                            const uint32_t c0 = p->eye->crop_us, n0 = p->eye->net_us;
                            uint32_t dc, dn;
                            memcpy(p->lm_mesh, p->lm, sizeof(p->lm_mesh));
                            if (clip_judged && p->clip_last.gaze && p->clip_last.lid) {
                                /* gated: neither gaze nor lids read the eye network's points on this frame. The measurements
                                 * take the mesh's own eye points (ray, eye_px, iod_px through the mesh's eye corners) */
                                dpv_eye_no_band(p->eye);
                                p->eye->ok[0] = p->eye->ok[1] = 0;
                                p->clip_eye_skipped = 1;
                                p->st.clip_eye++;
                            } else if (dpv_eye_run(p->eye, &img, p->lm, vw, vh) != 0) {
                                p->npu_errors++;
                                p->npu_errors_since++;
                                rc = -1;
                            }
                            if (eye_hold && !released) {   /* no band: the frame was kept for the crops */
                                if (p->release_frame) p->release_frame(p->ctx);
                                released = 1;
                            }
                            eye_hold = 0;
                            dc = p->eye->crop_us - c0;
                            dn = p->eye->net_us - n0;
                            t_crop += dc;
                            t0 += dc + dn;
                            p->sum_lmk_us += dn;
                            p->st.sum_us[DPV_ST_LMK] += dn;
                            if (t_lmk + dn > p->st.max_us[DPV_ST_LMK]) p->st.max_us[DPV_ST_LMK] = t_lmk + dn;
                        }
                        mat = mpg_face_geometry(p->eye ? p->lm_mesh : p->lm, vw, vh, p->matrix) == MPG_OK ? p->matrix : NULL;
                        mpg_lens_to_virtual(&p->lens_phys, (int)img.orient_k, &lv);
                        if (mpg_measure(p->lm, vw, vh, mat, &lv, &p->mopts, &p->meas) == MPG_OK) {
                            gaze_result_t gr;
                            face = 1;
#if DPV_F4_EAR_SRC
                            if (p->eye) {   /* F4 eye fields from R192's own points (DPV_F4_EAR_SRC, dpv_config.h); gaze keeps lm */
#if DPV_F4_EAR_SRC == 2
                                const float em[2] = {p->meas.ear[0], p->meas.ear[1]};   /* EAR on the merged points */
#endif
                                (void)mpg_measure_eyes(p->lm_mesh, vw, vh, &p->mopts, &p->meas);
#if DPV_F4_EAR_SRC == 2
                                p->meas.flags &= ~(uint32_t)(MPG_M_LID | MPG_M_R_DROWSY);
                                p->meas.r_drowsy = NAN;
                                for (int e = 0; e < 2; ++e) p->meas.lid[e] = p->meas.ear[e] = 0.5f * (em[e] + p->meas.ear[e]);
                                if (isfinite(p->meas.ear[0]) && isfinite(p->meas.ear[1])) {
                                    p->meas.flags |= MPG_M_LID | MPG_M_R_DROWSY;
                                    p->meas.r_drowsy = 0.5f * (p->meas.ear[0] + p->meas.ear[1]);
                                }
#endif
                            }
#endif
                            if (p->fit_every && (!(p->meas.flags & MPG_M_RESID) || p->eye)) {   /* F4: on the mesh's own points */   /* compute_resid 1, timed */
                                const uint32_t tf = now(p);
                                float tv[3];
                                if (mpg_mesh_fit_relief(p->eye ? p->lm_mesh : p->lm, vw, vh, &lv, p->mopts.fit_relief, p->meas.R_fit, tv,
                                                        &p->meas.resid) == 0)
                                    p->meas.flags |= MPG_M_RESID;
                                {
                                    const uint32_t dt = now(p) - tf;
                                    p->fit_sum += dt;
                                    p->fit_n++;
                                    if (dt > p->fit_max) p->fit_max = dt;
                                }
                            }
                            flags |= frame_from_measure(&p->meas, out);
                            if (clip_judged) {   /* the gated outputs are not sent (LINK_PROTOCOL.md, "Clipped face") */
                                if (p->clip_last.gaze) {
                                    flags &= (uint16_t)~(DP_FF_EYE_OK_R | DP_FF_EYE_OK_L);
                                    p->st.clip_gaze++;
                                }
                                if (p->clip_last.lid) {
                                    flags &= (uint16_t)~(DP_FF_LID | DP_FF_R_DROWSY);
                                    out->lid[0] = out->lid[1] = out->r_drowsy = NAN;
                                    p->st.clip_lid++;
                                }
                                if (p->clip_last.head) {
                                    p->st.clip_head++;
                                    if (p->clip_head) {
                                        int i;
                                        flags &= (uint16_t)~(DP_FF_HEAD_R | DP_FF_HEAD_PITCH);
                                        for (i = 0; i < 9; ++i) out->head_R[i] = NAN;
                                        out->head_pitch_deg = NAN;
                                    }
                                }
                            }
                            t_meas += now(p) - t0;
#if DPV_STAGE_DBG
                            dpv_sd_add(DPV_SD_MEAS, out->head_R, sizeof(out->head_R));
                            dpv_sd_add(DPV_SD_MEAS, out->lid, sizeof(out->lid));
                            dpv_sd_add(DPV_SD_MEAS, &out->iod_px, sizeof(out->iod_px));
                            dpv_sd_add(DPV_SD_MEAS, out->head_ypr_deg, sizeof(out->head_ypr_deg));
                            dpv_sd_add(DPV_SD_MEAS, out->eye_px, sizeof(out->eye_px));
#endif
                            if (p->gaze && !(DPV_AIM_LEAN && view)) {   /* DPV_AIM_LEAN: no gaze while aiming */
                                int grc = 0;
                                if (clip_judged && p->clip_last.gaze) {   /* clipped face: the stage does not run (why CLIPPED) */
                                    gaze_runner_gate(p->gaze, &gr);
                                } else {
                                    p->gaze->lm_me = p->eye ? p->lm_mesh : NULL;   /* eye head: R192's own points, ray, size */
                                    p->gaze->K[0] = lv.fx;
                                    p->gaze->K[1] = lv.fy;
                                    p->gaze->K[2] = lv.cx;
                                    p->gaze->K[3] = lv.cy;
                                    grc = gaze_runner_run(p->gaze, p->lm, vw, vh, &p->meas, &gr);
                                }
                                p->last_gaze = gr;
#if DPV_STAGE_DBG
                                if (gr.ran) dpv_sd_add(DPV_SD_GAZE, gr.gaze_cam, sizeof(gr.gaze_cam));
#endif
                                p->prev_gaze_skipped = gr.why == DPV_GZ_SKIPPED;
#if DPV_TIM_AGE
                                if (gr.why == DPV_GZ_SKIPPED) p->st.gaze_skipped++;
#endif
                                if (grc != 0) {
                                    p->npu_errors++;
                                    p->npu_errors_since++;
                                    rc = -1;
                                }
                                /* C side of the gaze stage counts as measurement time; the Invokes are their own stages */
                                t_meas += gr.t_us - gr.t_a_us - gr.t_b_us;
                                /* bit 10: the gaze stage decided this frame (ran, or judged the gaze unreadable, a clipped face
                                 * included); only a frame the rate skipped has bits 10 and 1 clear (LINK_PROTOCOL.md,
                                 * gaze_runner.h) */
                                if (gr.why != DPV_GZ_SKIPPED) flags |= DP_FF_GAZE_RAN;
                                if (gr.ran) {
                                    const uint32_t ca = gr.t_cpu_a_us < gr.t_a_us ? gr.t_cpu_a_us : gr.t_a_us;
                                    const uint32_t cb = gr.t_cpu_b_us < gr.t_b_us ? gr.t_cpu_b_us : gr.t_b_us;
                                    p->sum_gaze_us += gr.t_us;
                                    p->n_gaze++;
                                    p->prev_gaze_us = gr.t_us;
                                    p->st.gaze_ran++;
                                    dpv_stage_add(&p->st, DPV_ST_GAZE_A, gr.t_a_us - ca);
                                    if (gr.t_b_us) dpv_stage_add(&p->st, DPV_ST_GAZE_B, gr.t_b_us - cb);
                                    dpv_stage_add(&p->st, DPV_ST_MATMUL, ca + cb);
                                }
                                if (gr.valid) {
                                    int i;
                                    flags |= DP_FF_GAZE;
                                    for (i = 0; i < 3; ++i) out->gaze[i] = gr.gaze_cam[i];
                                }
                            }
                        } else {
                            t_meas += now(p) - t0;
                        }
                    } else {
                        t_meas += now(p) - t0;
                    }
                    dpv_stage_add(&p->st, DPV_ST_MEAS, t_meas);
                }
            }
        }
    }
    if (!released && frame_done) {   /* F4: the frame kept for an eye stage that did not run (no face, failed Invoke) */
        if (p->release_frame) p->release_frame(p->ctx);
    } else if (!released) {
        t0 = now(p);
        frame_reads(p, &img, f, view, out, NULL);
        t_crop += now(p) - t0;
#if DPV_CROP_PROF
        p->st.crp_fr_n++;
        p->st.crp_fr_us += now(p) - t0;
#endif
        if (p->release_frame) p->release_frame(p->ctx);
    }
    if (det_ran) dpv_stage_add(&p->st, DPV_ST_DET, t_det);
    dpv_stage_add(&p->st, DPV_ST_CROP, t_crop);
    dpv_orient_report(&p->orient, face, t_ms);
    if (DPV_CLIP_GATE && !clip_judged && (p->clip.hold_n || p->clip.gaze_on || p->clip.head_on || p->clip.lid_on || p->clip.shrink_on))
        dpv_clip_reset(&p->clip);   /* no tracked face on this frame: the next one starts a new track */

    if (det_ran) flags |= DP_FF_DET_RAN;
    if (p->ir_last) flags |= DP_FF_IR;
    if (DPV_IMAGE_MIRRORED) flags |= DP_FF_MIRRORED;
    flags |= dpv_motion_analyse(&p->mot);   /* bits 13-15, on the samples kept by the frame reads (the frame is released) */
    out->flags = flags;
    out->det_score = det_ran ? det_best : NAN;
    out->face_luma = face ? to_u8(face_luma) : 0;
    out->orient_k = (uint8_t)img.orient_k;
    out->img_w = (uint16_t)vw;
    out->img_h = (uint16_t)vh;
    {
        const uint32_t ms = (now(p) - t_start + 500u) / 1000u;
        out->proc_ms = (uint16_t)(ms > 65535u ? 65535u : ms);
    }
    return rc;
}

/* ------------------------------------------------------------------------------------------------ aim mode (dpv_pipe.h) */

/* Console builds on the WE2 have little ITCM left: the aim-mode functions alone are compiled for size there (they call the
 * shared helpers instead of inlining them). Production and the host build compile them as the rest of the file. */
#if defined(DPV_CONSOLE) && DPV_CONSOLE && defined(__arm__)
#define DPV_AIM_FN __attribute__((optimize("Os")))
#else
#define DPV_AIM_FN
#endif

/* the per-k part of the aim state: a new quarter-turn starts with no face time, no roll run, a fresh search clock and a
 * new probe burst */
DPV_AIM_FN static void aim_new_k(dpv_aim_t *a, uint8_t k, uint32_t t_ms)
{
    a->left_k = a->k;
    a->k = k;
    a->try_step = 0;
    a->alt_phase = 0;
    a->roll_q = 0;
    a->t_face_ms = t_ms;
    a->face_ms = 0;
    a->probe_n = DPV_AIM_PROBE_BURST;
    a->probe_cd = 0;
    a->k_ok = 0;
    a->roll_deg = NAN;   /* a roll read at the old k says nothing at this one */
}

/* the other quarter-turn (offset 1..3 from k) at place try_step of the round's order (dpv_pipe.h), by its first one */
static const uint8_t AIM_ORDER[4][3] = {{2u, 1u, 3u}, {1u, 2u, 3u}, {2u, 1u, 3u}, {3u, 2u, 1u}};
#define aim_alt(a) AIM_ORDER[(a)->alt_first & 3u][(a)->try_step]

/* the roll rule's quarter-turn for a roll: 0 within DPV_AIM_ROLL_DEG (or NaN), else the nearest one, 1..3 (modulo 4) */
DPV_AIM_FN static int aim_roll_q(float deg)
{
    if (!(fabsf(deg) >= DPV_AIM_ROLL_DEG)) return 0;
    return (int)floorf(deg / 90.0f + 0.5f) & 3;   /* nearest quarter-turn (never 0 beyond 45 degrees): +1 = clockwise */
}

/* eye-line roll (degrees, y down, clockwise positive) of a detection in a virtual image of w x h */
DPV_AIM_FN static float aim_eye_roll(const mpg_detection_t *d, int w, int h)
{
    return atan2f((d->kp[1][1] - d->kp[0][1]) * (float)h, (d->kp[1][0] - d->kp[0][0]) * (float)w) * (180.0f / 3.14159265f);
}

DPV_AIM_FN void dpv_pipe_aim_begin(dpv_pipe_t *p, uint32_t t_ms)
{
    dpv_aim_t *a = &p->aim;
    memset(a, 0, sizeof(*a));
    a->on = 1;
    a->k = 4u;   /* none yet: left_k 4 after this aim_new_k */
    aim_new_k(a, p->orient.k, t_ms);
    dpv_motion_invalidate(&p->mot);   /* aim frames keep no motion samples */
    p->orient.locked = 0;   /* k is never locked while aiming; the view's end decides (dpv_pipe_aim_end) */
    p->orient.have_face_time = 0;
}

DPV_AIM_FN int dpv_pipe_aim_end(dpv_pipe_t *p, uint32_t t_ms)
{
    dpv_aim_t *a = &p->aim;
    int locked = 0;
    (void)t_ms;
    if (!a->on) return 0;
    a->on = 0;
    a->skip = 0;
    if (a->k == p->orient.k && a->face_ms >= DPV_AIM_LOCK_FACE_MS) {   /* the setup's rotation is kept: lock as the normal rule */
        p->orient.locked = 1;
        a->locks++;
        locked = 1;
    }
    p->orient.have_face_time = 0;
    p->orient.t_last_face_ms = a->t_face_ms;   /* the normal search clock goes on from the last face at k */
    p->orient.try_step = 1;
    dpv_pipe_reset_tracker(p);   /* the normal pipeline acquires afresh */
    p->have_wlast = 0;
    p->have_prev_start = 0;      /* no frame period (and no gaze-rate sample) spans the aim frames */
    dp_wipe(a->grid, sizeof(a->grid));
    a->gw = a->gh = 0;
    return locked;
}

/* Luma sums of 16 x 16 pixel cells, from every 4th pixel of every 4th row of the physical frame (as mpg_luma_mean, step 4). */
DPV_AIM_FN static void aim_luma_grid(dpv_aim_t *a, const mpg_image_t *img)
{
    const int w = img->w, h = img->h, gw = (w + 15) >> 4, gh = (h + 15) >> 4;
    int x, y;
    a->gw = a->gh = 0;
    if (!img->p0 || w <= 0 || h <= 0 || gw > DPV_AIM_GRID_MAX || gh > DPV_AIM_GRID_MAX) return;
    memset(a->grid, 0, (size_t)(gw * gh) * sizeof(a->grid[0]));
    for (y = 0; y < h; y += 4) {
        const uint8_t *row = img->p0 + (long)y * img->stride0;
        uint16_t *g = a->grid + (y >> 4) * gw;
        if (img->fmt == MPG_FMT_RGB888) {
            for (x = 0; x < w; x += 4) {
                const uint8_t *q = row + 3 * x;
                g[x >> 4] = (uint16_t)(g[x >> 4] + ((77u * q[0] + 150u * q[1] + 29u * q[2]) >> 8));
            }
        } else {
            for (x = 0; x < w; x += 4) g[x >> 4] = (uint16_t)(g[x >> 4] + row[x]);
        }
    }
    a->gw = (uint8_t)gw;
    a->gh = (uint8_t)gh;
}

/* samples (every 4th pixel and row) in cell c of an axis of n pixels */
DPV_AIM_FN static uint32_t cell_samples(int c, int n)
{
    const int lo = c << 4, hi = (lo + 16 < n ? lo + 16 : n);
    return (uint32_t)((hi - lo + 3) / 4);
}

/* Face luma: mean of the grid cells whose centre lies inside the box (virtual pixels x0, y0, x1, y1 of quarter-turn k), or
 * of the cell that holds the box centre when none does. NaN without a grid. */
DPV_AIM_FN static float aim_face_luma(const dpv_aim_t *a, const mpg_image_t *img, const float box[4])
{
    float ax, ay, bx, by, px0, px1, py0, py1;
    uint32_t sum = 0, n = 0;
    int cx, cy;
    if (!a->gw || !a->gh) return NAN;
    mpg_orient_to_physical(img->orient_k, img->w, img->h, box[0], box[1], &ax, &ay);
    mpg_orient_to_physical(img->orient_k, img->w, img->h, box[2], box[3], &bx, &by);
    px0 = ax < bx ? ax : bx;
    px1 = ax < bx ? bx : ax;
    py0 = ay < by ? ay : by;
    py1 = ay < by ? by : ay;
    for (cy = 0; cy < a->gh; ++cy) {
        const float yc = (float)(cy * 16) + 7.5f;
        if (yc < py0 || yc > py1) continue;
        for (cx = 0; cx < a->gw; ++cx) {
            const float xc = (float)(cx * 16) + 7.5f;
            if (xc < px0 || xc > px1) continue;
            sum += a->grid[cy * a->gw + cx];
            n += cell_samples(cx, img->w) * cell_samples(cy, img->h);
        }
    }
    if (!n) {   /* a box smaller than a cell: the cell under its centre */
        const float mx = 0.5f * (px0 + px1), my = 0.5f * (py0 + py1);
        if (!(mx >= 0.0f && my >= 0.0f && mx < (float)img->w && my < (float)img->h)) return NAN;
        cx = (int)mx >> 4;
        cy = (int)my >> 4;
        sum = a->grid[cy * a->gw + cx];
        n = cell_samples(cx, img->w) * cell_samples(cy, img->h);
    }
    return n ? (float)sum / (float)n : NAN;
}

/* Roll rule: returns the quarter-turn to switch to, or -1. */
DPV_AIM_FN static int aim_roll(dpv_aim_t *a, uint8_t k, float deg, uint32_t t_ms)
{
    const int q = aim_roll_q(deg);   /* modulo 4: a roll near 180 degrees that wobbles between -179 and 179 is one run */
    if (!q) {
        a->roll_q = 0;
        return -1;
    }
    if (q != a->roll_q || (uint32_t)(t_ms - a->t_roll_last_ms) > DPV_AIM_ROLL_GAP_MS) {
        a->roll_q = (int8_t)q;
        a->t_roll_ms = a->t_roll_last_ms = t_ms;
        return -1;
    }
    a->t_roll_last_ms = t_ms;
    if ((uint32_t)(t_ms - a->t_roll_ms) < DPV_AIM_ROLL_MS) return -1;
    a->roll_q = 0;
    return (int)((k + (uint8_t)q) & 3u);
}

/* The detector after the frame is released: Invoke, decode, weighted NMS, projection through the letterbox lb into
 * p->proj (as run_detector, which the normal path keeps). Returns the number of detections or -1; *best = top score. */
DPV_AIM_FN static int aim_detect(dpv_pipe_t *p, const mpg_roi_t *lb, int vw, int vh, float *best, uint32_t *t_det)
{
    dpv_net_t *n = p->det;
    mpg_tensor_t reg, cls;
    int nd, nm, i;
    const uint32_t t1 = now(p);
    uint32_t t0;
    *best = NAN;
    p->st.det_runs[DPV_WIN_FULL]++;
    if (n->invoke(n) != 0) {
        p->npu_errors++;
        p->npu_errors_since++;
        p->fe_invoke_failed = 1;
        return -1;
    }
    t0 = now(p);
    p->sum_det_us += t0 - t1;   /* HEALTH: the detector model's Invoke */
    p->n_det++;
#if DPV_STAGE_DBG
    dpv_sd_add(DPV_SD_DET_OUT, n->out[p->det_reg].data, n->out[p->det_reg].bytes);
    dpv_sd_add(DPV_SD_DET_OUT, n->out[p->det_cls].data, n->out[p->det_cls].bytes);
#endif
    reg = as_mpg(&n->out[p->det_reg], p->det_reg_f, MPG_NUM_ANCHORS * MPG_DET_COORDS);
    cls = as_mpg(&n->out[p->det_cls], p->det_cls_f, MPG_NUM_ANCHORS);
    nd = mpg_detector_decode(&reg, &cls, (const float(*)[2])p->anchors, p->tr.opt.min_det_score, p->dets, DPV_MAX_DETS);
    nm = nd > 0 ? mpg_nms_weighted(p->dets, nd, DPV_NMS_IOU, p->idx_work, p->merged, DPV_MAX_DETS) : 0;
    for (i = 0; i < nm; ++i) {
        mpg_detection_project(&p->merged[i], lb, vw, vh, &p->proj[i]);
        if (!(p->proj[i].score <= *best)) *best = p->proj[i].score;   /* NaN-safe max */
    }
    *t_det += now(p) - t1;
    return nm;
}

DPV_AIM_FN int dpv_pipe_aim_frame(dpv_pipe_t *p, const dpv_camframe_t *f, dpv_view_t *view, dp_frame_t *out)
{
    dpv_aim_t *a = &p->aim;
    mpg_image_t img = f->img, dimg;
    const uint32_t t_ms = f->t_ms;
    const uint32_t t_start = now(p);
    uint32_t t0, t_crop = 0, t_det = 0;
    int vw, vh, dvw, dvh, rc = 0, n = 0, det_ok = 0, det_ran = 0, face = 0, alt = 0;
    uint8_t off = 0;
    float det_best = NAN, face_luma = NAN, odds;
    uint16_t flags = DP_FF_AIM;
    mpg_roi_t lb;
    mpg_detection_t best;

    frame_defaults(out);
    out->frame_id = f->frame_id;
    out->t_cap_us = f->t_cap_us;
    p->frames++;
    p->st.frames++;
    p->st.aim_frames++;
    memset(&p->last_gaze, 0, sizeof(p->last_gaze));
    if (p->have_prev_start) {   /* frame period only: aim frames feed no gaze-rate decision */
        const uint32_t period = t_start - p->t_prev_start_us;
        dpv_stage_add(&p->st, DPV_ST_PERIOD, period);
#if DPV_RUN_HIST
        run_hist_frame(&p->st, period);
#endif
    }
    p->t_prev_start_us = t_start;
    p->have_prev_start = 1;
    p->prev_gaze_us = 0;
    p->prev_gaze_skipped = 0;
    if (!a->on) dpv_pipe_aim_begin(p, t_ms);
    if (a->k != p->orient.k) aim_new_k(a, p->orient.k, t_ms);   /* k set from outside (SET_ORIENT) */
    a->frames++;
    a->skip = 0;
    img.orient_k = p->orient.k;
    mpg_image_virtual_size(&img, &vw, &vh);
    /* search (alt 1): no face at k for DPV_AIM_SEARCH_MS: every second frame tries the next other quarter-turn instead of k;
     * probe (alt 2): a face at k on the last frame at k and the probe due (dpv_pipe.h) */
    if ((uint32_t)(t_ms - a->t_face_ms) >= DPV_AIM_SEARCH_MS) {
        a->alt_phase ^= 1u;
        alt = a->alt_phase;
        a->best_off = 0;   /* probe candidates were measured against a face at k that is gone */
    } else {
        a->alt_phase = 0;
        if (a->k_ok && !a->probe_cd) alt = 2;
    }
    if (alt && a->try_step == 0u) {   /* a new round: its order (the side the last face at k leaned to, else the half-turn,
                                       * first) and no candidate yet */
        a->alt_first = a->roll_deg >= DPV_AIM_PROBE_ROLL_DEG ? 1u : a->roll_deg <= -DPV_AIM_PROBE_ROLL_DEG ? 3u : 2u;
        a->best_off = 0;
        a->best_ratio = DPV_AIM_PROBE_MARGIN;
    }
    dimg = img;
    if (alt) {
        off = aim_alt(a);
        dimg.orient_k = (uint8_t)((p->orient.k + off) & 3u);
    }
    mpg_image_virtual_size(&dimg, &dvw, &dvh);
#if DPV_STAGE_DBG
    dpv_sd_begin();
    dpv_sd_add_rows(DPV_SD_Y, img.p0, img.w, img.stride0, img.h);
    if (img.u && img.v) {
        dpv_sd_add_rows(DPV_SD_UV, img.u, img.w / 2, img.stride_uv, img.h / 2);
        dpv_sd_add_rows(DPV_SD_UV, img.v, img.w / 2, img.stride_uv, img.h / 2);
    }
#endif
    p->fe_invoke_failed = 0;

    /* ---- 1. every read of the camera frame ---- */
    t0 = now(p);
    if (p->net_errors == 0) {
        det_ok = detector_input(p, &dimg, &p->det->in[0], NULL, &lb) == MPG_OK;
        if (!det_ok) rc = -1;
#if DPV_STAGE_DBG
        if (det_ok) dpv_sd_add(DPV_SD_DET_IN, p->det->in[0].data, p->det->in[0].bytes);
#endif
    }
    if (view && dpv_view_want(view, f->t_ms)) {
#if DPV_TIM_AGE
        const uint32_t tv = now(p);
        dpv_view_capture(view, &img, f->frame_id, f->t_ms);
        p->st.view_cap_us += now(p) - tv;
        p->st.view_caps++;
#else
        dpv_view_capture(view, &img, f->frame_id, f->t_ms);
#endif
    }
    out->scene_luma = to_u8(mpg_luma_mean(&img, 0.0f, 0.0f, (float)vw, (float)vh, 8));
    p->ir_last = (uint8_t)ir_scene(&img);
    aim_luma_grid(a, &img);
    t_crop = now(p) - t0;

    /* ---- 2. the camera frame is dead: the platform encodes the picture and starts the next capture ---- */
    if (p->release_frame) p->release_frame(p->ctx);

    /* ---- 3. detector Invoke while the next frame is captured ---- */
    if (det_ok) {
        n = aim_detect(p, &lb, dvw, dvh, &det_best, &t_det);
        if (n < 0) {
            rc = -1;
            n = 0;
        }
        det_ran = 1;
        if (alt) a->alt_runs++;
    }
    face = n > 0 && pick_largest(p, n, dvw, dvh, &best);
    odds = det_best / (1.0f - det_best);   /* detector odds of the best detection (NaN without one) */
    if (alt) {
        const float r = face ? aim_eye_roll(&best, dvw, dvh) : NAN;
        int knew = -1;
        if (alt == 1) {   /* search: the first hit, turned by its own roll */
            if (face) knew = (int)((dimg.orient_k + (uint8_t)aim_roll_q(r)) & 3u);
        } else {          /* probe: the detector odds against those of the last face at k */
            const float ratio = odds / a->k_odds;   /* NaN without a face */
            a->probe_runs++;
            if (fabsf(r) < DPV_AIM_PROBE_ROLL_DEG) {
                if (ratio >= DPV_AIM_PROBE_FAST) knew = (int)dimg.orient_k;
                else if (ratio > a->best_ratio) {   /* over DPV_AIM_PROBE_MARGIN and the round's best so far */
                    a->best_off = off;
                    a->best_ratio = ratio;
                }
            }
            if (a->probe_n) a->probe_n--;
            a->probe_cd = (uint8_t)(a->probe_n ? 1u : DPV_AIM_PROBE_EVERY - 1u);
        }
        a->try_step = (uint8_t)(a->try_step >= 2u ? 0u : a->try_step + 1u);
        if (alt == 2 && !a->try_step && knew < 0 && a->best_off)   /* the end of a round of three probes: its best */
            knew = (int)((p->orient.k + a->best_off) & 3u);
        if (knew >= 0 && knew != (int)p->orient.k) {
            if (alt == 1) a->search_switches++;
            else a->probe_switches++;
            p->orient.k = (uint8_t)knew;
            p->orient.switches++;
            aim_new_k(a, p->orient.k, t_ms);
        }
        if (face && knew == (int)dimg.orient_k) {   /* switched to the hit's quarter-turn: this FRAME reports it at the new k */
            img = dimg;   /* (k_ok stays 0: the next frame runs at the new k, so its picture goes out, then the burst) */
            vw = dvw;
            vh = dvh;
        } else {          /* this FRAME has no face at its k (img, the old k unless the switch went elsewhere) */
            if (knew == (int)a->k && alt == 1) a->t_face_ms = t_ms;   /* the search found the face at k after all */
            a->skip = (uint8_t)(alt == 2);   /* a probe frame without a face to report: no FRAME, no picture */
            face = 0;
            det_ran = 0;
            det_best = NAN;
        }
    } else {
        a->k_ok = (uint8_t)face;
        a->k_odds = odds;
        if (a->probe_cd) a->probe_cd--;
    }
    {   /* face time at k (lock rule): a probe frame that kept k counts when the frame at k before it had the face */
        const uint32_t dt = a->have_prev ? (uint32_t)(t_ms - a->t_prev_ms) : 0u;
        if (face || (a->skip && a->k_ok)) a->face_ms += dt < DPV_AIM_FACE_DT_MAX_MS ? dt : DPV_AIM_FACE_DT_MAX_MS;
        a->t_prev_ms = t_ms;
        a->have_prev = 1;
    }
    if (face) {
        const float ex0 = best.kp[0][0] * (float)vw, ey0 = best.kp[0][1] * (float)vh;   /* subject's right eye */
        const float ex1 = best.kp[1][0] * (float)vw, ey1 = best.kp[1][1] * (float)vh;   /* subject's left eye */
        const float dx = ex1 - ex0, dy = ey1 - ey0;
        int knew;
        flags |= DP_FF_FACE;
        out->face_box[0] = best.xmin * (float)vw;
        out->face_box[1] = best.ymin * (float)vh;
        out->face_box[2] = best.xmax * (float)vw;
        out->face_box[3] = best.ymax * (float)vh;
        out->lm_box[0] = best.xmin;
        out->lm_box[1] = best.ymin;
        out->lm_box[2] = best.xmax;
        out->lm_box[3] = best.ymax;
        out->eye_px[0] = 0.5f * (ex0 + ex1);
        out->eye_px[1] = 0.5f * (ey0 + ey1);
        out->iod_px = sqrtf(dx * dx + dy * dy) * DPV_AIM_IOD_SCALE;
        a->roll_deg = aim_eye_roll(&best, vw, vh);
        out->head_ypr_deg[2] = a->roll_deg;
        face_luma = aim_face_luma(a, &img, out->face_box);
        a->t_face_ms = t_ms;
        p->orient.t_last_face_ms = t_ms;
        knew = aim_roll(a, p->orient.k, a->roll_deg, t_ms);
        if (knew >= 0 && knew != (int)a->left_k) {   /* sideways face: from the next frame the picture and the detector run
                                                       * at the upright k (never back to the quarter-turn k last left) */
            p->orient.k = (uint8_t)knew;
            p->orient.switches++;
            a->roll_switches++;
            aim_new_k(a, p->orient.k, t_ms);
        }
    } else if (a->roll_q && (uint32_t)(t_ms - a->t_roll_last_ms) > DPV_AIM_ROLL_GAP_MS) {
        a->roll_q = 0;
    }
    if (det_ran) dpv_stage_add(&p->st, DPV_ST_DET, t_det);
    dpv_stage_add(&p->st, DPV_ST_CROP, t_crop);

    if (det_ran) flags |= DP_FF_DET_RAN;
    if (p->ir_last) flags |= DP_FF_IR;
    if (DPV_IMAGE_MIRRORED) flags |= DP_FF_MIRRORED;
    out->flags = flags;
    out->det_score = det_ran ? det_best : NAN;
    out->presence = NAN;
    out->face_luma = face ? to_u8(face_luma) : 0;
    out->orient_k = (uint8_t)img.orient_k;
    out->img_w = (uint16_t)vw;
    out->img_h = (uint16_t)vh;
    {
        const uint32_t ms = (now(p) - t_start + 500u) / 1000u;
        out->proc_ms = (uint16_t)(ms > 65535u ? 65535u : ms);
    }
    return rc;
}
