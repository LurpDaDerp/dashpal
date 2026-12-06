/* ROI tracker (ARCHITECTURE.md section 3): MediaPipe VIDEO mode with one face (the ROI of frame N from frame N-1's
 * landmarks, the detector only without a track), plus a periodic detector refresh that re-anchors the ROI on the largest
 * face, or the detector on every frame (gaze-deploy's validated H_hyb front end), or tracker-only mode (the detector only to
 * acquire or re-acquire, F1; mpgraph.h). No landmark smoothing. */
#include "mpg_internal.h"

void mpg_track_default_opts(mpg_track_opts_t *o)
{
    o->min_presence = 0.5f;
    o->min_det_score = 0.5f;
    o->det_refresh_ms = 1000u;
    o->det_every_frame = 0;
    o->assoc_iou = 0.0f;
    o->track_only = 0;
    o->redetect_ms = 3000u;
    o->conf_presence = 0.9f;
    o->conf_frames = 2;
    o->jump_size = 1.25f;
    o->jump_pos = 0.25f;
    o->drift_size = 1.3f;
    o->roi_mode = 0;
    o->deq[0] = o->deq[1] = 1.0f;
    o->deq[2] = o->deq[3] = 0.0f;
}

void mpg_track_init(mpg_tracker_t *tr, const mpg_track_opts_t *o)
{
    int i;
    if (o) tr->opt = *o;
    else mpg_track_default_opts(&tr->opt);
    for (i = 0; i < MPG_REDET_N; ++i) tr->n_redet[i] = 0;
    tr->n_track_frames = tr->n_det_frames = 0;
    mpg_track_reset(tr);
}

void mpg_track_reset(mpg_tracker_t *tr)
{
    tr->has_roi = 0;
    tr->roi_from_detector = 0;
    tr->t_last_det_ms = 0;
    tr->det_ever = 0;
    tr->det_score = mpg_nanf();
    tr->redetect = 0;
    tr->low_run = 0;
    tr->ref_side = 0.0f;
    tr->have_det_roi = 0;
    tr->roi.cx = tr->roi.cy = tr->roi.w = tr->roi.h = tr->roi.rotation = 0.0f;
}

int mpg_track_need_detector(const mpg_tracker_t *tr, uint32_t t_ms)
{
    if (tr->opt.track_only) {
        if (!tr->has_roi || !tr->det_ever || tr->redetect) return 1;
        return tr->opt.redetect_ms != 0u && (uint32_t)(t_ms - tr->t_last_det_ms) >= tr->opt.redetect_ms;
    }
    if (tr->opt.det_every_frame || !tr->has_roi || !tr->det_ever) return 1;
    return tr->opt.det_refresh_ms != 0u && (uint32_t)(t_ms - tr->t_last_det_ms) >= tr->opt.det_refresh_ms;
}

/* a ROI the warps accept: finite, positive size, within MPG_ROI_MAX-like bounds (1e6 px) */
static int roi_ok(const mpg_roi_t *r)
{
    const float lim = 1.0e6f;
    return isfinite(r->cx) && isfinite(r->cy) && isfinite(r->w) && isfinite(r->h) && isfinite(r->rotation) && fabsf(r->cx) <= lim &&
           fabsf(r->cy) <= lim && r->w > 0.0f && r->h > 0.0f && r->w <= lim && r->h <= lim;
}

int mpg_track_detections(mpg_tracker_t *tr, const mpg_detection_t *dets, int n, int img_w, int img_h, uint32_t t_ms)
{
    const int from_landmarks = tr->has_roi && !tr->roi_from_detector;   /* the previous frame's landmarks set the ROI */
    if (tr->opt.track_only && tr->has_roi && tr->det_ever && !tr->redetect) tr->n_redet[MPG_REDET_PERIODIC]++;
    if (tr->opt.track_only) tr->n_det_frames++;
    tr->redetect = 0;
    tr->low_run = 0;
    tr->det_ever = 1;
    tr->t_last_det_ms = t_ms;
    tr->roi_from_detector = 0;
    /* the largest detection that passes min_det_score (MediaPipe's min_face_detection_confidence floor) */
    int k = -1;
    float best = -1.0f;
    for (int i = 0; dets && i < n; ++i) {
        const mpg_detection_t *d = &dets[i];
        if (!(d->score >= tr->opt.min_det_score)) continue;
        const float a = (d->xmax - d->xmin) * (float)img_w * (d->ymax - d->ymin) * (float)img_h;
        if (a > best) {
            best = a;
            k = i;
        }
    }
    if (k >= 0) {
        const mpg_roi_t r = mpg_roi_from_detection(&dets[k], img_w, img_h);
        tr->last_det_roi = r;
        tr->have_det_roi = 1;
        if (roi_ok(&r) && from_landmarks && tr->opt.assoc_iou > 0.0f && mpg_roi_iou(&r, &tr->roi) > tr->opt.assoc_iou) {
            tr->det_score = dets[k].score;   /* the detector sees the tracked face: the landmark ROI stays (association) */
            tr->ref_side = sqrtf(tr->roi.w * tr->roi.h);   /* the detector confirmed this landmark ROI's size */
        } else if (roi_ok(&r)) {
            tr->roi = r;
            tr->has_roi = 1;
            tr->roi_from_detector = 1;
            tr->det_score = dets[k].score;
            tr->ref_side = 0.0f;   /* another ROI definition: the next landmark ROI sets the reference */
        }
    } else if (from_landmarks) {
        tr->ref_side = sqrtf(tr->roi.w * tr->roi.h);   /* a miss keeps the landmark ROI as it is */
    }
    /* a miss keeps the tracked ROI (MediaPipe falls back to the previous frame's landmark ROI) */
    return tr->has_roi;
}

/* Tracker-only mode: decide from this frame's landmark ROI r (and the ROI tr->roi the landmarks were found on) whether the
 * next frame runs the detector; counts the cause. */
static void track_only_checks(mpg_tracker_t *tr, const mpg_roi_t *r, float presence)
{
    const mpg_track_opts_t *o = &tr->opt;
    const float side = sqrtf(r->w * r->h);
    int cause = -1;
    tr->n_track_frames++;
    tr->low_run = presence < o->conf_presence ? tr->low_run + 1 : 0;
    if (o->conf_frames > 0 && tr->low_run >= o->conf_frames) cause = MPG_REDET_CONF;
    if (cause < 0 && !tr->roi_from_detector) {   /* jumps only between two landmark ROIs (same definition) */
        const float prev = sqrtf(tr->roi.w * tr->roi.h);
        const float q = side / prev, dx = r->cx - tr->roi.cx, dy = r->cy - tr->roi.cy;
        if (o->jump_size > 1.0f && (q > o->jump_size || q * o->jump_size < 1.0f)) cause = MPG_REDET_SIZE;
        else if (o->jump_pos > 0.0f && dx * dx + dy * dy > (o->jump_pos * prev) * (o->jump_pos * prev)) cause = MPG_REDET_POS;
    }
    if (tr->ref_side <= 0.0f) {
        tr->ref_side = side;
    } else if (cause < 0 && o->drift_size > 1.0f) {
        const float q = side / tr->ref_side;
        if (q > o->drift_size || q * o->drift_size < 1.0f) cause = MPG_REDET_DRIFT;
    }
    if (cause >= 0 && !tr->redetect) {
        tr->redetect = 1;
        tr->n_redet[cause]++;
    }
}

int mpg_track_landmarks(mpg_tracker_t *tr, const float *lm, float presence, int img_w, int img_h)
{
    if (lm && presence >= tr->opt.min_presence && img_w > 0 && img_h > 0) {
        int fin = 1;
        for (int i = 0; i < MPG_NUM_LANDMARKS && fin; ++i) fin = isfinite(lm[3 * i]) && isfinite(lm[3 * i + 1]);
        if (fin) {
            const mpg_roi_t r = tr->opt.roi_mode == 1 ? mpg_roi_from_landmarks_deq(lm, img_w, img_h, tr->opt.deq)
                                                       : mpg_roi_from_landmarks(lm, img_w, img_h);
            if (roi_ok(&r)) {
                if (tr->opt.track_only) track_only_checks(tr, &r, presence);
                tr->roi = r;
                tr->has_roi = 1;
                tr->roi_from_detector = 0;
                return 1;
            }
        }
    }
    /* low presence, non-finite landmarks or an unusable ROI: the track is lost, the next frame runs the detector */
    if (tr->opt.track_only && tr->has_roi) tr->n_redet[MPG_REDET_LOST]++;
    tr->has_roi = 0;
    tr->roi_from_detector = 0;
    return 0;
}
