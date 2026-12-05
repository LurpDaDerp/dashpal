/* ROI tracker (ARCHITECTURE.md section 3): MediaPipe VIDEO mode with one face (the ROI of frame N from frame N-1's
 * landmarks, the detector only without a track), plus a periodic detector refresh that re-anchors the ROI on the largest
 * face, or the detector on every frame (gaze-deploy's validated H_hyb front end). No landmark smoothing. */
#include "mpg_internal.h"

void mpg_track_default_opts(mpg_track_opts_t *o)
{
    o->min_presence = 0.5f;
    o->min_det_score = 0.5f;
    o->det_refresh_ms = 1000u;
    o->det_every_frame = 0;
    o->assoc_iou = 0.0f;
}

void mpg_track_init(mpg_tracker_t *tr, const mpg_track_opts_t *o)
{
    if (o) tr->opt = *o;
    else mpg_track_default_opts(&tr->opt);
    mpg_track_reset(tr);
}

void mpg_track_reset(mpg_tracker_t *tr)
{
    tr->has_roi = 0;
    tr->roi_from_detector = 0;
    tr->t_last_det_ms = 0;
    tr->det_ever = 0;
    tr->det_score = mpg_nanf();
    tr->roi.cx = tr->roi.cy = tr->roi.w = tr->roi.h = tr->roi.rotation = 0.0f;
}

int mpg_track_need_detector(const mpg_tracker_t *tr, uint32_t t_ms)
{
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
        if (roi_ok(&r) && from_landmarks && tr->opt.assoc_iou > 0.0f && mpg_roi_iou(&r, &tr->roi) > tr->opt.assoc_iou) {
            tr->det_score = dets[k].score;   /* the detector sees the tracked face: the landmark ROI stays (association) */
        } else if (roi_ok(&r)) {
            tr->roi = r;
            tr->has_roi = 1;
            tr->roi_from_detector = 1;
            tr->det_score = dets[k].score;
        }
    }
    /* a miss keeps the tracked ROI (MediaPipe falls back to the previous frame's landmark ROI) */
    return tr->has_roi;
}

int mpg_track_landmarks(mpg_tracker_t *tr, const float *lm, float presence, int img_w, int img_h)
{
    if (lm && presence >= tr->opt.min_presence && img_w > 0 && img_h > 0) {
        int fin = 1;
        for (int i = 0; i < MPG_NUM_LANDMARKS && fin; ++i) fin = isfinite(lm[3 * i]) && isfinite(lm[3 * i + 1]);
        if (fin) {
            const mpg_roi_t r = mpg_roi_from_landmarks(lm, img_w, img_h);
            if (roi_ok(&r)) {
                tr->roi = r;
                tr->has_roi = 1;
                tr->roi_from_detector = 0;
                return 1;
            }
        }
    }
    /* low presence, non-finite landmarks or an unusable ROI: the track is lost, the next frame runs the detector */
    tr->has_roi = 0;
    tr->roi_from_detector = 0;
    return 0;
}
