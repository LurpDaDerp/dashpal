/* Face acquisition and the face window: see dpv_acq.h. tools/we2/frontend_ref.py (FrontEnd, mode 'zoom') is the Python
 * twin; tests/test_we2_acq.py checks that both choose the same windows frame by frame. */
#if ((defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)) && defined(__arm__)
#pragma GCC optimize("Os")   /* console and camera twins only: ITCM room (dpv_main.c, top); a few window choices per frame */
#endif
#include "dpv_acq.h"

#include <math.h>
#include <string.h>

static mpg_roi_t square(float cx, float cy, float side)
{
    mpg_roi_t r;
    r.cx = cx;
    r.cy = cy;
    r.w = side;
    r.h = side;
    r.rotation = 0.0f;
    return r;
}

/* Sort key: squared distance from the frame centre in units of 16 px^2, rounded, so tiles placed symmetrically (equal
 * distance in exact arithmetic) compare equal whatever the float rounding (FMA on the WE2, none on the host). */
static long centre_key(const mpg_roi_t *r, int vw, int vh)
{
    const float dx = r->cx - 0.5f * (float)vw, dy = r->cy - 0.5f * (float)vh;
    return (long)((dx * dx + dy * dy) / 16.0f + 0.5f);
}

/* Centred 2x window, then for each tile size the grid ceil(2W/s - 1) x ceil(2H/s - 1) (half-overlapping, corners to
 * corners), each grid ordered by distance from the frame centre (stable: row by row among equals). 1 + 6 + 24 = 31 tiles
 * at 640 x 480. */
static void build_tiles(dpv_acq_t *a, int vw, int vh)
{
    static const float sides[2] = {DPV_ACQ_TILE_2X, DPV_ACQ_TILE_3X};
    int k, i, j, n = 0;
    a->tiles[n++] = square(0.5f * (float)vw, 0.5f * (float)vh, sides[0]);
    for (k = 0; k < 2; ++k) {
        const float s = sides[k];
        const int first = n;
        int nx = (int)ceilf(2.0f * (float)vw / s - 1.0f), ny = (int)ceilf(2.0f * (float)vh / s - 1.0f);
        if (nx < 1) nx = 1;
        if (ny < 1) ny = 1;
        for (j = 0; j < ny; ++j)
            for (i = 0; i < nx && n < DPV_ACQ_MAX_TILES; ++i) {
                const float cx = nx > 1 ? 0.5f * s + ((float)vw - s) * (float)i / (float)(nx - 1) : 0.5f * (float)vw;
                const float cy = ny > 1 ? 0.5f * s + ((float)vh - s) * (float)j / (float)(ny - 1) : 0.5f * (float)vh;
                a->tiles[n++] = square(cx, cy, s);
            }
        for (i = first + 1; i < n; ++i) {   /* insertion sort by distance from the centre (stable) */
            const mpg_roi_t t = a->tiles[i];
            const long d = centre_key(&t, vw, vh);
            for (j = i; j > first && centre_key(&a->tiles[j - 1], vw, vh) > d; --j) a->tiles[j] = a->tiles[j - 1];
            a->tiles[j] = t;
        }
    }
    a->n_tiles = n;
    a->vw = vw;
    a->vh = vh;
}

void dpv_acq_init(dpv_acq_t *a, int enabled)
{
    memset(a, 0, sizeof(*a));
    a->enabled = (uint8_t)(enabled != 0);
}

void dpv_acq_reset(dpv_acq_t *a)
{
    a->tile_i = 0;
    a->have_last = 0;
    a->have_full = 0;
    a->win_mode = 0;
    a->have_size = 0;
}

float dpv_acq_window_side(const mpg_roi_t *roi)
{
    const float side = DPV_ACQ_WIN_PER_ROI * (roi->w > roi->h ? roi->w : roi->h);
    return side >= DPV_ACQ_WIN_MIN ? side : DPV_ACQ_WIN_MIN;   /* NaN gives the minimum */
}

int dpv_acq_face_window(dpv_acq_t *a, const mpg_roi_t *roi, int vw, int vh, mpg_roi_t *win)
{
    const float big = (float)(vw > vh ? vw : vh);
    const float side = dpv_acq_window_side(roi);
    const float limit = (a->win_mode ? DPV_ACQ_WIN_EXIT : DPV_ACQ_WIN_ENTER) * big;
    if (!(side < limit)) {
        a->win_mode = 0;
        return 0;
    }
    a->win_mode = 1;
    *win = square(roi->cx, roi->cy, side);
    return 1;
}

int dpv_acq_refresh_due(dpv_acq_t *a, uint32_t t_ms)
{
    if (a->have_full && (uint32_t)(t_ms - a->t_full_ms) < DPV_ACQ_REFRESH_MS) return 0;
    a->have_full = 1;
    a->t_full_ms = t_ms;
    return 1;
}

int dpv_acq_next(dpv_acq_t *a, int vw, int vh, uint32_t t_ms, mpg_roi_t *win)
{
    if (a->have_last && (uint32_t)(t_ms - a->t_lost_ms) < DPV_ACQ_LAST_MS) {
        const float big = (float)(vw > vh ? vw : vh);
        float side = dpv_acq_window_side(&a->last_roi);
        if (!(side < big)) side = DPV_ACQ_TILE_2X;   /* a large face: the full frame has just missed it, try a 2x window */
        a->have_last = 0;   /* tried once */
        *win = square(a->last_roi.cx, a->last_roi.cy, side);
        return DPV_WIN_LAST;
    }
    if (a->vw != vw || a->vh != vh || a->n_tiles == 0) build_tiles(a, vw, vh);
    *win = a->tiles[a->tile_i % a->n_tiles];
    a->tile_i = (uint16_t)((a->tile_i + 1u) % (uint16_t)a->n_tiles);
    return DPV_WIN_TILE;
}

void dpv_acq_found(dpv_acq_t *a, int via_full, uint32_t t_ms)
{
    a->tile_i = 0;
    a->win_mode = 0;
    a->have_full = (uint8_t)(via_full != 0);
    a->t_full_ms = t_ms;
}

void dpv_acq_tracked(dpv_acq_t *a, const mpg_roi_t *roi, uint32_t t_ms)
{
    a->have_size = 1;
    a->size_px = roi->w > roi->h ? roi->w : roi->h;
    a->t_size_ms = t_ms;
}

int dpv_acq_size_ok(dpv_acq_t *a, const mpg_detection_t *det, int vw, int vh, uint32_t t_ms)
{
    mpg_roi_t r;
    float side;
    if (!a->have_size || (uint32_t)(t_ms - a->t_size_ms) >= DPV_ACQ_SIZE_MEMORY_MS) return 1;
    r = mpg_roi_from_detection(det, vw, vh);
    side = r.w > r.h ? r.w : r.h;
    if (side >= DPV_ACQ_MIN_SIZE_RATIO * a->size_px) return 1;
    a->rejected++;
    return 0;
}

void dpv_acq_lost(dpv_acq_t *a, const mpg_roi_t *roi, uint32_t t_ms)
{
    a->have_last = 1;
    a->last_roi = *roi;
    a->t_lost_ms = t_ms;
    a->win_mode = 0;
}

static float area(const mpg_detection_t *d)
{
    return (d->xmax - d->xmin) * (d->ymax - d->ymin);
}

int dpv_acq_inside(const mpg_detection_t *d, const mpg_roi_t *roi, int vw, int vh)
{
    const float cx = 0.5f * (d->xmin + d->xmax) * (float)vw, cy = 0.5f * (d->ymin + d->ymax) * (float)vh;
    return fabsf(cx - roi->cx) <= 0.5f * roi->w && fabsf(cy - roi->cy) <= 0.5f * roi->h;
}

int dpv_acq_switch(const mpg_detection_t *full, const mpg_detection_t *win, const mpg_roi_t *roi, int vw, int vh)
{
    const float cx = 0.5f * (full->xmin + full->xmax) * (float)vw, cy = 0.5f * (full->ymin + full->ymax) * (float)vh;
    const int inside = fabsf(cx - roi->cx) <= 0.5f * roi->w && fabsf(cy - roi->cy) <= 0.5f * roi->h;
    if (!win) return 1;
    return area(full) > area(win) && !inside;
}
