/* Scene-motion level: see dpv_motion.h. */
#include "dpv_motion.h"

#include <math.h>
#include <string.h>

#include "dp_link.h"
#include "dpv_config.h"

#if defined(__ARM_FEATURE_SAT) && __ARM_FEATURE_SAT
#include <arm_acle.h>
#define sat8(d) __ssat((d), 8)   /* one SSAT on the M55 */
#else
static inline int sat8(int d)
{
    return d > 127 ? 127 : d < -128 ? -128 : d;   /* the same saturation to -128 .. 127 */
}
#endif

#if DPV_MOT_MAX_CX * DPV_MOT_MAX_CY > 64
#error "the cell mask is one uint64_t"
#endif

void dpv_motion_init(dpv_motion_t *m)
{
    memset(m, 0, sizeof(*m));
    m->prm.thr_mul_q4 = DPV_MOT_THR_MUL_Q4;
    m->prm.thr_add = DPV_MOT_THR_ADD;
    m->prm.thr_min = DPV_MOT_THR_MIN;
    m->prm.thr_max = DPV_MOT_THR_MAX;
    m->prm.act_pct = DPV_MOT_ACT_PCT;
    m->prm.l1 = DPV_MOT_L1;
    m->prm.l2 = DPV_MOT_L2;
    m->prm.l3 = DPV_MOT_L3;
    m->prm.min_cells = DPV_MOT_MIN_CELLS;
    m->prm.row_min = DPV_MOT_ROW_MIN;
    m->prm.cell_min = DPV_MOT_CELL_MIN;
    m->prm.max_gap_ms = DPV_MOT_MAX_GAP_MS;
    m->prm.hold_ms = DPV_MOT_MASK_HOLD_MS;
    m->prm.need_box = DPV_MOT_NEED_BOX;
    m->prm.head_hw = DPV_MOT_HEAD_HW;
    m->prm.head_top = DPV_MOT_HEAD_TOP;
    m->prm.body_hw = DPV_MOT_BODY_HW;
}

void dpv_motion_invalidate(dpv_motion_t *m)
{
    m->valid = 0;
    m->have_diff = 0;
    m->have_box = 0;
}

/* The driver box from the ROI: head part (x0, y0, x1, y1) and body part, virtual pixels. */
static void driver_box(const dpv_motion_prm_t *q, const mpg_roi_t *r, float *b)
{
    const float c = fabsf(cosf(r->rotation)), s = fabsf(sinf(r->rotation));
    const float ex = 0.5f * (r->w * c + r->h * s), ey = 0.5f * (r->w * s + r->h * c);   /* half-extents of the rotated ROI */
    b[0] = r->cx - q->head_hw * ex;
    b[1] = r->cy - q->head_top * ey;
    b[2] = r->cx + q->head_hw * ex;
    b[3] = r->cy + ey;
    b[4] = r->cx - q->body_hw * ex;
    b[5] = r->cy + ey;
    b[6] = r->cx + q->body_hw * ex;
    b[7] = 1.0e7f;   /* down to the bottom of the upright picture */
}

float dpv_motion_sample(dpv_motion_t *m, const mpg_image_t *img, const mpg_roi_t *roi, uint32_t t_ms)
{
    int vw, vh, gw, gh, r, c, cmp;
    uint32_t sum = 0;
#if DPV_MOT_DISABLE   /* reference build (tests/test_we2_motion.py): the scene-luma call this pass replaced, nothing else */
    (void)m;
    (void)roi;
    (void)t_ms;
    (void)gw;
    (void)gh;
    (void)r;
    (void)c;
    (void)cmp;
    (void)sum;
    vw = vh = 0;
    if (img && img->p0) mpg_image_virtual_size(img, &vw, &vh);
    return mpg_luma_mean(img, 0.0f, 0.0f, (float)vw, (float)vh, DPV_MOT_STEP);
#endif
    if (!img || !img->p0 || img->w <= 0 || img->h <= 0) {
        dpv_motion_invalidate(m);
        return mpg_luma_mean(img, 0.0f, 0.0f, 0.0f, 0.0f, DPV_MOT_STEP);   /* NaN, as before */
    }
    mpg_image_virtual_size(img, &vw, &vh);
    gw = (img->w + DPV_MOT_STEP - 1) / DPV_MOT_STEP;
    gh = (img->h + DPV_MOT_STEP - 1) / DPV_MOT_STEP;
    if (gw > DPV_MOT_MAX_GW || gh > DPV_MOT_MAX_GH || gw * gh > DPV_MOT_MAX_SAMPLES) {   /* not a camera frame: luma only */
        dpv_motion_invalidate(m);
        return mpg_luma_mean(img, 0.0f, 0.0f, (float)vw, (float)vh, DPV_MOT_STEP);
    }
    cmp = m->valid && m->gw == gw && m->gh == gh && m->W == img->w && m->H == img->h && m->k == (uint8_t)(img->orient_k & 3) &&
          (uint32_t)(t_ms - m->t_ms) <= (uint32_t)m->prm.max_gap_ms;
    /* the frame pass: mpg_luma_mean's grid (rows 0, 8, ..; columns 0, 8, ..; anchored at the physical top-left corner, which
     * the whole virtual frame maps to at every quarter-turn) */
    for (r = 0; r < gh; ++r) {
        const uint8_t *row = img->p0 + (long)(r * DPV_MOT_STEP) * img->stride0;
        uint8_t *pv = m->prev + r * gw;
        int8_t *dd = m->diff + r * gw;
        if (img->fmt == MPG_FMT_RGB888) {   /* host test frames only */
            for (c = 0; c < gw; ++c) {
                const uint8_t *p = row + 3 * c * DPV_MOT_STEP;
                const int v = (int)((77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8);
                int d = v - (int)pv[c];
                sum += (uint32_t)v;
                d = sat8(d);
                dd[c] = (int8_t)d;
                pv[c] = (uint8_t)v;
            }
        } else if (cmp) {
            for (c = 0; c < gw; ++c) {
                const int v = row[c * DPV_MOT_STEP];
                int d = v - (int)pv[c];
                sum += (uint32_t)v;
                d = sat8(d);
                dd[c] = (int8_t)d;
                pv[c] = (uint8_t)v;
            }
        } else {
            for (c = 0; c < gw; ++c) {
                const uint8_t v = row[c * DPV_MOT_STEP];
                sum += v;
                pv[c] = v;
            }
        }
    }
    m->have_diff = (uint8_t)cmp;
    m->valid = 1;
    m->gw = (uint16_t)gw;
    m->gh = (uint16_t)gh;
    m->W = img->w;
    m->H = img->h;
    m->k = (uint8_t)(img->orient_k & 3);
    m->t_ms = t_ms;
    /* driver mask source: this frame's ROI, else the held one */
    if (roi && isfinite(roi->cx) && isfinite(roi->cy) && isfinite(roi->w) && isfinite(roi->h) && isfinite(roi->rotation)) {
        driver_box(&m->prm, roi, m->box);
        m->have_box = 1;
        m->box_k = m->k;
        m->t_box_ms = t_ms;
    }
    m->use_box = m->have_box && m->box_k == m->k && (uint32_t)(t_ms - m->t_box_ms) <= (uint32_t)m->prm.hold_ms;
    return (float)sum / (float)(gw * gh);
}

/* The samples inside the virtual box (x0, y0, x1, y1): physical sample columns c0..c1 and rows r0..r1 (inclusive); 0 if
 * none. */
static int box_samples(const dpv_motion_t *m, const float *b, int *s)
{
    const int k = m->k, vw = (k & 1) ? m->H : m->W, vh = (k & 1) ? m->W : m->H;
    const float x0 = b[0] < 0.0f ? 0.0f : b[0], y0 = b[1] < 0.0f ? 0.0f : b[1];
    const float x1 = b[2] > (float)(vw - 1) ? (float)(vw - 1) : b[2], y1 = b[3] > (float)(vh - 1) ? (float)(vh - 1) : b[3];
    float ax, ay, bx, by;
    if (!(x1 >= x0 && y1 >= y0)) return 0;   /* empty, outside, or NaN */
    mpg_orient_to_physical(k, m->W, m->H, x0, y0, &ax, &ay);
    mpg_orient_to_physical(k, m->W, m->H, x1, y1, &bx, &by);
    s[0] = (int)ceilf((ax < bx ? ax : bx) * (1.0f / DPV_MOT_STEP));
    s[1] = (int)floorf((ax < bx ? bx : ax) * (1.0f / DPV_MOT_STEP));
    s[2] = (int)ceilf((ay < by ? ay : by) * (1.0f / DPV_MOT_STEP));
    s[3] = (int)floorf((ay < by ? by : ay) * (1.0f / DPV_MOT_STEP));
    return s[1] >= s[0] && s[3] >= s[2];
}

/* The unmasked column runs [s, e) of sample row r (at most three: the complement of two masked intervals). */
static int row_runs(const dpv_motion_t *m, int nb, const int (*bs)[4], int r, int (*run)[2])
{
    int iv[2][2], ni = 0, n = 0, c = 0, i;
    for (i = 0; i < nb; ++i)
        if (r >= bs[i][2] && r <= bs[i][3]) {
            iv[ni][0] = bs[i][0];
            iv[ni][1] = bs[i][1] + 1;
            ++ni;
        }
    if (ni == 2 && iv[1][0] < iv[0][0]) {   /* order by start */
        const int a = iv[0][0], b = iv[0][1];
        iv[0][0] = iv[1][0];
        iv[0][1] = iv[1][1];
        iv[1][0] = a;
        iv[1][1] = b;
    }
    for (i = 0; i < ni; ++i) {
        if (iv[i][0] > c) {
            run[n][0] = c;
            run[n][1] = iv[i][0] < m->gw ? iv[i][0] : m->gw;
            ++n;
        }
        if (iv[i][1] > c) c = iv[i][1];
    }
    if (c < m->gw) {
        run[n][0] = c;
        run[n][1] = m->gw;
        ++n;
    }
    return n;
}

/* k-th smallest of a[0..n-1] (reorders a; Wirth's selection) */
static int kth_i8(int8_t *a, int n, int k)
{
    int l = 0, r = n - 1;
    while (l < r) {
        const int x = a[k];
        int i = l, j = r;
        do {
            while (a[i] < x) ++i;
            while (x < a[j]) --j;
            if (i <= j) {
                const int8_t t = a[i];
                a[i] = a[j];
                a[j] = t;
                ++i;
                --j;
            }
        } while (i <= j);
        if (j < k) l = i;
        if (k < i) r = j;
    }
    return a[k];
}

uint16_t dpv_motion_analyse(dpv_motion_t *m)
{
    const dpv_motion_prm_t *q = &m->prm;
    const int gw = m->gw, gh = m->gh;
    const int cxn = (gw + DPV_MOT_CELL - 1) / DPV_MOT_CELL, cyn = (gh + DPV_MOT_CELL - 1) / DPV_MOT_CELL;
    uint8_t *res = (uint8_t *)m->diff;   /* residuals replace the differences in place */
    uint8_t cnt[DPV_MOT_MAX_CX * DPV_MOT_MAX_CY], tot[DPV_MOT_MAX_CX * DPV_MOT_MAX_CY];
    int8_t tmp[DPV_MOT_MAX_GW];
    int bs[2][4], run[3][2];
    uint64_t masked = 0, act = 0;
    uint32_t n_res = 0, acc;
    int nb = 0, r, c, i, j, nr, off = 0, cells = 0, active = 0, noise, thr, level;
    m->ok = 0;
    m->act = 0;
    m->level = m->active = 0;
    if (DPV_MOT_DISABLE || !m->have_diff) return 0;
    m->have_diff = 0;   /* one analysis per sampled frame */
    if (q->need_box && !m->use_box) return 0;   /* the driver is not located: their own movement cannot be left out */
    if (m->use_box) {
        nb += box_samples(m, m->box, bs[nb]);
        nb += box_samples(m, m->box + 4, bs[nb]);
    }
    /* 1. per sensor row: the median of the unmasked differences is the row's common change; residual = |d - median| */
    memset(m->hist, 0, sizeof(m->hist));
    memset(tot, 0, sizeof(tot));
    for (r = 0; r < gh; ++r) {
        const int8_t *d = m->diff + r * gw;
        const uint8_t *cur = m->prev + r * gw;   /* this frame's samples */
        uint8_t *o = res + r * gw;
        int n = 0;
        nr = row_runs(m, nb, (const int(*)[4])bs, r, run);
        for (i = 0; i < nr; ++i)
            for (c = run[i][0]; c < run[i][1]; ++c) tmp[n++] = d[c];
        if (n == 0) continue;
        if (n >= q->row_min) off = kth_i8(tmp, n, n / 2);   /* else the row above's */
        for (i = 0; i < nr; ++i)
            for (c = run[i][0]; c < run[i][1]; ++c) {
                int a = (int)d[c] - off;
                a = a < 0 ? -a : a;
                o[c] = (uint8_t)a;   /* 0..254 */
                if ((uint32_t)(cur[c] - DPV_MOT_CLIP_LO) <= (uint32_t)(DPV_MOT_CLIP_HI - DPV_MOT_CLIP_LO)) {
                    m->hist[a]++;   /* noise from unclipped samples only: a saturated window has no noise and would pull
                                     * the quartile (and the threshold) below the noise of the rest of the picture */
                    ++n_res;
                }
            }
    }
    /* 2. noise = the lower quartile of the residuals, interpolated inside its histogram bin (bin a spans a - 0.5 .. a + 0.5,
     * bin 0 spans 0 .. 0.5), in 1/16 DN; a lower quantile than the median so that a picture where much of the scene moves
     * still measures the noise of the part that does not. threshold = noise x thr_mul_q4 / 16 (rounded) + thr_add. */
    acc = 0;
    noise = 0;
    if (n_res) {
        const uint32_t want = (n_res + 3u) / 4u;   /* the ceil(n / 4)-th smallest residual */
        int a;
        for (a = 0; a < 255 && acc + m->hist[a] < want; ++a) acc += m->hist[a];
        if (m->hist[a] == 0) {
            noise = a * 16;
        } else if (a == 0) {
            noise = (int)((8u * want + m->hist[0] / 2u) / m->hist[0]);   /* 0 .. 8 */
        } else {
            noise = a * 16 - 8 + (int)((16u * (want - acc) + m->hist[a] / 2u) / m->hist[a]);
        }
    }
    thr = (noise * q->thr_mul_q4 + 128) / 256 + q->thr_add;
    thr = thr < q->thr_min ? q->thr_min : thr > q->thr_max ? q->thr_max : thr;
    /* 3. unmasked and changed samples per cell (cell = 10 x 10 samples; a chunk of a run lies in one cell) */
    memset(cnt, 0, sizeof(cnt));
    for (r = 0; r < gh; ++r) {
        const int rc = (r / DPV_MOT_CELL) * DPV_MOT_MAX_CX;
        const uint8_t *o = res + r * gw;
        nr = row_runs(m, nb, (const int(*)[4])bs, r, run);
        for (i = 0; i < nr; ++i)
            for (c = run[i][0]; c < run[i][1];) {
                const int cx = c / DPV_MOT_CELL, e = (cx + 1) * DPV_MOT_CELL < run[i][1] ? (cx + 1) * DPV_MOT_CELL : run[i][1];
                uint32_t k = 0;
                tot[rc + cx] = (uint8_t)(tot[rc + cx] + (e - c));
                for (; c < e; ++c) k += o[c] > thr;
                cnt[rc + cx] = (uint8_t)(cnt[rc + cx] + k);
            }
    }
    /* 4. cells with enough unmasked samples; active ones */
    for (j = 0; j < cyn; ++j)
        for (i = 0; i < cxn; ++i) {
            const int b = j * DPV_MOT_MAX_CX + i;
            if (tot[b] < q->cell_min) {
                masked |= (uint64_t)1 << b;
                continue;
            }
            ++cells;
            if ((int32_t)cnt[b] * 100 >= q->act_pct * (int32_t)tot[b]) {
                ++active;
                act |= (uint64_t)1 << b;
            }
        }
    m->masked = masked;
    m->unmasked = (uint8_t)cells;
    m->noise = (uint8_t)((noise + 8) >> 4 > 255 ? 255 : (noise + 8) >> 4);
    m->thr = (uint8_t)(thr > 255 ? 255 : thr);
    if (cells < q->min_cells) return 0;
    level = active >= q->l3 ? 3 : active >= q->l2 ? 2 : active >= q->l1 ? 1 : 0;
    m->ok = 1;
    m->act = act;
    m->level = (uint8_t)level;
    m->active = (uint8_t)active;
    m->n_ok++;
    if (level >= 1) m->n_l1++;
    if (level >= 2) m->n_l2++;
    if (level >= 3) m->n_l3++;
    return (uint16_t)(DP_FF_MOTION_OK | ((uint32_t)level << DP_FF_MOTION_SHIFT));
}
