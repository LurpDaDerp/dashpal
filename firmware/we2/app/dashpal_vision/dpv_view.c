/* Aiming picture: see dpv_view.h. */
#include "dpv_view.h"

#include <math.h>
#include <string.h>

#include "dp_link.h"
#include "dpv_config.h"

/* Wipe one of the picture buffers and push the zeros past the D-cache (hook). */
static void wipe(dpv_view_t *v, uint8_t *p, uint32_t n)
{
    dp_wipe(p, n);
    if (v->wiped) v->wiped(v->wiped_ctx, p, n);
}

void dpv_view_init(dpv_view_t *v, uint8_t *src_buf, uint8_t *jpeg_buf)
{
    memset(v, 0, sizeof(*v));
    v->src = src_buf;
    v->jpeg = jpeg_buf;
    dp_wipe(v->src, DPV_AIM_SRC_BYTES);
    dp_wipe(v->jpeg, DPV_JPEG_BUF_BYTES);
}

void dpv_view_start(dpv_view_t *v, uint8_t rate, uint32_t t_ms)
{
    if (rate > DPV_VIEW_MAX_RATE) rate = DPV_VIEW_MAX_RATE;
    if (v->rate == 0) v->next_due_ms = t_ms;   /* first picture on the next frame */
    v->rate = rate;
    v->starts++;
}

void dpv_view_stop(dpv_view_t *v)
{
    v->rate = 0;
    v->state = DPV_VIEW_IDLE;
    v->jpeg_len = 0;
    wipe(v, v->src, DPV_AIM_SRC_BYTES);
    wipe(v, v->jpeg, DPV_JPEG_BUF_BYTES);
    v->stops++;
}

int dpv_view_want(const dpv_view_t *v, uint32_t t_ms)
{
    return v->rate > 0 && v->state == DPV_VIEW_IDLE && (int32_t)(t_ms - v->next_due_ms) >= 0;
}

#if DPV_AIM_SIDE != DPV_VIEW_SIDE_MAX || (DPV_AIM_SIDE % 16) != 0
#error "DPV_AIM_SIDE must equal DPV_VIEW_SIDE_MAX and be a multiple of 16 (hardware JPEG)"
#endif

static int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

/* Luma of an RGB888 pixel (host test images only; the WE2 frame is I420, whose Y plane is read directly). */
static uint32_t rgb_luma(const uint8_t *p)
{
    return (77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8;
}

#if defined(DPV_CONSOLE) && DPV_CONSOLE && defined(__arm__)
__attribute__((optimize("Os")))   /* console builds: ITCM room (dpv_pipe.c DPV_AIM_FN) */
#endif
void dpv_view_capture(dpv_view_t *v, const mpg_image_t *img, uint32_t frame_id, uint32_t t_ms)
{
    const int n = DPV_AIM_SIDE, k = (int)(img->orient_k & 3u), W = img->w, H = img->h;
    const int bpp = img->fmt == MPG_FMT_RGB888 ? 3 : 1;
    const int32_t st = (int32_t)img->stride0;
    int vw, vh, side, offx, offy, i, y, u;
    mpg_image_virtual_size(img, &vw, &vh);
    side = vw < vh ? vw : vh;
    offx = (vw - side) / 2;
    offy = (vh - side) / 2;
    /* source offset of output row i (from the virtual y of its centre) and of output column i (virtual x): a quarter-turn
     * maps virtual (x, y) to physical (x, y), (W-1-y, x), (W-1-x, H-1-y) or (y, H-1-x) (mpg_orient_to_physical), so each
     * physical coordinate comes from one virtual axis and the offset is a row term plus a column term */
    for (i = 0; i < n; ++i) {
        const int c = (int)(((2 * i + 1) * side) / (2 * n));
        const int cx = clampi(offx + c, 1, vw - 2), cy = clampi(offy + c, 1, vh - 2);   /* the 3 x 3 box stays inside */
        switch (k) {
        case 1:
            v->row_off[i] = (int32_t)(W - 1 - cy) * bpp;
            v->col_off[i] = (int32_t)cx * st;
            break;
        case 2:
            v->row_off[i] = (int32_t)(H - 1 - cy) * st;
            v->col_off[i] = (int32_t)(W - 1 - cx) * bpp;
            break;
        case 3:
            v->row_off[i] = (int32_t)cy * bpp;
            v->col_off[i] = (int32_t)(H - 1 - cx) * st;
            break;
        default:
            v->row_off[i] = (int32_t)cy * st;
            v->col_off[i] = (int32_t)cx * bpp;
            break;
        }
    }
    if (bpp == 1) {
        const uint8_t *p0 = img->p0;
        if (!(k & 1)) {   /* even quarter-turn: output rows run along physical rows */
            for (y = 0; y < n; ++y) {
                const uint8_t *r = p0 + v->row_off[y];
                uint8_t *o = v->src + y * n;
                for (u = 0; u < n; ++u) {
                    const uint8_t *c = r + v->col_off[u];
                    const uint32_t s = (uint32_t)c[-st - 1] + c[-st] + c[-st + 1] + c[-1] + c[0] + c[1] + c[st - 1] + c[st] +
                                       c[st + 1];
                    o[u] = (uint8_t)((s + 4u) / 9u);
                }
            }
        } else {          /* odd quarter-turn: output columns run along physical rows (cache-friendly order) */
            for (u = 0; u < n; ++u) {
                const uint8_t *r = p0 + v->col_off[u];
                uint8_t *o = v->src + u;
                for (y = 0; y < n; ++y) {
                    const uint8_t *c = r + v->row_off[y];
                    const uint32_t s = (uint32_t)c[-st - 1] + c[-st] + c[-st + 1] + c[-1] + c[0] + c[1] + c[st - 1] + c[st] +
                                       c[st + 1];
                    o[y * n] = (uint8_t)((s + 4u) / 9u);
                }
            }
        }
    } else {
        for (y = 0; y < n; ++y)
            for (u = 0; u < n; ++u) {
                const uint8_t *c = img->p0 + v->row_off[y] + v->col_off[u];
                uint32_t s = 0;
                int dy, dx;
                for (dy = -1; dy <= 1; ++dy)
                    for (dx = -1; dx <= 1; ++dx) s += rgb_luma(c + dy * st + dx * 3);
                v->src[y * n + u] = (uint8_t)((s + 4u) / 9u);
            }
    }
    v->w = n;
    v->h = n;
    v->k = (uint8_t)k;
    v->frame_id = frame_id;
    v->state = DPV_VIEW_CAPTURED;
    {   /* paced on a schedule, not from this frame: frame periods do not divide the picture period, and restarting the
         * period at each picture's frame would round every interval up to whole frames (12/s from 32 fps gives 10.7/s) */
        const uint32_t period = 1000u / (v->rate ? v->rate : 1u);
        if ((int32_t)(t_ms - v->next_due_ms) >= (int32_t)period) v->next_due_ms = t_ms;   /* late by a period: no burst */
        v->next_due_ms += period;
    }
}

int dpv_view_encode(dpv_view_t *v, dpv_jpeg_encode_fn enc, void *ctx)
{
    uint32_t len = 0;
    int q;
    if (v->state != DPV_VIEW_CAPTURED) return v->state == DPV_VIEW_READY;
    for (q = DPV_JPEG_Q4X; q <= DPV_JPEG_Q10X; ++q) {
        len = 0;
        if (!enc || enc(ctx, v->src, v->w, v->h, q, v->jpeg, DPV_JPEG_BUF_BYTES, &len) != 0) {
            v->enc_errors++;
            wipe(v, v->jpeg, DPV_JPEG_BUF_BYTES);
            wipe(v, v->src, DPV_AIM_SRC_BYTES);
            v->state = DPV_VIEW_IDLE;
            return 0;
        }
        if (len > 0 && len <= DPV_AIM_JPEG_TARGET) break;   /* the 10X result is kept whatever its size (checked below) */
    }
    if (q > DPV_JPEG_Q10X) q = DPV_JPEG_Q10X;
    v->last_len = len;
    wipe(v, v->src, DPV_AIM_SRC_BYTES);   /* the grey picture is not needed any more */
    if (len == 0 || len > DP_VIEW_MAX_BYTES) {
        v->skipped_big++;
        wipe(v, v->jpeg, DPV_JPEG_BUF_BYTES);
        v->state = DPV_VIEW_IDLE;
        return 0;
    }
    v->jpeg_len = len;
    v->qtable_used = (uint8_t)q;
    v->state = DPV_VIEW_READY;
    return 1;
}

void dpv_view_sent(dpv_view_t *v)
{
    v->pictures++;
    v->pic_id++;
    v->jpeg_len = 0;
    wipe(v, v->jpeg, DPV_JPEG_BUF_BYTES);
    v->state = DPV_VIEW_IDLE;
}
