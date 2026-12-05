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

void dpv_view_capture(dpv_view_t *v, const mpg_image_t *img, uint32_t frame_id, uint32_t t_ms)
{
    int vw, vh, ow, oh, u, y;
    mpg_image_virtual_size(img, &vw, &vh);
    if (vw >= vh) {
        ow = DPV_AIM_LONG;
        oh = DPV_AIM_SHORT;
    } else {
        ow = DPV_AIM_SHORT;
        oh = DPV_AIM_LONG;
    }
    for (y = 0; y < oh; ++y) {
        const float yv = ((float)y + 0.5f) * (float)vh / (float)oh - 0.5f;
        for (u = 0; u < ow; ++u) {
            const float xv = ((float)u + 0.5f) * (float)vw / (float)ow - 0.5f;
            float xp, yp;
            int cx, cy, dx, dy;
            uint32_t sum = 0;
            mpg_orient_to_physical(img->orient_k, img->w, img->h, xv, yv, &xp, &yp);
            cx = (int)floorf(xp + 0.5f);
            cy = (int)floorf(yp + 0.5f);
            for (dy = -1; dy <= 1; ++dy) {
                int yy = cy + dy;
                const uint8_t *row;
                if (yy < 0) yy = 0;
                if (yy >= img->h) yy = img->h - 1;
                row = img->p0 + (long)yy * img->stride0;
                for (dx = -1; dx <= 1; ++dx) {
                    int xx = cx + dx;
                    if (xx < 0) xx = 0;
                    if (xx >= img->w) xx = img->w - 1;
                    sum += img->fmt == MPG_FMT_RGB888 ? (77u * row[3 * xx] + 150u * row[3 * xx + 1] + 29u * row[3 * xx + 2]) >> 8
                                                       : row[xx];
                }
            }
            v->src[y * ow + u] = (uint8_t)((sum + 4u) / 9u);
        }
    }
    v->w = ow;
    v->h = oh;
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
        if (len > 0 && len <= DP_VIEW_MAX_BYTES) break;
    }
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
