/*
 * Aiming picture (VIEW messages, docs/LINK_PROTOCOL.md section 5, ARCHITECTURE.md section 8).
 *
 * - Only while requested (VIEW_START rate 1-30 per second); at most `rate` pictures per second. While VIEW runs the
 *   pipeline is in aim mode (dpv_pipe.h dpv_pipe_aim_frame): the detector alone, one FRAME with DP_FF_AIM per frame.
 * - The picture is made from the very camera frame whose FRAME carries the AIM inputs (frame_id in every chunk), in the
 *   same virtual upright orientation as all FRAME coordinates (mount quarter-turn applied, same mirror state); `k` keeps
 *   the quarter-turn it was made at, and the core sends it only with a FRAME of the same frame and quarter-turn.
 * - Greyscale (the Y plane), always square: DPV_AIM_SIDE x DPV_AIM_SIDE (192 x 192, a multiple of 16 for the hardware
 *   encoder) from the centred square of the virtual upright image (side min(vw, vh): 480 x 480 source pixels of a 640 x 480
 *   frame, the same shape at every quarter-turn). Output pixel i (row or column) is centred on source pixel
 *   floor((2 i + 1) side / (2 x 192)) of the square (480 / 192 = 2.5 source pixels apart) and is the rounded mean of the
 *   3 x 3 source pixels around it, (sum + 4) / 9. Integer only: the source offsets of every output row and column are
 *   computed once per picture (a quarter-turn only swaps and mirrors the axes, and the 3 x 3 box is the same in the
 *   physical frame), then each pixel is nine loads, a sum and a division by a constant; for odd quarter-turns the loops
 *   run along the physical rows.
 * - JPEG: first the 4X quantisation table (finer); if the file is over DPV_AIM_JPEG_TARGET (3072 bytes), again with the
 *   10X table (coarser); if that is over 6144 bytes (DP_VIEW_MAX_BYTES), the picture is skipped (counted). The SDK's
 *   worst-case sizes for 192 x 192 grey are 10080 (4X) and 4320 (10X) bytes (DPV_JPEG_BUF_BYTES holds the larger).
 * - Chunked into ceil(n / 1000) VIEW packets right after the FRAME of the same frame.
 * - dpv_view_stop (VIEW_STOP, PAUSE) wipes the source picture and the JPEG buffer; the caller also voids queued VIEW
 *   packets (dpv_txq_void_type). Nothing is ever stored or logged.
 * - Both buffers are DMA buffers on the WE2 (RDMA reads src, WDMA2 writes jpeg). A CPU wipe lands in the D-cache first, so
 *   after every wipe the optional wiped() hook (dpv_main.c: clean by address) pushes the zeros to SRAM; the JPEG job also
 *   cleans and invalidates its output buffer before it starts (dpv_cam.c).
 */
#ifndef DPV_VIEW_H
#define DPV_VIEW_H

#include <stdint.h>

#include "mpgraph.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { DPV_JPEG_Q4X = 0, DPV_JPEG_Q10X = 1 };

/* Encoder: grey w x h, row stride w; writes the JPEG file to out (cap bytes), sets *len. Returns 0 on success. */
typedef int (*dpv_jpeg_encode_fn)(void *ctx, const uint8_t *grey, int w, int h, int qtable, uint8_t *out, uint32_t cap,
                                  uint32_t *len);

enum { DPV_VIEW_IDLE = 0, DPV_VIEW_CAPTURED = 1, DPV_VIEW_READY = 2 };
#define DPV_VIEW_SIDE_MAX 192   /* = DPV_AIM_SIDE (dpv_config.h; checked in dpv_view.c) */

typedef struct {
    uint8_t rate;              /* 0 = off */
    uint8_t state;             /* DPV_VIEW_* */
    uint32_t next_due_ms;
    uint16_t pic_id;
    uint32_t frame_id;         /* frame of the captured picture */
    int w, h;                  /* captured picture size */
    uint8_t k;                 /* quarter-turn of the captured picture */
    uint8_t *src;              /* DPV_AIM_SRC_BYTES */
    uint8_t *jpeg;             /* DPV_JPEG_BUF_BYTES */
    uint32_t jpeg_len;
    uint8_t qtable_used;
    void (*wiped)(void *ctx, void *p, uint32_t n);   /* after each wipe of src or jpeg (cache clean on the WE2), may be NULL */
    void *wiped_ctx;
    uint32_t last_len;         /* JPEG bytes of the last encoded picture (console report; not picture content) */
    int32_t row_off[DPV_VIEW_SIDE_MAX], col_off[DPV_VIEW_SIDE_MAX];   /* capture: source offsets per output row / column */
    /* counters */
    uint32_t pictures, skipped_big, enc_errors, starts, stops;
} dpv_view_t;

void dpv_view_init(dpv_view_t *v, uint8_t *src_buf, uint8_t *jpeg_buf);
void dpv_view_start(dpv_view_t *v, uint8_t rate, uint32_t t_ms);
void dpv_view_stop(dpv_view_t *v);   /* wipes both buffers */
/* 1 if the frame at t_ms should become a picture (rate > 0, due, nothing pending). */
int dpv_view_want(const dpv_view_t *v, uint32_t t_ms);
/* Downscale the centred square of the frame's Y plane (virtual upright orientation, img->orient_k) into the source
 * buffer. */
void dpv_view_capture(dpv_view_t *v, const mpg_image_t *img, uint32_t frame_id, uint32_t t_ms);
/* Encode the captured picture (4X, then 10X if over the target, then skip if over 6144). Returns 1 when a picture is ready
 * to send. */
int dpv_view_encode(dpv_view_t *v, dpv_jpeg_encode_fn enc, void *ctx);
/* After the picture's chunks were queued: wipe the buffers and go idle. */
void dpv_view_sent(dpv_view_t *v);

#ifdef __cplusplus
}
#endif

#endif /* DPV_VIEW_H */
