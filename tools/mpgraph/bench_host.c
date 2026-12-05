/* Host timing of each mpgraph stage (relative weights for the M55 cost estimate in docs/rewrite/tracks/T5.md).
 * Input file (written by tools/mpgraph/cost_model.py): RGB888 640x480, I420 640x480, detector regressors 896x16 and
 * scores 896, landmark raw 1434 + presence logit, ROI (5 floats), landmarks 478x3, face matrix 16.
 *   bench_host <inputs.bin> */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mpgraph.h"

extern int mpg_stat_lm_iters;

#define W 640
#define H 480

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint8_t rgb[W * H * 3], yuv[W * H * 3 / 2];
static float reg[896 * 16], cls[896], raw[1434], plog[1], roi5[5], lm[478 * 3], mat[16];
static float det_in[128 * 128 * 3], crop[256 * 256 * 3];
static int8_t crop_q[256 * 256 * 3];
static float anchors[896][2];
static mpg_detection_t dets[896], nmsd[896];
static int idx[896];

#define BENCH(name, reps, stmt)                                                     \
    do {                                                                            \
        double t0 = now_ns();                                                       \
        for (int r_ = 0; r_ < (reps); ++r_) { stmt; }                               \
        printf("%-28s %12.1f ns\n", name, (now_ns() - t0) / (double)(reps));        \
    } while (0)

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    size_t n = 0;
    n += fread(rgb, 1, sizeof rgb, f);
    n += fread(yuv, 1, sizeof yuv, f);
    n += fread(reg, 1, sizeof reg, f);
    n += fread(cls, 1, sizeof cls, f);
    n += fread(raw, 1, sizeof raw, f);
    n += fread(plog, 1, sizeof plog, f);
    n += fread(roi5, 1, sizeof roi5, f);
    n += fread(lm, 1, sizeof lm, f);
    n += fread(mat, 1, sizeof mat, f);
    fclose(f);
    if (n == 0) return 4;
    mpg_image_t img = {MPG_FMT_RGB888, W, H, rgb, W * 3, NULL, NULL, 0, 0, 0, 0, 0};
    mpg_image_t iy = {MPG_FMT_YUV420, W, H, yuv, W, yuv + W * H, yuv + W * H + W * H / 4, W / 2, 1, MPG_YUV_BT601_FULL, 0, 0};
    mpg_image_t iyf = iy;
    iyf.yuv_fast = 1;
    mpg_roi_t roi = {roi5[0], roi5[1], roi5[2], roi5[3], roi5[4]};
    mpg_anchors_blazeface_short(anchors);
    mpg_tensor_t tr = {reg, NULL, 0, 0}, ts = {cls, NULL, 0, 0}, tl = {raw, NULL, 0, 0}, tp = {plog, NULL, 0, 0};
    mpg_lens_t lens;
    mpg_lens_from_fov(&lens, MPG_LENS_KB, 140.0f, W, H, NULL);
    mpg_measure_opts_t mo;
    mpg_measure_default_opts(&mo);
    static mpg_measure_t m;
    float out_lm[478 * 3], pres, M2[16], R[9], t[3], resid, tok[98 * 4];
    int nd = 0, nn = 0;
    BENCH("anchors", 200, mpg_anchors_blazeface_short(anchors));
    BENCH("detector warp RGB CV8U", 50, mpg_warp_detector_input(&img, MPG_INTERP_CV8U, 0.0f, 0, det_in, NULL));
    BENCH("detector warp I420 exact", 50, mpg_warp_detector_input(&iy, MPG_INTERP_CV8U, 0.0f, 0, det_in, NULL));
    BENCH("detector warp I420 fast", 50, mpg_warp_detector_input(&iyf, MPG_INTERP_CV8U, 1.0f / 127.5f, 0, det_in, NULL));
    BENCH("detector decode", 500, nd = mpg_detector_decode(&tr, &ts, anchors, 0.5f, dets, 896));
    BENCH("weighted NMS", 500, { mpg_detection_t tmp[896]; memcpy(tmp, dets, sizeof(mpg_detection_t) * (size_t)nd); nn = mpg_nms_weighted(tmp, nd, 0.5f, idx, nmsd, 896); });
    BENCH("crop RGB CV8U float out", 20, mpg_warp_landmark_input(&img, &roi, MPG_INTERP_CV8U, 0.0f, 0, crop));
    BENCH("crop RGB CV8U int8 out", 20, mpg_warp_landmark_input(&img, &roi, MPG_INTERP_CV8U, 1.0f / 255.0f, -128, crop_q));
    BENCH("crop I420 exact int8 out", 20, mpg_warp_landmark_input(&iy, &roi, MPG_INTERP_CV8U, 1.0f / 255.0f, -128, crop_q));
    BENCH("crop I420 fast int8 out", 20, mpg_warp_landmark_input(&iyf, &roi, MPG_INTERP_CV8U, 1.0f / 255.0f, -128, crop_q));
    BENCH("crop RGB FLOAT", 20, mpg_warp_landmark_input(&img, &roi, MPG_INTERP_FLOAT, 0.0f, 0, crop));
    BENCH("landmark decode", 2000, mpg_landmarks_decode(&tl, &tp, &roi, W, H, out_lm, &pres));
    BENCH("roi from landmarks", 2000, { volatile mpg_roi_t r = mpg_roi_from_landmarks(lm, W, H); (void)r; });
    BENCH("face geometry", 2000, mpg_face_geometry(lm, W, H, M2));
    BENCH("gaze tokens", 5000, mpg_gaze_tokens(lm, W, H, tok));
    BENCH("mesh fit (resid)", 500, mpg_mesh_fit(lm, W, H, &lens, R, t, &resid));
    mo.compute_resid = 0;
    BENCH("measure without mesh fit", 2000, mpg_measure(lm, W, H, mat, &lens, &mo, &m));
    mo.compute_resid = 1;
    BENCH("measure with mesh fit", 500, mpg_measure(lm, W, H, mat, &lens, &mo, &m));
    printf("detections %d -> %d after NMS, resid %.5f, mesh-fit LM iterations %d\n", nd, nn, (double)resid, mpg_stat_lm_iters);
    return 0;
}
