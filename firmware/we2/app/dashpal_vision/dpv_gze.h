/* Per-eye features of Track G's eye head (tools/gaze_eval/arms/rt3_feats.features, float32 port).
 *
 * Inputs: 478 x 3 image-normalised landmarks (pixel u = x * img_w, v = y * img_h, z in the same units as x), the lens
 * (fx, fy, cx, cy: pinhole, u = fx X / Z + cx), the face ray (camera -> outer-corner midpoint, unit) and R_cam (the rigid mesh
 * fit's head rotation, camera frame, row-major). Per eye (0 = right, 1 = left, mirrored x -> -x in the head frame):
 *   x[0..14]  engineered: iris centre in-plane (2), eyeball-model direction x, y in the head frame (2), upper lid heights (5),
 *             lower lid heights (5), iris edge ratio (1);
 *   x[15..72] raw: the 16 eye-contour points (head frame, relative to the corner midpoint, / W_e, 3-D) and the 5 iris points
 *             (in-plane solve, 2-D);
 *   vis       image corner distance / W_e.
 * Returns 1 when every output is finite, else 0. */
#ifndef DPV_GZE_H
#define DPV_GZE_H

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_GZE_NF 73   /* 15 engineered + 58 raw per eye */

int dpv_gze_features(const float *lm, int img_w, int img_h, const float K[4], const float ray[3], const float R_cam[9],
                     float x[2][DPV_GZE_NF], float vis[2]);

/* Face ray as rt3_r192: unit((outer-corner pixel midpoint - c) / f), pinhole, from landmarks 33 and 263. 1 if finite. */
int dpv_gze_ray(const float *lm, int img_w, int img_h, const float K[4], float ray[3]);

/* The eye head's weights (dpv_gze_w.c, DPV_GAZE_EYE builds; ITCM). n_in: 73 = this eye's features only (bins), 147 = the
 * substituted points' 73, the mesh's own 73 and log(outer-corner distance, px) (bins_both; bins_gate with net_me). */
typedef struct {
    const void *net;      /* const dpv_gz_head_t * */
    const void *net_me;   /* gate: the mesh-point net, else NULL */
    float gk, gb;         /* gate: a = 1 / (1 + exp(-(gk x[2N] + gb))) */
    const float *centers; /* nb pitch-bin centres, deg */
    int nb, n_in;
    const char *name;     /* "eye <line> (weights <sha>)" */
} dpv_gze_weights_t;
extern const dpv_gze_weights_t dpv_gze_w;

#ifdef __cplusplus
}
#endif

#endif /* DPV_GZE_H */
