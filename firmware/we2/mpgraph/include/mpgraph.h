/* mpgraph: the MediaPipe Face Landmarker graph (everything except the two networks) and the per-frame driver-monitoring
 * measurements, in pure C99 with float32 maths. No SDK dependency, no allocation: every buffer belongs to the caller.
 *
 * Behaviour follows docs/rewrite/notes/F_mediapipe_internals.md (MediaPipe commit 2f787dbfe2cb65152d3be409aaff8484a4e8f21b)
 * and docs/rewrite/ARCHITECTURE.md section 3. The measurements follow gaze-deploy dms/system.py DriverMonitor.inputs().
 * API guide: firmware/we2/mpgraph/README.md.
 *
 * Coordinate conventions
 *   - "pixel" coordinates follow MediaPipe and OpenCV's warp: pixel index i sits at coordinate i, and a MediaPipe landmark
 *     (x/W, y/H) is the pixel (x W, y H).
 *   - Every rect, detection and landmark is in the VIRTUAL UPRIGHT image (mount orientation k applied, see mpg_image_t):
 *     W x H = the physical frame size for k = 0 or 2, swapped for k = 1 or 3.
 *   - Camera frame: OpenCV (+x right, +y down, +z away from the camera). Gaze and head vectors point away from the face;
 *     looking into the camera is (0, 0, -1).
 *   - Eye index 0 = the subject's right eye (landmark 33 side, image left), 1 = the left eye (landmark 263 side).
 */
#ifndef MPGRAPH_H
#define MPGRAPH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MPG_NUM_ANCHORS 896
#define MPG_DET_COORDS 16
#define MPG_DET_KEYPOINTS 6
#define MPG_DET_SIZE 128
#define MPG_LMK_SIZE 256

/* Crop profiling (built with MPG_WARP_STATS=1 only, the WE2's DPV_CROP_PROF build): tensor pixels by the path that made
 * them, summed over every mpg_warp call since the counters were last cleared. Counting changes no output. */
typedef struct {
    uint32_t calls;
    uint32_t px_vec;      /* Helium groups of 4 (mve_yuv_group4) */
    uint32_t px_fill;     /* groups wholly outside a zero border, filled with the constant (MPG_WARP_FILL=1) */
    uint32_t px_scalar;   /* warp_px, any branch */
    uint32_t px_border;   /* of those: the float border branch of the plane-wise YUV path */
} mpg_warp_stats_t;
#if defined(MPG_WARP_STATS) && MPG_WARP_STATS
extern mpg_warp_stats_t mpg_warp_stats;
#endif
#define MPG_NUM_LANDMARKS 478
#define MPG_NUM_TOKENS 98
#define MPG_TOKEN_FEATURES 4

enum { MPG_OK = 0, MPG_ERR_ARG = -1, MPG_ERR_DEGENERATE = -2, MPG_ERR_NOFACE = -3 };

/* ---------------------------------------------------------------------------------------------------------------- */
/* Tensors from the networks: float, or int8 with the tensor's scale and zero point (real = scale * (q - zero_point)).  */
typedef struct {
    const float *f;       /* float data, or NULL */
    const int8_t *q;      /* int8 data when f is NULL */
    float scale;
    int32_t zero_point;
} mpg_tensor_t;

/* A rotated rectangle in pixels of the (virtual) image: centre, size, rotation in radians (MediaPipe NormalizedRect times
 * the image size). The ROI of the detector letterbox, of the landmark crop, and of tracking. */
typedef struct {
    float cx, cy, w, h, rotation;
} mpg_roi_t;

/* One face detection. Before projection: normalised to the 128 x 128 letterboxed tensor; after mpg_detection_project:
 * normalised to the (virtual) image (x / W, y / H). Keypoints: 0 right eye, 1 left eye, 2 nose tip, 3 mouth centre,
 * 4 right ear tragion, 5 left ear tragion (subject's right / left). */
typedef struct {
    float xmin, ymin, xmax, ymax;
    float kp[MPG_DET_KEYPOINTS][2];
    float score;
} mpg_detection_t;

/* ---------------------------------------------------------------------------------------------------------------- */
/* Anchors: BlazeFace short range (SsdAnchorsCalculator options of face_detector_graph.cc), 896 (x_centre, y_centre).   */
void mpg_anchors_blazeface_short(float anchors[MPG_NUM_ANCHORS][2]);

/* Detector decode (TensorsToDetectionsCalculator): regressors [896 x 16], classificators [896] logits. Keeps anchors with
 * sigmoid(clip(logit, +-100)) >= min_score and a finite, non-negative box; writes at most max_out detections
 * (tensor-normalised) and returns their number (or MPG_ERR_ARG). While fewer than max_out pass, the output is in anchor
 * order, exactly as MediaPipe (use max_out = MPG_NUM_ANCHORS for exact parity). When more pass, the max_out highest scores
 * are kept (later anchors, which include the stride-16 ones of large close faces, can replace weaker earlier ones), so a
 * smaller max_out (for example 64) bounds the NMS cost without dropping the strongest candidates. */
int mpg_detector_decode(const mpg_tensor_t *regressors, const mpg_tensor_t *scores, const float anchors[MPG_NUM_ANCHORS][2],
                        float min_score, mpg_detection_t *out, int max_out);

/* Weighted NMS (NonMaxSuppressionCalculator WEIGHTED, IoU, threshold min_suppression 0.5 in MediaPipe): sorts an index of
 * dets by score in idx_work (n ints of scratch; dets itself is not changed), writes the merged detections (score order) to
 * out and returns their number. Cost grows with n squared (insertion sort and one IoU pass per output); see
 * tools/mpgraph/cost_model.py for the worst case. */
int mpg_nms_weighted(mpg_detection_t *dets, int n, float iou_threshold, int *idx_work, mpg_detection_t *out, int max_out);

/* The detector's input ROI: the whole (virtual) image padded to a square, centred (ImageToTensor keep_aspect_ratio). */
mpg_roi_t mpg_letterbox_roi(int img_w, int img_h);

/* DetectionProjectionCalculator: tensor-normalised detection -> image-normalised, through the ROI the tensor was sampled
 * from (keypoints mapped, box = hull of the 4 mapped corners). */
void mpg_detection_project(const mpg_detection_t *in, const mpg_roi_t *roi, int img_w, int img_h, mpg_detection_t *out);

/* Index of the detection with the largest box area (the driver), -1 if n <= 0. */
int mpg_detection_largest(const mpg_detection_t *dets, int n, int img_w, int img_h);

/* Detection -> landmark ROI, Tasks face detector graph: box centre and size, rotation from keypoint 0 to 1 (target 0),
 * then scale 1.5 x 1.5 without square_long. */
mpg_roi_t mpg_roi_from_detection(const mpg_detection_t *det_img, int img_w, int img_h);

/* Landmarks -> next-frame ROI (tracking, face_landmarks_detector_graph.cc): axis-aligned box of all 478 landmarks, rotation
 * from landmark 33 to 263, square on the long side in pixels, x1.5. lm: 478 x 3 image-normalised. */
mpg_roi_t mpg_roi_from_landmarks(const float *lm, int img_w, int img_h);

/* Detector-equivalent ROI from landmarks (mpg_track_opts_t.roi_mode 1): see there. deq = {width, height, dx, dy}. */
mpg_roi_t mpg_roi_from_landmarks_deq(const float *lm, int img_w, int img_h, const float deq[4]);

/* IoU of two ROIs ignoring rotation (AssociationNormRectCalculator), in pixels; 0 when they do not overlap. */
float mpg_roi_iou(const mpg_roi_t *a, const mpg_roi_t *b);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Images and the warp sampler.                                                                                       */
enum { MPG_FMT_RGB888 = 0, MPG_FMT_GRAY8 = 1, MPG_FMT_YUV420 = 2 };
enum { MPG_YUV_BT601_FULL = 0, MPG_YUV_BT601_LIMITED = 1 };
enum { MPG_BORDER_ZERO = 0, MPG_BORDER_REPLICATE = 1 };
/* Interpolation: FLOAT = exact bilinear at the warped float coordinate; CV = OpenCV's warpPerspective (coordinates rounded
 * to 1/32 pixel, the INTER_BITS = 5 table) with float arithmetic; CV8U = the same with OpenCV's 8-bit fixed-point weights
 * (15-bit) and the uint8 rounding of a CV_8UC3 warp, which is what MediaPipe's CPU ImageToTensor does on an SRGB image. */
enum { MPG_INTERP_FLOAT = 0, MPG_INTERP_CV = 1, MPG_INTERP_CV8U = 2 };
enum { MPG_OUT_FLOAT = 0, MPG_OUT_INT8 = 1 };

/* A camera frame. The pixel order of the PHYSICAL buffer is described here; orient_k (0-3) says that the physical frame
 * shows the scene rotated by k x 90 degrees clockwise, so the virtual upright image is the physical one turned back by k
 * quarter-turns counter-clockwise (physical = cv2.rotate(upright, ROTATE_90_CLOCKWISE) for k = 1). All ROIs passed to the
 * samplers are in virtual upright pixels.
 * YUV420: Y plane (stride0), chroma subsampled 2 x 2. Planar I420 (the Himax WE2 SDK's HW5x5 WDMA3 layout: Y W*H bytes,
 * then U W*H/4, then V W*H/4) is u = base + W*H, v = u + W*H/4, uv_step 1, stride_uv W/2. NV12 is u = uv, v = uv + 1,
 * uv_step 2, stride_uv W; NV21 swaps u and v. Chroma sample (i, j) sits at luma (2i + 0.5, 2j + 0.5) (centred, JPEG /
 * MPEG-1 siting). */
typedef struct {
    int fmt;
    int w, h;                    /* physical size in pixels */
    const uint8_t *p0;           /* RGB888 (interleaved R, G, B), GRAY8, or the Y plane */
    int stride0;                 /* bytes per row of p0 */
    const uint8_t *u, *v;        /* YUV420 chroma */
    int stride_uv, uv_step;
    int yuv_matrix;              /* MPG_YUV_* */
    int orient_k;                /* 0-3 */
    int yuv_fast;                /* YUV420 only: 0 = decode each tap to RGB, then interpolate (an exact RGB frame, the
                                  * reference); 1 = interpolate Y, U, V on their own planes and convert once per tensor
                                  * pixel (several times fewer operations; differs slightly, see README) */
} mpg_image_t;

/* Output of a warp: value = v_rgb * alpha + beta per channel (v_rgb in 0..255 source units); float output stores it,
 * int8 output stores clamp(round(value / q_scale) + q_zero_point, -128, 127) with round = half away from zero (TFLite's
 * Quantize kernel; quotients within 1e-3 of a .5 tie count as the tie, so float error never decides). MediaPipe: detector
 * alpha 1/127.5, beta -1; landmark model alpha 1/255, beta 0. With the detector's int8 input (scale 1/127.5, zero point 0)
 * every level is a tie: level i -> i - 128 below 128, i - 127 from 128 (255 -> 127). With the landmark model's (1/255,
 * -128): i -> i - 128. */
typedef struct {
    int border;                  /* MPG_BORDER_* */
    int interp;                  /* MPG_INTERP_* */
    int out_type;                /* MPG_OUT_* */
    float alpha, beta;
    float q_scale;
    int32_t q_zero_point;
} mpg_warp_opts_t;

/* Virtual upright size of a frame (w, h swapped for odd k). */
void mpg_image_virtual_size(const mpg_image_t *img, int *vw, int *vh);

/* Warp the rotated ROI (virtual pixels) to an out_w x out_h x 3 tensor (HWC, RGB): tensor pixel (u, v) reads the virtual
 * point centre + R(rotation) ((u / out_w - 0.5) w, (v / out_h - 0.5) h), the ImageToTensorOpenCvConverter convention.
 * out: float[out_h * out_w * 3] or int8_t[...]. Gray and YUV frames give R = G = B when the chroma is neutral.
 * Returns MPG_ERR_ARG (writing nothing) for a non-finite ROI, a centre or size beyond 1e6 px, |rotation| > 1000 rad, an
 * output larger than 4096 x 4096, or non-finite alpha / beta / q_scale. On a Cortex-M55 (Helium) the YUV420 yuv_fast CV8U
 * path runs 4 tensor pixels per step with MVE; the result is bit-identical to the scalar path (define MPG_NO_MVE=1 to
 * force scalar code). */
int mpg_warp(const mpg_image_t *img, const mpg_roi_t *roi, int out_w, int out_h, const mpg_warp_opts_t *o, void *out);

/* Convenience: the detector input (letterbox of the whole virtual image, zero border, [-1, 1] or its int8 form) and the
 * landmark-model input (ROI crop, replicate border, [0, 1] or its int8 form). q_scale <= 0 selects float output. */
int mpg_warp_detector_input(const mpg_image_t *img, int interp, float q_scale, int32_t q_zero_point, void *out, mpg_roi_t *roi_out);
int mpg_warp_landmark_input(const mpg_image_t *img, const mpg_roi_t *roi, int interp, float q_scale, int32_t q_zero_point, void *out);
/* The same crop to an n x n landmark input (the landmark model's input size: MPG_LMK_SIZE = 256 for the shipped model, 192 for
 * the R192 student): the same ROI in source pixels, sampled n x n. n = 256 is mpg_warp_landmark_input byte for byte. */
int mpg_warp_landmark_input_n(const mpg_image_t *img, const mpg_roi_t *roi, int n, int interp, float q_scale, int32_t q_zero_point,
                              void *out);

/* Virtual <-> physical pixel coordinates (index convention: exact inverses of each other and of the sampler's map). */
void mpg_orient_to_physical(int orient_k, int phys_w, int phys_h, float xv, float yv, float *xp, float *yp);
void mpg_orient_to_virtual(int orient_k, int phys_w, int phys_h, float xp, float yp, float *xv, float *yv);

/* Mean luma (0-255) over the virtual-pixel box [x0, x1) x [y0, y1) (the virtual pixels floor(x0) .. ceil(x1) - 1, clipped
 * to the image), sampled every step pixels on a grid anchored at the box's top-left PHYSICAL corner (step 1 reads exactly
 * the same pixels for every orient_k). Y for YUV and gray; (77 R + 150 G + 29 B) >> 8 for RGB. NaN for an empty or
 * non-finite box. */
float mpg_luma_mean(const mpg_image_t *img, float x0, float y0, float x1, float y1, int step);

/* Mean chroma magnitude |U - 128| + |V - 128| (0-255 units, the nearest chroma sample of each pixel) over the same box and
 * grid as mpg_luma_mean; for RGB frames the BT.601 full-range U, V of each pixel. NaN for gray frames and empty boxes.
 * Infrared scene flag (FRAME flags bit 9): under IR illumination the colour sensor sees almost no chroma, so
 * ir = chroma_mean(whole frame) < MPG_IR_CHROMA_MAX. The threshold is an ESTIMATE (no device frames exist yet) and must be
 * set at bring-up from day and IR-lit night frames of the real OV5647 module. */
#define MPG_IR_CHROMA_MAX 4.0f
float mpg_chroma_mean(const mpg_image_t *img, float x0, float y0, float x1, float y1, int step);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Landmark model outputs.                                                                                             */
/* raw: 1434 values (478 x (x, y, z) in 256-pixel tensor units); presence_logit: 1 value. Writes lm (478 x 3,
 * image-normalised x / W, y / H, z in units of W as MediaPipe) and the presence sigmoid. */
int mpg_landmarks_decode(const mpg_tensor_t *raw, const mpg_tensor_t *presence_logit, const mpg_roi_t *roi, int img_w,
                         int img_h, float *lm, float *presence);
/* The same for a landmark model with an n x n input: raw in n-pixel tensor units (scale 1 / n). n = 256 is
 * mpg_landmarks_decode exactly. MPG_ERR_ARG for n < 16 or n > 1024. */
int mpg_landmarks_decode_n(const mpg_tensor_t *raw, const mpg_tensor_t *presence_logit, const mpg_roi_t *roi, int img_w,
                           int img_h, int n, float *lm, float *presence);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Face geometry: MediaPipe's facial transformation matrix (vertical FOV 63 deg, near 1, far 10000, top-left origin) from
 * the first 468 landmarks; matrix is 4 x 4 row-major. Returns MPG_OK, MPG_ERR_ARG (a non-finite landmark among the 468),
 * or MPG_ERR_DEGENERATE (all points within 1e-3 of their mean, a Procrustes solve below MediaPipe's 1e-9 limits, or a
 * non-finite result). On any error the matrix is all NaN. */
int mpg_face_geometry(const float *lm, int img_w, int img_h, float matrix[16]);

/* Weighted orthogonal Procrustes with uniform scale (procrustes_solver.cc): target ~= M source, 3 x n each (row-major,
 * xs then ys then zs), weights n. M is 4 x 4 row-major. */
int mpg_procrustes(const float *src, const float *dst, const float *w, int n, float M[16]);

/* 3 x 3 SVD by one-sided Jacobi: A = U diag(S) V^T, S descending, U and V orthogonal (row-major). */
void mpg_svd3(const float A[9], float U[9], float S[3], float V[9]);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Camera lens (gaze-deploy dms/lens.py): pinhole (OpenCV radial k1..k3 on tan theta) or Kannala-Brandt / OpenCV fisheye
 * (k1..k4 on theta; zero terms = equidistant). */
enum { MPG_LENS_PINHOLE = 0, MPG_LENS_KB = 1 };
typedef struct {
    int model;
    int width, height;
    float fx, fy, cx, cy;
    float k[4];
    float theta_max, r_max;      /* monotone range, filled by mpg_lens_finish */
} mpg_lens_t;

/* Fill theta_max / r_max (call after setting the other fields). */
void mpg_lens_finish(mpg_lens_t *L);
/* Lens.from_fov: focal so the image corner sees half the diagonal FOV, principal point at the centre, square pixels. */
int mpg_lens_from_fov(mpg_lens_t *L, int model, float diag_fov_deg, int width, int height, const float k[4]);
/* Lens.scaled_to (same aspect ratio): scales fx, fy, cx, cy. */
void mpg_lens_scaled(const mpg_lens_t *in, int width, int height, mpg_lens_t *out);
/* Pixel -> unit ray (camera frame); NaN beyond the valid radius. Returns 0 if valid. */
int mpg_lens_pixel_to_ray(const mpg_lens_t *L, float u, float v, float ray[3]);
/* The physical lens seen from the virtual upright camera of orientation k (focal lengths swapped for odd k, principal point
 * mapped like a pixel). */
void mpg_lens_to_virtual(const mpg_lens_t *phys, int orient_k, mpg_lens_t *virt);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Ray maths (gaze2.geometry.ray_rotation): Rn turns the unit ray a onto (0, 0, 1) without roll. */
void mpg_ray_rotation(const float ray[3], float Rn[9]);
/* lens.ray_to_cam: g_cam = Rn(ray)^T g_ray, renormalised. */
void mpg_ray_to_cam(const float g_ray[3], const float ray[3], float g_cam[3]);

/* Gaze-model tokens (gaze2.landmarks.landmarks_to_features): 98 x 4 float32 from 478 x 3 image-normalised landmarks.
 * Returns MPG_ERR_DEGENERATE when the outer-corner distance or an eye width is below 1e-6 px. */
int mpg_gaze_tokens(const float *lm, int img_w, int img_h, float tokens[MPG_NUM_TOKENS * MPG_TOKEN_FEATURES]);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Per-frame measurements = gaze-deploy DriverMonitor.inputs() (without the gaze network) plus dashpal extras.          */
typedef struct {
    float eye_min_px;            /* system.eye_min_px (10.0) */
    float lid_cross_tol;         /* system.lid_cross_tol (0.05) */
    int compute_resid;           /* run the rigid mesh fit (validity residual and R_fit); 1 = as gaze-deploy. With 0 the
                                  * fit still runs when no usable face matrix is given, because head_R then comes from it */
    float fit_relief;            /* mesh fit's relief scale (mpg_mesh_fit_relief); 1 = the canonical rigid mesh */
} mpg_measure_opts_t;

enum {
    MPG_M_FACE = 1 << 0,         /* landmarks finite and usable */
    MPG_M_HEAD_R = 1 << 1,       /* head_R valid (from the face matrix, or from R_fit when MPG_M_HEAD_R_FIT is also set) */
    MPG_M_RAY = 1 << 2,
    MPG_M_LID = 1 << 3,          /* both EARs finite */
    MPG_M_R_DROWSY = 1 << 4,
    MPG_M_HEAD_PITCH = 1 << 5,
    MPG_M_RESID = 1 << 6,        /* mesh fit ok: resid and R_fit valid */
    MPG_M_TOKENS = 1 << 7,
    MPG_M_HEAD_R_FIT = 1 << 8    /* head_R is the mesh-fit fallback R_fit (no usable face matrix), as inputs() head_source
                                  * 'auto'; head_pitch_deg stays NaN then, as in gaze-deploy */
};

typedef struct {
    uint32_t flags;              /* MPG_M_* */
    /* gaze-deploy inputs() */
    float ray[3];                /* camera -> face unit ray through the pixel midpoint of 33 and 263 (dms/head.py face_ray) */
    float head_R[9];             /* matrix_head(mode='ray') R_cam, row-major; R_fit when there is no usable matrix (inputs()
                                  * head_source 'auto'); NaN if neither exists */
    float lid[2];                /* EAR [right, left] (lid_source 'auto' without blendshapes) */
    uint8_t eye_ok[2];           /* readable */
    float resid;                 /* rigid mesh-fit RMS residual, IOD units (NaN when not computed) */
    float r_drowsy;              /* mean EAR (drowsy_no_blend source 'ear') */
    float head_pitch_deg;        /* drowsy.head_pitch_deg(matrix) */
    float face_box[4];           /* x0, y0, x1, y1 pixels over the first 468 landmarks */
    float eye_px[2];             /* outer-corner midpoint, pixels */
    /* validity details (dms/validity.py frame_features) */
    uint8_t vis[2], reasons[2];  /* reasons: 1 nose_hidden, 2 folded */
    float eye_w_px[2], lid_sep[2], ear[2];
    float R_fit[9];              /* rigid mesh-fit head rotation (head_source fallback) */
    /* gaze model input */
    float tokens[MPG_NUM_TOKENS * MPG_TOKEN_FEATURES];
    /* dashpal extras */
    float iod_px;                /* |p33 - p263| */
    float head_ypr_deg[3];       /* AIM head angles: euler(Rn(ray) head_R), the head rotation relative to the camera-to-face
                                  * line of sight (MediaPipe's ray-frame rotation), as the old weak-perspective estimator
                                  * that dms_aim's limits came from; yaw + = face toward image right, pitch + = up, roll + =
                                  * clockwise on screen */
    float lm_box[4];             /* x0, y0, x1, y1 of all 478 landmarks, image-normalised */
    float mar;                   /* 3-D |p13 - p14| / |p61 - p291| on (x W, y H, z W), old dashpal's definition */
    float mouth_w;               /* 3-D |p61 - p291| / |p33 - p263| (old dashpal's smile cue; not in FRAME v1) */
} mpg_measure_t;

void mpg_measure_default_opts(mpg_measure_opts_t *o);
/* lm: 478 x 3 image-normalised (virtual image W x H); matrix: the face matrix for these landmarks (from mpg_face_geometry)
 * or NULL; lens: the virtual camera (mpg_lens_to_virtual). Returns MPG_OK or MPG_ERR_NOFACE (non-finite landmarks). */
int mpg_measure(const float *lm, int img_w, int img_h, const float *matrix, const mpg_lens_t *lens, const mpg_measure_opts_t *o,
                mpg_measure_t *m);
/* The eye fields of mpg_measure from another landmark set (F4: R192's own mesh points, whose lids follow the recording, while
 * the gaze stage keeps the eye-network-merged ones): vis, reasons, eye_w_px, lid_sep, eye_ok, ear, lid, r_drowsy and the
 * MPG_M_LID / MPG_M_R_DROWSY flags are rewritten (the same arithmetic as mpg_measure); every other field of m is kept. Returns
 * MPG_OK, or MPG_ERR_NOFACE / MPG_ERR_ARG with those fields left invalid (NaN, eye_ok 0, flags cleared). */
int mpg_measure_eyes(const float *lm, int img_w, int img_h, const mpg_measure_opts_t *o, mpg_measure_t *m);

/* Pieces of mpg_measure, exposed for tests and reuse. */
void mpg_ear(const float *lm, int img_w, int img_h, float ear[2]);
void mpg_matrix_head(const float matrix[16], const float ray[3], float R_cam[9]);
float mpg_head_pitch_deg(const float matrix[16]);
void mpg_euler(const float R[9], float ypr_deg[3]);
/* Rigid mesh fit (dms/head.py mesh_fit, points 'rigid', method 'pnp'): returns 0 when ok. */
int mpg_mesh_fit(const float *lm, int img_w, int img_h, const mpg_lens_t *lens, float R_cam[9], float t_cam[3], float *resid);
/* The same fit against the rigid mesh with its relief scaled: z -> zc + relief (z - zc), zc the mean z of all of
 * mpg_rigid_mesh_mm (x and y unchanged). relief 1 is mpg_mesh_fit exactly. */
int mpg_mesh_fit_relief(const float *lm, int img_w, int img_h, const mpg_lens_t *lens, float relief, float R_cam[9],
                        float t_cam[3], float *resid);

/* ---------------------------------------------------------------------------------------------------------------- */
/* Tracker: the ROI policy of ARCHITECTURE.md section 3 (MediaPipe VIDEO mode with one face, plus a detector refresh).  */
typedef struct {
    float min_presence;          /* min_face_presence_confidence (0.5): landmarks below it lose the track */
    float min_det_score;         /* min_face_detection_confidence (0.5): mpg_track_detections ignores weaker detections */
    uint32_t det_refresh_ms;     /* also run the detector this often while tracking (1000); 0 = never (MediaPipe VIDEO mode,
                                  * num_faces 1) */
    int det_every_frame;         /* 1 = run the detector on every frame and use its ROI whenever it finds a face, the tracked
                                  * ROI only on a miss: gaze-deploy's validated front end (H_hyb, MediaPipe VIDEO mode with
                                  * num_faces 2) and the fallback of ARCHITECTURE.md 3.2. Overrides det_refresh_ms. */
    float assoc_iou;             /* > 0: MediaPipe's AssociationNormRectCalculator (face_landmark_front, min_similarity_threshold
                                  * 0.5): while the ROI comes from the previous frame's landmarks, a detection whose ROI
                                  * overlaps it by IoU > assoc_iou (rotation ignored, as MediaPipe's ToRectangle) does not
                                  * replace it; a detection elsewhere still re-anchors. 0 (default): every detection replaces
                                  * the ROI. */
    /* Tracker-only mode (run-through 3, F1): the detector runs only to acquire or re-acquire; on a tracked frame the next
     * ROI comes from the last landmarks alone (mpg_roi_from_landmarks: box of the 478 points, squared, x1.5, rotation from
     * the eye corners, so aspect and size follow the mesh, not a drifting box). The next frame runs the detector (with the
     * association above) when: the track is lost (presence < min_presence); conf_frames frames in a row have presence below
     * conf_presence; the ROI side changes by more than a factor jump_size against the previous frame's ROI, or its centre
     * moves by more than jump_pos x the side; the ROI side has drifted by more than a factor drift_size from the side
     * recorded at the last detector frame; or redetect_ms has passed since the last detector run. Overrides det_every_frame
     * and det_refresh_ms. */
    int track_only;              /* 1 = tracker-only mode; 0 (default) = the rules above */
    uint32_t redetect_ms;        /* periodic detector check while tracking (0 = none) */
    float conf_presence;         /* presence below this is "not confident" (0.9) */
    int conf_frames;             /* this many non-confident frames in a row -> detector (2) */
    float jump_size;             /* ROI side ratio to the previous frame's beyond this (or below 1/this) -> detector (1.25) */
    float jump_pos;              /* ROI centre move beyond this x the previous side -> detector (0.25) */
    float drift_size;            /* ROI side ratio to the side at the last detector frame beyond this (or 1/this) (1.3) */
    /* ROI from landmarks (any mode): 0 = MediaPipe's (mpg_roi_from_landmarks); 1 = detector-equivalent box from the landmark
     * box (mpg_roi_from_landmarks_deq: width deq[0] x, height deq[1] x the axis-aligned box of the 478 points, centre moved by
     * deq[2] x its width and deq[3] x its height, not squared, x1.5, rotation from the eye corners), so a tracked crop frames
     * the face as the detector's crop does; deq fitted on training subjects (tools/gaze_eval/f1_track.py fitroi) */
    int roi_mode;
    float deq[4];
} mpg_track_opts_t;

/* Tracker-only re-detect causes (mpg_tracker_t.n_redet). */
enum { MPG_REDET_PERIODIC = 0, MPG_REDET_CONF, MPG_REDET_SIZE, MPG_REDET_POS, MPG_REDET_DRIFT, MPG_REDET_LOST, MPG_REDET_N };

typedef struct {
    mpg_track_opts_t opt;
    int has_roi;                 /* a ROI for the next landmark run exists */
    mpg_roi_t roi;               /* ROI for the next landmark run (virtual pixels) */
    int roi_from_detector;       /* this ROI came from the detector this frame */
    uint32_t t_last_det_ms;
    int det_ever;
    float det_score;             /* score of the detection that last set the ROI */
    /* tracker-only mode state */
    int redetect;                /* 1 = the next frame runs the detector */
    int low_run;                 /* non-confident frames in a row */
    float ref_side;              /* ROI side (sqrt(w h), px) at the last detector frame; 0 = take the next landmark ROI's */
    uint32_t n_redet[MPG_REDET_N];   /* re-detect causes since init (statistics; not cleared by mpg_track_reset) */
    uint32_t n_track_frames, n_det_frames;   /* tracker-only mode: frames with a kept landmark ROI, detector runs (statistics) */
    mpg_roi_t last_det_roi;      /* ROI of the largest detection on the last detector frame that found one (tests, fits) */
    int have_det_roi;
} mpg_tracker_t;

void mpg_track_default_opts(mpg_track_opts_t *o);
void mpg_track_init(mpg_tracker_t *tr, const mpg_track_opts_t *o);
void mpg_track_reset(mpg_tracker_t *tr);
/* Whether the detector must run on the frame at t_ms. */
int mpg_track_need_detector(const mpg_tracker_t *tr, uint32_t t_ms);
/* Feed the projected detections of this frame (image-normalised; n may be 0). The largest face with score >= min_det_score
 * becomes the ROI (a detection whose ROI is not finite is ignored). Returns 1 if a ROI for the landmark model exists now. */
int mpg_track_detections(mpg_tracker_t *tr, const mpg_detection_t *dets, int n, int img_w, int img_h, uint32_t t_ms);
/* Feed the decoded landmarks and presence of the landmark run on tr->roi: presence >= min_presence with finite landmarks
 * keeps the track (next ROI from these landmarks), otherwise the track is lost and the next frame runs the detector.
 * Returns 1 if tracked. */
int mpg_track_landmarks(mpg_tracker_t *tr, const float *lm, float presence, int img_w, int img_h);

#ifdef __cplusplus
}
#endif
#endif /* MPGRAPH_H */
