# mpgraph: the MediaPipe Face Landmarker graph and the per-frame measurements in C

mpgraph is the part of the WE2 vision pipeline that runs on the Cortex-M55 around the two networks. It does everything MediaPipe's Face Landmarker does except the networks themselves (detector anchors, decode, weighted NMS, projection, the detection and tracking ROIs, the two image warps, landmark decoding and un-projection, the face geometry matrix), and then computes the per-frame measurements of gaze-deploy's `DriverMonitor.inputs()` plus the dashpal extras. The detector, the landmark model and the gaze model run on the NPU and are not part of this library.

The library is C99 with float32 maths. It has no SDK dependency, no static state and no allocation: every buffer belongs to the caller. It builds warning-free with host `gcc -Wall -Wextra -Werror` and with `arm-none-eabi-gcc -mcpu=cortex-m55 -mfloat-abi=hard -mthumb -O2`.

Behaviour follows `docs/rewrite/notes/F_mediapipe_internals.md` (MediaPipe commit `2f787dbfe2cb65152d3be409aaff8484a4e8f21b`) and `docs/rewrite/ARCHITECTURE.md` section 3. The measured parity with MediaPipe and gaze-deploy is in `docs/rewrite/tracks/T5.md`.

## Files

| File | What |
|---|---|
| `include/mpgraph.h` | The whole public API (the only header an application includes) |
| `src/mpg_detect.c` | Anchors, detector decode, weighted NMS, letterbox ROI, projection, detection to ROI, landmarks to ROI, landmark decode |
| `src/mpg_warp.c` | The warp sampler (RGB888, gray, YUV420 planar or semi-planar) with its Helium (MVE) YUV path, mount orientation, luma and chroma means |
| `src/mpg_mve.h` | Helium access: `<arm_mve.h>` on the M55; on the host (`MPG_MVE_SHIM=1`, tests only) a plain-C model of the few MVE intrinsics used |
| `src/mpg_geometry.c` | 3 x 3 Jacobi SVD, weighted Procrustes, the face geometry pipeline (4 x 4 matrix) |
| `src/mpg_lens.c` | Lens model (pinhole, Kannala-Brandt), ray rotation, gaze conversion to the camera frame |
| `src/mpg_measure.c` | Validity, EAR, face ray, head rotation, rigid mesh fit, gaze tokens, dashpal extras |
| `src/mpg_track.c` | The ROI tracker (VIDEO mode with one face, plus a detector refresh) |
| `src/mpg_tables.c` | Generated data: canonical mesh, Procrustes landmarks and weights, rigid mesh-fit model, token indices. Do not edit: run `tools/mpgraph/gen_tables.py` |
| `Makefile` | Host shared objects for the tests (default, `_dp`, `_mve`), warning checks, M55 objects (default, single-precision target, `dp`, scalar), size report |

## Build

`make -C firmware/we2/mpgraph` builds the host shared objects (`build_mpgraph/libmpgraph.so`, the default; `libmpgraph_dp.so`, the double-precision warp set-up; `libmpgraph_mve.so`, the Helium path through the host intrinsics model), the host warning checks of all three, the M55 objects and archive `build_mpgraph/m55/libmpgraph.a`, the single-precision-FPU check (`m55sp`), the `m55dp` and scalar (`m55scalar`) M55 builds, and prints the M55 code size.

In the WE2 application, compile the seven `src/*.c` files with the SDK flags and add `include/` to the include path. Defines:

- `MPG_NO_DOUBLE` (default 1): the warp set-up is float-only, because the HX6538 datasheet lists a half/single-precision FPU (note D) and a double instruction would fault on such an FPU. `MPG_NO_DOUBLE=0` restores OpenCV's double set-up (bit-exact OpenCV corner arithmetic); use it only after bring-up shows double precision works. Both pass the same end-to-end gate against MediaPipe (0.0034 px). Against the classic OpenCV warp model the float set-up differs on 0 to 24 of 196,608 crop values (at most 0.012 %, by at most 2 levels) on the four test ROIs; the double set-up on 0 to 3.
- Helium: with `-mcpu=cortex-m55` (`__ARM_FEATURE_MVE`) the YUV420 `yuv_fast` CV8U warp runs 4 tensor pixels per step in MVE, bit-identical to the scalar code (checked on the host through the intrinsics model, `tests/test_mpgraph_mve.py`). `MPG_NO_MVE=1` forces the scalar code (for bring-up comparisons). `MPG_MVE_SHIM=1` is for host tests only.
- `-ffp-contract=off` is the default in ISO C mode and keeps the float arithmetic identical to the host build; with `-std=gnu99` add it explicitly if bit-identical results with the host matter.

## Conventions

- Pixel coordinates follow MediaPipe and OpenCV's warp: pixel index i sits at coordinate i. A MediaPipe landmark (x/W, y/H) is the pixel (x W, y H).
- Landmarks are 478 x 3 floats in MediaPipe's form: x/W, y/H, z in units of W.
- Every ROI, detection and landmark lives in the virtual upright image (see mount orientation below).
- The camera frame is OpenCV's: +x right, +y down, +z away from the camera. Gaze and head vectors point away from the face, so looking into the camera is (0, 0, -1).
- Eye index 0 is the subject's right eye (landmark 33 side, image left), eye index 1 the left eye.
- Functions return `MPG_OK` (0) or a negative error code.

## Per-frame flow

This is the order the WE2 application calls the library in. The three model runs are the application's job.

1. Describe the camera frame with an `mpg_image_t` (format, size, plane pointers, `orient_k`, `yuv_fast = 1`).
2. Ask the tracker whether the detector must run: `mpg_track_need_detector(&tr, t_ms)`.
3. If yes: `mpg_warp_detector_input()` writes the 128 x 128 x 3 detector input (int8 with the model's scale and zero point, or float) and returns the letterbox ROI. Run the detector. Decode with `mpg_detector_decode()` (float or int8 output tensors; `max_out` 64 bounds the NMS cost, 896 gives exact MediaPipe parity), merge with `mpg_nms_weighted()`, map each detection to the image with `mpg_detection_project()`, and hand them to `mpg_track_detections()`. The largest face with a score of at least `min_det_score` becomes the ROI.
4. If `tr.has_roi`: `mpg_warp_landmark_input(&img, &tr.roi, ...)` writes the 256 x 256 x 3 landmark input. Run the landmark model. `mpg_landmarks_decode()` turns its 1434 values and presence logit into image landmarks and the presence score. `mpg_track_landmarks()` keeps the track (the next ROI comes from these landmarks) or drops it when presence is below 0.5 or a landmark is not finite.
5. `mpg_face_geometry()` gives the 4 x 4 facial transformation matrix. If it fails, pass NULL as the matrix in the next step.
6. `mpg_measure()` gives every measurement for the FRAME message, including the 98 x 4 gaze tokens. Without a usable matrix it fills `head_R` from the mesh fit (`R_fit`) and sets `MPG_M_HEAD_R_FIT`, as gaze-deploy's `inputs()` does; the app needs no fallback of its own. Run the gaze model on the tokens, then `mpg_ray_to_cam(g_ray, m.ray, gaze)` gives the camera-frame gaze.
7. `mpg_luma_mean()` over the face box (face luma) and over the whole frame (scene luma). `mpg_chroma_mean()` over the whole frame gives the infrared scene flag (FRAME flags bit 9): `chroma < MPG_IR_CHROMA_MAX`. The threshold (4.0) is an estimate to be set at bring-up.

## API reference

### Detector

- `mpg_anchors_blazeface_short(anchors)` fills the 896 BlazeFace short-range anchor centres. Call it once at start-up.
- `mpg_detector_decode(reg, scores, anchors, min_score, out, max_out)` decodes the regressors (896 x 16) and score logits (896). A tensor is an `mpg_tensor_t`: either `f` (float data) or `q` (int8 data) with `scale` and `zero_point`. It keeps anchors whose sigmoid score is at least `min_score` (0.5 in MediaPipe) and returns how many it wrote. The detections are normalised to the 128 x 128 tensor. While fewer than `max_out` anchors pass, the output is MediaPipe's (anchor order). When more pass, the `max_out` highest scores are kept, so the stride-16 anchors of a large close face are never the ones dropped. Use `max_out = 896` for exact parity, or 64 to bound the worst case: weighted NMS costs grow with the square of the candidates, an estimated 47 to 94 ms on the M55 for 896 separate candidates against under 1 ms with 64 (`tools/mpgraph/cost_model.py`).
- `mpg_nms_weighted(dets, n, iou, idx_work, out, max_out)` is MediaPipe's weighted NMS (IoU threshold 0.5). `idx_work` is scratch for n ints that holds the score order; `dets` is not changed. The output is in score order.
- `mpg_letterbox_roi(w, h)` is the detector's input ROI: the whole image padded to a square.
- `mpg_detection_project(in, roi, w, h, out)` maps a tensor-normalised detection to image-normalised coordinates.
- `mpg_detection_largest(dets, n, w, h)` is the index of the largest box (the driver).
- `mpg_roi_from_detection(det, w, h)` is the landmark ROI of a detection: the box centre and size times 1.5, rotation from keypoint 0 to keypoint 1 (MediaPipe Tasks, no squaring).

### Landmarks and tracking

- `mpg_landmarks_decode(raw, presence_logit, roi, w, h, lm, &presence)` divides the raw values by 256, un-projects them through the ROI and applies the sigmoid to the presence logit.
- `mpg_roi_from_landmarks(lm, w, h)` is the next frame's ROI: the box of all 478 landmarks, rotation from landmark 33 to 263, squared on the long side in pixels, times 1.5.
- `mpg_roi_iou(a, b)` is the IoU of two ROIs ignoring rotation.
- The tracker (`mpg_tracker_t`, `mpg_track_init`, `mpg_track_need_detector`, `mpg_track_detections`, `mpg_track_landmarks`, `mpg_track_reset`) runs the detector when there is no track, after a lost track (presence below `min_presence`, or non-finite landmarks), and every `det_refresh_ms` (default 1000; 0 turns the refresh off, which is exactly MediaPipe VIDEO mode with one face). `det_every_frame = 1` runs the detector on every frame whatever the timestamps: this is gaze-deploy's validated front end (`H_hyb`, VIDEO mode with `num_faces = 2`) and the fallback of ARCHITECTURE.md 3.2 if tracked ROIs turn out to change the eye features. `mpg_track_detections()` ignores detections below `min_det_score` (0.5) and detections whose ROI is not finite. A detector miss keeps the tracked ROI. There is no landmark smoothing.

### Warps

- `mpg_warp(img, roi, out_w, out_h, opts, out)` samples the rotated ROI into an `out_h x out_w x 3` RGB tensor (HWC). Tensor pixel (u, v) reads the point centre + R(rotation) ((u/out_w - 0.5) w, (v/out_h - 0.5) h): OpenCV's integer-coordinate convention, no half-pixel offset. `opts` chooses the border (`MPG_BORDER_ZERO` or `MPG_BORDER_REPLICATE`), the interpolation, and the output: float `v * alpha + beta`, or int8 `round((v * alpha + beta) / q_scale) + q_zero_point`. It returns `MPG_ERR_ARG` and writes nothing for a non-finite ROI, a centre or size beyond 1e6 px, a rotation beyond 1000 rad, an output above 4096 x 4096, or non-finite `alpha`, `beta` or `q_scale`.
- int8 rounding is pinned: half away from zero, TFLite's Quantize kernel (`TfLiteRound` = `std::round`), with quotients within 1e-3 of a .5 tie treated as the tie so float error never decides. With the detector's int8 input (scale 1/127.5, zero point 0) every 8-bit level is an exact tie: level i gives i - 128 below 128 and i - 127 from 128 (255 clamps to 127), zero mean bias. With the landmark model's (1/255, -128) level i gives i - 128. The model track's evaluation quantiser should use the same rule; `np.round` (half to even) maps pairs of detector levels to one value.
- Interpolation `MPG_INTERP_CV8U` reproduces what MediaPipe does on an 8-bit image: OpenCV's classic `warpPerspective` with coordinates rounded to 1/32 pixel, 15-bit integer weights and 8-bit rounding. It is bit-exact with a numpy model of that code and is the mode to use on the device. `MPG_INTERP_CV` is the same with float weights; `MPG_INTERP_FLOAT` is plain bilinear at the exact coordinate.
- `mpg_warp_detector_input()` and `mpg_warp_landmark_input()` are the two MediaPipe warps with their fixed settings (zero border and [-1, 1] for the detector; replicate border and [0, 1] for the landmark model). Pass `q_scale > 0` for int8 output.

### Frame formats

- `MPG_FMT_RGB888` (interleaved R, G, B), `MPG_FMT_GRAY8` (fed as R = G = B), `MPG_FMT_YUV420`.
- The Himax WE2 SDK writes the camera frame as planar I420: in `cisdp_cfg.h` of each sensor folder under `firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/EPII_CM55M_APP_S/app/scenario_app/*/cis_sensor/`, the HW5x5 WDMA3 buffer is "YUV420: Y = W*H byte, U = ((W*H)>>2) byte, V = ((W*H)>>2) byte", one block of W*H*3/2 bytes. For that layout set `p0 = base`, `stride0 = W`, `u = base + W*H`, `v = u + W*H/4`, `stride_uv = W/2`, `uv_step = 1`. NV12 is `u = uv`, `v = uv + 1`, `uv_step = 2`, `stride_uv = W`; NV21 swaps u and v.
- Chroma sample (i, j) is taken to sit at luma (2i + 0.5, 2j + 0.5) (centred siting). The colour matrix is BT.601, full range (`MPG_YUV_BT601_FULL`, the JPEG convention) or limited range. Which range and siting the HW5x5 block produces is not documented in the SDK; it must be checked at bring-up (see T5 open issues).
- `yuv_fast = 0` decodes each source pixel to RGB and then interpolates, so the tensor equals the warp of an RGB frame. `yuv_fast = 1` interpolates Y, U and V on their own planes and converts once per tensor pixel with integer arithmetic. It runs about five times faster than the exact path on the host (1.2 ms against 6.3 ms for the 256 x 256 crop) and moved the landmarks by at most 0.085 px on the bench frame (eye and iris points 0.041 px). Use `yuv_fast = 1` on the device.

### Luma, chroma and the IR flag

- `mpg_luma_mean(img, x0, y0, x1, y1, step)` and `mpg_chroma_mean(...)` average over the virtual box [x0, x1) x [y0, y1) (the virtual pixels floor(x0) to ceil(x1) - 1, clipped to the image), every `step` pixels on a grid anchored at the box's top-left physical corner. With `step = 1` every orientation reads exactly the same pixels. NaN for empty or non-finite boxes.
- Luma: Y for YUV and gray, (77 R + 150 G + 29 B) >> 8 for RGB. Chroma: |U - 128| + |V - 128| of each pixel's chroma sample (BT.601 full range computed from RGB frames); NaN for gray frames.

### Mount orientation

- `orient_k` (0-3) says that the physical frame shows the scene turned k x 90 degrees clockwise. The virtual upright image is the physical one turned back; for odd k its size is H x W. All ROIs, detections and landmarks are in the virtual image; the samplers read the physical buffer directly, so no rotated copy is made.
- `mpg_orient_to_physical()` and `mpg_orient_to_virtual()` convert pixel coordinates (exact inverses, the same permutation as `cv2.rotate`).
- `mpg_lens_to_virtual(phys, k, &virt)` gives the virtual camera: focal lengths swapped for odd k, principal point mapped like a pixel. Pass the virtual lens to `mpg_measure()`.
- For the orientation search, call `mpg_warp_detector_input()` with `img.orient_k` set to each k in turn.

### Geometry and lens

- `mpg_face_geometry(lm, w, h, matrix)` is MediaPipe's geometry pipeline: canonical mesh, 33 weighted Procrustes landmarks, vertical field of view 63 degrees, near 1, far 10000, top-left origin. `w` and `h` must be the size of the image the landmarks are normalised to.
- `mpg_procrustes()` and `mpg_svd3()` are exposed for reuse.
- `mpg_lens_t` holds the model (`MPG_LENS_PINHOLE` with k1..k3, or `MPG_LENS_KB` with k1..k4), the image size and fx, fy, cx, cy. After filling it call `mpg_lens_finish()`. `mpg_lens_from_fov()` builds gaze-deploy's spec-sheet lens (focal from the diagonal field of view); gaze-deploy's default for a 640 x 480 frame is `MPG_LENS_KB`, 140 degrees. `mpg_lens_pixel_to_ray()` gives the unit ray of a pixel.
- `mpg_ray_rotation(ray, Rn)` is the roll-free rotation that takes the ray to (0, 0, 1). `mpg_ray_to_cam(g_ray, ray, g_cam)` turns the gaze model's ray-frame output into the camera frame.

### Measurements

`mpg_measure(lm, w, h, matrix, lens, opts, &m)` fills an `mpg_measure_t`. `opts` may be NULL (defaults: `eye_min_px` 10, `lid_cross_tol` 0.05, mesh fit on). The `flags` field says which values are valid; invalid floats are NaN.

| Field | Meaning | gaze-deploy source |
|---|---|---|
| `ray` | camera-to-face unit ray through the pixel midpoint of landmarks 33 and 263, through the lens | `dms/head.py` `face_ray` |
| `head_R` | head rotation in the camera frame from the face matrix, row-major; without a usable matrix the mesh fit's `R_fit` (flag `MPG_M_HEAD_R_FIT`) | `matrix_head(mode='ray')`; `inputs()` with `head_source` 'auto' |
| `lid`, `ear` | eye aspect ratio [right, left] in pixels | `dms/eyes.py` `ear`; `inputs()` lid without blendshapes |
| `eye_ok`, `vis`, `reasons`, `eye_w_px`, `lid_sep` | eye readability and its parts | `dms/validity.py` `frame_features` |
| `resid`, `R_fit` | rigid canonical-mesh fit through the lens: RMS residual in IOD units and its head rotation | `mesh_fit('rigid', 'pnp')` |
| `r_drowsy` | mean EAR | `inputs()`, `drowsy_no_blend` |
| `head_pitch_deg` | pitch of the face matrix's forward axis (NaN without a matrix, as in gaze-deploy) | `dms/drowsy.py` `head_pitch_deg` |
| `face_box`, `eye_px` | box of the first 468 landmarks and the outer-corner midpoint, pixels | `inputs()` |
| `tokens` | 98 x 4 gaze-model input in gaze-deploy's token order | `gaze2/landmarks.py` `landmarks_to_features` |
| `iod_px` | outer-eye-corner distance, pixels | dashpal extra |
| `head_ypr_deg` | AIM head angles: yaw (+ face toward image right), pitch (+ up), roll (+ clockwise on screen) of `Rn(ray) head_R`, the head rotation relative to the camera-to-face line of sight (MediaPipe's ray-frame rotation). That is the frame of the old weak-perspective estimator that `dms_aim`'s limits came from (yaw and pitch agree with it at slopes 1.10 and 0.97 on 200 LBW rows; the camera-frame euler read 0.68 and 0.83) | `dms/head.py` `euler`; the frame and signs of `dms_aim.h` |
| `lm_box` | box of all 478 landmarks, x0, y0, x1, y1 normalised | dashpal extra |
| `mar` | inner-lip gap (13-14) over mouth width (61-291), 3-D distances on (x W, y H, z W): old dashpal's definition, so the yawn threshold (MAR > 0.6) keeps its meaning and a turned head does not inflate it | dashpal extra (`dms/features.py`) |
| `mouth_w` | mouth width over outer-eye-corner distance, 3-D (old dashpal's smile cue; not carried in FRAME v1) | dashpal extra (`dms/features.py`) |

Set `opts.compute_resid = 0` to skip the mesh fit when a face matrix exists. It is the most expensive measurement (about 19 Levenberg-Marquardt steps on the bench frame) and gaze-deploy's runtime does not use the residual (`runtime.resid_max` is infinite). Without a usable matrix the fit still runs, because `head_R` then comes from `R_fit`.

The pieces are also callable on their own: `mpg_ear`, `mpg_gaze_tokens`, `mpg_matrix_head`, `mpg_head_pitch_deg`, `mpg_euler`, `mpg_mesh_fit`.

## Memory

No function allocates. The largest stack frames on the M55 (`-fstack-usage`, `-O2`) are `mpg_mesh_fit` 2800 bytes, `mpg_warp` 1960 bytes and `mpg_face_geometry` 1328 bytes. `mpg_measure_t` is about 1.7 KB and belongs to the caller. The library has no `.data` or `.bss`. The M55 code size is about 38 KB including 8.8 KB of tables and the Helium path (36 KB with `MPG_NO_MVE=1`; `make -C firmware/we2/mpgraph size`).

## Tests

The host tests drive the shared object through ctypes: `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_mpgraph_*.py`. `MPG_LIB=dp` runs them against the double set-up build and `MPG_LIB=mve` against the Helium path (host model). See `docs/rewrite/tracks/T5.md` for what each test file checks and the measured results.
