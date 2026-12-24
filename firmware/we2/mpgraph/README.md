# mpgraph library

mpgraph is the part of the vision board's pipeline that runs on the CPU around the face models. It does the work of MediaPipe's Face Landmarker except for the networks: it prepares the model inputs, decodes the outputs, tracks the face, and calculates the head pose. It then calculates the measurements in each FRAME message, such as the eye opening and the face size.

The library is C99 with 32-bit floats. It has no SDK dependency, no static state, and no allocation, so the caller owns every buffer. It follows MediaPipe commit `2f787dbfe2cb65152d3be409aaff8484a4e8f21b`.

## Files

| Path | Contents |
|---|---|
| `include/mpgraph.h` | The public API, and the only header that an app includes |
| `src/mpg_detect.c` | Detector anchors, decoding, and non-maximum suppression (NMS), the face regions, and landmark decoding |
| `src/mpg_warp.c` | The image sampler for RGB, gray, and YUV420 frames, the mount orientation, and the brightness and color means |
| `src/mpg_mve.h` | Access to the Helium vector instructions. On a PC, a C model of the instructions for the tests. |
| `src/mpg_geometry.c` | The face matrix: SVD, Procrustes, and the 4 x 4 matrix |
| `src/mpg_lens.c` | The lens models and the ray calculations |
| `src/mpg_measure.c` | The measurements, the rigid mesh fit, and the gaze model's input |
| `src/mpg_track.c` | The face tracker |
| `src/mpg_tables.c`, `src/mpg_tables.h` | Generated tables. Don't edit them. Run `tools/mpgraph/gen_tables.py`. |
| `src/mpg_internal.h` | Declarations that the source files share |
| `Makefile` | The builds for the PC and the Cortex-M55 |

## Build the library

To build everything and print the code size, run:

```
make -C firmware/we2/mpgraph
```

The results are in `build_mpgraph/`:

| Target | Result |
|---|---|
| `host` | `libmpgraph.so`, the default build |
| `hostdp` | `libmpgraph_dp.so`, with a double-precision sampler setup |
| `hostmve` | `libmpgraph_mve.so`, the Helium code on the C model of the instructions |
| `hostmvefill` | `libmpgraph_mvefill.so`, the same with `MPG_WARP_FILL` and `MPG_WARP_STATS` |
| `hostcheck` | A warnings check of all four host builds |
| `m55` | `m55/libmpgraph.a` for the Cortex-M55 |
| `m55sp`, `m55dp`, `m55scalar` | Cortex-M55 checks: single precision only, double-precision setup, and no Helium |
| `size` | The code size of the `m55` build |

To use the library in an app, compile the seven `src/*.c` files and add `include/` to the include path. The vision board app does this in its own build.

| Define | Default | Effect |
|---|---|---|
| `MPG_NO_DOUBLE` | 1 | 1 sets up the sampler with floats only, for an FPU without double precision. 0 gives OpenCV's exact corner arithmetic. |
| `MPG_NO_MVE` | 0 | 1 uses the scalar code on a chip with Helium |
| `MPG_WARP_FILL` | 0 | 1 uses the faster crop code. The production image sets it. |
| `MPG_WARP_STATS` | 0 | 1 counts the pixels of each code path in `mpg_warp_stats` |
| `MPG_MVE_SHIM` | 0 | 1 compiles the Helium code on a PC. For the tests only. |

The Helium code gives the same bytes as the scalar code. To also match the PC build in the other calculations, compile with `-ffp-contract=off`. That is the default with `-std=c99`, but not with `-std=gnu99`.

## Conventions

- Pixel index i is at coordinate i, as in MediaPipe and OpenCV. The landmark (x / W, y / H) is the pixel (x W, y H).
- Landmarks are 478 x 3 floats: x / W, y / H, and z in units of W.
- Regions, detections, and landmarks are in the upright image. See [Mount orientation](#mount-orientation).
- The camera axes are x to the right, y down, and z away from the camera. Gaze and head vectors point out of the face, so looking into the camera is (0, 0, -1).
- Eye 0 is the driver's right eye (landmark 33), and eye 1 is the left eye (landmark 263).
- Functions return `MPG_OK` (0) or a negative error code.

## Process a frame

The app runs the models. Call the library in this order:

1. Describe the frame with an `mpg_image_t`: format, size, plane pointers, and `orient_k`. Set `yuv_fast` to 1.
2. Ask `mpg_track_need_detector()` whether the detector must run. If it returns 0, go to step 4.
3. Run the detector:
   1. `mpg_warp_detector_input()` writes the 128 x 128 x 3 input and returns the region that it sampled.
   2. After the model runs, call `mpg_detector_decode()`, `mpg_nms_weighted()`, and `mpg_detection_project()`.
   3. Pass the detections to `mpg_track_detections()`. The largest face with a score of at least `min_det_score` becomes the face region.
4. If `tr.has_roi` is set, run the face mesh:
   1. `mpg_warp_landmark_input_n()` writes the n x n x 3 input. The production model uses n = 192, and the plain build's model uses 256.
   2. After the model runs, `mpg_landmarks_decode_n()` gives the landmarks and the presence score.
   3. `mpg_track_landmarks()` keeps or drops the track.
5. `mpg_face_geometry()` gives the face matrix. If it fails, pass `NULL` as the matrix in the next step.
6. `mpg_measure()` gives the measurements and the input of the gaze model.
7. After the gaze model runs, `mpg_ray_to_cam(g_ray, m.ray, gaze)` turns its result into the camera frame.
8. `mpg_luma_mean()` gives the brightness of the face and the scene. `mpg_chroma_mean()` over the whole frame gives the infrared flag: the scene is infrared when the result is below `MPG_IR_CHROMA_MAX` (4.0). This limit is an estimate.

## API reference

`include/mpgraph.h` documents every argument.

### Detector

| Function | What it does |
|---|---|
| `mpg_anchors_blazeface_short(anchors)` | Fills the 896 anchor centers. Call it once at the start. |
| `mpg_detector_decode(reg, scores, anchors, min_score, out, max_out)` | Decodes the model's 896 boxes and scores. Returns the number of detections with a score of at least `min_score`. |
| `mpg_nms_weighted(dets, n, iou, idx_work, out, max_out)` | Merges overlapping detections. MediaPipe uses `iou` 0.5. `idx_work` is a buffer of n integers. The output is in score order. |
| `mpg_letterbox_roi(w, h)` | Gives the whole image padded to a square, which is the detector's input region |
| `mpg_detection_project(in, roi, w, h, out)` | Converts a detection from the model's input to the image |
| `mpg_detection_largest(dets, n, w, h)` | Gives the index of the largest box |
| `mpg_roi_from_detection(det, w, h)` | Gives the face region of a detection: the box times 1.5, rotated to the eye line |

An `mpg_tensor_t` holds float data in `f`, or int8 data in `q` with its `scale` and `zero_point`.

When more than `max_out` detections pass, `mpg_detector_decode()` keeps the highest scores. Use 896 to match MediaPipe exactly, or 64 to limit the time. The NMS time grows with the square of the number of detections. For 896 detections it is an estimated 47 to 94 ms on the vision board, and for 64 it is under 1 ms (`tools/mpgraph/cost_model.py`).

### Landmarks and tracking

| Function | What it does |
|---|---|
| `mpg_landmarks_decode_n(raw, presence_logit, roi, w, h, n, lm, &presence)` | Converts the model's output to image landmarks and a presence score |
| `mpg_landmarks_decode(...)` | The same for n = 256 |
| `mpg_roi_from_landmarks(lm, w, h)` | Gives the next face region: the box of all 478 landmarks, squared on the long side, times 1.5, rotated to the eye line |
| `mpg_roi_from_landmarks_deq(lm, w, h, deq)` | Gives a region that frames the face like the detector's region. `deq` holds the width, height, and center corrections. |
| `mpg_roi_iou(a, b)` | Gives the overlap (IoU) of two regions, ignoring rotation |
| `mpg_track_init`, `mpg_track_reset`, `mpg_track_need_detector`, `mpg_track_detections`, `mpg_track_landmarks` | Run the tracker |

`mpg_track_landmarks()` drops the track when the presence score is below `min_presence`, or a landmark isn't finite. If the detector doesn't find a face, the tracker keeps its region. The landmarks aren't smoothed.

`mpg_track_default_opts()` fills `mpg_track_opts_t`. The app sets its own values from `dpv_config.h`.

| Option | Default | Meaning |
|---|---|---|
| `min_presence` | 0.5 | The lowest presence score that keeps the track |
| `min_det_score` | 0.5 | The lowest detection score that counts |
| `det_refresh_ms` | 1000 | While tracking, runs the detector this often. 0 turns it off. |
| `det_every_frame` | 0 | 1 runs the detector on every frame, and uses the tracked region only when the detector misses |
| `assoc_iou` | 0 | A detection that overlaps the tracked region by more than this doesn't replace it. With 0, every detection replaces the region. |
| `track_only` | 0 | 1 turns on tracker-only mode. It overrides `det_every_frame` and `det_refresh_ms`. |
| `roi_mode` | 0 | 0 uses `mpg_roi_from_landmarks()`, and 1 uses `mpg_roi_from_landmarks_deq()` with `deq` |

In tracker-only mode, the detector runs only when there is no track, or on the frame after one of these events. The production image uses this mode with these defaults.

| Option | Default | The detector runs when |
|---|---|---|
| `conf_presence`, `conf_frames` | 0.9, 2 | The presence score is below 0.9 for 2 frames in a row |
| `jump_size` | 1.25 | The region's side changes by more than this factor between frames |
| `jump_pos` | 0.25 | The region's center moves by more than this part of its side between frames |
| `drift_size` | 1.3 | The region's side differs by more than this factor from its side at the last detector run |
| `redetect_ms` | 3000 | This time passed since the last detector run. 0 turns it off. |

`mpg_tracker_t.n_redet` counts the detector runs by cause.

### Image sampler

`mpg_warp(img, roi, out_w, out_h, opts, out)` samples a rotated region into an RGB tensor of `out_h` x `out_w` x 3. Tensor pixel (u, v) reads the point center + R(rotation) ((u / out_w - 0.5) w, (v / out_h - 0.5) h).

| Function | Settings |
|---|---|
| `mpg_warp_detector_input()` | Whole image, black border, values from -1 to 1 |
| `mpg_warp_landmark_input_n()` | Face region, repeated border, values from 0 to 1, n x n |
| `mpg_warp_landmark_input()` | The same for n = 256 |

For int8 output, pass the model's scale as `q_scale`. With 0 or less, the output is float.

| Interpolation | Meaning |
|---|---|
| `MPG_INTERP_CV8U` | OpenCV's 8-bit `warpPerspective`, which MediaPipe uses. Use this one on the device. |
| `MPG_INTERP_CV` | The same coordinates, rounded to 1/32 pixel, with float weights |
| `MPG_INTERP_FLOAT` | Bilinear at the exact coordinate |

The int8 output is `round((v * alpha + beta) / q_scale) + q_zero_point`, rounded half away from zero as in TFLite. Every level of the detector's input is a tie, so a tool that prepares the same input must use this rule. `np.round` rounds half to even and gives different values.

`mpg_warp()` returns `MPG_ERR_ARG`, and writes nothing, when:

- The region or an option isn't finite.
- The center or size is over 1,000,000 px.
- The rotation is over 1000 radians.
- The output is larger than 4096 x 4096.

### Frame formats

The library reads `MPG_FMT_RGB888`, `MPG_FMT_GRAY8`, and `MPG_FMT_YUV420` frames. For YUV420, set the plane pointers like this:

| Layout | `u` | `v` | `uv_step` | `stride_uv` |
|---|---|---|---|---|
| Planar I420, which the vision board's camera uses | base + W H | `u` + W H / 4 | 1 | W / 2 |
| NV12 | uv | uv + 1 | 2 | W |
| NV21 | uv + 1 | uv | 2 | W |

- A color sample covers 2 x 2 pixels and sits at their center. The color matrix is BT.601, in full range or limited range. The SDK doesn't document which range the camera hardware writes.
- `yuv_fast` = 0 converts each source pixel to RGB and then interpolates. `yuv_fast` = 1 interpolates each plane and converts once per output pixel. On a PC it is about five times faster, and it moves the landmarks by at most 0.085 px.

### Brightness and color

`mpg_luma_mean(img, x0, y0, x1, y1, step)` and `mpg_chroma_mean(...)` average a box of the upright image, at every `step` pixels. They return NaN for an empty box. `mpg_chroma_mean()` also returns NaN for a gray frame. The color value of a pixel is |U - 128| + |V - 128|.

### Mount orientation

`orient_k` (0 to 3) says that the camera frame shows the scene turned by k x 90 degrees clockwise. The upright image is the frame turned back. For k = 1 or 3, its width and height are swapped. The sampler reads the camera frame directly, so the library never makes a rotated copy.

| Function | What it does |
|---|---|
| `mpg_image_virtual_size` | Gives the size of the upright image |
| `mpg_orient_to_physical`, `mpg_orient_to_virtual` | Convert pixel coordinates between the camera frame and the upright image |
| `mpg_lens_to_virtual(phys, k, &virt)` | Gives the lens of the upright image. Pass it to `mpg_measure()`. |

### Geometry and lens

| Function | What it does |
|---|---|
| `mpg_face_geometry(lm, w, h, matrix)` | Gives MediaPipe's 4 x 4 face matrix, with a vertical field of view of 63 degrees |
| `mpg_procrustes`, `mpg_svd3` | The steps of that calculation |
| `mpg_lens_finish` | Completes an `mpg_lens_t` after you fill it. Call it before you use the lens. |
| `mpg_lens_from_fov` | Makes a lens from its diagonal field of view |
| `mpg_lens_scaled` | Scales a lens to another image size |
| `mpg_lens_pixel_to_ray` | Gives the unit ray of a pixel |
| `mpg_ray_rotation(ray, Rn)` | Gives the rotation, without roll, that turns the ray to (0, 0, 1) |
| `mpg_ray_to_cam(g_ray, ray, g_cam)` | Turns the gaze model's result into the camera frame |

A lens is `MPG_LENS_PINHOLE`, with `k1` to `k3`, or `MPG_LENS_KB` (fisheye), with `k1` to `k4`.

### Measurements

`mpg_measure(lm, w, h, matrix, lens, opts, &m)` fills an `mpg_measure_t`. The `flags` field says which values are valid. Other floats are NaN.

| Field | Meaning |
|---|---|
| `ray` | The unit ray from the camera to the midpoint of the outer eye corners |
| `head_R` | The head rotation in the camera frame. It comes from the face matrix, or from the mesh fit when there is no matrix. The flag `MPG_M_HEAD_R_FIT` marks the second case. |
| `lid`, `ear` | The eye aspect ratio (EAR), right and left |
| `r_drowsy` | The mean EAR |
| `eye_ok`, `vis`, `reasons`, `eye_w_px`, `lid_sep` | Whether each eye is readable, and the values behind it |
| `resid`, `R_fit` | The error of the rigid mesh fit, in IOD units, and its head rotation |
| `head_pitch_deg` | The pitch of the face matrix |
| `head_ypr_deg` | The head's yaw, pitch, and roll against the line from the camera to the face, for the aim score. Positive is toward the right of the image, up, and clockwise. |
| `face_box`, `lm_box` | The box of the first 468 landmarks in pixels, and of all 478 as shares of the image |
| `eye_px`, `iod_px` | The midpoint and the distance of the outer eye corners, in pixels |
| `tokens` | The gaze graphs' input, 98 x 4 values |
| `mar` | The gap between the inner lips divided by the mouth width, measured in 3D |
| `mouth_w` | The mouth width divided by the distance between the outer eye corners. FRAME doesn't carry it. |

`mpg_measure_default_opts()` sets these options. Pass `NULL` as `opts` to use the defaults.

| Option | Default | Meaning |
|---|---|---|
| `eye_min_px` | 10 | The narrowest readable eye, in pixels |
| `lid_cross_tol` | 0.05 | How far the lids of a readable eye can cross |
| `compute_resid` | 1 | 0 skips the mesh fit when a face matrix exists. The fit is the slowest measurement. |
| `fit_relief` | 1 | Scales the depth of the mesh in the fit. The production image uses 0.9. |

`mpg_measure_eyes()` repeats only the eye measurements on another set of landmarks. The production image uses it to combine the face mesh's lids with the eye model's lids.

You can also call the parts of `mpg_measure()`: `mpg_ear`, `mpg_gaze_tokens`, `mpg_matrix_head`, `mpg_head_pitch_deg`, `mpg_euler`, `mpg_mesh_fit`, and `mpg_mesh_fit_relief`.

## Memory

| Item | Size |
|---|---|
| Code and tables on the Cortex-M55 | 40,418 B, of which the tables are 8,810 B |
| Largest stack frames | `mpg_mesh_fit_relief` 5,224 B, `mpg_warp` 1,976 B, `mpg_face_geometry` 1,328 B |
| `mpg_measure_t` | About 1.8 KB, in the caller's memory |

The library has no `.data` or `.bss` section.

## Run the tests

The tests build the host library and call it from Python:

```
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_mpgraph_*.py
```

To test the double-precision build, set `MPG_LIB=dp`. To test the Helium code, set `MPG_LIB=mve`.
