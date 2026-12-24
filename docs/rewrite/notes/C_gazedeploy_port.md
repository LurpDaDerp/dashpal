# Task C: porting the gaze-deploy runtime and gaze model to C and the NPU

Scope: what the firmware must reproduce from `/home/lurpd/DevelopmentWSL2/gaze-deploy` (read-only) so that the new device gives the same alerts as `dms/system.py` `DriverMonitor.process_landmarks`. Every value below was read from the code or the files named; external facts carry a URL. Nothing in gaze-deploy was changed. Scratch files (Vela operator list download) are under `gaze-deploy/runs/scratch/dashpal_port/`.

## 1. Summary for the architect

The shipped gaze model is `runs/onnx/control_s0.onnx` (sha256 `28817bd37113a82fab6e28e8837e1980ab6a6aa1efd18ddffa7efe3b99940d48`, trained checkpoint `runs/train/control_s0/model.pt`). It is a plain two-stream transformer (class `TwoStreamGazeTransformer`, `gaze2/model.py`): 810,377 parameters, 44,289,801 multiply-adds per frame at batch 1 (counted from the ONNX graph's MatMul/Gemm shapes; matches the project's own figure of 44.3 M in `reports/STATUS.md`).

The model needs only the 478 MediaPipe landmarks (x and y; z is not used) and the image size. It does not need the 4 x 4 facial transformation matrix or the blendshapes. The runtime around it does use both when they exist: the matrix for head rotation, and two blendshapes (eyeBlinkLeft, eyeBlinkRight) for lid aperture and drowsiness. Both have working fallbacks in the code (a rigid canonical-mesh PnP fit for the head; eye aspect ratio, EAR, for the lids), but the tuned thresholds were chosen with matrix and blendshapes present.

The runtime is pure arithmetic on small buffers (no learned parts besides the gaze model): validity checks, lens conversion, a median outlier guard, runtime v2 (validity ladder, face-lost rule, roll-compensated deviation axes), a decaying-histogram calibrator for the attentive centre, a decision layer (elliptical per-direction boundary, 2 s / 3 s single-glance timers, 10 s in 30 s VATS), a drowsiness monitor (closure episodes, 1 / 3 / 6 s timers) and an alert state machine with 8 states. All timers run on timestamps, never frame counts.

Biggest porting risk: full static int8 quantisation of the gaze model (what the Ethos-U55 needs) was measured by gaze-deploy and loses a lot: median 1.64 deg, p99 6.53 deg, max 12.73 deg from fp32 (`runs/m3_compute/sensitivity.json`). The dynamic int8 variants that scored well (median 0.38-0.46 deg) quantise activations at run time on the CPU and cannot run on the U55. Vela also requires int8 inputs for activation-by-activation matrix multiplies (attention) and for GELU on the U55 (section 6). A mixed int16x8 / int8 build, or CPU execution of the sensitive parts, has to be built and scored before committing.

## 2. Per-frame inputs the runtime needs

Call shape: `process_landmarks(lm478, w, h, t, matrix=None, blend=None, speed_mps=nan)` (`dms/system.py`). `lm478 = None` means "no face found this frame"; `no_data(t)` means "nothing observed at all" (transparent to every timer).

| Input | Form | Used by | Required? |
|---|---|---|---|
| t | seconds, strictly increasing (the code raises an error otherwise) | every timer | yes |
| landmarks | 478 x 3 float, MediaPipe normalised form: x/W, y/H, z/W, in the coordinates of the full frame W x H even when the detector ran on a crop (`data/frontend.py` maps crop results back) | gaze model (x, y of 98 tokens + 4 corners), lens ray (33, 263), validity (eye contours, irises 468 / 473, nose bridge 168 / 6), EAR, face box (min/max over the first 468), mesh fit (200 rigid points) when no matrix | yes |
| w, h | pixel size of the frame the landmarks refer to | every pixel conversion; also picks the lens scaling | yes |
| matrix | MediaPipe facial transformation matrix, 4 x 4 | head rotation (`dms/head.py matrix_head`, mode `ray`); head pitch for the drowsiness look-down guard (guard is off by default) | optional (config `system.head_source = "auto"`: matrix if given, else rigid mesh fit) |
| blend | 52 MediaPipe blendshape scores | only index 9 (eyeBlinkLeft) and 10 (eyeBlinkRight) | optional (config `system.lid_source = "auto"`; drowsiness section chosen at the first face frame: `drowsy` with blendshapes, `drowsy_no_blend` without) |
| speed_mps | vehicle speed | decision-layer speed gate (`speed_activation_mps` 5.56 m/s) | no; NaN disables the gate (the device has no speed) |
| camera lens | `configs/lens_default.json` or a factory calibration | pixel to ray conversion | yes (a nominal default exists) |

Blendshape order confirmed in MediaPipe source: index 9 = eyeBlinkLeft, 10 = eyeBlinkRight; the blendshape model takes x, y of a fixed 146-landmark subset (https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc). gaze-deploy maps lid[0] (subject's right eye, landmark 33 side) = 1 - blend[10] and lid[1] (left eye) = 1 - blend[9]; drowsiness openness r = 1 - 0.5 (blend[9] + blend[10]).

The matrix is produced by MediaPipe's face geometry pipeline, not by a neural network: a weighted Procrustes fit of the canonical mesh to the first 468 landmarks, under a virtual perspective camera with vertical field of view 63 deg, near plane 1, far plane 10000, origin at the top-left corner (https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/tasks/cc/vision/face_geometry/face_geometry_from_landmarks_graph.cc). The Procrustes basis is 33 weighted landmarks (4, 6, 10, 33, 54, 67, 117, 119, 121, 127, 129, 132, 133, 136, 143, 147, 198, 205, 263, 284, 297, 346, 348, 350, 356, 358, 361, 362, 365, 372, 376, 420, 425) listed with their weights in https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/geometry_pipeline_metadata_landmarks.pbtxt. This pipeline uses the landmark z, unlike the rest of gaze-deploy. It is Apache-2.0 C++ and small, so it can be ported to C on the MCU without any extra model.

## 3. Gaze model: input construction, I/O, architecture

### 3.1 Token set (gaze2/landmarks.py)

98 tokens, in this exact order (the order is part of the trained model):

- tokens 0-15 RIGHT_EYE (subject's right): 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
- tokens 16-20 RIGHT_IRIS: 468, 469, 470, 471, 472
- tokens 21-30 RIGHT_BROW: 70, 63, 105, 66, 107, 55, 65, 52, 53, 46
- tokens 31-46 LEFT_EYE: 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466
- tokens 47-51 LEFT_IRIS: 473, 474, 475, 476, 477
- tokens 52-61 LEFT_BROW: 300, 293, 334, 296, 336, 285, 295, 282, 283, 276
- tokens 62-97 RIGID: 1, 4, 5, 6, 9, 10, 151, 152, 168, 197, 195, 2, 98, 327, 234, 454, 132, 361, 58, 288, 93, 323, 127, 356, 162, 389, 21, 251, 54, 284, 103, 332, 67, 297, 109, 338

dashpal's `MP_EYE98` holds the same landmark indices in a different order (right eye, left eye, right iris, left iris, right brow, left brow, rigid). It must not be reused as the token order.

### 3.2 Features (landmarks_to_features), per frame

1. Pixels: p_i = (x_i W, y_i H) for every landmark used (float64 in Python; float32 is fine for the port but keep the subtraction before the division).
2. Face frame: c = (p33 + p263) / 2, s = |p33 - p263| (outer-corner distance, IOD in pixels).
3. Features 0, 1 of every token k: (p_k - c) / s.
4. Features 2, 3: tokens 0-30 use c_R = (p33 + p133) / 2 and w_R = |p33 - p133|: (p_k - c_R) / w_R. Tokens 31-61 use c_L = (p263 + p362) / 2 and w_L = |p263 - p362|. Tokens 62-97 repeat features 0, 1.
5. Tensor: `features`, float32, shape [batch, 98, 4]. No clipping, no scaling, no z.

If s or w is zero the Python produces inf/NaN; `DriverMonitor.inputs` only rejects non-finite input landmarks, so the C port should treat s < 1e-6 or w < 1e-6 as "no face" (the frontend's own MIN_IOD_PX is 10 px).

### 3.3 Model I/O

- Input `features` [batch, 98, 4] float32 (ONNX opset 17, IR 8, producer pytorch 2.14.1; dynamic batch).
- Output `gaze` [batch, 3] float32: unit gaze vector in the ray frame (the frame in which the camera-to-face ray is +z; looking into the camera = (0, 0, -1)).
- Camera-frame gaze: g_cam = Rn(ray)^T g_ray, where ray is the unit ray through the pixel midpoint of landmarks 33 and 263, taken through the lens model (`dms/head.py face_ray` with the lens object; section 4.2), and Rn is the roll-free rotation taking ray to (0, 0, 1): with a = ray, v = (a_y, -a_x, 0), Rn = I + [v]x + [v]x^2 / (1 + a_z) (`gaze2/geometry.py ray_rotation`). Renormalise.
- Runner-up model `runs/onnx/combo_gen_s0.onnx` (ProductGazeModel with a 99th "pixel-scale" token and NaN-token handling; 812,169 parameters, 45,185,545 MACs). Not the default; its IsNaN/Where logic is not NPU-friendly. The 99th token is [log(iod_px / 50), log(|p33 - p133| / 15), log(|p263 - p362| / 15), 1].

### 3.4 Architecture (needed to re-export for TFLite/Vela)

d_model 128, depth 2 per stream, 4 heads (head dim 32), MLP 512, pre-norm encoder layers (`norm_first=True`), LayerNorm eps 1e-5, GELU exact (erf), dropout off in eval.

- Head stream: tokens = rigid tokens 62-97 then the corner tokens in the order 33, 133, 263, 362 (token indices 0, 8, 31, 39), features 0, 1 only: 40 tokens. Embedding Linear(2, 128) + learned token id; prepend a learned CLS: sequence 41. Two encoder layers, final LayerNorm on CLS, Linear(128, 6) -> rot6d.
- rot6d: b1 = normalize(a[0:3]); b2 = normalize(a[3:6] - (b1 . a[3:6]) b1); b3 = b1 x b2; R has columns b1, b2, b3. F.normalize uses max(norm, 1e-12).
- Eye stream: tokens 0-61, all 4 features. Sequence = [CLS, cond, 62 tokens] = 64, where cond = Linear(9, 128)(R flattened row-major) and tokens = Linear(4, 128)(x) + token id. Two encoder layers, final LayerNorm on CLS, Linear(128, 3) -> e = normalize(.).
- Output g = normalize(R e).
- Encoder layer: x = x + MHA(LN1(x)); x = x + Linear(512->128)(GELU(Linear(128->512)(LN2(x)))). Attention scale 1 / sqrt(32).
- Attention score shapes at batch 1: 4 x 41 x 41 (head) and 4 x 64 x 64 (eye).

ONNX op census (control_s0): MatMul 23, Gemm 7, LayerNormalization 10, Softmax 4, Erf 4, ReduceL2 4, Clip 4, Div 16, Sqrt 12, Transpose 32, plus shape plumbing (Shape, Gather, Unsqueeze, Concat, Reshape, Constant) from the dynamic batch. A static batch-1 re-export removes the plumbing.

### 3.5 Recommended NPU split

The middle of the graph (rot6d and the normalisations) uses division, square root and L2 normalisation, which are not on the U55 operator list (section 6), and the index gathers are not either. Cleanest plan: do the gathers in C (build the 40 x 2 and 62 x 4 token arrays directly), run two NPU graphs, and do the tiny vector maths on the CPU:

1. NPU graph A: [1, 40, 2] -> 6 values (head stream up to h_head).
2. CPU: rot6d -> R (9 values).
3. NPU graph B: [1, 62, 4] and R [1, 9] -> 3 values (eye stream up to e_head).
4. CPU: e = normalize, g = normalize(R e), then the lens step.

The model is trained so the eye stream gets R detached; feeding the CPU-made R into graph B is exact.

### 3.6 Quantisation results measured by gaze-deploy (fidelity to fp32 on 2000 rows, degrees)

From `runs/m3_compute/sensitivity.json` and `summary.json` (control_s0):

| Variant | median | p99 | max | NPU-compatible? |
|---|---|---|---|---|
| dynamic int8, all quantised (shipped option `control_s0_int8dyn.onnx`) | 0.46 | 1.89 | 3.50 | no (run-time activation scales) |
| dynamic int8, embeddings fp32 (`int8dynfe`) | 0.38 | 1.34 | 2.60 | no |
| static QDQ int8, per-channel, all quantised | 1.64 | 6.53 | 12.73 | int8 path |
| static QDQ, embeddings fp32 | 0.68 | 3.59 | 12.82 | needs CPU embeddings |
| static QDQ, embeddings + heads + final MatMul fp32 | 0.63 | 2.83 | 6.27 | needs CPU islands |
| static QDQ, + attention act-act MatMuls fp32 | 0.50 | 2.24 | 7.59 | needs CPU attention |

Static calibration: MinMax on 2000 open rows (1000 MPIIFaceGaze + 1000 Gaze4HRI). The deviation scorecard of the static all-int8 variant: mean MDD change +2.29 deg, worst +9.27 deg (mobilepog/above/down); dynamic int8: mean +0.24, worst +1.05 deg. int16x8 was not tried by gaze-deploy. The input embeddings are the most sensitive layer (they see the raw eye-local coordinates where iris detail lives), so the token input should stay int16 at least. Vela allows a 16-bit input to FULLY_CONNECTED with 8-bit weights, but requires int8 for BATCH_MATMUL (attention) and GELU on the U55 (section 6).

Acceptance test for any NPU build: the same 2000-row diff (`tools/m3_compute.py diff`) and the per-cell compare (`compare` stage) against `runs/scorecards_a2/control_s0.json`. The user's rule "eye-region landmark detail must not degrade" maps to: no worse than dynamic int8 (median 0.46, p99 1.89 deg) and no cell MDD worse by more than about 1 deg.

CPU fallback: 44.3 M MACs x 15 fps = 665 M MAC/s. Whether the Cortex-M55 sustains that in float32 or int16 was not measured (no target hardware).

## 4. Preprocessing and per-frame geometry (system.py `inputs()`)

### 4.1 Validity (dms/validity.py frame_features)

Per eye e (0 = right, landmarks 33 / 133 / 159 / 145 / iris 468; 1 = left, 263 / 362 / 386 / 374 / iris 473), in pixels:

- Visibility: u = unit(p263 - p33); s(q) = (q - p33) . u; sb = s((p168 + p6) / 2). Right eye hidden if sb < s(p468); left eye hidden if sb > s(p473). Folded if the sign of the lid-polygon area (shoelace over the 16 contour points in RIGHT_EYE / LEFT_EYE order, divided by iod^2) differs from EYE_SIGN = (-1, +1). Non-finite area = folded.
- eye_w_px = |outer - inner|.
- lid_sep = ((p_lower_mid - p_upper_mid) . n) / eye_w, with ax = unit(inner - outer) and n = (-ax_y, ax_x) for the right eye, (ax_y, -ax_x) for the left eye (upper mid 159 / 386, lower mid 145 / 374).
- readable = visible and eye_w_px >= `system.eye_min_px` (10.0) and lid_sep >= -`system.lid_cross_tol` (-0.05).
- EAR per eye (dms/eyes.py): right (33, 160, 158, 133, 153, 144), left (362, 385, 387, 263, 373, 380), EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|), 2-D pixels.
- resid (rigid mesh-fit residual): computed every frame but unused because `runtime.resid_max` = inf; the port may skip it when a matrix is given.

### 4.2 Lens (dms/lens.py)

Default `configs/lens_default.json`: model `kb` (Kannala-Brandt / OpenCV fisheye) with zero distortion = equidistant fisheye, 140 deg diagonal, 1280 x 720, fx = fy = 601.0346833563025, cx = 640, cy = 360. pixel_to_ray: x = (u - cx) / fx, y = (v - cy) / fy, r = hypot(x, y), theta = r for zero-term kb (Newton inversion of theta (1 + k1 theta^2 + ... + k4 theta^8) otherwise), ray = (sin theta x / r, sin theta y / r, cos theta). Same aspect ratio: scale fx, fy, cx, cy. Different aspect ratio (for example OV5647 4:3): refit from the diagonal FOV: f = 0.5 hypot(W, H) / theta_half with theta_half = 70 deg in radians, principal point at the centre. The default is a guess; the real OV5647 lens needs its own calibration file.

### 4.3 Head rotation (dms/head.py)

With a matrix (mode `ray`): F = diag(1, -1, -1); R_mp = F ortho(M[0:3, 0:3]) F (ortho = nearest rotation by SVD with det fix); t = (M[0][3], -M[1][3], -M[2][3]); ray_mp = t / |t|; R_cam = Rn(ray)^T Rn(ray_mp) R_mp. Head forward = R_cam (0, 0, -1). On BIWI this path read yaw gain 0.98-1.01 and pitch gain 0.88-1.05 (`runs/headgeom/eval_log_rows.txt`).

Without a matrix: rigid canonical-mesh perspective fit (`mesh_fit`, points "rigid", method "pnp"): MediaPipe canonical mesh (468 vertices, `cache/canonical_face_model.obj`) times (10, -10, -10) to mm; rigid subset = 200 vertices by fixed rules (drop y < -2.3 cm; drop points inside the ellipses ((x -/+ 3.155) / 2.0)^2 + ((y - 2.62) / 1.15)^2 < 1; drop points within 0.9 cm of any brow landmark; keep corners 33, 133, 263, 362). Every landmark pixel becomes a lens ray, rotated by Rn(face ray) into a unit-focal virtual camera; weighted scaled-orthographic start, then up to 30 Levenberg-Marquardt iterations (lambda 1e-3, x10 on reject, /10 on accept, stop at relative improvement < 1e-12 or lambda > 1e8); R_cam = Rn(face ray)^T R_fit. Needs at least 6 points. On BIWI: yaw gain 0.96-0.99, pitch gain 0.78-0.85, so pitch reads lower than with the matrix; thresholds were tuned with the matrix.

### 4.4 Per-frame values handed to the pipeline

- gaze g (camera frame, unit) from 3.3; None if not finite.
- ray (camera-to-face unit ray).
- head_R (3 x 3) or None.
- lid (2,) = [1 - blend[10], 1 - blend[9]] with blendshapes, else [EAR_right, EAR_left].
- eye_ok (2,) = readable.
- r_drowsy = 1 - 0.5 (blend[9] + blend[10]) with blendshapes, else mean(EAR) (None if not finite).
- head_pitch (only with a matrix; drowsiness guard off, so effectively unused).
- face_box = min/max of the first 468 landmark pixels; eye_px = midpoint of 33 and 263 (drawing only).

### 4.5 Gaze outlier guard (system.py MedianGuard)

Window `system.median_guard_s` = 0.15 s. Fed only on frames with a finite gaze and at least one readable eye; any other frame empties the buffer. Keep the samples with t_i >= t - 0.15 s (1e-9 tolerance); with fewer than 3 samples pass the newest through; otherwise the component-wise median of the unit vectors, renormalised. At 15 fps the window holds 3 frames.

## 5. State machines and constants

All values are the shipped `configs/dms_default.json`. The JSON overrides the Python dataclass defaults; several differ (runtime lost_motion_deg 5.0 in JSON vs 10.0 dataclass; head_thr_deg 20.0 vs inf; decision boundary "true", single_mirror_s 3.0 and vats true vs dataclass defaults). Port the JSON values.

### 5.1 Runtime v2 (dms/runtime_v2.py), with the centre from the calibrator (dms/centre.py)

Per frame: gap check, validity ladder, deviations, off-road test, centre feed, calibration flag, face-lost rule. `openness` is passed as None by system.py, so runtime v2's own closure timers (close_level, close_hyst, microsleep_s, sleep_s, blink_window_s) never run; drowsiness is entirely `dms/drowsy.py`.

Ladder level: no face -> "lost"; else eye e is open if eye_ok[e] and not (lid[e] / lid_level[e] < lid_closed_frac); n_open counted only if the gaze is finite; level = "both" (2), "one" (1), else "head" if head_R exists, else "lost". `detected is None` -> "none". gaze_ok = level "both", or "one" with one_eye_policy "gaze".

Centre feed (`_feed`), only when gaze_ok: at most one sample per sample_dt_s 0.2 s; after calibration only samples within threshold_deg (20) of the centre enter buf_g, the head buffers (forward vector and R) and the lid buffer; all buffers keep window_s 300 s. Every update_dt_s (1 s): head centre = Weiszfeld spherical median of the head-forward samples (tol 1e-7, at most 50 iterations, warm start); R_rest = chordal mean of the head rotations (SVD projection); with roll_comp: down = R_rest (0, 1, 0), phi_g = roll_of(Qc, down), phi_h = roll_of(Qh, down) where roll_of(Q, d) = atan2((Qd)_x, (Qd)_y) and Q(c) = Rn(-c); lid levels = lid_q (0.5) quantile per eye once lid_min_samples (5) exist. The gaze centre is replaced by the calibrator's centre (5.2), so runtime v2's own gaze median can be skipped in C (its buf_g is still needed only for the "spread" boundary, which is off).

Calibration flag: face seconds (sum of intervals between consecutive face frames) >= startup_s 30 s and buf_g non-empty -> event "calibrated". No inattention before this.

Deviation: d = Q(c) g, de-rolled by phi: (d_x, d_y) rotated by phi; yaw = atan2(d_x, -d_z), pitch = asin(-d_y), degrees. dev_yaw + = image right after de-rolling = the driver's left; pitch + = up. Same for the head with Qh, phi_h.

Runtime's own off-road run (used for face-lost continuation and the runtime state, not for alerts): channels g (total gaze deviation > threshold_deg 20, leave 18), h (head total > head_thr_deg 20, leave 18), d (head total at degraded level > degraded_thr_deg 20, leave 18); onset by linear interpolation of the crossing between frames.

Face-lost rule (face_lost_rule true, lost_motion_mode "extrap"): motion m = head total deviation (gaze total if no head) kept for lost_pre_s + 1 s. At the first lost frame t1 (if the last face frame is within lost_pre_s 1.0 s): slope by least squares over the last slope_win_s 0.25 s of face frames (at least the last two, and not if they span more than 0.5 s); m_L = m_last + max(0, slope) min(t1 - t_face, extrap_max_s 0.25) (extrap_to "first_lost"); rise = m_L - min(m over [t_L - 1 s, last face]). Hand-over-lens guard: the loss counts only if m_L >= lost_guard_deg 10. Then: continue an open off-road run (lost_continue true), or start one if rise >= lost_motion_deg 5. An attributed loss is off-road from t_L = (t_face + t1) / 2 until the face returns or lost_max_s 5 s. Otherwise "face_lost_start" after face_lost_s 2 s (or at t_L + 5 s after an attributed loss ends). Gap rule: no data for more than gap_reset_s 1 s ends open runs.

Unused in the product path: centre_gate_deg null (falls back to threshold_deg), duration_s 2.0 (runtime's own inattention timer; alerts come from the decision layer), lid_cue false, logistic weights, z_thr, z_hyst, resid_max inf.

### 5.2 Attentive-centre calibrator (dms/calibration.py, CHOSEN, section `calibration`)

Fed from runtime v2's `_feed` with every usable gaze (no gate: gate "none"), plus the head-forward vector and the face ray.

- Sampling: one sample per sample_dt_s 0.2 s, weight = elapsed time since the previous sample clamped to [0.2, max_sample_s 0.5] (sample_weight "elapsed"); face_s += that weight.
- Estimator "hist": exponentially forgetting 2-D histogram on the azimuthal-equidistant tangent plane around a reference direction r0 (first sample). Bins bin_deg 1 deg over +-half_range_deg 60 deg: 120 x 120 cells. Long memory tau_s 120 s, short memory tau_short_s 20 s, plus a fresh histogram during gap checks. Forgetting by a global scale factor (renormalise when below 1e-6). Mapping: d = Q(r0) g, theta = atan2(hypot(d_x, d_y), -d_z) in degrees, phi = atan2(d_y, d_x), (x, y) = theta (cos phi, sin phi); cell = floor((x + 60) / 1), floor((y + 60) / 1); samples outside are dropped from that histogram.
- Mode (every update_dt_s 1 s): separable Gaussian blur, sigma search_sigma_deg 4 bins, radius ceil(2.5 sigma) = 10 (21 taps), argmax, then the mass centroid of raw counts within refine_radius_deg 5 deg of the argmax, converted back to a direction.
- Re-centring: if the mode lies more than recentre_deg 15 deg from r0, every histogram is re-projected around the mode. Also if more than half of the recent short-memory mass (at least 5 samples' worth, 1 s) fell outside the window and the short decayed gaze mean is more than 15 deg from r0, re-centre on that mean.
- Calibrated when face_s >= startup_s 30 s and a centre exists.
- Shift detector "mount": short estimate more than shift_deg 6 deg from the centre with at least short_min_s 10 s of short mass, plus mount evidence (angle between short and long decayed face-ray means >= max(ray_min_deg 2.5, ray_frac 0.5 x angle between short and long decayed gaze means); head direction stands in without a ray) persisting mount_persist_s 5 s -> the long memory becomes the short one (event recalibrated_mount). Young memory: for young_s 120 face-seconds after (re)calibration, any shift persisting young_persist_s 20 s also replaces it (recalibrated_young). shift_persist_s 60 s applies only to shift modes "gaze" or "both" (not used).
- Gap check: after a face absence >= gap_min_s 10 s (once calibrated), collect gap_collect_s 20 s of fresh samples; if their mode is more than verify_deg 6 deg from the centre, replace (recalibrated_gap).
- Off: admission weights (w_lid, w_rest, w_still false), prior "none" (no centre before calibration), persistence (save_state / load_state exist; persist_weight 0.25, verify_s 20 s; not used by default).
- Calibrator events are not passed into DriverMonitor's output dict; the port can expose them over BLE if wanted.

Memory: three 120 x 120 float histograms = 3 x 57.6 KB as float32.

### 5.3 Decision layer (dms/decision.py, section `decision`)

- Boundary "true": per direction b = max(gain x true_deg, noise_z x noise_deg). gain = (0.692, 0.692, 0.412, 0.454) for (left, right, up, down); true_deg 30 each; noise_deg (2.326 yaw, 1.62 pitch); noise_z 3. Resulting gaze boundaries in model-output degrees: left 20.76, right 20.76, up 12.36, down 13.62. Head boundary head_deg 30 each (head degrees).
- Off-road test per channel: r = hypot(dy / b_yaw, dp / b_pitch) with b_yaw = b_left if dy > 0 else b_right, b_pitch = b_up if dp > 0 else b_down; off-road if r > 1, or > 1 - hyst_frac (0.9) while already off. Off-road = gaze channel OR head channel; at level "head" only the head channel.
- Zone (the channel with the larger r): lateral if |v| <= |u| tan(sector_deg 45), left if u > 0 else right; else up / down. Category with drive_side "symmetric": left, right, up -> mirror; down -> cabin. A face-lost frame attributed by runtime v2 is off-road with the last off-road zone (or the last direction, or "down").
- Single glance (single true): integral I += dt / limit, limit single_mirror_s 3.0 or single_cabin_s 2.0; alert at I >= 1. On-road blips shorter than tolerance_s 0.3 s keep the glance open.
- VATS (vats true): off-road time in the last vats_window_s 30 s (mirror glances included) reaching vats_limit_s 10 s; cleared once below the limit and on-road for vats_clear_onroad_s 1 s.
- Attention buffer: off (buffer false); constants buffer_max_s 2, buffer_drain 1, buffer_refill 1, buffer_refill_delay_s 0.1, buffer_mirror_latency_s 1, buffer_attentive_s 1.8.
- Half-interval accounting: an off-road stretch starts half-way between the last on-road and the first off-road frame and ends half-way to the first on-road frame. "none" frames are transparent; frames with a face but unknown state (not calibrated, unattributed loss) hold every timer; a data gap longer than gap_reset_s 1 s ends the glance. Speed gate (speed_activation_mps 5.556) only with a finite speed.
- Events: distraction_start / distraction_end with cause long_glance, vats or buffer.
- Spread tracker (spread_k 4, spread_floor_deg (0, 0), spread_min_n 25) is only used by boundary "spread"; not needed for the default.

Sources recorded in the config: single_cabin_s from NHTSA 2013 visual-manual guidelines and Klauer et al. 2006; single_mirror_s, vats_window_s, vats_limit_s, vats_clear_onroad_s from Euro NCAP Driver Engagement v1.2 (1.2.1, 1.2.2, 1.4.3); tolerance_s against EU 2023/2590 Annex I 3.3.2.4 (at least 50 ms); speed_activation_mps from EU 2023/2590 Annex I 3.1.1 (20 km/h). These are gaze-deploy's own citations (quotes in `runs/m3_decision/sources.json`); they were not re-checked here.

### 5.4 Drowsiness (dms/drowsy.py; section `drowsy` with blendshapes, `drowsy_no_blend` without)

| Key | drowsy (blink) | drowsy_no_blend (EAR) |
|---|---|---|
| source | blink | ear |
| q (open-level quantile) | 0.7 | 0.7 |
| window_s / sample_dt_s / min_samples | 120 / 0.2 / 10 | same |
| close_on / close_off (relative closure z) | 0.2 / 0.12 | 0.45 / 0.36 |
| perclos_z | 0.2 | 0.45 |
| gap_reset_s | 0.5 | 0.5 |
| microsleep_s / sleep_s / unresponsive_s | 1.0 / 3.0 / 6.0 | same |
| rate_window_s | 60 | 60 |
| perclos_windows_s | 60, 180 | same |
| min_usable_frac / max_frame_dt_s | 0.5 / 0.25 | same |
| guard_head_pitch_deg, long_close_on/off, min_drop, max_step_s | null (off) | null |
| eye_combine | mean | mean |

Logic: level = running 0.7 quantile (linear interpolation, as numpy) of r over the last 120 s, one sample per 0.2 s, NaN until 10 samples; z = 1 - r / level. Episode starts when z >= close_on (onset half-way from the previous usable frame if within 0.5 s), ends when z < close_off (end half-way to that frame). Shorter than microsleep_s -> "blink"; timers fire "microsleep" at 1 s, "sleep" at 3 s, "unresponsive" at 6 s of the open episode; a missed threshold is emitted late at episode end; a gap without eye data longer than 0.5 s ends the episode as "closure_reset". Blink rate per minute over 60 s (NaN until 30 s of stream). PERCLOS = share of usable time with z >= perclos_z per window, each frame weighted until the next (capped 0.25 s), NaN until half the window is covered.

Quality without blendshapes (EAR): 100-Driver held-out worst-cell Sleep vs Drive_Safe AUC 0.85 (blink 0.882); Gaze4HRI blink F1 at 30 fps 0.708 (blink 0.720), at 15 fps 0.702 (blink 0.718) (`runs/m2_drowsy/summary.txt`). So EAR is a usable fallback with a small loss, and it removes the need for the blendshape network.

Known false-alarm problem: 36.7 drowsiness warnings per hour on sealed LBW drives of presumably awake drivers, 12.3 per hour on tune drives (`reports/REPORT.md`). Option F4_long0.25 (long_close_on 0.25, long_close_off 0.15: the microsleep / sleep / unresponsive timers run on a deeper second episode) cut tune false closures to 4.1 per hour for 0.03 less sleep detection; it failed the pre-registered rule and is a user decision (`runs/m3_drowsyfix/choice.json`). Closed eyes vs looking down are poorly separated by landmarks (frame AUC 0.60-0.71 by day).

### 5.5 Alert state machine (dms/alerts.py, section `alerts`)

States by priority with urgency: unresponsive 3, sleep 3, microsleep 3, distracted 2, drowsy 2, face_lost 1, startup 0, ok 0.

- Closure stage from drowsiness events (microsleep < sleep < unresponsive) while an episode lasts; held min_state_s 1.0 s after it ends.
- distracted while any decision cause is active; unresponsive if the gaze has not been on-road (decision offroad False) within unresponsive_after_s 3.0 s of the distraction start (Euro NCAP 1.3.5 per the config).
- drowsy from PERCLOS: perclos_alert false (perclos_window_s 60, perclos_limit 0.15 unused).
- face_lost from runtime face_lost_start until face_lost_end (+1 s hold).
- startup while the runtime is not calibrated; any other active state wins over startup.
- Every state is held min_state_s 1.0 s after its cause ends.
- degraded flag (not a state): ladder level "head" for degraded_s 2.0 s.
- Output per frame: state, urgency, causes (all active states, highest first), degraded, enter/leave transition events.

### 5.6 Output dictionary (system.py `_output`)

t, face, level, degraded, gaze, gaze_raw, gaze_used, ray, calibrated, centre, dev_yaw, dev_pitch, dev_total, head_yaw, head_pitch, head_total, offroad (True / False / None), zone, category, glance_s, vats_s, eye_openness (1 - z), closed, blink_rate_per_min, perclos {60, 180}, alert, urgency, causes, events, face_box, eye_px. Events: runtime (calibrated, face_lost_start, face_lost_end), decision (distraction_start/end + cause), drowsy (blink, microsleep, sleep, unresponsive, closure_end, closure_reset), alert (enter/leave).

### 5.7 Self-check (dms/selfcheck.py; not wired into DriverMonitor)

Rules (section `selfcheck`): "cannot monitor" if face share < detect_min 0.5 after min_face_s 30 s; "head-dominant" if off-axis angle (centre vs face ray) > off_axis_max_deg 23.5, or median IOD < iod_min_px 74 px, or infrared scene with infrared_head_dominant true (infrared test: mean |R - G| + |G - B| on an 8-pixel grid < chroma_max 6.0, majority over samples with infrared_share_min 0.5, or the config value infrared_camera); else "full gaze". Accumulators: sample_dt_s 0.2, tau_s 300, keep_n 3000. The 74 px IOD floor is a hardware constraint: the camera resolution and lens must give at least 74 px between the outer eye corners at the driver's distance in the frame the landmarks are measured in, or the device reports the eyes as unreliable. The OV5647 at night will report infrared (near-monochrome) and therefore head-dominant under these rules.

## 6. NPU operator constraints that matter (Vela 5.2.0, Ethos-U55)

From https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela/-/raw/main/SUPPORTED_OPS.md (generated by Vela 5.2.0; the Vela version pinned by the Himax / Seeed SDK was not checked here):

- On the U55 list: FULLY_CONNECTED, BATCH_MATMUL, SOFTMAX, GELU, MEAN, RSQRT, SQUARED_DIFFERENCE, MUL, ADD, SUB, TRANSPOSE, RESHAPE, CONCATENATION, EXP, SLICE, STRIDED_SLICE, among others. Not on the U55 list: DIV, SQRT, GATHER, L2_NORMALIZATION (they stay on the CPU).
- FULLY_CONNECTED: weights must be 8-bit; 16-bit input is allowed (weight-sum constraint given for 16-bit IFM). Per-axis quantisation allowed for FULLY_CONNECTED (not for most other ops).
- BATCH_MATMUL (and FC with dynamic weights, i.e. attention Q K^T and A V): input precision must be int8.
- GELU: input and output must be int8 or uint8.
- SOFTMAX, RSQRT, MEAN: 32-bit feature maps not supported; RSQRT and MEAN accept int16.
- LayerNorm has no TFLite builtin; converters decompose it into MEAN, SQUARED_DIFFERENCE, RSQRT, MUL, ADD, all on the list.

Consequence: a pure int16x8 model will not run attention or GELU on the U55; those either run int8 on the NPU (the layers the sensitivity study flagged) or fall back to the M55. This has to be measured with the real toolchain before the frame budget is fixed.

## 7. Front end the tuning assumed (data/frontend.py, configuration H_hyb)

MediaPipe FaceLandmarker (stock `face_landmarker.task`, Apache-2.0) in VIDEO mode on the full frame every frame, num_faces 2, min_face_detection_confidence 0.5, min_face_presence_confidence 0.5, min_tracking_confidence 0.5, blendshapes and matrix on, no preprocessing. The code comment records that with num_faces 2 VIDEO mode re-runs the face detector every frame and returns landmarks identical to IMAGE mode on 99.9 % of cabin frames; with num_faces 1 it tracks and smooths, which shifted landmarks about 1.6 % of IOD and was not measured. So the port should not add landmark smoothing.

Only when the full-frame call finds no face: a tracked crop (square, side = 2.4 x the previous landmark box's long side, at least 64 px, at native resolution), then acquisition stages "tiles" (2 x 2 tiles, each (1 + 0.25) / 2 of the frame side, for frames whose long side > 400 px), "centre" (central 0.6 of the frame), "pad" (frame on a black canvas 1.6x and 2.0x, only for frames with long side <= 400 px). Largest face wins at acquisition; nearest to the crop centre while tracking. Validity flags: eye corners inside the frame, IOD >= 10 px, landmark box aspect within 0.5-2.0. Results are mapped back to full-frame normalised coordinates: x = (x0 + x_crop w_crop) / W, z scaled by w_crop / W. The matrix is MediaPipe's for the detector input (full frame on the VIDEO path, crop otherwise).

Night coverage depended on this fallback (100-Driver night Cam1-3 face coverage 0.589 -> 0.872, `data/frontend.py` comment).

## 8. What dashpal's existing C code can be reused (firmware/components/dms_core)

| File | Content | Reuse for the new pipeline |
|---|---|---|
| `mp_topology.h/.c` | RIGHT_EYE, LEFT_EYE, irises, brows, 36 RIGID indices: identical values to gaze-deploy | Reuse the index arrays. MP_EYE98 order differs from gaze-deploy's token order: add a new 98-entry table in gaze-deploy order. |
| `gaze_inputs.h/.c` | weak3d cloud, 7-feature context, validity, stats for the old gaze-direct net; EAR with the same 6-point indices (2-D, aspect-corrected, so equal to pixel EAR) | EAR code reusable; the network-input builder is for a different model and must be replaced by section 3.2. |
| `dms_geometry.h/.c` | Horn quaternion Procrustes with Jacobi eigen-solver (double), head angles, minimal rotation R e_z = ref (`dms_reference_rotation`, the transpose of gaze-deploy's Rn), angle helpers | Horn / Jacobi is a good base for MediaPipe's weighted Procrustes (matrix) and for `ortho`. Angle conventions differ: dashpal yaw = atan2(x, z); gaze-deploy uses gaze pointing away from the eyes with yaw = atan2(x, -z) and looking at the camera = (0, 0, -1). Check every sign. |
| `dms_math.h` | erf-GELU, LayerNorm, expf, f16/bf16 converters, dot products | Directly reusable for a CPU fallback of the gaze model and for parity tests. |
| `gazenet.h/.c`, `gazec.h/.c`, `gazenet_layout.h` | float32 two-stream transformer forward passes for the old DirectGazeNet / compact student (different dims, extra geometric head, subject statistics, gating) | Kernels (blocked attention, layer norm, GELU table, workspace planning) reusable as a CPU reference / fallback; not drop-in: dims (128 / 4 heads / 512), token sets, CLS/cond layout and rot6d differ. |
| `dms_core_*.c`, `dms_frontend.c`, `dms_config_gen.*` | the old engine (calibration, zones, distraction, drowsiness, alerts) | Replaced by section 5; the config-table generator pattern (dotted keys from a JSON) is worth keeping for the new constants. |

## 9. Porting checklist and parity plan

1. Gaze model: re-export `runs/train/control_s0/model.pt` with static batch 1 as two subgraphs (3.5); convert to TFLite; quantise (int16 input / FC, int8 attention and GELU as Vela forces, or CPU islands); compile with the SDK's Vela; score with the 2000-row diff and the scorecard compare (3.6) before accepting.
2. Features (3.2), lens (4.2), ray rotation and g_cam (3.3) in C; test against `GazeModel.features` and `predict_ray` on recorded landmark rows.
3. Head: port MediaPipe's geometry pipeline (2) for the matrix path, or the rigid PnP fit (4.3) if the matrix is skipped (lower pitch gain; thresholds were tuned with the matrix).
4. Lids / drowsiness: blendshape model on the NPU, or EAR with `drowsy_no_blend` (5.4).
5. Runtime: MedianGuard, runtime v2 + calibrator, decision layer, drowsiness, alerts, all on timestamps; keep double precision for the spherical geometry or check float32 against Python.
6. Parity: `dms/log.py` stores every runtime input per frame (no image, no landmarks), and `dms.log.replay(log, config)` re-runs a drive. Feed the same per-frame inputs to the C engine and compare events and states frame by frame (the old dashpal parity tests `tests/test_c_core_parity.py` show the pattern). gaze-deploy's own tests: `tests/test_system.py`.
7. Runtime state memory (float32 estimate): 3 histograms 173 KB; runtime buffers up to 1500 samples each (gaze 3, head 3 + 9, lids 2 floats, plus times) about 120 KB; drowsiness PERCLOS frame queues at 15 fps (2700 frames for 180 s, 4 values each) about 43 KB; under 0.4 MB in total.
8. Where to run it: the runtime needs most of the 478 landmarks (validity, face box, matrix / mesh fit), not just the gaze. Sending raw landmarks to the XIAO costs 478 x 3 x 4 B = 5.7 KB per frame, about 86 KB/s at 15 fps (688 kbit/s), close to the limit of a 921600-baud UART. Running the whole runtime next to the models on the Vision AI V2 and sending a compact result per frame (state, urgency, causes, events, deviations, level, openness: tens of bytes) avoids that.

## 10. Known limits carried over (reports/REPORT.md, dms/README.txt)

Vertical gaze gain is low (about 0.34-0.45), so small eyes-only up/down glances (below about 15-28 deg) are not detected. Glances that turn the face away from an oblique camera lose the face (handled by the face-lost rule). Side mounts cannot be monitored. Infrared: head works, the eye signal adds nothing over the head. Closed eyes vs looking down are poorly separated. Drowsiness false alarms on awake drivers are high (5.4). A long stare during the first 30-60 s can capture the calibration (recovers about 28-33 s after the stare ends, simulated). Licences: the gaze model is trained on synthetic views of Columbia faces (non-commercial); 100-Driver forbids commercial use including testing commercial systems; LBW has no licence grant (`docs/LICENCES.md`, `reports/REPORT.md`). No data from the product's own camera exists yet.
