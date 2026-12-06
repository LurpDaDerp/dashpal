# Gaze evaluation protocol (A0)

This file fixes how every DashPal gaze number is produced: which subjects are sealed, which are validation, what the ground
truth is per dataset, how a dataset image becomes a device frame, which frames count as valid, how error is computed, which
model arms exist, how one is selected and shipped, and how mounts are reported. It was committed before any model fitting of
run-through 2; that commit is the seal. Any later change is a new version, with its reason in the commit message, and must not
follow from a sealed score.

Machine-readable copy: `tools/gaze_eval/protocol.json` (subjects, seeds, device rules, SHA-256 of `splits.json`).
Check: `tests/test_gaze_eval_protocol.py` (JSON and `splits.json` agree, validation inside training, sealed and training
disjoint, the validity constants still match the firmware, result files hold no sealed subject).

Seed for everything in this protocol: **20261205**.

## 1. Sealed subjects (copied verbatim from gaze-deploy)

Source: `/home/lurpd/DevelopmentWSL2/gaze-deploy/data/splits.json`, version 1,
SHA-256 `aed23edf67fb2c05aca0e1c156b539fa887abc0ad4f6d62c4757d5df061714ef`.

| Set | Sealed (never trained on, never used for a choice) | Training pool (splits.json list) |
|---|---|---|
| LBW | 01 03 06 11 12 15 17 19 20 28 (10) | tune, 18 drivers |
| MPIIFaceGaze | p01 p04 p06 p11 p14 (5) | open, 10 |
| SJTUgaze | p01 p10 p11 p12 p16 (5); excluded: p14, and p16 camera GP2 | open, 10 |
| MobilePoG | s14 s20 s22 s30 s31 (5) | open, 27 |
| RGBDGaze | p36 p37 p38 p39 p40 p41 p42 p43 p44 p45 (10) | open, 35 |
| Gaze4HRI | subj_0045 ... subj_0055 (11) | open, 44 |
| IVGaze | 0100 ... 0124 (25) | open, 100 (report only, not trained on: section 3) |
| Columbia | none: development only | train 48 + tune 8 |

Columbia's 48 train identities are the shipped model's own training data and are never scored. "MPIIGaze" in the brief means
these MPIIFaceGaze images.

## 2. Validation subjects

Drawn from the training pool of each set; models are selected on these only.

Rule (code: `tools/gaze_eval/__init__.py`, `select_validation`): n = max(2, floor(0.2 * n_pool + 0.5)); the candidate ids are
sorted, then `numpy.random.default_rng([20261205, zlib.crc32(set_name)]).choice(ids, n, replace=False)`, sorted. Drawn with
numpy 2.5.5. The stored lists are authoritative. The share 0.2 is a design choice: ADDENDUM_2 asks for LBW 4 of 18 and
MPIIFaceGaze 2 of 10, which are both about 20 %, and every other set gets the same share. Columbia draws from tune only,
because its train identities are never scored.

| Set | n / pool | Validation subjects |
|---|---|---|
| LBW | 4 / 18 | 10 16 24 26 |
| MPIIFaceGaze | 2 / 10 | p10 p13 |
| SJTUgaze | 2 / 10 | p05 p13 |
| MobilePoG | 5 / 27 | s01 s02 s04 s11 s15 |
| RGBDGaze | 7 / 35 | p19 p20 p23 p25 p3 p32 p9 |
| Gaze4HRI | 9 / 44 | subj_0002 subj_0013 subj_0014 subj_0021 subj_0024 subj_0026 subj_0030 subj_0035 subj_0038 |
| IVGaze | 20 / 100 | 0011 0015 0020 0022 0025 0043 0045 0059 0060 0062 0066 0068 0069 0070 0076 0085 0087 0088 0094 0098 |
| Columbia | 2 / 8 (tune) | 0011 0012 |

"train_fit" = training pool minus validation. Fitting uses train_fit only; a final refit on the whole training pool is
allowed once the choice is made (no further choice may follow from it).

## 3. Ground truth per dataset

All vectors are unit vectors in the OpenCV camera frame (+x image right, +y down, +z forward), pointing from the eyes to the
target. Looking into the camera is −ray. Yaw = atan2(x, −z) (+ = image right), pitch = asin(−y) (+ = up). The main label is the
physical line of sight from the midpoint between the eyes to the target, from the dataset's own 3-D annotations where they
exist. The dataset's published convention is reported next to it, never instead of it.

| Set | 3-D target? | Main label | Published convention (reported alongside) | Intrinsics | Ray (camera → eye midpoint) for conversion and the all-frames constant |
|---|---|---|---|---|---|
| LBW | yes (raw `Gaze_Loc_3D` in the text files; not in the cache) | unit(Gaze_Loc_3D − mean of the valid 3-D eye locations), re-parsed from `Datasets/lbw/train/*/gaze_info/<f>_gaze.txt`; an eye with 3-D z ≤ 0.2 is invalid | the cache label: unit mean of the valid per-eye unit directions (`gaze_cam` in `lbw__g2rec.npz`); per-eye origin | one pinhole, refit on tune drivers only (3.2); no distortion | unit(3-D eye midpoint) |
| MPIIFaceGaze | yes (`x_target3d`) | unit(x_target3d − x_eye3d), eye-corner midpoint (= record `gaze_cam`) | face-centre origin, `x_gaze_fc` (2.5° apart on average) | `Camera.mat` per participant, with distortion | unit(x_eye3d) |
| SJTUgaze | no | unit(uL + uR) of the per-eye unit vectors | per-eye vectors | fitted per camera; crop K = full K − crop offset | unit(3-D eye midpoint) |
| MobilePoG | screen point only | unit(T − E), T = (−label_x, +label_y, 0) cm, E = PnP eye-corner midpoint (not truth) | screen point relative to the camera | one calibration per device; principal point = centre | unit(E). Raw images are not on disk: float landmarks only, no device-path number |
| RGBDGaze | screen point only | unit(T − E), T = (−x_cm, +y_cm, 0), E = PnP eye-corner midpoint (not truth); frames mirrored and flipped before detection | screen point | `intrinsic.json` focal, principal point = image centre | unit(E) |
| Gaze4HRI | yes (mocap) | unit(x_target_cam − x_eye_cam), mocap eye midpoint; ROS (x fwd, y left, z up) → OpenCV (−y, −z, x); NaN where the mocap gap > 40 ms | same | `camera_intrinsics.npy` per recording, distortion `x_dist` | unit(x_eye_cam) |
| IVGaze | yes (sticker targets) | GD `gaze_cam` = unit(target − eye), eye = nose + R_head·(0, −37.9, 43.0) mm (model-based eye) | `x_gaze_official`, origin = nose of the fitted 3-D face | **none** (224 px crops, crop position unknown) | **`x_ray_annot`** only. No landmark ray (no intrinsics); the nominal lens of `gz_extract.py` must not be used |
| Columbia | no | gaze_cam = Rn(ray)ᵀ angles_to_vec(H, V), direction only, relative to the camera → eye ray | (H, V) | approximate pinhole f = 4729 px at 1296×864, principal point = centre | landmark ray (33/263 midpoint) |

### 3.1 IVGaze

Labels stay **y-down as published**; they are never flipped. Settled from geometry and documentation, not from scores: the labels
share one frame with the dataset's own head pose; in y-down the dataset head pitch per zone (+14 to +20°) has the same sign as
MediaPipe's image head pitch (+19 to +25°); within the windshield grid labels move −6.5 to −6.9° per row going down (r −0.98).
The vertical target layout is internally inconsistent (mirror at −226 mm, wheel −122, handbrake −8, windshields +252/+261 in
y-down; no single sign makes every zone physical), so **IVGaze pitch is flagged unreliable**: yaw and 3-D error are reported,
the pitch cell is reported only. Evidence: `build_orch/research/harness.md` section 3 and G2 `outputs/impl/ivgaze/`. IVGaze is
not trained on.

### 3.2 LBW camera matrix (refit on tune drivers only)

Today's K (fx 930.7, fy 931.8, cx 399.0, cy 411.3) was fitted on all 28 drivers, sealed included. Procedure for the refit (no
free parameter): read every `gaze_info/<f>_gaze.txt` of the sessions `Subject<NN>_<k>_data` whose NN is one of the 18 tune
drivers (all labelled frames, not a stride); keep each eye whose `<Eye>_3D_Eye_Loc` has z > 0.2 and whose `<Eye>_2D_Eye_Loc` is
present; fit u = fx·X/Z + cx and v = fy·Y/Z + cy by ordinary least squares, one axis at a time (exactly
`gaze-2/eval/prepare_lbw.py` `fit_intrinsics`). Record fx, fy, cx, cy, the RMS reprojection error and the number of eyes, in the
harness output. The refit K replaces the all-driver K everywhere (landmark ray, device-path similarity).

## 4. Device-path simulation (fixed by dashpal-impl; copied exactly)

- Frame 640×480 I420, BT.601 full range.
- Device lens = the firmware default pinhole fx = fy = 665.71 px, principal point (320, 240) in mpgraph pixel convention (pixel i
  centre at i + 0.5), k1 = k2 = 0.
- The dataset image is first undistorted with its own distortion (if any), then mapped by ONE similarity (uniform scale
  s = 665.71 / f_dataset with f_dataset = mean(fx, fy), plus a translation that maps the dataset principal point onto the device
  principal point) so the device's own lens is the true camera and face size follows the row's real depth.
- If the face (1.5× the landmark box) would leave the 640×480 frame, apply the minimal extra translation that brings it in and
  send the shifted principal point with SET_LENS (record the shift).
- Uncovered areas padded with BORDER_REPLICATE; never stretch axes differently.
- Orientation locked k = 0, roll-correct off; tracker reset per still; each still fed 3 times (up to 8 if no face yet) at
  66.7 ms, last FRAME kept; gaze rate forced every frame; seed 20261205.
- Datasets without intrinsics (IVGaze crops): device face size from the annotated depth with outer-eye-corner distance 90 mm, and
  the device's g_ray converted with x_ray_annot.
- Focal sweep ±10 % and ±20 % reported as sensitivity only, never chosen from.

Clarifications that add no freedom: the landmark box for the face-in-frame check comes from the float-MediaPipe cache of the
same row; if that cache found no face, the box is a square of 3 × (665.71 · 90 mm / Z) px centred on the projected annotated eye
midpoint, and a set with neither gets no shift. For IVGaze, s = (665.71 · 90 / Z) / d, with Z the depth of the `x_ray_annot`
eye point in mm and d the float-cache outer-corner distance (landmarks 33, 263) in crop pixels (rows without a float face use
their subject's median s), and the crop centre is mapped onto (320, 240). Undistortion keeps the dataset K as the new camera
matrix.

## 5. Validity (frozen as in `firmware/we2/app/dashpal_vision/dpv_gaze.c`)

A frame has a valid gaze only if a face was tracked, the camera → face ray exists, and rules a-d hold (`dpv_gaze.h`,
`gaze_runner.c`):

- **a** (`dpv_gz_landmarks_ok`): "every used landmark finite, s >= 10 px, w_R >= 1 px, w_L >= 1 px": the 98 token landmarks
  (they include the four eye corners) finite; outer eye-corner distance |p33 − p263| ≥ 10.0 px (`DPV_GZ_S_MIN_PX`, virtual
  upright pixels); eye widths |p33 − p133| and |p263 − p362| ≥ 1.0 px (`DPV_GZ_W_MIN_PX`).
- **b** (`dpv_gz_inputs_in_range`): "all 392 values finite and |value| <= DPV_GZ_FEATURE_LIMIT" (8.0).
- **c** (`dpv_gz_rot6d`): all six graph-A outputs finite, |a1| ≥ 1e-6 and |a2 − (b1·a2) b1| ≥ 1e-6 (`DPV_GZ_VEC_MIN`).
- **d** (`dpv_gz_post`): e3 finite, |e3| ≥ 1e-6 and |R e| ≥ 1e-6.
- Also invalid: no face or landmarks, no ray (`MPG_M_RAY` unset) or a non-finite gaze_cam (`DPV_GZ_NO_RAY`), stage off, Invoke
  failure. With the rate forced to every frame, `DPV_GZ_SKIPPED` cannot occur.

Reported: the valid share (valid frames / labelled frames), the error over valid frames, and a second error over **all**
labelled frames, in which an invalid frame predicts the constant "looking at the camera": g = −r, with r the unit camera →
eye-midpoint ray from the dataset's annotation (LBW, MPIIFaceGaze, SJTUgaze, Gaze4HRI: unit(3-D eye midpoint); IVGaze:
`x_ray_annot`; MobilePoG, RGBDGaze: unit(PnP eye)). A set with no 3-D eye (Columbia) uses the float-cache landmark ray if that
cache found a face, else r = (0, 0, 1), g = (0, 0, −1).

## 6. Metric (A1) and audits (A3, A6)

- Per frame: the angle between the predicted and ground-truth unit vectors in the camera frame, atan2(|a × b|, a · b), degrees.
- Per set: **mean over subjects (headline)**, mean over frames, median, p90, and a 95 % bootstrap interval over subjects
  (10,000 resamples of subjects with replacement, seed 20261205, statistic = mean of subject means, percentile 2.5/97.5).
- Absolute error only. No offset or median removal, no per-subject calibration, no gain fit, no convention chosen afterwards. The
  product's online road-centre learning may be a separate line, never the headline.
- Signed yaw and pitch bias (prediction − truth, camera frame) of the gaze; of the head rotation against ground-truth head pose
  where a set has it (SJTUgaze `x_head_R_annot`, Gaze4HRI mocap, MPIIFaceGaze noisy PnP, IVGaze dataset fit, BIWI); and of the
  eye-in-head direction. LBW has no head truth: the head/eye split is not measurable there and the report says so.
- Stage swaps: the error with each stage replaced by its reference: device landmarks → float MediaPipe landmarks; model head
  rotation → ground-truth head (where present) or the float MediaPipe matrix; device ray → annotated ray. A headline is invalid if
  stage biases larger than 2° cancel each other; the report says so if that happens.
- Next to every LBW headline: pitch gain (OLS slope of predicted on true pitch), pitch correlation (Pearson r), and the score with
  the predicted pitch replaced by the training mean pitch. If that last score is about the headline, the model is not reading
  pitch and the report says so.
- Number labels: "host device-path", "host float", "estimate". Nothing here is "on device".

## 7. Model arms, selection rule (A3) and ship rule (A8)

Arms, each one model scored on every set (no per-dataset models), trained on pooled real rows of train_fit subjects (device and
float features mixed about 70/30, head-pose rotation noise about 3°, focal jitter):

- (a) the shipped two-stream model (control_s0) fine-tuned, 30-50 % synthetic views kept (GD `gen/eyeresp.py`); no firmware
  change;
- (b) a fully-connected model with the geometric head rotation as an input;
- (c) a fully-connected model predicting the eye-in-head direction e, output g = R e with R the device's own mesh-fit rotation;
- (d) hybrid: the best landmark arm plus two grey 36×60 eye patches from the device frame, patch dropout, about 1 M parameters,
  Ethos-U55 operators only;
- reference: the shipped model as is.

**Selection rule (verbatim, ADDENDUM_2 A3):** "Select on the validation mean, under this guard fixed in A0: SJTUgaze
leave-one-camera-out and leave-one-dataset-out must be no worse than the shipped model by more than 0.3 deg."
Operational definitions: validation mean = equal-weight mean of the host device-path subject-mean error on LBW validation and
MPIIFaceGaze validation. LOCO: for each SJTUgaze camera GP1-GP4, train without any SJTUgaze row of that camera and score that
camera's rows of the SJTUgaze training-pool subjects; aggregate = mean over the 4 folds. LODO: for each set in `splits.json`
`lodo_sets` (mpiifacegaze, mobilepog, sjtugaze, gaze4hri, rgbdgaze), train without that set and score its training-pool
subjects; aggregate = mean over the folds. Guard: arm aggregate ≤ shipped aggregate + 0.3°, separately for LOCO and LODO, with
the shipped model on the same path and rows. All arms are reported, not only the winner.

**Ship rule (verbatim, ADDENDUM_2 A8):** "ship the landmark-only model if its device-path validation error is at most 6.3 deg on
both LBW and MPIIFaceGaze validation and it passes the mount guard; otherwise ship the hybrid if it meets the same test;
otherwise ship the better of the two and report the miss." The decision uses validation subjects only. 6.3° is the orchestrator's
design choice: 0.2° of margin under the user's 6.5° target for validation-to-sealed generalisation.

## 8. Mount cells (A5)

- Camera direction seen from the head, **true degrees**: c = head_R_truthᵀ(−ray); yaw + towards the subject's left, pitch + above
  the head's forward axis. Head truth from Columbia nominal P, SJTUgaze `x_head_R_annot`, Gaze4HRI mocap, MPIIFaceGaze
  `x_head_R_annot` (noisy), IVGaze `x_head_R_annot`. Bin edges: yaw −30, −10, 10, 30; pitch −20, −10, 10, 20.
- LBW, RGBDGaze and MobilePoG have no head truth: one cell each, placed by the MediaPipe matrix and flagged "MediaPipe degrees",
  never merged into a true-degree bin.
- Second axis, gaze eccentricity: angle between the label gaze and the true head forward axis (without head truth: the label
  against the spherical median of the labels of the same unit); edges 10, 20, 30°.
- Face size per cell: device-scale outer-corner distance (665.71 · 90 mm / Z), nominal 45, 65, 90 px, edges 55 and 77.5 px.
- A cell covers only the p5-p95 range of its data.
- Classes: **meets** (upper 95 % t-interval bound on subject means ≤ 6.5 and valid share ≥ 0.9), **meets-uncertain** (mean ≤ 6.5,
  upper bound > 6.5), **misses** (mean > 6.5; a measured miss is never "unverified"), **unverified** (no ground truth in the
  cell), **cannot-monitor** (valid share < 0.9, whatever the error). 6.5 is the user's target; 0.9 is a design choice (below it the
  device misses too many frames to monitor; mounts-eval design 3).
- Intervals: t-intervals on subject means. A cell with fewer than 4 sealed subjects is "indicative".
- Extra lines: SJTUgaze GP4, MobilePoG low pitch, IVGaze by accessory (mask, sunglasses). Label-free checks: cross-camera
  consistency on ava256 and SJTUgaze four-camera instants; exact transforms (quarter turns, mirror, off-axis aim 10/20/25°) within
  0.3° of upright with the correct k locked in 99 % of sequences. 100-Driver: sign, separability and face-found share only.
- No pooled number without the worst cell, the worst-minus-best gap and the equal-weight cell mean beside it.

## 9. Sealed scorings: 2 allowed in total

1. the baseline (shipped model, host device path) once;
2. the final fast configuration (brief L3) once.

The model that was not chosen may be scored in the same run as a reference line; no decision may follow from it. Each scoring
appends one row here **before** its numbers are used.

| # | Date | Commit of the scored configuration | What was scored | Sets | Evidence file | By |
|---|---|---|---|---|---|---|
| 1 | 2026-12-05 | e960939 (front end); scoring code ca6db3f | C: shipped gaze graphs control_s0 (firmware gaze_A/gaze_B) on the association + refresh-fix front end, host lib `lib_assoc_rf_b49e5d4e1c41.so` (sha256 b49e5d4e1c41, same rows as `lib_c_e960939.so` sha256 184c236b0321), host device path; shipped model float path only for mobilepog, rgbdgaze, gaze4hri (no image adapter). Reference lines, host only, nothing decided from them: (a) shipped graphs on the old H_hyb front end (`lib_hhyb.so` sha256 3eff811ac911); (b) V9 ship fit (`ridge_v9_c.npz`) on C's features | lbw, mpiifacegaze, sjtugaze, ivgaze, mobilepog, rgbdgaze, gaze4hri | `tools/models/gaze/results/m1/sealed/sealed1_c.json` | dashpal-impl |
| 2 | 2026-12-06 | E1 = V9_R192 all-tune ridge (`W_ridge_v9r192.npz` 'all', sha256 a37dace8) + bins_gate ship fit (`chead_bins_gate.npz`, sha256 659a0707), gz 3 unit-mean rule, F4 front end (R192 + E64m), EAR source 2; host twin `build_we2app_f4e1/libdpv_host.so` sha256 a2d6b1a478cf (pinned copy), switches x lm 192, x gz 3, x gzr 1, x trk 1, x roi 0; scoring code b4b7ffe | Sealed scoring #2, a REPORT, not a choice (REPORTS M7.27; amendment 8, section 17): lines V9_R192, bins_gate and E1, host device-path (G5 host chain on the twin's cached fields; the twin's own C heads as a parity line); host float only for mobilepog, rgbdgaze, gaze4hri (no image adapter). Nothing is decided from any line | lbw, mpiifacegaze, sjtugaze, ivgaze, mobilepog, rgbdgaze, gaze4hri | `tools/models/gaze/results/rt3/sealed2/sealed2_e1.json` | dashpal-impl (sealed-scoring #2 agent) |

### 9a. Erratum to sealed scoring #1 (dashpal-impl, on dashpal-2c's direction; committed before the run resumes)

Sealed scoring #1 of configuration C stopped after LBW with an error in `devpath.plan_rows`: a row whose float landmarks are
finite but none of whose points can be placed in the device frame after undistortion gave an empty point set to
`geometry.face_box`. No sealed number was looked at to make this fix.
- Rule: such a row gets the treatment this protocol already gives a frame where the device finds no face: it is not rendered,
  it counts in "all frames" and not in "valid" (`skip`, `frame_ok` 0). Rows that the crashed run scored are not affected
  (none of them reached this case).
- The run is resumed, not rerun: the LBW figures written before the stop stand exactly as written (the resume checks that
  the figures recomputed from LBW's caches equal them, and records the result); the remaining sets are scored from the
  crashed one on, MPIIFaceGaze first, so the board subset (LBW and MPIIFaceGaze, section 14.2) can be drawn early.

## 10. Amendment 1 (orchestrator, after A1; committed before any model is fitted)

Reason: A1 showed that no landmark model reads pitch on LBW (ridge pitch gain 0.08; a constant pitch scores better). An LBW
figure under 6.5° can therefore be earned by a mount prior alone. The user asked for true error at every mount, so these rules
stop a prior from winning. Where this section and sections 6-7 disagree, this section wins.

**10.1 Ship-rule tie-break (amends A8).** Mount-generalisation error = the mean of the SJTUgaze LOCO aggregate and the LODO
aggregate (section 7 definitions), host device path. Within each tier of the A8 rule (first the landmark-only arms (a)-(c); if
none qualifies, the hybrid arm(s) (d)), among the candidates that meet the 6.3° validation test on both LBW and MPIIFaceGaze
and pass the guard, ship the one with the lowest mount-generalisation error, not the lowest LBW figure. The guard (no worse than
the shipped model by more than 0.3° on LOCO and on LODO separately) stays as the minimum.

**10.2 Pitch must be read.** For every candidate, report pitch gain (least-squares slope of predicted on true pitch) and the
Pearson correlation on every set with pitch variation: MPIIFaceGaze, SJTUgaze per camera, Gaze4HRI, RGBDGaze, MobilePoG; and on
the held-out camera folds of the LOCO test (pooled over the 4 folds, rows of the held-out camera only). A candidate whose pitch
gain on held-out cameras is below 0.5 is reported as "does not read pitch across mounts" next to its headline, whatever its LBW
score. Every LBW figure keeps the "pitch replaced by the training mean" line beside it. The 0.5 threshold is the orchestrator's
design choice (half the true pitch range reaches the output).

**10.3 Mount generalisation is optimised, not only guarded.** Every arm trains on all the multi-view real sets together:
SJTUgaze (all cameras), Columbia (all yaws, tune and train identities), Gaze4HRI, RGBDGaze, MobilePoG (float rows only),
MPIIFaceGaze and LBW, training-pool subjects only; validation subjects are held out as in section 2. LOCO is reported for every
arm (section 7 definition).

**10.4 Hybrid arm (d): normalised eye patches.** The patches are extracted with the standard gaze data normalisation:
- a virtual camera aimed at each eye centre at a fixed distance;
- head roll cancelled using the geometric head rotation;
- the patch warped from the device frame by the matching homography;
- the label rotated into the virtual camera.

The branch predicts gaze in the normalised frame, and the result is rotated back. The landmark features that feed arm (d) use
the same normalised frame. The fixed distance and the virtual focal length are set once, before training, from device-scale IOD
statistics, and recorded here. Arm (d) is first checked on float caches with patches cut at device scale, with the LOCO table,
before any device-path work on it.

**10.5 Face-size sweep (reported as sensitivity; nothing is chosen from it).** Landmark-only and patch models are evaluated on
float caches with images resampled so that the outer-corner IOD is 45, 60, 90 and 120 px, on validation subjects.

## 11. Amendment 2 (orchestrator; committed before any model is fitted). Replaces 10.1

Reason: the user's requirement is true error at every mount. A model that knows only LBW's camera position must not ship ahead
of one that reads pitch, even if both pass the number.

Terms:
- **qualifies:** device-path validation error ≤ 6.3° on both LBW and MPIIFaceGaze validation, AND the 0.3° guard on LOCO and on
  LODO (section 7);
- **reads pitch:** pooled pitch gain on held-out LOCO cameras ≥ 0.5 (10.2);
- **mount-generalisation error:** the mean of the LOCO and LODO aggregates (10.1).

The ship decision is taken in this order. The first step that selects an arm ends it:

1. **Landmark-only tier.** Among the landmark-only arms (a)-(c) that both qualify and read pitch, ship the one with the lowest
   mount-generalisation error.
2. **One pool.** Otherwise, among all arms (landmark-only and hybrid) that qualify, ship the one with the lowest
   mount-generalisation error. If it does not read pitch, the report says "does not read pitch across mounts" next to its
   headline.
3. **Miss, pitch read.** If no arm qualifies, ship the arm with the lowest validation mean among those that read pitch, and
   report the miss.
4. **Miss, no pitch.** If no arm qualifies and none reads pitch, ship the arm with the lowest validation mean, and report both
   misses.

Frame rate: the 12 fps test applies to whichever arm is chosen. If the chosen arm cannot run at 12 fps on the board, the
orchestrator is told before any fallback to the next arm is taken.

## 12. Amendment 3 (orchestrator, after M1; committed before any model is fitted)

**12.1 Selection by cross-validation.** In sections 10 and 11, "validation" now means cross-validation over all non-sealed
subjects, grouped by subject, with each fold's model trained without that fold's subjects:
- LBW: the 18 tune drivers in 6 folds;
- MPIIFaceGaze: the 10 open subjects, leave one out;
- the multi-view sets: by their own subject folds.

The 6.3° test, the guard and the tie-break read the cross-validated subject means. The fixed validation subjects of
section 2 stay as a reported line and decide nothing. The model that ships is then trained once on all non-sealed subjects
with the settings chosen. Sealed subjects stay untouched. Reason: 4 LBW drivers and 2 MPIIFaceGaze subjects give intervals of
about ±1.6°, which cannot carry a 6.3° threshold or separate arms 0.2° apart.

**12.2 Where selection runs.** M1 measured float against device-path differences of +0.03° (LBW) and −0.16° (MPIIFaceGaze)
at protocol scale.
- Arm selection (landmark arms and the hybrid) runs on the float caches with 12.1 cross-validation.
- Device-path caches are built only for a front end that has passed its board timing.
- The ship decision of section 11 is still read on the device path of the final front end.

**12.3 Crop-only sets (SJTUgaze, Columbia).** If full frames are on disk, these sets are rendered from them. Otherwise:
- LOCO, LODO and the tie-break are computed on the float path for these sets;
- the device-path figure is reported beside it, with the caveat that the 224 px crops are placed at protocol scale inside
  replicate padding (device IOD about 39 px for SJTUgaze and 27 px for Columbia; M1 front-end loss +4.11° and +1.42°).

**12.4 Face size.** The product spec puts the camera at 0.5-0.8 m, so protocol scale (LBW IOD about 90 px) is the near-mount
headline, and IOD 45-60 px is the far end.
- Every arm and the landmark student train with scale variation covering outer-corner IOD 40-120 px.
- For the final model, each headline carries two far-seat lines: device-path error and face-found share at IOD 45 and 60 px,
  on LBW and MPIIFaceGaze.

**12.5** Every final table carries, for every model, the LBW line with pitch replaced by the training mean. M1 reference:
the shipped model scores 6.70 that way against its 7.81 headline on LBW validation.

## 13. Amendment 4 (orchestrator; landmark student gates, committed before any student is trained)

The landmark student (L2: R192 or P192, distilled from the float FaceLandmarker v2 teacher) replaces the shipped 256 px
a16w8 graph only if it passes every gate below. The reference figures **R** are those of the shipped quantised graph (the
device front end of M1) against the float teacher, measured with the same code on the same images. A student is judged in
its own quantised form (int8 or a16w8, the graph that would be flashed) against the float teacher. All thresholds are design
choices unless a source is named; the angle equivalents use a 12 mm eyeball radius and a 30 mm eye width (estimate).

**13.1 Image sets.**
- Distillation: non-sealed images only, teacher outputs only; no gaze label enters distillation. Sealed subjects (section 1)
  never appear, as proven by a test against the stored seal lists.
- Gate set: the section 2 validation subjects of LBW, MPIIFaceGaze, SJTUgaze (full frames if on disk), Gaze4HRI and
  RGBDGaze. Their images are excluded from distillation. Rendered at protocol scale and at outer-corner IOD 45, 60 and 120 px,
  with the device front end (section 4) up to the landmark crop.

**13.2 Gates** (each read on the pooled gate set and on LBW and MPIIFaceGaze separately; every one must pass):
- G1 iris centre, as a share of eye width (per eye, distance to the teacher's iris centre): median ≤ R median + 0.005 and
  95th percentile ≤ R p95 + 0.015 (about 0.7° and 2.1°, estimate).
- G2 eyelid gap, as a share of eye width (upper to lower lid at the eye centre): median absolute difference ≤ R + 0.01.
- G3 eye openness: agreement with the teacher's open/closed call under the engine rule (EAR under half of the open level,
  docs/ENGINE.md) ≥ R agreement − 1 percentage point.
- G4 head rotation (measurement stage's rotation from the student landmarks against the teacher's): median ≤ 1.0° and
  p95 ≤ R p95 + 1.0°.
- G5 end to end: the gaze arm chosen under section 11, refitted on student-front-end caches with the section 12.1
  cross-validation, scores at most 0.2° worse than the same arm on the shipped front end, on LBW and on MPIIFaceGaze
  separately. If the arm is landmark-only, it must still meet section 11's pitch rule (held-out gain ≥ 0.5) on student
  landmarks.
- G6 tracking: on LBW video, the share of tracked frames where the student's landmark confidence drops the track is at
  most R + 1 percentage point; face-found share at IOD 45 and 60 px is at most 1 point below R.

**13.3 Decision.** Among R192 and P192, a student that passes all gates is a candidate. The candidates are ranked by the L2
rule (closest to the teacher whose board-measured time leaves the tracked frame at ≤75 ms, preferring ≤60 ms). If no student
passes, the orchestrator is told before any gate, set or threshold is changed; the shipped graph stays. Gates G1-G4 and G6
may be read on host float students during training for monitoring; only the quantised graph's figures decide.

## 14. Amendment 5 (orchestrator; the final scoring has an on-device part; committed before the final configuration exists)

The one remaining sealed scoring (section 9) is done in a single step with two parts and no decision between them:

**14.1 Headline (host).** The host device-path twin of the final fast configuration on all sealed rows of LBW and
MPIIFaceGaze (and the other sets as section 9 lists them), with intervals, as before.

**14.2 On-device confirmation.** The real board, with the final fast configuration's image and models, scores a subset of
the sealed rows through injected stills (`tools/hw/inject_face.py`: the still is rendered by the harness and sent over the
vision board's console; the board runs its own reset / orientation / lens / tracker procedure on it while the sensor runs).
- Subset, fixed now: 40 stills per sealed subject of LBW (10 subjects) and MPIIFaceGaze (5 subjects), 600 stills in all.
  Rows per subject are drawn with `numpy.random.default_rng([20261205, zlib.crc32(set_name), zlib.crc32(subject)])`
  `.choice(valid_rows, 40, replace=False)`, sorted, from the rows the harness scores for that subject; a subject with fewer
  than 40 rows uses all of them.
- Size reason: the console transfer measured 200 stills in about 28 minutes (2026-12-05, hex at 921600 Bd), so 600 stills
  take about 85 minutes. A faster loader may raise the count only if it is fixed before the final configuration exists.
- Input on both sides is the same grey still (U = V = 128); the twin is re-run on exactly those stills.
- Reported beside the headline: board mean, twin mean on the same stills, their difference (with a paired interval), and
  the per-frame board-to-twin angle (median, p95). The board figure confirms or qualifies the headline; it does not replace
  it, and nothing is chosen from it.

**14.3 Wording.** Until the per-stage comparison shows where the board and the twin part, reports call the host path a
twin, not bit-exact: on 200 injected MPIIFaceGaze validation stills the board and the twin differed by 1.98 deg mean per
frame (landmarks 2.03 px mean) while their errors against truth differed by 0.19 deg (9.01 against 8.82).

## 15. Amendment 6 (orchestrator; the final landmark arm is fitted and qualified on device-path features; committed before any device-path fit or cache build)

Section 14 holds amendment 5 in full, so amendment 6 is its own section.

**15.1 Why.** Selection on float features picked a model that fails on device landmarks: ridge V6 (lambda 1e-7 chosen by
float inner CV) scores 12.73 deg on the four cached LBW validation drivers on the device path against 7.83 deg on the
host-float features of the same frames (`tools/models/gaze/results/a3/v6_device.json`). The near-unregularised weights
(|W| about 20) fit the float landmark geometry and break on the device landmarks' small differences; at lambda 1e-1 the
device error is within 0.1-0.7 deg of float (`build_orch/scratch/arms/v6_lambda_device.py`). It was caught on the device
path before shipping; the fix is to fit on device features. The device-path figures are the ones that count.

**15.2 Fit.** The final landmark arm (V8) is the V7 recipe (V6 features and augmentation) fitted on device-path features mixed
with float features: in each set that has an image adapter (LBW, MPIIFaceGaze, SJTUgaze, Columbia), 70 % of that set's
weight comes from its device-path rows and 30 % from its float rows; the set weights stay as before (proportional to sqrt(n)).
Sets without an adapter (MobilePoG, Gaze4HRI, RGBDGaze) have no device path and stay float-only in the mix; every table says so.
The same augmentation as V7 is applied to both kinds of rows. Lambda is chosen by inner subject-grouped CV (3 groups) scored
on device-path rows only, grid 1e-8 .. 1 (decades) plus 0.

**15.3 Qualify.** Section 11's qualify test (<= 6.3 deg on LBW and MPIIFaceGaze) is read on device-path CV, as PROTOCOL always
defined it; LOCO (SJTUgaze cameras) and LODO guards are read on device-path rows where they exist. Float CV stays as a
reference column.

**15.4 Device-path training caches.** A fixed subsample of the non-sealed training pool of LBW, MPIIFaceGaze, SJTUgaze and
Columbia, built with the shipped front end (`tools/gaze_eval/devpath.py`, variant `shipped`) by `tools/gaze_eval/arms/devcache.py`:
- Rows: per subject, in the adapter's row order, every k-th row from a seeded offset:
  `offset = numpy.random.default_rng([20261205, zlib.crc32(set_name), zlib.crc32(subject)]).integers(k)`,
  rows `offset, offset + k, ...`.
- k = 5 for LBW, MPIIFaceGaze and SJTUgaze (at least about 300 rows per subject); k = 1 for Columbia (about 105 rows per
  subject, fewer than a few hundred even in full).
- Validation subjects already cached in full are subsampled from their caches with the same rule.
- Size: about 36,400 new frames at 0.52-0.56 CPU-s per frame (measured, `build_orch/scratch/arms/devpath_timing.log`), about
  5.4 CPU-hours; run with `nice -n 19` and at most 8 processes so the student's data loader is not starved.
- If a student later passes its gates, the same subsample is rebuilt for its landmarks and V8 is refitted; nothing else changes.

**15.5 Erratum (committed before any device-path fit).** The first cache build (started 06:19) used devpath's `shipped`
variant through the shared `build_we2app/libdpv_host.so`. That library was rebuilt at 06:36, in the middle of the run, so the
23 finished subjects have a mixed front end. They were moved aside to `build_models/gaze/devpath/pool_k_MIXED_DO_NOT_USE` and
are not used. The caches are rebuilt with the intended shipped front end, pinned:
- Library: `build_orch/scratch/firmware/front/lib_assoc_rf.so`, sha256
  `b49e5d4e1c413ad1c5a4e575c7070307bb92520eb6623d24deb5838df8ada2e1`, built from commit 8b19775 (refresh fix) with
  `HOSTCC="gcc -DDPV_TRACK_ASSOC_IOU=0.5f"`. It has the detector on every frame, association at IoU > 0.5, and the refresh fix
  (the full letterbox instead of the face window once a second in small-face mode).
- The library is copied into `build_models/gaze/devpath/pool_k/lib/`, and its sha256 is written into every cache's meta.
- Variant: `dict(devpath.SHIPPED, name="shipped_assoc_rf", lib=<pinned copy>)`; everything else is as in `shipped`.
- The 10 validation subjects are rebuilt in the same job at the 15.4 rows (this replaces the 15.4 bullet that subsampled them
  from older full caches), so every device-path row of V8 comes from one pinned front end.

## 16. Amendment 7 (orchestrator; V9: device-row noise from measured sources; committed before any V9 fit)

**16.1 Why.** V8 (amendment 6) does not ship. It fails both front-end tests on LBW: 9.30 against the shipped model's 7.14 on
the assoc_rf validation rows, and 9.08 against V7's 7.50 on the H_hyb rows. Over the 18 LBW drivers on the pool rows it loses
to the shipped model on 11 (`results/a3/v8_refs.json`, `lbw_consistency.json`). The cause is a spread of small, correlated
device landmark offsets (about 0.2-0.4 SD on many eye and brow tokens) pushed through V8's larger weights (lambda 1e-5,
|W| 5.0); it is not one broken landmark (`lbw_drivers.json`). The inner CV was checked and is grouped by subject, float and
device rows together (`tools/gaze_eval/arms/v8.py` fit(), group key set:subject; a held-out group drops both kinds; scored
on its real device rows), so it is unchanged.

**16.2 Fit (V9).** The amendment-6 recipe (rows, 70/30 mix, set weights, V7 augmentation, folds) plus noise on the DEVICE
training rows from two measured sources, added to the face-normalised landmark coordinates (the first two of the four
features per token) before the 392 features are rebuilt:
- (i) Board-minus-twin landmark residuals: the 200 injected stills of the board run (`build_hw/inject/dev_rg.jsonl`) against
  the host twin `lib_rg_v7_assoc_rf.so` on the same stills (`build_hw/inject/val200_rg.npz`), stills where both found a face;
  per still, the residual is face(board) minus face(twin) over the 98 tokens. A device training row gets one random residual
  with probability 0.5.
- (ii) Transplanted device-minus-float differences: for every paired frame (the same subject and row on both paths) of the
  amendment-6 caches, face(device) minus face(float). A device training row gets, with probability 0.5, the difference of a
  random paired frame of ANOTHER subject of the same set, drawn only from training subjects of the outer fold and from the
  same inner CV group as the row, so a held-out subject's differences never reach training (outer or inner).
- The two draws are independent. Probability 0.5 is a design choice: half of the device rows keep their measured landmarks.
- Lambda by the same subject-grouped inner CV (3 groups) on real, unaugmented device rows, grid 0 and 1e-8 .. 1. No clamp,
  no hand-set lambda.
- Seeds: rows and augmentation as V8 (`SEED` 20261205); noise draws `torch.Generator().manual_seed(20261207)` per fit.

**16.3 Tests (unchanged thresholds).** Both front-end tests on LBW and MPIIFaceGaze (V9 against the shipped model on the
assoc_rf validation rows; V9 against V7 on the H_hyb rows, within +0.1 deg). Section 11 is read on device figures. The guards
are device and float LOCO / LODO. Diagnostics as V8: lambda per fold, |W| of the ship fit, and the float-vs-device gap on the
validation drivers. V9 ships only if it passes all of them, and then the board gate (<= 0.3 deg). One V9; no V10.

## 17. Amendment 8 (sealed-scoring #2 agent for dashpal-impl; committed before sealed scoring #2 renders any sealed row)

**17.1 What is scored, and why it is a report.** Sealed scoring #2 is section 9's second scoring, of the configuration fixed
by dashpal-2c on 2026-12-06 (`build_orch/REPORTS.md` M7.27): E1 = the V9_R192 all-tune ridge (`build_models/gaze/rt3/
W_ridge_v9r192.npz`, key `all`, sha256 a37dace8…) and the bins_gate ship fit (`build_models/gaze/rt3/chead_bins_gate.npz`,
sha256 659a0707…), combined by the gz 3 rule (unit mean of the two heads' unit camera vectors; eye head invalid → the ridge
alone; ridge invalid → the frame invalid), on the F4 front end (R192 parts a / b / h + E64m), EAR source 2. The configuration
is fixed before this run; **no result of it may feed a fit, a threshold, a boundary or a choice.** V9_R192 and bins_gate are
E1's two parts and are reported beside it as reference lines; nothing is decided from them either.

**17.2 Device path.** Section 4 unchanged (stills, one similarity, tracker reset per still, 3-8 feeds, last FRAME kept; erratum
9a applies). The host twin is the F4 E1 library `build_we2app_f4e1/libdpv_host.so` (sha256 a2d6b1a4…), pinned as a hash-checked
copy under `build_models/gaze/devpath/sealed2_lib/`, LiteRT 2.3.0 (`.venv-models`), with the product's run-time switches applied
once per worker exactly as the board subset's twin gets them (`tools/hw/inject_face.py` `host_pre_plan` of `x lm 192`, `x gz 3`,
`x gzr 1`, `x trk 1`, `x roi 0`; the `cam` lines change only the sensor and have no host equivalent). Per still the cache keeps
the FRAME, the merged landmarks, the mesh's own landmarks before the merge, the eye-net ok flags, and the gaze stage re-run on
the frame's own inputs with head 1 (the ridge), 2 (the eye head) and 3 (E1).

**17.3 Headline per line.** G5's host chain on the cached device fields (`tools/gaze_eval/g5_devpath.py`: `v9_inputs` +
`v9_predict` with key `all`; `r192_features` + `chead_predict` on the ship fit; `g5_combo.combine`), as G5 computed these heads
from device-path landmarks. The twin's own C heads (the re-runs and the FRAME gaze, which is E1 under gz 3) are reported per
still against the host chain as a parity line; if they part, both are reported and the difference is stated, nothing is
re-chosen. Validity: the ridge (and so E1) needs the FRAME's valid-gaze flag and finite inputs; bins_gate needs finite features.
IVGaze (no intrinsics, section 3): each line's ray-frame output is taken to the camera with the annotated ray; E1 is combined in
the device camera frame first, as the device does, and then converted with the FRAME ray.

**17.4 Reported per set and line** (section 5 / 6 / 8 as in scoring #1): subjects, valid share, subject-mean error with the
bootstrap 95 % interval, all-frames error, pitch gain and r, the no-label calibrated (per-driver median removed) column, IVGaze
by accessory (scoring #1's folder-name rule), and the head/eye split where head labels exist, each line with the head rotation
it used (the ridge and E1: the FRAME matrix head; bins_gate: its rigid mesh fit at relief 0.9 on the mesh's landmarks).

**17.5 Float-only sets** (MobilePoG, RGBDGaze, Gaze4HRI; no image adapter; "host float"): G5's float chain
(`g5_engine._frame_inputs`) on the record's float MediaPipe landmarks: V9_R192 on the 98 float tokens with the record's
face-matrix head; bins_gate on the rt3 features of the float landmarks in both slots (eye-net slot and mesh slot); ray from the
float outer-corner midpoint with the record's K (nominal where missing); E1 combined from these. The all-frames constant uses
scoring #1's landmark ray.

**17.6 Board part (section 14.2).** Subset rule unchanged (40 rows per sealed LBW and MPIIFaceGaze subject, the same seeds),
drawn from the rows where the E1 twin's FRAME has a valid gaze; stills grey (U = V = 128) in the half-resolution console view,
twin run with the switches of 17.2. The board run itself is done by dashpal-impl.

**17.7 Sealed LBW sequences for a later engine replay.** devseq (F4 mode, sequence mode, as G5's tune runs: its default F4
library and switches) runs on every sealed LBW drive and stores the FRAME fields, the merged and the mesh landmarks. Its frame
index is built from the sealed rows of the reference record without running any engine (`tools/gaze_eval/sealed_e1.py lbwseq`,
written to `build_engine/sealed/`, never to `build_engine/streams/`). No engine replay is run on sealed data until dashpal-2c
has fixed the closure route; that replay is then a report under 17.1 as well.

**17.8 Dry run first.** The same code on validation subjects (LBW 10, MPIIFaceGaze p13, MobilePoG s01), checked against the
twin's C heads, against the pool_k_f4 caches of the same rows, and (board code) against the E1 twin's earlier 200 stills
(`build_hw/inject/val200_f4e1.npz`, bit for bit), before the row of section 9 is appended.
