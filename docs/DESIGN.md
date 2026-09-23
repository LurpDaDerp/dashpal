# Driver monitoring deployment stack — design specification

This repository is the real-world deployment of the promoted gaze pipeline
(`gaze-direct` log §38 checkpoint `s38v18tw_474`, 867,069 parameters).  It is NOT part
of the research project: nothing here changes the research repositories, their logs or
their papers.  The research pipeline ends at the camera-frame gaze vector; this stack
adds what a deployed in-cabin device needs on top of that vector and runs the whole
thing on a PC (the demo) and on a Seeed XIAO ESP32S3 Sense (the firmware).

```
camera frame ──> MediaPipe Face Landmarker (ONE pass, no mirror averaging)
             ──> 478 landmarks ──> weak3d cloud + camera context + validity + subject statistic
             ──> gaze-direct network (ONNX on the PC, portable C on the ESP32-S3)
             ──> camera-frame gaze vector + auxiliary head rotation
             ──> forward-gaze calibration (robust rolling mode, drift and re-calibration logic)
             ──> attention rules (off-road glances, long glances, accumulated eyes-off-road)
             ──> drowsiness rules (blinks, PERCLOS, microsleep, yawns, head nods)  [landmarks only]
             ──> alert arbitration ──> sound / LED / buzzer / serial log
```

The same rule engine exists twice: `dms/` (Python, the reference, used by the PC demo and
the evaluation tools) and `firmware/components/dms_core/` (portable C99, used by the
ESP32-S3 firmware and built on the host for parity tests).  Every threshold lives in ONE
place, `dms/config.py`; `tools/gen_config_header.py` generates the C header from it.  A
divergence between the two implementations is a bug caught by `tests/test_c_parity.py`
(the same recorded stream must yield the same events within tolerance).

## 1. Coordinate conventions (unchanged from the research repo)

* Camera / image frame: `+x` image right, `+y` image down, `+z` away from the camera.
* Stored gaze `s = diag(1, 1, -1) · p` with `p` the physical direction, so a driver looking
  toward the camera-side of the cabin (the road, in a driver-facing mount) has `s_z > 0`.
* Angles: `yaw = atan2(s_x, s_z)` (+ = image right), `pitch = atan2(-s_y, hypot(s_x, s_z))`
  (+ = up).  All rule thresholds are in degrees.
* Head rotation `R` (auxiliary head): face-forward direction in stored form is
  `diag(1,1,-1) R diag(1,1,-1) (0,0,1)`; head yaw / pitch from that direction with the same
  angle formulas.
* Driver-relative directions.  The camera faces the driver, so image-right is the driver's
  LEFT.  Zones in the config are written in driver terms (`left_deg`, `up_deg`):
  `left_deg = +dyaw` when `image_right_is_driver_left` (default true, an unmirrored
  capture) and `-dyaw` otherwise; `up_deg = dpitch`.  `driver_side = "left"` (LHD, default)
  or `"right"` (RHD) mirrors every zone's `left` range.
* Relative angles `(dyaw, dpitch)` are exact: rotate the gaze vector into the reference
  frame (the minimal rotation taking the reference vector to `+z`, Rodrigues) and read
  yaw / pitch there.  This keeps the rules mount-invariant (an A-pillar mount sees the
  driver 30° off the camera axis; the deviation from the reference is what matters).

## 2. Per-frame front end (`dms/mesh_roi.py`, `dms/landmarks.py`, `dms/gaze_inputs.py`, `dms/gaze_model.py`)

* **Module 1 (gaze-direct log §46, `front_end.extraction = "mesh_roi"`): the attention mesh on a
  landmark-derived ROI, mirror-averaged.**  The mesh (`models/face_landmarks_detector.tflite`) runs on a
  square ROI 1.5x the PREVIOUS frame's landmark bounding box, rotated so the outer-eye line is horizontal
  and resampled to 256 px, twice per frame — as captured and horizontally flipped, the flipped cloud
  un-mirrored through `models/mediapipe_mirror_permutation_478.npy` and averaged with the direct one.  The
  MediaPipe Face Landmarker (`models/face_landmarker.task`, sha256 `64184e22…`, `num_faces 1`) runs only to
  seed the first frame and re-acquisitions (0.3 % of frames on the LBW replay).  Measured against the old
  single task-graph pass on the same frames: **6.30° against 6.58°** on the 75-session replay, at 5.9 ms
  against 5.3 ms per 800 px frame on one CPU thread.  Both halves matter: a SINGLE ROI-mesh pass is worse
  than a single task-graph pass (+0.064°) — the framing only pays once its cheapness buys the mirror pair.
  `front_end.extraction = "task_graph"` restores the pre-§46 single pass.  Output either way: normalized
  `(478, 3)` landmarks, `face_present`, confidence, frame width / height, timestamp in seconds (monotonic;
  the release rate on the ESP32 is whatever the pipeline achieves — every rule is in seconds).
* **The ESP32 keeps the single int8 pass.**  On the MCU a mesh pass costs ~2.1 s against the detector's
  0.27 s (docs/review_optimization.md §9), so the mirror pair would add ~2 s to a ~5.5 s frame (+35 %) for a
  gain that has only been measured in float; the firmware therefore stays on detector + one int8 mesh until
  that gain is measured in int8 (`tools/mcu_pipeline_validate.py gaze --variant int8` with the ROI path).
* `weak3d_cloud`, `camera_context(focal_scale)`, `landmark_validity`, `row_statistics`,
  `eye_visibility` exactly as the demo repo's `geometry.py` (verified against the research
  loader by `tests/test_gaze_inputs.py`).  `focal_scale = fx / width`; default 0.75 for a
  generic webcam, 1.1614 for the LBW replay, a per-device constant on the ESP32 (OV2640,
  computed from its FOV).
* Subject statistic (the 7-wide context): the driver's running MEDIAN of
  `iris_y_in_aperture` (only column 1 is used by the linear pitch offset; the other three
  are passed but masked inside the graph).  Deployment rule: the training-population mean
  until 30 admitted frames, then the median over a bounded window.  Bounded memory on
  the MCU: a decaying 1-D histogram (`DecayingHistogram`) over `[-0.2, 0.2]` in 0.0025
  bins with an effective window of 120 s; reset on driver change.  The statistic is only
  updated on frames with the eyes open (aperture ratio ≥ 0.6 of the driver's open
  baseline) so blinks and closures do not move it.
* Gaze network: `models/gaze_direct.onnx` (inputs `cloud (B,478,3)`, `context (B,7)`,
  `validity (B,478)`; outputs `gaze (B,3)`, `rotation (B,3,3)`).  One pass, no mirror TTA on
  the PC as on the ESP32 (`tta` config flag, default off): measured on the 121,805 single-pass
  LBW frames, TTA changes the error by < 0.02° (6.704° without, 6.719° with on the protocol
  rows), while single-pass extraction itself costs +0.25° against mirror-averaged landmarks
  (6.45°).  The bounded statistic window equals the research's expanding median (6.699° vs
  6.704°).
* Per-frame gaze quality (`GazeQuality`): `face_present`, `in_frame_fraction` (share of
  the 478 landmarks inside the image), `eyes_open` (see §4), `eye_visibility` (the
  in-graph far-eye gate values), `head_speed_deg_s` (from consecutive head directions),
  `usable = face_present and in_frame_fraction ≥ 0.9 and eyes_open`.  When the gaze is
  not usable the attention rules hold their state (no accumulation, no reset) except the
  head-pose rules, which keep running.

## 3. Forward-gaze calibration (`dms/calibration.py`, `ForwardReference`)

Goal: the camera-frame direction the driver looks at when attending to the road ahead,
found label-free from the gaze stream, robust to long distractions, updated when the
camera or the driver changes, never chasing a distraction.

### 3.1 Admission of a frame into the calibration histograms
A frame enters with weight `w ∈ [0, 1]` when ALL of:
1. gaze usable (§2), eyes open, `in_frame_fraction ≥ 0.95`;
2. head rotation speed below `calib_max_head_speed_deg_s` (default 40 °/s) — saccades
   and head turns are excluded, dwell frames enter;
3. eyes neutral in the head: the eye-in-head cue of a road-attending driver has the iris
   near the centre of the aperture.  Per frame compute the mean iris offset in eye-local
   units (horizontal `iris_x_in_eye` = iris centre minus corner midpoint along the eye
   axis, in corner widths, left eye sign flipped so it is mirror-invariant; vertical
   `iris_y_in_aperture` as in the subject statistic).  The weight is flat inside a band
   around the driver's running median iris position and Gaussian in the excess:
   `w = exp(-½ ((|dx| − 0.03)₊ / 0.03)²) · exp(-½ ((|dy| − 0.02)₊ / 0.02)²)` with
   `dx = iris_x_in_eye − median_x`, `dy = iris_y_in_aperture − median_y` (the medians are
   decaying 120-s histograms fed by every open-eye frame at weight `max(w, 0.3)`, so a stare
   cannot lock them and a wrong start cannot starve them).  Frames with `w < 0.05` are not
   admitted.  Measured on the LBW drivers: road scanning has `|dy| < 0.006`, so the band
   admits it at weight 1; a 12° eye-down stare (`dy −0.055`) enters at 0.22 and is blocked by
   the replacement guards below (a plain Gaussian with σy 0.04 admitted it at 0.35 and let a
   90-s stare replace the reference — measured, hence the band).
4. head pose near the driver's resting head pose once known (§3.3): weight multiplied by
   `max(0.15, exp(-d_head² / (2 · 10²)))`.  The floor matters: with a hard gate a wrong early
   head mode (one LBW driver looked 40° left for the first 75 s) starved the admission of the
   real driving frames for the whole session.

### 3.2 Estimator
* `GazeHistogram2D`: yaw ∈ [−70, 70], pitch ∈ [−50, 50], 1° bins (140 × 100 float32 =
  56 KB on the PC; the MCU uses 2° bins = 14 KB), exponentially decayed: every frame
  multiplies all counts by `exp(-dt / τ)` lazily (a global scale factor, renormalised when
  it drifts below 1e-3 — no per-frame pass over the array).  Two histograms:
  `long` with `τ_long = 300 s` (the reference) and `short` with `τ_short = 45 s`
  (the shift detector).  Mass = the sum of admitted weights (decayed), i.e. effective
  admitted seconds × frame rate.
* Mode: the DENSEST ROAD-SIZED REGION — the argmax of the histogram blurred with a σ = 4°
  Gaussian — refined to the mass centroid of the raw counts within 5° of it (`robust_mode`
  in `calibration.py`).  A small-kernel argmax (σ 1.5 bins) was measured to hand the
  reference to any constant stare that out-peaks the road's ±5° scatter; the wide search
  compares neighbourhood masses instead, and the centroid keeps sub-degree precision (0.40°
  mean error on 25 sessions vs 0.56° for a two-stage coarse-then-fine argmax).  The
  reference is stored as a unit vector and follows the long mode at ≤ 0.1°/s
  (`max_reference_rate_deg_s`); if the long mode disagrees by more than 6° for 60 s the
  reference JUMPS to it (`RECALIBRATED`, detail "long mode moved") — the fix for a wrong
  bootstrap, which otherwise crawled for minutes.
* Concentration `c` = mass within 5° of the mode / total mass (road-attending driving gives
  c ≈ 0.5–0.8; a wandering distribution gives < 0.3).
* Confidence levels: `NONE` (mass < `calib_min_seconds_provisional` × fps_equiv),
  `PROVISIONAL` (≥ 15 s admitted mass and c ≥ 0.5), `CONFIRMED` (≥ 60 s and c ≥ 0.55 and
  the short mode within 3° of the long mode).

### 3.3 Head-pose mode
The same 2-D decayed histogram over the auxiliary head yaw / pitch (admission 1–3 only,
τ = 120 s: the resting head pose must adapt faster than the gaze reference so that a wrong
first minute is forgotten).  Its mode is the driver's resting head pose; it gates admission 4 and drives
the `HEAD_TURNED` / `HEAD_DOWN` rules, which work when the eyes are not readable
(sunglasses, closed eyes).

### 3.4 Drift and re-calibration
* Slow drift: the long histogram's decay (τ 300 s) follows posture drift automatically at
  a rate bounded by the admission rules.  Measured on the Look Both Ways streams
  (`tools/lbw_replay_eval.py`): report the reference error against the label-derived
  forward direction over time and the reference's own stability (mode of consecutive
  60-s windows).
* Persistent shift (camera bumped, seat moved, driver leaned for good): when the short
  mode differs from the reference by more than `recal_shift_deg` (6°) with short
  concentration ≥ 0.35 for longer than `recal_persist_s` (60 s), the reference is REPLACED
  by the short mode (the long histogram is reset to the short one), `RECALIBRATED` logged,
  confidence → `PROVISIONAL` until the 60-s rule is met again.  Three guards keep a
  distraction from doing this (all three were needed, measured on real sessions with an
  inserted 90-s stare): the short mass must be ≥ 60 % of the usable seconds in its window
  (`recal_min_admitted_fraction`: a stare is admitted at low weight, a moved camera admits
  everything), the persistence clock only runs while the recently admitted frames (10-s
  window) sit within 8° of the short mode (a finished stare stops the clock instead of
  firing after the driver is back on the road), and at least 18 s of admitted mass must
  have been collected AT the new location.
* Fast path (likely driver change or camera move): (a) face absent for more than
  `absent_stale_s` (60 s) — the reference is kept but marked `STALE`, the head-pose,
  neutral-eye and face-geometry baselines are reset (whoever sits down now); after the
  return, once the short histogram holds 15 s of concentrated mass, agreement within 6°
  re-validates the reference (20 s of mass → `PROVISIONAL`, "revalidated") and
  disagreement replaces it with the short mode (the admitted-fraction guard applies to the
  replacement only); (b) an abrupt persistent change of the face geometry — interocular
  distance in frame units changes by > 25 % or the eye midpoint moves by > 0.15 frame
  widths against their own 60-s medians and stays there > 10 s — `CAMERA_MOVED`, same
  re-validation; (c) after any face gap ≥ 5 s the first 20 s of open-eye frames are compared
  with the pre-gap medians of the lid aperture and the iris rest position (a jump > 0.04 /
  > 0.02 eye widths = a different driver) → `DRIVER_CHANGE`: the subject statistic and the
  drowsiness baselines are reset and the calibration restarts from the post-gap frames.
* Manual: `ForwardReference.reset()` (the demo's `C` key; a serial command on the ESP32).
* Nothing is written to persistent storage by default; an optional `persist` hook lets a
  device store the last confirmed reference and reuse it as a `STALE` prior at boot.

## 4. Landmark features for the rules (`dms/features.py`)
All eye quantities are computed on the weak3d cloud (already aspect-corrected and scaled
by the interocular distance), so they are camera-distance invariant.
* `ear_right`, `ear_left`: MediaPipe 6-point eye aspect ratio
  right (33, 160, 158, 133, 153, 144), left (362, 385, 387, 263, 373, 380):
  `(|p2−p6| + |p3−p5|) / (2 |p1−p4|)`.  `ear = mean` of the two visible eyes (an eye with
  visibility < 0.5 under the far-eye gate is dropped).
* `openness ∈ [0, 1]` = `(ear − ear_closed) / (ear_open − ear_closed)`, clipped, with
  `ear_open` the driver's running MEDIAN of `ear` over 120 s (decaying histogram; a 95th percentile is pulled up by far-eye hallucination during head turns)
  and `ear_closed = 0.35 · ear_open` until real closures are seen, then the 2nd percentile
  of `ear` during closures.  `eyes_open = openness ≥ 0.5`; "≥ 80 % closed" = `openness < 0.2`.
* `mar`: mouth aspect ratio `|13−14| / |78−308|` (inner lips over mouth width) — the yawn
  cue.  Talking gives fast oscillation with MAR mostly < 0.4; a yawn holds MAR > 0.6 for
  seconds.
* Head yaw / pitch / roll from the network's rotation; head direction speed in °/s.
* Face geometry: eye midpoint (frame units), interocular distance (frame widths),
  `in_frame_fraction`.
* Iris offsets `iris_x_in_eye`, `iris_y_in_aperture` (mirror-invariant means, §3.1).

## 5. Attention rules (`dms/attention.py`)
Inputs per frame: `t`, relative gaze `(left_deg, up_deg)` when usable, head deviation from
the head mode, calibration confidence.  Rules are disabled while confidence is `NONE`
(except head rules); with `PROVISIONAL` / `STALE` confidence only the far-off-road rules
(A1, thresholds widened by `provisional_margin_deg`, 5°) and the long-glance rule (A2, with
ROAD_WIDE counted as the road) run.

**Measured effective gains (all 75 LBW sessions, 121,805 frames, single pass).**  Against
the label-relative deviation, the deployed pipeline reads relative yaw at a gain of ≈ 0.74
(a true 18° glance reads 13.5°, a true 46° reads 31°) and relative pitch at ≈ 0.10 (a true
11° down reads 0.3°).  So vertical glances are detected from the HEAD (A6 `HEAD_DOWN`,
the auxiliary rotation reads real head pitch), not from the gaze, and the road ellipse is
effectively a yaw rule.  `rel_yaw_gain` / `rel_pitch_gain` (default 1.0) can rescale the
relative angles for a camera with a known gain; a gain-compensating arm (yaw × 1.35) is in
the sweep.

Zones (driver terms, LHD defaults, `config.zones`):

| zone | left_deg | up_deg | class |
|---|---|---|---|
| ROAD | ellipse semi-axes 15 (left) × 10 (up), centred on the reference | | on-road |
| ROAD_WIDE | ellipse 22 × 14 (the windshield, including lane checks) | | on-road for the accumulation rule only |
| REARVIEW_MIRROR | −45..−15 (driver's right) | +5..+25 | mirror |
| LEFT_MIRROR | +35..+75 | −15..+5 | mirror |
| RIGHT_MIRROR | −80..−40 | −15..+5 | mirror |
| CLUSTER | −20..+20 | −32..−12 | instrument |
| CENTER_STACK | −55..−15 | −40..−12 | secondary |
| LAP | −30..+30 | below −32 | far-off |
| PASSENGER | −95..−40 | −12..+15 | far-off |
| DRIVER_WINDOW | beyond +75 | −20..+20 | far-off |
| UP | any | above +25 | far-off |
| OTHER | everything else | | off-road |

Rules (all durations in seconds, all configurable):
* **A1 Off-road glance, far targets.**  Gaze in a far-off zone (LAP, PASSENGER,
  DRIVER_WINDOW, UP) or beyond the per-axis hard limits (`|left| > 60`, `up < −30`,
  `up > 30`) continuously for ≥ `far_glance_confirm_s` (0.4 s) → event
  `OFF_ROAD_GLANCE` (logged, counted; an audible alert only if it lasts
  ≥ `far_glance_alert_s` = 1.0 s).  Quick glances are what the phone-texting pattern is
  made of: ≥ `phone_pattern_count` (3) far-off glances toward LAP / CENTER_STACK within
  `phone_pattern_window_s` (30 s) → `PHONE_PATTERN` (audible).
* **A2 Long glance.**  Gaze outside ROAD for ≥ `long_glance_s` (3.0 s: the Euro NCAP
  long-distraction glance is 3–4 s and EU ADDW warns at 3.5 s; NHTSA's 2.0 s marks where the
  crash risk starts rising, and the measured 2.0-s alternative doubles the false alarms at
  equal recall, see §9) → `LONG_GLANCE`; in mirror / instrument zones (driving-task targets)
  the limit is `long_glance_mirror_s` (4.0 s).  A return to ROAD shorter than
  `glance_gap_tolerance_s` (0.3 s) does not end the glance (eyes passing through) but no alert
  fires during the return.  While it persists the alert escalates every `escalation_s` (2 s);
  at ≥ `stare_s` (6 s: no return to the road within 3 s of the warning = the Euro NCAP
  "unresponsive" case) the event becomes `PROLONGED_STARE`.  Before the reference is
  `CONFIRMED` (`PROVISIONAL` / `STALE`) the rule still runs, with the wider ROAD_WIDE ellipse
  as the road to absorb the reference error.
* **A3 Accumulated eyes-off-road (VATS).**  Sliding 30-s window: if the off-ROAD_WIDE time
  is ≥ `vats_offroad_s` (10 s) → `VATS_DISTRACTION` (Euro NCAP short-distraction
  criterion).  Mirror glances shorter than 1 s do not count.
* **A4 Attention buffer (AttenD).**  A buffer of `attend_buffer_s` (2.0 s): decreases at
  1 s/s while off-road (a mirror / cluster glance starts decreasing only 1 s after entering
  that zone), increases at 1 s/s after 0.1 s back on the road; `ATTENTION_BUFFER_EMPTY` when
  it hits 0 — displayed and logged, NOT voiced (it coincides with `LONG_GLANCE` / `VATS`).
  It is the continuous "how much attention is left" gauge.
* **A5 Gaze concentration (cognitive).**  Over a 60-s window: percent road centre (share
  of usable frames inside a 8° cone around the reference) ≥ 0.92 AND gaze standard
  deviation < 3° → `GAZE_CONCENTRATION` (informational, no sound).  `NO_MIRROR_CHECK`:
  no mirror-zone glance for `mirror_check_s` (300 s) while driving — informational.
* **A6 Head pose (eye-independent).**  Head direction deviating from the head mode by
  ≥ `head_turn_deg` (35°) for ≥ 2.0 s → `HEAD_TURNED`; head pitched down by
  ≥ `head_down_deg` (20°) for ≥ 2.0 s → `HEAD_DOWN`.  These run even when the gaze is
  unusable (closed eyes, sunglasses, iris hidden) and are the only attention rules active
  before calibration (relative to the head mode as soon as it has 15 s of mass).

## 6. Drowsiness rules (`dms/drowsiness.py`)
Measured on the Look Both Ways release (75 awake drivers' sessions, single-pass landmarks at
5 Hz, `tests/test_drowsiness.py`) and on synthetic 30-Hz streams (`tools/synth_streams.py`).
* **Closure read.**  `FrameFeatures.ear_near`: the 6-point EAR mean of both eyes while the
  head is near frontal, the NEAR eye alone once the far eye's projected corner width falls
  below 0.85 of the near eye's (`ear_near_ratio`).  Measured: during a shoulder check the
  mesh hallucinates the far eye's lids (EAR 0.75 at 54° of head yaw) and the two-eye mean
  swings by ±0.2, which read as closures.  `ear` (the plain mean) stays available.
* **Baselines.**  `ear_open` = the running MEDIAN of the closure read over 120 s
  (`ear_open_percentile` 50; the 95th percentile of the first draft was pulled to 0.49 by
  one 10-s head turn and then classified every normal frame of that driver as a closure),
  never below `ear_open_floor` 0.20 (eyes closed from the first frame stay closed), and
  never below the population prior 0.30 during the first 2 s (`ear_seed_s`) so the very
  first blink is caught.  Measured open EAR on the drivers: median 0.29–0.32, 95th
  percentile 0.33–0.36.  `ear_closed` = 0.35 × `ear_open` until 5 frames of closure have
  been observed, then the 2nd percentile of the closed-frame histogram (capped at 0.6 ×
  open).  `openness = clip((read − closed) / (open − closed), 0, 1)`; `eyes_open` =
  openness ≥ 0.5 (the gaze rules' usability flag); "≥ 80 % closed" = openness < 0.2.
* **Stream gaps.**  A closure, a yawn or a nod is timed only across consecutive frames: a
  gap longer than `max(stream_gap_s = 1 s, 3 × the typical frame period)` drops any running
  episode without an event (the release streams have gaps up to 9 s, which otherwise
  became "microsleeps"; the ESP32's low frame rate scales the limit through the typical
  period).  PERCLOS integrates with `dt` clipped to 0.5 s.
* **Blink detector**: closure starts when `openness < 0.3`, ends when `openness > 0.5`
  (hysteresis); its duration runs from the first closed frame to the first open one.
  60–500 ms → `BLINK`; longer closures are also counted into the blink statistics.
  `PROLONGED_CLOSURE` is emitted twice: at 0.5 s (value = duration) and again at 1.0 s
  (`detail "alert"`) — the arbiter voices only the second.  `MICROSLEEP` at 1.5 s (Euro NCAP
  microsleep 1–2 s; Seeing Machines Guardian 1.5 s), repeated every 2 s while the eyes stay
  closed (`detail "repeat"`); `SLEEP` once at 3 s (Euro NCAP sleep = continued closure ≥ 3 s);
  `EYES_CLOSED` once at 6 s (Euro NCAP unresponsive).
  Closures while the head is turned more than 45° from its resting pose are ignored
  (the eyes may be hidden), and a closure that stops being measurable (face lost, both
  eyes gated out) is dropped without a blink.
* **Blink statistics** over 60 s: rate per minute (reported after 10 s of tracking), mean
  duration, count of long blinks (> 400 ms).  `SLOW_BLINKS` (info): mean > 400 ms with
  ≥ 5 blinks, at most once per 60 s.  At 5 Hz most blinks are missed (the release streams
  give ~1–3 per minute against 10–20 real); nothing else depends on the rate.
* **PERCLOS** (P80): closed time / usable time over the last 60 s (unusable frames —
  no face, EAR not measurable, head turned — count in neither), valid after 30 s of usable
  time.  ≥ 0.15 → `DROWSY`; ≥ 0.30 → `SEVERE_DROWSY`.  Measured on the awake drivers:
  the per-session maximum is 0.02 at the median and never reaches 0.15 (see the sweep in
  the test output), so the alert margin is ≥ 6×.
* **Yawn**: `mar > 0.6` on every frame for ≥ 1.5 s (a single frame at or below 0.6 before
  confirmation restarts the timer — the talking guard) → `YAWN` (ends below 0.4 or when the
  mouth is no longer measurable; an episode longer than 12 s is a held-open mouth, not a
  yawn, and is dropped).  ≥ 3 yawns in 10 min → `FREQUENT_YAWNING` (at most once per
  60 s).  Measured: talking on the drivers gives MAR runs above 0.6 of 1–4 frames
  (≤ 0.8 s) and one run of 1.4 s; no session produced a yawn event.
* **Head nod**: head pitch ≥ 15° below its running 30-s median while a frame within the last
  1 s was within 5° of it (a fast drop), then back within 5° within 3 s → `HEAD_NOD`; a head
  that stays down is `HEAD_DOWN` (attention rules).  2 nods in 5 min are drowsiness evidence.
* **Drowsiness score** 0–100, clipped: `250 × PERCLOS` (0.15 → 37.5) + `20 × long-blink
  share` (with ≥ 5 blinks) + `12` per yawn and `40` per microsleep in the last 10 min +
  `15` per nod in the last 5 min.  ≥ 50 → `DROWSY`, ≥ 75 → `SEVERE_DROWSY` (either the
  score or PERCLOS decides the level); the level's event is emitted on entry and repeated
  every 30 s while it persists (`detail "repeat"`).

## 7. Monitor, state machine and alerts (`dms/monitor.py`, `dms/alerts.py`)
* Face-presence state: `NO_FACE` → `TRACKING` after the first detection; `NO_FACE` for
  > `driver_absent_s` (5 s) after tracking → `DRIVER_NOT_VISIBLE` (logged at 5 s, audible
  at 10 s, then repeated every 10 s: camera blocked or driver slumped).  A face-absent gap > 60 s marks the reference STALE
  (§3.4).
* Driver change: the fast re-validation (§3.4) + reset of the subject statistic, EAR
  baselines and the drowsiness windows.
* Alert arbitration: each rule emits `Event(type, t_start, t_end, severity, value)`;
  `AlertArbiter` keeps one active audible alert at a time by priority
  (`EYES_CLOSED` > `SLEEP` > `MICROSLEEP` > `SEVERE_DROWSY` > `PROLONGED_STARE` > `LONG_GLANCE` >
  `PHONE_PATTERN` > `VATS_DISTRACTION` > `OFF_ROAD_GLANCE` > `HEAD_DOWN` > `HEAD_TURNED` >
  `DROWSY` > `FREQUENT_YAWNING` > `PROLONGED_CLOSURE` > `DRIVER_NOT_VISIBLE` > informational),
  a per-type cooldown (`alert_cooldown_s` 4 s, drowsiness alerts 30 s) and immediate
  clearing when the condition ends (driver responded).
* Output per frame: `MonitorOutput(t, face_present, gaze_cam (3,), gaze_angles, rel_angles,
  zone, reference (vector, angles, confidence, seconds), head_angles, quality, attention
  buffer, perclos, blink stats, yawns, drowsiness score, events (new this frame), active
  alerts)`.  A JSONL event log is written by the apps.
* Everything is driven by the frame timestamp; nothing assumes a frame rate.

## 8. ESP32-S3 firmware (`firmware/xiao_esp32s3_sense/`)
ESP-IDF v5.5, managed components `espressif/esp32-camera` and `espressif/esp-tflite-micro`.
Pipeline per frame: OV2640 capture (RGB565, QVGA) → BlazeFace short-range detector
(`face_detector.tflite` from the task bundle, 128×128, anchors decoded + NMS in C) →
eye-aligned square ROI (scale 1.5, rotation from the eye keypoints; on later frames from
the previous landmarks 33/263 as MediaPipe does) → bilinear crop to 256×256 → attention
mesh (`face_landmarks_detector.tflite`, TFLite Micro) → landmarks projected back to the
frame → `dms_core` (C: weak3d, context, validity, statistic, gazenet, calibration, rules)
→ alerts on the user LED + a buzzer GPIO + JSON lines on USB-serial.  The gaze network is
a hand-written C99 forward pass (`gazenet.c`) reading a weight blob generated from the
checkpoint (`tools/gen_firmware_weights.py`, float16 storage, float32 arithmetic);
`tests/test_c_parity.py` proves it matches the ONNX graph on the parity fixture.
`firmware/README.md` gives the exact flashing commands (esptool merged binary) and the
measured / estimated frame rate; the drowsiness rules run on every mesh frame, the gaze
network on every frame it can afford, and all rules are time-based so a low frame rate
degrades resolution, not correctness.

## 9. Evaluation (`tools/`)
* `tools/lbw_replay_eval.py`: the 75 Look Both Ways sessions (28 drivers, 5 Hz, single-pass
  direct landmarks from the release) through the full monitor; reports (i) the
  single-pass gaze error, (ii) calibration: time to PROVISIONAL / CONFIRMED, reference
  error against the label mode, per-window stability, (iii) glance-event precision /
  recall against the label-derived events (true deviation from the true reference above
  the same thresholds), (iv) alerts per hour.
* `tools/drift_scenarios.py`: synthetic streams built from the replay (camera bump = a
  constant rotation applied mid-session; driver change = concatenated sessions of two
  drivers with a face-absent gap; slow drift = a ramp; 90-s stare at the lap) — assert the
  calibrator's response (re-calibration time, no chase of the stare).
* `tests/`: unit tests for every module; `tests/test_c_parity.py` for the C core.

**Measured (2026-09-12, `artifacts/lbw_replay_eval.json`, 75 sessions / 28 drivers / 7.55 h
of covered time at 5 Hz, single-pass landmarks, default config).**  Calibration reaches
`PROVISIONAL` after a median 20 s (p90 26 s) and `CONFIRMED` after 109 s (p90 140 s) of
covered time; 73 of 75 sessions confirm (the two others hold only 92 s / 129 s of frames).
The reference's error against the predicted-space oracle (the mean prediction over the
frames whose label lies within 5° of the label mode) is 0.51° mean / 0.38° median /
0.96° p90 at the end of the session, 1.3° after 120 s, 3.0° after 60 s; its wander after
confirmation is 1.1° (p90 1.8°); 5 `RECALIBRATED` events in 75 sessions (wrong bootstraps
corrected by the long-mode jump).  The model's own DC bias against the label mode is 2.9°
mean — invisible to the rules because reference and gaze live in the same predicted
space.  Long-glance episodes (≥ 2 s off the 15° × 10° road ellipse): precision 0.85,
recall 0.35 against the same rule on the labels (0.40 on the episodes visible in yaw; the
rest are pitch-only glances the network reads at gain 0.1), audible false alarms
2.5 per hour (2.7 % of audible events).  Synthetic scenarios (`tools/drift_scenarios.py`,
all pass): an 8° camera bump is followed within 76 s and a 15° bump replaced within 108 s;
a driver change after a 90-s gap re-validates / replaces from the new driver's frames;
three 90-s lap stares (eyes down, eyes + head down, head down with neutral eyes) move the
reference by ≤ 0.45°; a 0.02°/s drift is tracked within 2.6° (lag ≈ v × 130 s — real
posture drift is far slower, and a faster persistent change goes through the shift path).

**Knob sweep (`tools/lbw_replay_eval.py --sweep`, `artifacts/lbw_sweep.json`, 22 arms on
all 75 sessions).**  The calibration is insensitive to `tau_short` (30–90 s identical: no
in-session shift in LBW), to the iris σ (the band does the work) and to the head-speed gate
(20 °/s: 60-s error 2.2° but slower confirmation).  `tau_long` 600 s confirms every session
faster (97 s) with 0.48° error but wanders more (1.5°) and would double the drift lag;
120 s leaves 15 % of sessions unconfirmed.  Raising the bootstrap concentration threshold
0.35 → 0.5 (adopted: `provisional_min_concentration` 0.5, `confirmed` 0.55) halves the
60-s error (3.0 → 1.8°) and cuts wrong bootstraps (5 → 1 `RECALIBRATED`) for +2.5 s to
`PROVISIONAL`.  Rules: the road ellipse 12 × 8 raises long-glance precision to 0.92 and 18 × 12
lowers it to 0.78 (15 × 10 kept as the forward-road-view size); glance gap tolerance 0
loses recall (0.29) and 0.6 s over-merges (120 audible/h); `long_glance_s` 3.0 (the Euro NCAP
long-distraction value, the shipped default) halves the false alarms (1.2/h) at recall 0.33
against the 2.0-s NHTSA rule (2.4/h, recall 0.34); a yaw gain of 1.35 raises the
yaw-visible recall to 0.44 but doubles false alarms against the uncompensated label rule.

## 10. Edge cases considered
Sunglasses / iris hidden (eye visibility low → gaze unusable, head rules only); one eye
out of frame (validity input, far-eye gate); partial face (in-frame fraction); night IR
(landmarks still fine; the demo has no IR); glasses glare (blinks may misfire — blink
detector uses hysteresis and both eyes); talking vs yawning (duration + MAR level);
looking at the camera (a valid direction, not road: flagged only by duration rules);
passenger in frame (num_faces 1 — the largest face; a driver-side ROI restriction is a
config option for the ESP camera); camera exposure blackout (no face → DRIVER_NOT_VISIBLE);
very low frame rate (all rules time-based; glance confirm needs ≥ 2 frames); frame
timestamp jumps (dt clipped to 0.5 s for accumulators); calibration never uses labels;
RHD / mirrored capture handled by config flags.


## 11. Review-driven changes (2026-09-12, after the edge-case review — `docs/review_edge_cases.md`)

* **Frame-period-proof accumulators.**  The monitor tracks the typical frame period and every
  tracker clips `dt` to `max(max_dt_s, 2.5 × period)`; without it a 0.2-fps device could
  never reach CONFIRMED and the long-glance rules were silently disabled.  Re-measured on LBW:
  98.7 % of sessions confirm (was 96 %), provisional 20 s, confirmed 105 s, reference error
  0.52°, false alarms 1.2/h — unchanged otherwise.
* **Driver swap without a face gap.**  `CAMERA_MOVED` now resets the subject statistic, the
  eye baselines and the attention state like `DRIVER_CHANGE`; the closed-eye level is learned
  only from closures that were blinks, so a new driver's open eyes misread against a stale
  baseline cannot teach the closed level.
* **Low frame rate closures.**  When the frame period exceeds a blink, a closure needs three
  consecutive closed frames before its duration counts; blink statistics are reported as 0.
* **Acknowledgement limits.**  At most three acknowledgements per 120 s; the closed-eye family
  (`MICROSLEEP`, `SLEEP`, `EYES_CLOSED`) and `DRIVER_NOT_VISIBLE` can never be acknowledged away.
* **Head rules are the eyes-unreadable fallback.**  `HEAD_TURNED` / `HEAD_DOWN` are logged at
  2 s but voiced only while the gaze is unusable, and then from 4 s (a normal mirror check
  turns the head 45° for less than that).
* **Stationary driver without a speed input.**  `MICROSLEEP` is voiced only once the forward
  reference is at least PROVISIONAL (≈ 20 s of road-attending driving); `SLEEP` and
  `EYES_CLOSED` always.  With a speed feed (`set_vehicle_speed`), everything but the closed-eye
  family and `DRIVER_NOT_VISIBLE` is silent below 10 km/h.
* **Alert vocabulary.**  Four sound classes (siren = closed eyes, double high = distraction,
  double low = drowsiness, single low = system); `PROLONGED_CLOSURE` is the silent pre-alarm of
  the microsleep; `FREQUENT_YAWNING` is voiced only with other drowsiness evidence; a single
  microsleep no longer scores (its own alert fired); `DRIVER_NOT_VISIBLE` repeats every 30 s.
* **Long glances before CONFIRMED.**  A2 was gated to a `CONFIRMED` reference, so a driver whose
  reference stayed `PROVISIONAL` (webcam sessions of 2–4 min never confirmed) heard nothing for a
  20-s sideways glance: it lands in a mirror zone or OTHER, not a far zone, and `HEAD_TURNED` is
  silent while the gaze is readable.  A2 now runs on `PROVISIONAL` / `STALE` too, with ROAD_WIDE
  (22° × 14°) as the road; A3 / A4 / A5 still wait for `CONFIRMED`.
* **Known gaps (documented, not solved):** no vehicle-speed source on the ESP32 (parking
  manoeuvres and red lights can trigger the time rules); sunglasses / a hallucinated iris have no
  detection path (the gaze stays "usable"); two faces in the frame: MediaPipe picks the most
  confident face, not the driver's seat; no persistence of the reference across power cycles.

## 12. Behaviour-flagging rework (2026-09-13) — supersedes the rule details of §5 and §6

**Why.**  Every labelled Look Both Ways frame is gaze on the ROAD SCENE (the Tobii point is
registered into the forward camera and off-scene frames are dropped), so LBW is a set of
attentive drivers and every alert voiced on it is a false positive.  The §5 / §6 rules voiced
63.2 alerts per hour there (`tools/behavior_eval.py`): 38.6 / h with the true gaze inside the
windshield (off-centre road viewing plus the model's error around the 15° × 10° road-centre
ellipse) and 24.1 / h with the true gaze on the road scene 25–60° to the side (intersections,
turns).  Further defects: the gaze reads relative pitch at gain 0.10 (no gaze, iris or lid cue
predicts true pitch on LBW, R² ≤ 0.04), so the lap / console zones and `PHONE_PATTERN` were
unreachable and `HEAD_DOWN` was silent while the gaze was readable; lowered lids during a look
down read as an eye closure (`MICROSLEEP`, `SLEEP`, inflated PERCLOS — the owner's webcam logs);
a head dip with open eyes counted as a drowsy nod; one noisy minute of PERCLOS raised `DROWSY`
(the only LBW drowsiness false alarm, 60-s PERCLOS 0.189); `OFF_ROAD_GLANCE` was voiced after 1 s
(regulatory warnings sit at 3–3.5 s).  Sources and awake-driver margins: `docs/THRESHOLDS.md`.

**Attention (`dms/attention.py`).**  Every calibrated frame gets a glance class:
* *forward* — ROAD and ROAD_WIDE (the windshield) at every confidence level: never an alert;
* *driving task* — instruments: 4 s;
* *lateral* — outside-world gaze through the side glass within 60° (OTHER, PASSENGER, and the
  mirror boxes: with the pitch unreadable they cover the level side band, and LBW road-scene gaze
  landed in them): 12 s with the speed unknown or below 30 km/h (LBW road-scene side gaze lasts
  ≥ 12 s only 0.26 times per hour; NHTSA's 12 s is the eyes-off-road budget of a whole task),
  4 s above; a lateral alert also needs the head turned — mean head deviation over the glance
  ≥ 10° (every true LBW side look averages ≥ 24° of head turn; the reference-error "glances" 3.3–8.4°) — because a sustained eccentric look is carried by the head, while a 25–35°
  "glance" with the head at rest is a reference error (LBW Subject17_3: a provisional reference
  24° off for 60 s);
* *cabin* — centre stack, lap, far zones, beyond the hard limits, and the head-pitch zones: 3 s
  (Euro NCAP long distraction, ADDW 3.5 s).
A glance takes the most severe class it visits; `PROLONGED_STARE` fires 3 s after the class limit
(Euro NCAP: no return within 3 s of the warning).  Vertical glances come from the head: the
1-s causal median of the head pitch relative to the resting pose ≤ −12° enters `LOOK_DOWN` (exit
above −9°), ≥ +20° enters `LOOK_UP` (exit below +15°); no LBW driver holds −10.5° for 1 s, and
the median removes the single-frame pitch spikes some drivers show (LBW Subject26_1).  Head-down
frames count as off-road even when the lowered lids make the gaze unusable.  A stream gap (time
beyond the frame-period clip since the last frame) is a hold like an unreadable gaze: the dwell
clocks move forward by it and a gap ≥ 2 s restarts the glance (the LBW release has 2–25 s gaps,
which had run the glance clock into four false stares).  `OFF_ROAD_GLANCE`
is statistics only; `PHONE_PATTERN` = three LAP / LOOK_DOWN dwells ≥ 0.6 s within 30 s
(centre-stack glances no longer count).  VATS counts cabin and instrument time, and lateral time
only when the vehicle is known to move ≥ 30 km/h.  Displayed, never voiced: severity-weighted
exposure over 60 s, off-road glances per minute, forward share over 60 s.

**Drowsiness (`dms/drowsiness.py`).**  It receives this frame's head deviation.  A closure
cannot start while the head is pitched into `LOOK_DOWN`, and a closure younger than 0.5 s is
dropped silently when the head goes down (the eyes lead the head); such frames leave PERCLOS and
the open-eye baseline.  A closure that began at the resting pose — nodding off — keeps running.
`MICROSLEEP`, `SLEEP` and `EYES_CLOSED` need at least half of the closure's frames ≥ 80 % closed
(P80, the BERN microsleep definition), so lowered lids never escalate.  `HEAD_NOD` needs ≥ 0.3 s
of closed eyes during the drop.  PERCLOS is also kept over 180 s (1-s buckets, valid after 90 s);
the score's PERCLOS term uses the smaller of the two windows.  Level: DROWSY = 60-s PERCLOS ≥ 0.15
AND 180-s ≥ 0.10, or score ≥ 50; SEVERE = 60-s ≥ 0.30 or score ≥ 75.  It rises at once and falls
one step only after 60 s without its entry condition and with PERCLOS and score below the exit
values (180-s < 0.08 and score < 40; 60-s < 0.20 and score < 65); level events repeat only while
the entry condition holds; `DROWSINESS_RECOVERED` marks the return to ALERT.  `EYES_UNREADABLE`
(monitor, info) reports ≥ 10 s of a tracked face whose eyes cannot be measured.

**Measured (`tools/behavior_eval.py`, `artifacts/behavior_eval.json`).**

| | §5 / §6 rules | reworked |
|---|---|---|
| LBW voiced alerts per hour (75 sessions, attentive road-scene gaze) | 63.2 | 0.13 (one alert in 7.55 h: a 12-s side look with the head turned 36° at an unknown speed) |
| synthetic normal-driving scenarios with no alert (11 scenarios × 30 / 5 / 1 Hz) | 22 / 33 | 33 / 33 |
| synthetic unsafe scenarios alerted in time (13 × 30 / 5 Hz) | 24 / 26 | 26 / 26 |
| the same at 1 Hz (report only) | 9 / 13 | 10 / 13 |

At 1 Hz the remaining misses are sampling limits: 1.2-s texting glances span one frame, a
2.2-s closure has fewer than the three closed frames a low-rate closure needs, and 1-s road
returns are single frames (time-sharing glances merge into a voiced `LONG_GLANCE`).

**Not observable with this sensor (documented, not flagged):** gaze toward a hazard or
consistency with a manoeuvre (no scene), lane / steering / speed variability and reaction times
(no telemetry beyond an optional speed), eye-only glances to the cluster or a phone held low with
the head still (the lids narrow only ~0.6 % per degree of downward gaze), blink velocity and
duration at ≤ 15 fps, hands, posture and cognitive load beyond gaze concentration.  Recall of the
head-pitch rule on real phone use is unmeasured: LBW has no downward glances (the next data to
record: a few minutes of acted lap / console glances with the demo).
