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

## 2. Per-frame front end (`dms/landmarks.py`, `dms/gaze_inputs.py`, `dms/gaze_model.py`)

* MediaPipe Face Landmarker (`models/face_landmarker.task`, sha256
  `64184e22…`), ONE detection per frame (VIDEO or LIVE_STREAM mode, `num_faces 1`), no
  flipped second pass.  Output: normalized `(478, 3)` landmarks, `face_present`,
  detection confidence, frame width / height, timestamp in seconds (monotonic; the
  release rate on the ESP32 is whatever the pipeline achieves — every rule is in seconds).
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
  `validity (B,478)`; outputs `gaze (B,3)`, `rotation (B,3,3)`).  PC: one batch-2 call with
  mirror TTA (cheap; `tta` config flag, default on).  ESP32: single pass, no TTA.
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
   `iris_y_in_aperture` as in the subject statistic).  `w = exp(-(dx² / σx² + dy² / σy²) / 2)`
   with `dx = iris_x_in_eye - median_x`, `dy = iris_y_in_aperture - median_y`, the medians
   being the driver's running medians (the same decaying histograms), `σx = 0.06`,
   `σy = 0.04`.  Frames with `w < 0.05` are not admitted.  This is the rule from the
   original plan ("the most frequent gaze vector where the pupils are in the centres of
   the eyes") made soft.  It keeps a 90-second stare at a phone in the lap (eyes rolled
   down) or at the passenger (eyes/head turned) from becoming the reference, while road
   scanning (small saccades, neutral eyes) enters with weight near 1.
4. head pose near the driver's resting head pose once known (§3.3): weight multiplied by
   `exp(-d_head² / (2 · 12²))` with `d_head` the angle between the frame's head direction
   and the head-pose mode.

### 3.2 Estimator
* `GazeHistogram2D`: yaw ∈ [−70, 70], pitch ∈ [−50, 50], 1° bins (140 × 100 float32 =
  56 KB on the PC; the MCU uses 2° bins = 14 KB), exponentially decayed: every frame
  multiplies all counts by `exp(-dt / τ)` lazily (a global scale factor, renormalised when
  it drifts below 1e-3 — no per-frame pass over the array).  Two histograms:
  `long` with `τ_long = 300 s` (the reference) and `short` with `τ_short = 45 s`
  (the shift detector).  Mass = the sum of admitted weights (decayed), i.e. effective
  admitted seconds × frame rate.
* Mode: the argmax of the histogram convolved with a 5 × 5 Gaussian kernel (σ = 1.5 bins),
  refined to sub-bin precision by the intensity-weighted centroid of the 3 × 3
  neighbourhood.  The reference is stored as a unit vector.
* Concentration `c` = mass within 5° of the mode / total mass (road-attending driving gives
  c ≈ 0.5–0.8; a wandering distribution gives < 0.3).
* Confidence levels: `NONE` (mass < `calib_min_seconds_provisional` × fps_equiv),
  `PROVISIONAL` (≥ 15 s admitted mass and c ≥ 0.35), `CONFIRMED` (≥ 60 s and c ≥ 0.4 and
  the short mode within 3° of the long mode).

### 3.3 Head-pose mode
The same 2-D decayed histogram over the auxiliary head yaw / pitch (admission 1–3 only,
τ = 300 s).  Its mode is the driver's resting head pose; it gates admission 4 and drives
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
  by the short mode (the long histogram is reset to the short one), state → `RECALIBRATED`
  event logged, confidence → `PROVISIONAL` until the 60-s rule is met again.  A
  distraction cannot trigger this: it fails admission (eyes / head not neutral) and
  rarely lasts 60 s with a concentrated mode.
* Fast path (likely driver change or camera move): (a) face absent for more than
  `absent_reset_s` (60 s) — the reference is kept but marked `STALE`; the first 20 s of
  admitted frames after return must agree within 6° or the short mode replaces it as soon
  as it holds 15 s of mass; (b) an abrupt persistent change of the face geometry —
  interocular distance in frame units changes by > 25 % or the eye midpoint moves by
  > 0.15 frame widths against their own 60-s medians and stays there > 10 s — same
  fast re-validation; (c) the subject statistic median jumps (> 0.02 eye widths, a
  different driver) → subject statistic tracker reset and fast re-validation.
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
  `ear_open` the driver's running 95th percentile of `ear` over 120 s (decaying histogram)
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
(except head rules); with `PROVISIONAL` confidence only the far-off-road rules run with
their thresholds widened by `provisional_margin_deg` (5°).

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
* **A2 Long glance.**  Gaze outside ROAD for ≥ `long_glance_s` (2.0 s; NHTSA single-glance
  limit) → `LONG_GLANCE`; in mirror / instrument zones the limit is
  `long_glance_mirror_s` (3.0 s).  A return to ROAD shorter than `glance_gap_tolerance_s`
  (0.3 s) does not end the glance (eyes passing through).  While it persists the alert
  escalates every `escalation_s` (2 s); at ≥ `stare_s` (5 s) the event becomes
  `PROLONGED_STARE`.
* **A3 Accumulated eyes-off-road (VATS).**  Sliding 30-s window: if the off-ROAD_WIDE time
  is ≥ `vats_offroad_s` (10 s) → `VATS_DISTRACTION` (Euro NCAP short-distraction
  criterion).  Mirror glances shorter than 1 s do not count.
* **A4 Attention buffer (AttenD).**  A buffer of `attend_buffer_s` (2.0 s): decreases at
  1 s/s while off-road (mirror / cluster glances start decreasing only after 1 s),
  increases at 1 s/s after 0.1 s back on the road; `ATTENTION_BUFFER_EMPTY` when it hits
  0.  Displayed as the attention gauge; it is the continuous "how much attention is left"
  signal.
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
  (`detail "alert"`) — the arbiter voices only the second.  `MICROSLEEP` at 3 s, repeated
  every 2 s while the eyes stay closed (`detail "repeat"`); `EYES_CLOSED` once at 6 s.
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
  > `driver_absent_s` (5 s) after tracking → `DRIVER_NOT_VISIBLE` (audible after 10 s:
  camera blocked or driver slumped).  A face-absent gap > 60 s marks the reference STALE
  (§3.4).
* Driver change: the fast re-validation (§3.4) + reset of the subject statistic, EAR
  baselines and the drowsiness windows.
* Alert arbitration: each rule emits `Event(type, t_start, t_end, severity, value)`;
  `AlertArbiter` keeps one active audible alert at a time by priority
  (`EYES_CLOSED` > `MICROSLEEP` > `SEVERE_DROWSY` > `PROLONGED_STARE` > `LONG_GLANCE` >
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
