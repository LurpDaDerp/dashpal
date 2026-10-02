# Driver monitoring system — design and implementation

This repository implements the **"Driver Monitoring System (DMS) Design Spec"** (2026-09-22) on
top of the promoted landmark-gaze pipeline.  The research pipeline ends at the camera-frame gaze
vector; everything here — calibration, zones, distraction and drowsiness rules, the alert policy,
the dashcam firmware — is the deployment layer the spec describes.  This document maps every
spec section to the code, states every deviation from the spec with the measurement that forced
it, and reports the measured behaviour.

**Deployment revision 2.3 (2026-09-25): camera only.** The supported hardware is the
XIAO ESP32S3 Sense with its supplied camera and USB power. GPS, IMU, external illumination,
audio hardware and external status LEDs have been removed. The camera/gaze models, calibration,
landmark features, decision rules, clips and storage layout are retained. Installation and
upgrade steps are in [the firmware guide](../firmware/xiao_esp32s3_sense/README.md).

**Deployment revision 2.4 (2026-09-27): KY-012 buzzer.** A KY-012 active buzzer module on header
pin D0 (GPIO1, `device.buzzer_gpio`) sounds the engine's alert tiers. The engine, models and
thresholds are unchanged; only the output stage (`alerts.c`, `buzzer_pattern.c`) changed.

Historical speed-aware rules and measurements below describe the portable engine's replay
capabilities. Live firmware and `DriverMonitor.process` provide camera features only. Engine
`sound` / `audible` fields drive the KY-012 buzzer; the LED, USB and logs mirror them.

```
camera ─► face detect + 478 landmarks ─► gaze network ─► FrameInput (camera features)
                                                              │
                                                              ▼
            dms-core: quality ─► eye closure ─► gaze pipeline ─► calibration ─► zones
                      ─► distraction D1-D3 ─► drowsiness F1-F4 ─► fatigue score
                      ─► alert manager (tiers, D4, anti-annoyance) ─► KY-012 buzzer / LED / USB / events / logs
```

| where | what |
|---|---|
| `dms/` | the Python reference: `engine.py` (dms-core), `calibration.py`, `zones.py`, `zone_learning.py`, `distraction.py`, `drowsiness.py`, `fatigue.py`, `alert_manager.py`, `context.py`, `windows.py`, `features.py` + `face_geometry.py` (the per-frame record), `monitor.py` (PC / phone front end), `replay.py`, `triplog.py`, `config.py` (every threshold) |
| `firmware/components/dms_core/` | the C99 twin of dms-core (`dms_core.h`), the C front end (`dms_frontend.h`), the gaze network (`gazenet.c`), generated config / vocabulary (`dms_config_gen.*`) |
| `firmware/xiao_esp32s3_sense/` | the ESP32-S3 dashcam application (camera, int8 MediaPipe models, KY-012 buzzer, built-in LED/button, on-board flash storage, USB settings / file console, alerts) |
| `tools/` | LBW replay evaluation, scenario battery, CSV replay, signature evaluation, config-header generator, model / firmware tooling |
| `tests/` | rule-edge tests, front-end tests, Python↔C parity, firmware-helper tests |

**One engine, two implementations.**  dms-core takes only per-frame features and vehicle
context (spec "System architecture": "It never sees pixels").  The Python engine is the reference
(tuning, replay, the PC demo, the phone app's logic); the C engine runs on the ESP32 and is
proved event-for-event identical by `tests/test_c_core_parity.py`.  All thresholds live in
`dms/config.py`; `tools/gen_config_header.py` generates the C config struct, its defaults and a
dotted-key table, so the ESP32 reads the same JSON keys from `config.json` at boot (spec: "Keep
all thresholds in a JSON config so you can tune without reflashing").

## 1. Per-frame features (spec "Signal pipeline")

`dms/features.py` `FrameInput` — one record per frame, also the CSV row of the feature log:

| field | computed from |
|---|---|
| `gaze_yaw`, `gaze_pitch` | the gaze network (camera frame); `gaze_age` > 0 when the ESP32 reuses the last gaze |
| `head_yaw`, `head_pitch`, `head_roll` | **landmark Procrustes** (`face_geometry.head_rotation`): 33 rigid landmarks registered to a canonical template by Horn's quaternion method, the eigenvector from a cyclic Jacobi sweep (identical in C).  The template is the mean of 20,000 LBW clouds frontalised by the network's own head rotation, so the frame matches the network's: 2.5° median / 5.4° p90 agreement on held-out frames.  Head pose therefore exists on every mesh frame, gaze network or not. |
| `ear_r`, `ear_l`, `eye_w_r`, `eye_w_l`, `vis_r`, `vis_l` | 6-point eye aspect ratios on the weak3d cloud, projected eye widths (the nearer eye is the wider), the far-eye gate |
| `mar`, `mouth_w` | inner-lip gap (13–14) / mouth width (61–291); mouth width / outer-eye-corner distance (the smile cue) |
| `iod`, `box_x`, `box_y` | face size and position in the frame (camera bump / seat change) |
| `brightness`, `sharpness` | mean luma and Laplacian variance of the face region (the ESP32 computes them; NaN = unknown) |
| `sig[10]` | face-shape signature (below) |
| `speed_kmh`, `yaw_rate_dps`, `local_min` | legacy replay columns; always NaN in camera-only deployment |

**Quality states** (`engine.py`): LOST = no face, low detector score or < 50 % of the landmarks in
frame; TRACKING = face, head within ±40° of the camera, at least one readable eye, a fresh gaze,
enough light (and sharpness when configured); HEAD_ONLY = anything in between.

**Smoothing and debouncing**: a causal median over ≤ 5 samples within 0.3 s (lag ≤ 150 ms);
zone hysteresis 2.5° (a zone is entered at its boundary and left only 2.5° outside it; the
current zone yields at once to a higher-priority zone); a glance ends after ≥ 100 ms on the road;
the last valid gaze is held through closures shorter than 500 ms.  Every duration uses the frame
timestamps; a frame's state holds over the interval ending at the frame.

**Camera-only policy** (`context.py`): firmware and the live Python camera frontend supply
NaN for vehicle speed, yaw rate and local time. The unchanged engine uses
`vehicle.assumed_speed_kmh=50` as a fixed policy selector: the 3-s default look-away budget,
calibration and all alert tiers remain enabled. It is not a speed estimate. Unknown yaw permits
calibration but adds no turn/curve extension or sensor-derived lane-change grace. Unknown local
time disables the night multiplier. Trip/drive durations count powered monitoring time, not
measured vehicle movement. Face-loss/driver-change logic uses the existing unknown-speed path
(30-s face gap); monitoring never sleeps automatically because a missing face does not establish
that a car is parked. An explicit `sleep` command retains BOOT-button wake.

The portable engine still accepts historical context fields for replay and its existing parity
suite. Those optional inputs are not hardware integrations in this deployment. The legacy
assumed-speed setting remains configurable for compatibility; the documented policy uses 50.

## 2. Calibration (spec "Calibration")

`calibration.py`.  Stage 1 exactly as specified: samples at ≤ 10 Hz while TRACKING, eyes open and
the camera-only context permits learning; a 1° 2-D histogram smoothed with a σ = 2° Gaussian; the road centre
is its peak (the mode), refined to the sample mean within 4° (sub-degree precision); the radius is
the 85th percentile of the distances inside the 15° main cluster, clamped to 8–15°; the check
passes after 60 qualifying seconds once ≥ 70 % of the samples lie within 15° of the mode; after
3 minutes without a pass the centre runs in low-confidence mode and the window slides.  Before
the pass the rules use a provisional centre — the install seed (`vehicle.seed_yaw_deg /
seed_pitch_deg`) or the running mode after 15 s — with the on-road zones widened by 5°.

**One calibration, fresh every drive.**  *Deviation from the spec's stored driver profiles* (the
owner's call): the dashcam powers down with the car, and every power-up calibrates from scratch.
The engine holds exactly one calibration — the current driver's, in RAM — and nothing about a
driver is stored between trips (a firmware ≤ 2.1 profile file is deleted at boot).  The first
minute of every drive is Stage 1 again; in exchange a new driver, a moved seat, a re-mounted
camera or a different pair of glasses can never inherit a stale calibration.  The open-eye EAR
(90th percentile), the neutral mouth openness and width (medians) and the resting head pose are
learned from frontal on-road frames of this drive.

**The calibration never stops** (`calibration.py`; the spec asks the centre to follow slow drift
and posture changes — "Staying calibrated"):

* **EMA** (τ 3 min) of straight-driving on-road samples, moving the centre at most 0.5° per minute
  (slow drift, as specified).
* **Re-anchoring.**  While calibrated, the straight-driving samples also fill a window of the last
  180 qualifying seconds (≥ 30 samples, so a slow camera gets a longer window).  Every 15
  qualifying seconds the Stage-1 mode of that window is computed; when it is confident (≥ 70 %
  within 15°) and ≥ 2° from the centre, it becomes the centre (`RECENTRED`, detail `drift`) and
  the resting head pose is re-read from the window.  The first check after a re-anchor runs on a
  window of post-anchor samples only and refines at 1.5°.  This follows drift faster than the
  EMA can: a driver slumping over an hour, a seat or steering wheel adjusted while driving, a
  change of light or head pose that biases the gaze read.
* **Posture changes.**  The head's distance to the camera (inter-ocular distance) and its image
  position, medians over the last 10 s of on-road frames, are compared with their values at the
  last (re-)anchor; a change of ≥ 10 % in distance or ≥ 6 % of the frame width (~5 cm) held for
  10 s is a `POSTURE_CHANGE`: the re-anchor window restarts on post-change samples only (the new
  posture is anchored ~45 s later instead of waiting for the window to turn over), for 3 minutes a
  shift larger than the road radius re-opens Stage 1 from the new mode (`RECENTRED` detail
  `posture_large`), and the eye / mouth baselines are re-learned.  Head *rotation* is not used as
  a posture signal: on LBW the resting head pose swings 6–12° while the gaze stays on the road.
* Tuning on LBW (`tools/lbw_replay_eval.py --no-recentre` for the comparison), 75 sessions at
  50 km/h — tracking error (every 30 s after calibration, the centre against the local ±90-s
  oracle) mean 1.22° → 1.07°, p90 2.36° → 2.00°; end-of-session centre error median 0.66° →
  0.54°, p90 1.90° → 0.96°; engine-error alerts unchanged (3), audible alerts 2.39 → 2.25 / h.
  Variants measured and rejected: a 90-s or 60-s window, 1° / 1.5° posture thresholds, head
  rotation as a posture signal (80 false posture changes per hour), a 1° or 0.7° refine step.
  Synthetic drives (`tests/test_engine.py`): a seat moved mid-drive (gaze read shifted 3.6°) is
  re-anchored within 90 s at 10 fps and 120 s at 1 fps; a 5° forward-gaze shift within 90 s;
  repeated 2-s glances 7° off the road centre move nothing.
* **Face-shape signature** (`face_geometry.signature`, the spec's "face embedding" without a
  recognition network): ten rotation-invariant 3-D distances between rigid landmarks over the 3-D
  eye-corner distance, each scaled by its within-driver standard deviation.  On the 75 LBW
  sessions of 28 drivers (`tools/signature_eval.py`): AUC 0.976; the driver-change threshold
  (4.0) flags 80 % of other drivers and 3 % of the same driver.
* **Camera bump** (spec: "a sudden shift of every head-pose and face-box value at once, while the
  gaze pattern keeps its shape").  The 10-s medians of head pose and face position are compared
  with the preceding 60 s; a bump needs a head-pose shift ≥ 6° **and** a face-box shift ≥ 50 %
  of what a camera rotation of that size predicts (focal length × angle), in the predicted
  direction, for 20 s.  A head turn barely moves the face in the image; a camera rotation moves
  it by the full angle — that is the discriminator.  The centre is shifted by the measured
  rotation (gaze and head move together under a camera rotation) and Stage 1 restarts.
  *Deviation:* persistence 20 s, not the first draft's 5 s — on LBW, 5 s let nine long looks out
  of a side window pass as bumps; a real bump is permanent, so waiting costs nothing.
* **Driver change**: a face gap of ≥ 30 s in camera-only operation (legacy replays with a
  measured stop use 5 s), then 8 s of the new face compared with the old one: IOD change > 25 % (seat), face-box
  shift > 0.15 frame widths (position) or signature distance > 4.0 (face) → `DRIVER_CHANGE`,
  everything restarts: a fresh calibration for the new driver (still only one).
* **Zone learning** (`zone_learning.py`): fixations (gaze within 2° for ≥ 200 ms outside the road
  centre) are kept for the trip (≤ 400); DBSCAN (ε 3.5°, 6 points); a cluster with ≥ 10 fixations
  recurring over ≥ 5 minutes (instead of the first draft's "≥ 2 drives": nothing survives a trip
  now), median duration < 1 s, within 12° of a default mirror box replaces that box with a fitted
  ellipse (2 SD + 1.5°).  Runs every 5 minutes and at trip end.

## 3. Zones

The spec's table, in driver-relative degrees from the road centre (yaw positive toward the
passenger; `vehicle.driver_side` RHD and `vehicle.camera_mirrored` map the camera read into it),
priority order: road centre (circle, calibrated radius) → rear-view mirror (+20…+35, +5…+15) →
driver mirror / window (−60…−30, −12…+8) → passenger mirror (+45…+60, −12…+5) → instrument
cluster (±15, −25…−10) → forward road (−25…+30, −10…+12) → far lateral (beyond ±60) → lap (below
−30) → centre stack (+15…+45, below −10) → other.  During a turn or curve the extended forward
road takes precedence over the mirrors (the driver must look into the turn).  Before calibration,
during the first minute of driving and in HEAD_ONLY the on-road zones grow by 5°.

**Vertical gaze from the head** (an addition).  On real drivers the gaze network reads relative
gaze pitch at a gain of ≈ 0.1 (measured on LBW: `gaze-direct` research logs), so a lap glance could
read as on-road.  When the head is pitched ≥ 20° below its resting pose **and** the eyes read at
least 5° down, the vertical gaze is taken as min(gaze pitch, 1.5 × head pitch) (Fridman et al.:
head pose alone classifies gaze zones at 89 %).  Both gates are LBW-measured: one driver holds
the head 16–20° down while watching the road, and without the eye-agreement gate that driver
produced cluster / lap false alarms.  HEAD_ONLY frames use 1.25 × the head turn as the gaze (the
head carries most of a large gaze shift).

## 4. Distraction (spec "Distraction detection rules")

`distraction.py`, as specified:
* **D1** attention buffer: B = 3 s at ≥ 50 km/h, 6 s at 20–50 km/h, logging only below 20;
  Low / High sensitivity ×1.15 / ×0.85 with Low capped at ADDW's 3.5 / 6 s.  Drain 1.0× (mirrors
  and cluster after 1 s of grace; centre stack, passenger, other), 1.25× lap, 1.5× far lateral
  (1 s of grace when it looks like a shoulder check: a > 100°/s head turn, a mirror glance within
  3 s, or a lane-change yaw pulse).  Refill 1 s/s after 100 ms on the road.  `LONG_GLANCE` fires
  when the buffer empties while the gaze is still off the road; the next one only after a refill
  to 50 %.  A face lost right after a fast head turn counts as a far-lateral look back.
* **D2** VATS: ≥ 10 s of non-driving gaze in the last 30 s (mirrors and cluster never count).
* **D3** phone pattern: three lap glances of ≥ 1 s within 30 s at ≥ 20 km/h → advisory, once per
  10 min.
* **Face lost** (an addition, `engine.py`): a face tracked for `quality.face_lost_arm_s` = 5 s
  with a road centre, then gone for `quality.face_lost_s` = 3 s (turned around, leaning out of
  view, left the seat) → `FACE_LOST`, a Tier-2 distraction warning: it beeps until the gaze is
  back on the road, sounds during the warm-up (it needs no gaze), and D4 escalates it.  It
  re-arms only after the face is back for 5 s; the first missing frame counts at most 0.5 s
  (below).  Fast head turns that lose the face are also a look back (D1); `MONITORING_LIMITED`
  stays the 10-s advisory for a camera that never sees a usable face.
* **D4** (in the alert manager): no forward-road gaze within 3 s of a D1 / D2 / face-lost warning
  → `UNRESPONSIVE` (critical).
* Logged only: glances > 2 s (per zone), eyes-off-road and non-driving shares, mirror checks per
  minute, percent road centre + gaze SD (`GAZE_CONCENTRATION`), no scanning for 15 s.

**Low frame rates** (an addition from when the ESP32 ran at a few seconds per frame; firmware 3.0
runs ~5 fps).  An off-road sample
that follows an on-road or unknown one counts at most 0.5 s: one frame at 0.15 fps cannot prove a
7-s glance (without this a single frame catching a 0.5-s mirror check would empty the buffer).
Consecutive off-road samples count the whole interval.  At ≥ 2 fps nothing changes.

## 5. Drowsiness (spec "Drowsiness detection rules")

`drowsiness.py`:
* **Openness** = (EAR − closed EAR) / (open EAR − closed EAR) per eye, 1 = the driver's normal open
  eye, 0 = closed.  *Deviation:* the spec writes EAR / open EAR, which assumes a closed eye reads
  EAR 0; MediaPipe's lid contour never meets (LBW blink minima 0.14–0.28 of the open EAR), so the
  closed level is subtracted — a prior 0.25 × open EAR, replaced by the median minimum of the
  driver's own blinks when they are seen at ≥ 15 fps.  Closed below 0.3 in both eyes (the nearer
  eye alone past 25° of head yaw), open above 0.45.
* **Looking-down gate**: gaze or head ≥ 15° below centre → a closure needs openness < 0.15 (open
  again above 0.225) and 1.5 s.  While the lids are lowered but not confirmed closed, the head
  pose keeps the distraction rules running (a phone stare is D1's job).
* **F1** MICROSLEEP ≥ 1 s (audible at ≥ 20 km/h), **F2** SLEEP ≥ 3 s, **F3** UNRESPONSIVE ≥ 6 s
  closed or no on-road gaze 3 s after a critical alert (with the eyes open), **F4** two F1 in
  10 min → REPEAT_MICROSLEEP and fatigue forced to Severe; a single F1 holds fatigue ≥ Drowsy for
  15 min; a head nod with ≥ 0.5 s of closed eyes is a microsleep (spec: "nod + closure = alert").
  *Addition* (LBW-measured): F1–F3 need ≥ 50 % of the closure's frames ≥ 80 % closed — the first
  draft raised 18 microsleeps on the awake LBW drivers, all squints (openness hovering 0.2–0.45);
  the rule removed every one of them.  At a frame period > 0.25 s a closure needs three consecutive
  closed frames.
* **PERCLOS** (P80, 60 s) over tracked, not-looking-down time; reported only at ≥ 4 fps (12
  samples a minute are noise).  **Blinks** (onset/offset), long blinks ≥ 0.5 s, mean duration.
* **Yawn**: mouth openness ≥ 2.5× neutral (neutral floored at 0.2 — a closed mouth's gap is ~0)
  held ≥ 2 s and ≤ 12 s with a slow opening and closing (≥ 0.25 s, checked at ≥ 10 fps); talking
  rejected by ≥ 3 openness reversals per second (at ≥ 12 fps); laughing rejected by mouth corners
  ≥ 12 % wider than neutral during the opening; a covered yawn (head tilted back ≥ 10°, squinting
  eyes, 2 s) counts half.
* **Head nod**: head pitch ≥ 15° below the resting pose reached within 1 s with the eyes < 0.5
  open, then an upward speed > 30°/s (measured over ≥ 0.1 s — frame-to-frame landmark jitter at
  30–100 fps reads as 50°/s) within 2 s, recovering at least half the drop.

## 6. Fatigue score (spec "Fatigue score")

`fatigue.py` as specified: active after 10 minutes of driving at ≥ 20 km/h, which set the
personal baselines; every minute six sub-scores ramp linearly from the baseline to their targets
(PERCLOS 0.15, 3 long blinks / min, 1.5× blink duration, 2 nods / 10 min, 3 yawns / 15 min, scanning
dispersion at 50 % of baseline) with weights .30 / .20 / .15 / .15 / .10 / .10; ×1.15 on trips over
2 h; the replay-only ×1.15 night factor requires known local time and is inactive on the device; below 15 fps the blink-duration rows drop out and
every unmeasurable signal's weight is spread over the rest.  Levels 40 / 60 / 80 → advisory once
per 20 min, warning every 5 min, warning every 2 min.

## 7. Alert policy (spec "Alert policy")

`alert_manager.py`: the four logical tiers are unchanged — 0 log, 1 advisory, 2 warning,
3 critical. The KY-012 active buzzer has one fixed tone, so the tiers differ by rhythm: tier 1
is one 150-ms beep, tier 2 a double beep every 1 s until it clears, tier 3 fast beeping that steps
from 2.5 to 10 beeps/s every 2 s (Euro NCAP: sleep warnings more urgent than distraction warnings).
The built-in LED is solid while a tier sounds and for 1.5 s after a one-shot. The precise event and tier appear on USB and in
flash logs. A distraction warning clears when gaze returns to the road; critical clears after
eyes open and on-road for 1 s. Warning/critical events still request clips. Rate limits, escalation,
and warm-up rules are unchanged. Since speed is unknown, the default camera-only policy keeps
all speed gates enabled even when the vehicle is parked. `MONITORING_LIMITED` still indicates
10 s without a usable face. BOOT short press tags the last alert; hold 3 s to recalibrate.
`shadow_mode` computes and logs detections while keeping the buzzer silent; `mute` /
`unmute` silence and restore the buzzer and LED alert indication. `audible` counts what the buzzer
sounded (or would have, in shadow mode). No sensor or button press is interpreted as vehicle motion.

The trip summary has counts per event type, the longest glance, eyes-off-road shares, mirror
checks per minute, per-zone time, the fatigue timeline and an attention score
(100 − (5 × distraction warnings + 15 × critical alerts + 2 × glances > 2 s) per hour).

## 8. Measured behaviour

**Rule edges** (`tests/test_engine.py`, 53 tests): 2.99 / 3.01 s glances at 100 fps, the 1-s
mirror grace, lap 2.39 / 2.41 s, far lateral 1.99 / 2.01 s, shoulder check, city 5.99 / 6.01 s,
Low sensitivity cap, blink hold-through, 50-ms returns, re-arm at 50 %, VATS, phone pattern, D4,
warning stop, turn extension, look back, warm-up, microsleep 0.99 / 1.01 s, sleep and unresponsive,
critical loudness and clearing, squints, the looking-down gate, the 20-km/h gate, F4, low-rate
closures, yawn vs talking vs laughing, nods, fatigue, shadow mode, repeated-distraction line,
monitoring limited, tags, recalibration, zone learning within a trip, nothing carried over between
trips, JSON config, RHD, camera bump vs head turn, driver change, EMA then re-anchoring, a posture
change at 10 and 1 fps, a posture change beyond the road radius, glances inside the road radius.

**Look Both Ways** (`tools/lbw_replay_eval.py`, `artifacts/lbw_replay_eval.json`; 75 sessions,
28 drivers, 7.55 h, 5 Hz, the network's single-pass gaze — what the ESP32 computes).  Every
labelled LBW frame is gaze on the road scene, so the drivers are attentive and every audible
alert is a nuisance alert from their point of view.  LBW has no speed, so the run assumes one:

| | assumed 50 km/h (3-s budget) | assumed 30 km/h (6-s budget) |
|---|---|---|
| sessions calibrated / median time / p90 | 75 / 83 s / 108 s | same |
| road-centre error vs the oracle at session end (median / mean / p90) | 0.54° / 0.64° / 0.96° (EMA only: 0.66° / 0.90° / 1.9°) | same |
| tracking error every 30 s vs the local ±90-s oracle (median / mean / p90) | 0.87° / 1.07° / 2.00° (EMA only: 0.91° / 1.22° / 2.36°) | same |
| re-anchors / posture changes per hour | 6.9 / 6.8 | same |
| audible alerts per hour, all types | 2.25 | 0.66 |
| … distraction alerts on a labelled real sideways look (≥ 30° through a side window, typically at a junction) | 8 | 2 |
| … on driver-side turns where LBW labels are censored | 2 | 0 |
| … **engine errors** (the labelled gaze was on the forward road) | 3 = **0.40 / h** | 1 = 0.13 / h |
| quality: TRACKING / HEAD_ONLY / LOST | 98.8 % / 0.9 % / 0.3 % | same |

The spec's nuisance target is < 0.5 audible alerts per hour of normal driving.  The engine-error
rate meets it at the strict highway assumption; camera-only operation retains the conservative alerts on real sideways looks. Historical
replays with speed/turn context can suppress some of these; the deployed camera-only system cannot.  The
two remaining engine errors at 50 km/h are passenger-side road looks that the default rear-view
mirror box captures — the zone learning replaces that box with the driver's own mirror cluster
over the first drives.  One microsleep (1.1 s of EAR ≈ 0.05–0.09 with a stream gap) and its
15-minute fatigue hold are the only drowsiness alerts in 7.55 h.

**Staged scenarios** (`tools/scenario_battery.py`, `artifacts/scenario_battery.json`): 17 scripted
behaviours (normal driving, mirror and cluster checks, 2 / 3.5 / 4.5-s infotainment glances, lap
glances, texting, passenger look, stare, slow blinks, microsleep, sleep, eyes closed 20 s, yawn,
talking, lowered-lid phone stare) at 30 → 0.2 fps: 17 / 17 at 2–30 fps; 16 / 17 at 1 fps (a 1.5-s
microsleep spans one frame); no false alarm at any rate, but at 0.5 / 0.2 fps only long events are
caught (10 / 17 and 8 / 17): glances shorter than two frame periods cannot be timed.

**Python ↔ C parity** (`tests/test_c_core_parity.py`, streams in `tests/parity_streams.py`): 82
synthetic streams (every rule-edge scenario including the posture / re-anchoring ones, 5 / 2 /
0.2-fps resamplings, 14 seeded fuzz streams with random posture shifts; 607,062 frames; every
re-anchoring branch fires) and the LBW sessions (12 by default, all 75 with `DMS_PARITY_FULL=1`):
every event (type, detail, tier, audible, clip, times), every state enum and flag, the trip
summary counts and the end-of-trip zone learning are identical; the largest difference in
any double is 1.4e-14.  The C front end matches `features.extract` to ≤ 6e-7° in head pose and
2e-5 in the signature on real landmarks (`tests/test_c_frontend_parity.py`).  dms-core takes 502 KB
(PSRAM on the ESP32) and ≈ 6 µs per step on the host.

**Camera-only regression coverage (2.3).** `tests/test_camera_only.py` checks calibration
without false alerts, the 2.99/3.01-second look-away boundary, prolonged eye closure and fatigue
with every speed/yaw/time input set to NaN, and compares the same streams through Python and C.
It also checks that the live Python frontend supplies no vehicle context. The firmware-console
suite checks that removed addon settings are rejected and that older configuration files still
load their remaining settings. The ESP-IDF build and release packaging preserve model hashes,
the partition table and the storage boundary. No connected board was available for this update;
these checks do not establish on-device frame rate or camera/LED operation.

**Buzzer coverage (2.4).** `tests/test_fw_pure.py` runs the firmware's buzzer rhythm player
(`buzzer_pattern.c`) at the alerts task's 10-ms tick: every one-shot plays once and stops, the
warning repeats each second, the critical rhythm escalates at 2-s steps and outpaces the warning,
and only free header pins are accepted. `tests/test_fw_console.py` checks the `device.buzzer_gpio`
/ `device.buzzer_active_low` settings through the firmware's own loader. The buzzer itself has not
been tested on a board; `tools/dms_device.py beep` is the on-device check.

## 9. Camera-only deployment and portable reuse

**ESP32 dashcam** (`firmware/`, set-up guide in `firmware/xiao_esp32s3_sense/README.md`).  The
perception stack is the one already validated for the MCU and kept unchanged: int8 BlazeFace +
int8 Face Mesh V2 (quantization-aware distilled: 6.82° gaze error on 2,000 LBW frames against 6.65°
float), the float16 gaze network in C, bit-exact speed-ups (docs/review_optimization.md).
The C dms-core and front end run solely from camera features. On-board flash stores
`config.json`, logs, trip summaries and 10 + 5-s MJPEG event clips with oldest-first retention.
USB provides settings, file download and event output. The KY-012 buzzer (one GPIO, plain on/off
at full drive strength), the built-in LED and the BOOT button are configured for alerts/control; GPS/UART, IMU/I2C addon drivers, IR control, external LED and piezo
output have been removed from source and the build. The camera's own control bus/clock remain.
Brownout handling and thermal protection remain. Explicit sleep wakes via BOOT; automatic
parked sleep and motion wake have been removed. There is no wall-clock source: event `unix=-1`,
feature speed/yaw/time fields are NaN, status includes `sensor_mode:"camera_only"` and the
legacy speed pair is `[50.0,0]` with defaults.

**Memory: no microSD card.**  Everything fits the board's own 8 MB flash (`partitions.csv`): the
application (about 0.68 MiB in a 1 MB partition), the models partition (5.37 MB in 5.5 MB: the int8
detector and mesh and the float16 gaze weights — unchanged bytes and sha256 at the same
0x110000 offset as release 2.2) and a 1.44 MB LittleFS partition for everything
the spec put on the card.  The models stay memory-mapped from flash (never copied), except the
gaze weights, which are copied into PSRAM when ≥ 2 MB would stay free (they are streamed ~5x per
pass; PSRAM refills cache lines ~3x faster than the QIO flash; bit-identical).  PSRAM at run time:
tensor arenas 1.63 MB, gaze weights 1.7 MB + workspace 0.4 MB, camera frame 0.6 MB, engine +
its one live calibration 0.6 MB, clip ring 0.6 MB — ≈ 2 MB free of 8.  The small store changes three defaults:
clips at 1 JPEG/s capped at 256 KB (≈ 150 KB for 15 s; the spec's 10 + 5-s window is kept), the
feature log kept as the newest 4 × 64 KB per trip, and oldest-first retention (older trips'
feature logs → their clips → whole older trips → the current trip's oldest clips; never the
settings).  Settings and downloads go over the USB cable (`tools/dms_device.py`, or
typed commands in any serial terminal), which also works while the pipeline is halted.

**Frame rate.**  The spec's plan for this board said it plainly: "A full 478-point FaceMesh plus
your gaze transformer is unlikely to hold 10 fps; benchmark it rather than assume."  Measured on
the board, firmware 2.x ran 0.07–0.1 fps (Face Mesh V2 3 s + the float16 gaze transformer 9 s per
frame).  Firmware 3.0 follows the spec's own plan (spec "Domain 1: Compute", steps 2–3): a
distilled compact face model and eye model and a gaze network retrained small, on both cores —
**5 fps measured** with a face in view (2.5 while the USB viewer streams), with a lower gaze
error than the 2.x pipeline on held-out drivers ([`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md)).
Nothing in dms-core depends on the frame rate.

**Portable reuse.** The Python and C engines remain usable for historical replay. The live
Python `DriverMonitor.process` frontend now supplies camera-only inputs, matching the firmware;
`process_input` and the low-level core retain the old feature-record interface for replay.
Integrations in separate repositories are outside this deployment update.

## 10. Known limits

* The fatigue weights, ramps and every threshold are the spec's hand-set starting points; the
  feature log (`features.csv`) and the nuisance tags exist to fit them (spec "Tuning procedure").
* Dark sunglasses cannot be reliably identified from landmarks. The stock camera has no
  controlled illuminator; sufficient visible light is required. A brightness floor drops dark
  frames to HEAD_ONLY. The firmware cannot infer vehicle motion, speed or road curvature.
* Two faces in view: the detector keeps the most confident face, not necessarily the driver.
* The on-board store holds about half a dozen event clips and the recent trips' logs; older data
  is deleted automatically, so clips worth keeping must be downloaded (`tools/dms_device.py pull`).
* The yawn's hand-over-mouth rule is a proxy (head tilt + squint), untested on real data.
* Validation stages 3–5 (shadow mode, staged drives, pilot) need the hardware; shadow mode and the
  logs are in place for them.
