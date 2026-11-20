# Driver monitoring system — design and implementation

This repository implements the **"Driver Monitoring System (DMS) Design Spec"** (2026-09-22) on
top of the promoted landmark-gaze pipeline.  The research pipeline ends at the camera-frame gaze
vector; everything here — calibration, zones, distraction and drowsiness rules, the alert policy,
the dashcam firmware — is the deployment layer the spec describes.  This document maps every
spec section to the code, states every deviation from the spec with the measurement that forced
it, and reports the measured behaviour.

**Hardware.** The XIAO ESP32S3 Sense with its supplied camera and USB power, a passive buzzer
on header pin D0 (GPIO1, `device.buzzer_gpio`; PWM tones, or on/off rhythms for a KY-012 active
buzzer with `device.buzzer_type active`), the built-in LED and the BOOT button.  There is no GPS,
IMU, external illumination, audio input or external status LED.  Installation and upgrade steps are in
[the firmware guide](../firmware/xiao_esp32s3_sense/README.md).

**Engine (dms-core 3.3).**  (1) Looking down is not eyes closed: a downward look lowers the lids
(the upper lid follows the eye), so openness alone cannot tell a look at the lap / phone / cluster
from a closure; the eye rules classify every low-lid episode by its onset (§5) from the lower lid,
head pitch, the last open gaze and the eye model's eye-closure probability, and send long downward
looks to the distraction rules (100-Driver look-down clips raising a closure alert: 3 % from
landmarks alone, 0 % with the eye-closure head, §8).  (2) Detection is READY within 60 s of a face:
an early, stable, plausible Stage-1 pass (median 46 s on the junction-heavy LBW sessions, ~25-35 s
on steady driving), a deadline pass and a guaranteed tentative pass at 55 s, confirmed by the full
collection later; nothing but the eye-closure rules sounds before; `CALIBRATED` fires exactly once
per calibration epoch.  (3) Calibration edge cases (§2): camera bump as an image step, a wrong lock
re-locked, a phone-dominated start never learned as the road, a passenger's face, off-axis mounts,
gliding re-anchors, drowsy-from-the-start fatigue baselines.

(4) Speed context from the phone: the dashcam links to the RoadWise phone app over Bluetooth (the
DashPal link, `docs/BLE_PROTOCOL.md`); during a recorded drive the phone sends its GPS speed (only
from a fix whose speed accuracy is ≤ 2 m/s) and the local time, which the firmware feeds into the engine's `speed_kmh` /
`local_min` inputs (stale or absent: NaN, the camera-only policy), and it may play the alerts.
(5) Alert timing (§4, §7): a look-away budget of 3.5 s at ≥ 50 km/h (EU ADDW) and while no speed
source reports, 6 s at 20-50 km/h; mirror / cluster grace 1.5 s; far lateral 1.25x with a 1.5-s
shoulder grace; a LONG_GLANCE within 15 s of the last one that sounded (and a VATS within 30 s of
it) is logged without sound but still arms D4; a distraction warning sounds at most 10 s; D4 5 s
after the warning, cancelled only by a return of ≥ 2 s; FACE_LOST at 4 s of the face out of view,
and the no-face alert (two beeps every 5 s) only while the phone reports the car moving at 20 km/h or more; a critical
stands down (logged) after the face has been gone 30 s unless a known speed ≥ 10 km/h was seen meanwhile;
FATIGUE_EARLY, REPEATED_DISTRACTION and MONITORING_LIMITED are logged, never sounded; the
detection-ready sound is off by default; with a known speed the advisories and warnings need
20 km/h (off after 2 s below 15), the no-face alert also needs 20 km/h, critical alerts sound at any speed, a known stop (< 10 km/h for 3 s) ends a running distraction
warning and a pending D4, a parked start calibrates on the drive, and the calibration, the driver
baselines (after their first estimate), the posture reference and zone learning learn only at
20 km/h or more.  On LBW the camera-only
policy raises 1.06 audible alerts per hour (§8).

Live firmware and `DriverMonitor.process` provide camera features; the firmware adds the phone's
speed and local time while a linked phone records a drive (yaw rate stays NaN). Engine
`sound` / `audible` fields drive the buzzer (or, routed by the firmware, the phone); the
LED, USB and logs mirror them.

```
camera ─► face detect + 478 landmarks ─► gaze network ─► FrameInput (camera features)
                                                              │
                                                              ▼
            dms-core: quality ─► eye closure ─► gaze pipeline ─► calibration ─► zones
                      ─► distraction D1-D3 ─► drowsiness F1-F4 ─► fatigue score
                      ─► alert manager (tiers, D4, anti-annoyance) ─► buzzer / LED / USB / events / logs
```

| where | what |
|---|---|
| `dms/` | the Python reference: `engine.py` (dms-core), `calibration.py`, `zones.py`, `zone_learning.py`, `distraction.py`, `drowsiness.py`, `fatigue.py`, `alert_manager.py`, `context.py`, `windows.py`, `features.py` + `face_geometry.py` (the per-frame record), `monitor.py` (PC / phone front end), `replay.py`, `triplog.py`, `config.py` (every threshold) |
| `firmware/components/dms_core/` | the C99 twin of dms-core (`dms_core.h`), the C front end (`dms_frontend.h`), the gaze network (`gazenet.c`), generated config / vocabulary (`dms_config_gen.*`) |
| `firmware/xiao_esp32s3_sense/` | the ESP32-S3 dashcam application (camera, int8 MediaPipe models, passive buzzer, built-in LED/button, on-board flash storage, USB settings / file console, alerts) |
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
| `speed_kmh`, `yaw_rate_dps`, `local_min` | vehicle context: speed and local time from a linked phone's drive (DashPal link, NaN when absent or stale); yaw rate always NaN on the device |
| `lower_lid_r`, `lower_lid_l` | lower-lid offset (145 / 374) from the eye-corner midpoint along the eye's normal, eye widths, + = down: looking down drops it, closing the eyes raises it |
| `closed_p_r`, `closed_p_l` | optional eye-closure probability of an eye model head (closed vs looking down); NaN = absent - the front end always sets NaN, the firmware fills it from the eye model's head after `dms_frontend_process` |
| `phone_live` | 1 while a linked phone is live (the primary link, its last STATE within its TTL: `ble_link_phone_live`), 0 with none; NaN = no phone link known (the Python reference, a HIL replay): the no-face rules then go by the speed alone |
| `scene_luma` | the whole frame's mean luma (the ESP32's step-8 statistic) on every frame, with or without a face; set by the caller after the front end, which always leaves it NaN; NaN (the PC monitor, dataset replays, a caller that does not set it) turns the no-face rule's too-dark / too-bright test off |
| `iris_x`, `iris_y` | the pupils' place in the eyes in the head's own frame (`gaze_inputs.iris_in_head`): each iris centre (468 / 473) from its eye corners' midpoint, along the corners' axis and its normal, after the Procrustes rotation is taken out, in eye widths, + toward image right / down for both eyes, the mean of the readable eyes (visibility >= 0.5); NaN with none. The eye-centred road mode's cue (§2) |
| `aim_place`, `aim_limit` | the camera's placement 0..1 (`aim.aim_placement`: the setup's aim score without its light part - frame, size, angle, roll) and the part that sets it (0-3), -1 with no face; NaN when it was not measured (a recording from before 3.6, whose missing columns read NaN: the aim watch then counts nothing). The aim watch's input (§2) |

**Quality states** (`engine.py`): LOST = no face, low detector score or < 50 % of the landmarks in
frame, or another face (below); TRACKING = face, head within ±40° of the camera (up to 55° on an
off-axis mount: the driver's usual yaw past 30° and the head within 20° of it - at 20° the LBW
drivers' big junction turns qualified and dragged the re-anchor windows), at least one
readable eye, a fresh gaze, enough light (and sharpness when configured); HEAD_ONLY = anything in
between.

**Another face** (`engine._other_face`): a face that jumps across the image from one face
frame to the next (> 0.15 frame widths) at a very different size (IOD < 0.6x or > 1.67x: a
passenger seen from the driver's camera is ~60 % smaller, a turned head shrinks the projected IOD
only by cos(yaw)) is not the driver: it counts as no face (no calibration, no gaze rules, FACE_LOST
after 4 s - the driver is not in view) until a face is back near the driver's last one.  A nearer
face that stays 3 s (someone took the driver's seat) or any face that stays 30 s is accepted and
the driver-change comparison runs on it.  At < 2 fps the test is off (a jump cannot be told from a
movement).  A camera bump moves the face at an unchanged size and is no other face.  On LBW the
first version (size or head-yaw change) flagged two fast head turns (FACE_LOST nuisance alerts);
the size-only test flags none.

**Driver-first re-acquisition** (the pipeline, `glue/mp_glue.c` `mp_pick_face`, shared by `pipeline.cc` and
`hil_host.c`; `tools/hil_twin.py` mirrors the state).  The detector runs only to acquire a face; it used to keep the
most confident face, so after the driver's track was lost a passenger could be picked and then tracked, and the
engine called that face "other" (no face) for up to 30 s.  Now, once a face has been tracked, a candidate farther than
`quality.other_face_box` = 0.15 frame widths from where the pipeline last tracked the face it kept and narrower than
(1 - `quality.other_face_iod_ratio`) = 0.6 x its width is skipped for `quality.other_face_accept_s` = 30 s; when
only such faces are found the best one goes to the engine (which calls it another face) but is not tracked, so the
detector runs again on the next frame (about 10 fps, the no-face rate) and picks the driver as soon as the driver's
face is found, even when the passenger scores higher.  Both conditions are needed: a camera bump moves the face at
the same size, a turned head shrinks it in place.  A nearer, larger face is never skipped (the engine's 3-s
`other_face_closer_s` handles a new driver).  The reference is pipeline-local (core 1) and live only for
`0 <= t - ref.t <= 30 s` on the frame clock, so the board and the twin pick the same face on the same frame; the
rule's numbers are set once at boot, before the pipeline task starts.  The bench (`lmcheck`, no frame time) runs
with the rule off.

**Smoothing and debouncing**: a causal median over ≤ 5 samples within 0.3 s (lag ≤ 150 ms);
zone hysteresis 2.5° (a zone is entered at its boundary and left only 2.5° outside it; the
current zone yields at once to a higher-priority zone); a glance ends after ≥ 100 ms on the road;
the last valid gaze is held through closures shorter than 500 ms.  Every duration uses the frame
timestamps; a frame's state holds over the interval ending at the frame.

**Camera-only policy** (`context.py`): without a linked phone the firmware and the live Python
camera frontend supply NaN for vehicle speed, yaw rate and local time. The engine uses
`vehicle.assumed_speed_kmh=50` as a fixed policy selector - calibration and all alert tiers remain
enabled - and the look-away budget `distraction.buffer_unknown_s` (3.5 s, whatever the assumed
speed). It is not a speed estimate. Unknown yaw permits
calibration but adds no turn/curve extension or sensor-derived lane-change grace. Unknown local
time disables the night multiplier. Trip/drive durations count powered monitoring time, not
measured vehicle movement. Face-loss/driver-change logic uses the existing unknown-speed path
(30-s face gap); monitoring never sleeps automatically because a missing face does not establish
that a car is parked. An explicit `sleep` command retains BOOT-button wake.

The portable engine also accepts a yaw rate (turn / curve extension, lane-change grace) for
replays and the parity suite; the firmware never supplies one.  `vehicle.assumed_speed_kmh` is
configurable; the documented policy uses 50.

## 2. Calibration (spec "Calibration")

`calibration.py`.  Stage 1 as specified: samples at ≤ 10 Hz while TRACKING, eyes open and
the camera-only context permits learning; a 1° 2-D histogram smoothed with a σ = 2° Gaussian; the road centre
is its peak (the mode), refined to the sample mean within 4° (sub-degree precision); the radius is
the 85th percentile of the distances inside the 15° main cluster, clamped to 8–15°; after
3 minutes without a pass the centre runs in low-confidence mode and the window slides.  Before
the pass the rules use a provisional centre — the install seed (`vehicle.seed_yaw_deg /
seed_pitch_deg`) or the running mode after 15 s — with the on-road zones widened by 5°.

**Ready within a minute** (the owner's requirement: detection ready ≤ 60 s after a face
appears, ~30 s typical, even when the driver keeps glancing around).  *Parked start:* with a
known speed the clock below starts at the face's first frame on which the calibration may learn
(`calib_ok`: ≥ 20 km/h, steady yaw), not at its first frame - a driver who sat 90 s at a known
0 km/h is calibrated on the drive (a Stage-1 pass ≥ 20 s after driving off), not locked on the
head pose at the first moving frame.  Without a speed the clock starts at the face's first frame.
With a known speed the other learners take the same gate (`calib_ok or not speed_known`), so a stop,
a crawling queue and the start and end of a trip never shape the calibration: the driver baselines
(open-eye EAR, neutral mouth, lower lid) sample only on `calib_ok` frames once the open-eye EAR has a
first estimate (until then at any speed, so SLEEP works from a parked start; a driver change clears it
and bootstraps again, a posture change empties the rings but keeps it), the posture reference takes no
head samples and its change clock resets below 20 km/h (a change counts once it has held 10 s at
speed), and zone learning ends a running fixation and stores none.  Camera-bump and driver-change
detection and the face-shape signature run at any speed.
Stage 1 passes — and `CALIBRATED` (the "detection ready" event; the firmware's sound on it is off
by default, `alerts.calib_done_beep`) fires — on the first of:

* an **early pass** after `min_collect_s` = 20 qualifying seconds when ≥ 80 % of the samples lie
  within 15° of the mode **and** the mode is stable: the modes of the older and of the newer half
  of the samples both lie within 3° of it (a driver who looked at the phone or out of a side
  window first and at the road later is calibrated on neither half alone);
* the spec's pass after 60 qualifying seconds with ≥ 70 %;
* the **deadline**: 55 s after the face appeared (wall time), a stable mode holding ≥ 65 % - a
  *tentative* pass when it holds < 80 %;
* the **guaranteed pass** (`calibration.ready_force_s` = 55 s after the face appeared, on any
  frame, qualifying or not): with ≥ 3 gaze samples the densest road-like mode of the collection
  (the phone / lap rejection below applies), otherwise - the eyes were never readable - the
  median head pose of the face frames (2 Hz, `CALIBRATED` detail `head`).  Both are *tentative*.

**A tentative centre detects conservatively and tightens smoothly.**  Its confidence starts at 0
and ramps to 1 over `confidence_ramp_s` = 30 qualifying seconds once the full collection confirms
it (the confirmation re-runs Stage 1 every check interval until it passes; a centre the collection
never confirms by `max_collect_s` logs `CALIBRATION_LOW_CONFIDENCE` once and stays conservative).
With confidence c: the on-road zones are widened by a further 5° × (1 − c), the D1 budget is
multiplied by 1 + 2 × (1 − c), VATS and the phone pattern stay silent until the centre is
confirmed, and a LONG_GLANCE sounds while tentative only if the gaze was on the road ≥ 50 % of the
last 30 s (a driver whose "road" is wrong would read off-road most of the time).  A tentative
centre the re-anchor check finds within the road radius is confirmed too; a bump or a re-lock
replaces it at once.  `CALIBRATED` still fires exactly once per epoch, at the first pass (detail
`stage1`, `tentative` or `head`); every later centre move is a `RECENTRED`.

**Plausibility: a phone is never the road.**  Looking down lowers the lids and the head.  When a
cluster ≥ 8° ABOVE the dominant one holds ≥ 20 % of the samples and has ≥ 8 % more open eyes or a
head ≥ 6° higher, the dominant cluster is a phone / the lap and the road is learned from the
samples above it (`_candidates`).  **Confirmation:** an early pass keeps collecting; at 60
qualifying seconds the full Stage 1 runs again on the whole collection and the centre moves to its
mode (`RECENTRED` detail `confirm`; a 20-s mode is ~1-2° off).  Until then the on-road zones stay
widened by 5° (`calibration.widen_until_confirmed`; on LBW this alone removed 2 of 18 audible alerts).

**Before ready nothing sounds but the eye-closure rules** (MICROSLEEP / SLEEP / UNRESPONSIVE and the
fatigue hold that follows a microsleep): they need no road centre, and they themselves wait for the
driver's open-eye baseline (≥ 10 one-hertz samples, ~10-15 s) and use the onset classification of
§5, so a look down cannot pass for a closure; a critical alert raised before ready clears on open
eyes alone (no gaze can be judged yet).  FACE_LOST (the no-face alert needs no gaze) sounds before
ready too.  Distraction warnings, advisories and MONITORING_LIMITED are logged but silent until
ready - before it the zones rest on a provisional centre, which is exactly what produced the old
warm-up's nuisance glances.  After ready, the rest
of the spec's 60-s warm-up keeps its rule (Tier 3, and of Tiers 1 / 2 only LONG_GLANCE, FACE_LOST
and the fatigue warnings; zones widened).  A manual
recalibration and a driver change start a new epoch (ready again, one more `CALIBRATED`); a
re-anchor, a camera bump, a posture change or a Stage 1 re-opened after a large posture change
never do (they log `RECENTRED`).

Measured on LBW (75 sessions recorded at junctions - long sideways looks are the norm there):
ready after the face appeared median 82.6 → 46.2 s, p90 108 → 55.6 s; ready ≤ 60 s (wall time) in
73 of 75 sessions, and the other two are recording gaps, not the engine: no frame exists between
55 and 60 s (Subject01_2 has a 144-s gap, Subject07_1 jumps from 36.0 to 60.4 s) and both are ready
at the first frame after the deadline - with frames, 100 %.  31 sessions pass tentatively.  The
road-centre error at 60 s after the face is median 1.45°, p90 4.28°; the six worst (11-33°:
Subject07_1, 15_1, 17_3, 07_3, 01_3, 14_2) are locks on junction looks, which the conservative
period kept silent (no alert in their first minutes) and the re-lock / re-anchoring corrected; at
session end the error is median 0.61°, p90 1.59°.  Audible
alerts fell 1.99 → 1.86 / h, engine errors stayed 3 (0.40 / h).  Variants measured: the deadline
alone (share 0.65, no forced pass) 69 % ≤ 60 s; deadline share 0.55 locked one session on a 25°-off
junction look (one more engine error); without the on-road share gate two label-uncertain
LONG_GLANCEs during tentative periods (1.99 / h); a 30-s tentative re-check 1.99 / h.  Steady
synthetic driving is ready at 24 s at 8, 15 and 20 fps; looking around for the whole first minute
(mirrors, side windows, cluster) is ready by 55 s, silent, its later 3.5-s glances detected and its
centre < 2° off once confirmed; 70 % of the first minute on the phone is learned on the road above
it; a driver whose eyes are never readable gets the head-pose centre at 55 s
(`tests/test_edge_cases.py` `TestGuaranteedReadiness`).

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
* **Camera bump / re-aim**.  Re-projecting real LBW landmarks
  through a rotated pinhole camera shows that a camera rotation only translates the face's image:
  10° of camera yaw move the face 10° of focal length while the landmark head pose changes < 1°
  and the face size < 4 %; the gaze network's camera-frame read follows only ~40 % of a yaw
  rotation and ~0 % of a pitch one, so a head-pose test (a ≥ 6° shift) could never fire on a
  real bump.  The test: the 3-s medians of the face position against the preceding 30 s; a
  shift ≥ 4° of focal length at an unchanged size (IOD within 10 %) and head pose (within 6°), held
  3 s, is a `CAMERA_BUMP` (a seat slide looks the same and is handled the same).  The re-anchor
  window restarts on post-bump samples, the on-road zones stay widened by 5° meanwhile, and after
  15 qualifying seconds the centre re-locks on the window's mode at any distance (`RECENTRED`
  detail `bump`).  Synthetic bumps (10° yaw with a 100 % / 40 % gaze follow, 8° pitch): detected
  after 4 s, re-locked after 20 s (gaze follows 100 %) / 35 s (40 %), no audible alert.  Before ready a bump restarts Stage 1.
* **A wrong lock is re-locked.**  A big jump of the window's mode (beyond the road radius, no
  posture change) that two re-anchor checks in a row (15 s apart) agree on re-locks the centre (`RECENTRED` detail `relock`) - a long junction look learned at the start is
  corrected.  A move DOWN to lowered lids or a lowered head (a phone, the lap) is never a re-lock:
  three minutes on the phone at a stop leave the centre where it was (`tests/test_edge_cases.py`).
* **No jumps.**  A drift / posture re-anchor glides the centre to its new place at ≤ 1°/s
  instead of moving it at once (a wrong centre - bump, re-lock - still moves at once).
* **Driver change**: a face gap of ≥ 30 s (5 s when a known speed - the phone's - shows the car
  stopped, < 10 km/h, during the gap), or an accepted other face (§1), then 8 s of the new face compared with the old one: IOD change > 25 % (seat), face-box
  shift > 0.15 frame widths (position) or signature distance > 4.0 (face) → `DRIVER_CHANGE`,
  everything restarts: a fresh calibration for the new driver (still only one).
* **Baselines learned within the minute**: the open-eye EAR (p90), the lower lid and the neutral
  mouth (medians) from ≥ 10 one-hertz on-road frontal samples; "frontal" is relative to the
  driver's resting head yaw only when that rests past 20° (an off-axis mount still learns them;
  relative to a 12° resting yaw it once read a turned head as frontal and its signature as a
  different driver - LBW Subject06_3); the resting head
  pose from the Stage-1 samples after 3 s.

**Edge cases** (each a stream in `tests/parity_streams.py`, asserted in `tests/test_edge_cases.py`
and replayed through the C engine): mirror / cluster / phone glances during calibration (ready
≤ 60 s, centre < 2° off, silent); distracted from the start - 70 % of the first 50 s on a phone held
low (the road above it is learned); an 18-s junction look at the start (corrected, no late alert);
a 45° off-axis mount (ready, infotainment glance detected); glasses glare (10 % of frames read the
eyes shut: no closure alert); a hand / cup over the face during calibration; the face lost 20 s
during calibration and 12 s later (no driver change, a FACE_LOST for each: no road centre is needed); a passenger's face picked
while the driver looks away (no distraction alert from the passenger, FACE_LOST for the absent
driver); the passenger first, then the driver (driver change, calibrated on the driver); tunnels
and sun flicker with a 15 % EAR drop (silent); a mirrored camera (`vehicle.camera_mirrored`);
15 → 5 → 20 fps with jitter and 5 % dropped frames (the microsleep and the glance detected);
3 minutes at a stop on the phone (centre unmoved); drowsy from the start (fatigue reaches DROWSY:
the learned baselines are capped, §6); a camera bump (above); looking around for the whole first
minute at 8 / 15 / 20 fps, with a 12-s stare while still tentative (detected); the phone for most
of the first minute at 15 / 20 fps; eyes never readable (head-pose centre).
* **Eye-centred road mode** (`road_mode`, `calibration.eyes_*`; **off by default**, `eyes_weight` 1).
  A driver looking at the road holds the pupils near the middle of the eyes with the head facing the
  same way; glances turn the eyes in the head first.  A Stage-1 / re-anchor sample is eyes-centred when
  its `iris_x` / `iris_y` lie within `eyes_centred_x` / `_y` (0.05 / 0.05 eye widths) of a population
  reference for its head pose: x = -0.0013 - 0.0056 x head yaw, y = -0.0943 + 0.0090 x head pitch
  (pooled fit on LBW's road-labelled frames; the head-frame offsets still track the head pose, corr
  -0.83 / +0.87 across sessions, because the face model's iris depth leaves part of the rotation in
  them).  A driver's own median would only restate the gaze mode (the eyes' most common place is the
  road's), so the reference is fixed.  On: eyes-centred samples count `eyes_weight` in the histogram
  (the others' count grid plus the weight times theirs) and in the refinement mean; when at least 10
  and `eyes_min_share` (25 %) of the samples are eyes-centred and their own mode is confident and more
  than `eyes_agree_deg` (4°) from the weighted one, that mode wins and the early pass waits (the
  deadline and the 60-s pass as before).  The phone guard runs first on the plain mode, unchanged.
  Without pupils (old CSVs, unreadable eyes) or with `eyes_weight` 1 the calibration is the plain one
  bit for bit.  Evidence (`tools/eyes_centred_eval.py`, `artifacts/eyes_centred_eval*.json`, 75 LBW
  sessions): with the reference fitted on the other subjects (4 folds), 78 % of road frames and 24 %
  of looks more than 15° off read eyes-centred.  The replay against the plain calibration, 13
  settings: every one lowers the tracking error (mean 1.18 → 1.10°, p90 2.17 → 2.10° at weight 2) and
  the median ready time (46.2 → 45.4 s) and halves the worst centre error at 60 s (33 → 16°), but the
  final centre error is slightly worse (mean 0.74 → 0.76°, p90 1.59 → 1.68°).  The bar was "no metric
  worse", so it ships off.  LBW has no screen watched with the eyes alone, the case it targets
  (`tests/test_engine.py` streams).
* **Aim watch** (`aim_watch.py`, `aim.watch_*`; spec "Re-aim").  On every face frame with the head
  within 15° of the resting pose (when known) and learning allowed (`calib_ok`, or any speed without
  one), `aim_place` below `watch_bad_score` 0.50 is a bad frame, from `watch_ok_score` 0.60 a good one
  (AIM_LIMITS §5: no unreliable placement reaches 0.60, reliable off-axis mounts score 0.55-0.65); the
  armed no-face state at speed is bad too, on a frame whose placement was measured (`aim_limit` -1),
  so a camera aimed away from the start is flagged while a recording from before 3.6 (NaN on every
  frame) replays with its old events.  Leaky buckets: 120 bad seconds less the good and neutral
  ones raise `CAMERA_AIM` (tier 1: the chime on the phone and in the tier sound mode, the no-face rhythm
  once in the typed mode, as every audible event has its kind's rhythm; detail the part that limited
  most) and `aim_state` 2; 120
  good seconds less the bad ones give `aim_state` 1.  It sounds during the warm-up, before ready and
  with the face out of view (it is about the camera, not the gaze); the advisory repeat limit, mute and
  shadow mode apply.  It restarts at every trip, driver change and recalibration.  The firmware keeps
  the camera's flag in NVS (`aim_flag.c`, STATUS bit 7, also at boot and while paused) until `aim_state`
  turns 1 or an aiming stream that was on stops; that stop also recalibrates, in the engine's own task.
  `dms_core_aim_watch` gives the buckets and the state to the board's 10-s status line.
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
* **D1** attention buffer: B = 3.5 s at ≥ 50 km/h (EU ADDW's limit), 6 s at 20–50 km/h, logging
  only below 20, 3.5 s while no speed source reports (`distraction.buffer_unknown_s`); Low / High
  sensitivity ×1.15 / ×0.85 with Low capped at 4.0 s (highway and unknown speed) / 6 s.  Drain
  1.0× (mirrors and cluster after 1.5 s of grace; centre stack, passenger, other), 1.25× lap,
  1.25× far lateral (1.5 s of grace when it looks like a shoulder check: a > 100°/s head turn, a
  mirror glance within 3 s, or a lane-change yaw pulse).  Refill 1 s/s after 100 ms on the road.
  `LONG_GLANCE` fires when the buffer empties while the gaze is still off the road; the next one
  only after a refill to 50 % - and one within `distraction.realert_min_s` = 15 s of the last
  LONG_GLANCE that sounded is logged without sound (it still arms D4 and counts toward the
  repeat line exactly as if voiced).  A face lost right after a fast head turn counts as a
  far-lateral look back for the gaze; its LONG_GLANCE is logged without sound (out of view only
  the no-face alert starts).
* **D2** VATS: ≥ 10 s of non-driving gaze in the last 30 s (mirrors and cluster never count);
  logged without sound (same meaning) within `distraction.vats_after_glance_s` = 30 s of a
  LONG_GLANCE that sounded.
* **D3** phone pattern: three lap glances of ≥ 1 s within 30 s at ≥ 20 km/h → advisory, once per
  10 min.
* **No face** (an addition, `engine.py`, `alert_manager.py`): the driver's face out of view
  (`quality` LOST; HEAD_ONLY counts as in view, a passenger's face alone as no face) - turned
  around, slumped, out of the seat, a hand or visor over the lens, the camera knocked or aimed
  wrong.  The user's rule: it sounds only while the phone reports the car moving, and never
  without a phone.
  - *Moving* is a latch: set once a known speed ≥ `context.stationary_kmh` = 10 km/h (exactly 10
    counts) has held `alerts.no_face_move_hold_s` = 3 s with `alerts.no_face_move_readings` = 3 different
    values, or `alerts.no_face_move_hold_max_s` = 6 s whatever the values; cleared by a known stop (`stopped`:
    < 10 km/h for 3 s), by the speed unknown for `alerts.no_face_unknown_s` = 3 s, by a stream gap or a reset.
    Every path that clears it, and a speed under 10 km/h or unknown before it is set, resets the start hold.  An
    assumed speed never sets it.  A GPS spike of one fix reaches the engine for up to about 2.9 s (the phone
    re-sends a drive row up to 2 s old, the dashcam holds a STATE's speed until the next one) and two fixes for
    about 4 s, so neither starts it; a real pull-away changes the speed every fix and counts about 3 s after it
    first reaches 10 km/h, a steady value (a phone reconnecting at a cruise) after 6 s.  The stop holds keep GPS
    jitter at 10 km/h and single frames without a speed from restarting the alert; after a real stop the alert
    can play one more burst.  The sound and FACE_LOST's `audible` also need `alert_ok` (20 km/h, off below 15 km/h
    for 2 s), so the alert stays silent while the car moves slowly; the slump escalation needs only the latch.
  - *Armed* (kept until the engine resets; FACE_LOST and stream gaps do not clear it): the face
    in view `quality.face_lost_arm_s` = 5 s in a row, or the car moving
    `quality.face_unseen_arm_s` = 30 s in total (a face never seen: the camera aimed wrong).  No
    road centre is needed.
  - *The absence clock* `face_gone_s`: a counted frame out of view adds its `dt`; the first of a run (after a
    frame in view, a stream gap, a frame that cannot be judged or the stream start) adds at most
    `timing.single_sample_s` = 0.5 s, so one frame after a gap never proves seconds of absence.  Only a *return
    frame* counts as back: in view, facing the road (the quality step's camera-relative yaw test, and |yaw| <
    `quality.lost_turn_yaw_deg` = 35° from the head centre or, before one, from `yaw_ema`), the eyes not closed,
    and not HEAD_ONLY with the pitch `drowsiness.nod_drop_deg` = 15° or more below the centre or, before one,
    `pitch_ema` (a slow average updated like `yaw_ema`).  The absence ends after `quality.face_back_s` = 1 s of
    return frames in a row (the first counts at most 0.5 s); any other frame in view (a profile turned away, a
    slumped head, closed eyes) holds the clock and breaks a return.  So a single in-view frame (flicker, glare, a
    hand) neither ends an absence nor stops the sound, a driver in sunglasses facing the road ends one before
    calibration too, and a driver turned to the back seat in view does not.  While the clock is under
    `quality.face_drain_below_s` = 1 s (and `face_lost_s`), each return frame also takes off
    `quality.face_drain_rate` = 0.5 x min(`dt`, 0.5 s), so short misses of a present driver (a hand, glare) do not
    add up (under the floor the clock grows only while more than 1/3 of the frames are out of view); from 1 s on a
    return only holds the clock, so a real absence alerts at most 1 s later than without the drain.  A faster
    drain, or one past 1 s, delayed the alert for real look-aways on 100-Driver (§8 "No-face false alerts").
  - *A picture too dark or too bright* (`scene_luma` below `quality.blind_luma_lo` = 20 or above
    `blind_luma_hi` = 235): a frame with no face found cannot be judged unless the absence is *judged* - a face
    was found and rejected during it (another face, a low score, out of frame), or the last frame in view, at
    most `quality.blind_onset_s` = 1 s before, was not facing the road, turning at `lost_turn_speed_dps` = 60°/s
    or more, dropped, or TRACKING with the eyes closed `quality.slump_closure_s` = 0.3 s, or had the face in view
    `quality.blind_cover_seen_s` = 2 s in a picture inside the limits (a covered or knocked camera).  A frame that
    cannot be judged neither adds to the clock nor counts as back; it holds the clock and every absence flag and
    never ends an absence, so a sounding alert keeps sounding, and a slump before an underpass escalates once
    the picture can be judged again.  An absence judged by a turn alone (the last view, at most
    `blind_onset_s` before, not facing the road or turning fast, with no dropped head or closure, and no face
    found and rejected since) ends after `quality.blind_turn_s` = 15 s in a row of frames with no face in such a
    picture (any in-view frame, lit frame or rejected face breaks the run): a driver who looked back and faced
    the road again may not be found again in the dark, and the alert would otherwise sound until the face is.
    The turn wins over a cover: a last view lit after `blind_cover_seen_s` with a turn on it is bounded, since
    a palm over the lens shows no turn on the last view.  A slump, a cover with no turn on the last view and a
    rejected face are never bounded.  So a cabin too dark for the camera (no illuminator) or the sun in the lens does not
    beep every 5 s for the whole drive, while a turn away, a slump or a covered lens still alerts.  20
    is `quality.min_brightness`, the floor for reading the eyes; the limits are whole-frame means (a face-region
    mean would read a turned head's dark hair as dark) and are not yet measured on the board in darkness.
  - `FACE_LOST` (tier 2) is logged once per absence when the armed clock reaches
    `quality.face_lost_s` = 4 s, audible only while moving; if it was silent and moving starts
    later in the same absence, one more, audible, is logged (also on a frame that cannot be judged: the events
    follow the sound).  It sounds in the warm-up and before ready.
  - The engine's sound `no_face` (`SOUND_NO_FACE` = 4) plays while the armed clock is ≥ 4 s and
    the car is moving: two 200-ms beeps 200 ms apart every 5 s, no time cap.  It stops on the
    first frame the absence has ended or moving has ended; once stopped it starts again no sooner
    than `alerts.no_face_restart_s` = 5 s.  Output priority: critical, no face, warning.
  - No tier-1 or tier-2 alert starts while the face is out of view except FACE_LOST: LONG_GLANCE
    and VATS (also the look-back glance), PHONE_HANDHELD, the fatigue repeats and chimes are logged
    with `audible` 0 and arm nothing.  Tier 3 is never muted by this.
  - *Slump*: an absence whose first counted frame comes within `quality.lost_turn_window_s` = 0.6 s of a frame
    with the eyes closed for `quality.slump_closure_s` = 0.3 s or more (no yaw test: a head that falls sideways
    is still a slump; a blink during a head turn is not), or with the head pitched `drowsiness.nod_drop_deg` =
    15° or more below its resting pose and not turned aside (yaw < `quality.lost_turn_yaw_deg` = 35°; both need
    the head centre), escalates once the clock reaches `quality.slump_escalate_s` = 9 s while moving to
    `UNRESPONSIVE` detail `no_return` (critical, audible, a clip), once per absence.  The closure rules need
    TRACKING frames and 1.5 s with the head going down, so a head that drops out of view quickly gets no
    MICROSLEEP; this covers it.  Other long absences do not escalate (a knocked camera would otherwise alarm for
    the rest of the drive).
  - *Moving needs a live phone*: with `phone_live` 0 (no phone, a disconnect, or the primary's
    STATEs past their 3-s TTL) moving ends on that frame and cannot start, although the speed
    context keeps the phone's last speed for 10 s (`BLE_STATE_FRESH_MS`, for the other rules).  So
    once the phone is gone nothing out of view sounds: no no-face sound, FACE_LOST logged silent,
    no slump escalation (`slump_phone_stopped`: the STATEs stop and a slump follows 2 s later;
    `face_gone_phone_dropped`: a clean disconnect ends the sound on that frame, not 3 s later).
    A critical already sounding keeps the critical rules.
  - On the device the no-face alert sounds only through a live phone link (the primary link, its
    last STATE within its TTL): with no phone, or one whose STATEs stopped, it is silent on both
    outputs (`docs/BLE_PROTOCOL.md` §5).  A phone that is
    live but cannot play hands it to the buzzer.  The engine's `phone_live` input is the same
    test, so the link and the engine agree on when a phone is live.
  - Fast head turns that lose the face are also a look back (D1); `MONITORING_LIMITED` stays the
    10-s advisory for a camera that never sees a usable face.
* **D4** (in the alert manager): no forward-road gaze within `distraction.unresponsive_s` = 5 s
  of a D1 / D2 warning (voiced or quiet) → `UNRESPONSIVE` detail `no_return`
  (critical; `t_start` = the warning).  While the face is out of view D4 holds (it fires on the
  first frame the face is back if the gaze is still off the road); when the no-face sound is wanted
  (the armed clock at 4 s while moving) the pending D4 and the distraction warning end - the no-face
  alert takes over.  An absence of `alerts.face_gone_stop_s` = 30 s drops the pending D4,
  whatever the speed meanwhile, so it never fires minutes later on the driver getting back in:
  moving with a live phone the hand-over ends it at 4 s, so a hold that long means the car never
  moved (the driver left, `glance_then_left`) or no live phone gave a speed - a speed the gone
  phone left held, or one known before a disconnect early in the absence, proves nothing about
  now (`glance_phone_stopped_left`, `glance_gone_phone_dropped`).  The critical stand-down keeps
  its own rule (below).  Only a return to the road of ≥
  `distraction.unresponsive_return_s` = 2 s cancels it (Euro NCAP: a return of ≥ 2 s ends a
  glance sequence): three 4-s looks with 1.5-s returns at 100 km/h reach D4 during the second
  look, where a 3.5-s budget, the 50 % re-arm and the 15-s re-alert gap would otherwise leave one
  beep for the whole pattern.  A known stop (below) cancels it too.
* Logged only: glances > 2 s (per zone), eyes-off-road and non-driving shares, mirror checks per
  minute, percent road centre + gaze SD (`GAZE_CONCENTRATION`), no scanning for 15 s.

**Low frame rates** (an addition for slow cameras; the board runs at ~18-22 fps).  An off-road sample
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
* **Looking down is not eyes closed**.  *Why a simple gate fails:* the 2.x gate
  ("gaze or head ≥ 15° below centre → openness < 0.15 for 1.5 s") failed three ways.  (a) Its
  evidence was missing when it mattered: the gaze network reads vertical gaze at a gain of
  0.1-0.3 (LBW; on 100-Driver look-down clips -8° for heads 30° down), eyes-only looks barely move
  the head, there was no evidence before the road centre existed, and the last gaze was only
  updated on open eyes.  (b) When it fired it still let deep lids count: a quarter of 100-Driver
  look-down frames read openness < 0.08, so 1.5 s of phone looking became a MICROSLEEP.  (c) While
  "closed", the gaze was void, so a long phone look was neither distraction nor reliably a
  closure.  Per-frame on 100-Driver (93 driver-sessions, per-driver baselines from their own
  drive-safe frames), the old rule called 34 % of look-down and 18-34 % of texting frames closed;
  in end-to-end replays 34 % of look-down clips and 29-31 % of texting clips raised a closure alert.
  *Signals measured* (low-openness frames, closed vs looking down, AUC): head pitch below the
  resting pose 0.95, lower-lid drop 0.87, current gaze pitch 0.80 (the network reads closed eyes as
  down too), iris 0.79, MediaPipe's own eyeBlink blendshape no separation (0.53 vs 0.52).
  *The new rule:* look-down evidence on a frame = the lower lid ≥ 0.012 eye widths below the
  driver's on-road median, or the head ≥ 8° below its resting pitch, or the last open-eye gaze
  ≥ 15° below the centre (≤ 1 s old) - the last two vetoed by a lower lid RAISED ≥ 0.03 (closing
  lids; sleep frames median -0.040).  A low-lid episode (openness < 0.3) is classified at the end
  of its 0.5-s onset window: with evidence on ≥ half of its frames it is a LOOK DOWN (`eyes_lowered`:
  no closure, no blink, no PERCLOS; the gaze comes from the head and the lids - the eyes look below
  the head by ~30° × (1 − openness / 0.6) - so a long look is a lap / cluster distraction: D1,
  D3, D4), else a CLOSURE that stays one even if the head drops afterwards (nodding off: lids close
  first, the head follows; looking down: eyes, lids and head go together).  A look-down episode
  whose evidence ends for 0.5 s while the lids stay low becomes a closure.  The closure clock
  counts only confirmed closures (the onset of a look down never feeds the nod rule).
  *With an eye-closure probability* (`closed_p_r/l`, NaN = absent; the more open eye's value; the
  real source is esp-eyestate's eye head, P = sigmoid(2 × output[42]) of `eye_landmarks_compact`):
  closed at p ≥ 0.5 (open below 0.3; a PERCLOS-grade "deep" frame at p ≥ 0.6) when the EAR agrees
  (openness < 0.6 - a model glitch on an open eye cannot start a closure); while looking down the
  model decides alone at p ≥ 0.7 (open below 0.5; the lids are low anyway) and F1 counts from
  1.5 s.  Tuned on 100-Driver with the real head (§8).  Without the input (NaN) the landmark rule
  above applies.
  *Not separable from landmarks alone:* lids and head going down together with the lower lid NOT
  raised (an eyes-closed slump that looks like a look down) gives a distraction alert (lap budget
  2.8 s, D4 escalation) instead of a microsleep - the eye-closure probability resolves it.
  Closure rules need the open-eye baseline (≥ 10 samples): before it nothing is judged.
* **F1** MICROSLEEP ≥ 1 s (audible at ≥ 20 km/h), **F2** SLEEP ≥ 3 s, **F3** UNRESPONSIVE ≥ 6 s
  closed or no on-road gaze 3 s after a critical alert (with the eyes open), **F4** two F1 in
  10 min → REPEAT_MICROSLEEP and fatigue forced to Severe; a single F1 holds fatigue ≥ Drowsy for
  15 min; a head nod with ≥ 0.5 s of closed eyes is a microsleep (spec: "nod + closure = alert").
  *Addition* (LBW-measured): F1–F3 need ≥ 50 % of the closure's frames ≥ 80 % closed — the first
  draft raised 18 microsleeps on the awake LBW drivers, all squints (openness hovering 0.2–0.45);
  the rule removed every one of them.  At a frame period > 0.25 s a closure needs three consecutive
  closed frames.
* **PERCLOS** (P80, 60 s) over tracked, not-looking-down time; reported only at ≥ 4 fps (12
  samples a minute are noise).  Only closures lasting ≥ 0.25 s count (ordinary blinks and
  one-frame dropouts are excluded - one of the P80 variants the spec lists): with glasses glare
  reading both eyes shut on 5 % of the frames, the blink-inclusive PERCLOS raised FATIGUE_EARLY at
  8 and 10 fps once the score ran from the first minute.  **Blinks** (onset/offset), long blinks ≥ 0.5 s, mean duration.
* **Yawn**: mouth openness ≥ 2.5× neutral (neutral floored at 0.2 — a closed mouth's gap is ~0)
  held ≥ 2 s and ≤ 12 s with a slow opening and closing (≥ 0.25 s, checked at ≥ 10 fps); talking
  rejected by ≥ 3 openness reversals per second (at ≥ 12 fps); laughing rejected by mouth corners
  ≥ 12 % wider than neutral during the opening; a covered yawn (head tilted back ≥ 10°, squinting
  eyes, 2 s) counts half.
* **Head nod**: head pitch ≥ 15° below the resting pose reached within 1 s with the eyes < 0.5
  open, then an upward speed > 30°/s (measured over ≥ 0.1 s — frame-to-frame landmark jitter at
  30–100 fps reads as 50°/s) within 2 s, recovering at least half the drop.

## 6. Fatigue score (spec "Fatigue score")

The score is active from detection ready on, scored against population baselines (PERCLOS
0.02 without ordinary blinks, 1 long blink / min, 0.25-s blinks, 0.5 nods / 10 min, 0.5 yawns /
15 min) until the 10-minute personal baseline is learned; the learned baselines are capped
(PERCLOS 0.05, 2 long blinks / min,
0.35 s, 1 nod, 1 yawn) so a driver drowsy from the start is not learned as "normal" (a 13-minute
drive with PERCLOS ~0.25 from the first minute reaches DROWSY, score 66; before: ALERT, score 4.5 -
the learning hid it).

`fatigue.py` as specified: the personal baselines are set by the first 10 minutes of driving at
≥ 20 km/h (camera only: at the policy speed); every minute six sub-scores ramp linearly from the baseline to their targets
(PERCLOS 0.15, 3 long blinks / min, 1.5× blink duration, 2 nods / 10 min, 3 yawns / 15 min, scanning
dispersion at 50 % of baseline) with weights .30 / .20 / .15 / .15 / .10 / .10; ×1.15 on trips over
2 h; ×1.15 at night (00:00-06:00), which needs the local time: on the device only while a linked
phone supplies it.
The three eye-closure rows (PERCLOS, long blinks, blink duration: .65 together) share their weight:
a closure row that cannot be measured hands its weight to the closure rows that can.  Below 15 fps
the two blink-duration rows drop out and PERCLOS (reported down to 4 fps) carries all .65, so the
same eye closures score the same at 5 and at 30 fps (the scenario battery's 5-min drowsy blinking
reaches the Drowsy warning at every rate from 5 to 30 fps; with the rows' weight spread over nods
and yawns instead, PERCLOS alone could not pass 54.5 and the drive stayed at the silent Early
level below 20 fps).  Any other unmeasurable signal's weight is spread over the rest.  Levels
40 / 60 / 80 → Early (logged, silent) once per 20 min, warning every 5 min, warning every 2 min.

## 7. Alert policy (spec "Alert policy")

`alert_manager.py` (before detection is ready only the eye-closure rules sound, §2): four logical
tiers — 0 log, 1 advisory, 2 warning, 3 critical. The firmware's sound follows the event kind by
default (`device.alert_sounds` 1: looking away, a double pip every 1.8 s; drowsy, four pips every
0.9 s; eyes closed / no response; unsafe behaviour, three pips every 2.0 s; `main/alert_sounds.c`):
an advisory plays once, a warning repeats until it clears, a critical alert escalates every 2 s
(Euro NCAP: sleep warnings more urgent than distraction warnings); with `device.alert_sounds` 0
tier 1 is one 150-ms beep, tier 2 a double beep every 1 s, tier 3 fast beeping that steps from 2.5
to 10 beeps/s every 2 s.  The no-face alert is the same in both modes: two 200-ms beeps 200 ms
apart every 5 s (a soft A6 / F#6 pair on a passive buzzer) - sparse and calm, since it can last
minutes; it differs from the tier-2 warning by cadence (5 s against 1 s), beep length and gap.  A connected
phone plays every alert, critical ones included, while it acknowledges each one within
`device.ble_ack_ms` (750 ms; a critical alert within 400 ms) and keeps sending (a confirmed alert
whose phone goes quiet for 3 s, 1.5 s for a critical, goes to the buzzer); else the buzzer plays it.
The buzzer is the fallback, never a second speaker, unless the driver turns on "Also beep on DashPal"
(`docs/BLE_PROTOCOL.md` §5).  The built-in LED is solid while a tier sounds and for 1.5 s after a
one-shot. The precise event and tier appear on USB, in the flash logs and on the phone. A
distraction warning clears when gaze returns to the road and sounds at most
`alerts.warning_max_s` = 10 s (D4 keeps its own deadline); critical clears after eyes open and
on-road for 1 s. Warning/critical events request clips. `FATIGUE_EARLY`, `REPEATED_DISTRACTION`
and `MONITORING_LIMITED` (10 s without a usable face) are logged and reported but never sounded.
The detection-ready sound on `CALIBRATED` is off by default (`alerts.calib_done_beep` = false).
BOOT short press tags the last alert; hold 3 s to recalibrate.

**Critical stand-down**: a critical stops - logged as `CRITICAL_STAND_DOWN` (tier 0, detail
`face_gone`, value = seconds gone, `t_start` = when the face went) - once the face has been gone
`alerts.face_gone_stop_s` = 30 s with the speed unknown or known < 10 km/h the whole time (a
driver who left the car with a critical running, or a camera still powered after parking).  A known speed ≥ 10 km/h at any moment of the absence disables it
for that absence (a slumped driver at speed keeps the alarm, also if the phone link drops later).
It applies to a critical started with the face in view and to a slump escalation; a critical voiced
out of view otherwise never starts (the no-face rule).  Without a phone a driver who leaves the car
hears nothing: FACE_LOST is logged silent and nothing escalates.

**Speed context** (`context.py`).  Without a speed source the camera-only policy keeps every
gate open (assumed 50 km/h) even when the car is parked.  The phone sends its speed only during a
recorded drive, from a fix at most 2 s old whose speed accuracy is ≤ 2 m/s; otherwise the speed
is unknown.  With the phone's speed: Tier 1 / 2 (`alert_ok`) sound from 20 km/h and keep sounding
until the speed has stayed below `context.alert_off_kmh` = 15 km/h for `context.alert_off_hold_s`
= 2 s (hysteresis); Tier 3 sounds at any speed (`context.critical_min_speed_kmh` = 0), except
MICROSLEEP, which sounds with the warnings (`alert_ok`: from 20 km/h until below 15 km/h for 2 s),
so below that gate an eye closure first sounds at 3 s as SLEEP (pinned by `test_closure_at_12_kmh_sounds_sleep_not_microsleep`, and in the C engine
by the parity stream `closure(3.5, 0.02, 12.0)`); a known speed < 10 km/h for
`context.stop_hold_s` = 3 s (`stopped`; an unknown speed never counts) ends a running distraction
warning and a pending D4.  The firmware holds the last speed 10 s after the link drops, then NaN.
The RoadWise app scores DashPal events only at 10 mph (16.09 km/h) or more, and only those with
the EVENT `audible` bit, so an alarm below 16 km/h costs no points and an event the speed gates
kept silent is never scored.  The bit ignores `mute` and `shadow_mode`, so an alert they kept
silent is still scored.
`shadow_mode` computes and logs detections while keeping the buzzer silent; `mute` /
`unmute` silence and restore the buzzer and LED alert indication. `audible` counts what the buzzer
sounded (or would have, in shadow mode). No sensor or button press is interpreted as vehicle motion.

The trip summary has counts per event type, the longest glance, eyes-off-road shares, mirror
checks per minute, per-zone time, the fatigue timeline and an attention score
(100 − (5 × distraction warnings + 15 × critical alerts + 2 × glances > 2 s) per hour).

## 8. Measured behaviour

**Edge cases** (`tests/test_edge_cases.py`): looking down vs closed at 8 / 15 / 20 fps with and
without an eye-closure probability, a probability glitch on open eyes, readiness ≤ 60 s and once per
epoch, nothing but closures before ready, no closure alert before the eye baseline, every
calibration edge case of §2 and the guaranteed readiness (looking around or on the phone for the
first minute, eyes never readable).

**Rule edges** (`tests/test_engine.py`, 145 tests): 3.49 / 3.51 s glances at 100 fps, the 1.5-s
mirror grace (4.99 / 5.01 s), lap 2.79 / 2.81 s, far lateral 2.79 / 2.81 s, shoulder check (with
and without the grace), city 5.99 / 6.01 s, Low sensitivity cap 3.99 / 4.01 s, blink hold-through,
50-ms returns, re-arm at 50 %, the 15-s re-alert, VATS (and a quiet VATS that still arms D4),
phone pattern, D4 at 5 s, D4 through 1.5-s returns (three 4-s looks at 100 km/h), the 10-s warning
cap, warning stop, turn extension, look back, warm-up, microsleep 0.99 / 1.01 s, sleep and
unresponsive, F3 `no_return_critical`, the speed context (alert hysteresis, the known stop,
a parked look at known 0 sounding only the criticals and everything camera-only, a link drop at a stop then the
camera-only fallback, a stop during a warning, the critical stand-down at known 0 and camera only,
none at known 80 even when the speed becomes unknown, the parked start and a closure in it sounding SLEEP), the no-face rule (silent
with no speed or parked, the sound at a known 60-80 km/h until the face has been back 1 s, a 1.5-s dip
kept and a 6-s one stopping it at 2 s with the 5-s restart quiet, 14.9 km/h stopping it, silent below
20 km/h while moving, exactly 20 km/h sounding, jitter at 14 / 16 km/h kept and at 9 / 11 km/h silent,
single frames without a speed never restarting it, 3 s without a
speed stopping it, flicker as one absence, a face never seen armed by 30 s of moving, a glance
warning handed over, D4 held through a loss and firing on the return, the slump escalation at 9 s
and none without a speed or for a turn aside, a microsleep's critical kept out of view, fatigue
repeats and look-back glances silent out of view, shadow mode; what counts as an absence: shoulder checks adding up
past the 1-s drain floor and not with the drain up to face_lost_s, short misses of a present driver drained and
added up with no drain, the floor bounding a real alert's delay, 60 % random misses, a profile turned away never draining or ending one before
and after calibration, a profile return holding the alert, glare sweeps, the drain's arithmetic, sunglasses ending
one never calibrated, closed eyes on return holding until MICROSLEEP, open eyes at the lap ending it, the first
frame after an 8-s gap at 0.4 fps, D4 inside a flickering absence and handed over in a full one; the slump: a bobbing
slumped head with closed or unreadable eyes holding and escalating at 9 s, before calibration holding without a
slump, a blink during a head turn not a slump, 0.3-s closures facing the road or falling sideways, the own key; the
start hold: one- and two-fix spikes at a stop silent, three readings over 3 s or one value held 6 s or a pull-away
starting it, 9 / 11 km/h jitter, the zero hold; the picture: no face ever in a dark or saturated picture, a dusk fade,
a lens covered in a dark cabin silent, a turn or a slump in a dim cabin, a turn in a dim cabin never found again
ending at 15 s, a slump in a dim cabin for 40 s never bounded, a daylight cover, a slump before an underpass, streetlights with the driver gone (with and without a cause) and present, a lit road onto an unlit one, a
sounding alert held through 10 s of dark, a flickering dusk picture, a rejected face judging a dark absence, moving
off in the dark, an unknown scene_luma),
critical loudness and clearing, squints, the looking-down gate, the 20-km/h gate, F4, low-rate
closures, yawn vs talking vs laughing, nods, fatigue, shadow mode, the log-only lines (repeated
distraction, monitoring limited, early fatigue), tags, recalibration, zone learning within a trip, nothing carried over between
trips, JSON config, RHD, camera bump vs head turn, driver change, EMA then re-anchoring, a posture
change at 10 and 1 fps, a posture change beyond the road radius, glances inside the road radius,
a posture change, half-closed eyes and mirror glances at a known stop learned by none of the learners
(and by all of them at 60 km/h or with no speed), the baselines' first estimate at a parked start.

**Look Both Ways** (`tools/lbw_replay_eval.py`, `artifacts/lbw_replay_eval.json`; 75 sessions,
28 drivers, 7.55 h, 5 Hz, the network's single-pass gaze — what the ESP32 computes).  Every
labelled LBW frame is gaze on the road scene, so the drivers are attentive and every audible
alert is a nuisance alert from their point of view.  LBW has no speed, so the run assumes one:

| assumed 50 km/h (3-s budget) | 2.x (before 3.1) | 3.1 first cut | 3.1 (guaranteed readiness) |
|---|---|---|---|
| sessions calibrated / ready after the face appeared: median / p90 / ≤ 60 s | 75 / 83 s / 108 s / 0 % | 75 / 46 s / 87 s / 69 % | 75 / 46 s / 56 s / 97 % (73; the other 2 are recording gaps over the deadline: ready at their first frame after it) |
| road-centre error 60 s after the face (median / p90) | 1.24° / 5.5° (provisional centre; 2 sessions none) | - | 1.45° / 4.28° (31 tentative) |
| road-centre error vs the oracle at session end (median / mean / p90) | 0.54° / 0.64° / 0.96° | 0.59° / 0.71° / 1.35° | 0.61° / 0.74° / 1.59° |
| tracking error every 30 s from calibration vs the local ±90-s oracle (median / mean / p90) | 0.87° / 1.07° / 2.00° | 0.92° / 1.34° / 2.30° | 0.94° / 1.48° / 2.43° |
| … on a fixed grid (face + 120 s, every 30 s; points both engines have, p90) | 1.90° | - | 2.09° (all points 2.17°) |
| re-anchor events / posture changes per hour (3.1 counts confirmations and the gliding steps' ends too) | 6.9 / 6.8 | 16.7 / 6.2 | 17.8 / 6.2 |
| audible alerts per hour, all types | 2.25 (17) | 1.99 (15) | **1.86 (14)** |
| … distraction alerts on a labelled real sideways look (≥ 30° through a side window, typically at a junction) | 8 | 7 | 7 |
| … on driver-side turns where LBW labels are censored | 2 | 1 | 0 |
| … **engine errors** (the labelled gaze was on the forward road) | 3 = **0.40 / h** | 3 = **0.40 / h** | 3 = **0.40 / h** (the same three) |
| … closure (MICROSLEEP + its fatigue hold) / D4 escalations | 1 + 1 / 2 | 1 + 1 / 2 | 1 + 1 / 2 (the same) |
| quality: TRACKING / HEAD_ONLY / LOST | 98.8 % / 0.9 % / 0.3 % | 98.8 % / 0.8 % / 0.3 % | 98.8 % / 0.9 % / 0.3 % |

At an assumed 30 km/h: 0.66 audible alerts per hour in all three, engine errors 1 (0.13 / h).

**3.3 (DashPal retune).**  LBW records no speed, so "live speed" is replayed as a constant known
speed - a stand-in, not a measurement (real drives with the phone's speed are unmeasured):

| audible alerts per hour (LBW, 7.55 h) | 3.1 | 3.3 |
|---|---|---|
| no speed source (camera only; 3.3: `buffer_unknown_s` 3.5 s) | 1.86 (14) | **1.06 (8)**: 4 LONG_GLANCE (2 real sideways looks, 2 engine errors), 2 D4, 1 microsleep + its fatigue hold |
| … with `buffer_unknown_s` 4.0 s | - | 0.93 (7): 3 LONG_GLANCE (1 real, 2 engine), 2 D4, 1 + 1 |
| … with D4 cancelled by any return (`unresponsive_return_s` 0) | - | 0.80 (6): no D4 |
| known 50 km/h (highway, 3.5 s) | 1.86 | 1.06 (the same 8) |
| known 30 km/h (city, 6 s) | 0.66 (5) | 0.80 (6): 2 LONG_GLANCE, 2 D4, 1 + 1 (0.53 with `unresponsive_return_s` 0) |

Distraction alerts on real sideways looks: 2 (3.1: 7); engine errors: 2 (3.1: 3) - the 3.5-s
budget, the 1.5-s mirror grace and the 1.25× far drain, and a VATS after a sounded LONG_GLANCE is
quiet.  The two D4 escalations are junction episodes (Subject04_3, Subject28_3): a LONG_GLANCE,
then returns shorter than 2 s; with any return cancelling D4 they would be silent - the price of
"returns < 2 s do not end the sequence" (§4); 3.1 raised them at an assumed 50 km/h too, not at
30 km/h.  Detection, calibration and readiness are those of the table above (ready after the face:
median 46.2 s, p90 55.6 s, 97 % within 60 s).  With the gaze network on every 2nd frame (the board's
`device.gaze_every_n` 2; LBW at 5 fps, a harsher 2.5-Hz gaze) the audible alerts are the same with
no speed and at a known 50 km/h, 2 fewer at a known 30 km/h, and the calibration median is 48.4 s
(`docs/COMPACT_PIPELINE.md`).

*The tracking-error p90 (2.00° → 2.30° → 2.43°) is mostly a sampling artefact, partly real.*  The
metric samples every 30 s from the engine's own calibration time, so an engine that calibrates
earlier samples more of the junction-heavy first minutes, where the ±90-s oracle itself is least
stable.  On a fixed grid (the same instants for both engines) the p90 of the points both have is
1.90° → 2.09° (mean 1.06° → 1.11°).  The real part, measured by ablation: a side effect of the
off-axis tracking gate (big junction turns admitted as "off-axis", dragging Subject17_2's
re-anchor window) - fixed (usual yaw ≥ 30°); the gliding re-anchor lagging behind real moves
(0.02-0.04°, the glide rate raised 0.5 → 1°/s); the earlier, coarser start (~0.05°, the price of
readiness); Subject06_3 crossing the 2° re-anchor threshold on a borderline drift (excluding it
the p90 is 2.01°); and the tentative locks on junction looks (e.g. Subject17_3 25° off at 60 s,
re-locked at 158 s).
Every 3.1 audible alert is one the 2.x engine also raised.  Variants measured on the way (all with
the 3.1 look-down rule): the first early-readiness version (no confirmation by the full
collection, no re-lock) - 5.6 / h with 6 engine errors (a 20-s mode is 1-5° off on junction-heavy
starts, one session locked on a 34°-off junction look); the first other-face test
(size or yaw) - 2 FACE_LOST nuisance alerts; no widening until confirmed - 2.39 / h; deadline share
0.55 - 2.12 / h, 4 engine errors.

The spec's nuisance target is < 0.5 audible alerts per hour of normal driving.  The engine-error
rate meets it at the strict highway assumption; camera-only operation retains the conservative alerts on real sideways looks. Historical
replays with speed/turn context can suppress some of these; the deployed camera-only system cannot.  The
two remaining engine errors at 50 km/h are passenger-side road looks that the default rear-view
mirror box captures — the zone learning replaces that box with the driver's own mirror cluster
over the first drives.  One microsleep (1.1 s of EAR ≈ 0.05–0.09 with a stream gap) and its
15-minute fatigue hold are the only drowsiness alerts in 7.55 h.

**Staged scenarios** (`tools/scenario_battery.py`, `artifacts/scenario_battery.json`): 30 scripted
behaviours - the 17 of 2.x plus a 20-s side-window stare, three 4-s looks with 1.5-s returns (3.3), a head nod with closed eyes, nodding off
(eyes close, then the head drops), 5 minutes of drowsy blinking, the realistic look-down cases (an
eyes-only 2-s phone glance, eyes-only texting 5 s, a head-down phone look, five 1.5-s texting
looks, speedometer and deep cluster checks - lids following the eyes, the network reading vertical
gaze at 0.3), a 10° camera bump and glasses glare:

| fps | 30 | 20 | 15 | 10 | 8 | 5 | 2 | 1 | 0.5 | 0.2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.x engine | 25 | 25 | 25 | 25 | 25 | 25 | 24 | 24 | 16 | 14 |
| 3.1 | **29** | **29** | **29** | **29** | **29** | **29** | 27 | 26 | 17 | 14 |
| 3.3 (30 scenarios) | **30** | **30** | **30** | **30** | **30** | **30** | 28 | 25 | 14 | 15 |
| 3.3, gaze network on every 2nd frame (`--gaze-every-n 2`) | **30** | **30** | **30** | **30** | **30** | **30** | 28 | 26 | 13 | 12 |

The boundary scenarios sit just past the 3.3 budgets: the infotainment glance of 4 s, the "long
stare, no return" of 10 s (3.5 s + 5 s D4), the passenger-mirror look of 6 s (1.5-s grace +
3.5 s).  Every dangerous scenario sounds its alert at 2-30 fps except, at 2 fps, the head nod with
closed eyes and drowsy blinking (PERCLOS needs ≥ 4 fps).  At 1 fps the 3-s lap glance (2.8-s lap
budget), a 1.5-s microsleep and the D4 escalation of the 4-s look train are missed as well.
*Drowsy blinking* (5 minutes at PERCLOS ~0.25) sounds FATIGUE_DROWSY at every rate from 5 to
30 fps (the shared eye-closure weight, §6).

The 2.x engine's misses at 5-30 fps: the eyes-only phone glance and eyes-only texting raised
MICROSLEEP (and SLEEP), the realistic texting raised MICROSLEEP instead of PHONE_PATTERN, and drowsy
blinking raised nothing (its fatigue score waited 10 minutes).  The misses below 5 fps are
long-period limits (a 1.5-s microsleep, a nod or the 1.5-s texting looks span one or two frames;
drowsy blinking needs PERCLOS, reported only at ≥ 4 fps).

**100-Driver** (`tools/d100_lookdown_eval.py`, `artifacts/d100_lookdown_eval.json`; Cam3 - a
dashboard camera close to the XIAO's place; 93 driver-sessions; every clip replayed after a
calibration prefix of the same driver's drive-safe frames, every 4th video frame at 7.5 fps):

| clips with a closure alert (MICROSLEEP / SLEEP) | 2.x | 3.1 | 3.1 distraction alert |
|---|---|---|---|
| C12 look down (97) | 34.0 % | **3.1 %** | 69 % |
| C6 / C7 texting (92 / 101) | 29.3 % / 30.7 % | **9.8 % / 13.9 %** | 39 % / 30 % |
| C18 radio / C19 GPS (83 / 85) | 13.2 % / 8.2 % | 4.8 % / 5.9 % | 45 % / 40 % |
| C2 sleep (97; per-clip labels, not every clip holds a ≥ 1-s closure) | 60.8 % | **62.9 %** | 3 % |
| C1 drive safe (106) | 0.9 % | 0.9 % | 0.9 % |

The remaining look-down closures are episodes with no evidence at onset (head < 8° down, lower lid
not dropped: eyes-only looks) - the eye-closure probability input is the remaining lever.

**With the real eye-closure head** (`--eye-model`: esp-eyestate's `eye_landmarks_compact.tflite`,
output[42], run on the device's crops - each frame shrunk to the XIAO's face scale, RGB565, the
firmware's 64 × 32 eye sampler; the reproduction matches esp-eyestate's own held-out numbers:
closed P ≥ 0.40 on 79 % of day closed frames vs its 78 %, look-down 1.6 % vs 1.7 %).  The thresholds
were tuned on the drivers esp-eyestate trained on (person id % 5 ≠ 0, 76 driver-sessions; 12
variants at 7.5 fps, 5 at 15 fps: the author's 0.40 / 0.25 (0.60 / 0.40 looking down) gave 62 %
sleep recall with the 0.45 EAR agreement and 76-82 % without it, but then 2.3 % of drive-safe and
20-26 % of yawn clips; the tuned set 81 % with 0 % drive-safe, 0 % look-down / texting / GPS and
1.4 % radio) and are reported on its held-out drivers (person id % 5 = 0, 17 driver-sessions; small - 19
sleep clips) and on all 93 (7.5 fps, the clips' true timing; `artifacts/d100_eyehead_heldout.json`,
`artifacts/d100_eyehead_eval.json`):

| clips with a closure alert | held out: landmarks only (NaN) | held out: first prob thresholds (0.5 / 0.35, EAR < 0.45) | **held out: tuned** | all: landmarks only | **all: tuned** |
|---|---|---|---|---|---|
| C12 look down | 0 % | 0 % | **0 %** | 3.1 % | **0 %** |
| C6 / C7 texting | 5.6 % / 10.5 % | 0 / 0 | **0 / 0** | 9.8 % / 13.9 % | **0 / 0** |
| C18 radio / C19 GPS | 7.7 % / 7.7 % | 0 / 0 | **0 / 0** | 4.8 % / 5.9 % | **1.2 % / 0** |
| C2 sleep (recall) | 63.2 % | 42.1 % | **79.0 %** | 62.9 % | **80.4 %** |
| C1 drive safe | 0 % | 0 % | 0 % | 0.9 % | 0 % |
| C3 yawn | 5.9 % | 5.9 % | 11.8 % | 14.7 % | 13.7 % |

(At an assumed 15 fps the clips play at double speed and every closure halves: sleep 63 % → 63 %
held out, 61 % → 70 % all, false closures 0 %.)  The first thresholds were too strict for the real
head: its P is a class probability, not a lid position (only ~46 % of closed frames reach 0.8, so
the "deep" requirement failed), and the 0.45 EAR agreement vetoed closures the model was sure of.
*Split note:* esp-eyestate holds out person id % 5 = 0 (its
`eval_split`), not "divisible by 3"; the tuning respected that split so no driver the model was
trained on is in the reported held-out column.  LBW
holds almost no downward glances (29 of 101,074 calibrated frames below -12°), but already there
the 2.x engine called eyes closed 3.4x more often at -6…-12° than at level gaze.

**No-face false alerts** (`tools/noface_eval.py`, `artifacts/noface_eval.json`, gate `tests/test_noface_eval.py`).
The baseline is the engine at `657dbbd` (before these rules), the new one the working tree.  LBW (75 attentive
drives, every FACE_LOST false, a known 60 km/h and a live phone): audible FACE_LOST 1 ->
0 (the one was a single frame after a 7.9-s stream gap counted as 4 s).  100-Driver Cam3 (each
clip after the same driver's C1 frames, 75 s - calibrated - or 10 s - armed but uncalibrated -, a known 60 km/h with
a live phone, then 2 s of C1): clips with an audible FACE_LOST among the benign classes (every class but C6, C7, C9,
C10, C12 and C20), the attentive ones among them (every benign class but C2 asleep and C22 turned to the passenger,
whose eyes are off the road), and clips with any audible alert (FACE_LOST, LONG_GLANCE, VATS or UNRESPONSIVE) among
the look-aways:

| run | benign, baseline | benign, new | attentive, baseline | new | look-aways alerted, baseline | new |
|---|---|---|---|---|---|---|
| calibrated | 24 (88.4 s) | 23 (85.6 s) | 20 | 18 | 229 / 580 | 230 / 580 |
| uncalibrated | 17 (62.0 s) | 18 (64.3 s) | 14 | 14 | 66 / 580 | 69 / 580 |

| run | class | clips | alerted, baseline | new | median s to the first, baseline | new |
|---|---|---|---|---|---|---|
| calibrated | C6 | 92 | 32 | 32 | 3.4 | 3.4 |
| calibrated | C7 | 101 | 27 | 27 | 3.33 | 3.33 |
| calibrated | C9 | 98 | 41 | 41 | 4.4 | 4.4 |
| calibrated | C10 | 100 | 40 | 40 | 4.4 | 4.4 |
| calibrated | C12 | 97 | 67 | 67 | 2.8 | 2.8 |
| calibrated | C20 | 92 | 22 | 23 | 4.67 | 4.67 |
| uncalibrated | C6 | 92 | 0 | 0 | - | - |
| uncalibrated | C7 | 101 | 1 | 1 | 6.0 | 6.0 |
| uncalibrated | C9 | 98 | 37 | 38 | 4.4 | 4.53 |
| uncalibrated | C10 | 100 | 1 | 1 | 4.27 | 4.27 |
| uncalibrated | C12 | 97 | 7 | 7 | 5.2 | 5.2 |
| uncalibrated | C20 | 92 | 20 | 22 | 4.8 | 4.87 |

The gate: LBW 0; in both runs no look-away class below the baseline, and the attentive benign clips not above the
baseline (all benign clips are also held at or below the stored value).  On 100-Driver the false alerts for
attentive drivers fall only a little (20 -> 18 calibrated, 14 -> 14 uncalibrated): almost every benign clip left has
the face missed for 4 s or more in a row (C17, a hand over the face while eating, is most of them), which no drain
can tell from a look-away.  The C22 clips added (one in each run) are drivers turned to the passenger for several
seconds, whom the rule now counts as not back (a face turned away holds the absence); the calibrated C2 clip of the
facing-the-road rule (a sleeping driver, eyes closed) is removed by the drain.  The drain is the narrowest setting
that cut benign clips with no look-away lost, from a sweep (`--set` and a patched engine) of the rate (0.5, 1, 2,
4), a floor on the clock (1, 2, 3 s, none), a minimum return run (1-4 frames), and drains on every return frame,
on tracked eyes with an on-road gaze only, or (part of the grid) on tracked eyes only: 0.5 below 1 s (calibrated 26 -> 23 against the same rules without it); a rate of 1 below
1 s lost 3 look-away clips, 2 below 1 s lost 8, 2 up to 4 s (no floor) lost 34; no setting moved the uncalibrated
benign clips without losing look-aways.  Measured and not adopted: `quality.face_lost_s` 5 s cut the benign clips to
15 (calibrated) but alerted 204 of the look-aways (C9 looking left 41 -> 28).  The short clips (median about 5-6 s)
censor long absences, so a delayed alert shows as a lost one.  Glance warnings ending in D4: 30 of 266 in both.  The
board's own detector on HIL (S03, S07, S11, 5,507 frames with a face present) gives one LOST frame and no presence
between 0.3 and 0.5.  No dataset has the board in darkness (100-Driver night is near-infrared) or the whole-frame
luma, so the too-dark / too-bright rule with its 15-s turn bound, the start hold and driver-first re-acquisition are
pinned by synthetic parity streams only; `features.csv` logs `scene_luma` to fit the limits.

**Python ↔ C parity** (`tests/test_c_core_parity.py`, streams in `tests/parity_streams.py`):
synthetic streams (168; every rule-edge scenario including the posture / re-anchoring ones and
the 3.3 speed-context / alert-timing streams, 5 / 2 /
0.2-fps resamplings, 14 seeded fuzz streams with random posture shifts and, on a third of them, an
eye-closure probability input, and the 3.1 edge streams: every look-down kind at 8 / 15 / 20 fps
and with a probability, bumps, every calibration edge case, the guaranteed-readiness streams; 851,571 frames) and the LBW sessions
(12 by default, all 75 with `DMS_PARITY_FULL=1`): every event (type, detail, tier, audible, clip,
times), every state enum and flag (incl. `ready`, `look_down`, `eyes_lowered`, `other_face`), the
trip summary counts and the end-of-trip zone learning are identical; the largest difference in
any double is 4e-14.  The C front end matches `features.extract` to ≤ 6e-7° in head pose, 3e-8 in
the lower lids and 2e-5 in the signature on real landmarks (`tests/test_c_frontend_parity.py`).
dms-core takes 569 KB (582,832 bytes; PSRAM on the ESP32) and ≈ 6-10 µs per step on the host.

**Camera-only regression coverage.** `tests/test_camera_only.py` checks calibration
without false alerts, the 3.49/3.51-second look-away boundary (`buffer_unknown_s`), prolonged eye closure and fatigue
with every speed/yaw/time input set to NaN, and compares the same streams through Python and C.
It also checks that the live Python frontend supplies no vehicle context. The firmware-console
suite checks that removed addon settings are rejected and that older configuration files still
load their remaining settings. The ESP-IDF build and release packaging preserve model hashes,
the partition table and the storage boundary. These host checks do not establish on-device frame
rate or camera/LED operation.

**Buzzer and Bluetooth coverage.** `tests/test_fw_pure.py` runs the firmware's buzzer rhythm player
(`buzzer_pattern.c`) at the alerts task's 10-ms tick: every one-shot plays once and stops, the
warning repeats each second, the critical rhythm escalates at 2-s steps and outpaces the warning,
and only free header pins are accepted. `tests/test_fw_console.py` checks the `device.buzzer_gpio`
/ `device.buzzer_active_low` settings through the firmware's own loader; `tests/test_fw_pure.py`
also maps the engine's events to the typed sounds (no chime for log-only or tier-0 events).
`tests/test_ble_proto.py` and `tests/test_ble_link.py` run the Bluetooth codec on the golden vectors
and the link logic (every alert routed to the connected phone, the primary rules, acknowledgements and
their deadlines, fallback and the quiet guard, `buzzer_too`, authorization timers, the 500-ms STATUS to
a routed link, event replay, the no-face alert: silent with no live phone, a randomized check that the
buzzer never plays it without one) in C on the host; `tests/test_link_engine.py` runs the C engine's
no-face streams through `alert_sounds` and the link, also with the engine's speed and `phone_live`
taken from the link as `main.cpp` does (the phone's STATEs stop, a slump follows: the buzzer never
sounds). `tools/dms_device.py beep` is the on-device buzzer check.

## 9. Camera-only deployment and portable reuse

**ESP32 dashcam** (`firmware/`, set-up guide in `firmware/xiao_esp32s3_sense/README.md`).  The
perception stack is the compact one distilled for the board ([`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md)):
an int8 face detector (only to find a face), the compact int8 face model (478 landmarks) and eye
model (lids, iris and an eye-closure probability per eye) on core 1, the int8 egaze gaze ensemble
(on every 2nd frame) and the phone-at-ear model on core 0.  The C dms-core and front end run from
camera features plus, while a linked phone records a drive, its speed and local time. On-board
flash stores `config.json`, logs, trip summaries and 10 + 5-s MJPEG event clips with oldest-first
retention. USB provides settings, file download and event output; Bluetooth LE (NimBLE, the DashPal
link) provides the phone's context, event delivery and alert routing. The buzzer (one GPIO at full drive
strength: LEDC PWM tones for a passive buzzer, plain on/off for an active one), the built-in LED
and the BOOT button serve alerts and
control; the firmware has no GPS / UART, IMU / I2C, IR or external LED drivers. The camera's
own control bus / clock remain. Brownout handling and thermal protection are on. An explicit
`sleep` wakes via BOOT; there is no automatic parked sleep or motion wake. The board has no clock
of its own: event `unix` is -1 until a linked phone has sent the time; without a phone the feature
speed / time fields are NaN and the speed pair is `[50.0,0]`; the yaw rate is always NaN; status
includes `sensor_mode:"camera_only"`.

**Memory: no microSD card.**  Everything fits the board's own 8 MB flash (`partitions.csv`): the
application (about 1.13 MiB with the Bluetooth controller and NimBLE, in a 1.5 MiB factory partition
at 0x10000), the models partition at 0x190000 (5 MiB; the packed int8 detector, face, eye, gaze and
phone models and the replay test frame, `firmware/release/models_partition.bin`, take about 1.4 MB)
and a 1.44 MB LittleFS partition at 0x690000 for everything the spec put on the card.
The face, eye and gaze weights are copied to PSRAM (faster to read than the flash mapping); the
PSRAM budget at run time is in the firmware guide's memory map (≈ 3 MB free of 8).  The small store
sets three defaults:
clips at 1 JPEG/s capped at 256 KB (≈ 150 KB for 15 s; the spec's 10 + 5-s window is kept), the
feature log kept as the newest 4 × 64 KB per trip, and oldest-first retention (older trips'
feature logs → their clips → whole older trips → the current trip's oldest clips; never the
settings).  Settings and downloads go over the USB cable (`tools/dms_device.py`, or
typed commands in any serial terminal), which also works while the pipeline is halted.

**Frame rate.**  The spec's plan for this board said it plainly: "A full 478-point FaceMesh plus
your gaze transformer is unlikely to hold 10 fps; benchmark it rather than assume."  The firmware
follows the spec's own plan (spec "Domain 1: Compute", steps 2–3): distilled compact face and eye
models and a small gaze network, on both cores.  Measured on the board with firmware 3.2: 16.9–17.9
fps with a face tracked (mean 17.5); firmware 3.3 is estimated at about 20 fps, not measured on the
board ([`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md)).  Nothing in dms-core depends on the frame rate.

**Always on, power and heat.**  The dashcam works on its own: the frame loop, the trip log
(`events.jsonl`, `summary.json`, `features.csv`) and the clips depend on no phone, no drive on the
phone and no Bluetooth link (no phone, drive or link state gates them: only HIL replays, an event's
clip flag and the `device.clips` / `log.log_features` settings do; the link
only receives events and may route sounds, with the buzzer as the fallback), and the board never
sleeps unless sent `sleep` (`tests/test_fw_always_on.py` checks all of this on the source, the link
core with no phone for hours, and a drive / 30 min parked / drive stream without any vehicle context
through both engines).  Nothing lowers power while it runs: the CPU is fixed at 240 MHz
(`CONFIG_PM_ENABLE` off, so no frequency scaling or automatic light sleep; Bluetooth modem sleep off),
the camera captures continuously, an empty car runs the face detector on every frame, and unless
`device.ble` is 0 Bluetooth advertises forever (20 ms for 30 s after boot / a disconnect and while the pairing window is open,
152.5 ms with no phone).  A live 12 V socket therefore drains the car battery until the board is
unplugged or sent `sleep`; the current draw is not measured.  Without a phone speed the camera-only
policy counts every powered second as driving (`drive_s`, the summary rates, fatigue time on task),
and one power-up is one trip directory however long it lasts.  The thermal guard is the on-chip
sensor: inference pauses at 80 °C and resumes below 70 °C, while Seeed rates the XIAO ESP32S3 Sense
to 65 °C.  The chip runs above ambient, a parked board in the sun adds heat, and during the pause the
camera, Bluetooth and the storage writer keep running, so the chip keeps heating itself.

*Measuring the chip temperature with Bluetooth on* (not yet done): flash the release image, leave
`device.ble` at 1, mount the board as in the car (or on the desk with the room temperature noted) and
let it run for at least 30 minutes, once with a phone linked and once with none (advertising only),
both with a face in view and with an empty seat (the detector on every frame).  Read the chip
temperature from the status line every 10 s (`... | 57.3 C | ...`; `log` replays it), from `stats`
(`"temp"`, together with `heap_internal` and the `ble` block) and, with a phone linked, from STATUS
`temp_c`; `ble` reports the internal RAM Bluetooth took.  Record the steady value and the time to
reach it against the 65 °C rating and the 80 / 70 °C pause.  For the battery drain, read the current
on a USB power meter over the same soak.  *Unofficial readings so far* (firmware without
Bluetooth, on the desk, room temperature not recorded; the status lines of the local device logs
under `artifacts/hil/`, which are not in git): 45–58 °C during the firmware 3.2 HIL dataset replays
(≤ 5 fps, USB-fed, up to about 80 minutes after boot) and 55–57 °C during the "replay on" run at
14–18 fps (about 3 minutes; the 57.3 °C status line in [`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md)
§2, firmware 3.1).

**Portable reuse.** The Python and C engines replay recorded feature logs. The live Python
`DriverMonitor.process` frontend supplies camera-only inputs, matching the firmware without a
phone; `process_input` and the low-level core take whole feature records (with any vehicle
context) for replay.  The RoadWise phone app's side of the DashPal link lives in its own repository.

## 10. Known limits

* The fatigue weights, ramps and every threshold are the spec's hand-set starting points; the
  feature log (`features.csv`) and the nuisance tags exist to fit them (spec "Tuning procedure").
* Dark sunglasses cannot be reliably identified from landmarks. The stock camera has no
  controlled illuminator; sufficient visible light is required. A brightness floor drops dark
  frames to HEAD_ONLY. Without a linked, recording phone the firmware cannot infer vehicle motion
  or speed; it never infers road curvature (yaw rate stays NaN: no turn / curve extension, no
  lane-change grace).
* Two faces in view at acquisition with no driver tracked yet (boot, after a reset or a 30-s absence): the
  detector keeps the most confident face, not necessarily the driver.  Once the driver has been tracked, a
  narrower face away from the driver's place is not followed for 30 s (`mp_pick_face`); a passenger face less than
  40 % narrower than the driver's is followed.
* No-face, in a picture darker than 20 or brighter than 235 (whole-frame mean): a face lost facing the road,
  steady and with open eyes is taken for a camera that cannot see, so a lens covered in a cabin already that dark,
  or a slow turn away (under 60°/s, lost before 35°), sounds nothing; a night drive from a continuously lit road
  onto an unlit one with the face lost as the light goes is taken for a covered camera and can sound until the face
  is back.  A driver who turns, faces the road again and is not found again in the dark hears the alert until the
  face is found for 1 s or at most 15 s after the loss (`quality.blind_turn_s`), also when the frames with the
  face were inside the limits; one who stays turned away in the dark longer than that hears it stop.  A camera
  knocked onto a picture outside the limits with the head read as turning fast on the last view is taken for a
  turn and stops after 15 s.  The limits and the 15 s are defaults, not measured on the board in darkness
  or glare.
* No-face: a spike of three or more GPS fixes at 10 km/h or more while stopped can count as moving; a face backlit
  against bright windows that the detector misses most of the time counts as out of view; before calibration a
  dropped head is no slump signature (closed eyes are).
* The on-board store holds about half a dozen event clips and the recent trips' logs; older data
  is deleted automatically, so clips worth keeping must be downloaded (`tools/dms_device.py pull`).
* The yawn's hand-over-mouth rule is a proxy (head tilt + squint).  On 100-Driver Cam3 clips
  (tools/d100_fatigue_eval.py, 7.5 fps) it fires on 1 of 95 yawning clips, 1 of 183 eating clips and
  none of the smoking-at-the-mouth or drive-safe clips; real covered yawns are untested.
* Looking down vs eyes closed from landmarks alone: eyes-only downward looks without a head
  or lower-lid cue can still read as a closure (100-Driver texting: 10-14 % of clips),
  and an eyes-closed slump with the head going down together and the lower lid not raised reads as
  a look down (a distraction alert at 2.8 s and D4 5 s later instead of a microsleep at 1 s).  The
  eye-closure probability input (`closed_p_r/l`) resolves both: with esp-eyestate's eye head
  (100-Driver, §8) no look-down / texting clip raises a closure and sleep recall is 80 % (63 % from
  landmarks alone).  The firmware fills it from the eye model's output[42] after
  `dms_frontend_process`; the landmark rule applies where it is NaN.  The held-out set is small
  (17 driver-sessions, 19 sleep clips), and the head's night AUC (0.88) is lower than its day AUC.
* Readiness ≤ 60 s is guaranteed by the clock (a tentative pass at 55 s), but a tentative centre
  can be a junction look (LBW: 6 of 75 sessions 11-33° off at 60 s); it is kept quiet by the
  conservative period and corrected by the re-lock, not instantly.
* A camera bump moves the gaze read by an amount the network decides (~40 % of a yaw rotation for
  the shipped network): the centre is re-learned from post-bump data (~20-35 s), not shifted
  by the measured rotation.  A seat slide sideways is treated the same way.
* The other-face test needs a passenger whose face is ≥ 40 % smaller than the driver's (true for a
  passenger seen from a steering-column camera) and ≥ 2 fps.
* Validation stages 3–5 (shadow mode, staged drives, pilot) need the hardware; shadow mode and the
  logs are in place for them.  The 3.3 nuisance rates with real phone speed are unmeasured (LBW has
  no speed; the table in §8 replays a constant known speed).
* FATIGUE_EARLY is logged, not sounded: a driver whose fatigue score sits at 40-59 hears
  nothing from the buzzer until it reaches DROWSY (60).
* Always on: no automatic sleep, so a live 12 V socket drains the car battery until the board is
  unplugged or sent `sleep`; the current draw and the steady chip temperature with Bluetooth on are
  not measured (§9).  The overheat pause (80 °C) sits above Seeed's 65 °C rating for the board.
