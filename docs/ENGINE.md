# DashPal 4.0 engine: how it works

This note explains the driver-monitoring engine that runs on the XIAO ESP32-S3 in DashPal 4.0. The Python reference is the package `dms/` (entry point `dms/engine.py`); the C twin is `firmware/components/dms_engine/` (see "The C twin" below). Every threshold is in one file, `dms/config_default.json`, with the unit in the key name and a `sources` block. Nothing here has run on the device: the device is not assembled. Every number below is either a configured value, a measured replay result with its command, or marked as an estimate.

## What goes in and what comes out

The vision board (WE2) sends one FRAME message per processed camera frame (architecture section 6). The XIAO maps its capture time to its own uptime and hands the engine one `Frame` per message. The engine never sees landmarks or pixels. It reads the gaze vector, the camera-to-face ray, the head rotation, the two eye openings (eye aspect ratio, EAR), the eye-readable flags, the mean EAR, the head pitch, the mouth aspect ratio and the aiming inputs (landmark box, eye distance in pixels, head yaw, pitch and roll). The XIAO adds a `Context`: the phone's speed (unknown when no phone sends one), whether a phone is live, mute, pause and whether the WE2 has said hello.

Out comes one `EngineOut` per frame: BLE events in the frozen vocabulary (ids 0-32), the continuous sound (none, warning, critical, no face), a one-shot chime, the critical level 0-3, `eyes_closed` (1 closed, 0 open, -1 no face or no lid reading on this frame) for the LIVE bit, the aim state for the re-aim flag, and the STATUS state 0-6.

The engine checks every FRAME field before it uses it, so a corrupt value reads as missing instead of as a measurement: the gaze and the face ray must be finite with a length near 1, the head rotation must be a real rotation (orthonormal, determinant +1, within 0.05), the eye openings must be finite and above 0.

## Time, ticks and pauses

Time rule. A FRAME whose time is not a finite number, or is not later than the last accepted frame, is dropped before it touches any state. The output repeats the last state with no events and `dropped` set. Mapped times can step back when the link's smallest-delay clock filter moves, and for up to 10 s after a WE2 reset, because the WE2 capture clock restarts while the filter still holds the old offset. The glue should reset its clock filter when the WE2 reboots (a new HELLO). A dropped frame does not count as a valid FRAME for the liveness rule, so a long run of dropped frames shows as a camera stall. The C twin must do the same.

Between frames. The XIAO calls `tick()` at least every 0.5 s when no FRAME arrived. Before the 1 s stall limit, `tick()` returns a fresh output for that instant with no events and no chime, so nothing is sent or played twice; the critical level keeps stepping with the clock. After 1 s without an accepted frame it reports a camera stall (STATUS 6, `camera_ok` 0) and stops a running warning. Before the first frame the stall clock starts at the first call.

Pause. While the context says paused (overheat or an aiming stream), the missing frames are not a stall: STATUS is 5 paused, `camera_ok` stays 1, the warning stops and no FACE_LOST starts. The stall clock restarts when the pause ends, so the 5 s RESETN rule never fires because of a pause.

Gaze every second frame. The WE2 may run the gaze model on every second frame only (architecture 3.5). FRAME bit 10 says whether it ran. On a face frame with bit 10 clear and no gaze (bit 1 clear), the engine reuses the last gaze from a frame where the model ran, if that gaze is at most 0.25 s old; the outlier guard is not fed twice. If the model ran but gave no valid gaze (bit 10 set, bit 1 clear), the frame has no gaze. Measured on a synthetic 15 fps drive with gaze at 7.5 fps: a 5 s eyes-only glance warns within 0.2 s of the full-rate run and no MONITORING_LIMITED appears (`tests/test_engine4_robustness.py`).

The engine is a port of gaze-deploy's runtime (the part after its `inputs()` step), adapted as the architecture contract says. With every adaptation switched back (`dms.config.reference_mode`), it reproduces gaze-deploy's DriverMonitor frame by frame on recorded drives (see "How it was checked").

## The steps of one frame

0. Speed context: the phone speed updates the speed gate first, so every event of this frame uses this frame's speed.
1. Outlier guard: the gaze is the middle value of the last 0.15 s of gaze vectors (3 frames at 15 fps). A frame without a usable gaze empties it.
2. Runtime: decides how good the view is, learns where the driver normally looks, and measures how far the gaze and the head turn from there.
3. Drowsiness: watches eye openness for long closures, blinks and PERCLOS (the share of time the eyes are mostly closed). It runs before the decision layer because a closure that began right after a downward look counts as an off-road glance.
4. Decision layer: tests the gaze and the head against the attentive zone and runs the glance timers.
5. Advisory and yawns: the PERCLOS advisory and yawn logging.
6. Alert state machine: one state per frame (ok, startup, face lost, drowsy, distracted, microsleep, sleep, unresponsive).
7. Aim watch: is the camera still placed to see the driver?
8. Output adapter: turns all of this into BLE events, sounds and STATUS, with today's DashPal rules.

## View quality (validity ladder)

Each frame gets a level. "Both" or "one" means at least one eye is readable and open and the gaze is usable. "Head" means a face is seen but no eye can be read; only the head counts. "Lost" means no usable face. An eye counts as closed for this test when its EAR is under half of that eye's usual open EAR (the median of its EAR samples taken while the driver looked at the road). Two seconds at level "head" sets the degraded flag, which gives MONITORING_LIMITED. A face frame on which the gaze model did not run (FRAME bit 10 clear, bit 1 clear) blocks the start of MONITORING_LIMITED only while the held gaze is still fresh (0.25 s); after that such frames count as head-only like any other, so a vision board that stops running the gaze model still reports the limited view.

## Calibration: learning the attentive centre

The device does not know where the road is in its own picture, so it learns the driver's usual forward gaze from the gaze stream. Every 0.2 s a usable gaze sample goes into a 2-D histogram of gaze directions (1 degree bins over plus or minus 60 degrees) that slowly forgets: old samples lose weight with a 120 s time constant. A second, faster histogram (20 s) watches for changes. Each sample is weighted by the time since the last one (at most 0.5 s), so the frame rate does not matter.

Once a second the engine finds the peak of the smoothed histogram (4 degree blur). The centre is then the median of the recent samples that lie within 8 degrees of that peak (the Percent Road Centre radius). A peak beats a plain median because glances to a phone or the lap all sit on one side and would pull a median off the road. Samples are not taken while the head turns faster than 30 degrees per second, but the skipped time still counts as face time.

Cost on the XIAO: the C twin's memory and CPU estimates are in "The C twin" below. A shorter keep window for the median samples is possible: samples older than 360 s carry under 5 % weight (e^-3) and older than 600 s under 1 %; the C twin keeps 600 s for parity.

The centre is provisional after 30 s of face time. Before that no distraction warning, no face-lost alert and no advisory can sound; only microsleep, sleep, the eyes-closed escalation (each only once armed, see Drowsiness) and the camera-aim notice can.

Head-pose fallback. The gaze centre needs readable eyes. A driver whose eyes are never readable (dark sunglasses, infrared glare) would never get one, so STATUS would stay 2 calibrating for the whole trip, against the contract's "STATUS 3 includes head-only driving" (gaze-deploy's runtime has this gap). The engine therefore runs a second calibrator of the same kind on the head direction: the same decaying histogram, its peak refined by the median of the samples within 8 degrees, the same 30 deg/s head-motion gate, but no mount-shift, young-centre or gap checks. It is fed with the head-forward vector of every face frame with a valid head rotation, and only while the engine is not calibrated (or is in head-only mode), so for a normal driver it stops at the normal calibration. With the fallback on, the normal calibration needs 30 s of readable-eye face time in the gaze calibrator, not only one readable-eye sample as in gaze-deploy. Without that rule, a short burst of readable eyes (eye flags flicker behind sunglasses or in infrared glare) fixed both centres at the pose of that burst: in a review probe, 0.6 s of readable eyes during a 35 degree head turn gave a critical alarm for the whole drive. When the engine has 30 s of face time but less than 30 s of readable-eye face time, and the head calibrator is calibrated, the engine calibrates in head-only mode: CALIBRATED (detail "head_only"), STATUS 3, MONITORING_LIMITED (detail "head_only", logged, never sounds), and off-road is decided by the head boundary alone (30 degrees each way around the learned resting head direction, roll taken from a 120 s decayed mean of the head rotations). An eyes-only glance cannot be seen in this mode. Readable-eye frames keep feeding the gaze calibrator; once it has 30 s of readable-eye face time in all, counted before or after the fallback began (the same amount the normal calibration needs), the gaze centre takes over and the normal path runs; MONITORING_RESTORED follows after 2 s of readable eyes. Until the hand-over the gaze deviation is not used, so a short readable stretch with a centre learned from a few samples cannot raise warnings. Switch: `runtime.head_fallback` (off in reference mode); hand-over time `runtime.head_fallback_handover_s`. Measured: the reference equivalence is unchanged (the rule is off in reference mode). The product false-alarm replay changes a little because of the readable-eye rule (`tools/engine_replay.py --name t7fix_product` against `build_engine/replay/t7_product.json`): on LBW the warning and false-warning counts are the same, and one drive calibrates 1.2 s later (pooled false warnings 0.2280 per hour in both, to 4 digits); on 100-Driver one unit with a 3 s prefix (P037, Night, Cam1) now calibrates a fraction of a second into its clips, so 4 of its clips start uncalibrated, and 3 clips of two units change their warning counts; the mean detection over the 8 target classes moves from 0.4659 to 0.4643. `tests/test_engine4_headfallback.py` covers it (calibration at 30 to 32.5 s of face time, a 60 degree head turn warns after 3.5 s, an eyes-only glance does not, hand-over between 75 and 79 s for eyes back at 45 s, a 0.6 s readable burst during a head turn and flickering eye flags both give head-only mode, a dark first 10 s hands over at about 40 s, recalibration restarts it, reference mode keeps the gap).

Histogram edge. The first sample of a calibration defines the histogram's reference direction, so it sits exactly on the corner of four bins, and a sample just under the far edge can round onto index 120 (one past the end; gaze-deploy's calibrator raised an IndexError there, found with a 60.0 degree head turn). Such a sample now counts as outside the grid. Which of the four corner bins the first sample lands in is decided by rounding noise; see "The C twin" for what that means for parity.

The centre follows changes. A camera bump moves the gaze and the face position in the picture together: when the fast estimate sits more than 6 degrees from the centre for 5 s, with at least 10 s of fast-memory data, and the face ray moved by at least max(2.5 degrees, half the gaze shift), the long memory is replaced by the fast one (CAMERA_BUMP and RECENTRED). A stare at one spot moves only the gaze, so it is not a bump. For the first 120 face-seconds after calibration any shift held 20 s is accepted (a young centre rests on little data; RECENTRED "young"). After the face was gone 10 s or more, the first 20 s of new samples are checked; if their estimate (the same 8 degree median as the centre) is more than 6 degrees away, they replace the memory (RECENTRED "gap", for example a new driver).

## The attentive zone

The zone is an ellipse around the centre, set in true degrees (30 degrees each way) and carried into the gaze model's own output degrees with its measured gain: 0.692 left, 0.5333 right, 0.412 up and 0.2667 down (the right and down values were set on the real-feed device-path replay of the E1 gaze head, not measured). No boundary is allowed below 3 times the model's measured on-road noise (2.326 degrees sideways, 1.62 degrees vertically). This gives 20.76 degrees left, 16.0 right, 12.36 up and 8.0 down in model degrees. The head has its own zone of 30 degrees each way. A frame is off-road when the gaze or the head is outside its ellipse; once off-road, it stays off until it is back inside 90 % of the boundary (10 % hysteresis). The gain and noise are measurements of the float model: they must be measured again on the quantised device pipeline (architecture section 7).

A face that disappears right after the head turned away by at least 10 degrees (and rose by at least 5 degrees in the last second) counts as off-road for up to 5 s; a face that just disappears (a hand over the lens) does not, and becomes FACE_LOST after 2 s.

## Distraction

Single long glance. An off-road glance warns (LONG_GLANCE, tier 2) when it has lasted 3.0 s at a phone speed of 50 km/h or more, 4.0 s at 20 to 50 km/h, or 3.5 s when no speed is known. When the speed is known and below 20 km/h no distraction warning starts; once allowed, warnings stay allowed until the speed has stayed below 15 km/h for 2 s. While warnings are blocked the glance timer and the VATS window restart, but glances are still logged. A glance that began while warnings were blocked is timed from the moment they were allowed again, and the LONG_GLANCE onset and value say so; the GLANCE log keeps the glance's real start and length.

Look-down closure. When the eyes close right after a downward look (the last readable gaze, at most 2 s old, below the down boundary) and no gaze can be read, the closure counts as an off-road glance, zone "down": the eyes are not on the road, whatever the cause. So a long look at the lap with dropped lids warns as a long glance and escalates like any other distraction. Glance time starts half-way between the last on-road frame and the first off-road frame, so the frame rate does not bias it. On-road blips shorter than 0.3 s do not end a glance.

Unreadable eyes after a downward look. When no eye can be read but the eyes are open by the EAR closure detector (no closure episode open), and the last readable gaze, at most 2 s old, was below the down boundary, the frames count as an off-road glance, zone "down", until a readable gaze returns (or the face is lost). This catches a look at the lap whose lowered lids hide the iris while the EAR stays above the closure level. Blinks and closures are closure episodes, so they never start this run: a closure that began with no recent downward look stays with the microsleep and sleep timers. A closure that begins inside the run is a look-down closure (microsleep and sleep suspended, the 6 s eyes-closed UNRESPONSIVE not). Switch: `drowsy.look_down_unreadable`.

VATS. When the off-road time inside the last 30 s reaches 10 s, VATS warns (tier 2). It clears once the total is below 10 s and the driver has looked at the road for 2 s.

Unresponsive. If the gaze has not been back on the road for at least 0.3 s within 3 s of a distraction warning, the engine escalates to UNRESPONSIVE (detail "no_return", critical). The 0.3 s keeps a blink's head-only frame from counting as a return. The return is timed from half-way between the last off-road and the first on-road frame, so the frame rate does not bias it; the warning sound stops on the same rule.

Glance log. Every off-road glance of 2.0 s or more is logged when it ends (GLANCE, tier 0, value = seconds, detail = direction).

## Drowsiness

Eye openness is the mean EAR of both eyes, compared with this driver's own open level: the 0.7 quantile of the last 120 s of EAR samples (one per 0.2 s on a fixed 0.2 s grid, so the spacing does not depend on the frame rate; at least 10). Relative closure is 1 minus EAR over that level. A closure episode starts at 0.45 and ends below 0.36.

Arming: the closure alerts (MICROSLEEP, SLEEP and the eyes-closed UNRESPONSIVE) all measure closure against the open level, so they are armed only while that level rests on at least 30 s of usable EAR samples: while its 120 s window holds samples spanning 30 s (151 samples on the 0.2 s grid, `drowsy.arm_level_s` / `sample_dt_s` intervals plus one). The grid makes this 30 s of usable eye data at any frame rate, within one frame. While not armed the timers emit nothing, so the alert state machine never enters microsleep, sleep or unresponsive from a closure and the critical level does not rise; closure episodes, blinks, the `eyes_closed` flag (the LIVE bit) and PERCLOS keep running, and PERCLOS and yawns keep their own data rules. A closure that is still open when the engine becomes armed alerts on that frame with its whole counted length. The window ages, so a long stretch without usable eye data (100 s or more of the 120 s) disarms again until the samples are back. A face that returns after 10 s or more with no face (`drowsy.relearn_gap_s`: a driver or seat change; the calibrator's gap check uses the same 10 s) and a forced recalibration (`drowsy.relearn_on_recalibration`: button hold, app command, end of an aiming stream) clear the open level, so it is learned again from nothing and the alerts re-arm after 30 s more; an episode still open then ends with a closure reset. The rule was decided after track T4 measured 26.1 false microsleep and sleep alerts per hour on presumed-awake 100-Driver night clips whose open level had been learned from 2-5 s of face (T12 has the before and after replay).

Closure timers: MICROSLEEP at 1.5 s, SLEEP at 3.0 s, UNRESPONSIVE (detail "eyes_closed") at 6.0 s of continuous closure. MICROSLEEP and SLEEP are suspended while the driver is looking down, because lids drop when the eyes look down: for the whole episode when the last readable gaze (at most 2 s before the closure) was below the down boundary, and on every frame where the head is pitched down more than 30 degrees from its resting pose. They are also suspended on frames where the face is not frontal enough to read both eyes, which the engine takes as a head yaw of more than 45 degrees against the camera. It does not use the eye-readable flags for this, because they also drop when the lids cross during a real closure. The 6 s UNRESPONSIVE timer counts the whole closure and is never suspended, so a look-down or a slumped head can never hide a long closure. This cap is a review fix and needs the architect's confirmation (the contract says the closure timers are suspended, without a limit). Microsleep and sleep fire at any speed. A blink is an episode shorter than 1.5 s.

PERCLOS is the share of the last 60 s (and 180 s) with relative closure 0.45 or more, each frame counted until the next (at most 0.25 s), and only once half the window (30 s) has data. Frames whose closure timers would be suspended (head down, not frontal, or inside a look-down closure) are left out, because their low eye opening comes from the pose. This is not the contract's P80: MediaPipe's eye landmarks never fully meet, so "80 % closed" cannot be read from the EAR, and the measure here uses gaze-deploy's tuned closure level instead. The published 15 % limits are for P80, so using 15 % on this measure is a design choice that needs the architect's approval and its own validation. At 15 % or more over 60 s the engine raises one drowsiness advisory (FATIGUE_DROWSY, tier 1: a chime, never a critical alert); it re-arms when PERCLOS falls under the limit. With 3 or more yawns in the last 15 minutes the limit is 12 %. A yawn is a mouth aspect ratio above 0.6 for 3 s or more, timed half-way between frames like a closure (YAWN, tier 0); yawns never alert on their own.

## Alerts and sounds (output adapter)

The adapter keeps today's DashPal rules where the contract says so.

`audible` means "the engine would sound it", whatever mute, shadow mode or phone routing then do. Advisories, distraction warnings and MICROSLEEP need the speed gate open (20 km/h on, off after 2 s below 15 km/h; an unknown speed keeps it open). SLEEP and UNRESPONSIVE sound at any speed. Before the centre is provisional only MICROSLEEP, SLEEP, UNRESPONSIVE and CAMERA_AIM can be audible. MONITORING_LIMITED is logged and never sounds. While the face is out of view no advisory or warning starts, except FACE_LOST, CAMERA_AIM and a distraction warning from a glance the face-lost rule attributed to a turn away.

Advisories (tier 1) play one chime, at most once per kind every 10 minutes, and never while a critical alert sounds.

Distraction warnings (tier 2) sound until the gaze is back on the road for 0.3 s, the speed gate closes, the car is known to have stopped (below 10 km/h for 3 s), or 10 s have passed. A LONG_GLANCE within 15 s of the last one that sounded, and a VATS within 30 s of it, are logged silent.

Critical alerts (tier 3) start on an audible MICROSLEEP, SLEEP or UNRESPONSIVE. The critical level steps up every 2 s, from 0 to 3. A critical clears after 1 s of open eyes on the road (before the centre is provisional, open eyes alone), counted from half-way before the first good frame. If the eyes are open but the gaze is not on the road within 3 s of a MICROSLEEP or SLEEP alert, the engine escalates to UNRESPONSIVE (detail "no_return_critical"). If the face has been gone 30 s with no known speed of 10 km/h or more meanwhile, the critical stops and CRITICAL_STAND_DOWN (detail "face_gone") is logged.

Face lost. FACE_LOST (tier 2) comes from the runtime's face-lost alert. It and the no-face sound (phone sound 6) are audible only while a live phone reports the car moving: a known speed of 10 km/h or more held 3 s with 3 different readings, or 6 s; ended by a known stop or 3 s without a speed; never without a live phone. Once stopped, the no-face sound restarts no sooner than 5 s later. A wanted no-face sound ends the distraction warning.

Sound priority: critical, then no face, then warning. Mute and shadow mode silence sound and chime but keep `audible`.

Events produced (frozen ids): MICROSLEEP 0, SLEEP 1, UNRESPONSIVE 2 (details 1 no_return, 2 eyes_closed, 3 no_return_critical), LONG_GLANCE 3, VATS 4, FACE_LOST 5, FATIGUE_DROWSY 6 (tier 1), MONITORING_LIMITED 11, GLANCE 12, YAWN 14, CALIBRATED 20, CALIBRATION_RESET 22, CAMERA_BUMP 23, RECENTRED 25, NUISANCE_TAG 28, MONITORING_RESTORED 29, CRITICAL_STAND_DOWN 31 (detail 5), CAMERA_AIM 32 (tier 1). Every other id stays reserved.

## Aim watch and STATUS

The aim watch is today's rule, fed from the FRAME's aiming inputs. On frames where the face is in view, the head is within 15 degrees of its resting pose and learning is allowed (speed unknown or 20 km/h or more), the placement score (the setup aim score without its light part: room around the face, face size, head angle, roll) is bad under 0.50 and good from 0.60. The face out of view at speed counts as bad. 120 bad seconds (less the good and neutral ones) raise CAMERA_AIM (tier 1, detail = what limited it) and aim state 2; 120 good seconds give aim state 1. The aim limits were set for the old 66 degree lens and must be re-derived for the OV5647 module.

STATUS state: 0 booting (no hello from the WE2 yet), 5 paused (checked before the stall test), 6 camera error (no accepted FRAME for 1 s; the XIAO calls `tick()` when no frame arrives), 1 no face, 2 calibrating (face, centre not provisional), 4 limited (face in view and aim state 2), else 3 monitoring (head-only included, so night driving counts as covered in the app). During a camera stall the warning stops; a running critical keeps its stand-down clock.

## Every threshold and its source

S = published source, T = tuned or measured in gaze-deploy, D = design choice, C = set by the architecture contract (its source in brackets). The full list with key names is the `sources` block of `dms/config_default.json`.

| What | Value | Source |
|---|---|---|
| Gaze outlier guard | 0.15 s median | D (gaze-deploy) |
| Gaze hold (model every second frame) | 0.25 s | D |
| Provisional centre | 30 s of face time | T and C |
| Head-pose fallback | after 30 s of face time with less than 30 s of readable-eye face time; head boundary only; gaze takes over at 30 s of readable-eye face time | C (STATUS 3 includes head-only) and D |
| Histogram | 1 deg bins, plus or minus 60 deg, blur 4 deg | D (gaze-deploy) |
| Memory | long 120 s, short 20 s | T (gaze-deploy calibration bench) |
| Centre refinement | median within 8 deg of the peak | C [S: Victor et al. 2005, Percent Road Centre] |
| Head-motion gate | 30 deg/s | C; value D |
| Mount shift | 6 deg, 5 s, short mass 10 s, ray 2.5 deg or half the gaze shift | T/D (gaze-deploy) |
| Young centre | 120 face-s, shift held 20 s | T (gaze-deploy) |
| Gap check | after 10 s away, collect 20 s, 6 deg | D (gaze-deploy) |
| Zone | 30 true deg each way; gain 0.692 / 0.5333 / 0.412 / 0.2667 (left / right / up / down); floor 3 x noise 2.326 / 1.62 deg | T (gaze-deploy); float-model values |
| Head zone | 30 deg each way | T (gaze-deploy) |
| Hysteresis | 10 % | D and C |
| Face-lost rule | turn 10 deg, rise 5 deg, up to 5 s; FACE_LOST after 2 s | T/D (gaze-deploy) |
| Long glance | 3.0 s at 50 km/h or more, 4.0 s at 20-50, 3.5 s unknown | C [S: Euro NCAP 2026 3-4 s; EU 2023/2590 3.5 s and 6 s caps] |
| Speed gate | on at 20 km/h, off after 2 s below 15 km/h | S (EU 2023/2590, 20 km/h) and C (today's hysteresis) |
| Blip tolerance | 0.3 s | D (gaze-deploy); S: at least 50 ms (EU 2023/2590) |
| VATS | 10 s in 30 s, cleared after 2 s on the road | S (Euro NCAP v1.2 1.2.2; 2023 reset 2 s) |
| Glance log | 2.0 s | C [S: Klauer et al. 2006] |
| Unresponsive after a warning | 3 s, return of at least 0.3 s | S (Euro NCAP v1.2 1.3.5); 0.3 s D |
| Open level | 0.7 quantile of 120 s of EAR | T (gaze-deploy) |
| Closure on / off | relative closure 0.45 / 0.36 | T (gaze-deploy, EAR source) |
| Microsleep | 1.5 s | C [S: Euro NCAP 1-2 s] |
| Sleep | 3.0 s | S (Euro NCAP v1.2 1.3.4) |
| Eyes closed escalation | 6.0 s | S (Euro NCAP v1.2 1.3.5) |
| Closure-alert arming | open level resting on 30 s of EAR samples (151 on the 0.2 s grid in its 120 s window) | C (architect decision after T4) |
| Open level re-learned | face back after 10 s or more without one; forced recalibration | D (10 s = the calibrator's gap check) |
| Look-down suspension (microsleep and sleep only) | last readable gaze below 8.0 model deg down (at most 2 s old), or head down more than 30 deg | C (Stoller and Meyer 1994 cited, not verified); 2 s D |
| Non-frontal suspension | head yaw against the camera over 45 deg | C; 45 deg D, measured on 100-Driver tune streams |
| Eyes-closed escalation never suspended | 6.0 s of wall-clock closure | D (review fix; needs architect confirmation) |
| PERCLOS advisory | relative closure 0.45 or more for 15 % of 60 s (12 % with 3 yawns in 15 min); pose-suspended frames left out | 60 s and 15 % C; the measure D (not P80); 15 % on this measure needs approval; 12 % and 3 yawns D |
| Yawn | mouth ratio above 0.6 for 3 s | S (GB/T 41797-2022) |
| State hold, degraded | 1 s, 2 s | D (gaze-deploy) |
| Critical | step 2 s, 4 levels, clear 1 s, no-return 3 s, stand-down 30 s | C (DashPal 3.6); 3 s S (Euro NCAP) |
| Warning length, repeats | 10 s; advisory once per 10 min; re-alert 15 s, VATS after glance 30 s | C (DashPal 3.6) |
| No-face moving rule | 10 km/h held 3 s with 3 readings or 6 s; unknown 3 s; restart 5 s | C (DashPal 3.6) |
| Aim watch | bad under 0.50, good from 0.60, head 15 deg, 120 s each way | C (DashPal 3.6) |
| Camera stall | 1 s without a FRAME | C (architecture section 6) |

## Where it differs from gaze-deploy's runtime

These are the switches that `reference_mode` turns back: the 8 degree median refinement and the head-motion gate in the calibrator; the speed tiers (gaze-deploy used 3.0 s for mirror glances and 2.0 s for cabin glances) and the speed gate with hysteresis; VATS cleared after 2 s instead of 1 s; microsleep at 1.5 s instead of 1.0 s; the closure-timer suspension; the arming of the closure alerts and the re-learning of the open level; a return to the road needs 0.3 s instead of one frame; the head-pose fallback. One fix: gaze-deploy starts VATS at 10 s minus a tiny tolerance but clears it below exactly 10 s, so a window holding exactly 10.0 s of off-road time can make VATS start and stop again and again. With this engine's 2 s clear and without the fix, LBW tune drive 10 gave 14 VATS between 226.5 and 233.3 s; with the fix it gives 1 (`build_review/T4/check_vats.py`). gaze-deploy's own recorded run of drive 10 has no VATS at all: the flaw is in its code, but with its 1 s clear and its category timers it does not show on that drive. The engine clears VATS only below 10 s minus the same tolerance. Additions with no gaze-deploy counterpart: glance logging, PERCLOS advisory, yawns, the output adapter, the aim watch and STATUS.

## The C twin

`firmware/components/dms_engine/` is the engine in C99 for the XIAO (ESP-IDF component) and the host (plain Makefile and CMake). Its README gives the API, the build and the numbers below with their commands. It implements the product path of `dms` and the reference-mode switches, with the same outputs: events with id, tier, audible, detail and BLE detail code, time, start and value; sound, chime, critical level, eyes_closed, STATUS and camera_ok, the aim state, and the engine's per-frame values. Its configuration is a C struct generated from `dms/config_default.json` by `tools/gen_dms_engine_config.py`, so both engines use the same numbers; the same script gives the host tests a ctypes copy of the struct to run the C engine with any configuration. It never allocates memory: the state is one plain struct (about 1.5 MB, measured with `sizeof`; it belongs in PSRAM), with every buffer sized from the configuration and a 30 frames per second bound, and it can be copied with memcpy.

Precision: times and every timer and running sum are double (uptimes reach 1e5 s while the timer edges use 1e-9 s tolerances; the PERCLOS sums add and subtract for hours). The per-frame geometry is double too: it costs little and keeps the host build equal to `dms`. The one large loop, the histogram blur, runs in float32, and the bins within 1e-4 of the float maximum are re-evaluated exactly in double in numpy's order, so the chosen peak is the reference's. Three once-a-second loops (the spherical median of the head directions, and the weight and projection of each sample in the centre refinement) are where double would be expensive on the ESP32-S3, which has no double-precision hardware: the build option `DMS_ENGINE_FAST_GEOMETRY=1` runs them in float32, and the ESP-IDF component uses it.

Parity (host, `tests/test_engine4_c_parity.py`, `tests/test_engine4_c_scenarios.py`, `tools/engine_c_parity.py`): with numpy's product order on the parity host (`DMS_ENGINE_NP_ROUNDING=1`), every output field matches `dms` on every frame of the 216 tune streams (501,677 frames) in the product configuration with speed unknown, with a synthetic phone context, and in reference mode; all engine-level unit-test scenarios pass on the C engine and match `dms` call by call. The device arithmetic (plain products) and the float32 centre loops differ from `dms` only through rounding; the measured differences are in `docs/rewrite/tracks/T7.md`. The largest single cause is the histogram-edge rounding of a calibration's first sample (above): which bin it lands in depends on the last bits of a matrix product. In a few 100-Driver units with a 3 s prefix this cascades through the young centre, and there the deviations differ by up to 35 degrees (head deviations up to 45 degrees in the ESP-IDF build) for some seconds. On the product streams the events are the same; the off-road state differs on 4 frames (double) or 10 frames (ESP-IDF build) of 501,677, glance_s by up to 1.67 s and vats_s by up to 0.8 s, and 2 event times differ (ESP-IDF build). `tests/test_engine4_c_parity.py` checks both device builds against written bounds.

CPU on the ESP32-S3 (estimate from operation counts, `tools/engine_c_cost.py`; nothing ran on the device): with the float32 centre loops, about 2.7 ms per step on average (4 % of one 240 MHz core at 15 fps) and about 41 ms for the worst step, the once-a-second centre update with full buffers; with the double loops the worst step would be about 0.42 s. These figures price arithmetic only. The state lives in PSRAM, and the once-a-second loops stream far more than the data cache holds; at an assumed 40 MB/s effective PSRAM bandwidth this adds about 69 ms to the worst step (worst step about 110 ms, 10 % of one core on average). Stack: 6.4 KB at most per call (compiler call graph, `tools/dms_engine_stack.py`); the engine task needs at least 12 KB.

## How it was checked

Unit tests: `tests/test_engine4_timers.py`, `tests/test_engine4_drowsy.py`, `tests/test_engine4_adapter.py`, `tests/test_engine4_robustness.py`, `tests/test_engine4_headfallback.py`; the C twin: `tests/test_engine4_c_parity.py`, `tests/test_engine4_c_scenarios.py` and `tests/test_engine4_c_stack.py` (run all with `.venv/bin/python -m pytest tests/test_engine4_*.py`; measured 2026-11-29 after the review fixes: see `docs/rewrite/tracks/T7.md`). The BLE event record is checked field by field against the frozen C encoder (`ble_link_make_event`) through the host build.

Equivalence: `tools/engine_streams.py` runs gaze-deploy's own `inputs()` and DriverMonitor read-only, in gaze-deploy's interpreter, on its LBW and 100-Driver tune streams, and stores per-frame inputs and outputs in `build_engine/streams/`. `tests/test_engine4_equivalence.py` and `tools/engine_replay.py --equivalence` then require the engine in reference mode to give the same states, levels, deviations, glance and VATS timers, PERCLOS and events on every frame.

False-alarm replay: `tools/engine_replay.py` on the same tune streams. Results and the comparison with the false-alarm budget are in `docs/rewrite/tracks/T4.md`.
