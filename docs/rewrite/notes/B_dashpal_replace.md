# B. The DashPal parts being replaced: old pipeline, old engine, app contract, lessons

Scope: what firmware 3.6 (branch `firmware-3.0`, PROD_SPEC "Firmware 3.6, engine dms-core 3.6") does today on the XIAO ESP32S3 Sense alone, so the two-board rewrite (Grove Vision AI V2 for vision, XIAO for BLE, engine output and buzzer) keeps what the RoadWise app depends on and does not repeat old mistakes. Every fact below comes from files in this repository or the RoadWise-V2 repository (read-only); file:line references are to the current tree. No outside web source was needed for this note.

## 1. The old per-frame pipeline

### 1.1 Camera and capture

The camera was the Sense board's OV3660 (OV2640 also supported), 640 x 480 RGB565, clocked at PLL x16 / PCLK /3 so a VGA frame takes 45 ms (22.2 fps sensor rate) (`main/app_config.h`, `APP_OV3660_PLL_MULT`).

Capture: the LCD_CAM DMA wrote a 30 KB ring in internal RAM, and a GDMA memory-to-memory pair copied each 12-line half into a PSRAM frame buffer; 5 frame buffers with a patched esp32-camera "GRAB_LATEST" that keeps one completed frame waiting so the pipeline always takes the newest frame (`docs/COMPACT_PIPELINE.md` "How the capture works now", `main/camera_xiao.h`).

Why it was built that way: with the DMA writing PSRAM directly, 37 % of live frames were corrupted (rows shifted, false colours) while the models ran; a CPU memcpy slowed the face model by about 15 % by evicting the shared data cache. A frame interrupted by a flash write or erase (the flash cache off) is dropped, never delivered damaged (`COMPACT_PIPELINE.md` sections 2 and 5).

`camcheck N [pattern]` switched the sensor to a digital test pattern (0x82) and compared every live frame bit for bit under full model load: 0 corrupted in 2,220 frames after the fix (`main/camcheck.c`, `COMPACT_PIPELINE.md` "Camera integrity").

Focal constant: `APP_FOCAL_SCALE` 0.770 (fx / W) is the OV2640 66-degree lens value; it was never measured for the OV3660 module, and the gaze model built each eye's viewing ray from it ("a 10 % error turns the gaze by about 1 degree for an eye 10 degrees off axis", `app_config.h`).

### 1.2 Models (all distilled "compact" int8 networks, TFLite Micro + ESP-NN)

| model | input | MACs | file size | isolated invoke on board (3.5 kernels) | role |
|---|---|---|---|---|---|
| face detector (`face_detector_compact.tflite`, BlazeFace-style) | 128 x 128 letterbox, space-to-depth 4 | 9.73 M | 99 KB | 39.0 ms (+ letterbox crop about 10 ms) | acquisition only; 896 anchors, score 0.5, weighted NMS IoU 0.3 |
| face model (`face_landmarks_compact.tflite`, MobileOne-style, esp-landmarks F_sc) | 96 x 96 crop | 4.94 M | 309 KB | 18.4 ms | 478 landmarks + presence logit |
| eye model (`eye_landmarks_compact.tflite`, E_fin2), run twice | 64 x 32 per eye, right eye mirrored | 1.76 M per eye | 85 KB | 6.3 ms per eye | 21 lid + iris points per eye, plus output[42]: P(closed) = sigmoid(2 x out) |
| gaze (egaze R3: 2-member int8 eye CNN in one graph + 2 float joint heads, `egaze.c`) | the two eye crops + eye rays + head rotation from non-eye landmarks | 1.72 M per eye + 4 x 5.3 k float | 131 KB int8 + 43 KB float | gaze CNN 7.9 ms per invoke; about 13 ms per frame in the running pipeline | 3-D gaze unit vector, average of the 2 members |
| phone-at-ear (`behavior_int8.tflite`, esp-behavior) | 96 x 96 face-anchored crop | 5.5 M | not stated | 17.6 ms | PHONE_HANDHELD input |

Sources: `COMPACT_PIPELINE.md` "Models" table and the firmware 3.5 table, PROD_SPEC section 3.

Accuracy reported (held-out LBW drivers): gaze 5.11 degrees mean on every tracked frame; 4.63 / 6.14 / 7.95 / 11.28 degrees for head yaw 0-10 / 10-20 / 20-30 / over 30 degrees; synthetic camera-placement grid (azimuth +-50, elevation -20 to +40) 8.94 degrees mean, 15.4 worst cell; face lost on 1.8 % of grid views (PROD_SPEC section 3 table; `COMPACT_PIPELINE.md` "Round 3").

### 1.3 Crop logic

- Tracking ROI from the previous frame's landmarks: landmark bounding box, rotation from landmark 33 to 263, square on the long side, scaled x1.5 (MediaPipe RectTransformation); detector ROI from the detection box with the eye-keypoint rotation, same x1.5 (`main/glue/mp_glue.h` lines 22-24, 76-79).
- Detector policy: runs only when no face is tracked (`device.redetect_every_n` 0, MediaPipe VIDEO policy). If the face model's presence falls below 0.5 on a tracked frame, the detector runs again on the same frame once (`main/pipeline.cc` lines 287-325).
- Driver-first re-acquisition (`mp_pick_face`): once a face has been tracked, a candidate more than 0.15 frame widths from the last tracked place and narrower than 0.6 x its width is skipped for 30 s; if only such faces exist, the best goes to the engine as "another face" but is not tracked (`pipeline.cc` lines 150-195, 312-318; DESIGN section 1).
- Eye crops: centre midway between outer and inner eye corners (33/133, 263/362), width = 2 x max(corner distance, 0.25 x IOD), height = half the width, rotated by the face roll, right eye mirrored; the eye model's 21 points replace the face model's lid and iris points; the same two int8 crops feed the gaze CNN (`main/glue/mp_compact.c` lines 182-202).
- Crops write the model's space-to-depth int8 input directly, bilinear in fixed point, bit-identical to the Python twin `dms/compact_pipeline.py`.

### 1.4 Scheduling and rates

- Core 1 (pipeline task): camera grab, face crop (upper 60 of 96 rows), face model, right eye. Core 0: a helper task crops the lower rows and runs the left eye in parallel; the back end runs one frame behind (image statistics, gaze every 2nd frame, phone model at most every 800 ms with a face, front end, engine, buzzer/LED, logs, BLE). Bluetooth controller and host also on core 0 (`app_config.h`, `COMPACT_PIPELINE.md` section 3).
- Gaze cadence: every 2nd frame (`device.gaze_every_n` 2; `main.cpp` line 1096); in between, the last gaze is reused with its age (at most one frame old). Landmark rules (eyes, head, mouth) run every frame.
- Phone model: 1.25 Hz (`bhv_config.h` line 21, `BHV_RUN_PERIOD_MS` 800), only with a face.
- Other rates: feature log 5 Hz (`log.feature_rate_hz`), status line every 10 s, per-frame USB JSON while a PC is attached, event clips 320 x 240 JPEG at 1 frame/s (10 s before, 5 s after), aiming picture 160 x 120 grey JPEG at up to 4 fps, AIM score frames at most 5 per second.

### 1.5 Timings measured on the board (firmware 3.5, `COMPACT_PIPELINE.md` lines 38-53; PROD_SPEC section 3 "Performance")

| condition | frame rate |
|---|---|
| face tracked, every model on, BLE advertising, logs on | 20.7-21.8 fps (mean 21.3, 71 windows) |
| face tracked, USB viewer streaming | 20.2-21.7 fps |
| no face (detector every frame) | 18.1-18.5 fps |
| re-acquiring a lost face | about one detector frame (about 55 ms) |
| gaze every frame (`gaze_every_n` 1) | 21.1-21.2 fps, but core 0 saturated and the clip encoder starved |

Per tracked frame: core 1 = camera wait 2-5 + crop 6.3 + face 27-29 + eyes 7 + about 1.5 ms (40-42.5 ms in all); core 0 back end 33-34 ms wall time = image quality 6 + gaze 13 + phone model 3.5 + engine (front end + dms-core) 7.5 + outputs 3.5; helper 11 ms; core 0 idle about 10 %. Frames still lost: each 4 KB flash erase (35-65 ms) stops both cores and drops 1-2 frames; a window with a clip save can fall below 20 fps.

The engine state (`dms_core_t`) is 582,832 bytes (569 KB, PSRAM) and takes about 6-10 microseconds per step on a PC (DESIGN section 8 "Python <-> C parity"). On the board "engine" (front end + core) is 5-7.5 ms per frame.

History worth knowing: 2.x ran real MediaPipe Face Mesh V2 int8 (3.7 MB) at 2,961 ms plus a float16 gaze transformer at 9,192 ms: 0.07-0.11 fps (`COMPACT_PIPELINE.md` section 1).

## 2. The old engine (dms-core 3.6)

One engine, two implementations: Python reference `dms/` and the C99 twin `firmware/components/dms_core/`, proved event-for-event identical on 168 synthetic streams (851,571 frames) plus LBW sessions (`tests/test_c_core_parity.py`; largest double difference 4e-14). Every threshold lives in `dms/config.py`; `tools/gen_config_header.py` generates `dms_config_gen.h/.c` (struct, defaults, dotted-key table, event enum). It never sees pixels.

### 2.1 Interface

Input `dms_input_t` (`dms_core.h` lines 30-65): t; face; det_score; in_frame (share of landmarks in the image); gaze_yaw/pitch (camera frame, NaN when none) and gaze_age; head yaw/pitch/roll (landmark Procrustes on 33 rigid landmarks, Horn quaternion, template = mean of 20,000 frontalised LBW clouds); ear_r/l (6-point EAR on the weak-3-D cloud); eye_w_r/l; vis_r/l (far-eye gate); mar (inner lip 13-14 over mouth width 61-291); mouth_w (smile cue); iod; box_x/y; brightness and sharpness of the face region; sig[10] face-shape signature; speed_kmh, yaw_rate_dps (always NaN on device), local_min; lower_lid_r/l; closed_p_r/l (eye model's P(closed); NaN = absent); phone_handheld; phone_live; scene_luma (whole-frame mean luma); iris_x/y (pupils in the head frame); aim_place, aim_limit (camera placement score 0-1 and its limiting part).

The front end `dms_frontend_process` (`include/dms_frontend.h`) turns 478 MediaPipe-normalised landmarks (x/W, y/H, z/W) into that record; the firmware then sets closed_p, phone_handheld and scene_luma itself (`main.cpp` lines 688-702).

Output `dms_output_t` (`dms_core.h` lines 81-114): quality (TRACKING / HEAD_ONLY / LOST), gaze mode, smoothed and driver-relative gaze, zone, calibration status / ready / centre / radius, warmup, speed_known, attention buffer, openness, eyes_closed, closure_s, PERCLOS, fatigue score/level, `sound` (none / warning / critical / no_face), `chime` (one-shot now), `critical_level` (0-3, steps every 2 s), `aim_state` (0 undecided, 1 placed well, 2 needs re-aim), up to 16 events.

Calls the firmware uses: `dms_core_step`, `dms_core_reset` (new trip), `dms_core_force_recalibration` (button hold, console, app COMMAND 2, end of an aiming stream), `dms_core_tag_last_alert` (BOOT short press), `dms_core_end_trip` (sleep), `dms_core_summary`, `dms_core_aim_watch`.

### 2.2 Per-frame order (`dms/engine.py` header)

timing (frame period, dt clip, stream gaps) -> vehicle context -> quality -> eye closure -> gaze pipeline (median, blink hold, head-pose fallback, look-back) -> calibration (Stage 1, EMA, re-anchoring, posture, bump, driver change) -> driver-relative gaze and zone -> distraction D1-D3 -> drowsiness F1-F4, yawns, nods, PERCLOS -> fatigue -> monitoring-limited -> alert manager -> zone learning -> trip statistics.

### 2.3 Quality and gaze pipeline (DESIGN section 1, section 3)

- LOST: no face, detector score below 0.5, under 50 % of landmarks in frame, or "another face". TRACKING: face, head within +-40 degrees of the camera (up to 55 on an off-axis mount: usual yaw past 30 and head within 20 of it), at least one readable eye, a fresh gaze, brightness at least 20. HEAD_ONLY: anything between.
- Another face: jumps over 0.15 frame widths at IOD under 0.6x or over 1.67x; treated as no face until the driver is back; a nearer face staying 3 s or any face staying 30 s is accepted (driver-change check). Off below 2 fps.
- Smoothing: causal median of up to 5 samples within 0.3 s; zone hysteresis 2.5 degrees; a glance ends after 100 ms on the road; last valid gaze held through closures under 500 ms. All durations in frame time.
- Vertical gaze from the head: the gaze networks read relative pitch at a gain of about 0.1 on LBW, so when the head is at least 20 degrees below its resting pose and the eyes read at least 5 degrees down, pitch = min(gaze pitch, 1.5 x head pitch). HEAD_ONLY frames use 1.25 x the head turn as gaze.
- Low-rate guard: an off-road sample after an on-road one counts at most 0.5 s.

### 2.4 Calibration (DESIGN section 2, PROD_SPEC section 5)

- Per drive, automatic, nothing stored between drives (one calibration in RAM).
- Stage 1: samples at up to 10 Hz while TRACKING with eyes open (and, with phone speed, at 20 km/h or more); 1-degree 2-D histogram smoothed with sigma 2; centre = mode refined to the sample mean within 4 degrees; radius = 85th percentile inside the 15-degree main cluster, clamped 8-15 degrees.
- Ready within 60 s: early pass after 20 qualifying seconds if 80 % within 15 degrees and the older and newer halves' modes agree within 3 degrees; standard pass at 60 s with 70 %; deadline pass at 55 s with 65 % (tentative under 80 %); guaranteed tentative pass at 55 s (densest road-like mode, or the median head pose if eyes were never readable, detail `head`). CALIBRATED once per epoch.
- Tentative centre: on-road zones widened by a further 5 x (1 - c) degrees, D1 budget x (1 + 2 x (1 - c)), VATS and phone pattern silent until confirmed, a LONG_GLANCE sounds only if gaze was on the road at least 50 % of the last 30 s.
- Phone guard: a cluster at least 8 degrees above the dominant one holding at least 20 % of samples with 8 % more open eyes or a head 6 degrees higher means the dominant cluster is a phone/lap; the road is learned from the samples above.
- Never stops: EMA (tau 3 min, at most 0.5 degrees per minute); re-anchoring every 15 s on the last 180 s (at least 30 samples) when the window mode is confident and at least 2 degrees off (glides at 1 degree/s); posture change (IOD change 10 % or box shift 6 % of frame width held 10 s) restarts the re-anchor window and baselines; camera bump (3-s face-position median shifted at least 4 degrees of focal length at unchanged size and head pose, held 3 s) re-locks after 15 s; a wrong lock re-locks when two checks 15 s apart agree; a move down to the lap is never a re-lock; driver change after a 30 s face gap (5 s when the phone shows the car stopped) by IOD change over 25 %, box shift over 0.15 or signature distance over 4.0 (AUC 0.976 on LBW).
- Optional eye-centred road mode (off by default, `calibration.eyes_*`).
- LBW result: ready median 46.2 s, p90 55.6 s; centre error at session end median 0.61 degrees.

### 2.5 Zones (DESIGN section 3, `config.py` `default_zones`)

Degrees from the road centre, yaw positive toward the passenger, priority order: ROAD_CENTRE (circle, calibrated radius), REARVIEW_MIRROR (+20..+35, +5..+15), DRIVER_MIRROR (-60..-30, -12..+8), PASSENGER_MIRROR (+45..+60, -12..+5), CLUSTER (+-15, -25..-10), FORWARD_ROAD (-25..+30, -10..+12), FAR_LATERAL_DRIVER (beyond -60), FAR_LATERAL_PASSENGER (beyond +60), LAP (below -30), CENTRE_STACK (+15..+45, below -10), else OTHER. `vehicle.driver_side` RHD and `vehicle.camera_mirrored` mirror them. Mirror zones re-fitted during a trip by DBSCAN over fixations (`zone_learning.py`).

This is a fixed absolute zone map around a learned centre, not a rolling median "attentive zone"; the new design's rolling-window median zone replaces it.

### 2.6 Distraction (DESIGN section 4, PROD_SPEC section 4)

- D1 attention buffer (LONG_GLANCE, tier 2): 3.5 s without speed and at 50 km/h or more (EU ADDW), 6 s at 20-50 km/h, log only under 20 km/h; sensitivity low/high x1.15 / x0.85 (low capped 4.0 / 6 s). Drain 1.0x (centre stack, passenger, other; mirrors and cluster after 1.5 s grace), 1.25x lap and far lateral (far lateral gets 1.5 s shoulder-check grace after a head turn over 100 degrees/s or a mirror glance within 3 s). Refill 1 s/s after 0.1 s on the road; re-arms at 50 %; a LONG_GLANCE within 15 s of one that sounded is logged silent.
- D2 VATS (tier 2): 10 s of non-driving gaze in 30 s (mirrors and cluster never count); silent within 30 s of a sounded LONG_GLANCE.
- D3 PHONE_PATTERN (tier 1): three lap glances of at least 1 s in 30 s, once per 10 min.
- D4 (alert manager): no forward-road gaze within 5 s of a LONG_GLANCE/VATS (sounded or silent) -> UNRESPONSIVE `no_return` (critical). Only a return of at least 2 s cancels it (Euro NCAP); a known stop cancels; holds while the face is out of view; dropped after 30 s of absence.
- REPEATED_DISTRACTION: 3 distraction warnings in 10 min (log only).
- Logged: GLANCE (over 2 s, per zone), GAZE_CONCENTRATION, NO_SCANNING (15 s), mirror checks per minute.

### 2.7 No-face alert (DESIGN section 4 "No face", PROD_SPEC section 4)

FACE_LOST (tier 2) at 4 s of an armed absence clock; armed after 5 s of face in view or 30 s of moving. Sounds (two 200 ms beeps every 5 s, phone sound 6) only while a live phone reports the car moving (10 km/h held 3 s with 3 different readings or 6 s) and at the 20 km/h gate; never without a phone. Return frames must face the road (within 35 degrees of the usual direction, eyes not closed); drain 0.5x under 1 s; ends after 1 s of return frames. Too dark / too bright picture (whole-frame mean luma under 20 or over 235) is not judged unless a cause was seen (turn, fast turn 60 degrees/s, dropped head, closure 0.3 s, a cover after 2 s in light, a rejected face); a turn-only absence in such a picture ends after 15 s. Slump (face lost within 0.6 s of closed eyes 0.3 s or a head dropped 15 degrees) escalates to UNRESPONSIVE `no_return` at 9 s while moving. Out of view, no tier 1/2 alert starts except FACE_LOST and CAMERA_AIM.

### 2.8 Drowsiness and fatigue (DESIGN sections 5-6)

- Openness = (EAR - closed EAR) / (open EAR - closed EAR); open EAR = p90 of on-road frontal samples; closed EAR prior 0.25 x open, learned from the driver's blink minima at 15 fps or more. Closed below 0.3 in both eyes (nearer eye alone past 25 degrees yaw), open above 0.45.
- Look-down vs closure: each low-lid episode classified at the end of its 0.5 s onset from evidence (lower lid at least 0.012 eye widths below its on-road median, head at least 8 degrees below resting pitch, last open-eye gaze at least 15 degrees below centre; vetoed by a lower lid raised 0.03). With P(closed): closed at p 0.5 (open below 0.3, deep 0.6) when EAR agrees (openness under 0.6); while looking down the model decides alone at 0.7.
- F1 MICROSLEEP 1 s (audible only at the 20 km/h gate with phone speed), F2 SLEEP 3 s, F3 UNRESPONSIVE `eyes_closed` 6 s, or `no_return_critical` when gaze does not return 3 s after a critical with eyes open; F4 REPEAT_MICROSLEEP (2 in 10 min) forces fatigue severe; one microsleep holds DROWSY for 15 min; a nod with at least 0.5 s closed is a microsleep (`nod`). F1-F3 need at least 50 % of the closure's frames 80 % closed (removed 18 squint microsleeps on LBW). At a frame period over 0.25 s a closure needs 3 closed frames.
- PERCLOS P80 over 60 s, closures of at least 0.25 s only, reported at 4 fps or more. Yawn: mouth 2.5 x neutral for 2-12 s, slow open (checked at 10 fps or more), talking rejected (12 fps or more), laughing rejected; covered yawn counts 0.5. Head nod: 15 degrees down within 1 s with eyes under 0.5 open, recovery over 30 degrees/s within 2 s.
- Fatigue score each minute: PERCLOS .30, long blinks .20, blink duration .15, nods .15, yawns .10, gaze dispersion .10; the three eye-closure rows share .65 (below 15 fps the blink-duration rows drop out); population priors until a 10-min personal baseline (capped); x1.15 for trips over 2 h and at night 00:00-06:00 (phone time). Levels 40 / 60 / 80: EARLY (log only, every 20 min), DROWSY (warning, every 5 min), SEVERE (every 2 min); a fatigue warning sounds 3 s.

### 2.9 Camera aim, CAMERA_AIM and re-aim

- Aim score (setup picture only; never feeds the engine): lowest of five ramps over the landmark box margins (0.55 IOD sides, 0.40 top, chin up to 0.10 below), face size (IOD 0.090 frame widths good, 0.072 zero), head yaw (30 good, 50 zero) x pitch (-20..+20 good; -35, +30 zero), roll (35 / 55), face luma (30 / 20). Hint codes 0-13. `dms/aim.py`, `dms_aim.c`, `docs/AIM_LIMITS.md`.
- Aim watch (`dms/aim_watch.py`, `dms_core_aimwatch.c`): on face frames facing the road (head within 15 degrees of resting pose, learning allowed), placement (aim score without the light part) under 0.50 is bad, 0.60 or more good; the armed no-face state at speed is bad. Leaky buckets: 120 bad seconds less the others -> CAMERA_AIM (tier 1, detail frame/size/angle/roll/no_face) and aim_state 2; 120 good seconds less the bad -> aim_state 1. Restarts every trip, driver change, recalibration.
- Re-aim flag (`main/aim_flag.c`): kept in NVS across power cycles, sent as STATUS bit 7, set at aim_state 2, cleared at aim_state 1 or when an aiming stream that was on stops; that stop also recalibrates (`main.cpp` lines 722-729).
- The aiming stream (COMMAND 10) sends a 160 x 120 grey JPEG (4 x 4 box mean of the VGA frame, quality adapted toward 3 KB, at most 6144 bytes) at up to 4 per second plus AIM frames at up to 5 per second (`BLE_PROTOCOL.md` 3.4-3.5). It needs live camera frames and per-frame landmarks/head pose on the BLE side.

### 2.10 Alert manager, tiers and stop rules (`dms_core_alerts.c` lines 39-230, DESIGN section 7)

- Tiers: 0 log, 1 advisory (plays once; repeat limit 10 min per type; never while a critical sounds), 2 warning (distraction warning repeats until gaze returns, at most 10 s; fatigue warning 3 s; no-face continuous), 3 critical (escalates every 2 s, levels 0-3; clears after eyes open and on the road 1 s; before ready open eyes alone clear it).
- Log-only tier 1: FATIGUE_EARLY, REPEATED_DISTRACTION, MONITORING_LIMITED.
- Before ready only MICROSLEEP, SLEEP, UNRESPONSIVE, the fatigue warnings (microsleep hold), FACE_LOST and CAMERA_AIM may sound. During the first 60 s warm-up after ready, only LONG_GLANCE, FACE_LOST, fatigue warnings and CAMERA_AIM of tiers 1-2 sound.
- Critical stand-down: face gone 30 s with no known speed of at least 10 km/h -> CRITICAL_STAND_DOWN (log).
- Output priority: critical, no face, warning. `shadow_mode` silences outputs but keeps `audible`.
- `audible` = "the engine would sound it" given speed gates and rules; independent of mute, shadow mode and routing. The app scores on it.
- Speed context (`context.py`): no phone speed -> camera-only policy, all gates open (assumed 50 km/h policy selector). With phone speed: tiers 1-2 and MICROSLEEP from 20 km/h until under 15 km/h for 2 s; SLEEP and UNRESPONSIVE at any speed; under 10 km/h for 3 s = stopped (ends a distraction warning and pending D4); calibration learns only at 20 km/h or more.

### 2.11 Sounds, LED and button (PROD_SPEC section 7, `main/buzzer_tones.c` lines 29-49, `main/alerts.h` lines 16-44)

- Passive buzzer on D0 (GPIO1), LEDC 50 % PWM, 10-bit. Typed sounds (`device.alert_sounds` 1): looking away 1900/2200 Hz double pip every 1.5 s rising after 4 s and 8 s; drowsy 3000/2700 Hz staccato; eyes closed / unresponsive 2800/3300 Hz siren with shrinking pause up to 3900 Hz chirps; no face 1760/1480 Hz pair every 5 s; unsafe (phone) 2900/2500/2100 pips; detection ready, boot, identify, paired, camera view chords at 2093-3951 Hz; button ticks 1400/1800 Hz; tier mode: chime 2637/2093, warning 2400/2900, critical 2800/3300 to 3100/3600.
- Several pitches sit below the new 2-4 kHz window: no face (1480/1760), button (1400/1800), looking away level 0 (1900). They must be re-pitched; rhythms (the distinguishing cue) can stay.
- Status LED (GPIO21) patterns and the BOOT button (GPIO0): short press tags the last alert; 5 presses open the pairing window; 10 presses forget every phone; hold 3 s recalibrates. Pairing recovery depends on this button.

## 3. Settings

### 3.1 What the app can and cannot change

The RoadWise app writes no engine or device setting. There is no settings frame in link v3: phone-to-dashcam frames are only STATE, ACK, ALERT_ACK, TIME_PING, RESUME, COMMAND (`BLE_PROTOCOL.md` 3.2). The only path from BLE into the engine is COMMAND 2 recalibrate (`ble_gatt.c` line 169 injects `CMD_CALIB`). Settings change only over USB (`set`, `config.json`; `app_settings.c`, `config_edit.c`, `console_fs.c`).

What the app does send, and the new firmware must still honour:

| app input | meaning | consumer |
|---|---|---|
| STATE `can_play` (bit 0) | routing target | ble_link |
| STATE `buzzer_too` (bit 1) | the app setting "Also beep on DashPal": buzzer plays as well | ble_link |
| STATE `drive_active` (bit 2), `speed_valid` (bit 3), `speed_cms` | phone GPS speed during a recorded drive | engine `speed_kmh` (held 10 s), aiming gates |
| STATE `local_min` | local time | engine fatigue night factor |
| STATE freshness (TTL 1-5 s) | "live phone" | engine `phone_live` (no-face alert), routing |
| COMMAND 1 identify, 2 recalibrate, 3 open pairing window, 4 forget me, 5 pair confirm, 6 test sound (arg 1-5), 7 hello, 8 setup done, 9 setup cancel, 10 aim start/stop/query, 11 view ack | | link, buzzer, engine (2) |
| TIME_PING, RESUME, ACK, ALERT_ACK | clock, event replay, routing | link |

### 3.2 What the app reads (must stay byte-identical)

- INFO: proto 3..3, `fw_major.fw_minor`; the app's re-aim feature needs firmware 3.6 or later (`RoadWise-V2/src/dashcam/reaim.ts` line 26 `REAIM_MIN_FIRMWARE = [3, 6]`). The new firmware must report a version at or above 3.6, or re-aim disappears.
- EVENT: `ev` 0-32 in the frozen order, `tier_aud` (tier bits 0-1, audible bit 7), `detail` codes 1-5, `value_x10`, `t_ms`, `dur_ds` (section 4 below).
- STATUS: `state` 0 booting, 1 no_face, 2 calibrating, 3 monitoring, 4 limited, 5 paused, 6 camera_error; `flags` bit 0 muted, 1 pairing window, 2 time synced, 3 calibrated (engine `calibrated`/ready), 4 primary, 5 buzzer active, 6 live (a blink seen in the last 60 s: `ble_live_update` on `out.eyes_closed`), 7 re-aim; `fps_x10`; `temp_c`; `bond_count` (`main.cpp` lines 731-740).
- ALERT: `sound` 1 glance, 2 drowsy, 3 wake, 4 phone, 5 chime, 6 no_face; `tier`; `level` 0-3; `mode`; `route`.
- AIM: score 0-100, hint 0-13, flags, iod, yaw, pitch; VIEW records of the grey JPEG.
- App scoring (`RoadWise-V2/src/dashcam/episodes.ts` lines 20-29, `facts.ts` line 143): only audible events; drowsy evidence = MICROSLEEP (0), SLEEP (1), UNRESPONSIVE (2) with detail 2 `eyes_closed`; eyes-off evidence = UNRESPONSIVE with detail 1 `no_return` (D4 and the slump escalation); UNRESPONSIVE detail 3 `no_return_critical` joins an episode but never starts one; FACE_LOST is never evidence; fatigue events are stored, never scored. The app scores only at 10 mph (16.09 km/h) or more.

### 3.3 Device settings (`main/app_settings.c` lines 48-110; PROD_SPEC section 11)

Aliases: `driver_side`, `sensitivity`, `tz_offset_min`, `units`, `camera_mirrored`, `shadow_mode`. Device keys: `device.gaze_every_n` (2), `redetect_every_n` (0), `overheat_c` / `overheat_clear_c` (80 / 70), `clips`, `clip_pre_s` (10), `clip_post_s` (5), `clip_quality` (60), `clip_fps` (1), `log_features`, `serial_frames` (1), `buzzer_gpio` (1 = D0; D6 refused because the boot ROM prints on it; -1 none), `buzzer_active_low`, `buzzer_type` (passive/active), `alert_sounds` (1), `behavior` (1), `behavior_margin_q` (32), `ble` (1), `ble_ack_ms` (750; 300-1500). Engine: `alerts.calib_done_beep`, `log.feature_rate_hz`. Several of these (gaze cadence, redetect, clip capture, camera mirror, phone model) belong to the Vision AI side in the new split.

### 3.4 Every engine config key (369 keys, `dms/config.py`; dump of `DmsConfig()` defaults)

- `front_end` (9): focal_scale 0.75, tta, extraction, stat_warmup_frames 30, stat_window_s 120, stat_hist_lo/hi +-0.2, stat_hist_bin 0.0025, stat_min_openness 0.6.
- `vehicle` (8): driver_side LHD, camera_mirrored false, sensitivity normal, assumed_speed_kmh 50, tz_offset_min 0, units kmh, seed_yaw_deg / seed_pitch_deg NaN.
- `quality` (34): min_detector_score 0.5, min_in_frame_fraction 0.9, lost_in_frame_fraction 0.5, max_head_yaw_deg 40, offaxis_head_yaw_deg 55, offaxis_rel_deg 20, offaxis_min_usual_deg 30, other_face_box 0.15, other_face_iod_ratio 0.4, other_face_accept_s 30, other_face_closer_s 3, min_eye_visibility 0.5, min_brightness 20, min_sharpness 0, gaze_max_age_s 1, head_only_gain 1.25, lost_turn_window_s 0.6, lost_turn_speed_dps 60, lost_turn_yaw_deg 35, lost_turn_max_s 8, occlusion_notice_s 10, face_lost_arm_s 5, face_lost_s 4, face_back_s 1, face_drain_rate 0.5, face_drain_below_s 1, slump_escalate_s 9, slump_closure_s 0.3, blind_luma_lo 20, blind_luma_hi 235, blind_onset_s 1, blind_cover_seen_s 2, blind_turn_s 15, face_unseen_arm_s 30.
- `timing` (8): max_dt_s 0.5, dt_clip_period_factor 2.5, dt_gap_factor 6, gap_reset_s 2, single_sample_s 0.5, low_rate_period_s 0.25, low_rate_min_closed_frames 3, blink_stats_min_fps 15.
- `smoothing` (5): median_window_s 0.3, median_max_samples 5, zone_hysteresis_deg 2.5, glance_end_s 0.1, blink_hold_s 0.5.
- `context` (22): alert_min_speed_kmh 20, alert_off_kmh 15, alert_off_hold_s 2, critical_min_speed_kmh 0, highway_speed_kmh 50, stationary_kmh 10, stop_hold_s 3, and 15 yaw-rate keys (straight / turn / curve / lane change) that the device never feeds (yaw rate always NaN).
- `calibration` (77): histogram (yaw/pitch range +-70 / +-50, bin 1, sigma 2, refine 4, sample 0.1 s), speed gate 20, early pass (20 s, 0.8, stable 3), collect 60, deadline 55 / 0.65, force 55, tentative (widen 5, budget gain 2, ramp 30), plausibility (8 deg, 0.2, EAR ratio 1.08, head 6), max_collect 180, check 1 s, cluster 15, confidence 0.7, radius p85 clamped 8-15 (default 10), provisional 15 s, EMA tau 180 / 0.5 deg per min, recentre (window 180, min 45 s, 30 samples, every 15 s, drift 2, posture 2, refine 1.5, glide 1 deg/s), posture (10 s, IOD 0.1, box 0.06, persist 10, hold 180), uncalibrated widen 5, widen_until_confirmed, baselines (EAR p90, MAR p50, frontal 20), bump (3 / 30 s, 4 deg, IOD 0.1, head 6, persist 3, min long 20, relock 15), driver change (gap 5 / 30 s, compare 8 s, IOD 0.25, box 0.15, signature 4.0, min 8 s), eyes-centred mode (10 keys).
- `zone_learning` (14): enabled, fixation 0.2 s within 2 deg, 400 points, DBSCAN eps 3.5 / 6 pts, cluster 10 points over 300 s, median under 1 s, anchor 12 deg, axis 3 deg, 2 SD, margin 1.5, every 300 s.
- `distraction` (44): buffers 3.5 / 6 / 3.5, sensitivity 1.15 / 0.85, low caps 4 / 6, refill 1.0 after 0.1 s, re-arm 0.5, grace 1.5 / 1.5, drains 1.0 / 1.0 / 1.25 / 1.25, realert 15 s, shoulder 100 deg/s and 3 s, head-pitch fusion (1.5, 20, 5), tentative on-road share 0.5 over 30 s, VATS 30 / 10 / 0.5 / 30, phone pattern (1 s, 3, 30 s, 600 s), handheld repeat 60 s, unresponsive 5 / return 2, repeat 3 in 600 s, log glance 2 s, mirror check 0.2 s, PRC (8 deg, 60 s, 0.92, 3 deg), no scan 15 s.
- `drowsiness` (64): openness 0.3 / 0.45, near-eye yaw 25, closed EAR prior 0.25 (0.15-0.6, learn 3), open EAR prior 0.3 (window 600, 1 s), look-down evidence (head 8, gaze 15, age 1 s, lid 0.012, veto 0.03, onset 0.5, share 0.5, lid pitch gain 30 / 0.6), probability thresholds (0.5 / 0.3 / 0.6 deep / 0.7 look-down / 0.5, max openness 0.6, look-down openness 1.0 / 1.0, look_down_min_s 1.5), deep share 0.5, microsleep 1 / sleep 3 / unresponsive 6 / critical return 3, repeat 2 in 600, hold 900, long blink 0.5, min blink 0.05, PERCLOS (0.2, 0.25 s, 60 s, 4 fps), yawn (2.5, 2 s, 12 s, floor 0.2, prior 0.05, slow 1.5 / 0.25 s at 10 fps), speech (12 fps, 3 Hz, 0.4), smile 1.12, covered yawn (10 deg, 0.2-0.6, 2 s), nod (15 deg, 1 s, 0.5, 30 deg/s, 2 s, closure 0.5).
- `fatigue` (42): speed 20, learn 600 s, priors and baseline caps, update 60 s, targets and weights (PERCLOS 0.15 / .30, long blinks 3 pm / .20, blink duration 1.5x / .15, nods 2 / .15, yawns 3 / .10, dispersion 0.5 / .10), long trip 7200 s x1.15, night 0-360 min x1.15, levels 40 / 60 / 80, repeats 1200 / 300 / 120 s.
- `alerts` (15): warning_beeps_s 3, warning_max_s 10, critical_step_s 2, critical_levels 4, critical_clear_s 1, face_gone_stop_s 30, no_face_restart_s 5, no_face_unknown_s 3, no_face_move_hold_s 3, no_face_move_readings 3, no_face_move_hold_max_s 6, advisory_repeat_s 600, warmup_s 60, shadow_mode false, calib_done_beep false.
- `log` (2): feature_rate_hz 5, fatigue_timeline_s 60.
- `aim` (24): score ramps (sides 0 / 0.55, top 0 / 0.40, bottom -0.20 / 0.10, IOD 0.072 / 0.090, yaw 30 / 50, pitch up 20 / 30, pitch down -20 / -35, roll 35 / 55, luma 20 / 30, good 0.90) and watch (bad 0.50, ok 0.60, head 15, raise 120 s, clear 120 s).
- `zones`: the 10-zone list.

A demo profile `firmware/xiao_esp32s3_sense/demo_config.json` shortens calibration, budgets and warm-up for desk demos.

## 4. Events the engine emits (to logs, USB, BLE and the buzzer)

Enum order is frozen and append-only (`dms/alerts.py` lines 21-72; tiers lines 75-90; log-only set line 94); `ev` on BLE is this index. Emission sites are `dms_ev_push` calls in `firmware/components/dms_core/src/`.

| ev | event | tier | emitted at | value | detail (BLE code) | audible rule |
|---|---|---|---|---|---|---|
| 0 | MICROSLEEP | 3 | `dms_core_drowsiness.c:93` | closed s | "" or `nod` (4) | alert_ok (20 km/h gate) |
| 1 | SLEEP | 3 | `dms_core_drowsiness.c:284` | closed s | - | critical_ok (any speed) |
| 2 | UNRESPONSIVE | 3 | `dms_core_drowsiness.c:288` | closed s | `eyes_closed` (2) | critical_ok |
| 2 | UNRESPONSIVE | 3 | `dms_core_alerts.c:164` (D4) | s since warning | `no_return` (1) | critical_ok |
| 2 | UNRESPONSIVE | 3 | `dms_core_alerts.c:178` (F3) | 3 | `no_return_critical` (3) | critical_ok |
| 2 | UNRESPONSIVE | 3 | `dms_core_engine.c:823` (slump out of view) | absence s | `no_return` (1) | 1 |
| 3 | LONG_GLANCE | 2 | `dms_core_distraction.c:226` | glance s | zone name (0) | speed gates |
| 4 | VATS | 2 | `dms_core_distraction.c:236` | off-road s in window | - | alert_ok and not stopped |
| 5 | FACE_LOST | 2 | `dms_core_engine.c:818` | absence s | - | moving at 20 km/h with live phone |
| 6 | FATIGUE_DROWSY | 2 | `dms_core_fatigue.c:195` | score | - | speed gates |
| 7 | FATIGUE_SEVERE | 2 | `dms_core_fatigue.c:198` | score | - | speed gates |
| 8 | FATIGUE_EARLY | 1 | `dms_core_fatigue.c:192` | score | - | log only |
| 9 | PHONE_PATTERN | 1 | `dms_core_distraction.c:244` | lap glances | - | 1 |
| 10 | REPEATED_DISTRACTION | 1 | `dms_core_alerts.c:205` | 3 | - | log only |
| 11 | MONITORING_LIMITED | 1 | `dms_core_engine.c:664` | s unmonitored | - | log only |
| 12 | GLANCE | 0 | `dms_core_distraction.c:122` | s | zone | - |
| 13 | LOOK_BACK | 0 | `dms_core_engine.c:494` | head speed | - | - |
| 14 | YAWN | 0 | `dms_core_drowsiness.c:300` | 1 or 0.5 | `covered` | - |
| 15 | HEAD_NOD | 0 | `dms_core_drowsiness.c:427` | depth deg | - | - |
| 16 | REPEAT_MICROSLEEP | 0 | `dms_core_drowsiness.c:99` | count | - | - |
| 17 | GAZE_CONCENTRATION | 0 | `dms_core_distraction.c:269` | PRC | - | - |
| 18 | NO_SCANNING | 0 | `dms_core_distraction.c:259` | s | - | - |
| 19 | FATIGUE_LEVEL | 0 | `dms_core_fatigue.c:187` | score | level name | - |
| 20 | CALIBRATED | 0 | `dms_core_calibration.c:512`, `:550` | radius | `stage1` / `tentative` / `head` | optional ready beep |
| 21 | CALIBRATION_LOW_CONFIDENCE | 0 | `dms_core_calibration.c:521`, `:574` | fraction | - | - |
| 22 | CALIBRATION_RESET | 0 | `dms_core_engine.c:114` | 0 | - | - |
| 23 | CAMERA_BUMP | 0 | `dms_core_calibration.c:839` | shift deg | - | - |
| 24 | DRIVER_CHANGE | 0 | `dms_core_calibration.c:939` | signature distance | reasons | - |
| 25 | RECENTRED | 0 | `dms_core_calibration.c:514`, `:595`, `:708` | deg moved | `stage1` / `confirm` / `drift` / `posture` / `bump` / `relock` ... | - |
| 26 | POSTURE_CHANGE | 0 | `dms_core_calibration.c:767` | IOD ratio | - | - |
| 27 | ZONE_LEARNED | 0 | `dms_core_learning.c:185` | fixations | zone | - |
| 28 | NUISANCE_TAG | 0 | `dms_core_engine.c:120` | s since alert | tagged type | - |
| 29 | MONITORING_RESTORED | 0 | `dms_core_engine.c:670` | 0 | - | - |
| 30 | PHONE_HANDHELD | 1 | `dms_core_engine.c:636` | 1 | - | alert_ok |
| 31 | CRITICAL_STAND_DOWN | 0 | `dms_core_alerts.c:197` | s gone | `face_gone` (5) | - |
| 32 | CAMERA_AIM | 1 | `dms_core_aimwatch.c:54` | bad s | frame/size/angle/roll/no_face (0) | 1 |

Final `audible` is decided by `voice()` in `dms_core_alerts.c` lines 39-114 (out-of-view, pre-ready, warm-up, repeat limits).

Output path per event (`main/main.cpp` lines 806-812): USB JSON line, `events.jsonl` (not for HIL frames), BLE EVENT (live monitoring only), clip request if `clip` (warning and critical), phone-model reset on DRIVER_CHANGE / CAMERA_BUMP. BLE encoding: `ble_link_make_event` and `detail_code` (`main/ble_link.c` lines 1507-1535): `t_ms` = uptime ms, `dur_ds` = (t - t_start) in 0.1 s, `value_x10` = round(value x 10) clamped to int16, unknown detail text -> 0. Events get a per-boot `seq`, kept in a 256-event ring for replay.

Sound path: the engine's `sound` / `chime` / `critical_level` plus the events -> `alert_sounds_select` (`main/alert_sounds.c` lines 107-140) picks the buzzer pattern; `alert_sounds_phone_cont` / `_phone_once` (lines 142-170) pick the phone ALERT sound code (critical -> 3 wake, no face -> 6, warning -> 2 drowsy if a fatigue warning is running else 1 glance or 4 phone, one-shots -> 4 phone for PHONE_PATTERN / PHONE_HANDHELD else 5 chime); `app_sound_set` (`main.cpp` lines 119-143) asks the BLE link first (route to phone, gate the buzzer, hold one-shots) and drops the no-face sound when there is no link. Event-to-category map: `alert_sounds.c` lines 11-53.

## 5. Lessons documented in the repository

1. Plain int8 PTQ of the real MediaPipe face mesh fails: 16.7 crop-px mean landmark error and presence sign lost on 37 of 64 crops, because per-tensor activation ranges spread 25-29x across channels. Cross-layer equalisation + MSE ranges got 2.45 px; QAT distillation (iris weighted x8, lids x3) got 1.39 px. The 1434-output regression head was kept in float32 because an int16x8 head cost 0.4-0.6 degrees of gaze, and without head fake-quantisation the iris error jumped to 4.7 px (gaze 14 degrees) (`docs/MCU_MODELS.md` section 2). Directly relevant to running MediaPipe int8/int16x8 on the Ethos-U55, where a float head would fall back to the CPU.
2. The int8 mesh lost more accuracy in tracking mode (ROI from previous landmarks) than in image mode (+0.51 vs +0.17 degrees); QAT on tracking ROIs did not fix it (`MCU_MODELS.md` section 4). Validate quantised landmarks under the device's own tracking ROIs.
3. Looking down is not eyes closed. Lids follow the eyes down; openness alone sent 34 % of look-down clips and 29-31 % of texting clips to closure alerts. Head pitch below rest (AUC 0.95), lower-lid drop (0.87) and last gaze (0.80) separate them; MediaPipe's eyeBlink blendshape did not (0.53 vs 0.52). Landmarks alone left 3.1 % look-down and 9.8-13.9 % texting clips with a closure alert and 63 % sleep recall; the eye model's P(closed) head brought those to 0 % and 80 % (DESIGN section 5, section 8). The new spec (drowsiness from MediaPipe landmarks only) gives up that head: expect the landmark-only numbers unless something replaces it.
4. MediaPipe lids never meet: blink minima are 0.14-0.28 of the open EAR, so a closed level must be subtracted (prior 0.25 x open EAR, learned from blinks at 15 fps or more) (DESIGN section 5).
5. Squints caused false microsleeps: 18 on awake LBW drivers until F1-F3 required half the frames 80 % closed (DESIGN section 5).
6. Blink-inclusive PERCLOS plus glasses glare (5 % of frames reading shut) raised FATIGUE_EARLY; only closures of 0.25 s or more count now (DESIGN section 5).
7. Gaze networks read vertical gaze weakly (gain about 0.1 on LBW), so lap glances read on-road until head pitch was fused in; one driver holds the head 16-20 degrees down while watching the road, hence the two-sided gate (DESIGN section 3). A new gaze model needs this re-measured.
8. False alarms on LBW (attentive drivers): first early-readiness version 5.6 alerts/h with 6 engine errors (20-s modes 1-5 degrees off, one 34-degree junction lock); final camera-only 3.3 engine 1.06 audible/h, 2 engine errors (passenger-side road looks caught by the default rear-view mirror box) and 2 D4 escalations on junction episodes; target was under 0.5/h (DESIGN section 8). Readiness widening until confirmed removed 2 of 18 alerts.
9. The first other-face test (size or head-yaw change) raised FACE_LOST on two fast head turns; size-only fixed it. Head rotation as a posture signal gave 80 false posture changes per hour (resting head pose swings 6-12 degrees while gaze stays on the road) (DESIGN sections 1-2).
10. No-face false alarms on 100-Driver are mostly a hand over the face for 4 s or more (eating); no drain can separate them from a look-away. Raising `face_lost_s` to 5 s cut benign clips but lost real look-aways (DESIGN section 8).
11. A camera rotation translates the face image almost without changing landmark head pose (under 1 degree for 10 degrees of camera yaw), and the old gaze network followed only about 40 % of a yaw rotation, so bump detection uses face position at constant size (DESIGN section 2).
12. Frame-rate independence is a requirement: every duration is in frame seconds, the 30-scenario battery passes 5-30 fps. But several rules switch at rates near the new 15 fps target: blink-duration fatigue rows and closed-EAR learning need 15 fps or more (`timing.blink_stats_min_fps` 15, `fatigue.py` line 182, `drowsiness.py` line 237), the speech test 12 fps, the slow-yawn test 10 fps, PERCLOS 4 fps. At a nominal 15 fps with jitter these flip on and off.
13. IR and darkness were never tested: the old board had no illuminator; brightness gates (20, blind 20/235) and the dark-picture no-face rules are unmeasured defaults; "No dataset has the board in darkness (100-Driver night is near-infrared)"; the eye-state head's closed-vs-look-down AUC was lower at night (0.904 vs 0.984 day); AIM_LIMITS lists low light, IR, sunglasses, glare and backlight as missing from every set (DESIGN line 916, `COMPACT_PIPELINE.md` line 227, `AIM_LIMITS.md` line 318). With automatic 850 nm LEDs the cabin is never truly dark, so the too-dark rules change meaning; the colour-to-mono switch changes face and scene luma.
14. Focal length was never measured for the OV3660; the eye rays depended on it (`app_config.h`). Measure the OV5647 module's fx before any geometry that uses it.
15. Board measurements not yet made: frame rate with a phone linked and a live face in a car, BLE pairing/latency/reconnects on real phones, current draw, steady chip temperature (only unofficial 45-58 degrees C readings), tone distinctiveness (PROD_SPEC section 15, `docs/HARDWARE_VALIDATION.md`). The aim watch's 0.50/0.60 marks and 2 minutes come from re-rendered drives only.
16. Platform lessons: flash erases stall both cores and drop frames; a once-a-minute LittleFS space walk cost 3.5-6.3 s; internal RAM was "on a knife edge" (16 bytes of new .bss moved an arena to PSRAM); camera DMA to PSRAM corrupted frames; GPIO43 (D6) prints the ROM boot log, so the buzzer refused it (`COMPACT_PIPELINE.md`, `app_settings.c`). In the new design the XIAO's UART TX on D6 will emit ROM boot text at every XIAO reset, so the Vision AI side must resynchronise on framing and CRC.
17. Fatigue weights and ramps are hand-set and never checked on real drowsy driving (no minutes-long drowsy video) (PROD_SPEC section 15).

## 6. The HIL path and whether it helps the two-board link

What it is: `tools/hil_replay.py` streams dataset frames (shaped like the camera's VGA RGB565, the face at mount size) to the board over the USB-serial-JTAG console with the dataset's timestamps; `main/hil.c` hands them to the pipeline in place of the camera and the engine runs on dataset time; the back end prints one JSON result line per frame (`hil_proto.c` `hil_format_result`: face, presence, quality, gaze, head pose, zone, calibration, openness, PERCLOS, fatigue, sound, events with times, image stats, P(closed), phone model, stage timings, optionally 478 landmarks as base64 int16 in 1/32 px). Replayed frames never reach the trip log, clips or the phone.

Protocol (`main/hil_proto.h`): text header line `hilf <seq> <t_us> <codec> <len> <crc32> [<chunk>]` then a binary payload; codecs raw, zlib with a horizontal delta filter (5-7x smaller), jpeg; ack/nak with reason (crc, timeout, decode, size, seq, time); stop-and-wait per chunk; a repeated seq is re-acknowledged, not re-queued; strictly increasing timestamps. Throughput was limited by the USB-serial-JTAG receive rate, about 110 KB/s, giving 1.1-1.5 frames per second.

Host twin: `tools/hil_twin.py` runs the same compact models in LiteRT and the device's own C back end (`firmware/host/hil_host.c` built as `libhil_host.so`: detector decode, egaze head, phone-model schedule and rule, front end, dms-core, the same result formatter), so a host run and a board run compare line by line. Measured agreement: every event on the same frame (14 and 17 events on two sessions), landmarks within about 0.8-1.0 px, network gaze within 0.66-0.71 degrees (`COMPACT_PIPELINE.md` "Round 3" HIL table).

BLE simulator: `firmware/host/ble_sim.c` runs the real `ble_link.c`, `ble_auth.c`, `ble_proto.c` with mbedTLS on a PC, driven line by line; it takes engine events (`EV`), the continuous sound (`SND`), one-shots (`ONCE`), device state (`STATE`), aim results (`AIMF`), view frames (`VIEWF`) and camera on/off (`CAM`), and prints what goes over the air and what the buzzer plays. The RoadWise end-to-end tests drive it (`BLE_PROTOCOL.md` section 9).

Usefulness for the new two-board link:

- Reuse directly: the hil_proto framing ideas (sequence numbers, CRC32 per message, explicit ack/nak with reasons, resume from `next_seq`, chunked flow control, timestamps carried with the data so the engine runs on capture time, not arrival time). These fit a UART link that must survive the XIAO's ROM boot text and resets on either board.
- Reuse directly: the host-twin pattern. Build the XIAO-side code (link receiver, engine, `ble_link`, alert sounds) as a host library, feed it recorded or synthetic "Vision AI result" messages, and check the BLE output with `ble_sim` and the RoadWise e2e suite. That host-simulates the whole two-board path without hardware, which matters while the device is not assembled.
- Reuse with changes: dataset replay. The HIL principle (dataset frames through the real vision pipeline with dataset timestamps, results compared to a host twin) should move to the Vision AI V2 side, which now runs vision. The old USB-serial-JTAG path at about 110 KB/s gave about 1.3 fps of raw VGA; whatever transport the Vision AI V2 offers must be measured on the board before relying on it.
- Not reusable as is: `hil.c` is tied to the ESP32 camera buffer, the compact models and the ESP-IDF console task; `camcheck` is tied to the OV3660 test pattern.

## 7. What the rewrite must carry over (checklist from the above)

- BLE link v3 byte for byte: INFO (proto 3, firmware version at least 3.6), EVENT ids 0-32 with tiers, detail codes 1-5, `audible` semantics, `value_x10`, `dur_ds`; STATUS states and flags (calibrated, live = blink in 60 s, re-aim from an aim watch and NVS flag); ALERT sound codes 1-6 with tier, level 0-3 and continuous/one-shot modes; event ring and replay.
- The engine must still produce: a "ready" (calibrated) signal, eyes_closed per frame (for the live flag), critical escalation levels every 2 s, a continuous-vs-one-shot sound request, the no-face sound (phone-only), an aim_state, and events whose `audible` bit follows the speed gates (the app scores on it).
- The engine must still accept: phone speed (held 10 s, NaN unknown), local time, phone_live, recalibrate, tag, reset.
- The aiming picture and AIM score need camera pixels and landmarks on the XIAO side: a 160 x 120 grey JPEG (about 3 KB, at most 6144 B) at up to 4 per second, plus per-frame landmark box, IOD, head yaw/pitch/roll and face luma, sent from the Vision AI V2. Event clips (320 x 240 JPEG at 1 fps around warnings) would also need frames sent across, or must be dropped from the spec.
- Engine inputs that came from pixels and must now come from the Vision AI V2: face-region brightness and sharpness, whole-frame `scene_luma`, detector presence, landmarks in frame; `closed_p` and `phone_handheld` go NaN unless their models are kept (both are pixel classifiers).
- Buzzer pitches below 2 kHz must move into 2-4 kHz.
- The BOOT button gestures (pairing window, forget all, recalibrate, tag) need a reachable button on the stacked assembly, or another path.
