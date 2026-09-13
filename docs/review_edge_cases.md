# Real-world edge-case review of the rule engine

Reviewed 2026-09-12 against `dms/monitor.py`, `dms/calibration.py`, `dms/attention.py`,
`dms/drowsiness.py`, `dms/features.py`, `dms/landmarks.py`, the demo
`driver_monitor_demo/app.py`, `docs/DESIGN.md`, `docs/THRESHOLDS.md` and the standards memo.
Every "confirmed" item was reproduced with a synthetic stream through
`DriverMonitor.process_prediction` (probe script in the session scratchpad, outputs quoted
in the appendix) or measured on the Look Both Ways replay.  No file other than this one was
touched.  The same logic is being ported to the ESP32, so every finding applies there too.

Classification: **handled** / **degraded-but-safe** (works worse, no wrong alarm) /
**wrong** (produces a false or missed alarm, or a wrong reference) / **missing** (no code
path).

## 1. Scenario findings

| # | scenario | what the code does | class | consequence | fix (file) |
|---|---|---|---|---|---|
| 1 | Frame rate collapse (ESP32 at 0.2–1 fps) | Every accumulator clips `dt` to `max_dt_s` = 0.5 s (`calibration.update`, `attention.update`, `drowsiness.update`). Calibration mass therefore accrues 0.5 s per frame while the histograms decay in real time (τ 300 s): at 0.5 fps CONFIRMED took 484 s, at 0.2 fps the mass saturates at 26 s < `confirmed_min_s` 60 → **never CONFIRMED**, and rules A2–A5 only run when CONFIRMED, so no LONG_GLANCE / VATS / stare alert can ever fire; A1 far glances need two frames 5 s apart. Blink statistics: every caught blink becomes a 1–5 s "closure" (blink mean 1.0 s at 1 fps). | **wrong** (silent) | The firmware quietly loses the whole long-glance family; blink-derived score inflates. | `dms/config.py` / all three trackers: clip `dt` to `max(max_dt_s, 2.5 × typical frame period)` (the drowsiness tracker already estimates `dt_typical`; expose it or compute per tracker) so one frame at 5 s counts 5 s of mass; disable blink statistics (`SLOW_BLINKS`, long-blink share) when `dt_typical > blink_max_s`; document the confirmed-time-vs-fps table in `firmware/README.md`. |
| 2 | Driver swap with no face gap (fuel stop, engine on) or any large lid-geometry change | `CAMERA_MOVED` fires after 10 s (geometry shift) and re-validates the reference, but does **not** reset the EAR baselines or the subject statistic (only `DRIVER_CHANGE` does, and that needs a ≥ 5-s face gap). The new driver's open EAR (0.17) is read against the old baseline (0.32): openness 0.28 → closure → PROLONGED_CLOSURE, MICROSLEEP, **SLEEP, EYES_CLOSED** within 6 s, 40 closure events over 4 min. Worse, the closed-level learner (`closed_hist`, 2nd percentile of "closed" frames) ingests the misclassified open frames and pins `ear_closed` at the open level; only the `ear_closed_max_ratio` cap ends it. | **wrong** (false CRITICAL sirens) | Repeated sleep sirens for minutes after a driver change; also hits any driver whose EAR is far below the previous baseline. | `dms/monitor.py`: on `CAMERA_MOVED` reset `self.stats` and `self.drowsiness` (and re-run the post-gap statistics comparison). `dms/drowsiness.py::_end_closure`: learn `ear_closed` only from closures that ended as blinks (≤ `blink_max_s`), never from open-ended closures; while a closure exceeds 3 s and the head is still, re-check the open baseline against the last 10 s. |
| 3 | Normal mirror check with a head turn (left mirror, 45° head yaw, 3 s) | `HEAD_TURNED` fires at `head_rule_s` 2.0 s with `head_turn_deg` 35° and is **voiced** ("Head turned away from the road") although the gaze zone is LEFT_MIRROR and the gaze rule allows 4 s there. Confirmed synthetically; on 10 LBW sessions (1.15 h) 4 of 34 voiced alerts were HEAD_TURNED. | **wrong** (nuisance) | Beeps on lane changes / shoulder checks. | `dms/attention.py::_head_rules`: when the gaze is usable, emit HEAD_TURNED/HEAD_DOWN with `audible: False` (the gaze rules own the decision); voice them only in the eyes-unreadable fallback; raise `head_rule_s` to `long_glance_mirror_s` (4 s) for the audible case. |
| 4 | Reversing / parking (10-s shoulder checks at 0 km/h, speed unknown) | Speed is unknown (no CAN/GPS), so LONG_GLANCE at 3 s, PROLONGED_STARE at 6 s (CRITICAL, repeating), HEAD_TURNED at 2 s all fire during every parking manoeuvre. | **wrong** (nuisance, CRITICAL) | Every driver will learn to ignore the sirens after the first parking lot. | Needs a speed input; until one exists: `dms/attention.py` add a "manoeuvre" state — head yaw beyond ±60° or gaze in DRIVER_WINDOW/PASSENGER for > 3 s with alternating left/right checks → downgrade attention alerts to INFO for the next 30 s (document as a limitation); firmware: expose `speed` over serial/GPIO and voice nothing below `speed_gate_kmh`. |
| 5 | Stopped at a red light looking at the phone | Same as 4: LONG_GLANCE / PHONE_PATTERN fire at 0 km/h. Euro NCAP requires distraction warnings only ≥ 20 km/h. | **wrong** (nuisance) | Alerts while stationary. | As 4 (speed gate). Without speed, keep the alerts but mark them `while stationary?` in the log; the acknowledge button is the only mitigation. |
| 6 | Eyes resting at a light / first minute after power-on | MICROSLEEP (1.5 s) and SLEEP (3 s) fire from the first seconds, before any calibration, regardless of driving. `speed_gated()` explicitly exempts MICROSLEEP/SLEEP/EYES_CLOSED even when the speed **is known to be 0**. | **wrong** at known 0 km/h; degraded otherwise | Siren for a driver resting eyes while parked. | `dms/monitor.py::AlertArbiter.speed_gated`: when the speed is known and below the gate, voice nothing (log everything); when unknown, require `PROVISIONAL` calibration (evidence of road gazing) before MICROSLEEP is audible; keep SLEEP/EYES_CLOSED audible always (a sleeping driver at a light is still a hazard). |
| 7 | Acknowledge button abuse | `acknowledge()` silences every type seen in the last 3 s for 30 s, including MICROSLEEP; SLEEP/EYES_CLOSED are new types so they still voiced in the probe, but a second press silences them too; unlimited presses. | **wrong** (safety) | The critical family can be muted indefinitely; Euro NCAP allows suppression for transient (distraction) states only. | `AlertArbiter.acknowledge`: never suppress `FAST_REPEAT_TYPES` or `DRIVER_NOT_VISIBLE`; count acknowledgements per journey and escalate (shorter suppression) after the third. |
| 8 | Sunglasses / iris hidden; clear glasses with glare | No iris-confidence signal exists: MediaPipe always emits iris points; with dark lenses they sit near the aperture centre (gaze ≈ head direction, iris "neutral" → admitted to calibration), lids often read as open. The design's "fall back to head pose" has no trigger. Glare: intermittent EAR/gaze noise, absorbed by the 3-s rules. | **missing** (sunglasses), degraded (glare) | Eyes-only (lizard) glances and drowsiness are silently missed all day; the system reports "healthy". | Add an eye-readability signal computed from pixels, available on both platforms: mean luminance of the eye-region patches vs the cheek patches (dark lenses) plus iris-landmark plausibility (iris radius / eye width outside 0.18–0.35 for > 5 s). When unreadable: `quality.usable = False`, head rules become the voiced path, HUD/serial show "eyes not readable" (Euro NCAP: inform when not functional). `dms/features.py` (needs the frame) + `dms/monitor.py`. |
| 9 | Passenger leaning in / second face | Demo: `num_faces 1` lets MediaPipe pick the highest-scoring face; firmware: NMS best score. A passenger can capture tracking; the geometry detector then fires CAMERA_MOVED after 10 s and, if the passenger stays, replaces the reference. | **wrong** (wrong calibration, wrong driver) | Alerts judged on the passenger; reference moves. | Demo: `num_faces 2` and pick the face nearest the last driver eye-centre / the driver-side half of the frame (`dms/landmarks.py`); firmware: same rule on the detector output; treat a > 0.15-frame jump of the eye centre within one frame as a face switch and do not admit those frames. |
| 10 | Hand rubbing the eyes, phone at the ear, drinking (partial occlusion) | Landmarks are hallucinated under the occluder; EAR of a covered eye can read closed; MAR of a covered mouth stays low. A 2-s eye rub → PROLONGED_CLOSURE (audible at 1 s) and MICROSLEEP at 1.5 s. The MediaPipe presence score is not used (`LandmarkFrame.score` is always 1.0). | **wrong** (false warning) | Beep when rubbing the eyes; no false yawns. | Use the presence/tracking score as a gate (`LandmarkFrame.score` from `detect_for_video` results where available; the firmware has the logit): below 0.7 mark the frame unusable for closure timing; require both eyes below `close_enter` when both are readable (a single hallucinated eye must not start a closure). |
| 11 | Overtaking with repeated mirror checks (AttenD paradox) | Mirror zones: 4-s single-glance limit, AttenD 1-s free delay, VATS ignores mirror dwell < 1 s. Repeated 1–2 s checks do not reach 10 s / 30 s. HEAD_TURNED is the only leak (see 3). | handled (after fix 3) | — | — |
| 12 | Strabismus / lazy eye | The neutral-eye medians and the reference absorb constant offsets; the network's DC error is in prediction space. | handled | — | — |
| 13 | Very tall / short driver, camera looking up/down | Histogram ranges ±70°/±50°, zones relative to the reference, statistic per driver. | handled | — | — |
| 14 | Camera on the A-pillar (reference yaw ≈ 30°, one eye far) | Relative angles are exact (rotation into the reference frame); the far-eye gate fades the far eye; gaze error grows to the research's 9–11° turned-head bins on the camera-side glances. | degraded-but-safe | Fewer detected glances toward the camera side. | Note in README; widen `ROAD` by the measured per-mount error if a mount is fixed. |
| 15 | Camera bumped once | Geometry detector (IOD/eye-centre shift > 0.25 / 0.15 for 10 s) → CAMERA_MOVED → STALE → replaced within 15–20 s of concentrated mass; otherwise the persistent-shift path in 76–108 s (measured). | handled | 1–2 min of degraded rules. | — |
| 16 | Continuous vibration (rough road) | Admission requires head speed ≤ 40°/s between consecutive frames. Measured on LBW at 5 Hz: p25 step 0.69° (noise floor) → at 30 fps the same jitter reads 21°/s, p75 would exceed the gate; 4.9 % of frames already fail at 5 Hz. The gate is frame-rate dependent. | degraded-but-safe (slower calibration on bumpy roads / high fps) | Calibration starves on rough roads. | `dms/calibration.py`: compute head speed over a 0.2-s window (angle between the head direction now and 0.2 s ago) instead of consecutive frames. |
| 17 | Windshield camera in direct sun (blow-out) | Face lost → DRIVER_NOT_VISIBLE at 5 s (info), audible at 10 s, then **every 10 s forever**; intermittent loss resets glance timers after 2 s. | degraded (nuisance if persistent) | A blinded camera nags every 10 s. | Voice DRIVER_NOT_VISIBLE once per episode, then visual only (Euro NCAP: auditory once per journey); add a black/white-frame detector so "camera blinded" is reported distinctly from "driver absent" (firmware: mean luminance of the frame). |
| 18 | Night / low light without IR | Landmarks noisier or face lost; behaves as 17. | degraded | Frequent DRIVER_NOT_VISIBLE at night on a webcam. | Same as 17; the ESP32 camera has no IR — state in README. |
| 19 | Yawning while talking, singing, chewing gum | Yawn needs MAR > 0.6 continuously ≥ 1.5 s; talking dips restart it ✓; chewing MAR ~0.3 ✓; a sustained sung vowel with a wide mouth passes → YAWN (info); three in 10 min → FREQUENT_YAWNING (**audible**). | degraded (singers) | "Frequent yawning - take a break" for a singing driver. | Downgrade FREQUENT_YAWNING to INFO unless the drowsiness score without yawns ≥ 25 (the memo: yawns are corroboration only); optionally require eye narrowing during the MAR plateau. |
| 20 | Habitual squinter (open EAR 0.15–0.2) | Personal median baseline ✓, but `ear_open_floor` 0.20: a driver whose open EAR is < 0.11 reads openness ≤ 0.3 → permanent closure; between 0.11 and 0.2 blinks are still separable. LBW medians were 0.29–0.32. | degraded-but-safe above EAR 0.11 | Rare; false sleep sirens for extreme lid geometry. | Lower the floor to 0.12 and make the floor adaptive: if openness < 0.3 persists > 20 s while the iris is visible and the head is still, treat the level as open (`dms/drowsiness.py::_baselines`). |
| 21 | Slouched posture (head down, eyes on the road) | Head mode adapts (τ 120 s); HEAD_DOWN measured from the head mode; reference formed from admitted frames near the head mode. | handled | — | — |
| 22 | Clock jumps | Demo uses `perf_counter`, firmware `esp_timer`; backwards steps clamp to 0, forward jumps clip to 0.5 s; time windows expire by t. | handled | — | — |
| 23 | Power loss / reboot | No persistence: 22 s to PROVISIONAL, ~109 s to CONFIRMED after every boot; nothing from a previous journey is reused. | degraded-but-safe | Two minutes without long-glance rules after each start (Euro NCAP allows 1 min). | Firmware: persist the last CONFIRMED reference + the median IOD/eye-centre in NVS; restore as STALE only when the geometry medians match within 10 %, so a moved camera or a different seat position is re-validated, never trusted. |
| 24 | Camera returns black frames | "No face" path → DRIVER_NOT_VISIBLE (see 17). No health distinction between sensor failure and absent driver. | degraded | Ambiguous message. | As 17. |
| 25 | Eyes closed while the head is turned > 45° | Closures are not scored (`closure_head_turn_deg`) ✓; but a driver who falls asleep with the head dropped sideways > 45° is silent. | degraded-but-safe? (missed) | Rare. | Keep; HEAD_DOWN/HEAD_TURNED covers a slumped head after 2 s. |
| 26 | Score-based drowsiness from a single event | One 5-s closure adds 40 (microsleep) + PERCLOS → `SEVERE_DROWSY` voiced 4.9 s into the closure, between SLEEP (3 s) and EYES_CLOSED (6 s): three different tones for one event. | degraded (redundant) | Confusing overlapping messages. | Require ≥ 2 episodes or PERCLOS evidence for the score-based DROWSY/SEVERE levels; suppress DROWSY/SEVERE while a closure alert is active (`AlertArbiter`). |

## 2. Alert vocabulary and sounds

* 27 event types, 15 audible, 8 tone patterns.  A driver cannot learn eight tones; the
  standard asks only that microsleep/sleep be distinct and more urgent than distraction.
  Collapse to four sound classes: **distraction** (OFF_ROAD_GLANCE, LONG_GLANCE,
  PROLONGED_STARE, PHONE_PATTERN, VATS, HEAD_*), **drowsiness** (DROWSY, SEVERE_DROWSY,
  FREQUENT_YAWNING, PROLONGED_CLOSURE), **critical** (MICROSLEEP, SLEEP, EYES_CLOSED — the
  siren), **system** (DRIVER_NOT_VISIBLE, one chime).  Keep the event types for the log.
* Escalation chains overlap: OFF_ROAD_GLANCE (1 s) → LONG_GLANCE (3 s) → PROLONGED_STARE
  (6 s) is fine; PROLONGED_CLOSURE audible at 1.0 s then MICROSLEEP at 1.5 s is two tones
  0.5 s apart — make PROLONGED_CLOSURE silent (it is the microsleep's pre-alarm).
* Messages are actionable except "Fixed stare - stay engaged" and "No mirror check for a
  while" (advisory only — correct that they are silent) and "Head turned away from the road"
  (misleading during mirror checks, see finding 3).
* Critical/warning split is right in principle; the abuse path (finding 7) and the stationary
  cases (4–6) are what would make drivers disable the device.

## 3. Prioritised actions

**P0 — must fix before any road use**
1. Frame-rate-proof accumulators (finding 1): `dt` clip = `max(max_dt_s, 2.5 × typical frame
   period)` in `calibration.update`, `attention.update`, `drowsiness.update`; blink statistics
   off when the frame period exceeds `blink_max_s`.  Without this the ESP32 build has no
   long-glance rules at all.
2. Baseline reset on a geometry jump and a blink-only closed-level learner (finding 2):
   `monitor._step` treats `CAMERA_MOVED` like `DRIVER_CHANGE` for `stats` and `drowsiness`;
   `drowsiness._end_closure` learns `ear_closed` only from closures ≤ `blink_max_s`.
3. Acknowledge must not silence the critical family (finding 7): exclude
   `FAST_REPEAT_TYPES` and `DRIVER_NOT_VISIBLE` in `AlertArbiter.acknowledge`.

**P1**
4. HEAD_TURNED/HEAD_DOWN silent while the gaze is usable; audible only as the eyes-unreadable
   fallback with a 4-s limit (finding 3).
5. Stationary handling (findings 4–6): voice nothing when the speed is known to be below the
   gate; without speed, MICROSLEEP audible only after PROVISIONAL calibration; add the
   manoeuvre downgrade for shoulder-check patterns; expose a speed input on the firmware.
6. Eye-readability signal for sunglasses (finding 8) and a presence-score gate for occlusion
   (finding 10); report "eyes not readable" instead of staying silent.
7. Driver-face selection with two faces (finding 9).
8. FREQUENT_YAWNING to INFO unless corroborated; PROLONGED_CLOSURE silent (findings 19, 26).

**P2**
9. Head-speed gate over a 0.2-s window (finding 16); adaptive EAR floor (finding 20);
   DRIVER_NOT_VISIBLE voiced once per episode plus a blinded-camera detector (findings 17,
   18, 24); NVS persistence of the reference with a geometry check (finding 23); collapse the
   tone set to four classes (§2); score-based drowsiness needs two episodes (finding 26).

## Appendix — probe outputs (synthetic streams, `process_prediction`)

```
(a) 600 s normal driving then a 5-s off-road glance
fps 30.0: provisional 19.0 s, confirmed 82.5 s, mass 214.3 s, glance events LONG_GLANCE
fps  5.0: provisional 15.6 s, confirmed 67.2 s, mass 258.4 s, glance events LONG_GLANCE
fps  1.0: provisional 32.0 s, confirmed 154.0 s, mass 129.3 s, glance events LONG_GLANCE
fps  0.5: provisional 68.0 s, confirmed 484.0 s, mass 64.7 s, glance events []
fps  0.2: provisional 210.0 s, confirmed never, mass 26.1 s (saturated), glance events []
(b) one single-frame blink per 20 frames, 10 min: blink mean 0.20 s at 5 fps, 1.00 s at 1 fps
(c) 3-s left-mirror glance, 45° head turn, confirmed driver: zone LEFT_MIRROR, voiced HEAD_TURNED
(d) driver swap without a gap (EAR 0.32 -> 0.17, eye centre +0.2): PROLONGED_CLOSURE 0.5 s,
    MICROSLEEP 1.5 s, SLEEP 3.0 s, EYES_CLOSED 6.0 s, CAMERA_MOVED 10 s, 40 closure events in 4 min
(e) acknowledge at 2.0 s into an 8-s closure: MICROSLEEP repeats silenced, SLEEP 3.0 s and
    EYES_CLOSED 6.0 s still voiced (new types), SEVERE_DROWSY voiced at 4.9 s from the score
LBW replay, 10 sessions, 1.15 h: voiced LONG_GLANCE 21, PROLONGED_STARE 9, HEAD_TURNED 4
head-direction step between 5-Hz frames: median 1.32°, p25 0.69° (= 21°/s at 30 fps), 4.9 % > 40°/s
```
