# Engine thresholds (control board)

The driver-monitoring engine decides when a glance, a closed eye, or a lost driver becomes an alert. This reference lists every
threshold and time limit of the engine, the published source for each one, and the replay results behind the tuned values.
[`ENGINE.md`](ENGINE.md) describes the rules themselves.

The values are the settings in `dms/config_default.json`. The Python engine (`dms/`) reads that file, and the C engine
(`firmware/components/dms_engine/`) has the same numbers in the generated file `src/dms_engine_config.c`. Both engines give the
same result on every frame.

## Current values

Angles are in degrees from the learned center. "True degrees" are real gaze angles, and "model degrees" are the output of the
gaze model, which reads angles short. The gain (#13) converts between them.

The verdict compares the value with its source:

- **agrees**: the value meets the source, or lies inside its range.
- **stricter**: warns earlier, more often, or in more cases than the source requires.
- **looser**: warns later or less often than the source.
- **design choice**: no published source gives the value.
- **measured**: the value comes from a benchmark or replay in this repository.

In the timing column, "time" means that the rule is timed in seconds and doesn't depend on the frame rate. An F number refers to
[Frame-rate dependence](#frame-rate-dependence).

| # | Threshold | Value | Settings | Verdict | Timing |
|---:|---|---|---|---|---|
| 1 | Single long glance, left and right | 3.5 s up to 20 degrees, falling in a line to 2.0 s at 60 degrees, then at the same slope to 1.5 s (about 73 degrees). The head uses its own bound (30 degrees) on the same curve. | `decision.curve_lr_*`, `decision.curve_min_s` | agrees at the zone edge, stricter further out | time |
| 2 | Single long glance, up and down | Up: 3.5 s. Down: 2.0 s up to 25 degrees, falling in a line to 1.5 s at 35 degrees. Look-down closure, unreadable eyes after a downward gaze, and a face lost after a turn: 1.5 s. | `decision.curve_up_s`, `decision.curve_down_*`, `decision.curve_lost_s` | up agrees; down stricter | time |
| 3 | Single long glance, low speed | Every limit + 1.0 s at a known speed below 50 km/h | `decision.curve_low_speed_add_s` | stricter | time |
| 4 | Speed boundary for the low-speed limits | 50 km/h | `decision.speed_tier_high_kmh` | agrees | - |
| 5 | Distraction warnings on | 20 km/h | `decision.speed_gate_on_kmh` | agrees | - |
| 6 | Distraction warnings off | below 15 km/h for 2 s | `decision.speed_gate_off_kmh`, `decision.speed_gate_off_hold_s` | design choice | time |
| 7 | Unknown speed | every speed gate is open | `dms/decision.py`, `dms/adapter.py` | stricter | - |
| 8 | Blip tolerance: a shorter on-road blip does not end a glance | 0.3 s | `decision.tolerance_s` | agrees | time |
| 9 | VATS (cumulative glances) | 10 s off the road within 30 s. A frame counts at a gaze radius of 1.5 or more (30 degrees left or right, 22.5 up), in the down zone at any radius, with the head off the road, or as a look-down or lost-after-a-turn frame. | `decision.vats_limit_s`, `decision.vats_window_s`, `decision.vats_min_r` | agrees; the radius rule is looser | time |
| 10 | VATS clears | total below 10 s and 2 s back on the road | `decision.vats_clear_onroad_s` | design choice | time |
| 11 | Mirror glances count for VATS and the single glance | yes | `decision.vats_include_mirror` | stricter | - |
| 12 | Attentive zone, gaze | 20 left, 20 right, 15 up, 30 down, in true degrees from the learned center | `decision.true_deg` | stricter left, right, and up; down agrees | - |
| 13 | Gaze-model gain and noise floor | gain 0.69 left, 0.69 right, 0.412 up, 0.2667 down; noise floor 3 x 2.326 degrees sideways and 3 x 1.62 degrees up and down | `decision.gain`, `decision.noise_deg`, `decision.noise_z` | measured | - |
| 14 | Attentive zone, head | 30 left, 30 right, 20 up, 30 down, in head degrees | `decision.head_deg` | design choice | - |
| 15 | Zone hysteresis | 0 | `decision.hyst_frac` | design choice | - |
| 16 | No return after a distraction warning -> UNRESPONSIVE | clamp(2.0 x T / 1.5, 2.0, 3.0) s, where T is the single-glance limit | `alerts.unresponsive_after_s`, `alerts.unresponsive_after_max_s`, `alerts.no_return_ref_s` | agrees; stricter for far glances | time |
| 17 | A return to the road must last | 0.3 s | `alerts.return_min_s` | design choice | time |
| 18 | Glance logged (GLANCE, log only) | 2.0 s or more | `decision.glance_log_min_s` | agrees | time |
| 19 | Calibration: provisional center | 30 s of face time | `runtime.startup_s` | agrees | time |
| 20 | Calibration learns | from 20 km/h; stops below 15 km/h for 2 s | `runtime.learn_gate_on_kmh`, `runtime.learn_gate_off_kmh`, `runtime.learn_gate_off_hold_s` | agrees | time |
| 21 | Face lost | 2 s; no event and no sound. It feeds the aim watch. | `runtime.face_lost_s` | design choice | time |
| 22 | Face lost after a turn counts as off the road | turn of 10 degrees or more with a rise of 5 degrees in 1 s, or an extrapolated head deviation of 30 degrees or more at the loss; for up to 5 s, then #60 | `runtime.lost_*` | design choice | F8 |
| 23 | Head-only view -> MONITORING_LIMITED | 2 s; logged, never sounds; status 3 in the app | `alerts.degraded_s` | looser | time |
| 24 | MICROSLEEP | 1.5 s of closure | `drowsy.microsleep_s` | agrees | time |
| 25 | SLEEP | 3.0 s of closure | `drowsy.sleep_s` | agrees | time |
| 26 | UNRESPONSIVE, eyes closed | 6.0 s of closure; never suspended | `drowsy.unresponsive_s`, `drowsy.unresponsive_suspended` | agrees | time |
| 27 | Speed rule for closure alerts | MICROSLEEP needs the speed gate; SLEEP and UNRESPONSIVE sound at any speed | `dms/adapter.py` | agrees; stricter for SLEEP and UNRESPONSIVE | - |
| 28 | No open-eyed return after MICROSLEEP or SLEEP -> UNRESPONSIVE | 3 s | `adapter.critical_return_s` | design choice | time |
| 29 | Closure starts and ends (relative closure, 1 - EAR / open level) | 0.45 and 0.36 | `drowsy.close_on`, `drowsy.close_off` | design choice | time |
| 30 | Eye readable: EAR against the open level | 0.5 or more | `runtime.lid_closed_frac` | design choice | time |
| 31 | Open level | 0.7 quantile of 120 s, from 10 samples (1.8 s of eye data) | `drowsy.q`, `drowsy.window_s`, `drowsy.min_samples` | design choice | time |
| 32 | Closure alerts armed after | 30 s of eye data (151 samples on the 0.2 s grid) | `drowsy.arm_level_s` | design choice | time |
| 33 | Open level learned again after | 10 s without a face, or a recalibration | `drowsy.relearn_gap_s`, `drowsy.relearn_on_recalibration` | design choice | time |
| 34 | Gap without eye data | 0.5 s ends a closure; up to 1.0 s is bridged | `drowsy.gap_reset_s`, `drowsy.gap_bridge_s` | design choice | time |
| 35 | Look-down suspends MICROSLEEP and SLEEP | head drop of 12 degrees or more; or the last open-eyed gaze more than 8.0 model degrees down, at most 2 s before; or #53; or head more than 30 degrees down at the start of the closure | `drowsy.head_drop_*`, `drowsy.look_down_*`, `drowsy.head_down_*` | design choice | time |
| 36 | Turned head suspends MICROSLEEP and SLEEP | head yaw over 45 degrees | `drowsy.non_frontal_yaw_deg` | design choice | - |
| 37 | Blink: a shorter closure | 1.5 s (blink rate, log only) | `dms/drowsy.py` | looser | time |
| 38 | PERCLOS advisory (FATIGUE_DROWSY, chime) | relative closure of 0.45 or more for 15% of 60 s | `advisory.perclos_advisory_*`, `drowsy.perclos_z` | design choice | F7 |
| 39 | PERCLOS needs usable data for | 50% of the window | `drowsy.min_usable_frac` | design choice | time |
| 40 | PERCLOS limit with yawns | 12% after 3 yawns in 15 min | `advisory.perclos_advisory_limit_yawn`, `advisory.yawn_support_*` | design choice | time |
| 41 | Yawn (YAWN, log only) | mouth ratio over 0.6 for 3 s to 15 s; gaps up to 0.5 s | `advisory.yawn_*` | stricter | time |
| 42 | Critical alert | 4 levels, 2 s apart; clears after 1 s of open eyes on the road | `adapter.critical_step_s`, `adapter.critical_levels`, `adapter.critical_clear_s` | design choice | time |
| 43 | Distraction warning length | until 0.3 s back on the road, a stop, or 10 s | `adapter.warning_max_s` | design choice | time |
| 44 | Repeats are logged without a sound | LONG_GLANCE within 15 s of the last one that sounded; VATS within 30 s of it; advisories once per 10 min | `adapter.realert_min_s`, `adapter.vats_after_glance_s`, `adapter.advisory_repeat_s` | looser | time |
| 45 | Critical alert stops without a face | 30 s, with no known speed of 10 km/h or more | `adapter.face_gone_stop_s` | design choice | time |
| 46 | Stopped or moving, for the aim watch's "no face" part | stopped: below 10 km/h for 3 s; moving: 10 km/h or more for 3 s with 3 readings, or for 6 s; unknown speed: 3 s | `adapter.stationary_kmh`, `adapter.stop_hold_s`, `adapter.no_face_*` | design choice | F10 |
| 47 | Alert speed gate | on at 20 km/h; off below 15 km/h for 2 s | `adapter.alert_gate_*` | agrees | time |
| 48 | Monitoring restored | 2 s of tracking | `adapter.restored_hold_s` | design choice | time |
| 49 | Aim watch | bad below a score of 0.50, good from 0.60; head within 15 degrees; 120 s each way; from 20 km/h | `aim.watch_*`, `aim.observe_min_kmh` | design choice | time |
| 50 | Camera stall | 1 s without a valid FRAME | `status.camera_stall_s` | design choice | time |
| 51 | Gaze outlier guard | median of the last 3 frames within 0.6 s | `guard.median_frames`, `guard.median_window_s` | design choice | F1 |
| 52 | Gaze reused on frames without a new gaze | up to 0.25 s old | `guard.gaze_hold_max_s` | design choice | F6 |
| 53 | Eyes unreadable after a downward gaze | off the road, down, until a readable gaze returns. Needs a gaze more than 8.0 model degrees down in the last 2 s, and no closure. | `drowsy.look_down_unreadable`, `drowsy.look_down_max_age_s` | design choice | time |
| 54 | Face-clipping bands, in face-box widths or heights outside the frame | gray over 0.02; yellow over 0.06 sideways, 0.25 top, 0.35 bottom; red over 0.25, 0.40, 0.50. Also yellow: face size below 0.85 of the held size with a side within 0.10 of an edge. | `aim.clip_none_box`, `aim.clip_gaze_*`, `aim.clip_off_*`, `aim.clip_shrink_ratio`, `aim.clip_shrink_edge_box` | measured | - |
| 55 | Clipping band changes | worse after 3 frames; better after 1 s below every limit less 0.03; held size: 1 s mean, forgotten after 30 s | `aim.clip_worsen_frames`, `aim.clip_improve_s`, `aim.clip_margin_box`, `aim.clip_shrink_tau_s`, `aim.clip_shrink_hold_s` | measured; the frame count and hold times are a design choice | F11 |
| 56 | Re-aim level in STATUS | the highest band that holds 0.5 of the bad seconds; hysteresis 0.05; placement problems are level 2; no face at speed is level 3 | `aim.level_share`, `aim.level_margin` | design choice | time |
| 57 | Critical alert step after a no-return UNRESPONSIVE | 1.5 s | `adapter.critical_step_no_return_s` | design choice | time |
| 58 | Look-down cue limit | 8.0 model degrees below the center | `drowsy.look_down_deg` | design choice | - |
| 59 | Fused down channel | off the road at D over 18 degrees. D = head pitch below its learned rest + 40 x clip(z - 0.15, 0, 0.40), where z is the smallest relative closure of the last 0.4 s. | `decision.down_fused`, `decision.down_fused_deg`, `decision.down_lid_*` | design choice | time |
| 60 | Lost-after-a-turn glance holds | until on-road time less 0.25 x other time reaches 0.3 s; limit 1.5 s | `decision.away_latch`, `decision.away_leak` | design choice | time |
| 61 | Lost face restarts the head-only timer (#23) | yes | `alerts.degraded_reset_on_lost` | design choice | - |
| 62 | Closure compensation for a low camera | k = clamp(1 - 0.017 x max(0, median head pitch - 12 degrees), 0.6, 1), applied to the closure levels | `drowsy.pitch_comp_*` | design choice | time |
| 63 | A new long glance restarts the no-return time (#16) | yes, after a return while VATS keeps the distraction on | `alerts.no_return_restart` | design choice | - |

## Sources

Quotes are verbatim from the source, except where marked. EN and ADDW set maximum times, so a stricter value is allowed.

| # | Source | Remarks |
|---:|---|---|
| 1 | [ADDW] 3.3.2.1: "the gaze of the driver in the Area 3 last for a maximum time of 3,5 seconds in the nominal situation". [EN] 1.2.1: "a single long duration driver gaze away from the forward road between 3 and 4 seconds". 2.0 s at the far-side mirror (about 60-70 degrees in a left-hand-drive car) is the single-glance criterion of [NHTSA]. Right-mirror glances average 1.2-1.4 s (Rockwell; Nagata and Kuriyama 1985, cited in Lee, Olsen and Wierwille 2004; not read), so 1.5 s there would fire on roughly one mirror glance in five. | The 1.5 s floor is a design choice. |
| 2 | Down: [ADDW] 3.3.1.3 (Area 3 starts 30 degrees down); 2.0 s from [NHTSA] and [KL06]; 1.5 s is the occlusion interval of [NHTSA]. | A diagonal glance blends the two limits: T = (1 - w) T_lr + w T_vert, with w = v^2 / r^2. When more than one channel is off the road, the smallest limit counts. The 3.5 s limit upward is a design choice: above the road there is only the interior mirror, which is reached sideways. |
| 3 | [ADDW] 3.3.2.2: "(a) vehicle's speed at 20 km/h or above; (b) ... a maximum time of 6 seconds in the nominal situation" | At 20-50 km/h the limit is at most 4.5 s, against 6 s in ADDW. An unknown speed uses the limits for 50 km/h or more. |
| 4 | [ADDW] 3.3.2.1 "vehicle's speed at 50 km/h or above" |  |
| 5 | [EN] 1: "For the distraction, microsleep, sleep and unresponsive driver states, the vehicle shall warn and/or intervene at forward speed of at least 20 km/h". [ADDW] 3.1.1: "The ADDW system shall be automatically activated above the speed of 20 km/h" |  |
| 6 | Hysteresis so the gate does not chatter around 20 km/h. Consistent with [ADDW] 3.3.2.3: "This length of time is measured regardless of the speed of the vehicle, as long as the ADDW system is activated" | The warnings stay on down to 15 km/h, which is stricter than the sources. |
| 7 | A camera-only unit without a phone has no speed, and silence would leave the driver unmonitored | EN and ADDW require no warning below 20 km/h. |
| 8 | [ADDW] 3.3.2.4: "with a minimum time tolerance of 50 milliseconds (eye saccades)". [ISO] 3.8: "Normal blinks: <= 300 ms (mean duration 257 ms ...)" | The value is above the ADDW minimum and covers a normal blink. |
| 9 | [EN] 1.2.2: "a driver who glances away from the forward road view for a cumulative 10 seconds within a 30 second time period" | The radius rule is a design choice: following a curve with the eyes must not fill the budget. |
| 10 | [EN] 1.2.2 ends the event "when the driver's attention returns to the forward road view for a period long enough for the driver to fully interpret the road situation" and gives no number. The 2 s reset of the 2023 protocol, which the configuration cites, was not read. | 2 s fills in EN's "long enough". |
| 11 | [ADDW] 3.3.1.3: "by default, any area considered in Area 2 [windscreen and windows, plus 10 deg] is excluded from Area 3". [EN] lists mirrors among the "Driving task" gaze locations | A camera-only unit does not know where the windows and mirrors are. |
| 12 | [ADDW] 3.3.1.3: "Area 3 is designated by any area below a plane, 30 deg downward from the driver's ocular reference point". Area 1 starts at "+55 deg (to the right) and ... -55 deg (to the left)". EN gives no angle. | In gaze-model degrees the boundaries are 13.8, 13.8, 6.18, and 8.0. The fused down channel (#59) acts before the gaze boundary in most downward looks. |
| 13 | Left and right: measured on the host device path, one value for both sides. Up, down, and noise: earlier replays of the gaze model. No published source applies. |  |
| 14 | No standard rules on the head angle; ADDW speaks only of "the gaze of the driver". Up is 20 degrees, so that a head raised to the interior lights or the sky is off the road sooner than a sideways turn. |  |
| 15 | With 10% hysteresis, a glance ends only inside 90% of the boundary. In the replay, 0 removes 6 of 44 warnings with no real glance and loses no labelled glance. |  |
| 16 | [EN] 1.3.5: "A driver may be classified as unresponsive when their gaze does not return to the forward road view within 3 seconds after a distraction warning being issued" | The timer never exceeds 3 s. A frame without an off-road limit keeps the last rate. |
| 17 | A head-only frame during a blink must not count as a return. EN gives no minimum. |  |
| 18 | [NHTSA] V: "Long (greater than 2.0 seconds) glances by the driver away from the forward road scene are correlated with increased crash/near-crash risk". [KL06] report documentation page: "glances totaling more than 2 seconds for any purpose increase near-crash/crash risk by at least two times that of normal, baseline driving" |  |
| 19 | [ADDW] 3.1.1: "A cumulative period of up to 1 minute of driving at speeds >= 20 km/h is permitted for the system to begin measuring the driver state and to calibrate itself". [EN] 1: "a total of 1 minute of driving at forward speed of at least 10 km/h is allowed" | The value is inside the 1 min allowance. |
| 20 | [ADDW] 3.1.1 (calibration at >= 20 km/h); off rule as #6 | The off rule is a design choice, as in #6. |
| 21 | [EN] 1.1.1.2 asks that the driver be "notified with visual and/or auditory cues within ten seconds of the occlusion being present" when the system is not functional. | The dashcam gives no cue of its own. It meets EN only if the phone app shows the "no face" status. |
| 22 | The turn and rise were tuned on recorded data. In that second the gaze ray may turn by at most max(4 degrees, 0.5 x the head's turn): a knock on the camera rotates the ray and the head together, a head turn does not. A missing ray passes the test. |  |
| 23 | [EN] 1.1.1.2: "Inform if not functional" = "the driver is notified with visual and/or auditory cues within ten seconds of the occlusion being present ... For as long as the system is non-functional, a visual information shall be displayed either permanently or every [10] minutes" | Without an open phone app, the dashcam gives no cue. See [Open proposals](#open-proposals). |
| 24 | [EN] 1.3.3: "a short duration eye closure (1-2 seconds)". [SD202]: "dTmicrosleep ... shall be between 1 and 2s". [ISO] 3.8: "Eye-lid closures: >= 500 ms (indicating microsleeps)" | Looser than the ISO 0.5 s indicator. Closures of 0.5-1.5 s are common in alert driving with a detector based on the eye aspect ratio (EAR). |
| 25 | [EN] 1.3.4: "A driver is deemed asleep when displaying a continued eye closure >= 3 seconds". [SD202]: "dTsleep ... is fixed to 3s" |  |
| 26 | [EN] 1.3.5: "or when the eyes have been closed for >= 6 seconds" |  |
| 27 | [EN] 1 (warn at >= 20 km/h) |  |
| 28 | [EN] 1.3.5 states 3 s after a distraction warning. Here the same time applies after a closure alert. |  |
| 29 | Tuned on recorded data. The published measure is P80: [FR99] "the percent of time eyelids are closed 80% or more"; [ABE] "the eye is defined as being closed when the eyelid is less than 20% open" (near-verbatim). [SC16]: "EAR thresholding (threshold set to 0.2)" (absolute). | The rule calls an eye closed at 45% closure, not at 80%. The MediaPipe eye landmarks never fully meet, so EAR cannot show 80%. |
| 30 | None found. P80 uses 20% open; [SC16] uses an absolute 0.2. |  |
| 31 | Tuned on recorded data. |  |
| 32 | A young open level caused 26.1 false MICROSLEEP and SLEEP alerts per hour in a replay. The time is inside the 1 min allowance of [EN] 1. |  |
| 33 | The same time as the calibrator's gap check. |  |
| 34 | The bridge is for low frame rates. |  |
| 35 | Stoller and Meyer 1994 (the lids drop in downgaze): cited, not read. Snippet, source not identified: "The palpebral aperture generally becomes smaller associated with a downward shift in gaze angle". | See [Look-down or closure](#look-down-or-closure). |
| 36 | Measured on 100-Driver tune data. |  |
| 37 | [ISO] 3.8: "Normal blinks: <= 300 ms ... Long closed durations: 300 ms - 500 ms Eye-lid closures: >= 500 ms (indicating microsleeps)" | Closures of up to 1.5 s count as blinks. No alert uses the blink rate. |
| 38 | [FR99]: "PERCLOS is defined as the percent of time eyelids are closed 80% or more". [DG98] defines P80 over a minute ("the proportion of time in a minute that the eyes are at least 80 percent closed") and gives no alarm level. Llaneras and Meyer, and Dziuda et al. 2021, are cited but not read. Drowsiness level: [EN] 1.3.2 "KSS level >7 at the latest ... functional from 50 km/h"; [DDAW] 3.3.1 warns at KSS 8 (may at 7), active above 70 km/h. | The measure is not P80, and no source was found for 15%. The speed rule (20 km/h) is stricter than EN (50) and DDAW (70). |
| 39 | None. |  |
| 40 | None. |  |
| 41 | GB/T 41797-2022 Table 1 is cited, not verified. [JIE]: "detected yawning if the ratio is above 0.5 in more than 20 frames in videos with a frame rate of 30 frames per second" (0.67 s). Durations: [JIE] "mean duration of each yawn being approximately 6.28 seconds"; [PROV] "The mean yawn duration was 5.9 +- 1.9 s (SD)". | The rule detects fewer yawns than the published one. 3 s is about half the mean yawn, so typical yawns pass. |
| 42 | [EN] 1.4.2: "Microsleep and sleep warnings shall be distinct from and deliver a higher perceived level of urgency than the distraction and impairment warnings". EN gives no numbers. |  |
| 43 | [EN] 1.4.1: "a visual and (haptic and/or audible) warning shall be issued immediately after the driver is classified as distracted". EN gives no length. |  |
| 44 | [EN] 1.4.1: warning "immediately". | Limits nuisance warnings. See [Open proposals](#open-proposals). |
| 45 | None. |  |
| 46 | None. |  |
| 47 | As #5 and #6. |  |
| 48 | None. |  |
| 49 | See [`AIM_LIMITS.md`](AIM_LIMITS.md). | A clipped face (#54, gray or worse) is bad without the head limit, from 20 km/h or at an unknown speed. |
| 50 | None. |  |
| 51 | Counts frames, so that it works at low frame rates. |  |
| 52 | None. |  |
| 53 | The lap and the knees are phone-use gaze locations in [EN] and in the [ADDW] tests. | See [Unreadable eyes](#unreadable-eyes). |
| 54 | [`CLIP_BENCH.md`](CLIP_BENCH.md), 40 stills of 12 subjects. In-frame faces at the edge reach 0.015 (99th percentile). Yellow is the last overhang where the 90th percentile of the gaze error stays within 2 degrees of the baseline. Red is where the detector finds the face half of the time. The size rule catches 81% of mesh-collapse frames and flags 0.6% of unclipped ones. | Measured on stills with the host twin, not on drives or on the board. |
| 55 | [`CLIP_BENCH.md`](CLIP_BENCH.md): the overhang jitters by 0.014 per frame (90th percentile) and 0.043 (99th). |  |
| 56 | None. |  |
| 57 | A driver who does not react to a warning gets a faster climb. |  |
| 58 | It is a setting of its own, so that a change of the gaze zone does not move the drowsiness rules. |  |
| 59 | A look into the lap with 10 degrees of head and lowered lids reaches the limit (40 x 0.25 = 10 degrees). 0.15 is above the open-eye spread of z, and 0.4 s is longer than a blink. The cap keeps the lids alone at 16 degrees, so a closure with a level head is never a downward glance. | The lid term is 0 in head-only calibration. The drowsiness timers don't use this channel. |
| 60 | False on-road frames during a look behind must not end the glance. A forward face found on half of the frames must end it within about 1 s. |  |
| 61 | A lost face is not a head-only view. |  |
| 62 | A line fitted to closure depth against camera elevation (Ava-256, evaluation only, host device path on re-rendered frames, 6 subjects). It starts at 12 degrees because 8 raised one false MICROSLEEP. |  |
| 63 | Without it, the second glance never escalates. |  |

### References

- [EN] Euro NCAP, "Safe Driving - Driver Engagement Protocol", Version 1.2, July 2026 (implementation January 2026). https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf (read).
- [SD202] Euro NCAP, "SD-202 Driver Monitoring Test Procedure", Version 1.2, July 2026. https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf (read). Also: "The tolerance for Long Distraction warning tests is [0.2]s"; vehicle speed "in the range of 20 to 80km/h".
- [ADDW] Commission Delegated Regulation (EU) 2023/2590 of 13 July 2023 (OJ 22.11.2023), Annex I. https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R2590 (read).
- [DDAW] Commission Delegated Regulation (EU) 2021/1341 of 23 April 2021. https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32021R1341 (read).
- [NHTSA] NHTSA, "Visual-Manual NHTSA Driver Distraction Guidelines for In-Vehicle Electronic Devices", 78 FR 24818, 26 April 2013. https://www.federalregister.gov/documents/full_text/html/2013/04/26/2013-09883.html (read). Acceptance criteria include a mean glance "less than or equal to 2.0 seconds" and total eyes-off-road "less than or equal to 12.0 seconds" per task. These criteria apply to in-vehicle device tasks, not to a monitor's warning threshold.
- [FR99] FHWA notice, Federal Register Vol. 64 No. 18, 28 January 1999, pp. 4488-4490 (FR Doc 99-2020). https://www.gpo.gov/fdsys/pkg/FR-1999-01-28/html/99-2020.htm (read).
- [ABE] T. Abe, "PERCLOS-based technologies for detecting drowsiness: current evidence and future directions", Sleep Advances 4(1):zpad006, 2023. https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/ (read through extracts; quotes near-verbatim).
- [SC16] T. Soukupova, J. Cech, "Real-Time Eye Blink Detection using Facial Landmarks", 21st Computer Vision Winter Workshop, February 2016. https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf (read).
- [ISO] ISO/DIS 15007-1 (draft text, 2012), as reproduced in the preview of ISO 15007-1:2014 (withdrawn). https://cdn.standards.iteh.ai/samples/56621/766a2b599ea74f09aa1cc56ff9c8fe92/ISO-15007-1-2014.pdf (read). Also, 3.9: fly-throughs "(< 120 ms) are not treated as fixations".
- [JIE] Z. Jie et al., "Analysis of yawning behaviour in spontaneous expressions of drowsy drivers", FG 2018 workshop. https://www.cl.cam.ac.uk/~mmam3/pub/FG2018-HBU-yawining.pdf (read).
- [PROV] R. Provine (text reproduced at baillement.com; original Provine 1986, Ethology 72:109-122, not read). https://baillement.com/dossier/provine.html (read).
- [KL06] S. G. Klauer, T. A. Dingus, V. L. Neale, J. D. Sudweeks, D. J. Ramsey, "The Impact of Driver Inattention on Near-Crash/Crash Risk: An Analysis Using the 100-Car Naturalistic Driving Study Data", NHTSA DOT HS 810 594, April 2006. https://rosap.ntl.bts.gov/view/dot/62931/dot_62931_DS1.pdf (read). Technical report documentation page, abstract: "However, glances totaling more than 2 seconds for any purpose increase near-crash/crash risk by at least two times that of normal, baseline driving." Executive summary (p. xi): "The analysis of eyeglance behavior indicates that total eyes-off-road durations of greater than 2 seconds significantly increased individual near-crash/crash risk whereas eyeglance durations less than 2 seconds did not significantly increase risk relative to normal, baseline driving."
- [DG98] FHWA Office of Motor Carriers, "PERCLOS: A Valid Psychophysiological Measure of Alertness As Assessed by Psychomotor Vigilance", Tech Brief, Publication No. FHWA-MCRT-98-006, October 1998 (study by D. F. Dinges and R. Grace: this is the "Dinges and Grace 1998" the config cites). https://rosap.ntl.bts.gov/view/dot/113/dot_113_DS1.pdf (read). Quotes: "PERCLOS is the percentage of eyelid closure over the pupil over time and reflects slow eyelid closures ("droops") rather than blinks." "A PERCLOS drowsiness metric was established in a 1994 driving simulator study as the proportion of time in a minute that the eyes are at least 80 percent closed. (Wierwille et al., 1994)" "P80, the proportion of time the eyes were closed at least 80 percent". "It appeared that all technologies had a better prediction of PVT lapses when sampling a longer (20-minute) rather than briefer (1-minute) period." The brief gives no alarm level: it does not support a 15 % limit.
- GB/T 41797-2022 (driver attention monitoring system, performance requirements and test methods): not verified. Only the catalogue scope was read. Clause 4.1 says that the system shall monitor eye closure, abnormal head pose, phone calls, yawning and smoking. The mouth ratio of 0.6 for 3 s stays unverified.
- Not read: Wierwille and Ellsworth 1994 (DOT HS 808 247).
- Cited by the configuration, not read: Victor et al. 2005, Stoller and Meyer 1994, Llaneras and Meyer, Dziuda et al. 2021, the 2023 Euro NCAP Safe Driving protocol, Johns, Schleicher, Caffier, Boyle, SAE J2396, and ISO 15007:2020.

## Frame-rate dependence

The vision board sends 13.6 frames per second with a face. Frames can be dropped, and the rate changes with the load, so the
rules are timed in seconds:

- A glance, a closure, a yawn, and a return to the road start half-way between the last frame before and the first frame of the
  event.
- VATS, the calibrator, and the aim watch add up time intervals.
- The open level and the center, head, and lid buffers take samples on a 0.2 s grid. The closure alerts are therefore armed 30 s
  after the first eye data at any rate.

These parts still depend on the rate:

| # | Part | 8 fps | 12 fps | 16 fps | 30 fps | Effect |
|---|---|---|---|---|---|---|
| F1 | Gaze median of 3 frames (`guard.median_frames`) | 125 ms | 83 ms | 63 ms | 33 ms | Delays the start of a glance by one frame, because the median needs two off-road frames |
| F6 | Age limit of a reused gaze (`guard.gaze_hold_max_s`, 0.25 s) | 1 lost frame reaches the limit | up to 2 lost frames | up to 3 | up to 6 | After more lost frames, a frame counts as head-only |
| F7 | PERCLOS frame weight, at most `drowsy.max_frame_dt_s` (0.25 s) | acts from 2 lost frames | from 3 | from 4 | from 7 | Loses usable time in longer gaps |
| F8 | Head-turn slope over `runtime.slope_win_s` (0.25 s) | 2-3 samples | 3-4 | 4-5 | 7-8 | The slope is noisier at low rates |
| F9 | C buffers (`dms_engine_config.h`) | fits | fits | fits | fits, at the limit | Rates over 30 fps are not tested |
| F10 | Moving rule, `adapter.no_face_move_readings` (3) | - | - | - | - | Counts the phone's speed readings, not camera frames |
| F11 | Clipping band, `aim.clip_worsen_frames` (3) | 0.375 s | 0.25 s | 0.19 s | 0.1 s | Negligible against the 120 s aim watch |

`tests/test_engine4_fps.py` runs both engines on synthetic streams at 8, 12, 16, and 30 fps, and at 12 fps with every fifth frame
dropped:

| Alert | Time after the stated limit |
|---|---|
| LONG_GLANCE | 0.5 to 1.5 frames |
| UNRESPONSIVE, no return | within one frame |
| MICROSLEEP, SLEEP, and UNRESPONSIVE, eyes closed | within one frame |
| End of the warning sound after a return | within one frame |
| End of a critical alert after the eyes open | within one frame |

With dropped frames, "one frame" is the longest gap between two frames.

## How the results were measured

The replay results in the following sections come from the host device path: the vision board's own C code and models run on a PC
on recorded pictures, and the Python engine runs on the resulting FRAME fields. The gaze is held to the board's 73.5 ms frame
period. No result in this document was measured in a car.

| Data | Contents |
|---|---|
| LBW | Recorded drives with gaze labels: 47 tune drives, 4.39 hours after calibration |
| 100-Driver | Acted clips, recorded at 7.5 frames per second from three cameras, by day and by night: normal driving (0.49 hours), distraction, and sleep |

The tools are `tools/engine_phase_eval.py` for distraction and `tools/engine_lookdown_eval.py` for drowsiness.

A warning has "no real glance" when no LBW label within 2 s before and 1 s after it is 20 degrees or more off the drive's center.
Every warning in a normal-driving clip of 100-Driver counts as one too, because those clips have no gaze labels.

## Distraction results

Results with the current values. An unknown speed uses the limits for 50 km/h or more:

| Measure | Speed unknown | 30 km/h |
|---|---:|---:|
| LONG_GLANCE per hour of normal driving (4.88 h) | 32.2 | 15.6 |
| Audible distraction warnings per hour | 28.7 | 15.2 |
| VATS | 13 | 13 |
| UNRESPONSIVE, no return | 27 | 11 |
| Warnings with no real glance | 38 (7 LBW, 31 100-Driver) | 21 |
| Labelled LBW glances of 20 degrees or more warned: 2 s or longer | 61 of 98 | 35 of 98 |
| 3 s or longer | 35 of 36 | 25 of 36 |
| 3.5 s or longer | 21 of 22 | 20 of 22 |
| Look_Down clips warned | 156 of 165 | 148 of 165 |
| Look_Left clips warned | 130 of 166 | 123 of 166 |
| Look_Right clips warned | 134 of 167 | 118 of 167 |
| Text_Left clips warned | 96 of 144 | 68 of 144 |
| Text_Right clips warned | 111 of 175 | 84 of 175 |

With an unknown speed, the median time from the first off-road frame to the warning is 1.54 s for Look_Down and 1.84 s for
Look_Left and Look_Right.

### Other values tried

Each row changes only the named settings. The baseline has 10% hysteresis and is otherwise the current zone and curve.

| Variant | LONG_GLANCE per hour | No return | No real glance | LBW glances of 2 s or longer warned (of 98) | Look_Left / Look_Right warned | Median time, left / right |
|---|---:|---:|---:|---:|---|---|
| Baseline, `hyst_frac` 0.10 | 36.9 | 31 | 44 | 61 | 130 / 135 | 1.84 / 1.84 s |
| **`hyst_frac` 0 (current)** | **32.2** | **26** | **38** | **61** | **130 / 134** | **1.84 / 1.84 s** |
| `curve_lr_far_s` 3.0 | 30.5 | 24 | 38 | 48 | 127 / 130 | 2.65 / 2.57 s |
| `hyst_frac` 0 and `curve_lr_far_s` 3.0 | 25.2 | 18 | 31 | 47 | 127 / 128 | 2.65 / 2.57 s |
| `curve_lr_near_s` 4.0 | 31.5 | 28 | 42 | 57 | 130 / 134 | - |
| `curve_lr_near_deg` 30 | 33.0 | 28 | 43 | 57 | 130 / 134 | - |
| `tolerance_s` 0.5 | 43.0 | 32 | 49 | 65 | 130 / 136 | - |
| Every limit 3.5 s (no curve) | 21.5 | 14 | 24 | 37 | 113 / 110 | 3.53 / 3.53 s |

Removing the hysteresis is the only change that removes warnings with no real glance without losing labelled glances. A later
warning at the far end of the curve removes more of them, but far glances then warn 0.7 to 0.8 s later. The restart in #63 adds
one no-return alert, which gives the 27 in the results.

## Downward glances

These rules act on a downward look:

| Rule | Limit | Setting |
|---|---|---|
| Gaze down boundary | 8.0 model degrees below the center: 30 true degrees x gain 0.2667 | `decision.true_deg`, `decision.gain` |
| Head down boundary | 30 head degrees below the resting head direction | `decision.head_deg` |
| Fused down channel | D over 18 degrees, from the head pitch and the lids (#59) | `decision.down_fused_deg` |
| Look-down closure | The eyes close within 2 s of an open-eyed gaze more than 8.0 model degrees down. The closure counts as a downward glance. | `drowsy.look_down_deg` |
| Head drop | The head pitch falls 12 degrees or more. A closure that starts with it counts as a downward glance. | `drowsy.head_drop_*` |
| Unreadable eyes | No readable eye within 2 s of a gaze more than 8.0 model degrees down | `drowsy.look_down_unreadable` |
| Closure after an off-road gaze | A closure within 2 s of an off-road gaze keeps that gaze until the eyes open | `decision.closure_holds_offroad` |

The gaze model gets the direction of a downward glance right but reads its depth short. The gain also differs between datasets and
faces, so one gain reads some drivers too deep and others too shallow. `tools/models/gaze/results/a3/pitch_check.json` has the
response of earlier gaze models to downward pitch, by dataset. The figures for the current model aren't in the repository.

### Unreadable eyes

In a deep downward look the lids can cover the iris while the EAR stays above the closure level. The eyes are then unreadable, but
not closed. The rule in #53 keeps such a glance off the road:

- It starts only when no closure is open. A blink or a closure is always a closure, so neither can start it.
- A closure with no downward gaze in the 2 s before it stays with the drowsiness rules.
- A closure that begins during the run is a look-down closure. MICROSLEEP and SLEEP are suspended, and the 6 s UNRESPONSIVE is not.
- It ends on the first frame with a readable gaze, or when the face is lost.

Eyes that are unreadable from the start don't trigger the rule. The head boundary then decides. The rule changed no normal-driving
warning in the replay data, and it added a warning in three acted clips. `tests/test_engine4_lookdown.py` covers the cases.

### Look-down or closure

A driver who looks down at a phone or the lap has lowered lids. With the camera above eye level, the EAR then falls to the closure
level, and the look can be taken for a microsleep. The head-drop cue tells the two apart without any calibration. The code is
`HeadDrop` in `dms/drowsy.py` and `hd_step` in `dms_drowsy.c`, and the tests are in `tests/test_engine4_headdrop.py`.

| Part | Value | Setting |
|---|---|---|
| Head pitch | Angle of the head against the camera axis, on every frame with a face; positive is up | - |
| History | One sample every 0.1 s, kept for 2.5 s | `head_drop_sample_s`, `head_drop_hist_s` |
| Reference | Median of the samples from 2.5 s to 0.5 s before; at least 5 | `head_drop_lag_s`, `head_drop_min_samples` |
| Start | Head 12 degrees or more below the reference, with the eyes open or in the first 0.4 s of a closure | `head_drop_deg`, `head_drop_young_s` |
| End | Head back within 6 degrees of the reference, after 10 s, after 2.5 s without a head pitch, or on a recalibration | `head_drop_exit_deg`, `head_drop_max_s` |
| Effect | MICROSLEEP and SLEEP are suspended for the whole closure, its frames don't count for PERCLOS, and it counts as a downward glance. The 6 s UNRESPONSIVE is not suspended. | - |
| Nod guard | A closure that isn't a look-down clears the history after its first 0.4 s, so a nod is never the next reference. A head that drops later than 0.4 s into a closure changes nothing. | - |
| Open-eyed gaze | The gaze cue uses only frames with a relative closure below 0.3 | `look_down_open_z` |

#### Results

Each 100-Driver clip plays after 110 s of the same driver's normal driving, so that the engine is calibrated and the closure alerts
are armed. A closure alert is a MICROSLEEP, a SLEEP, or an eyes-closed UNRESPONSIVE.

| Measure | Without the head drop and open-eyed gaze cues | With both (current) |
|---|---|---|
| Armed sleep test, 166 clips: caught, all (day / night) | 61.4% (80.7 / 39.7) | 63.9% (84.1 / 41.0) |
| Closure alerts on awake drivers, per clip-hour | 91.2 | 92.7 |
| Closure alerts in 4.88 h of normal driving | 0 | 0 |
| Look_Down clips (165) with a closure alert / with MICROSLEEP or SLEEP | 63 / 45 | 33 / 2 |
| Text_Left clips (144) | 52 / 51 | 38 / 29 |
| Text_Right clips (175) | 64 / 61 | 33 / 19 |
| Operate_Radio clips | 18 / 17 | 9 / 6 |
| Operate_GPS clips | 8 / 8 | 9 / 7 |
| Make_Up clips | 6 / 5 | 3 / 2 |
| Look_Down clips at a known speed of 0, never calibrated | 116 / 116 | 36 / 5 |

Most of the Look_Down clips that still alert are the 6 s UNRESPONSIVE. Most alerts on awake drivers come from yawns, talking, and
looks upward, where the head doesn't drop.

#### Choice of the values

The table gives the sleep clips caught and the clips with a closure alert / with MICROSLEEP or SLEEP:

| Setting | Sleep caught (day / night) | Awake alerts per clip-hour | Look_Down | Text_Left | Text_Right |
|---|---|---:|---|---|---|
| Neither cue | 61.4% (80.7 / 39.7) | 91.2 | 63 / 45 | 52 / 51 | 64 / 61 |
| Head drop 8 only | 61.4% | 89.6 | 32 / 1 | 29 / 17 | 30 / 13 |
| Head drop 10 only | 61.4% | 91.2 | 32 / 2 | 33 / 23 | 30 / 14 |
| Head drop 12 only | 61.4% | 91.2 | 32 / 1 | 35 / 26 | 32 / 17 |
| Head drop 15 only | 61.4% | 91.2 | 32 / 2 | 37 / 29 | 36 / 21 |
| Calibrated head boundary 20 only | 61.4% | - | 41 / 14 | 46 / 43 | 55 / 48 |
| Calibrated head boundary 15 only | 61.4% | - | 36 / 8 | 42 / 35 | 49 / 39 |
| Gaze cue off | 66.9% (85.2 / 46.2) | - | 89 / 73 | 65 / 65 | 80 / 80 |
| **Head drop 12 and open-eyed gaze 0.3 (current)** | **63.9% (84.1 / 41.0)** | **92.7** | **33 / 2** | **38 / 29** | **33 / 19** |
| Head drop 12 and open-eyed gaze 0.2 | 64.5% (84.1 / 42.3) | 91.4 | 34 / 3 | 42 / 33 | 32 / 18 |
| Head drop 12, gaze cue off | 66.3% (85.2 / 44.9) | 92.2 | 35 / 4 | 42 / 33 | 35 / 21 |
| Current with an exit of 3 | 63.3% (83.0 / 41.0) | 92.7 | 33 / 2 | 34 / 25 | 31 / 17 |
| Current with an exit of 9 | 63.9% (84.1 / 41.0) | 92.7 | 33 / 3 | 42 / 33 | 38 / 24 |
| Current with a 5 s maximum | 63.9% (84.1 / 41.0) | 92.7 | 35 / 4 | 39 / 30 | 36 / 22 |

- **Head drop, 12 degrees**: the smallest drop that loses no sleep clip when every class is replayed. 10 degrees loses one and 8
  degrees loses two. At the start of a closure, the median drop is 1.7 degrees in sleep clips and 26.9 degrees in Look_Down clips.
- **Open level quantile, 0.7** (`drowsy.q`): 0.6 cuts the awake alerts to 83.5 per clip-hour and the sleep clips caught to 60.8%.
  0.8 gives 102.0 per clip-hour and 63.9%.

These cues were measured and aren't used:

| Cue | Closures marked in sleep clips | Closures marked in Look_Down clips | Why not |
|---|---:|---:|---|
| Gaze drop of 15 model degrees against its last 2 s | 10 of 113 | - | The gaze reads about 8 model degrees low through closing lids, so the cue marks real closures |
| Gaze drop of 20 model degrees | 0 of 113 | 33 of 63 | As above |
| Lids closing within 0.3 s | 81 of 113 | 50 of 63 | Doesn't separate the two |
| Both eyes closed alike | - | - | Doesn't separate the two, and loses sleep closures |
| Open mouth | - | - | Separates yawns, but the jaw also drops in sleep |

#### Camera above eye level

The cameras in the datasets are at or below eye level. To test a higher camera, the EAR of 793 look-down clips was lowered
artificially to a relative closure of 0.55 or more. The table gives the clips with a MICROSLEEP or SLEEP without / with the two
cues:

| Condition | Lowered at once | Lowered over 0.5 s | Lowered after 1 s | Lowered, gaze unreadable |
|---|---|---|---|---|
| 13.6 fps, calibrated | 676 / 256 | 481 / 210 | 435 / 193 | 676 / 256 |
| 8 fps, calibrated | 668 / 268 | 489 / 218 | 428 / 196 | 668 / 268 |
| 13.6 fps, known speed of 0, never calibrated | 746 / 260 | 737 / 233 | 726 / 230 | 746 / 260 |
| 13.6 fps, unknown speed, never calibrated | 670 / 252 | 477 / 206 | 430 / 189 | 670 / 252 |

The clips that still alert are looks made with the eyes and a head drop under 12 degrees.

#### Limits

- A nod within 0.4 s of the lids closing suspends that closure. Only the 6 s UNRESPONSIVE catches it.
- A real closure that begins while the head is held down, up to 10 s after the drop, is suspended in the same way.
- At a known speed of 0, the head drop loses 3 of 166 sleep clips.
- No real driver was measured with a camera above eye level.

## Sealed test

The sealed LBW drives (28 drives of 10 drivers, 2.48 hours) were scored once and were never used to choose a value. The score used
the vision board's current models, but an engine zone of 20.76 left, 16.0 right, 12.36 up, and 8.0 down in model degrees, and fixed
glance limits. It isn't a test of the current zone and curve. The rules of the test are in
[`gaze_eval/PROTOCOL.md`](gaze_eval/PROTOCOL.md).

| Measure | Result |
|---|---|
| Labelled glances warned: 2 s or longer | 17 of 58 |
| 3 s or longer | 10 of 22 |
| 3.5 s or longer | 6 of 7 |
| Warnings with no real glance | 2, which is 0.81 per hour (95% interval 0.10-2.91) |
| Closure alerts | 0 |

## Open proposals

These changes aren't in the engine:

1. **Cue for a limited view (#23)**: give a sound or a light within 10 s when the view stays head-only or the face isn't visible while
   moving, and repeat it. [EN] 1.1.1.2 asks for this.
2. **Repeated warnings (#44)**: allow a new LONG_GLANCE to sound once the driver has looked at the road for 4 s, or shorten
   `adapter.realert_min_s`. The Euro NCAP tests run distraction events back to back, each "preceded by a four second on-road gaze"
   ([EN] 1.2.1).
3. **PERCLOS limit (#38)**: check the 15% limit on drowsy drivers against the KSS scale. No published source for it was found.
4. **Yawn rule (#41)**: check it against GB/T 41797-2022 Table 1.
5. **Glance start (F1)**: date a glance from the first raw off-road frame. This removes the one-frame delay, which at 8 fps is
   125 ms. The Euro NCAP test tolerance is 0.2 s ([SD202]).
6. **Age of a reused gaze (F6)**: raise `guard.gaze_hold_max_s` to 0.3 s, so that one lost frame at 8 fps doesn't make a frame
   head-only.
7. **Head down boundary (#14)**: measure the head pitch in downward glances and set the boundary from the data.
