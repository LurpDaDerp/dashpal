# DashPal 4.0 engine: rule thresholds, their sources, and frame-rate dependence

This document lists every rule threshold and timing constant of the driver-monitoring engine. For each one it gives the
published source (or "design choice" and the reason), says whether the value agrees with that source, and says whether
the value depends on the frame rate. The values live in `dms/config_default.json` (the Python reference engine `dms/`).
The C engine `firmware/components/dms_engine/` reads the same numbers through the generated
`src/dms_engine_config.c`. The two engines are kept frame-for-frame identical.

Value changes are product decisions. The owner set the zone (#12), the deviation-dependent single-glance limit (#1-#3), the VATS radius rule (#9), the no-return escalation (#16) and the no-return critical step (#57) on 2026-12-12, with a research amendment to the curve's far points; their replay is under "Smaller zone and the glance curve". Other proposals are listed under "Proposed changes". Three rule
changes were applied in both engines after the review, with every value kept: the unreadable-eye downward fallback (#53;
"Downward glances"), the frame-rate fixes F2, F2a-c, F3, F4 and F5 ("Frame-rate dependence"), and source wording
(the Klauer and Dinges and Grace documents were read; what is still unread stays marked).

Location key: `J:n` = `dms/config_default.json` line n. `C:n` = `firmware/components/dms_engine/src/dms_engine_config.c`
line n. Use sites are given where the rule logic matters.

Verdict key:
- **agrees**: the value meets the source, or lies inside its range.
- **stricter**: warns earlier, more often, or in more cases than the source requires.
- **looser**: warns later or less often than the source.
- **design choice**: no published source.

Frame-rate key:
- **time**: timed in seconds and independent of the frame rate (checked).
- **F1-F10**: depends on the frame rate; see "Frame-rate dependence" below.

Sources were fetched on 2026-12-05 (Klauer et al. 2006 and the Dinges and Grace tech brief in a second pass the same day). The quotes are verbatim from the fetched text, except where marked "snippet" (search
result text only, document not read). The reference list follows the table.

## Threshold table

| # | Threshold | Value | Location (Python / C) | Source: quote | Verdict | Frame rate |
|---|---|---|---|---|---|---|
| 1 | Single long glance: left / right curve | 3.5 s up to 20 true deg, linear to 2.0 s at 60 deg, the same slope on to the 1.5 s floor (about 73 deg); E_lr = r x the side's true-degree bound (gaze 20, head 30) | `decision.curve_lr_*`, `curve_min_s`; `dms/decision.py` `channel_limit_s`, `dms_decision.c` `dec_channel_limit_s` | [ADDW] 3.3.2.1: "the gaze of the driver in the Area 3 last for a maximum time of 3,5 seconds in the nominal situation". [EN] 1.2.1: "a single long duration driver gaze away from the forward road between 3 and 4 seconds". 2.0 s at the far-side mirror (about 60-70 deg in a left-hand-drive car): the NHTSA 2013 visual-manual guidelines' single-glance criterion (2.0 s); right-mirror glances average 1.2-1.4 s (Rockwell; Nagata and Kuriyama 1985, cited in Lee, Olsen and Wierwille 2004; not read), so 1.5 s there would fire on roughly one mirror glance in five. 1.5 s floor: the owner's number | 3.5 s at the zone edge agrees with ADDW's nominal and EN's range; stricter further out (the owner's choice, 2026-12-12, with the research amendment); floor design choice | time (integrator sums seg / T) |
| 2 | Single long glance: up and down | up 3.5 s flat; down 2.0 s up to 25 true deg, linear to 1.5 s at 35 deg and beyond (E_dn = r x the down bound: gaze 30, head 30; the fused down channel at D); blend T = (1 - w) T_lr + w T_vert with w = v^2 / r^2; more than one channel off: the smallest; look-down closure and unreadable-eye downward run 1.5 s; face lost after a turn away 1.5 s | `decision.curve_up_s`, `curve_down_*`, `curve_lost_s` | Down: [ADDW] 3.3.1.3 (Area 3 below 30 deg down); NHTSA 2013 / [KL06] 2.0 s; 1.5 s the NHTSA occlusion interval. Up: design choice (nothing to look at above the road but the interior mirror, reached sideways) | down stricter than ADDW's 3.5 s (owner's choice with the research amendment); up agrees with ADDW's nominal | time |
| 3 | Single long glance: speed | every limit +1.0 s at a known speed below 50 km/h; as the curve at 50 km/h or more and without a speed (glance_curve false: 2.5 s / 3.5 s / 2.5 s, the old tiers) | `decision.curve_low_speed_add_s`, `speed_tier_high_kmh` | [ADDW] 3.3.2.2: "(a) vehicle's speed at 20 km/h or above; (b) ... a maximum time of 6 seconds in the nominal situation" | stricter than ADDW at 20-50 km/h (at most 4.5 s); the owner's choice | time |
| 4 | Speed tier boundary | 50 km/h | J:134 / C:103 | [ADDW] 3.3.2.1 "vehicle's speed at 50 km/h or above" | agrees | - |
| 5 | Distraction warnings enabled (speed gate on) | 20 km/h | J:146 / C:115 | [EN] 1: "For the distraction, microsleep, sleep and unresponsive driver states, the vehicle shall warn and/or intervene at forward speed of at least 20 km/h". [ADDW] 3.1.1: "The ADDW system shall be automatically activated above the speed of 20 km/h" | agrees | - |
| 6 | Speed gate off | below 15 km/h for 2 s | J:147-148 / C:116-117 | design choice: hysteresis so the gate does not chatter around 20 km/h. Consistent with [ADDW] 3.3.2.3: "This length of time is measured regardless of the speed of the vehicle, as long as the ADDW system is activated" | design choice (stricter: stays on down to 15 km/h) | time |
| 7 | Speed unknown keeps every gate open | - | `dms/decision.py` `_update_gate`, `dms/adapter.py` | design choice: a camera-only unit without a phone has no speed, and silence would leave the driver unmonitored | stricter than EN/ADDW (also warns below 20 km/h and when stopped) | - |
| 8 | Blip tolerance: an on-road blip shorter than this does not end a glance | 0.3 s | J:137 / C:106; `dms/decision.py:265-268`, `dms_decision.c:295` | [ADDW] 3.3.2.4: "with a minimum time tolerance of 50 milliseconds (eye saccades)". [ISO] 3.8: "Normal blinks: <= 300 ms (mean duration 257 ms ...)" | agrees (above the ADDW minimum; covers a normal blink) | time (half-way onset) |
| 9 | VATS | 10 s off-road within 30 s; a frame counts only at gaze radius >= 1.5 (30 true deg left / right, 22.5 up), in the down zone at any radius, with the head off the road, or as a look-down / lost-after-a-turn frame; half-way edges | `decision.vats_*`, `vats_min_r`; `dms/decision.py` step | [EN] 1.2.2: "a driver who glances away from the forward road view for a cumulative 10 seconds within a 30 second time period" | 10 s in 30 s agrees; the radius rule is looser than EN for glances inside 30 deg sideways (the owner's choice, so curve-following inside the old zone does not fill the budget); downward at any radius design choice | time (sums intervals) |
| 10 | VATS clears | total below 10 s and 2 s back on the road | J:142 / C:111 | [EN] 1.2.2 ends the event "when the driver's attention returns to the forward road view for a period long enough for the driver to fully interpret the road situation" (no number). The 2023 protocol's 2 s reset cited in the config was not fetched in this run | design choice (2 s fills EN's unnumbered "long enough") | time |
| 11 | Mirror glances count toward VATS and the single glance | yes | J:141 | [ADDW] 3.3.1.3: "by default, any area considered in Area 2 [windscreen and windows, plus 10 deg] is excluded from Area 3". [EN] lists mirrors among the "Driving task" gaze locations | stricter than ADDW. Justified for a camera-only unit: it does not know where the windows are | - |
| 12 | Attentive zone (gaze), true degrees from the learned centre | 20 left, 20 right, 15 up, 30 down (model: 13.8 left and right, 6.18 up, 8.0 down after gain); the down direction is mainly judged by the fused down channel (#59) | `decision.true_deg`; `dms/decision.py` `gaze_bounds()` | [ADDW] 3.3.1.3: "Area 3 is designated by any area below a plane, 30 deg downward from the driver's ocular reference point". Area 1 starts at "+55 deg (to the right) and ... -55 deg (to the left)". EN gives no angle | stricter than ADDW left, right and up (the owner's choice, 2026-12-12); down equal to ADDW's 30 deg for the gaze alone, with the fused channel stricter. See "Downward glances" for the gain | - |
| 13 | Gaze-model gain and noise floor | gain 0.69 / 0.69 / 0.412 / 0.2667 (left / right / up / down); floor 3 x 2.326 / 1.62 deg | `decision.gain`, `noise_deg` | left / right: T, measured on the host device-path E1 gaze (one symmetric value); up / down and noise: gaze-deploy, float model; no published source applies | measured; host-float gains on downward sets differ (see "Downward glances") | - |
| 14 | Head zone | 30 left, 30 right, 20 up, 30 down | `decision.head_deg` | design choice (gaze-deploy refit, 30 each way; up 20 so a head raised to the interior lights or the sky is off the road before the 30 deg a sideways turn needs). No standard rules on head angle; ADDW speaks only of "the gaze of the driver" | design choice | - |
| 15 | Zone hysteresis | 0 (reference mode 10 %) | `decision.hyst_frac` | design choice (2026-12-13): with 10 % a glance ended only inside 90 % of the boundary; 0 removes 6 of 44 warnings with no real glance and loses no LBW label glance or distraction clip warning (replay below) | design choice | - |
| 16 | No return after a distraction warning -> UNRESPONSIVE | clamp(2.0 x T / 1.5, 2.0, 3.0) s for a steady glance: a timer to 2.0 s running at R / T (R 1.5 s, T the frame's single-glance limit) within [2/3, 1]; frames without an off-road limit keep the last rate | `alerts.unresponsive_after_s`, `unresponsive_after_max_s`, `no_return_ref_s`; `dms/alerts.py`, `dms_alerts.c` | [EN] 1.3.5: "A driver may be classified as unresponsive when their gaze does not return to the forward road view within 3 seconds after a distraction warning being issued" | agrees (never later than 3 s); stricter for far glances (the owner's choice) | time |
| 17 | A return must last | 0.3 s | J:199 / C:165; `dms/alerts.py`, `dms/engine.py` (adapter step) | design choice: a blink's head-only frame must not count as a return. EN gives no minimum | design choice | time (half-way; was F4) |
| 18 | Glance logged (GLANCE, log only) | >= 2.0 s | J:149 / C:118 | [NHTSA] V: "Long (greater than 2.0 seconds) glances by the driver away from the forward road scene are correlated with increased crash/near-crash risk". [KL06] report documentation page: "glances totaling more than 2 seconds for any purpose increase near-crash/crash risk by at least two times that of normal, baseline driving" | agrees | time |
| 19 | Calibration: provisional centre | 30 s of face time | J:20 / C:12 | [ADDW] 3.1.1: "A cumulative period of up to 1 minute of driving at speeds >= 20 km/h is permitted for the system to begin measuring the driver state and to calibrate itself". [EN] 1: "a total of 1 minute of driving at forward speed of at least 10 km/h is allowed" | agrees (inside the 1 min allowance) | time (samples weighted by elapsed time) |
| 20 | Calibration learns only at | 20 km/h on, off below 15 km/h for 2 s | J:54-56 / C:46-48 | [ADDW] 3.1.1 (calibration at >= 20 km/h); off rule as #6 | agrees; off rule design choice | time |
| 21 | Face lost -> the runtime's face-lost condition (no alert: no FACE_LOST event and no sound; it feeds the aim watch's no_face part while moving) | 2 s | J:28 / C:20 | design choice (gaze-deploy). [EN] 1.1.1.2 asks that the driver be "notified with visual and/or auditory cues within ten seconds of the occlusion being present" when the system is not functional | the engine gives no cue of its own; STATUS 1 no face reaches the app at once, so EN is met only if the app shows it | time |
| 22 | Face-lost turn rule (face lost after a turn counts as off-road) | turn >= 10 deg, rise 5 deg in 1 s, or the head's extrapolated deviation >= 30 deg at the loss; the gaze ray turned at most max(4 deg, 0.5 x the head's turn) in that second (a missing ray passes); up to 5 s, then the away latch (#60) | `runtime.lost_*`; `dms/runtime.py`, `dms_runtime.c` | turn and rise: design choice / tuned (gaze-deploy runs/m2_v2); far head 30 deg, ray test: design choice (lost track, synthetic turns S1-S17 at 13.6 fps: a knock rotates ray and head together, a head turn leaves the ray) | design choice | F8 |
| 23 | Head-only view -> MONITORING_LIMITED | 2 s; logged, never sounds; STATUS 3 to the app | J:201 / C:167 | [EN] 1.1.1.2: "Inform if not functional" = "the driver is notified with visual and/or auditory cues within ten seconds of the occlusion being present ... For as long as the system is non-functional, a visual information shall be displayed either permanently or every [10] minutes" | looser than EN when no phone app is open (the device itself gives no cue); see proposals | time |
| 24 | MICROSLEEP | 1.5 s closure | J:162 / C:131; `dms_drowsy.c:79` | [EN] 1.3.3: "a short duration eye closure (1-2 seconds)". [SD202]: "dTmicrosleep ... shall be between 1 and 2s". [ISO] 3.8: "Eye-lid closures: >= 500 ms (indicating microsleeps)" | agrees with EN; looser than the ISO 0.5 s indicator. Justified: EN is the rating anchor, and closures of 0.5-1.5 s are common in alert driving with an EAR detector | time |
| 25 | SLEEP | 3.0 s closure | J:163 / C:132 | [EN] 1.3.4: "A driver is deemed asleep when displaying a continued eye closure >= 3 seconds". [SD202]: "dTsleep ... is fixed to 3s" | agrees | time |
| 26 | UNRESPONSIVE (eyes closed) | 6.0 s closure, never suspended | J:164,178 / C:133,144 | [EN] 1.3.5: "or when the eyes have been closed for >= 6 seconds" | agrees | time |
| 27 | Closure alerts' speed rule | MICROSLEEP needs the speed gate; SLEEP and UNRESPONSIVE sound at any speed | `dms/adapter.py` | [EN] 1 (warn at >= 20 km/h) | agrees for MICROSLEEP; stricter for SLEEP and UNRESPONSIVE | - |
| 28 | No open-eyed return after MICROSLEEP/SLEEP -> UNRESPONSIVE | 3 s | J:210 / C:176 | design choice anchored on [EN] 1.3.5, which states 3 s after a distraction warning; here it is applied after a closure alert | design choice (extension of EN) | time |
| 29 | Closure episode on / off (relative closure 1 - EAR/open level) | 0.45 / 0.36 | J:158-159 / C:127-128 | tuned (gaze-deploy runs/m2_drowsy). Published "closed" is P80: [FR99] "the percent of time eyelids are closed 80% or more"; [ABE] "the eye is defined as being closed when the eyelid is less than 20% open" (near-verbatim). [SC16]: "EAR thresholding (threshold set to 0.2)" (absolute) | design choice; differs from P80 (calls an eye closed at 45 % closure, not 80 %). Justified: MediaPipe eye landmarks never fully meet, so 80 % cannot be read from EAR | time |
| 30 | Eye readable for the view ladder: EAR at least half the open level | 0.5 | J:46 / C:38 | none found (P80 uses 20 % open; [SC16] uses an absolute 0.2) | design choice | time (grid sampler; was F3) |
| 31 | Open level: quantile, window, minimum samples | 0.7 quantile of 120 s, >= 10 samples (1.8 s of eye data) | J:154-157 / C:123-126 | tuned (gaze-deploy) | design choice | time (0.2 s grid sampler; was F2, F2b) |
| 32 | Closure alerts armed after | 30 s of EAR samples (151 samples on the 0.2 s grid = 150 intervals) | J:181 / C:147; `dms/drowsy.py:130,134`, `dms_drowsy.c:72` | design choice (architect, after track T4 measured 26.1 false microsleep/sleep per hour). Inside the [EN] 1 allowance of 1 minute before measuring | design choice (within EN) | time (grid; was F2a: 37.5 s at 8-16 fps) |
| 33 | Open level re-learned after | 10 s without a face, or a forced recalibration | J:182-183 / C:148-149 | design choice (same as the calibrator's gap check) | design choice | time |
| 34 | Gap without eye data ends a closure / bridged | 0.5 s / 1.0 s | J:160-161 / C:129-130 | design choice (gaze-deploy; bridge for low frame rates) | design choice | time |
| 35 | Look-down suspension of MICROSLEEP/SLEEP | head drop >= 12 deg below the median raw head pitch of 0.5-2.5 s before, with the lids or at most 0.4 s after (`drowsy.head_drop_*`, no calibration); last gaze read with open eyes (relative closure < 0.3, `drowsy.look_down_open_z`) below the down boundary at most 2 s before; a closure inside an unreadable-eye downward run (#53); head down > 30 deg at onset. See "Look-down or closure" | J:173-180 / C:139-146; `dms/drowsy.py` `HeadDrop`, `dms_drowsy.c` `hd_step` | Stoller and Meyer 1994 (lids drop in downgaze) is cited by the architecture note; not fetched in this run. Snippet only, source unidentified: "The palpebral aperture generally becomes smaller associated with a downward shift in gaze angle" | design choice (physiology not verified here) | time |
| 36 | Non-frontal suspension | head yaw > 45 deg | J:177 / C:143 | design choice, measured on 100-Driver tune streams | design choice | - |
| 37 | Blink = closure episode shorter than | 1.5 s (blink rate, log only) | `dms/drowsy.py` `_end_episode` | [ISO] 3.8: "Normal blinks: <= 300 ms ... Long closed durations: 300 ms - 500 ms Eye-lid closures: >= 500 ms (indicating microsleeps)" | looser (counts closures of up to 1.5 s as blinks); not used for alerts | time |
| 38 | PERCLOS advisory (FATIGUE_DROWSY, chime) | relative closure >= 0.45 for >= 15 % of 60 s | J:186-188, J:170 / C:152-154, C:136 | Definition: [FR99] "PERCLOS is defined as the percent of time eyelids are closed 80% or more". No published alarm level was found (the config cites Llaneras and Meyer, VTTI, and Dziuda et al. 2021: not read). [DG98] defines P80 over a minute ("the proportion of time in a minute that the eyes are at least 80 percent closed") and gives no alarm level. Drowsiness level: [EN] 1.3.2 "KSS level >7 at the latest ... functional from 50 km/h"; [DDAW] 3.3.1 warns at KSS 8 (may at 7), active above 70 km/h | design choice (the measure is not P80; 15 % is unsourced here). Speed rule stricter (20 km/h vs EN 50 / DDAW 70) | time (F7 with drops) |
| 39 | PERCLOS needs usable data | 50 % of the window | J:171 / C:137 | design choice | design choice | time |
| 40 | PERCLOS limit with yawns | 12 % with 3 yawns in 15 min | J:189-191 / C:155-157 | design choice | design choice | time |
| 41 | Yawn (YAWN, log only) | mouth ratio > 0.6 for >= 3 s, max 15 s, gap 0.5 s | J:192-195 / C:158-161; `dms/advisory.py:68` | The config cites GB/T 41797-2022 Table 1 (not fetched). Found: [JIE] "detected yawning if the ratio is above 0.5 in more than 20 frames in videos with a frame rate of 30 frames per second" (0.67 s); durations: [JIE] "mean duration of each yawn being approximately 6.28 seconds", [PROV] "The mean yawn duration was 5.9 +- 1.9 s (SD)" | stricter than the 0.5 / 0.67 s rule found (fewer detections); 3 s is about half the mean yawn, so typical yawns pass. MAR 0.6 / 3 s unverified | time (half-way) |
| 42 | Critical alert escalation | level steps every 2 s, 4 levels; clears after 1 s of open eyes on the road | J:207-209 / C:173-175 | design choice (DashPal 3.6). [EN] 1.4.2: "Microsleep and sleep warnings shall be distinct from and deliver a higher perceived level of urgency than the distraction and impairment warnings" | agrees qualitatively; values design choice | time (clear counted from half-way; was F5) |
| 43 | Distraction warning length | until 0.3 s back on the road, a stop, or 10 s | J:212 / C:178 | design choice (DashPal 3.6). [EN] 1.4.1: "a visual and (haptic and/or audible) warning shall be issued immediately after the driver is classified as distracted" | design choice | F4 |
| 44 | Repeat suppression | LONG_GLANCE within 15 s of the last sounded one, VATS within 30 s: logged silent; advisories once per 10 min | J:213-215 / C:179-181 | design choice (DashPal 3.6, against nuisance). [EN] 1.4.1 (warning "immediately") | looser than EN for back-to-back events (see proposals) | time |
| 45 | Critical stand-down | face gone 30 s with no known speed >= 10 km/h | J:211 / C:177 | design choice (DashPal 3.6) | design choice | time |
| 46 | Stopped / moving for the aim watch's no_face part | < 10 km/h for 3 s = stopped; >= 10 km/h held 3 s with 3 readings, or 6 s; unknown 3 s | J:219-225 / C:185-191 | design choice (DashPal 3.6) | design choice | F10 (phone readings) |
| 47 | Alert gate (adapter) | 20 km/h on, below 15 km/h for 2 s off | J:216-218 / C:182-184 | as #5 and #6 | agrees / design choice | time |
| 48 | Monitoring restored | 2 s of tracking | J:226 / C:192 | design choice (DashPal 3.6) | design choice | time |
| 49 | Aim watch | bad placement score < 0.50 (size, angle and roll; the frame part is left to #54), good >= 0.60, head within 15 deg, 120 s each way, observes at >= 20 km/h; a clipped face (#54 gray or worse) is bad at >= 20 km/h or unknown speed without the head gate | J:246-251 / C:212-217 | design choice (DashPal 3.6, docs/AIM_LIMITS.md; set for the old 66 deg lens) | design choice | time |
| 50 | Camera stall | 1 s without a valid FRAME | J:254 / C:220 | design choice (architecture section 6) | design choice | time |
| 51 | Gaze outlier guard | median of the last 3 frames within 0.6 s | J:15-16 / C:7-8; `dms/guard.py:35-38`, `dms_engine.c:257` | design choice (gaze-deploy; counted frames for low rates) | design choice | F1 |
| 52 | Gaze reuse on frames without the gaze model | held gaze at most 0.25 s old | J:17 / C:9; `dms/engine.py:303,393`, `dms_engine.c:426,560` | design choice (architecture 3.5) | design choice | F6 |
| 53 | Unreadable-eye downward fallback | no readable eye, no closure episode open, within 2 s (#35's `look_down_max_age_s`) of a readable gaze below the down boundary: off-road "down" until a readable gaze returns | `drowsy.look_down_unreadable`; `dms/engine.py` step 2-3, `dms_engine.c` | design choice. Lap and knees are phone-use gaze locations in [EN] and the [ADDW] tests; the lid-drop physiology (Stoller and Meyer 1994) is cited, not verified | design choice | time (the 2 s age) |
| 54 | Face-clipping band (aim watch, re-aim level; no-credit rule) | per-side overhang of the FRAME's lm_box in box widths / heights: gray > 0.02; yellow > 0.06 left / right, > 0.25 top, > 0.35 bottom, or sqrt(w h) < 0.85 x the held size with some side within 0.10 box sizes of an edge; red > 0.25 / 0.40 / 0.50 | `aim.clip_none_box`, `clip_gaze_*`, `clip_off_*`, `clip_shrink_ratio`, `clip_shrink_edge_box`; `dms/aim.py` `raw_band`, `dms_alerts.c` `clip_raw_band` | measured: docs/CLIP_BENCH.md (pinned F4 E1 host twin, 40 stills, 12 subjects): in-frame edge faces p99 0.015; the gaze cut-offs are the last overhang bins whose gaze p90 stays within baseline + 2 deg; red = the cold detector's 50 % face-found points; the shrink catches 81 % of mesh-collapse frames and flags 0.6 % of unclipped ones | measured on stills (host twin), not on drives or the board | frame (per frame) |
| 55 | Clip band hysteresis and held size | worse after 3 frames; better after 1 s below every threshold less 0.03 (not below 0); held size: 1 s time-constant mean of fully-inside frames, forgotten after 30 s | `aim.clip_worsen_frames`, `clip_improve_s`, `clip_margin_box`, `clip_shrink_tau_s`, `clip_shrink_hold_s`; `dms/aim.py` `ClipBand`, `dms_alerts.c` `aim_clip_step` | measured: docs/CLIP_BENCH.md (overhang jitter p90 0.014, p99 0.043 per frame, spread 0.05 p90); the held-size constants are a design choice | 0.03, 1 s from the bench; 3 frames, 1 s and 30 s design choice | F11 |
| 56 | Re-aim level (STATUS aim_level) | the highest band holding at least 0.5 of the watch's bad seconds (band or worse), hysteresis 0.05; placement problems 2, face out of view at speed 3 | `aim.level_share`, `aim.level_margin`; `dms/aim.py` `AimWatch`, `dms_alerts.c` `aim_step` | design choice | design choice | time |
| 57 | Critical level step after a no-return escalation | 1.5 s (closure criticals 2.0 s); the buzzer latches the step at the critical's start | `adapter.critical_step_no_return_s`; `dms/adapter.py`, `dms_adapter.c`; XIAO `alert_sounds.c`, `buzzer_pattern.c` | design choice (the owner's, 2026-12-12: a driver who did not react to a warning gets the faster climb) | design choice | time |
| 58 | Look-down cue limit | 8.0 model deg below the centre (the gaze down boundary) | `drowsy.look_down_deg` | design choice: pinned, so a change of the gaze zone does not move the closure-timer suspension, the PERCLOS exclusion or the unreadable-eye downward fallback | design choice | - |
| 59 | Fused down channel | D = head pitch below its learned rest + 40 deg x clip(z_min - 0.15, 0, 0.40), z_min the smallest relative closure of the last 0.4 s (0 lid term in head-only calibration); off the road at D > 18 deg, limit the down curve at D, VATS zone down; not used by the drowsiness timers | `decision.down_fused`, `down_fused_deg`, `down_lid_min_s`, `down_lid_gain_deg`, `down_lid_z0`, `down_lid_zcap`; `dms/engine.py` `_down_deg`, `dms_engine.c` `down_deg_of`, `dms/decision.py`, `dms_decision.c` | design choice: 18 deg = the old head-down boundary's reach for a lap look with the head alone (30 x 0.6); the lid term turns a lowered lid into degrees so a lap look with 10 deg of head and lowered lids reaches it (40 x 0.25 = 10 deg); 0.15 is above the open-eye spread of z, 0.4 s is longer than a blink; the cap 0.40 keeps the lids alone at 16 deg, under 18, so a closure with a level head is never a downward glance (with 0.45 it sat exactly on the boundary; 0.40 and 0.425 change no Look_Down or Text warning on the replay) | design choice | time (0.4 s window) |
| 60 | Away latch | a calibrated lost-off glance latches: face-lost frames (and face frames with no usable view) stay off the road at the 1.5 s limit; the glance ends when on-road evidence (on-road time minus 0.25 x other time) reaches 0.3 s | `decision.away_latch`, `away_leak`; `dms/decision.py`, `dms_decision.c` | design choice (lost track: garbage on-road frames during a look behind must not end it; a forward face found on half the frames, LBW drive 43, must return within about 1 s) | design choice | time |
| 61 | Lost face ends the head-only stretch | a frame with no face resets the 2 s head-only timer behind MONITORING_LIMITED | `alerts.degraded_reset_on_lost` | design choice (lost track R5: a lost face is no head-only view) | design choice | - |
| 63 | No-return restart on a new long glance | a long glance that starts while VATS keeps the distraction on, after a return, restarts the no-return timing | `alerts.no_return_restart`; `dms/alerts.py`, `dms_alerts.c` | design choice (bench finding 2026-12-13: the second glance never escalated) | design choice | - |
| 62 | Low-camera closure compensation | k = clamp(1 - 0.017 x max(0, median head pitch - 12 deg), 0.6, 1) on the open level's window and grid; closure levels and PERCLOS level x k, reported closure / k | `drowsy.pitch_comp_p0_deg`, `pitch_comp_slope`, `pitch_comp_kmin`; `dms/drowsy.py`, `dms_drowsy.c` | design choice: a line fitted on closure depth against camera elevation (Ava-256, evaluation only, host device-path twin on re-rendered frames, 6 subjects); start at 12 not 8 because 8 raised one false MICROSLEEP on LBW | design choice | time (0.2 s grid) |

### Summary

- 56 thresholds and constants are listed.
- **Sourced: 22.** A fetched source states the value or the bound it is compared with: #1-5, 8, 9, 11, 12, 16, 18, 19, 20, 21, 23, 24, 25, 26, 27, 37, 41 (duration only), 47.
- **Design choice: 32.** Includes #6, 7, 10, 13-15, 17, 22, 28-36, 38-40, 42-46, 48-53, 56.
- **Measured here: 2.** #54 and #55 come from the face-clipping benchmark (docs/CLIP_BENCH.md, host twin on stills). For #10, 28, 32, 35, 38 and 42 a source covers the rule but not the number.
- **Differ from a fetched source: 12.**
  - Stricter: #1 and #2 (vs ADDW), #7, #11, #12 (sideways/up), #21, #27 (SLEEP/UNRESPONSIVE at any speed), #38 (speed rule), #41 (MAR/duration vs the 0.5 / 0.67 s rule).
  - Looser: #23 (no device cue for a limited view), #24 (vs the ISO 0.5 s indicator), #44 (repeat suppression vs "immediately").
  - #37 is looser but log-only, and #29 departs from P80 by necessity; neither is counted.
- Every difference that warns earlier is allowed by the source, since ADDW and EN set maximum times. The looser ones are justified or listed as proposals below.
- **Not verified** (cited by the config, not read): Victor et al. 2005 (8 deg Percent Road Centre radius, calibration refinement), Stoller and Meyer 1994, GB/T 41797-2022 (Table 1 not readable; see References), Llaneras and Meyer, Dziuda et al. 2021, Wierwille 1994 (known here only through [DG98]), the 2023 Euro NCAP Safe Driving protocol (VATS 2 s reset), Johns, Schleicher, Caffier, Boyle, SAE J2396, ISO 15007:2020.

### References

- [EN] Euro NCAP, "Safe Driving - Driver Engagement Protocol", Version 1.2, July 2026 (implementation January 2026). https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf (fetched; a few glyphs restored where the PDF text dropped them).
- [SD202] Euro NCAP, "SD-202 Driver Monitoring Test Procedure", Version 1.2, July 2026. https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf (fetched). Also: "The tolerance for Long Distraction warning tests is [0.2]s"; vehicle speed "in the range of 20 to 80km/h".
- [ADDW] Commission Delegated Regulation (EU) 2023/2590 of 13 July 2023 (OJ 22.11.2023), Annex I. https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R2590 (fetched).
- [DDAW] Commission Delegated Regulation (EU) 2021/1341 of 23 April 2021. https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32021R1341 (fetched).
- [NHTSA] NHTSA, "Visual-Manual NHTSA Driver Distraction Guidelines for In-Vehicle Electronic Devices", 78 FR 24818, 26 April 2013. https://www.federalregister.gov/documents/full_text/html/2013/04/26/2013-09883.html (fetched). Acceptance criteria include a mean glance "less than or equal to 2.0 seconds" and total eyes-off-road "less than or equal to 12.0 seconds" per task. These criteria apply to in-vehicle device tasks, not to a monitor's warning threshold.
- [FR99] FHWA notice, Federal Register Vol. 64 No. 18, 28 January 1999, pp. 4488-4490 (FR Doc 99-2020). https://www.gpo.gov/fdsys/pkg/FR-1999-01-28/html/99-2020.htm (fetched).
- [ABE] T. Abe, "PERCLOS-based technologies for detecting drowsiness: current evidence and future directions", Sleep Advances 4(1):zpad006, 2023. https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/ (read through extracts; quotes near-verbatim).
- [SC16] T. Soukupova, J. Cech, "Real-Time Eye Blink Detection using Facial Landmarks", 21st Computer Vision Winter Workshop, February 2016. https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf (fetched).
- [ISO] ISO/DIS 15007-1 (draft text, 2012), as reproduced in the preview of ISO 15007-1:2014 (withdrawn). https://cdn.standards.iteh.ai/samples/56621/766a2b599ea74f09aa1cc56ff9c8fe92/ISO-15007-1-2014.pdf (fetched). Also, 3.9: fly-throughs "(< 120 ms) are not treated as fixations".
- [JIE] Z. Jie et al., "Analysis of yawning behaviour in spontaneous expressions of drowsy drivers", FG 2018 workshop. https://www.cl.cam.ac.uk/~mmam3/pub/FG2018-HBU-yawining.pdf (fetched).
- [PROV] R. Provine (text reproduced at baillement.com; original Provine 1986, Ethology 72:109-122, not fetched). https://baillement.com/dossier/provine.html (fetched).
- [KL06] S. G. Klauer, T. A. Dingus, V. L. Neale, J. D. Sudweeks, D. J. Ramsey, "The Impact of Driver Inattention on Near-Crash/Crash Risk: An Analysis Using the 100-Car Naturalistic Driving Study Data", NHTSA DOT HS 810 594, April 2006. https://rosap.ntl.bts.gov/view/dot/62931/dot_62931_DS1.pdf (read; the nhtsa.gov copy returned 403). Technical report documentation page, abstract: "However, glances totaling more than 2 seconds for any purpose increase near-crash/crash risk by at least two times that of normal, baseline driving." Executive summary (p. xi): "The analysis of eyeglance behavior indicates that total eyes-off-road durations of greater than 2 seconds significantly increased individual near-crash/crash risk whereas eyeglance durations less than 2 seconds did not significantly increase risk relative to normal, baseline driving."
- [DG98] FHWA Office of Motor Carriers, "PERCLOS: A Valid Psychophysiological Measure of Alertness As Assessed by Psychomotor Vigilance", Tech Brief, Publication No. FHWA-MCRT-98-006, October 1998 (study by D. F. Dinges and R. Grace: this is the "Dinges and Grace 1998" the config cites). https://rosap.ntl.bts.gov/view/dot/113/dot_113_DS1.pdf (read). Quotes: "PERCLOS is the percentage of eyelid closure over the pupil over time and reflects slow eyelid closures ("droops") rather than blinks." "A PERCLOS drowsiness metric was established in a 1994 driving simulator study as the proportion of time in a minute that the eyes are at least 80 percent closed. (Wierwille et al., 1994)" "P80, the proportion of time the eyes were closed at least 80 percent". "It appeared that all technologies had a better prediction of PVT lapses when sampling a longer (20-minute) rather than briefer (1-minute) period." The brief gives no alarm level: it does not support a 15 % limit.
- GB/T 41797-2022 (driver attention monitoring system, performance requirements and test methods): not verified. Second pass: a third-party preview PDF (compressed CJK text, not extractable here) and the codeofchina.com catalogue page (scope; clause 4.1 says the system shall monitor eye closure, abnormal head pose, phone calls, yawning and smoking). No yawn criterion, mouth ratio or duration could be read, so MAR 0.6 for 3 s stays unverified. The official full text (openstd.samr.gov.cn) was not reached.
- Could not be fetched: Wierwille and Ellsworth 1994 (DOT HS 808 247); its archive returned an HTML page instead of the document.

## Frame-rate dependence

The board will run at about 12-16 fps with dropped frames. The engine was tuned on recorded streams at about 15 fps
(gaze-deploy) and some adaptations assumed 5 fps. Most rules are already timed in seconds: glance and closure onsets are
placed half-way between the last frame before and the first frame of the event, timers compare clock differences, VATS
sums time intervals, the calibrator weights each sample by the time since the last one, and the aim watch and the
stand-down clock add frame intervals. The items below are the ones where the frame rate changed the behaviour at review time;
F2, F2a-c, F3, F4 and F5 are now fixed in both engines (see "Fixes made").

Effect at each rate, before the fixes (15 fps was the tuning rate; the reference-rate pins of the tests are now 12 fps, the
board's expected tracked rate, a design choice to be updated to the final measured rate). "Measured" values come from `tests/test_engine4_fps.py` and
a scratch probe on the same streams (not in the repository) (host, Python and C engines side by side, synthetic streams, no blinks); the other
values are computed from the code.

| # | Constant or logic | Python / C | 8 fps | 12 fps | 16 fps | 30 fps | Time-based form (proposal) |
|---|---|---|---|---|---|---|---|
| F1 | Gaze median of the last 3 frames (`guard.median_frames` 3, bounded by `median_window_s` 0.6 s) | `dms/guard.py:35-38`, `dms_engine.c:257` | spans 0.25 s; adds 125 ms latency | 0.167 s; 83 ms | 0.125 s; 63 ms | 0.067 s; 33 ms | Back-date the glance onset by the guard's delay (the decision layer receives the time of the raw gaze's state change), or median over max(3 frames, 0.2 s). Measured: LONG_GLANCE comes exactly one frame after the time rule at every rate (125 / 83 / 63 / 33 ms), because the median needs two off-road frames. Changes 15 fps timing by one frame, so not done. |
| F2 | Open-eye level sampler: one EAR sample when at least `drowsy.sample_dt_s` (0.2 s) has passed since the last sample | `dms/drowsy.py` `RunningQuantile.add`, `dms_drowsy.c` `q_add` | samples 0.25 s apart | 0.25 s | 0.25 s | 0.2 s | **Fixed**: samples are due on a 0.2 s grid (next due = last due + 0.2 s; restarted at the frame after a gap of a whole period), `drowsy.sample_grid`. Mean spacing 0.2 s at every rate. |
| F2a | Closure-alert arming: 150 samples (`ceil(arm_level_s / sample_dt_s)`) | `dms/drowsy.py` `armed`, `dms_drowsy.c` `armed` | 37.5 s of eye data (measured 37.25 s from the first frame) | 37.5 s (41.3 s measured with every 5th frame dropped) | 37.5 s | 30 s (measured 29.8 s) | **Fixed**: grid sampler, and arming needs samples spanning 30 s (`ceil(arm_level_s / sample_dt_s) + 1` = 151). Measured: first frame + 30 s, within one frame, at 8/12/16/30 fps and at 12 fps with drops. |
| F2b | Open level needs `drowsy.min_samples` 10 | `dms/drowsy.py`, `dms_drowsy.c` `q_value` | 2.5 s | 2.5 s | 2.5 s | 2.0 s | **Fixed** by the grid: 10 samples = first frame + 1.8 s at every rate (measured, within one frame). |
| F2c | 120 s level window holds | | 480 samples | 480 | 480 | 600 | **Fixed** by the grid: 600 (+-1) at every rate (measured). |
| F3 | Runtime lid level needs `runtime.lid_min_samples` 5 (sampled every `runtime.sample_dt_s` 0.2 s the same way; the same sampler fills the centre and head buffers) | `dms/runtime.py` `_feed`, `dms_runtime.c` | 1.25 s | 1.25 s | 1.25 s | 1.0 s | **Fixed**: the same grid (`runtime.sample_grid`); one sample per 0.2 s in the lid, gaze and head buffers at every rate (measured). The level itself is computed on the 1 s centre update, so it first exists at the first update after 0.8 s of samples. |
| F4 | Return to the road after a distraction warning: `alerts.return_min_s` 0.3 s timed from the first on-road frame (the engine's `onroad_since` and the alert machine's `on_since`) | `dms/alerts.py`, `dms/engine.py` step 8, `dms_alerts.c`, `dms_engine.c` | 4 on-road frames (0.375 s first to last) | 5 frames (0.333 s) | 6 frames (0.3125 s) | 10 frames (0.3 s) | **Fixed**: both start the return half-way between the last off-road and the first on-road frame (as `decision.tolerance_s`), never before the distraction began. Measured: the warning sound stops within one frame period of that instant + 0.3 s at every rate. |
| F5 | Critical clear: `adapter.critical_clear_s` 1 s summed as frame intervals, and the first good frame adds the interval before it | `dms/adapter.py`, `dms_adapter.c` | clears up to 125 ms early | 83 ms | 63 ms | 33 ms | **Fixed**: the first good frame adds half its interval (counted from half-way). Measured: SLEEP's critical clears within one frame period of the first open frame + 1 s. |
| F6 | Held gaze when the model ran on the previous frame only: `guard.gaze_hold_max_s` 0.25 s | `dms/engine.py:303,393`, `dms_engine.c:426,560` | held gaze is 0.125 s old; one lost camera frame makes it 0.25 s (at the limit) | 0.083 s; up to 2 lost frames | 0.063 s; up to 3 | 0.033 s; up to 6 | Proposed value change: 0.3 s, or 2 gaze-frame periods plus a margin, so one lost frame at 8 fps does not turn a frame head-only. |
| F7 | PERCLOS frame weight capped at `drowsy.max_frame_dt_s` 0.25 s | `dms/drowsy.py:115`, `dms_drowsy.c:145` | a gap of 2 lost frames (0.375 s) loses 0.125 s of usable time | no effect below 2 lost frames | no effect below 3 | no effect below 6 | Already time-based; the cap only matters with drops. No change. |
| F8 | Face-lost turn slope over `runtime.slope_win_s` 0.25 s (needs 2 samples, the previous within 0.5 s) | `dms/runtime.py:262-266` | 2-3 samples in the window | 3-4 | 4-5 | 7-8 | Time-based; the slope is noisier at 8 fps. Re-check the 10 deg / 5 deg face-lost rule on 12-16 fps data. |
| F9 | C buffers sized for at most 30 fps (`DMS_CAP_PERCLOS` 5404 = 180 s x 30 + 4, `DMS_CAP_VATS_IV` 908, `DMS_CAP_GUARD` 22, `DMS_CAP_MOTION` 68, `DMS_CAP_HEAD_HIST` 34) | `firmware/components/dms_engine/include/dms_engine_config.h:11-24` | fits | fits | fits | fits (at the bound) | No change for a 12-16 fps board. Behaviour above 30 fps was not tested here. |
| F10 | No-face moving rule (the aim watch's no_face part): `adapter.no_face_move_readings` 3 | `dms/adapter.py:104-110`, `dms_adapter.c:85-92` | counts phone speed readings, not camera frames | | | | Depends on the phone's speed rate, not the camera's. No change. |
| F11 | Clip band: worse after `aim.clip_worsen_frames` 3 frames | `dms/aim.py` `ClipBand.step`, `dms_alerts.c` `aim_clip_step` | 0.375 s | 0.25 s | 0.19 s | 0.1 s | The bench's 3 frames (about 0.2 s at 13.6 fps). The 120 s watch makes the difference negligible; the better move is timed (1 s). No change. |

Not frame-rate dependent (checked): the glance, closure and yawn onsets (half-way), the decision layer's blip tolerance
(`decision.tolerance_s`, half-way), VATS (sums intervals), the calibrator (samples weighted by elapsed time, capped at
`calibration.max_sample_s` 0.5 s; face time the same way; the head-motion gate measures speed over 0.2-0.5 s), the aim
watch (adds frame intervals), all gap and hold times in seconds (`drowsy.gap_reset_s` 0.5 s = 4 / 6 / 8 / 15 frames,
`gap_bridge_s` 1.0 s, `decision.gap_reset_s` 1.0 s, `runtime.face_lost_s` 2 s, `alerts.degraded_s` 2 s,
`status.camera_stall_s` 1 s).

Measured alert timing (`tests/test_engine4_fps.py`; time rule = first frame of the event + the limit; host, synthetic):

| Rate | LONG_GLANCE 2.5 s (speed unknown) | no-return UNRESPONSIVE (3 s after the warning) | MICROSLEEP 1.5 s, SLEEP 3.0 s, eyes-closed UNRESPONSIVE 6.0 s |
|---|---|---|---|
| 8 fps | +0.125 s (one frame, F1) | 0 | 0 |
| 12 fps | +0.083 s | 0 | 0 |
| 16 fps | +0.063 s | 0 | 0 |
| 30 fps | +0.033 s | 0 | 0 |
| 12 fps, every 5th frame dropped | +0.083 s | 0 | -0.083 s (the onset lies half-way across the lost frame) |

The speed tiers (2.5 s at 60 km/h, 3.5 s at 30 km/h) were checked the same way at 8 and 16 fps. Both engines agree on
every frame of every run. Alert timing stays within one frame period of the time rule (within the longest frame gap with
drops) at all four rates.

Fixes made (both engines, identical on every frame; `tests/test_engine4_fps.py`, host, synthetic): F2, F2a, F2b, F2c, F3,
F4 and F5, as in the table. Every fixed rule lands within one frame period of its stated time at 8, 12, 16 and 30 fps, and
within the longest frame gap at 12 fps with every fifth frame dropped. The rule "identical at the reference rate (15 fps)"
was dropped by product decision (the product leaves 15 fps); the tests that pinned 15 fps timing are pinned at 12 fps.
Replay check: on the LBW tune drives (15 Hz index) every event is unchanged; on the 100-Driver clips (7.5 Hz, 2-30 s
prefixes) the changes are listed in "Downward glances", before/after table.
Note: these LBW counts were measured with no-data rows on two of every three ticks of the 15 Hz index; the boards send data on every frame. The boards' figures at their real feed are in "The boards at their real feed (F4 + E1, flashed 2026-12-06)" below.

Left as they are:
- F1 (gaze median of 3 frames): the glance onset reaches the decision layer one frame late (125 ms at 8 fps, inside the
  SD-202 0.2 s tolerance). Removing it means dating the glance onset, the glance end and the VATS intervals from the raw
  gaze's state change, which is a rewrite of the decision layer's timing, not a local fix. Alerts stay within one frame
  period of the time rule (measured).
- F6 (held-gaze age 0.25 s): the fix is a value change (0.3 s), a product decision (proposal 8).
- F7 (PERCLOS frame weight cap): already time-based; acts only on gaps.
- F8 (face-lost turn slope): time-based; only its noise depends on the rate. Needs 12-16 fps data, not code.
- F9 (C buffers for at most 30 fps): a bound, not a timing.
- F10 (phone readings): depends on the phone's rate.
- Not in the list above and left: the centre update cadence (`runtime.update_dt_s` 1 s, next update 1 s after the last
  frame that updated) drifts by up to a frame per update with jitter; it moves only when the centre is recomputed.

## Downward glances (looking down, phone in the lap)

### What the engine does today

Rules that act on a downward pitch, in the units the engine compares:

| Rule | Value compared | Units | Where |
|---|---|---|---|
| Gaze right boundary | 10.67 deg right of the learned centre = 20 true deg (`decision.true_deg[1]`) x right gain 0.5333 (`decision.gain[1]`, chosen by a rule fixed before the numbers on the real-feed device-path replay of the E1 head: the most label glances of 3 s or more warned with no more pooled normal-driving false warnings than today's board; the E1 head reads right-side yaw at about 0.66 of label yaw, the old head about 0.75); left 13.84 deg (20 true deg x gain 0.692) | gaze-model output degrees, with the measured gain applied | `dms/decision.py` `gaze_bounds()`; C `dms_decision.c` |
| Gaze down boundary | 4.86 deg below the learned centre: 15 true deg (`decision.true_deg[3]`) x down gain 0.2667 = 4.0 is under the noise floor, so the floor sets it (down gain 0.2667 (`decision.gain[3]`, chosen on the G5 device-path replay of V9_R192: the most Look_Down clips within the LBW and Drive_Safe false-warning budget); floor 3 x 1.62 deg on-road noise = 4.86 deg | gaze-model output degrees, with the measured gain applied | `dms/decision.py` `gaze_bounds()`, config lines 102-117; C `dms_decision.c` |
| Head down boundary | 30 deg below the resting head direction (`decision.head_deg[3]`) | head-pose degrees (WE2 head rotation); no gain measured | config line 119 |
| Hysteresis | back on road inside 90 % of the boundary (gaze 12.46 left / 9.6 right / 5.56 up / 4.37 down model deg; 27 deg head) | | `decision.hyst_frac` |
| Look-down closure | eyes close (relative closure >= 0.45) while the last gaze read with open eyes (relative closure < 0.3, `drowsy.look_down_open_z`), at most 2 s old (`drowsy.look_down_max_age_s`), was more than 8.0 model deg below the centre (`drowsy.look_down_deg`, its own value: the zone's down boundary is 4.86): the closure counts as an off-road glance, zone "down" | model degrees | `dms/engine.py` step 2-3 |
| Head drop | the raw head pitch (camera frame, from the head rotation) falls 12 deg or more below the median of its 0.1 s samples from 2.5 s to 0.5 s before, while the eyes are open or in the first 0.4 s of a closure; the closure is a look-down closure. Section "Look-down or closure" | head-pose degrees, no calibration | `drowsy.head_drop_*`, `dms/drowsy.py` `HeadDrop` |
| Unreadable-eye downward fallback | a face frame with no readable eye and no closure episode open, while the last readable gaze, at most 2 s old, was more than 8.0 model deg below the centre (`drowsy.look_down_deg`), starts a run that counts as off-road, zone "down", until a readable gaze returns or the face is lost; a closure that begins inside the run is a look-down closure | model degrees | `drowsy.look_down_unreadable`, `dms/engine.py` step 2-3 |
| Closure after an off-road gaze | a closure that begins within 2 s of a readable off-road gaze keeps that gaze's deviation until the eyes reopen | | `decision.closure_holds_offroad`, `dms/engine.py:331-342` |
| Suspension of MICROSLEEP and SLEEP | the look-down closure or head drop above, or head pitched down more than 30 head deg at the episode's onset (`drowsy.head_down_onset_only`; `drowsy.head_down_deg` null = the head down boundary) | | `dms/engine.py`, `dms/drowsy.py` |
| Eyes-closed UNRESPONSIVE (6 s) | never suspended | | `drowsy.unresponsive_suspended` false |

When the gaze is invalid during a downward glance (host, synthetic, 12 fps; before = HEAD 84738e2 Python engine, after =
Python and C side by side, identical; `build_orch/scratch/thr-engine/probe_down.py` on `tests/engine4_synth.py`, not in the
repository; head pitch -15 head deg, gaze pitch -25 model deg where readable). The cases are also tests in
`tests/test_engine4_lookdown.py`.

| Case | Off-road share before / after | Events before | Events after |
|---|---|---|---|
| A. Gaze readable for 6 s | 0.97 / 0.97 | LONG_GLANCE (down) at 3.67 s | same |
| B. Readable for 1 s, then 5 s with the eyes open but unreadable (eye flags off) | 0.15 / 0.97 | MONITORING_LIMITED (logged) at 3.08 s; no warning | MONITORING_LIMITED at 3.08 s; **LONG_GLANCE (down) at 3.67 s** |
| C. Readable for 1 s, then 5 s with the lids closed (EAR closed) | 0.97 / 0.97 | LONG_GLANCE (down) at 3.67 s (look-down closure) | same |
| D. Eyes unreadable from the start, head -15 deg | 0.00 / 0.00 | MONITORING_LIMITED only | same |
| E. Eyes unreadable from the start, head -35 deg | 0.99 / 0.99 | LONG_GLANCE (down) at 3.58 s (head boundary) | same |
| F. Readable gaze -12 model deg (inside 13.62) | 0.00 / 0.00 | none | same |

Case B was the miss: a downward eye-only glance whose gaze turns invalid (lids over the iris, eye flags off) while the EAR
stays above the closure level was counted as on the road. It is now caught at the same time as cases A and C, at 8, 12, 16
and 30 fps, also with the lids lowered to a relative closure of 0.33 (`tests/test_engine4_lookdown.py`).

How a blink and a closure are told apart from the fallback. The fallback starts only on a frame where the EAR closure
detector has no closure episode open (relative closure below `drowsy.close_on` 0.45 since the last episode ended below
0.36). Every blink and every closure is a closure episode, so neither can start the run. A closure that began with no
readable downward gaze in the 2 s before belongs to the microsleep / sleep path (MICROSLEEP, SLEEP and the 6 s
UNRESPONSIVE run as before) and is never turned into "down". A closure that begins inside a fallback run, or within 2 s of a
readable downward gaze, is a look-down closure, as before: MICROSLEEP and SLEEP suspended, the 6 s eyes-closed UNRESPONSIVE
not, and the distraction path escalates (LONG_GLANCE, then UNRESPONSIVE no_return 3 s later). Reason (design choice): the
EAR detector is the engine's only lid measure, and the frames the fallback is for are the ones where it says "open" while
the iris tracker says "unreadable"; on a closed-lid frame the closure rules already decide. The run ends on the first frame
with a readable gaze, on-road or not (then the gaze itself decides), or when the face is lost. Measured: off-road ends on
the very frame the readable on-road gaze returns.

Before / after on every engine replay stream in the repository (`tools/engine_replay.py`, product configuration, speed
unknown; host, Python engine; `build_engine/replay/thr_before.json`, `thr_fallback_only.json`, `thr_rate_only.json`,
`thr_after.json`). These are all the recorded engine streams there are: the LBW tune drives and the 100-Driver tune units
in `build_engine/streams/`, the same ones the C parity and equivalence tests use. "Fallback only" turns off the two grid
samplers; "rate fixes only" turns off the fallback (both runs include the half-way F4 / F5 timing).

| Set | Measure | Before (84738e2) | Fallback only | Rate fixes only | After (both) |
|---|---|---|---|---|---|
| LBW tune, 47 drives, 4.39 calibrated h (15 Hz) | distraction warnings; without a real glance | 54; 1 (0.23/h) | 54; 1 | 54; 1 | 54; 1 |
| | MICROSLEEP + SLEEP; advisories; UNRESPONSIVE no_return | 0; 0; 5 | 0; 0; 5 | 0; 0; 5 | 0; 0; 5 |
| | drives whose event counts changed | | 0 of 47 | 0 of 47 | 0 of 47 |
| 100-Driver Drive_Safe held-out, 169 clips, 0.230 h (7.5 Hz) | warnings | 17.4/h | 17.4/h (no clip changed) | 17.4/h | 17.4/h |
| | MICROSLEEP + SLEEP | 0 | 0 | 1 clip, 4.4/h | 1 clip, 4.4/h |
| 100-Driver Look_Down clips | warning share | 0.655 | 0.661 | 0.661 | 0.667 |
| 100-Driver Sleep clips (166) | closure recall; no alert | 0.000; 0.898 | 0.000; 0.892 | 0.006; 0.898 | 0.006; 0.898 |
| 100-Driver, all classes | clips with more / fewer warnings | | 3 / 0 | 18 / 19 | 20 / 19 |

Note: the LBW counts in this table were measured with no-data rows on two of every three ticks of the 15 Hz index; the
boards send data on every frame, so they are understated. The boards' figures follow.

### Look-down or closure

Problem: a driver looking down (phone, console, lap) has lowered lids, and with the camera above eye level the EAR falls
to the closure level. The only cues were calibrated (gaze below the down boundary, head 30 deg below the resting pose), so
before calibration, at a known speed of 0, and whenever the gaze model read the eyes as on-road, a look down of 1.5 s
became a MICROSLEEP. The rule now has a cue that needs no calibration, and the calibrated gaze cue ignores gaze read
through closing lids.

The rule (`dms/drowsy.py` `HeadDrop` and `DrowsyMonitor.step`, `dms_drowsy.c` `hd_step` / `dr_step`, the same in both;
`tests/test_engine4_headdrop.py`):

| Part | Value | Key | Source |
|---|---|---|---|
| Head pitch | asin(R[1][2]) of the head rotation, degrees, + = up, against the camera axis; every face frame | `dms/frame.py` `head_pitch_cam` | the FRAME's head rotation (the device sends no calibrated head pitch) |
| History | samples on a 0.1 s grid, kept 2.5 s (29-sample ring) | `head_drop_sample_s` 0.1, `head_drop_hist_s` 2.5 | design choice |
| Reference | median of the samples from 2.5 s to 0.5 s before, at least 5 | `head_drop_lag_s` 0.5, `head_drop_min_samples` 5 | design choice (the lag keeps the drop itself out of the reference) |
| Run starts | head pitch 12 deg or more below the reference, while no closure is open or the open one is at most 0.4 s old | `head_drop_deg` 12.0, `head_drop_young_s` 0.4 | measured (below) |
| Run ends | head back within 6 deg of the reference; 10 s after it started; 2.5 s without a head pitch; recalibration, quarter-turn or re-learning of the open level | `head_drop_exit_deg` 6.0, `head_drop_max_s` 10.0 | design choice; 3 / 9 deg and 5 s measured (below) |
| Effect | a closure that begins inside a run, or whose run starts in its first 0.4 s, is a look-down closure: MICROSLEEP and SLEEP suspended for its whole length, its frames out of PERCLOS (except the first 0.4 s when the run came after the lids), zone "down" for distraction; the 6 s eyes-closed UNRESPONSIVE is not suspended | | contract (suspension); design choice (6 s cap) |
| Nod guard | a closure that ends after its first 0.4 s without being a look-down closure clears the history, so a nod during it is never the reference of the next closure; a head that drops later than 0.4 s into a closure changes nothing | | design choice |
| Open-eye gaze | the calibrated gaze cue keeps the last readable gaze only from frames whose relative closure is under 0.3 against the open level so far | `look_down_open_z` 0.3 | measured (below) |
| Head down boundary (calibrated) | 30 deg below the resting pose at onset, onset only | `head_down_deg` null (= `decision.head_deg[3]`), `head_down_onset_only` true | design choice; lower values measured (below) |

Method. Host device-path replay of the boards' configuration (F4 front end with E1 gaze, FMEAN lids, closure 0.45 /
0.36, product configuration otherwise), Python engine, `tools/engine_lookdown_eval.py`, results in
`build_engine/replay/lookdown/`. The 100-Driver test clips (7.5 Hz) are held to the boards' 13.6 fps (73.5 ms tick) and
each is played after 110 s of the same driver's held-out Drive_Safe clips looped, so the open level is armed and the
centre calibrated. "Closure alert" = MICROSLEEP, SLEEP or eyes-closed UNRESPONSIVE. The official armed Sleep test and
the normal-driving check are the scorers of "The boards at their real feed". Before = the same build with
`head_drop_deg` null and `look_down_open_z` null (the engine as it was).

Why these cues. Per closure episode on the armed 13.6 fps streams (alerted episodes: Sleep 113, Look_Down 63,
Text 138): the head drop at onset (0.4 s window) has median 1.7 deg in Sleep and 26.9 deg in Look_Down. At 12 deg it
marks 2 of 113 Sleep episodes, 57 of 63 Look_Down and 75 of 138 Text. Cues measured and left out:

| Cue | Sleep episodes marked | Look_Down marked | Reason left out |
|---|---|---|---|
| Gaze drop against its own last 2 s (15 / 20 model deg) | 10 / 0 of 113 | - / 33 of 63 | the gaze reads about 8 model deg low through closing lids (Sleep median 8.3, 90th percentile 14.8), so a relative gaze cue marks real closures |
| EAR fall speed (lids at closure within 0.3 s) | 81 of 113 | 50 of 63 | no separation |
| Per-eye agreement (both eyes at closure) | Sleep asymmetry median 0.84, awake about 0.85 | | no separation; requiring both eyes lost Sleep episodes |
| Mouth open (MAR) | | | separates yawns, but real sleep drops the jaw |
| Minimum 1.0 s at closure before an episode counts | 110 of 113 kept | | removes only 10 of 70 awake episodes; not applied |

Choice of values (official armed Sleep test recall %, day / night; awake closure alerts per clip-hour; 100-Driver
clips with a closure alert / with MICROSLEEP or SLEEP):

| Setting | Sleep recall | Awake /h | Look_Down (165) | Text_Left (144) | Text_Right (175) |
|---|---|---|---|---|---|
| Before | 61.4 (80.7 / 39.7) | 91.2 | 63 / 45 | 52 / 51 | 64 / 61 |
| Head drop 8 deg only | 61.4 | 89.6 | 32 / 1 | 29 / 17 | 30 / 13 |
| Head drop 10 deg only | 61.4 | 91.2 | 32 / 2 | 33 / 23 | 30 / 14 |
| Head drop 12 deg only | 61.4 | 91.2 | 32 / 1 | 35 / 26 | 32 / 17 |
| Head drop 15 deg only | 61.4 | 91.2 | 32 / 2 | 37 / 29 | 36 / 21 |
| Head drop 12, young window 0.2 / 0.6 s | 61.4 | | 33 / 3; - | 36 / 27; 34 / 23 | 38 / 24; 31 / 15 |
| Calibrated head boundary 20 / 15 deg alone | 61.4 | | 41 / 14; 36 / 8 | 46 / 43; 42 / 35 | 55 / 48; 49 / 39 |
| Head boundary not onset-only | 61.4 | | 51 / 32 | | |
| Gaze cue at 6 model deg | 59.6 (78.4 / 38.5) | 85.0 | | | |
| Gaze cue off | 66.9 (85.2 / 46.2) | | 89 / 73 | 65 / 65 | 80 / 80 |
| Open-eye gaze 0.3 alone | 63.9 (84.1 / 41.0) | | | | |
| Open-eye gaze 0.2 alone | 64.5 (84.1 / 42.3) | | | | |
| **Head drop 12 + open-eye gaze 0.3 (product)** | **63.9 (84.1 / 41.0)** | **92.7** | **33 / 2** | **38 / 29** | **33 / 19** |
| Head drop 12 + open-eye gaze 0.2 | 64.5 (84.1 / 42.3) | 91.4 | 34 / 3 | 42 / 33 | 32 / 18 |
| Head drop 12 + gaze cue off | 66.3 (85.2 / 44.9) | 92.2 | 35 / 4 | 42 / 33 | 35 / 21 |
| Head drop 12 + calibrated head 15 deg | | | | 34 / 25 | 31 / 16 |
| Product with exit 3 deg | 63.3 (83.0 / 41.0) | 92.7 | 33 / 2 | 34 / 25 | 31 / 17 |
| Product with exit 9 deg | 63.9 (84.1 / 41.0) | 92.7 | 33 / 3 | 42 / 33 | 38 / 24 |
| Product with run cap 5 s | 63.9 (84.1 / 41.0) | 92.7 | 35 / 4 | 39 / 30 | 36 / 22 |

12 deg is the smallest drop that loses no Sleep clip on the class replay (10 deg loses 1, 8 deg 2). The 0.4 s young
window is the brief's value; 0.2 and 0.6 s were measured and change a few Text clips either way. The open-eye level
0.3 sits under the episode-off level 0.36; 0.2, or the gaze cue off, gain 0.6 or 2.4 points of Sleep recall but give
back 1-2 Look_Down and 4-9 Text clips. The calibrated look-down angle, the 30 deg head boundary and its onset-only rule
stay: lowering the angle costs Sleep recall, a 15 deg head boundary on top of the head drop spares only 2 more Text clips
(20 deg none), and dropping onset-only alone keeps 32 Look_Down clips with MICROSLEEP or SLEEP (a nod during a real
closure must not suspend it). The 6 deg exit sits between 3 deg (fewer Text alerts, but one Sleep clip lost: the run
outlives the glance and suspends a closure that follows) and 9 deg (the run ends while the head is still down: 4-5 more
Text clips each side). The 10 s cap against 5 s keeps 1-3 more clips per look-down class quiet; Sleep is the same. The
open-level quantile (0.7) is an operating point: 0.6 cuts awake alerts to 83.5 per
clip-hour and Sleep recall to 60.8 %; 0.8 gives 63.9 % and 102.0 per clip-hour. It stays.

Before and after, all classes (closure-alert clips / MICROSLEEP-or-SLEEP clips; PERCLOS = FATIGUE_DROWSY advisories):

| Set | Before | After |
|---|---|---|
| Official armed Sleep test, 166 clips: recall (day / night) | 61.4 % (80.7 / 39.7) | 63.9 % (84.1 / 41.0) |
| Official: closure alerts on awake drivers (693 clips, 1.294 h) | 91.2 per clip-hour | 92.7 per clip-hour |
| Normal driving: LBW 4.39 h, Drive_Safe held-out 0.230 h and prefix 0.258 h | 0 | 0 |
| Sleep (166) | 103 / 102; recall 62.0 % | 105 / 103; recall 63.3 % |
| Look_Down (165) | 63 / 45 | 33 / 2 |
| Text_Left (144) | 52 / 51 | 38 / 29 |
| Text_Right (175) | 64 / 61 | 33 / 19 |
| Operate_Radio | 18 / 17 | 9 / 6 |
| Operate_GPS | 8 / 8 | 9 / 7 |
| Make_Up | 6 / 5 | 3 / 2 |
| Look_Up, Yawning, Talk_Left, Talk_Right | 8 / 8, 28 / 28, 11 / 11, 12 / 12 | same |
| Awake classes, closure alerts per clip-hour | 93.0 | 92.2 |
| PERCLOS advisories: Look_Down, Text, Sleep, awake (Talk, Yawning, Drive_Safe) | 7, 21, 23, 12 | 0, 7, 23, 13 |

The same clips at a known speed of 0 (the centre never learned, so only the head-drop cue can tell a look-down),
before / after: Sleep 111 / 111 -> 110 / 108 (recall 66.9 -> 66.3 %), Look_Down 116 / 116 -> 36 / 5, Text_Left
65 / 65 -> 42 / 33, Text_Right 81 / 81 -> 35 / 21, Operate_Radio 36 / 36 -> 11 / 8, Operate_GPS 12 / 12 -> 9 / 7; awake
94.6 -> 92.2 per clip-hour.

The 33 Look_Down clips that still alert are mostly the 6 s eyes-closed UNRESPONSIVE, kept on purpose. Closure alerts on
awake drivers are about the same: most of them come from yawns, talk and Look_Up, where the head does not drop.

Synthetic stress (the camera above eye level, SYNTHETIC): in the 793 armed clips of the look-down classes (Look_Down,
Text_Left, Text_Right, Operate_Radio, Operate_GPS) the EAR is lowered so the relative closure is at least 0.55 on every
face frame, with head and gaze untouched. Profiles: step (from the clip's first frame), ramp (over the first 0.5 s), late
(from 1.0 s in, the head already down), dark (step, with the gaze unreadable on the lowered frames). Clips with MICROSLEEP
or SLEEP of 793; Sleep clips (unchanged) with MICROSLEEP or SLEEP (any closure alert) of 166:

| Condition | Step before / after | Ramp | Late | Dark | Sleep before / after |
|---|---|---|---|---|---|
| 13.6 fps, calibrated | 676 / 256 | 481 / 210 | 435 / 193 | 676 / 256 | 102 (103) / 103 (105) |
| 8 fps, calibrated | 668 / 268 | 489 / 218 | 428 / 196 | 668 / 268 | 103 (104) / 105 (107) |
| 13.6 fps, known speed 0 (never calibrated) | 746 / 260 | 737 / 233 | 726 / 230 | 746 / 260 | 111 (111) / 108 (110) |
| 13.6 fps, speed unknown, never calibrated | 670 / 252 | 477 / 206 | 430 / 189 | 670 / 252 | 102 (103) / 103 (105) |

UNRESPONSIVE (6 s) is the same before and after (423 step clips at 13.6 fps). PERCLOS advisories on the step profile
fall from 177 to 64 clips; clips with a distraction warning rise from 351 to 521, because a look-down closure is a "down"
glance. The clips still alerting are look-downs made with the eyes and less than 12 deg of head drop. At speed 0 the head drop costs 3 Sleep clips (111 to 108, 1.8
points): with no calibrated cues there, the head-drop cue alone decides, and a few drivers drop the head with the lids.

Not verified: no real person was measured; the datasets' cameras sit below or at eye level, so a camera above eye level
is covered only by the synthetic stress; 13.6 fps is 7.5 Hz content held; the armed streams are spliced; a nod within
0.4 s of the lids suspends that closure; a real closure that begins while a run is on (the head held down, up to 10 s
after the drop) is suspended for its whole length and caught only by the 6 s UNRESPONSIVE.

### The boards at their real feed (F4 + E1, flashed 2026-12-06)

The boards run the F4 front end (192 px face mesh + E64m eye model) with the E1 gaze (unit mean of the V9_R192 ridge
head and the bins_gate eye head) at 13.6 fps with a face, eye openness FMEAN (the mean of the mesh and merged EARs),
closure 0.45 / 0.36, boundaries left / right / up / down 20.76 / 16.0 / 12.36 / 8.0 model degrees, `look_down_deg` null
(the look-down cue follows the down boundary). Host device-path, Python engine, product configuration, speed unknown.

| Measure | F4 + E1 | Source |
|---|---|---|
| Sealed LBW (28 drives, 10 drivers, 2.48 h; 73.5 ms tick, hold short): label glances warned >= 2 / 3 / 3.5 / 5 s | 17 of 58 / 10 of 22 / 6 of 7 / 0 of 0 | REPORTS M7.27, PROTOCOL 17.7 |
| Sealed LBW: warnings with no real glance | 2 = 0.81 per hour (95 % 0.10-2.91) | same |
| Sealed LBW: closure alerts | 0 | same |
| Sleep clips with a closure alert, engine armed on the driver's own normal driving first (164 clips, tune) | 62.2 %; day 81.6 %, night 40.3 % | armed Sleep test, FMEAN 0.45 |
| Closure alerts on awake drivers, engine armed (685 clips) | 92.4 per clip-hour | same |
| Closure alerts on normal driving (4.87 h, tune) | 0 | same; M7.29 |

Reading. These figures are a report on the shipped configuration; none of them chose it. The night sleep catch is
lower than C's (40.3 % against 59.7 %): the eye model's lid points read a closing eye less deeply at night. Yawns are
not detected with the 192 px mesh.

### The previous production configuration (C) at its real feed

What production C did (256 front end, the shipped gaze pair, about 5 fps; engine at 256 front end, the shipped gaze pair, about 5 fps; engine at
left / right / up / down 20.76 / 20.76 / 12.36 / 13.62 model degrees), replayed full channel at the board's own frame
period (196 ms tick, the newest real frame held at most 250 ms on LBW and 167 ms on 100-Driver; longer gaps are gaps).
Host device-path: the host twin of the production image (`git archive e960939`, DPV_FAST_CROP=1), Python engine,
product configuration, speed unknown; tune data only (G5, commits 0cdd424, 24e73c7, 34fe3bf; `tools/models/gaze/
results/rt3/g5_feedrule.json`, `g5_sleeparm.json`).

| Measure | Production C |
|---|---|
| Distraction warnings with no real glance, normal driving (LBW 4.38 h + 100-Driver Drive_Safe 0.49 h = 4.87 h) | 18 (LBW 1, Drive_Safe 17) = 3.69 per hour (95 % 2.19-5.84) |
| Label glances (gaze 20 deg or more off the drive's centre) warned, by length >= 2 / 3 / 3.5 / 5 s (LBW) | 20 of 98 / 16 of 36 / 13 of 22 / 6 of 6 |
| LBW distraction warnings (LONG_GLANCE + VATS) | 50 (36 + 14) |
| 100-Driver Look_Down clips warned | 66 of 165 |
| 100-Driver Look_Left / Look_Right clips warned | 101 / 80 |
| 100-Driver Text_Left + Text_Right clips warned | 72 of 319 |
| Closure alerts on normal driving (4.87 h) | 1 (a 1.6 s squint on LBW drive 15) |
| Sleep clips with a closure alert, engine armed on the driver's own normal driving first (164 clips) | 73.8 % (95 % 66.6-79.9); day 86.2 %, night 59.7 % |
| Closure alerts on awake drivers, engine armed (Talk, Yawning, Drive_Safe clips; 685 clips, 1.28 h) | 168 alerts in 76 clips (131.6 per clip-hour) |
| Median time from the first closed frame to the closure alert | 1.57 s |


Reading. Normal driving gets no new warning from the fallback: no LBW drive and no Drive_Safe clip changed. The fallback
adds a warning in 3 acted clips: a Look_Down clip (0 to 2), a Text_Left clip (1 to 2) and a Sleep clip (0 to 1; the driver
acting sleep looks down and the eyes go unreadable without an EAR closure, so the clip now gets a distraction warning
instead of no alert; its closure alerts were not armed). The rate fixes move warnings both ways in acted 100-Driver clips
(the runtime samples the centre, head and lid buffers on the 0.2 s grid instead of every 0.267 s at 7.5 Hz, with 2-11 s
prefixes, so young head and lid levels differ): 18 clips gain a warning and 19 lose one; no Drive_Safe clip changes. They
also arm the closure alerts at 30 s of eye data instead of 40 s at 7.5 Hz, which exposes one false closure alert in a
presumed-awake Drive_Safe clip (P077 Cam3 Night, 18.7 s prefix; 4.4/h on 0.230 h against the 0.1/h budget) and one more
Sleep clip caught. That alert comes from the arming time the rule states (30 s), not from the fallback; the same clip would
have alerted 10 s later under the old rounding.

### Measured response of the gaze model to downward pitch

Label pitch is taken relative to each subject's mean, as the engine measures deviation from a learned centre. Gain = mean
predicted relative pitch / mean label relative pitch in the bin. Source: `tools/models/gaze/results/a3/pitch_check.json`
(`down_bins`), cross-validated predictions. **Host float, preliminary.** Three candidates: "shipped" (the current model),
"V6" (ridge V6), "v1" (hybrid v1). The final model is not chosen yet.

| Set | Bin (relative label) | Frames / subjects | Mean label, rel. | Predicted rel.: shipped / V6 / v1 | Gain: shipped / V6 / v1 | Valid share (host float) |
|---|---|---|---|---|---|---|
| Gaze4HRI | below -30 | 7,254 / 35 | -34.4 | -17.8 / -21.7 / -27.7 | 0.52 / 0.63 / 0.81 | 0.950 |
| Gaze4HRI | -30..-20 | 6,125 / 34 | -27.5 | -15.3 / -18.9 / -22.0 | 0.56 / 0.69 / 0.80 | 0.980 |
| Gaze4HRI | -20..-10 | 32,396 / 44 | -11.8 | -6.8 / -9.4 / -9.8 | 0.58 / 0.80 / 0.83 | 0.956 |
| Gaze4HRI | -10..0 | | -4.2 | -2.3 / -4.2 / -4.3 | 0.55 / 1.00 / 1.02 | 0.976 |
| MPIIFaceGaze | -30..-20 | 56 / 7 | -22.1 | -13.2 / -15.0 / -14.7 | 0.60 / 0.68 / 0.67 | 1.00 |
| MPIIFaceGaze | -20..-10 | 2,164 / 10 | -12.8 | -6.8 / -8.3 / -9.2 | 0.53 / 0.65 / 0.72 | |
| MPIIFaceGaze | -10..0 | | -4.6 | -2.0 / -2.7 / -3.2 | 0.43 / 0.59 / 0.70 | |
| MobilePoG | -30..-20 | 588 / 9 | -22.4 | -7.0 / -11.2 / -11.3 | 0.31 / 0.50 / 0.50 | |
| MobilePoG | -20..-10 | | -13.4 | -4.3 / -7.0 / -7.7 | 0.32 / 0.52 / 0.57 | |
| RGBDGaze | -30..-20 | 247 / 10 | -22.7 | -16.4 / -18.3 / -19.0 | 0.72 / 0.81 / 0.84 | |
| RGBDGaze | -20..-10 | | -13.1 | -6.8 / -9.2 / -9.2 | 0.52 / 0.70 / 0.70 | |

MPIIFaceGaze has no frames below -30. Only Gaze4HRI has steep downward glances (absolute label -64.6 deg in the lowest bin).
Other host-float slopes (prediction on label, all frames; from the orchestrator): MPII 0.65, SJTU 0.81, Columbia 0.62,
MobilePoG 0.62, Gaze4HRI 0.86, RGBDGaze 0.71. LBW: a 6.9 deg downward label shift moves the prediction 0.7-1.1 deg, but LBW
labels span only about +-6 deg, so LBW neither confirms nor refutes the pitch reading.

Caveats. "Valid" in host float only means the float face and landmark path produced a row; it has no eyelid or iris flag,
so it does not show eyelid occlusion. Every candidate reads the depth of a downward glance short but always gets its
direction right: relative response about 0.5-0.8 on deep glances (shipped about 0.5, v1 about 0.8 on Gaze4HRI).

Device-path figures (to fill from the final model's device-path run, `pitch_check.py --preds`, same bins):

| Set | Bin | Gain (final model, device path) | Valid share incl. eye flags (device path) |
|---|---|---|---|
| Gaze4HRI | below -30 | | |
| Gaze4HRI | -30..-20 | | |
| Gaze4HRI | -20..-10 | | |
| Gaze4HRI | -10..0 | | |
| MPIIFaceGaze | -30..-20 / -20..-10 / -10..0 | | |
| MobilePoG | -30..-20 / -20..-10 | | |
| RGBDGaze | -30..-20 / -20..-10 | | |

What today's 13.62 model deg means for each candidate (host float, preliminary; Gaze4HRI -30..-20 gain): the rule trips at
13.62 / gain true degrees: shipped 24 deg, V6 20 deg, v1 17 deg, against the 30 deg the rule is written for. So with any
candidate today's down boundary is stricter than designed (the 0.454 gain is lower than every measured deep-glance gain
except MobilePoG's).

### Proposed (product decision; no value changed)

1. State the down boundary in true degrees and derive the model value from the final model's measured gain on the device
   path: down boundary (model) = 30 deg x g_down, with g_down the gain in the Gaze4HRI -30..-20 bin (the set and depth
   closest to a lap or console glance). Host float, preliminary: shipped 0.56 -> 16.8 model deg, V6 0.69 -> 20.7, v1
   0.80 -> 24.0 (today 13.62). The noise floor (3 x on-road SD) stays. Source for 30 deg: design choice (T, gaze-deploy
   refit); no published standard gives a downward angle for "eyes off road" (see the source table: Euro NCAP and the ADDW
   regulation define distraction by glance region and time, not by an angle).
2. The gain differs across sets (MobilePoG 0.31-0.57, RGBDGaze up to 0.84), so a single gain will over- or under-read some
   drivers by 20-40 %. On a face whose real gain is g_face, a boundary set with g_down trips at 30 x g_down / g_face true
   degrees: for v1 (0.80) on a MobilePoG-like face (0.50) that is 48 deg. Check the spread on the device path before
   setting the value.
3. Invalid gaze during a downward glance (fallback): applied (#53, above).
4. Head down boundary: 30 head deg is a design choice inherited from gaze-deploy. A phone-in-lap glance is often made with
   the head partly down and the eyes doing the rest. Measure the head-pitch response on the downward sets (same bins, head
   rotation from the device path) and set the head boundary so head-only frames catch a lap glance; until then keep 30 deg.

## Smaller zone and the glance curve (the owner's rules, 2026-12-12)

The zone is 20 / 20 / 15 / 15 true degrees, the single-glance limit follows the deviation (#1-#3), VATS counts only far,
downward and head-off frames (#9), the no-return escalation comes 2-3 s after the warning by the glance's distance (#16)
and its critical steps every 1.5 s (#57). Replay, host device-path (F4 FRAME fields, FMEAN lids, E1 gaze V9_R192 with the
shipped gate, 73.5 ms hold-short), Python engine, tune data only (LBW tune 4.393 h, Drive_Safe held-out and swapped
prefixes 0.488 h, 100-Driver distraction clips); before = the 30 deg zone with the speed tiers (2.5 s at 50 km/h or more
and without a speed, 3.5 s at 20-50 km/h) and the 3 s no-return. `tools/engine_phase_eval.py`; results
`build_orch/scratch/engine/eval/{baseline,baseline30,after}.json` (not in the repository).

| Speed unknown (60 km/h gives the same counts) | before | after |
|---|---|---|
| LONG_GLANCE, pooled normal driving (audible) | 118 = 24.2/h (110) | 275 = 56.3/h (226) |
| VATS (audible) | 33 (11) | 40 (3) |
| UNRESPONSIVE no_return | 15 | 62 |
| LBW warnings with no real glance (label deviation under 20 deg in [t-2, t+1]) | 2 = 0.46/h | 17 = 3.87/h |
| Closure alerts | 0 | 0 |
| LBW label glances warned, >= 2 / 3 / 3.5 / 5 s | 61/98, 33/36, 21/22, 6/6 | 71/98, 35/36, 21/22, 6/6 |
| Look_Down / Look_Left / Look_Right clips warned (of 165 / 166 / 167) | 134 / 126 / 115 | 151 / 132 / 131 |
| Text_Left / Text_Right (of 144 / 175) | 70 / 79 | 97 / 121 |
| Median latency from the first off-road frame, Look_Down / Left / Right | 2.57 / 2.57 / 2.57 s | 1.54 / 1.84 / 1.76 s |

At 30 km/h: LONG_GLANCE 58 -> 142, no_return 12 -> 32, Look_Down / Left / Right warned 109 / 110 / 103 -> 134 / 124 / 117.

Where the added LONG_GLANCE fall (zone; deviation in true degrees = model deviation / gain, median over the glance, an
estimate): right 20-30 deg 3 -> 41, right 30-45 deg 35 -> 71, left 0-30 deg 2 -> 30, down 20-45 deg 2 -> 30, up 2 -> 7;
right 45-60 deg 35 -> 44 and right 60 deg or more 22 -> 20 barely move. Most of the rise is glances between the new and
the old zone edge, which now warn after 3.1-3.5 s, and 30-45 deg glances: their limit rose from 2.5 s to 2.6-3.1 s, but
(likely, not checked glance by glance) their timer now starts when the gaze crosses 20 deg rather than 30 deg, and the
return must come back inside 20 deg (18 with hysteresis) to end them.

## Symmetric gain, fused down channel, face-lost rules and low-camera compensation (2026-12-13)

Changes against the section above: yaw gain 0.69 on both sides (#13), gaze down boundary 30 true deg (8.0 model deg) with
the fused down channel (#59), head zone up 20 deg (#14), the ray test and the far-head rule (#22), the away latch (#60), a
lost face ending the head-only stretch (#61) and the low-camera closure compensation (#62). Same replay and labels as above
(host device-path, Python engine, tune data only); "before" is the 30 deg zone with the speed tiers (commit 9f2d02d), "phase
1" the section above (1df177a), "now" this configuration (d2e4cb7). Results `build_orch/scratch/engine/eval/{base_ch,
p1_ch,p2}.json` and `var/*.out.json` (not in the repository). Speed unknown; 60 km/h gives the same counts.

| | before | phase 1 | now |
|---|---|---|---|
| LONG_GLANCE, pooled normal driving 4.88 h | 118 = 24.2/h | 275 = 56.3/h | 180 = 36.9/h |
| VATS / UNRESPONSIVE no_return | 33 / 15 | 40 / 62 | 15 / 31 |
| Audible warnings | 24.8/h | 46.9/h | 32.8/h |
| Warnings with no real glance (LBW unsupported + every Drive_Safe warning) | 25 (2 + 23) | 66 (17 + 49) | 44 (9 + 35) |
| Closure alerts on normal driving | 0 | 0 | 0 |
| LBW label glances >= 20 deg warned, >= 2 / 3 / 3.5 s | 61/98, 33/36, 21/22 | 71/98, 35/36, 21/22 | 61/98, 35/36, 21/22 |
| Look_Down / Left / Right warned (of 165 / 166 / 167) | 134 / 126 / 115 | 151 / 132 / 131 | 156 / 130 / 135 |
| Text_Left / Right (of 144 / 175) | 70 / 79 | 97 / 121 | 100 / 113 |
| Median latency from the first off-road frame, Look_Down / Left / Right | 2.57 / 2.57 / 2.57 s | 1.54 / 1.84 / 1.76 s | 1.54 / 1.84 / 1.84 s |

At 30 km/h: LONG_GLANCE 58 / 142 / 89, no_return 12 / 32 / 12, LBW label glances >= 20 deg warned at >= 2 s 34 / 54 / 36.
The symmetric gain makes a right glance read 23 % smaller in true degrees than with the old right gain (0.5333), so right
glances get longer limits: that is most of the fall from phase 1 (with the old gains on the phase-2 rules: 48.5/h, no
real glance 50, no_return 56) and of the lower LBW recall at >= 2 s.

Where the warnings with no real glance are now (zone at the event; true degrees = median model deviation / gain over the
glance, an estimate; channel = the one holding most off-road frames of the glance): 37 of 44 gaze, 2 fused down, 2 face
lost, 1 head; by deviation 4 under 20, 15 at 20-30, 17 at 30-45, 4 at 45-60, 1 beyond; 35 of them on the Drive_Safe clips,
which are counted unsupported whatever they show. No_return: 28 of 31 gaze, 2 face lost, 1 fused.

The drowsiness replays (`tools/engine_lookdown_eval.py` classes, official, normal and stress, names eng4base / eng4p1 /
eng4p2) give the same closure figures in all three: Sleep clips with a closure alert 106 of 166 (day 84.1 %, night 41.0 %),
awake clips 120 closure alerts in 1.29 h, normal driving 0. The low-camera factor is below 1 on 11 of 47 LBW drives (lowest
0.915) and 33 of 169 100-Driver units (lowest 0.789) but changes no closure alert on these sets. Distraction warnings on the
Sleep clips rise 51 / 89 / 105 (closed eyes with a level head read about 18-24 deg on the fused down channel), on Talk_Left
and Talk_Right 57 + 74 / 126 + 146 / 88 + 103.

Smallest change towards the old count of warnings with no real glance, keeping the 20 / 20 / 15 zone (measured, not
applied):

| Variant (only these keys changed) | LONG_GLANCE/h | no_return | no real glance | LBW >= 20 deg warned at >= 2 s | Look_Left / Right warned | latency L / R |
|---|---|---|---|---|---|---|
| now | 36.9 | 31 | 44 | 61 | 130 / 135 | 1.84 / 1.84 s |
| `hyst_frac` 0 | 32.2 | 26 | 38 | 61 | 130 / 134 | 1.84 / 1.84 s |
| `curve_lr_far_s` 3.0 | 30.5 | 24 | 38 | 48 | 127 / 130 | 2.65 / 2.57 s |
| `hyst_frac` 0 + `curve_lr_far_s` 3.0 | 25.2 | 18 | 31 | 47 | 127 / 128 | 2.65 / 2.57 s |
| `curve_lr_near_s` 4.0 | 31.5 | 28 | 42 | 57 | 130 / 134 | |
| `curve_lr_near_deg` 30 | 33.0 | 28 | 43 | 57 | 130 / 134 | |
| `tolerance_s` 0.5 | 43.0 | 32 | 49 | 65 | 130 / 136 | |
| every limit 3.5 s (no curve) | 21.5 | 14 | 24 | 37 | 113 / 110 | 3.53 / 3.53 s |

The 10 % hysteresis is the only lever that removes warnings with no real glance without losing any recall; the curve's
far end buys the rest only by giving back the curve's earlier warnings.

Applied (the coordinator's decision, 2026-12-13): `hyst_frac` 0, `down_lid_zcap` 0.40 (0.40 and 0.425 give the same counts as
`hyst_frac` 0 alone: the cap moves no warning on these sets), and the no-return restart on a new long glance during VATS (#63).
Final configuration, speed unknown: LONG_GLANCE 32.2/h, VATS 13, no_return 27 (26 without the restart), audible warnings
28.7/h, no real glance 38 (7 + 31); Look_Down / Left / Right warned 156 / 130 / 134, Text_Left / Right 96 / 111; median latency
from the first off-road frame 1.54 / 1.84 / 1.84 s; LBW label glances >= 20 deg warned 61/98, 35/36, 21/22. At 30 km/h:
LONG_GLANCE 15.6/h, no_return 11, no real glance 21. Sleep clips: closure alerts unchanged (106 of 166), distraction warnings
on them 105 -> 90; Talk_Left / Right 80 / 91. Results `build_orch/scratch/engine/eval/p3.json`, lookdown names eng4p3.

## Proposed changes (product decisions; nothing here is applied)

1. **Down boundary in model units from the measured gain** (#12, #13). Set the down boundary to 30 true deg x the final
   model's device-path gain in the Gaze4HRI -30..-20 bin, instead of 13.62 model deg (gain 0.454). Reason: with every
   candidate, today's value trips at 17-24 true deg, not 30 (host float, preliminary). Source for 30 deg: [ADDW] 3.3.1.3.
2. **Fallback for invalid gaze on a downward glance.** Applied (#53; "Downward glances").
3. **Device cue for a limited view** (#23). Give an audible or visual cue within 10 s when the view stays head-only or the
   face is not visible while moving, and repeat it (EN: permanently or every 10 minutes). Today MONITORING_LIMITED is logged
   only, and STATUS 3 shows only when the app is open. Source: [EN] 1.1.1.2 "Inform if not functional".
4. **Repeat suppression** (#44). A LONG_GLANCE within 15 s of the last sounded one is silent. Euro NCAP tests run distraction
   events back to back, each "preceded by a four second on-road gaze" ([EN] 1.2.1), and want the warning "immediately"
   ([EN] 1.4.1). Proposal: lift the suppression once the driver has been back on the road for at least 4 s, or shorten
   `adapter.realert_min_s`.
5. **PERCLOS limit** (#38). 15 % of 60 s is applied to a measure that is not P80, and no published alarm level was verified
   in this run. Validate it on drowsy data against KSS (EN: "KSS level >7 at the latest"; DDAW: KSS 8) before it can
   sound beyond a chime. Dinges and Grace 1998 [DG98] was read: it defines P80 per minute and gives no alarm level. The
   papers cited for 15 % (Llaneras and Meyer, Dziuda et al. 2021) are still unread.
6. **Yawn rule** (#41). Verify GB/T 41797-2022 Table 1 (MAR 0.6 for 3 s); a second attempt reached only its scope and clause 4.1. The rule found in print is 0.5 for about
   0.67 s ([JIE] quoting Wang et al.). Yawns are log-only and only lower the PERCLOS limit, so this is low priority.
7. **Frame-rate fixes.** F2, F4 and F5 applied ("Frame-rate dependence"). F1 is left: date the glance onset from the raw
   gaze change, which removes the guard's one-frame delay (125 ms at 8 fps, inside the SD-202 0.2 s tolerance); this rewrites
   the decision layer's timing.
8. **Held-gaze age** (F6). Raise `guard.gaze_hold_max_s` from 0.25 s to 0.3 s. At 8 fps, with the gaze model on every
   second frame, one lost camera frame then no longer makes a frame head-only.
9. **Head zone** (#14). Measure head pitch on downward glances and set the head-down boundary from data. Keep 30 deg until
   then.
