# DashPal 4.0 engine: rule thresholds, their sources, and frame-rate dependence

This document lists every rule threshold and timing constant of the driver-monitoring engine. For each one it gives the
published source (or "design choice" and the reason), says whether the value agrees with that source, and says whether
the value depends on the frame rate. The values live in `dms/config_default.json` (the Python reference engine `dms/`).
The C engine `firmware/components/dms_engine/` reads the same numbers through the generated
`src/dms_engine_config.c`. The two engines are kept frame-for-frame identical.

No value was changed by this review. Value changes are product decisions, so they are listed under "Proposed changes".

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

Sources were fetched on 2026-12-05. The quotes are verbatim from the fetched text, except where marked "snippet" (search
result text only, document not read). The reference list follows the table.

## Threshold table

| # | Threshold | Value | Location (Python / C) | Source: quote | Verdict | Frame rate |
|---|---|---|---|---|---|---|
| 1 | Single long glance, speed known >= 50 km/h | 3.0 s | J:131 / C:100; `dms/decision.py:152-157`, `dms_decision.c:65` | [EN] 1.2.1: "a single long duration driver gaze away from the forward road between 3 and 4 seconds". [ADDW] 3.3.2.1: "(a) vehicle's speed at 50 km/h or above; (b) the gaze of the driver in the Area 3 last for a maximum time of 3,5 seconds in the nominal situation" | agrees with EN (low end of its range); stricter than ADDW by 0.5 s (ADDW sets a maximum, so this is allowed) | time; +1 frame from F1 |
| 2 | Single long glance, 20-50 km/h | 4.0 s | J:132 / C:101 | [EN] 1.2.1 (3-4 s; the protocol has no speed bands). [ADDW] 3.3.2.2: "(a) vehicle's speed at 20 km/h or above; (b) the gaze of the driver in the Area 3 last for a maximum time of 6 seconds in the nominal situation" | agrees with EN (top of the range); stricter than ADDW by 2 s | time; F1 |
| 3 | Single long glance, speed unknown (no phone) | 3.5 s | J:133 / C:102 | [EN] 1.2.1 (3-4 s); [ADDW] 3.3.2.1 (3.5 s nominal at >= 50 km/h) | agrees. Justified for a camera-only device: with no speed it uses the ADDW high-speed nominal | time; F1 |
| 4 | Speed tier boundary | 50 km/h | J:134 / C:103 | [ADDW] 3.3.2.1 "vehicle's speed at 50 km/h or above" | agrees | - |
| 5 | Distraction warnings enabled (speed gate on) | 20 km/h | J:146 / C:115 | [EN] 1: "For the distraction, microsleep, sleep and unresponsive driver states, the vehicle shall warn and/or intervene at forward speed of at least 20 km/h". [ADDW] 3.1.1: "The ADDW system shall be automatically activated above the speed of 20 km/h" | agrees | - |
| 6 | Speed gate off | below 15 km/h for 2 s | J:147-148 / C:116-117 | design choice: hysteresis so the gate does not chatter around 20 km/h. Consistent with [ADDW] 3.3.2.3: "This length of time is measured regardless of the speed of the vehicle, as long as the ADDW system is activated" | design choice (stricter: stays on down to 15 km/h) | time |
| 7 | Speed unknown keeps every gate open | - | `dms/decision.py` `_update_gate`, `dms/adapter.py` | design choice: a camera-only unit without a phone has no speed, and silence would leave the driver unmonitored | stricter than EN/ADDW (also warns below 20 km/h and when stopped) | - |
| 8 | Blip tolerance: an on-road blip shorter than this does not end a glance | 0.3 s | J:137 / C:106; `dms/decision.py:265-268`, `dms_decision.c:295` | [ADDW] 3.3.2.4: "with a minimum time tolerance of 50 milliseconds (eye saccades)". [ISO] 3.8: "Normal blinks: <= 300 ms (mean duration 257 ms ...)" | agrees (above the ADDW minimum; covers a normal blink) | time (half-way onset) |
| 9 | VATS | 10 s off-road within 30 s | J:139-140 / C:108-109; `dms_decision.c:319` | [EN] 1.2.2: "a driver who glances away from the forward road view for a cumulative 10 seconds within a 30 second time period" | agrees | time (sums intervals) |
| 10 | VATS clears | total below 10 s and 2 s back on the road | J:142 / C:111 | [EN] 1.2.2 ends the event "when the driver's attention returns to the forward road view for a period long enough for the driver to fully interpret the road situation" (no number). The 2023 protocol's 2 s reset cited in the config was not fetched in this run | design choice (2 s fills EN's unnumbered "long enough") | time |
| 11 | Mirror glances count toward VATS and the single glance | yes | J:141 | [ADDW] 3.3.1.3: "by default, any area considered in Area 2 [windscreen and windows, plus 10 deg] is excluded from Area 3". [EN] lists mirrors among the "Driving task" gaze locations | stricter than ADDW. Justified for a camera-only unit: it does not know where the windows are | - |
| 12 | Attentive zone (gaze), true degrees each way from the learned centre | 30 deg (model: 20.76 left/right, 12.36 up, 13.62 down after gain) | J:102-117 / C:89; `dms/decision.py:117` | [ADDW] 3.3.1.3: "Area 3 is designated by any area below a plane, 30 deg downward from the driver's ocular reference point". Area 1 starts at "+55 deg (to the right) and ... -55 deg (to the left)". EN gives no angle | downward agrees with ADDW. Sideways and upward stricter (ADDW counts nothing within +-55 deg, or on the glazing, as Area 3). See "Downward glances" for the gain | - |
| 13 | Gaze-model gain and noise floor | gain 0.692 / 0.692 / 0.412 / 0.454; floor 3 x 2.326 / 1.62 deg | J:108-118 | measured (gaze-deploy, float model); no published source applies | design choice / measured; host-float gains on downward sets differ (see "Downward glances") | - |
| 14 | Head zone | 30 deg each way | J:119 / C:93 | design choice (gaze-deploy refit). No standard rules on head angle; ADDW speaks only of "the gaze of the driver" | design choice | - |
| 15 | Zone hysteresis | 10 % | J:125 / C:94 | design choice (gaze-deploy) | design choice | - |
| 16 | No return after a distraction warning -> UNRESPONSIVE | 3 s | J:198 / C:164; `dms/alerts.py:79`, `dms_alerts.c:65` | [EN] 1.3.5: "A driver may be classified as unresponsive when their gaze does not return to the forward road view within 3 seconds after a distraction warning being issued" | agrees | time |
| 17 | A return must last | 0.3 s | J:199 / C:165; `dms/alerts.py:72-74`, `dms/engine.py:420-426` | design choice: a blink's head-only frame must not count as a return. EN gives no minimum | design choice | F4 |
| 18 | Glance logged (GLANCE, log only) | >= 2.0 s | J:149 / C:118 | [NHTSA] V: "Long (greater than 2.0 seconds) glances by the driver away from the forward road scene are correlated with increased crash/near-crash risk" | agrees | time |
| 19 | Calibration: provisional centre | 30 s of face time | J:20 / C:12 | [ADDW] 3.1.1: "A cumulative period of up to 1 minute of driving at speeds >= 20 km/h is permitted for the system to begin measuring the driver state and to calibrate itself". [EN] 1: "a total of 1 minute of driving at forward speed of at least 10 km/h is allowed" | agrees (inside the 1 min allowance) | time (samples weighted by elapsed time) |
| 20 | Calibration learns only at | 20 km/h on, off below 15 km/h for 2 s | J:54-56 / C:46-48 | [ADDW] 3.1.1 (calibration at >= 20 km/h); off rule as #6 | agrees; off rule design choice | time |
| 21 | Face lost -> FACE_LOST (tier 2, when moving) | 2 s | J:28 / C:20 | design choice (gaze-deploy). [EN] 1.1.1.2 asks that the driver be "notified with visual and/or auditory cues within ten seconds of the occlusion being present" when the system is not functional | stricter than EN (2 s < 10 s) | time |
| 22 | Face-lost turn rule (face lost after a turn counts as off-road) | turn >= 10 deg, rise 5 deg in 1 s, up to 5 s | J:35-37 / C:27-29 | design choice / tuned (gaze-deploy runs/m2_v2) | design choice | F8 |
| 23 | Head-only view -> MONITORING_LIMITED | 2 s; logged, never sounds; STATUS 3 to the app | J:201 / C:167 | [EN] 1.1.1.2: "Inform if not functional" = "the driver is notified with visual and/or auditory cues within ten seconds of the occlusion being present ... For as long as the system is non-functional, a visual information shall be displayed either permanently or every [10] minutes" | looser than EN when no phone app is open (the device itself gives no cue); see proposals | time |
| 24 | MICROSLEEP | 1.5 s closure | J:162 / C:131; `dms_drowsy.c:79` | [EN] 1.3.3: "a short duration eye closure (1-2 seconds)". [SD202]: "dTmicrosleep ... shall be between 1 and 2s". [ISO] 3.8: "Eye-lid closures: >= 500 ms (indicating microsleeps)" | agrees with EN; looser than the ISO 0.5 s indicator. Justified: EN is the rating anchor, and closures of 0.5-1.5 s are common in alert driving with an EAR detector | time |
| 25 | SLEEP | 3.0 s closure | J:163 / C:132 | [EN] 1.3.4: "A driver is deemed asleep when displaying a continued eye closure >= 3 seconds". [SD202]: "dTsleep ... is fixed to 3s" | agrees | time |
| 26 | UNRESPONSIVE (eyes closed) | 6.0 s closure, never suspended | J:164,178 / C:133,144 | [EN] 1.3.5: "or when the eyes have been closed for >= 6 seconds" | agrees | time |
| 27 | Closure alerts' speed rule | MICROSLEEP needs the speed gate; SLEEP and UNRESPONSIVE sound at any speed | `dms/adapter.py` | [EN] 1 (warn at >= 20 km/h) | agrees for MICROSLEEP; stricter for SLEEP and UNRESPONSIVE | - |
| 28 | No open-eyed return after MICROSLEEP/SLEEP -> UNRESPONSIVE | 3 s | J:210 / C:176 | design choice anchored on [EN] 1.3.5, which states 3 s after a distraction warning; here it is applied after a closure alert | design choice (extension of EN) | time |
| 29 | Closure episode on / off (relative closure 1 - EAR/open level) | 0.45 / 0.36 | J:158-159 / C:127-128 | tuned (gaze-deploy runs/m2_drowsy). Published "closed" is P80: [FR99] "the percent of time eyelids are closed 80% or more"; [ABE] "the eye is defined as being closed when the eyelid is less than 20% open" (near-verbatim). [SC16]: "EAR thresholding (threshold set to 0.2)" (absolute) | design choice; differs from P80 (calls an eye closed at 45 % closure, not 80 %). Justified: MediaPipe eye landmarks never fully meet, so 80 % cannot be read from EAR | time |
| 30 | Eye readable for the view ladder: EAR at least half the open level | 0.5 | J:46 / C:38 | none found (P80 uses 20 % open; [SC16] uses an absolute 0.2) | design choice | F3 (level needs 5 samples) |
| 31 | Open level: quantile, window, minimum samples | 0.7 quantile of 120 s, >= 10 samples | J:154-157 / C:123-126 | tuned (gaze-deploy) | design choice | F2, F2b |
| 32 | Closure alerts armed after | 30 s of EAR samples (150 samples) | J:181 / C:147; `dms/drowsy.py:130,134`, `dms_drowsy.c:72` | design choice (architect, after track T4 measured 26.1 false microsleep/sleep per hour). Inside the [EN] 1 allowance of 1 minute before measuring | design choice (within EN) | F2a: 37.5 s at 8-16 fps |
| 33 | Open level re-learned after | 10 s without a face, or a forced recalibration | J:182-183 / C:148-149 | design choice (same as the calibrator's gap check) | design choice | time |
| 34 | Gap without eye data ends a closure / bridged | 0.5 s / 1.0 s | J:160-161 / C:129-130 | design choice (gaze-deploy; bridge for low frame rates) | design choice | time |
| 35 | Look-down suspension of MICROSLEEP/SLEEP | last readable gaze below the down boundary at most 2 s before; head down > 30 deg at onset | J:173-180 / C:139-146 | Stoller and Meyer 1994 (lids drop in downgaze) is cited by the architecture note; not fetched in this run. Snippet only, source unidentified: "The palpebral aperture generally becomes smaller associated with a downward shift in gaze angle" | design choice (physiology not verified here) | time |
| 36 | Non-frontal suspension | head yaw > 45 deg | J:177 / C:143 | design choice, measured on 100-Driver tune streams | design choice | - |
| 37 | Blink = closure episode shorter than | 1.5 s (blink rate, log only) | `dms/drowsy.py` `_end_episode` | [ISO] 3.8: "Normal blinks: <= 300 ms ... Long closed durations: 300 ms - 500 ms Eye-lid closures: >= 500 ms (indicating microsleeps)" | looser (counts closures of up to 1.5 s as blinks); not used for alerts | time |
| 38 | PERCLOS advisory (FATIGUE_DROWSY, chime) | relative closure >= 0.45 for >= 15 % of 60 s | J:186-188, J:170 / C:152-154, C:136 | Definition: [FR99] "PERCLOS is defined as the percent of time eyelids are closed 80% or more". No published alarm level was found in this run (the config cites Llaneras and Meyer, VTTI, and Dziuda et al. 2021: not fetched). Drowsiness level: [EN] 1.3.2 "KSS level >7 at the latest ... functional from 50 km/h"; [DDAW] 3.3.1 warns at KSS 8 (may at 7), active above 70 km/h | design choice (the measure is not P80; 15 % is unsourced here). Speed rule stricter (20 km/h vs EN 50 / DDAW 70) | time (F7 with drops) |
| 39 | PERCLOS needs usable data | 50 % of the window | J:171 / C:137 | design choice | design choice | time |
| 40 | PERCLOS limit with yawns | 12 % with 3 yawns in 15 min | J:189-191 / C:155-157 | design choice | design choice | time |
| 41 | Yawn (YAWN, log only) | mouth ratio > 0.6 for >= 3 s, max 15 s, gap 0.5 s | J:192-195 / C:158-161; `dms/advisory.py:68` | The config cites GB/T 41797-2022 Table 1 (not fetched). Found: [JIE] "detected yawning if the ratio is above 0.5 in more than 20 frames in videos with a frame rate of 30 frames per second" (0.67 s); durations: [JIE] "mean duration of each yawn being approximately 6.28 seconds", [PROV] "The mean yawn duration was 5.9 +- 1.9 s (SD)" | stricter than the 0.5 / 0.67 s rule found (fewer detections); 3 s is about half the mean yawn, so typical yawns pass. MAR 0.6 / 3 s unverified | time (half-way) |
| 42 | Critical alert escalation | level steps every 2 s, 4 levels; clears after 1 s of open eyes on the road | J:207-209 / C:173-175 | design choice (DashPal 3.6). [EN] 1.4.2: "Microsleep and sleep warnings shall be distinct from and deliver a higher perceived level of urgency than the distraction and impairment warnings" | agrees qualitatively; values design choice | F5 (clear) |
| 43 | Distraction warning length | until 0.3 s back on the road, a stop, or 10 s | J:212 / C:178 | design choice (DashPal 3.6). [EN] 1.4.1: "a visual and (haptic and/or audible) warning shall be issued immediately after the driver is classified as distracted" | design choice | F4 |
| 44 | Repeat suppression | LONG_GLANCE within 15 s of the last sounded one, VATS within 30 s: logged silent; advisories once per 10 min | J:213-215 / C:179-181 | design choice (DashPal 3.6, against nuisance). [EN] 1.4.1 (warning "immediately") | looser than EN for back-to-back events (see proposals) | time |
| 45 | Critical stand-down | face gone 30 s with no known speed >= 10 km/h | J:211 / C:177 | design choice (DashPal 3.6) | design choice | time |
| 46 | Stopped / moving for the no-face sound | < 10 km/h for 3 s = stopped; >= 10 km/h held 3 s with 3 readings, or 6 s; unknown 3 s; restart 5 s | J:219-225 / C:185-191 | design choice (DashPal 3.6) | design choice | F10 (phone readings) |
| 47 | Alert gate (adapter) | 20 km/h on, below 15 km/h for 2 s off | J:216-218 / C:182-184 | as #5 and #6 | agrees / design choice | time |
| 48 | Monitoring restored | 2 s of tracking | J:226 / C:192 | design choice (DashPal 3.6) | design choice | time |
| 49 | Aim watch | bad score < 0.50, good >= 0.60, head within 15 deg, 120 s each way, observes at >= 20 km/h | J:246-251 / C:212-217 | design choice (DashPal 3.6, docs/AIM_LIMITS.md; set for the old 66 deg lens) | design choice | time |
| 50 | Camera stall | 1 s without a valid FRAME | J:254 / C:220 | design choice (architecture section 6) | design choice | time |
| 51 | Gaze outlier guard | median of the last 3 frames within 0.6 s | J:15-16 / C:7-8; `dms/guard.py:35-38`, `dms_engine.c:257` | design choice (gaze-deploy; counted frames for low rates) | design choice | F1 |
| 52 | Gaze reuse on frames without the gaze model | held gaze at most 0.25 s old | J:17 / C:9; `dms/engine.py:303,393`, `dms_engine.c:426,560` | design choice (architecture 3.5) | design choice | F6 |

### Summary

- 52 thresholds and constants are listed.
- **Sourced: 22.** A fetched source states the value or the bound it is compared with: #1-5, 8, 9, 11, 12, 16, 18, 19, 20, 21, 23, 24, 25, 26, 27, 37, 41 (duration only), 47.
- **Design choice: 30.** Includes #6, 7, 10, 13-15, 17, 22, 28-36, 38-40, 42-46, 48-52. For #10, 28, 32, 35, 38 and 42 a source covers the rule but not the number.
- **Differ from a fetched source: 12.**
  - Stricter: #1 and #2 (vs ADDW), #7, #11, #12 (sideways/up), #21, #27 (SLEEP/UNRESPONSIVE at any speed), #38 (speed rule), #41 (MAR/duration vs the 0.5 / 0.67 s rule).
  - Looser: #23 (no device cue for a limited view), #24 (vs the ISO 0.5 s indicator), #44 (repeat suppression vs "immediately").
  - #37 is looser but log-only, and #29 departs from P80 by necessity; neither is counted.
- Every difference that warns earlier is allowed by the source, since ADDW and EN set maximum times. The looser ones are justified or listed as proposals below.
- **Not verified in this run** (cited by the config, not fetched): Victor et al. 2005 (8 deg Percent Road Centre radius, calibration refinement), Klauer et al. 2006, Stoller and Meyer 1994, GB/T 41797-2022, Llaneras and Meyer, Dziuda et al. 2021, Dinges and Grace 1998, Wierwille 1994, the 2023 Euro NCAP Safe Driving protocol (VATS 2 s reset), Johns, Schleicher, Caffier, Boyle, SAE J2396, ISO 15007:2020.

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
- Could not be fetched: the Dinges and Grace 1998 FHWA tech brief (FHWA-MCRT-98-006) and Wierwille and Ellsworth 1994 (DOT HS 808 247); their archives returned HTML pages instead of the documents.

## Frame-rate dependence

The board will run at about 12-16 fps with dropped frames. The engine was tuned on recorded streams at about 15 fps
(gaze-deploy) and some adaptations assumed 5 fps. Most rules are already timed in seconds: glance and closure onsets are
placed half-way between the last frame before and the first frame of the event, timers compare clock differences, VATS
sums time intervals, the calibrator weights each sample by the time since the last one, and the aim watch and the
stand-down clock add frame intervals. The items below are the ones where the frame rate still changes the behaviour.

Effect at each rate (15 fps = the tuning rate). "Measured" values come from `tests/test_engine4_fps.py` and
a scratch probe on the same streams (not in the repository) (host, Python and C engines side by side, synthetic streams, no blinks); the other
values are computed from the code.

| # | Constant or logic | Python / C | 8 fps | 12 fps | 16 fps | 30 fps | Time-based form (proposal) |
|---|---|---|---|---|---|---|---|
| F1 | Gaze median of the last 3 frames (`guard.median_frames` 3, bounded by `median_window_s` 0.6 s) | `dms/guard.py:35-38`, `dms_engine.c:257` | spans 0.25 s; adds 125 ms latency | 0.167 s; 83 ms | 0.125 s; 63 ms | 0.067 s; 33 ms | Back-date the glance onset by the guard's delay (the decision layer receives the time of the raw gaze's state change), or median over max(3 frames, 0.2 s). Measured: LONG_GLANCE comes exactly one frame after the time rule at every rate (125 / 83 / 63 / 33 ms), because the median needs two off-road frames. Changes 15 fps timing by one frame, so not done. |
| F2 | Open-eye level sampler: one EAR sample when at least `drowsy.sample_dt_s` (0.2 s) has passed since the last sample | `dms/drowsy.py:85`, `dms_drowsy.c:21` | samples 0.25 s apart | 0.25 s | 0.25 s | 0.2 s | Sample on a 0.2 s grid (next due = last due + 0.2 s, re-synchronised after a gap), so the mean spacing is 0.2 s at any rate. |
| F2a | Closure-alert arming: 150 samples (`ceil(arm_level_s / sample_dt_s)`) | `dms/drowsy.py:130,134`, `dms_drowsy.c:72` | 37.5 s of eye data (measured 37.25 s from the first frame) | 37.5 s (41.3 s measured with every 5th frame dropped) | 37.5 s | 30 s (measured 29.8 s) | Arm on summed usable sample time (each sample weighted by the time since the previous one, capped as in the calibrator), or fix F2. |
| F2b | Open level needs `drowsy.min_samples` 10 | `dms/drowsy.py:99`, `dms_drowsy.c:63` | 2.5 s | 2.5 s | 2.5 s | 2.0 s | Follows from F2. |
| F2c | 120 s level window holds | | 480 samples | 480 | 480 | 600 | Follows from F2 (quantile resolution only). |
| F3 | Runtime lid level needs `runtime.lid_min_samples` 5 (sampled every `runtime.sample_dt_s` 0.2 s the same way) | `dms/runtime.py:140,173`, `dms_runtime.c:112,153` | 1.25 s | 1.25 s | 1.25 s | 1.0 s | Grid sampler as in F2. Start-up only; negligible. |
| F4 | Return to the road after a distraction warning: `alerts.return_min_s` 0.3 s timed from the first on-road frame (the engine's `onroad_since` and the alert machine's `on_since`) | `dms/alerts.py:72-74`, `dms/engine.py:420-426`, `dms_alerts.c:60`, `dms_engine.c:597` | 4 on-road frames (0.375 s first to last) | 5 frames (0.333 s) | 6 frames (0.3125 s) | 10 frames (0.3 s) | Start the return half-way between the last off-road and the first on-road frame, as the decision layer already does for `decision.tolerance_s` (`dms/decision.py:265`). A real look back of 0.3 s is accepted at 30 fps but needs up to one extra frame at 8 fps. Changes 15 fps by half a frame, so not done. |
| F5 | Critical clear: `adapter.critical_clear_s` 1 s summed as frame intervals, and the first good frame adds the interval before it | `dms/adapter.py:216-218` | clears up to 125 ms early | 83 ms | 63 ms | 33 ms | Count from half-way, as F4. |
| F6 | Held gaze when the model ran on the previous frame only: `guard.gaze_hold_max_s` 0.25 s | `dms/engine.py:303,393`, `dms_engine.c:426,560` | held gaze is 0.125 s old; one lost camera frame makes it 0.25 s (at the limit) | 0.083 s; up to 2 lost frames | 0.063 s; up to 3 | 0.033 s; up to 6 | Proposed value change: 0.3 s, or 2 gaze-frame periods plus a margin, so one lost frame at 8 fps does not turn a frame head-only. |
| F7 | PERCLOS frame weight capped at `drowsy.max_frame_dt_s` 0.25 s | `dms/drowsy.py:115`, `dms_drowsy.c:145` | a gap of 2 lost frames (0.375 s) loses 0.125 s of usable time | no effect below 2 lost frames | no effect below 3 | no effect below 6 | Already time-based; the cap only matters with drops. No change. |
| F8 | Face-lost turn slope over `runtime.slope_win_s` 0.25 s (needs 2 samples, the previous within 0.5 s) | `dms/runtime.py:262-266` | 2-3 samples in the window | 3-4 | 4-5 | 7-8 | Time-based; the slope is noisier at 8 fps. Re-check the 10 deg / 5 deg face-lost rule on 12-16 fps data. |
| F9 | C buffers sized for at most 30 fps (`DMS_CAP_PERCLOS` 5404 = 180 s x 30 + 4, `DMS_CAP_VATS_IV` 908, `DMS_CAP_GUARD` 22, `DMS_CAP_MOTION` 68, `DMS_CAP_HEAD_HIST` 34) | `firmware/components/dms_engine/include/dms_engine_config.h:11-24` | fits | fits | fits | fits (at the bound) | No change for a 12-16 fps board. Behaviour above 30 fps was not tested here. |
| F10 | No-face moving rule: `adapter.no_face_move_readings` 3 | `dms/adapter.py:106-110`, `dms_adapter.c:88-93` | counts phone speed readings, not camera frames | | | | Depends on the phone's speed rate, not the camera's. No change. |

Not frame-rate dependent (checked): the glance, closure and yawn onsets (half-way), the decision layer's blip tolerance
(`decision.tolerance_s`, half-way), VATS (sums intervals), the calibrator (samples weighted by elapsed time, capped at
`calibration.max_sample_s` 0.5 s; face time the same way; the head-motion gate measures speed over 0.2-0.5 s), the aim
watch (adds frame intervals), all gap and hold times in seconds (`drowsy.gap_reset_s` 0.5 s = 4 / 6 / 8 / 15 frames,
`gap_bridge_s` 1.0 s, `decision.gap_reset_s` 1.0 s, `runtime.face_lost_s` 2 s, `alerts.degraded_s` 2 s,
`status.camera_stall_s` 1 s).

Measured alert timing (`tests/test_engine4_fps.py`; time rule = first frame of the event + the limit; host, synthetic):

| Rate | LONG_GLANCE 3.5 s (speed unknown) | no-return UNRESPONSIVE (3 s after the warning) | MICROSLEEP 1.5 s, SLEEP 3.0 s, eyes-closed UNRESPONSIVE 6.0 s |
|---|---|---|---|
| 8 fps | +0.125 s (one frame, F1) | 0 | 0 |
| 12 fps | +0.083 s | 0 | 0 |
| 16 fps | +0.063 s | 0 | 0 |
| 30 fps | +0.033 s | 0 | 0 |
| 12 fps, every 5th frame dropped | +0.083 s | 0 | -0.083 s (the onset lies half-way across the lost frame) |

The speed tiers (3.0 s at 60 km/h, 4.0 s at 30 km/h) were checked the same way at 8 and 16 fps. Both engines agree on
every frame of every run. Alert timing stays within one frame period of the time rule (within the longest frame gap with
drops) at all four rates.

Fixes made: none. Every frame-rate fix above (F1, F2, F4, F5) also moves the 15 fps behaviour, either by a fraction of a
frame on recorded (jittered) streams or by one frame at exactly 15 fps, so none is a pure frame-rate fix under the rule
"identical at the reference rate". They are listed under "Proposed changes".

## Downward glances (looking down, phone in the lap)

### What the engine does today

Rules that act on a downward pitch, in the units the engine compares:

| Rule | Value compared | Units | Where |
|---|---|---|---|
| Gaze down boundary | 13.62 deg below the learned centre = 30 true deg (`decision.true_deg[3]`) x pitch-down gain 0.454 (`decision.gain[3]`); floor 3 x 1.62 deg on-road noise = 4.86 deg | gaze-model output degrees, with the measured gain applied | `dms/decision.py` `gaze_bounds()`, config lines 102-117; C `dms_decision.c` |
| Head down boundary | 30 deg below the resting head direction (`decision.head_deg[3]`) | head-pose degrees (WE2 head rotation); no gain measured | config line 119 |
| Hysteresis | back on road inside 90 % of the boundary (12.26 model deg gaze, 27 deg head) | | `decision.hyst_frac` |
| Look-down closure | eyes close (relative closure >= 0.45) while the last readable gaze, at most 2 s old (`drowsy.look_down_max_age_s`), was below -13.62 model deg: the closure counts as an off-road glance, zone "down" | model degrees | `dms/engine.py:322-339` |
| Closure after an off-road gaze | a closure that begins within 2 s of a readable off-road gaze keeps that gaze's deviation until the eyes reopen | | `decision.closure_holds_offroad`, `dms/engine.py:331-342` |
| Suspension of MICROSLEEP and SLEEP | the look-down closure above, or head pitched down more than 30 head deg at the episode's onset (`drowsy.head_down_onset_only`) | | `dms/engine.py:324`, `dms/drowsy.py` |
| Eyes-closed UNRESPONSIVE (6 s) | never suspended | | `drowsy.unresponsive_suspended` false |

When the gaze is invalid during a downward glance (host, synthetic, 12 fps, Python and C side by side, identical;
a scratch probe built on `tests/engine4_synth.py` (not in the repository); head pitch -15 head deg, gaze pitch -25 model deg where readable):

| Case | Off-road share of the glance | Events |
|---|---|---|
| A. Gaze readable for 6 s | 0.97 | LONG_GLANCE (down) at 3.67 s |
| B. Readable for 1 s, then 5 s with the eyes open but unreadable (eye flags off) | 0.15 | MONITORING_LIMITED (head_only, logged only) at 3.1 s; no warning |
| C. Readable for 1 s, then 5 s with the lids closed (EAR closed) | 0.97 | LONG_GLANCE (down) at 3.67 s (look-down closure) |
| D. Eyes unreadable from the start, head -15 deg | 0.00 | MONITORING_LIMITED only |
| E. Eyes unreadable from the start, head -35 deg | 0.98 | LONG_GLANCE (down) at 3.58 s (head boundary) |
| F. Readable gaze -12 model deg (inside 13.62) | 0.00 | none |

So today: with no readable eye, only the head can make a frame off-road. A downward eye-only glance whose gaze turns
invalid (lids cover the iris, eye flags off) while the EAR stays above the closure level is counted as on the road after
the 0.3 s blip tolerance (case B), unless the head itself is pitched more than 30 deg down (case E). The look-down closure
covers only the case where the EAR detector calls the eyes closed (case C).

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
3. Invalid gaze during a downward glance (fallback). Proposed rule: a run of face frames with no readable eye that begins
   within `drowsy.look_down_max_age_s` (2 s) of a readable gaze below the down boundary counts as off-road "down" until an
   eye is readable again or the head returns inside its boundary, whatever the EAR (the look-down closure rule extended from
   "closed" to "unreadable"). Supporting cue (design choice): head pitch below its resting pose, or the EAR below the open
   level. Source for the cue: the lids follow the eyes down (Stoller and Meyer 1994; see the source table), so on a
   downward glance the lids, not sleep, explain the low EAR and the lost iris. This makes case B warn like case C. MICROSLEEP
   and SLEEP stay suspended in that run as today; the 6 s eyes-closed UNRESPONSIVE stays unsuspended.
4. Head down boundary: 30 head deg is a design choice inherited from gaze-deploy. A phone-in-lap glance is often made with
   the head partly down and the eyes doing the rest. Measure the head-pitch response on the downward sets (same bins, head
   rotation from the device path) and set the head boundary so head-only frames catch a lap glance; until then keep 30 deg.

## Proposed changes (product decisions; nothing here is applied)

1. **Down boundary in model units from the measured gain** (#12, #13). Set the down boundary to 30 true deg x the final
   model's device-path gain in the Gaze4HRI -30..-20 bin, instead of 13.62 model deg (gain 0.454). Reason: with every
   candidate, today's value trips at 17-24 true deg, not 30 (host float, preliminary). Source for 30 deg: [ADDW] 3.3.1.3.
2. **Fallback for invalid gaze on a downward glance.** A run of unreadable-eye face frames that starts within 2 s of a
   readable gaze below the down boundary should count as off-road "down", as a look-down closure already does. Reason:
   case B in "Downward glances" is counted as on the road today. Sources: [ADDW] Part 2 1.4.2 tests the lap and knees; [EN]
   lists "Driver lap" and the knees as phone-use gaze locations; the lid-drop physiology (Stoller and Meyer) is not
   verified.
3. **Device cue for a limited view** (#23). Give an audible or visual cue within 10 s when the view stays head-only or the
   face is not visible while moving, and repeat it (EN: permanently or every 10 minutes). Today MONITORING_LIMITED is logged
   only, and STATUS 3 shows only when the app is open. Source: [EN] 1.1.1.2 "Inform if not functional".
4. **Repeat suppression** (#44). A LONG_GLANCE within 15 s of the last sounded one is silent. Euro NCAP tests run distraction
   events back to back, each "preceded by a four second on-road gaze" ([EN] 1.2.1), and want the warning "immediately"
   ([EN] 1.4.1). Proposal: lift the suppression once the driver has been back on the road for at least 4 s, or shorten
   `adapter.realert_min_s`.
5. **PERCLOS limit** (#38). 15 % of 60 s is applied to a measure that is not P80, and no published alarm level was verified
   in this run. Validate it on drowsy data against KSS (EN: "KSS level >7 at the latest"; DDAW: KSS 8) before it can
   sound beyond a chime. Fetch Dinges and Grace 1998 and the papers the config cites.
6. **Yawn rule** (#41). Verify GB/T 41797-2022 Table 1 (MAR 0.6 for 3 s). The rule found in print is 0.5 for about
   0.67 s ([JIE] quoting Wang et al.). Yawns are log-only and only lower the PERCLOS limit, so this is low priority.
7. **Frame-rate fixes** (F1, F2, F4, F5). Each also moves the 15 fps behaviour slightly, so each needs a replay check:
   - F1: date the glance onset from the raw gaze change, which removes the guard's one-frame delay. That delay is 125 ms at
     8 fps, inside the SD-202 0.2 s long-distraction tolerance but most of it.
   - F2: sample the open-eye level on a 0.2 s grid, or arm on summed sample time, so arming takes 30 s at any rate (today
     37.5 s at 8-16 fps).
   - F4 and F5: time the return to the road, and the critical clear, from half-way between frames.
8. **Held-gaze age** (F6). Raise `guard.gaze_hold_max_s` from 0.25 s to 0.3 s. At 8 fps, with the gaze model on every
   second frame, one lost camera frame then no longer makes a frame head-only.
9. **Head zone** (#14). Measure head pitch on downward glances and set the head-down boundary from data. Keep 30 deg until
   then.
