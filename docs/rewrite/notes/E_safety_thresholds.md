# E. Safety thresholds for the attention and drowsiness engine

Scope: the size of the attentive (forward-road) gaze zone, eyes-off-road durations, drowsiness signals that can be read from MediaPipe face landmarks, how to learn the driver's normal forward gaze, and how many false alarms are acceptable. Every external fact has a source URL next to it. A number marked "design choice" is my recommendation, not a published value. "Not found" means I looked and could not verify it.

Research date: 2026-11-29. Sources were read in full where the tools allowed; paywalled standards (ISO 15007, SAE J2396) were read only through their public preview pages.

## 0. Summary of recommendations (for the firmware architect)

Attentive zone (in true degrees, centred on the learned forward direction): an ellipse with half-widths of 20 deg left and right, 15 deg down, 12 deg up (design choice, justified in section 1.6). Off-road when the boundary-normalised radius exceeds 1.0; back on-road below 0.9 (10 % hysteresis). Carry the boundary into model-output units with the model's measured gain, and never let it fall below 3 times the model's measured on-road noise (section 1.7).

Single long glance: alert at 3.0 s off-road when speed is 50 km/h or more, 4.0 s at 20 to 50 km/h, no alert below 20 km/h. This sits inside Euro NCAP's 3 to 4 s window and under the EU ADDW caps of 3.5 s and 6 s (section 2). Log (no buzzer) every off-road glance over 2.0 s as a risk event (Klauer 2006 / NHTSA).

Repeated short glances (VATS): alert when off-road time reaches 10 s inside a sliding 30 s window; clear it after 2 s of continuous on-road gaze (Euro NCAP). On-road blips shorter than 0.3 s do not end an off-road glance (ADDW minimum is 50 ms; 0.3 s is the gaze-deploy default).

Drowsiness: microsleep alert at a continuous eye closure of 1.5 s (Euro NCAP window is 1 to 2 s); sleep alarm at 3.0 s (Euro NCAP fixed value), with a distinct, more urgent sound; unresponsive escalation if eyes stay closed 6 s or gaze does not return within 3 s of a warning. PERCLOS (P80, 60 s window) at or above 15 % plus long-blink evidence gives a quieter "take a break" advisory only, after a learning period, at 50 km/h or more. Yawning and head nodding are supporting evidence only, never a sole trigger.

Calibration: provisional centre after 30 to 60 s of valid, moving, frontal frames (ADDW allows up to 1 min); then a rolling 5 min estimate updated each second. Use the mode of a smoothed 2-D gaze histogram, refined by the median of samples within 8 deg of the mode (the Percent Road Centre radius). Do not use a plain median of all samples: phone and lap glances bias it downwards.

False alarms: aim for Euro NCAP's indicative targets: 0.05 false distraction alerts per hour, 0.5 per hour for drowsiness advisories, 0.01 per hour for microsleep, 0.005 per hour for sleep (section 5).

Biggest open risk: the new hardware has no vehicle speed input. Every regulation and test protocol gates alerts on speed (20 km/h and 50 km/h), and the EyesOnRoad field test inhibited warnings below 60 km/h and on curves to avoid false alarms. Without speed, alerts at traffic lights and in car parks are likely. Speed from the phone over BLE would need a protocol change, which the brief forbids; the firmware must at least have a "stationary" proxy or the alert policy must accept this gap. This needs a decision by the user.

## 1. Size of the attentive (forward-road) gaze zone

### 1.1 Percent Road Centre (Victor, Harbluk and Engström 2005)

In the Volvo data sets the road centre area was "a circle of 16 deg diameter, centred around the road centre point"; the road centre point was the mode (most frequent gaze angle) of each subject, found by binning the data in 128 x 128 bins over a 120 x 120 deg forward view. Source: Victor, Harbluk, Engström, Transportation Research Part F 8 (2005) 167-190, https://doi.org/10.1016/j.trf.2005.04.014 (text read at https://www.academia.edu/10546600/Sensitivity_of_eye_movement_measures_to_in_vehicle_task_difficulty).

For a second simulator data set the same paper used a 20 deg (horizontal) x 15 deg (vertical) rectangle centred on the subject's mean forward fixation (same source).

So the PRC road centre is an 8 deg radius circle, or a +-10 deg x +-7.5 deg rectangle. Kircher, Ahlström and Kircher confirm "a circle with a radius of 8 deg, centred around the driver's most frequent gaze angle", and note that Victor's distraction algorithm used a 10 deg radius: https://doi.org/10.17077/drivingassessment.1297.

Baseline PRC per minute on the road was about 70 to 80 %; a simulator study got over 90 %. Victor's algorithm warned for visual distraction when PRC over one minute fell below 58 %, and flagged cognitive distraction above 92 % (Kircher et al. 2009, same URL).

Drivers' far-road fixations fall about 4 deg below the true horizon (Land and Horwood, cited in Victor et al. 2005, same source). The road fixation point varies by 2 to 3 deg vertically with traffic (Okabayashi et al. 1992, cited in UMTRI-94-9, https://backend.production.deepblue-documents.lib.umich.edu/server/api/core/bitstreams/4b339cb5-f416-4def-a37f-413cf7ee5e94/content).

Ahlström, Kircher and Kircher found gaze-based and fixation-based PRC correlate at 0.95, so raw gaze samples can be used without a fixation filter. They recomputed the road centre for each drive "to account for changes in the driver's seating position", and recommend removing interior-mirror glances because the mirror can overlap the road centre area: https://doi.org/10.17077/drivingassessment.1313.

Important: PRC is a concentration measure, not a warning boundary. Normal driving puts 20 to 30 % of gaze outside 8 deg, so 8 deg is far too small to use as the off-road boundary.

### 1.2 AttenD field relevant for driving (Kircher and Ahlström)

The field relevant for driving (FRD) is "the intersection between a circle of a visual angle of 90 deg and the vehicle windows, excluding the area of the mirrors". A 2 s attention buffer drains when gaze is outside the FRD and fills when it is inside; mirrors and speedometer get a 1 s latency before draining; there is a 0.1 s delay before refilling; the driver counts as attentive when the buffer is 1.8 to 2.0 s; warnings were only issued above 50 km/h with no indicator, braking or extreme steering. Source: Kircher and Ahlström, AAAM 2010, https://pmc.ncbi.nlm.nih.gov/articles/PMC3242543/.

A 90 deg circle is a 45 deg radius: it includes the side windows. This is the most generous "on-road" definition found. AttenD 2.0 (Ahlström, Georgoulas, Kircher, IEEE T-ITS 2022) keeps the buffer idea and uses 100 ms latency for forward regions, 50 ms for mirrors: https://www.diva-portal.org/smash/get/diva2:1624626/FULLTEXT01.pdf.

### 1.3 EU ADDW, Delegated Regulation (EU) 2023/2590

Source for this whole subsection: https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX%3A32023R2590 (Annex I).

Area 1 (point 3.3.1.1): the roof, and anything outside two vertical planes at +55 deg and -55 deg from the vehicle's longitudinal axis through the ocular reference point.

Area 2 (point 3.3.1.2): the windscreen and windows, plus 10 deg around them, seen from the ocular reference point.

Area 3 (point 3.3.1.3): anything below a plane 30 deg downward from the ocular reference point, minus Areas 1 and 2 by default. Only gaze in Area 3 triggers the mandatory warning.

So the legal minimum only covers downward glances (lap, knees, footwell, console, phone). Side windows and mirrors are not distraction under ADDW. The ocular reference point is 635 mm above the seat R point (UN R46 eye point).

Test fixation points (Part 2, point 1.4.2): left knee, right knee, lap, passenger footwell, passenger seat, glove box, left and right air vents, instrument cluster, steering-wheel buttons, gear shifter, HVAC controls, infotainment display, centre console.

### 1.4 Euro NCAP Driver Engagement (2026 protocol v1.2)

Euro NCAP does not define the "forward road view" in degrees. The manufacturer must supply a drawing of the gaze regions it uses (Euro NCAP ESV 2023 paper, https://cdn.euroncap.com/cars/assets/27esv_000286_57279acaf9.pdf).

It names the glance targets that must be detected. Long distraction, non-driving: driver side window, passenger side window, passenger footwell, passenger face, infotainment, glovebox, rear passenger (body lean). Driving task: rear-view mirror, both side mirrors, instrument cluster. Source: https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf.

It distinguishes "owl" glances (mainly head rotation) from "lizard" glances (eyes move, head stays forward). Lizard detection needs real eye gaze; head pose alone is not enough (same source). In the test procedure, an owl transition may take at most 0.48 s and a lizard transition at most 0.16 s (SD-202 v1.2, https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf).

### 1.5 ISO 15007 and SAE J2396

ISO 15007:2020 defines area of interest, glance, glance duration (from the moment gaze moves towards an AOI to the moment it moves away, so it includes the transition), and total eyes-off-road time. It says an AOI should not be smaller than the tracker resolution (e.g. 0.5 deg), and that the road scene ahead excludes rear-view mirror glances. Each study must state which AOIs count as on-road. It does not give the forward-road AOI in degrees. Source: public preview, https://standards.iteh.ai/catalog/standards/iso/5f31735b-feeb-45af-9e5b-d42595298642/iso-15007-2020.

ISO 15007 also notes fixations of 120 ms or less on an AOI are not physically possible and count as transitions (same source). Useful: at 15 fps (67 ms per frame), one or two frames in a zone are not a glance.

SAE J2396: a forward-road AOI in degrees was not found (the standard is paywalled; no public text with such a value was found).

No standard was found that defines the forward-road AOI in horizontal and vertical degrees for a DMS. Only ADDW gives angles (55 deg lateral, 30 deg down, windscreen + 10 deg), and those describe the legal minimum, not a good attentive zone.

### 1.6 Where the cabin targets are (to size the boundary)

UMTRI measured, from the SAE 95th-percentile eyellipse in a test car: instrument cluster 16.8 to 24.3 deg below the forward line of sight (centre 20.3 deg); a HUD target 4.1 to 9.4 deg below; a centre-console display 8.3 to 16.6 deg below and 26.2 to 34.4 deg to the side. Popp and Farber placed the cluster about 15 deg and the centre console about 30 deg below the road fixation point. Source: UMTRI-94-9, https://backend.production.deepblue-documents.lib.umich.edu/server/api/core/bitstreams/4b339cb5-f416-4def-a37f-413cf7ee5e94/content.

Display placement guidance puts driving-relevant displays within about 30 deg below the normal forward view (Transport Canada, citing NHTSA 2013 and EU 2008: https://tc.canada.ca/en/road-transportation/stay-safe-when-driving/transport-canada-guidelines-limit-distraction-visual-displays-vehicles). An aftermarket phone on the windscreen base can therefore be within 30 deg down.

Recommendation (design choice): attentive ellipse with half-widths 20 deg left, 20 deg right, 15 deg down, 12 deg up, in true degrees from the learned centre. Reasons: it is wider than PRC (8 deg) so normal road scanning stays on-road; the infotainment (about 30 deg lateral, 12 deg down) and cluster (15 to 24 deg down) fall outside it, as Euro NCAP's lizard targets require; it is far tighter than AttenD's 45 deg and ADDW's windscreen + 10 deg, which suits a camera that does not know the car's geometry. Up is tighter than down because there is nothing to look at above the windscreen except the interior mirror (a driving-task target).

Classify the direction of an off-road glance: down = cabin (shorter limit is acceptable), lateral and up = possible mirror or side window (driving task). Without car geometry, the device cannot tell a side-mirror glance from a side-window glance; treat lateral glances as driving-task glances for timing. This matches gaze-deploy's decision layer (configs/dms_default.json, dms/decision.py).

Keep the head channel as well: Euro NCAP owl glances and any glance where the eyes leave the tracker are caught by head deviation. gaze-deploy uses 30 deg of head deviation per direction (configs/dms_default.json "head_deg").

### 1.7 How gaze-estimate noise and gain should widen the zone

The landmark gaze model under-reports deviation. In gaze-deploy's config the measured gain is 0.692 left and right, 0.412 up and 0.454 down, and the on-road noise is 2.33 deg horizontal and 1.62 deg vertical in model units (/home/lurpd/DevelopmentWSL2/gaze-deploy/configs/dms_default.json, "decision": "gain", "noise_deg"). These are local measurements, not published values; re-measure them on the target hardware after quantisation.

Rule (gaze-deploy's 'true' mode): boundary_model = max(gain x boundary_true, z x noise), with z = 3. With the numbers above, the smallest boundary the model can resolve is about 10.1 deg true horizontally (3 x 2.33 / 0.692), 11.8 deg up (3 x 1.62 / 0.412) and 10.7 deg down (3 x 1.62 / 0.454). The recommended 20/15/12 deg ellipse is above these floors; up (12 deg) sits right at the floor, so int8 quantisation noise could push it under. If the NPU model's noise grows, widen up first.

Use 10 % hysteresis on the normalised radius (off at 1.0, back on at 0.9), and the 0.3 s tolerance for on-road blips, so noise near the boundary does not chop one glance into many.

## 2. Eyes-off-road duration thresholds

### 2.1 NHTSA visual-manual guidelines (2013) - a design guideline, not a warning rule

Tasks should be doable with glances away from the road of 2 s or less and a cumulative 12 s or less. Acceptance test: for at least 21 of 24 participants, no more than 15 % of glances exceed 2.0 s, the mean glance is 2.0 s or less, and the total is 12.0 s or less. Occlusion alternative: 1.5 s glances, 12 s total. Sources: https://www.federalregister.gov/documents/2013/04/26/2013-09883/visual-manual-nhtsa-driver-distraction-guidelines-for-in-vehicle-electronic-devices and the 2014 clarification https://www.federalregister.gov/documents/2014/09/16/2014-21991/visual-manual-nhtsa-driver-distraction-guidelines-for-in-vehicle-electronic-devices.

### 2.2 Klauer et al. 2006 (100-Car study, DOT HS 810 594)

Eyes-off-road is measured as total time off the forward roadway in the 5 s before and 1 s after the conflict onset (a 6 s window). Total eyes-off-road over 2.0 s: odds ratio 2.19 (95 % CI 1.72 to 2.78); excluding mirror glances, 2.27 (1.79 to 2.86). Durations of 2 s or less were not significantly different from baseline. 23 % of crashes and near-crashes were attributed to eyes off road over 2 s. Mirror glances were protective. Drowsy driving raised risk four to six times. Sources: https://www-nrd.nhtsa.dot.gov/departments/Human%20Factors/810594/pages/6Objective5.htm and https://www.nhtsa.gov/sites/nhtsa.gov/files/810594.pdf.

Note: Klauer's 2 s is total off-road time inside 6 s, not one glance.

### 2.3 Euro NCAP Driver Engagement 2026 (v1.2)

Long distraction: a single gaze away from the forward road "between 3 and 4 seconds", preceded by 4 s on-road in the test. VATS: glances away for a cumulative 10 s within 30 s; alternative strategies allowed; may differ for driving and non-driving tasks. Distraction, microsleep, sleep and unresponsive warnings at 20 km/h or more; impairment (drowsiness) at 50 km/h or more with up to 10 min learning. Up to 1 min driving at 10 km/h or more allowed before the system starts. Warning must be visual plus haptic and/or audible, "immediately" after classification. Source: https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf.

Test tolerances: long distraction warning within [0.2] s of the declared time; VATS within +-[2.0] s; tests at 20 to 80 km/h; drivers wear a randomly chosen occlusion item (cap, hat, sunglasses under 15 % transmittance, face mask). Source: SD-202 v1.2 (URL in 1.4).

The 2023 protocol stated long distraction as 3 s or more (+1 s with justification) and VATS reset after 2 s or more back on the road; it kept the AttenD buffer as an example implementation. Source: Euro NCAP ESV 2023 paper (URL in 1.4).

### 2.4 EU ADDW, Regulation (EU) 2023/2590 (exact rules)

Source: https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX%3A32023R2590.

Activation: automatically above 20 km/h (manufacturer may choose lower). Up to 1 min cumulative driving at 20 km/h or more is allowed for the system to start and calibrate itself (3.1.1).

Trigger 1 (3.3.2.1): speed 50 km/h or more and gaze in Area 3 for a maximum of 3.5 s (nominal); non-nominal situations may add 1.5 s.

Trigger 2 (3.3.2.2): speed 20 km/h or more and gaze in Area 3 for a maximum of 6 s (nominal); non-nominal may add 1.5 s.

Timing (3.3.2.3, 3.3.2.4): time in Area 3 is counted whenever the system is active, regardless of speed. It must not reset for image artefacts or short "in, out and back in" changes; the manufacturer sets the tolerance, minimum 50 ms.

Exclusions: mirrors and windows are in Area 2 and excluded by default; instrument cluster is a test fixation point "when possible, within Area 3" (Part 2, 1.4.2). Manufacturers may list behaviours not treated as distraction (2.3.6).

Warning (3.4): visual to inform, plus acoustic and/or haptic "as soon as possible"; the warning starts when the sound or haptic begins. Acoustic: majority of energy in 200 to 8000 Hz at 50 to 90 dB. A 2 to 4 kHz piezo buzzer fits this band.

Test pass limits (Part 2, 3.1 and 3.2): a miss is recorded if no warning within 4.0 s at 50 to 65 km/h (3.5 s + 0.5 s buffer), or 6.5 s at 20 to 35 km/h. Each fixation point is tested after the system has judged the driver not distracted for 60 s, and 15 s between points.

Other: must minimise false positives (2.2); must not use biometric identification (2.3.1); a permanent failure warning is needed for sensor obscuration (3.5.1.3). The Commission will consider intermittent distraction, cognitive distraction and looking to the rear by July 2027 (recital 3).

Scope note: ADDW is a type-approval rule for new vehicles (M and N). An aftermarket dashcam is not type-approved under it; it is the reference for what "official" means.

### 2.5 China GB/T 41797-2022 (driver attention monitoring system)

Alert conditions (Table 1): eyes fully closed for 2 s or more; head turned 45 deg or more left or right, or 30 deg or more up or down, for 3 s or more; handheld phone within 5 cm of the face for 3 s or more; yawn with mouth height/width ratio (inner-lip minimum vertical height over mouth-corner width) over 0.6 for 3 s or more; cigarette within 2 cm of lips for 2 s or more. The alert must come within 1.5 s of the condition being met, with detection rate and accuracy of 95 % or more, in day (2000 to 10000 lx) and night (0 to 15 lx), bare eyes, sunglasses (non-IR-blocking) and glasses. Activation may be direct or at a minimum speed chosen by the maker. Source: https://www.gb-gbt.com/PDF/Chinese.aspx/GBT41797-2022 and http://news.cqtimes.cn/cq/qiche/2023/0129/56204.html.

### 2.6 What this means for the firmware

Single glance (design choice): 3.0 s at 50 km/h or more, 4.0 s at 20 to 50 km/h. Reason: inside Euro NCAP's 3 to 4 s window and below ADDW's 3.5 s and 6 s caps, with margin for pipeline latency (the ADDW test allows 0.5 s). 2.0 s is the risk-doubling point, but cluster glances often exceed 2 s (Kishi et al.: half of drivers looked at the cluster for more than 2 s, cited in UMTRI-94-9, URL in 1.6), and the EyesOnRoad field test warned at more than 3 s eyes-off-road and drivers still found it "a bit early" (https://www.vinnova.se/globalassets/mikrosajter/ffi/dokument/slutrapporter-ffi/trafiksakerhet-och-automatiserade-fordon-rapporter/2013-01303_en.pdf). A 2.0 s buzzer would break the no-false-alarm goal. Log 2.0 s glances silently for the app.

gaze-deploy currently uses 2.0 s for cabin glances and 3.0 s for mirror glances (configs/dms_default.json "single_cabin_s", "single_mirror_s"). I recommend raising cabin to 3.0 s for the buzzer and keeping 2.0 s as a silent event, for the reasons above.

VATS: 10 s in 30 s, cleared after 2 s continuous on-road (Euro NCAP 2023 reset value). gaze-deploy clears after 1 s; 2 s is the published value.

Glance timing: count from the frame where the gaze crosses the boundary (ISO glance duration includes the transition). Start and end an off-road stretch half-way between frames (as gaze-deploy does), so 15 fps does not bias timing.

End-to-end latency budget: Euro NCAP's tolerance is 0.2 s and GB/T allows 1.5 s. Keep frame-to-buzzer latency (camera, NPU, UART, ESP32, PWM) under about 0.3 s and subtract the measured latency from the timers if it is larger (design choice).

Unresponsive driver: escalate if gaze does not return to the road within 3 s after a distraction warning, or eyes stay closed 6 s or more (Euro NCAP 1.3.5).

Face lost: a face that leaves the frame while turning away is a long distraction in Euro NCAP's owl and body-lean tests. Treat face loss after an outward head motion as off-road (gaze-deploy's face-lost rule does this).

## 3. Drowsiness signals from MediaPipe landmarks

### 3.1 Official definitions

Euro NCAP 2026: drowsiness = KSS above 7 at the latest (or an equivalent metric), functional from 50 km/h; microsleep = eye closure of 1 to 2 s (manufacturer declares the exact value); sleep = continuous eye closure of 3 s or more; unresponsive = eyes closed 6 s or more, or gaze not back within 3 s after a warning. Microsleep and sleep warnings must be distinct from, and more urgent than, distraction and drowsiness warnings. Source: Euro NCAP Driver Engagement v1.2 (URL in 1.4). In the test, eyes are closed with the head neutral for up to 4 s (microsleep) and 7 s (sleep), tolerance [0.2] s (SD-202 v1.2).

EU DDAW, Regulation (EU) 2021/1341: warning at KSS 8 or above (may warn at 7); active above 70 km/h, operating 65 to 130 km/h; less than 5 min delay before monitoring starts; validation with at least 10 participants, a warning is a true positive if the KSS rating before or after is 7 or more; pass if average sensitivity is above 40 % or the lower 90 % confidence bound is above 20 % (open-road tests 5 points lower). It must not use biometric information including face recognition. Source: https://eur-lex.europa.eu/eli/reg_del/2021/1341/oj/eng. Note DDAW was written for vehicle-based measures (steering, lane position); camera metrics may be used as secondary metrics (3.3.2).

KSS wording (DDAW Appendix): 1 extremely alert; 2 very alert; 3 alert; 4 rather alert; 5 neither alert nor sleepy; 6 some signs of sleepiness; 7 sleepy, no effort to keep awake; 8 sleepy, some effort to keep awake; 9 very sleepy, great effort to keep awake, fighting sleep. Source: https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX%3A32021R1341.

### 3.2 Eye aspect ratio (EAR) and eye closure

EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|) over six eye landmarks, averaged over both eyes. It is roughly constant when open and near zero when closed. A per-frame threshold fails when the subject smiles (narrowed eyes), is seen from the side, or closes the eyes longer than a blink; the authors used a 13-frame (+-6 frames at 30 fps) window and an SVM instead. Blinks last about 100 to 400 ms. Source: Soukupová and Čech, CVWW 2016, https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf, and the thesis https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf (example: a threshold of 0.35 gives long false positives on one subject, 0.2 misses blinks on another).

With MediaPipe Face Mesh, the open-eye threshold varied from 0.12 to 0.45 across people (most near 0.26) for head yaw and pitch within +-15 deg; a fixed 0.2 threshold misread small eyes as closed. A per-driver, head-pose-aware threshold improved eye-state precision by up to 36.4 %. Source: Ming and Yan, IEEE Access 2022, https://doi.org/10.1109/access.2022.3225453.

Looking down narrows the eye: the vertical palpebral fissure drops by 2.3 mm on average in downgaze (Stoller and Meyer, Ophthalmology 1994, https://www.aaojournal.org/article/S0161-6420(94)31131-6/abstract). An IR blink sensor gave false blinks on 46.5 % of downward gaze shifts (Frigerio et al., https://pmc.ncbi.nlm.nih.gov/articles/PMC4392716/). A downward glance to a phone or the cluster can look like eye closure.

Recommendation (design choice): use a per-driver openness scale: openness = (EAR - EAR_closed) / (EAR_open - EAR_closed), with EAR_open the median EAR of this driver's on-road, frontal frames over the calibration window. Closed = openness below 0.2 (the P80 rule: eyelid at least 80 % closed), open again above 0.3. Suppress microsleep and sleep timing when the gaze or head is below the down boundary (the driver is looking down, not asleep), and when the mouth shows a smile or laugh (narrowed eyes). With 15 fps a frame is 67 ms, so a 1.5 s closure is about 22 frames: robust.

### 3.3 PERCLOS

PERCLOS (P80) is the proportion of time in a minute that the eyes are at least 80 % closed; it reflects slow closures rather than blinks. It was the only one of six technologies that tracked psychomotor vigilance lapses both within and between subjects (mean r = 0.875 for lapse frequency). All measures predicted lapses better over 20 min than over 1 min. Source: FHWA Tech Brief FHWA-MCRT-98-006 (Dinges and Grace, 1998), https://rosap.ntl.bts.gov/view/dot/113/dot_113_DS1.pdf, and the full report https://rosap.ntl.bts.gov/view/dot/2518/dot_2518_DS1.pdf.

Thresholds found: a 2026 VTTI study used PERCLOS (1 min, 80 to 100 % closed, from a Smart Eye DMS) with the drowsy threshold set to 15 % (Llaneras and Meyer, https://vtechworks.lib.vt.edu/server/api/core/bitstreams/eb2441e0-5aa0-4528-9bdc-f3e87c3b7fe3/content). Dziuda et al. state PERCLOS above 0.15 indicates fatigue, with some reports from 0.11, and excluded closures of 200 ms or less (https://www.mdpi.com/1424-8220/21/19/6449). Wierwille's simulator work used a much stricter criterion of 0.012 over 3 min (about 2 s of 80 % closure per 3 min, excluding blinks) (Tijerina, Goodman, Wierwille, https://ntlrepository.blob.core.windows.net/lib/17000/17900/17991/PB2001105783.pdf).

Definitions vary: closed at less than 20 %, 25 % or 30 % open; fast blinks excluded below 250, 400 or 500 ms or not at all; sampling 2 to 120 Hz (Abe 2023 review, https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/). Limitations listed there: head movement out of view, glasses and sunglasses, reflections, lower sensitivity in older adults and in moderate drowsiness.

Recommendation (design choice): PERCLOS P80 over 60 s and 180 s from the per-driver openness signal, excluding closures shorter than 0.4 s, and excluding frames where the driver is looking down. Advisory at 60 s PERCLOS of 15 % or more sustained for 2 min, or 180 s PERCLOS of 12 % or more (12 % is my choice between 11 % and 15 %). Advisory only, no loud alarm: Euro NCAP's impairment detection rate target is only 40 % and its false-alert target is 0.5 per hour (section 5).

### 3.4 Blink duration and blink rate

In 129 drivers, blink duration (mean, median, SD) was by far the best indicator of both self-rated and video-rated sleepiness, followed by delay of lid reopening, lid closure speed and blink interval. At high alertness the overall median blink duration was 140 ms, with individual medians of 130 to 170 ms. Blinks at a microsleep had a median of 269 ms versus 204 ms before and 189 ms after. Blink interval (rate) was "extremely affected by inter-individual variation". The authors warn that a warning at blinks over 500 ms is justified but late: microsleeps are the final evidence, not the first hint. Source: Schleicher et al., Ergonomics 2008, https://www.researchgate.net/publication/5287545_Blinks_and_saccades_as_indicators_of_fatigue_in_sleepiness_warnings_Looking_tired (abstract at https://pubmed.ncbi.nlm.nih.gov/18568959/).

At 15 fps a 140 ms blink is about 2 frames, so normal blink duration cannot be measured precisely. Long blinks (over about 300 to 500 ms, 5 to 8 frames) can be. Recommendation: count the share of blinks longer than 0.4 s over 5 min against the driver's own early-trip baseline. Do not use blink rate as a trigger.

### 3.5 Yawning (mouth aspect ratio)

Yawns are stereotyped: mean duration 5.9 s (SD 1.9 s), individual means 3.5 to 11.2 s, mean interval 68 s when induced (Provine 1986, https://onlinelibrary.wiley.com/doi/10.1111/j.1439-0310.1986.tb00611.x; detail at https://baillement.com/dossier/provine.html). Spontaneous yawns of sleep-deprived simulator drivers averaged 6.28 s, and yawning was significantly more frequent when drowsy (p < 0.01); hand-over-face gestures also rose (https://www.cl.cam.ac.uk/~mmam3/pub/FG2018-HBU-yawining.pdf).

GB/T 41797-2022 uses mouth height/width over 0.6 for 3 s or more (section 2.5). Talking and singing open the mouth too; YawDD was built with talking/singing videos to test false positives, and its yawns are acted (https://scispace.com/pdf/yawdd-a-yawning-detection-dataset-8307vtqftp.pdf). Covered yawns (hand over mouth) hide the landmarks.

Recommendation: a yawn = MAR above 0.6 (GB/T definition) continuously for 3 s or more with a single smooth open-close cycle. Use the yawn count (e.g. 3 or more in 15 min, design choice) only to raise the drowsiness advisory level, never alone.

### 3.6 Head nodding and head pitch

GB/T treats head pitch of 30 deg or more up or down for 3 s or more as abnormal head pose (section 2.5). No published numeric threshold for drowsy head-nod detection (pitch drop speed, amplitude) was found in a primary source. Use a nod (fast pitch drop followed by a fast recovery, while eyes are closed or nearly closed) only as supporting evidence for microsleep (design choice).

### 3.7 Reliability ranking (for "no false alarms")

Most reliable: long continuous eye closure (1.5 s microsleep, 3 s sleep) with the looking-down and smiling guards; it maps directly to Euro NCAP definitions and is rare in alert driving.

Good but slow: PERCLOS and long-blink share against the driver's own baseline; valid over minutes, not seconds; use for advisories.

Weak alone: yawning (talking, singing, laughing, covered yawns), blink rate (large individual differences), head nods (looking down at controls looks similar).

Known false-alarm sources and mitigations: smiling and laughing narrow the eyes (temporal window instead of per-frame threshold; mouth state guard); looking down narrows the eyes (gaze and head-pitch guard); small eyes (per-driver baseline); sun squint in daylight (per-driver baseline and a temporal pattern requirement; no published mitigation with numbers was found); sunglasses (Euro NCAP tests with under 15 % transmittance; GB/T requires non-IR-blocking sunglasses; if the eyes are not readable, report degraded rather than closed).

## 4. Learning the driver's normal forward gaze

### 4.1 What the rules allow

ADDW: up to 1 min cumulative driving at 20 km/h or more to start and calibrate; any calibration must happen during baseline driving with no distracting activity (Annex I Part 1, 3.1.1 and Part 2, 2.2; URL in 2.4). Euro NCAP: 1 min at 10 km/h or more for distraction; up to 10 min at 50 km/h or more for impairment learning (URL in 1.4). DDAW: monitoring must start within 5 min (URL in 3.1).

### 4.2 How research and production systems do it

PRC research uses the mode of the gaze distribution per subject and per drive (Victor et al. 2005: 128 x 128 bins over 120 deg; Ahlström et al. 2009: 100 x 100 bins over 180 deg, recomputed each drive for seat position; ties broken towards straight ahead). URLs in 1.1.

Seeing Machines patent application US 2011/0310006 (Edwards): build a histogram of gaze time against direction; the road ahead "must be the most frequently observed direction"; peaks can also be matched to mirrors and speedometer; calibration can run continuously or once enough data has been collected, with a statistical-significance test based on angular dispersion and sample count; bad-quality data discarded. https://www.freepatentsonline.com/y2011/0310006.html.

Seeing Machines US 10726576: gaze angles statistically collated into a frequency distribution, peaks identified and associated with reference points. https://patents.justia.com/assignee/seeing-machines-limited.

US 9460601 B2: adapt the centre only with engine on, in daytime and above a speed; add the face yaw to a histogram every 10 frames; the histogram peak gives the camera-mount offset; or take the median of the N longest-dwell gaze points, rejecting it if too far from the default centre. It cites Rogers et al. 2005: gaze distribution narrows with speed and peaks near the vanishing point. https://patents.google.com/patent/US9460601B2/en.

CN 113298041 B (Chinese DMS reference-direction calibration): drop frames with pitch or yaw beyond 40 deg and frames with fast head motion; 2-D pitch/yaw histogram, 1 deg bins over -40 to 40 deg; collect about 4 min (too short lets distraction corrupt it, too long makes the system slow); upsample and Gaussian-smooth the histogram, threshold noise, take the peak, then a weighted mean within a radius (precision within 1 deg); repeat every 20 min and keep the higher-confidence result; re-trigger when, above 30 km/h, the 40 s mean gaze differs from the calibrated one by more than 15 deg or the face box overlaps the old one by less than IoU 0.05 (seat or posture change). https://patents.google.com/patent/CN113298041B/zh.

Pappu and Beardsley (US 6154559): pose-space histogram whose peaks are labelled straight-ahead, mirrors, dashboard; only count a pose once it has been held (fixation, not roving). https://patents.justia.com/patent/6154559.

Smart Eye and Tobii: no public document describing their in-car auto-calibration statistics was found.

### 4.3 Median, mode or trimmed mean

The road centre gets 70 to 90 % of gaze in normal driving (Victor et al. 2005, URL in 1.1), so it is the dominant mode. Off-road glances are one-sided (phone and console below and to one side), so a plain median of all samples is pulled towards them. A mode is not pulled by contamination as long as the road peak stays dominant. Every source found (PRC, Seeing Machines, US 9460601, CN 113298041) uses a histogram peak, sometimes refined by a local mean or median.

Recommendation (design choice): 2-D histogram (1 deg bins, +-40 deg), smoothed; take the peak; refine with the median of samples within 8 deg (PRC radius) of the peak. This is a trimmed median around the mode. Report the spread (robust SD) of those samples as a quality figure.

### 4.4 Rejecting contamination and handling seat changes

Only add a sample when: the face is frontal enough to read gaze; both eyes open (openness above 0.5); the sample is within 40 deg of the current centre; no alert is active; the gaze is not mid-saccade (hold of at least 0.2 s, after Pappu and Beardsley); and, if speed is available, speed is 20 km/h or more (ideally 50 km/h, where gaze is most concentrated). Sample every 0.2 s (gaze-deploy uses 0.2 s) so the 5 min window holds about 1500 samples. Design choices, informed by the sources in 4.2.

Startup: provisional centre after 30 s of valid samples (gaze-deploy "startup_s" is 30 s), firm after 60 s; until then suppress distraction alerts but keep microsleep and sleep alerts on (eye closure does not need the gaze centre).

Rolling: 5 min window (gaze-deploy "window_s" 300), updated every 1 s; cap the centre's movement at about 1 deg per minute when the change is small, so a long distraction cannot drag it (design choice).

Seat or posture change: if the face box moves a lot (IoU with the stored box below a threshold) or the 40 s mean gaze sits more than 15 deg from the centre while the eyes are open and the driver is not alerting (CN 113298041 values), restart with a short window (fast re-learn), and suppress distraction alerts until the new centre is firm. A remount or a new driver at a stop has the same effect.

Do not store a per-driver face profile: ADDW and DDAW both forbid biometric identification of occupants (2.3.1 in each). Re-learn each trip.

## 5. False alarms and acceptance

### 5.1 Published targets

Euro NCAP SD-201 (indicative, not pass criteria): false alerts per hour averaged over driving hours: long distraction 0.05, short distraction (VATS) 0.05, phone use 0.05, impairment (drowsiness and non-fatigue) 0.5, microsleep 0.01, sleep 0.005, unresponsive 0.001. True positive rate targets: long distraction 80 % (60 % for lizard glances to driving-task targets), VATS 60 %, phone 60 %, drowsiness 40 %, microsleep 40 %, sleep 40 %, unresponsive 60 %. The false-positive data set is unscripted naturalistic driving, 1800 to 6000 min by day and the same by night, across stature, sex, age, skin type, eyelid aperture, eyewear, facial hair, masks, hats and makeup. A false alert includes a distraction alert at a 2 s glance for a system declared at 3 s. Source: https://cdn.euroncap.com/cars/assets/sd_201_driver_monitoring_dossier_guidance_v11_4fbc6a9531.pdf.

Euro NCAP's on-road evaluation records irrelevant DMS alerts (e.g. distraction alerts while looking at the road, drowsiness alerts when the driver says they are alert) and can withhold the DMS score for serious acceptance problems (SD-202, URL in 1.4).

ADDW 2.2 and DDAW 2.2 require the system to minimise false positives under real driving (URLs above). GB/T 41797 requires accuracy (true detections over all detections) of 95 % or more in its robot test (URL in 2.5).

### 5.2 Field evidence on nuisance alarms and trust

IIHS survey of 3475 Subaru DriverFocus owners (2025): 87 % drive with it on most or every time; 97 % had at least one distraction alert and 37 % a drowsiness alert in 30 days; 4 % turned it off, citing too many alerts and annoyance. Many "false alarms" were glances during lane changes without the indicator or at the infotainment, which the system correctly flagged. IIHS suggests escalating alerts that start with a gentle cue. Sources: https://www.iihs.org/news/detail/subaru-owners-see-value-in-driver-attention-system and http://www.iihs.org/research-areas/bibliography/ref/2344.

IVBSS light-vehicle field test (108 drivers): 82 % felt safer, but one third said nuisance warnings came too often; younger drivers were less tolerant. https://rosap.ntl.bts.gov/view/dot/9512/dot_9512_DS1.pdf.

Seeing Machines trial in logging trucks (7 drivers): drivers called the unit too sensitive, 60 % found the alerts distracting, and they would not recommend it; many fatigue alerts were reclassified as distraction. https://www.bcforestsafe.org/wp-content/uploads/2021/01/SeeingMachines_FatigueDistractionReport.pdf.

EyesOnRoad (Volvo/Autoliv, 10 cars): warning for eyes-off-road over 3 s; inhibited below 60 km/h and off straight roads to avoid false warnings; many drivers still found the warning "a bit early", though most found it helpful. URL in 2.6.

Lees and Lee 2007: false alarms (no visible reason) reduced trust and compliance; unnecessary alarms (a reason the driver can see) did not, and even supported trust. https://pubmed.ncbi.nlm.nih.gov/17558669/.

### 5.3 Recommendation

Targets: at most 0.05 false distraction alerts per hour (one per 20 h), 0.5 per hour for drowsiness advisories, 0.01 per hour for microsleep and 0.005 per hour for sleep alarms (Euro NCAP indicative values). Measure them on unscripted day and night drives before release.

Alert design: a short visual/app notice first, a soft 2 kHz chirp at the threshold, a louder 3 to 4 kHz pattern if the condition continues; microsleep and sleep get their own, more urgent pattern (Euro NCAP 1.4.2). Keep the sound within 200 to 8000 Hz and 50 to 90 dB (ADDW and DDAW 3.4.3.2).

Make every alert explainable in the app (direction and duration of the glance, or the closure duration), so drivers see an unnecessary alarm rather than a false one (Lees and Lee).

Never alert while the device cannot read the driver; report "degraded" instead (ADDW 3.5.2 asks for information on temporary limits).

## 6. Not found or not verified

Forward-road AOI in degrees in ISO 15007 or SAE J2396: not found. Smart Eye and Tobii auto-calibration details: not found. A primary numeric threshold for drowsy head nodding: not found. A published mitigation with numbers for sun-squint false eye closures: not found. Published false-alarm rates of shipping production DMS per hour: not found (only Euro NCAP's indicative targets and survey data).
