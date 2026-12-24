# Driver-monitoring engine

This reference describes the engine that decides when DashPal warns the driver. The engine runs on the control board (Seeed XIAO ESP32-S3). It reads the measurements that the vision board (Seeed Grove Vision AI V2, called _WE2_ in the code) sends for each camera frame, and it returns alerts, sounds, and status.

| Path | Contents |
|---|---|
| `dms/` | The engine in Python. This is the reference that the C engine must match. The entry point is `dms/engine.py`. |
| `dms/config_default.json` | Every threshold, with its unit in the key name and a `sources` block that explains each value |
| `firmware/components/dms_engine/` | The engine in C, which the control board runs ([README](../firmware/components/dms_engine/README.md)) |
| [`docs/THRESHOLDS.md`](THRESHOLDS.md) | The source and the replay evidence for each threshold |

Every value in this document is a configured value unless the text calls it an estimate or a measurement. In-car use isn't verified.

## Inputs and outputs

The vision board sends one FRAME message per processed camera frame ([`docs/LINK_PROTOCOL.md`](LINK_PROTOCOL.md)). The control board converts the capture time to its own uptime and passes one `Frame` to the engine per message. The engine never receives landmarks or pixels.

| Input | Contents |
|---|---|
| `Frame` | The gaze vector, the camera-to-face ray, the head rotation, the opening of each eye (eye aspect ratio, EAR), the eye-readable flags, the mean EAR, the head pitch, the mouth aspect ratio, and the aiming inputs (landmark box, eye distance in pixels, and head yaw, pitch, and roll) |
| `Context` | The phone's speed (unknown when no phone sends one), whether a phone is live, mute, pause, and whether the vision board has said hello |

The engine returns one `EngineOut` per frame:

| Output | Values |
|---|---|
| Bluetooth events | IDs from the event list in [`docs/BLE_PROTOCOL.md`](BLE_PROTOCOL.md) (0-32) |
| Continuous sound | None, warning, or critical |
| Chime | One-shot, for advisories |
| `critical_level` | 0-3 |
| `eyes_closed` | 1 closed, 0 open, -1 no face or no lid reading on this frame |
| `aim_state`, `aim_level` | The re-aim flag and its severity (0-3) |
| `clip_band` | How much of the face the picture edge cuts off (-1 to 3) |
| `status` | The STATUS state, 0-6 |

The engine checks each FRAME field before it uses the field, so a corrupt value reads as missing. The gaze and the face ray must be finite with a length within 0.05 of 1. The head rotation must be a real rotation (orthonormal, determinant +1, within 0.05). The eye openings must be finite and above 0.

Two frame flags change how the engine reads a frame:

- **Mirrored picture (bit 11).** The engine first flips the frame back, so left and right stay correct.
- **Mount quarter-turn (`orient_k`).** When the value changes, the engine learns the attentive center again (CALIBRATION_RESET). It keeps the drowsiness state, so a closure in progress keeps its timers.

## Time, ticks, and pauses

**Time rule.** The engine drops a FRAME whose time isn't finite or isn't later than the last accepted frame. The output repeats the last state with no events and with `dropped` set. Converted times can step back when the vision board restarts, because its capture clock restarts too, so the control board resets its clock filter when it receives a new HELLO. A dropped frame doesn't count as a valid FRAME, so a long run of dropped frames shows as a camera stall.

**Between frames.** The control board calls `tick()` at least every 0.5 s when no FRAME arrives. Before 1 s, `tick()` returns an output for that instant with no events and no chime, and the critical level keeps stepping with the clock. After 1 s without an accepted frame, it reports a camera stall (STATUS 6, `camera_ok` 0) and stops a running warning. Before the first frame, the stall clock starts at the first call.

**Pause.** While the context says paused (overheating or an aiming stream), missing frames aren't a stall: STATUS is 5, `camera_ok` stays 1, and the warning stops. The stall clock restarts when the pause ends.

**Frames without the gaze model.** The vision board can run the gaze model on every second frame. FRAME bit 10 says whether the gaze stage decided the frame. On a face frame with bits 10 and 1 clear, the engine reuses the last gaze if the gaze is at most 0.25 s old. If bit 10 is set and bit 1 is clear, the frame has no gaze.

## Steps for one frame

1. **Speed context.** Update the speed gates, so that every event of this frame uses this frame's speed.
2. **Outlier guard.** Replace the gaze with the median of the last three gaze vectors, if they lie within 0.6 s. A frame without a usable gaze empties the guard.
3. **Runtime.** Decide how good the view is, learn where the driver normally looks, and measure how far the gaze and the head turn from there. The engine computes the face-clipping band right after this step.
4. **Drowsiness.** Watch eye openness for long closures, blinks, and PERCLOS (the share of time that the eyes are mostly closed). This step runs before the decision layer because a closure that begins right after a downward look counts as an off-road glance.
5. **Decision layer.** Test the gaze and the head against the attentive zone, and run the glance timers.
6. **Alert state machine.** Set one state per frame: ok, startup, face lost, drowsy, distracted, microsleep, sleep, or unresponsive.
7. **Advisory and yawns.** Raise the PERCLOS advisory and log yawns.
8. **Aim watch.** Check whether the camera still sees the driver.
9. **Output adapter.** Turn the results into Bluetooth events, sounds, and STATUS.

## View quality

Each frame gets one level:

| Level | Meaning |
|---|---|
| `both`, `one` | Two eyes or one eye are readable and open, and the gaze is usable |
| `head` | A face is in view but no eye can be read, so only the head counts |
| `lost` | No usable face |

An eye counts as closed for this test when its EAR is under half of that eye's usual open EAR (the median of its recent samples). Two seconds at level `head` with the eyes not closed raise MONITORING_LIMITED. Two seconds of readable eyes then raise MONITORING_RESTORED. A frame that the gaze rate skipped blocks the start of MONITORING_LIMITED only while the held gaze is fresh (0.25 s). A lost face restarts the 2 s count (`alerts.degraded_reset_on_lost`).

## Calibration

The device can't tell where the road is in its picture, so it learns the driver's usual forward gaze.

**Center.** Every 0.2 s, a usable gaze sample goes into a 2-D histogram of gaze directions, with 1 degree bins over ±60 degrees. Old samples lose weight with a 120 s time constant. A second histogram with a 20 s time constant watches for changes. Each sample is weighted by the time since the last one, at most 0.5 s, so the frame rate doesn't matter. Once per second, the engine finds the peak of the smoothed histogram (4 degree blur). The center is the weighted median of the samples from the last 600 s that lie within 8 degrees of the peak. A peak works better than a plain median because glances to a phone or the lap sit on one side and pull a median off the road.

**When it learns.** The engine takes no samples while the head turns faster than 30 degrees per second, but that time still counts as face time. With a known speed, the engine learns only from 20 km/h, until the speed has stayed below 15 km/h for 2 s (`runtime.learn_gate_*`). With an unknown speed, it learns.

**Start.** The center is provisional after 30 s of face time with readable eyes. Before that, only microsleep, sleep, the eyes-closed escalation, and the camera-aim notice can sound.

**Head-only fallback (`runtime.head_fallback`).** Dark sunglasses or infrared glare can hide the eyes for a whole trip. A second calibrator of the same kind learns the resting head direction. It runs only while the engine isn't calibrated or is in head-only mode, and it has no camera-bump, young-center, or gap checks. When the engine has 30 s of face time but less than 30 s with readable eyes, it calibrates in head-only mode:

- It raises CALIBRATED and MONITORING_LIMITED, both with the detail `head_only`. STATUS is 3.
- The head decides whether a frame is off the road. The engine can't see a glance made with the eyes only.
- The gaze center takes over when the readable-eye face time, decayed with the 120 s time constant, reaches 30 s (about 35 s of continuous readable eyes). The head direction on those samples must also lie within 18 degrees of the head-only center.

**Changes.** The center follows changes in three cases:

| Case | Rule | Events |
|---|---|---|
| Camera bump | The 20 s estimate, with at least 10 s of data, sits more than 6 degrees from the center for 5 s, and the face ray moved by at least max(2.5 degrees, half the gaze shift). A stare at one spot moves only the gaze, so it isn't a bump. | CAMERA_BUMP and RECENTRED (`bump`) |
| Young center | In the first 120 s of face time after the center was set or replaced, any shift of more than 6 degrees that lasts 20 s | RECENTRED (`young`) |
| Return after a gap | The face was gone 10 s or more, and the first 20 s of new samples give an estimate more than 6 degrees away (for example, a new driver) | RECENTRED (`gap`) |

A forced recalibration (button, app command, console, or the end of an aiming stream) raises CALIBRATION_RESET and starts again.

## Attentive zone

The zone is an ellipse around the center. A frame is off the road when the gaze, the head, or the fused down value is outside its limit.

| Direction | Gaze, true degrees | Gain | Gaze, model degrees | Head, degrees |
|---|---|---|---|---|
| Left | 20 | 0.69 | 13.8 | 30 |
| Right | 20 | 0.69 | 13.8 | 30 |
| Up | 15 | 0.412 | 6.18 | 20 |
| Down | 30 | 0.2667 | 8.0 | 30 |

The gain converts true degrees to the gaze model's output degrees. No gaze boundary can be below three times the model's on-road noise (2.326 degrees sideways and 1.62 degrees vertically). The zone has no hysteresis (`decision.hyst_frac` 0): a frame is back on the road as soon as it is inside every limit. The gain and the noise are PC measurements, not board measurements.

**Fused down channel (`decision.down_fused`).** A look down often lowers the lids and drops the head a little, and the gaze model reads downward gaze poorly through lowered lids. The engine adds the two into one value, in degrees:

D = head pitch below its learned resting pose + 40 x (relative closure - 0.15)

- The closure term is limited to 0-0.40, so the lids add at most 16 degrees. The frame is off the road when D is over 18 degrees, so a closure with a level head is never a downward glance.
- The relative closure is the smallest of the last 0.4 s, so a blink adds nothing.
- The lid term is 0 in head-only mode and when an eye reading is missing. Before calibration there is no D.
- If this channel is at least as far out as the gaze and the head, the direction is down.
- The drowsiness timers don't use D.

**Face lost after a turn.** A face that disappears right after the head turned away counts as off the road. All of the following must be true:

- The head's extrapolated deviation at the loss is at least 10 degrees.
- One of these is true: the deviation rose by at least 5 degrees in the last second, it is 30 degrees or more (`runtime.lost_far_deg`), or a glance was already running.
- The camera-to-face ray moved by at most max(4 degrees, half the head's movement) in the same second. When the camera itself is knocked, the ray moves with the head. A missing ray passes.

A face that only disappears, such as with a hand over the lens, becomes the face-lost condition after 2 s. After a turn, the condition starts 5 s after the loss. The condition raises no alert.

**Away latch (`decision.away_latch`).** After such a loss, the glance stays off the road while the face is lost and on face frames with no usable view. It ends only on on-road evidence: on-road frames add their time, other frames take back a quarter of theirs, and the glance ends when the sum reaches 0.3 s. A few false on-road frames during a look behind therefore don't end the glance.

## Distraction

### Single long glance

Each off-road frame has its own time limit T, which depends on how far off the road the frame is. The glance timer adds the frame's time divided by T, and LONG_GLANCE (tier 2) fires when the sum reaches 1. A steady glance therefore warns after T.

| Direction | Limit T |
|---|---|
| Left or right | 3.5 s up to 20 degrees, falling linearly through 2.0 s at 60 degrees to a floor of 1.5 s at about 73 degrees |
| Up | 3.5 s |
| Down | 2.0 s up to 25 degrees, falling linearly to 1.5 s at 35 degrees and beyond |
| Look-down closure, or unreadable eyes after a downward look | 1.5 s |
| Face lost after a turn | 1.5 s |

At a known speed below 50 km/h, every limit is 1.0 s longer. Examples:

| Glance | 50 km/h or more, or unknown speed | 20-50 km/h |
|---|---|---|
| 30 degrees to the side | 3.1 s | 4.1 s |
| 60 degrees to the side | 2.0 s | 3.0 s |
| 30 degrees down | 1.75 s | 2.75 s |

The engine computes T as follows (`dms/decision.py`, `channel_limit_s`):

1. For the gaze or the head, take the normalized radius r (1 on the boundary) and its components u (left or right) and v (up or down). The bounds are the true degrees of the zone table: 20 / 20 / 15 / 30 for the gaze and 30 / 30 / 20 / 30 for the head.
1. The sideways deviation is E_lr = r x the bound of the side that the frame is on. The downward deviation is E_dn = r x the down bound.
1. The vertical weight is w = v² / r². The limit is T = (1 - w) x T_lr(E_lr) + w x T_vert, where T_vert is T_down(E_dn) below the center and 3.5 s above it.
1. The fused down channel's limit is the down curve at D.
1. With more than one channel off the road, the smallest limit counts.

`single_limit_s` in the output is the frame's limit on an off-road frame. On other frames, it is the limit at the boundary (3.5 s, or 4.5 s at a known speed below 50 km/h). With `decision.glance_curve` false, the limit depends only on the speed: 2.5 s at 50 km/h or more or at an unknown speed, and 3.5 s below 50 km/h.

A glance starts and ends half-way between frames, so the frame rate doesn't bias it. On-road blips shorter than 0.3 s don't end a glance.

### Speed gate

With a known speed, distraction warnings start only from 20 km/h. They stay allowed until the speed has stayed below 15 km/h for 2 s. An unknown speed keeps the gate open. While the gate is closed, the glance timer and the VATS window restart, but the engine still logs glances. A glance that began while the gate was closed is timed from the moment that the gate opens. The GLANCE log keeps the real start and length.

### Closures and unreadable eyes during a glance

- **Look-down closure.** When the eyes close right after a downward look (see [Look-down or closure](#look-down-or-closure)) and no gaze can be read, the closure counts as an off-road glance with the direction down.
- **Unreadable eyes after a downward look (`drowsy.look_down_unreadable`).** This applies when no eye can be read, no closure is open, and the last readable gaze, at most 2 s old, was more than 8.0 model degrees below the center. The frames count as off the road, direction down, until a readable gaze returns or the face is lost. A closure that begins in this run is a look-down closure.
- **Closure after another off-road gaze (`decision.closure_holds_offroad`).** A closure that begins within 2 s of a readable off-road gaze keeps that gaze's deviation until the eyes open. A blink therefore doesn't end a glance made with the eyes only.

### Visual time-sharing (VATS)

VATS (tier 2) warns when the counted off-road time in the last 30 s reaches 10 s. It clears when the total is below 10 s and the driver has looked at the road for 2 s. An off-road frame counts if one of these is true:

- The gaze radius is at least 1.5, which is 30 true degrees left or right and 22.5 degrees up (`decision.vats_min_r`).
- The direction is down, at any radius outside the zone.
- The head is off the road.
- The frame is in a look-down closure, in an unreadable run after a downward look, or in a face loss after a turn.

A long curve in the road inside 30 degrees therefore doesn't fill the budget.

### No return after a warning

If the driver doesn't look back at the road for at least 0.3 s after a distraction warning, the engine raises UNRESPONSIVE (tier 3, detail `no_return`). For a steady glance, the delay after the warning is clamp(2.0 x T / 1.5, 2.0, 3.0) s, where T is the glance's limit:

| Glance, at 50 km/h or more or at an unknown speed | Delay |
|---|---|
| About 73 degrees or more to the side, or 35 degrees or more down | 2.0 s |
| 60 degrees to the side | About 2.7 s |
| Near the edge of the zone | 3.0 s |

When the glance changes, the timer runs to 2.0 s at the rate 1.5 / T, limited to between 2/3 and 1. A frame with no limit of its own keeps the last off-road frame's rate. While VATS holds the distraction on, a new long glance after a return restarts this timer (`alerts.no_return_restart`).

### Glance log

The engine logs every off-road glance of 2.0 s or more when it ends (GLANCE, tier 0). The value is the length in seconds, and the detail is the direction.

## Drowsiness

The engine compares the mean EAR of both eyes with the driver's own open level: the 0.7 quantile of the last 120 s of EAR samples, one per 0.2 s, at least 10. The relative closure is 1 minus the EAR divided by that level. A closure starts at 0.45 and ends below 0.36.

| Closure length | Event | Speed rule |
|---|---|---|
| Under 1.5 s | Blink, not an alert | - |
| 1.5 s | MICROSLEEP | Sounds only with the speed gate open |
| 3.0 s | SLEEP | Sounds at any speed |
| 6.0 s | UNRESPONSIVE (detail `eyes_closed`) | Sounds at any speed |

**Missing eye data.** A gap of up to 1.0 s inside a closure keeps the closure open if the eyes are still closed after it (`drowsy.gap_bridge_s`). A longer gap ends the closure.

**Low camera (`drowsy.pitch_comp_*`).** A camera below the face sees the lids from below, so a real closure looks shallower. From the median head pitch against the camera axis, over the same samples as the open level, the engine computes k = clamp(1 - 0.017 x max(0, median - 12 degrees), 0.6, 1). It multiplies the closure start, closure end, and PERCLOS levels by k. For example, a camera 20 degrees below the face gives k = 0.864, and a closure starts at 0.389.

**Arming.** The three closure alerts are armed only while the open level rests on 30 s of EAR samples (151 samples on the 0.2 s grid, `drowsy.arm_level_s`). Blinks, `eyes_closed`, and PERCLOS run without arming. A closure that is open when the engine becomes armed alerts with its whole counted length. The engine clears the open level, and the alerts arm again after 30 s of new samples, in these cases:

- The face returns after 10 s or more without a face.
- The driver or the app forces a recalibration.

### Look-down or closure

Lids drop when the eyes look down, and more so when the camera sits above eye level, so a look down can read as closed eyes. MICROSLEEP and SLEEP are suspended for the whole closure when any of these is true:

- **Head drop (`drowsy.head_drop_*`).** The head pitch is 12 degrees or more below its median of the period from 2.5 s to 0.5 s before (samples every 0.1 s, at least five). The drop must start before the closure or in its first 0.4 s. It ends when the head is back within 6 degrees of the median, after 10 s, or after 2.5 s without a head pitch. A head that drops later in a closure is a nod and suspends nothing. This rule needs no calibration.
- **Downward gaze.** The last gaze read with open eyes (relative closure under 0.3), at most 2 s before the closure, was more than 8.0 model degrees below the center (`drowsy.look_down_deg`).
- **Unreadable eyes after a downward look.** The closure began inside that run.

The two timers also stop on frames where one of these is true:

- The head is more than 30 degrees below its resting pose, and it already was when the closure began.
- The head yaw against the camera is more than 45 degrees, so the camera can't see both eyes well.

The 6 s UNRESPONSIVE timer is never suspended, so a look down or a slumped head can't hide a long closure. For the measured effect of each value, see "Look-down or closure" in [`docs/THRESHOLDS.md`](THRESHOLDS.md).

### PERCLOS and yawns

PERCLOS is the share of the last 60 s (and 180 s) with a relative closure of 0.45 or more. It needs usable data for half of the window. Frames whose closure timers are suspended don't count, except for the first 0.4 s of a closure that the head drop marks late.

At 15% or more over 60 s, the engine raises one drowsiness advisory (FATIGUE_DROWSY, tier 1). The advisory arms again when PERCLOS falls below the limit. With three or more yawns in the last 15 minutes, the limit is 12%.

This measure isn't the published P80, which counts eyes that are at least 80% closed. MediaPipe's eye landmarks never fully meet, so the EAR can't show 80%. The 15% limit is a design choice for this measure and isn't validated.

A yawn is a mouth aspect ratio above 0.6 for 3 s or more (YAWN, tier 0). Yawns never alert on their own.

## Alerts and sounds

`audible` on an event means that the engine wants to sound it, whatever mute or shadow mode does. Mute and shadow mode silence the sound and the chime but don't change `audible`.

| Tier | Events | Sound |
|---|---|---|
| 1, advisory | FATIGUE_DROWSY, CAMERA_AIM | One chime, at most once per kind every 10 minutes, and never during a critical alert |
| 1, log only | MONITORING_LIMITED | None |
| 2, warning | LONG_GLANCE, VATS | The warning sound |
| 3, critical | MICROSLEEP, SLEEP, UNRESPONSIVE | The critical sound, which has priority over the warning |
| 0, log | All others | None |

FATIGUE_DROWSY, LONG_GLANCE, VATS, and MICROSLEEP sound only with the speed gate open. While the face is out of view, the only advisory or warning that can start is CAMERA_AIM, or a distraction warning from a face lost after a turn.

**Warnings.** The warning sound runs until one of these happens:

- The driver looks at the road for 0.3 s.
- The speed gate closes.
- The car stops (a known speed below 10 km/h for 3 s).
- 10 s pass.

The engine logs a LONG_GLANCE silently within 15 s of the last one that sounded, and a VATS within 30 s of it.

**Criticals.** The critical level steps from 0 to 3, every 2 s. A critical that starts from the no-return escalation steps every 1.5 s. A critical ends in one of these ways:

- It clears after 1 s of open eyes on the road. Before calibration, open eyes are enough.
- It stands down when the face has been gone for 30 s with no known speed of 10 km/h or more in that time (CRITICAL_STAND_DOWN, detail `face_gone`).

If the eyes are open but not on the road 3 s after a MICROSLEEP or SLEEP alert, the engine raises UNRESPONSIVE (detail `no_return_critical`).

**Face out of view.** The engine raises no alert. STATUS is 1, and the aim watch counts the time.

The engine produces these events:

| ID | Event | ID | Event |
|---|---|---|---|
| 0 | MICROSLEEP | 14 | YAWN |
| 1 | SLEEP | 20 | CALIBRATED |
| 2 | UNRESPONSIVE (detail codes: 1 `no_return`, 2 `eyes_closed`, 3 `no_return_critical`) | 22 | CALIBRATION_RESET |
| 3 | LONG_GLANCE | 23 | CAMERA_BUMP |
| 4 | VATS | 25 | RECENTRED |
| 6 | FATIGUE_DROWSY | 28 | NUISANCE_TAG |
| 11 | MONITORING_LIMITED | 29 | MONITORING_RESTORED |
| 12 | GLANCE | 31 | CRITICAL_STAND_DOWN (detail code 5) |
| | | 32 | CAMERA_AIM |

Every other ID is reserved, including FACE_LOST (5). The no-face sound (4) is also reserved.

## Aim watch and STATUS

The aim watch checks whether the camera still sees the driver well. It uses the landmark box, the eye distance, and the head angles from the FRAME.

### Face-clipping band

The landmark box (x0, y0, x1, y1, as shares of the picture, not clamped) gives an overhang for each side: left = -x0 / w and right = (x1 - 1) / w in box widths, and top = -y0 / h and bottom = (y1 - 1) / h in box heights. An overhang of 0 or less means that the side is inside the picture. The numbers come from [`docs/CLIP_BENCH.md`](CLIP_BENCH.md).

| Band | When | Meaning |
|---|---|---|
| 3, red | Left or right over 0.25, top over 0.40, or bottom over 0.50 (`aim.clip_off_*`) | The face is mostly out of the picture. If the tracker drops it, the detector might not find it again. |
| 2, yellow | Left or right over 0.06, top over 0.25, or bottom over 0.35 (`aim.clip_gaze_*`), or the box shrank | The face is clipped past the point where the gaze is accurate. |
| 1, gray | A side over 0.02 (`aim.clip_none_box`) | The face is slightly clipped. The measurements are still accurate. |
| 0, none | Every side at 0.02 or less | The face is in the picture, even at an edge. |

**Box shrink.** The face mesh can collapse inside the picture, and then the box no longer shows the clip. The box counts as shrunk when sqrt(w x h) is under 0.85 times the held size. The test runs only while a side is within 0.10 box sizes of an edge. The held size is a mean with a 1 s time constant over frames that are fully inside. It expires after 30 s without such a frame.

**Hysteresis.** The band gets worse after three face frames in a row with a worse band, and moves to the least bad of them. It gets better after 1 s of face frames below it, with every threshold lowered by 0.03 but not below 0. A frame without a face or a usable box keeps the band and restarts both counts. A recalibration or a mount quarter-turn resets the band and the held size.

### Watch rule

On each frame, the watch uses the first rule that applies:

1. **Clipped face.** The held band is gray or worse, and the speed is unknown or at least 20 km/h. The frame is bad, with the part `frame` and the band as its level. The head pose doesn't matter.
1. **Face out of view while driving.** The face-lost condition holds, a live phone reports that the car is moving, the speed gate is open, and the engine is calibrated. The frame is bad, with the part `no_face` and level 3.
1. **Bad placement.** The face is in view, the head is within 15 degrees of its resting pose, and the speed is unknown or at least 20 km/h. The placement score (face size, head angle, and roll) is bad under 0.50 (level 2), good from 0.60, and neutral in between.

The car counts as moving after a known speed of 10 km/h or more for 3 s with three different readings, or for 6 s. A known stop, or 3 s without a speed, ends it. Without a live phone, the car never counts as moving.

Bad time fills a 120 s counter, and good and neutral time drain it. When the counter is full, the engine raises CAMERA_AIM (tier 1) and sets `aim_state` 2. The detail is the part with the most bad seconds: `frame`, `size`, `angle`, `roll`, or `no_face`. 120 s of good time, less the bad time, sets `aim_state` 1.

The size, angle, and roll limits were set for a 66 degree lens, not for the vision board's OV5647 camera. For more information, see [`docs/AIM_LIMITS.md`](AIM_LIMITS.md).

### Severity

`aim_level` is 0 unless `aim_state` is 2. Otherwise, it is the highest level (1 gray, 2 yellow, 3 red) that holds at least half of the counter's bad seconds, counting that level or worse (`aim.level_share`). While the flag stays up, a higher level needs 55% and the current level holds down to 45% (`aim.level_margin`).

### Frames past the gaze cut-off

The vision board doesn't run the gaze on a face that is clipped past the gaze cut-off (see "Clipped face" in [`docs/LINK_PROTOCOL.md`](LINK_PROTOCOL.md)). These frames arrive with bit 10 set and bits 1, 3, and 4 clear. Past the lid cut-off, bits 5 and 6 are clear too. The head rotation stays present in the default build (`DPV_CLIP_HEAD_GATE` 0). The engine handles them as follows:

- **No old gaze.** The engine drops the held gaze and empties the outlier guard.
- **No on-road credit.** A frame that has a side over 0.02 and no gaze can't count as on the road. If the head is on the road, the state is unknown and the timers hold. A critical doesn't clear, and a warning doesn't end. A head that is off the road still counts as off the road.
- **No closure input.** Without lid readings, there is no EAR sample, and `eyes_closed` is -1.
- **Head-only view.** The view level is `head`, and the frames count toward MONITORING_LIMITED.

### STATUS states

The engine uses the first state that applies:

| Order | State | When |
|---|---|---|
| 1 | 0, booting | No hello from the vision board yet |
| 2 | 5, paused | Overheating or an aiming stream |
| 3 | 6, camera error | No accepted FRAME for 1 s |
| 4 | 1, no face | No usable face |
| 5 | 2, calibrating | A face, but no provisional center |
| 6 | 4, limited | A face, and `aim_state` 2 |
| 7 | 3, monitoring | Everything else, including head-only mode |

During a camera stall, a running critical keeps its stand-down clock.

## Thresholds and sources

The source codes are the same as in the `sources` block of `dms/config_default.json`: S is a published source, T is tuned or measured in gaze-deploy (the runtime that this engine is ported from), D is a design choice, and C is set by the DashPal architecture ([background](rewrite/ARCHITECTURE.md)). For quotes and evidence, see [`docs/THRESHOLDS.md`](THRESHOLDS.md).

| Threshold | Value | Source |
|---|---|---|
| Gaze outlier guard | Median of the last 3 frames, within 0.6 s | D |
| Gaze hold on frames without the gaze model | 0.25 s | D |
| Provisional center | 30 s of face time | T and C |
| Learning speed gate | On at 20 km/h, off after 2 s below 15 km/h, on at unknown speed | C |
| Head-only fallback | After 30 s of face time with under 30 s of readable eyes. Hand-over at 30 s of decayed readable-eye time, with the head within 18 degrees. | C and D |
| Histogram | 1 degree bins, ±60 degrees, 4 degree blur | D |
| Memory | Long 120 s, short 20 s | T |
| Center refinement | Median within 8 degrees of the peak | C (Victor et al. 2005 cited, not verified) |
| Head-motion gate | 30 degrees per second | C, value D |
| Camera bump | 6 degrees for 5 s, 10 s of data, ray 2.5 degrees or half the gaze shift | T and D |
| Young center | 120 s of face time, shift held 20 s | T |
| Gap check | After 10 s away, collect 20 s, 6 degrees | D |
| Gaze zone | 20 / 20 / 15 / 30 true degrees (left / right / up / down) | C (left, right, up), down with the fused channel |
| Gaze gain | 0.69 / 0.69 / 0.412 / 0.2667 | Measured on PC replays, up T |
| Noise floor | 3 x 2.326 degrees sideways, 3 x 1.62 degrees vertically | D, noise T |
| Head zone | 30 / 30 / 20 / 30 degrees | T, up measured on PC replays |
| Zone hysteresis | 0 | D |
| Fused down channel | Over 18 degrees. Lid term 40 x (closure - 0.15), closure part at most 0.40, minimum over 0.4 s. | Measured on PC replays |
| Face lost after a turn | Turn 10 degrees and rise 5 degrees in 1 s, or 30 degrees at the loss. Ray at most max(4 degrees, 0.5 x head movement). | T and D |
| Away latch | On-road evidence 0.3 s, leak 0.25 | D |
| Face-lost condition | 2 s | D |
| Long glance, left and right | 3.5 s to 20 degrees, 2.0 s at 60 degrees, floor 1.5 s | C and D [S: EU 2023/2590 3.5 s, Euro NCAP 3-4 s, NHTSA 2013 2.0 s] |
| Long glance, up | 3.5 s | D |
| Long glance, down | 2.0 s to 25 degrees, 1.5 s from 35 degrees | S and D (NHTSA 2013, Klauer et al. 2006) |
| Long glance, below 50 km/h | +1.0 s | C [S: EU 2023/2590 allows 6 s at 20-50 km/h] |
| Speed gate | On at 20 km/h, off after 2 s below 15 km/h | S (EU 2023/2590, 20 km/h), off rule C |
| Blip tolerance | 0.3 s | D [S: EU 2023/2590, at least 50 ms] |
| VATS | 10 s in 30 s | S (Euro NCAP v1.2 1.2.2) |
| VATS clear | 2 s on the road | D |
| VATS radius | 1.5 | C, downward at any radius D |
| Glance log | 2.0 s | C [S: Klauer et al. 2006] |
| No return after a warning | clamp(2.0 x T / 1.5, 2.0, 3.0) s | C, 3 s maximum S (Euro NCAP v1.2 1.3.5) |
| Return to the road | 0.3 s | D |
| Open level | 0.7 quantile of 120 s of EAR | T |
| Closure start and end | Relative closure 0.45 and 0.36 | T |
| Low-camera compensation | k = clamp(1 - 0.017 x max(0, median pitch - 12), 0.6, 1) | D |
| Microsleep | 1.5 s | C [S: Euro NCAP v1.2 1.3.3, 1-2 s] |
| Sleep | 3.0 s | S (Euro NCAP v1.2 1.3.4) |
| Eyes-closed escalation | 6.0 s, never suspended | S (Euro NCAP v1.2 1.3.5), no suspension D |
| Closure-alert arming | 30 s of EAR samples (151 samples) | C |
| Open level learned again | After 10 s without a face, or a forced recalibration | D |
| Closure gap bridge | 1.0 s | D |
| Head drop | 12 degrees, first 0.4 s of a closure, exit 6 degrees, 10 s maximum | T and D |
| Look-down gaze | 8.0 model degrees, at most 2 s old, relative closure under 0.3 | D and T |
| Head down at the start of a closure | 30 degrees | C |
| Non-frontal head | Yaw over 45 degrees | C, value D |
| PERCLOS advisory | Relative closure 0.45 for 15% of 60 s, or 12% with 3 yawns in 15 minutes | C, measure and yawn rule D |
| Yawn | Mouth ratio above 0.6 for 3 s | C (GB/T 41797-2022 cited, not verified) |
| Alert state hold | 1 s | D |
| Limited view | 2 s | D |
| Critical | Step 2 s (1.5 s after no return), 4 levels, clear 1 s, stand-down 30 s | C |
| No return after a closure alert | 3 s | S (Euro NCAP v1.2 1.3.5) |
| Warning length | 10 s | C |
| Repeats | Advisory once per 10 minutes, LONG_GLANCE 15 s, VATS 30 s after a glance | C |
| Car moving (aim watch) | 10 km/h for 3 s with 3 readings, or 6 s. Unknown speed 3 s. | C |
| Aim watch | Bad under 0.50, good from 0.60, head 15 degrees, 120 s each way | C |
| Clip band | Gray 0.02, yellow 0.06 / 0.25 / 0.35, red 0.25 / 0.40 / 0.50 (sides / top / bottom) | T (`docs/CLIP_BENCH.md`) |
| Re-aim level | Share 0.5, margin 0.05 | D |
| Camera stall | 1 s | C |

## Reference mode

The engine is a port of the gaze-deploy runtime. `dms.config.reference_mode()` switches the DashPal adaptations off, and the engine then reproduces gaze-deploy's `DriverMonitor` on recorded streams. The main differences are as follows:

| Area | DashPal | Reference mode |
|---|---|---|
| Outlier guard | 3 frames within 0.6 s | Every frame of the last 0.15 s |
| Center refinement | Median within 8 degrees, with the head-motion gate and the learning speed gate | Centroid within 5 degrees, no gates |
| Head-only fallback | On | Off |
| Gaze and head zones | 20 / 20 / 15 / 30 and 30 / 30 / 20 / 30 degrees | 30 degrees each way |
| Gaze gain | 0.69 / 0.69 / 0.412 / 0.2667 | 0.692 / 0.692 / 0.412 / 0.454 |
| Zone hysteresis | 0 | 10% |
| Glance limit | By deviation | 3.0 s for left, right, and up, 2.0 s for down |
| Fused down channel, away latch, ray test, far-head rule | On | Off |
| VATS | Radius rule, clears after 2 s | Every off-road frame, clears after 1 s |
| No return after a warning | 2-3 s by deviation, a return needs 0.3 s | 3 s, any on-road frame is a return |
| Microsleep | 1.5 s | 1.0 s |
| Closure suspension, arming, open-level relearning, gap bridge, low-camera compensation | On | Off |

The glance log, the PERCLOS advisory, yawns, the output adapter, the aim watch, and STATUS exist only in DashPal.

DashPal also fixes one fault: VATS clears only below 10 s minus a small tolerance (`decision.vats_clear_margin_s`). Without the tolerance, a window that holds exactly 10.0 s of off-road time can start and stop VATS on every frame.

## C engine

`firmware/components/dms_engine/` has the same rules and outputs as `dms/`. `tools/gen_dms_engine_config.py` generates its configuration from `dms/config_default.json`, and the control board always runs these built-in values. After you change the JSON file, regenerate the configuration:

```
.venv/bin/python tools/gen_dms_engine_config.py
```

**Memory.** The engine never allocates memory. Its state is one structure of 1,513,200 bytes, which belongs in PSRAM. The buffers are sized for at most 30 frames per second. The deepest call chain needs 6,784 bytes of stack (compiler call graph, `tools/dms_engine_stack.py --xtensa`), and the control board app gives the engine task 16 KB.

**Precision.** Times, timers, sums, and the per-frame geometry use double precision. The histogram blur uses float32, and the engine checks the bins near the peak again in double precision. The ESP32-S3 has no double-precision hardware, so the ESP-IDF build also runs three once-per-second loops in float32 (`DMS_ENGINE_FAST_GEOMETRY=1`).

**Parity.** With `DMS_ENGINE_NP_ROUNDING=1` on a PC, the C engine must match `dms/` on every output field of every recorded frame. The board's arithmetic rounds differently, so `tests/test_engine4_c_parity.py` checks it against these limits:

- The same events in the same order on every stream, with at most 2 in 1,000 events one frame away
- At most 1 in 10,000 frames with a different state
- `glance_s` and `vats_s` within 2.0 s

The largest differences come from the first sample of a calibration. That sample sits on the corner of four histogram bins, so rounding decides which bin it lands in.

**Processing time.** The following figures are estimates from operation counts (`tools/engine_c_cost.py`), not board measurements. With the float32 loops, one step takes about 2.7 ms on average at 15 frames per second. The slowest step, the once-per-second center update with full buffers, takes about 41 ms. PSRAM access adds about 69 ms to that step, at an assumed 40 MB/s.

## Test the engine

From the repository root, run the engine tests:

```
.venv/bin/python -m pytest -q tests/test_engine4_*.py
```

| Test file in `tests/` | What it checks |
|---|---|
| `test_engine4_timers.py`, `test_engine4_curve.py` | Glance limits, the speed gate, VATS, and the no-return escalation |
| `test_engine4_phase2.py` | The zone, the fused down channel, face loss after a turn, the away latch, and the low-camera compensation |
| `test_engine4_drowsy.py`, `test_engine4_headdrop.py`, `test_engine4_lookdown.py` | Closure timers, arming, PERCLOS, yawns, and the look-down rules |
| `test_engine4_headfallback.py` | The head-only fallback |
| `test_engine4_adapter.py`, `test_engine4_clip.py` | Events, sounds, STATUS, the clip band, and the aim watch |
| `test_engine4_robustness.py`, `test_engine4_audit.py`, `test_engine4_fps.py` | Ticks, pauses, bad input, lost frames, and the frame rate |
| `test_engine4_c_scenarios.py`, `test_engine4_c_parity.py`, `test_engine4_c_stack.py` | The C engine: the same scenarios, parity with `dms/`, and stack use |
| `test_engine4_equivalence.py` | Reference mode against gaze-deploy |

The recorded-stream tests need streams in `build_engine/streams/`, which isn't in the repository. `tools/engine_streams.py` creates them from a gaze-deploy checkout. Without the streams, `tests/test_engine4_c_parity.py` skips its recorded-stream tests, `tests/test_engine4_equivalence.py` skips its test, and the two `RecordedDrives` tests in `tests/test_xiao_sim.py` fail. To replay the streams through the engine and count alerts, use `tools/engine_replay.py`.
