# Eye-centred calibration and re-aim reminders: design

Firmware 3.6 (dms-core 3.6) and the RoadWise app (`RoadWise-V2`, branch `V2`).

## Intent

Two improvements to how DashPal learns and keeps a good view of the driver.

1. **Eye-centred calibration.** Today the calibration learns "straight ahead" as the most
   frequent gaze direction alone. A second, independent signal makes it more robust: a driver
   looking at the road holds the eyes near the middle of the eye openings, with the head facing
   the same way. Glances at mirrors, the cluster or a phone usually turn the eyes in the head
   first. The landmarks are turned back into the head's own frame using the head pose (the
   existing landmark pose solve, standing in for PnP), and the pupil's position inside each eye
   says whether the eyes are centred. Eye-centred gaze samples count more, and a second
   estimate from the eye-centred samples alone settles disagreements.
2. **Re-aim reminders.** When the camera stays badly placed (face near an edge, too small,
   at a steep angle, rolled, or out of view while the car moves) for a while, the dashcam
   flags "camera needs adjusting". The app shows a yellow DashPal dot on the driving screen,
   a reminder card on Home, and an indicator on the Recalibrate row of Settings › DashPal.
   Tapping the reminder or Recalibrate opens the live camera picture from setup, now
   available to an already-paired phone, so the driver can re-aim. When the picture closes,
   the dashcam recalibrates.

## Goals

- The calibration's road centre is chosen with both signals: gaze-direction frequency and
  eyes centred in the head.
- Readiness timing stays as today: the 60 s standard pass and the 55 s guaranteed pass are
  unchanged. Only the 20 s early pass is held back when the two estimates disagree.
- The dashcam detects lasting bad placement on its own and tells the phone.
- The alert for it is an ordinary advisory. It follows every existing rule: phone/buzzer
  routing, "Also beep on DashPal", the phone's ability to play, mute, shadow mode and the
  advisory repeat limit.
- The driver can re-aim from the app at any time the car is stopped, not only during setup.

## Non-goals

- No change to how the driving screen is used: the dot is display only and cannot be tapped
  to adjust.
- No new pose solver with camera intrinsics. The OV3660 focal length is not measured, and
  the existing Procrustes head rotation is the pose used.
- No link-version bump. Link v3 stays, and every protocol change is additive.
- The committed release images (3.3) are untouched.

## Anti-goals (failure even if it "works")

- A change that alters events on existing recorded streams other than the new calibration
  logic's intended effect. The C and Python engines must stay event-for-event identical
  (parity tests).
- The camera picture reaching anything but the phone that asked for it, or being stored
  anywhere.
- A re-aim nag that fires in normal driving with a well-placed camera.
- Breaking first-time setup, pairing, or existing alert routing.

## Part A: eye-centred calibration (engine, Python + C twins)

### New per-frame inputs

`FrameInput` / `dms_input_t` gain four fields, appended at the end (after `scene_luma`), so
older feature CSVs still load (missing columns read as NaN). The board's `features.csv`, the
HIL host and the parity streams carry them too:

| field | meaning |
|---|---|
| `iris_x` | the pupils' horizontal offset in the head frame, eye widths, + toward image right |
| `iris_y` | the pupils' vertical offset in the head frame, eye widths, + down |
| `aim_place` | the placement score 0..1 for this frame (Part B), NaN with no face |
| `aim_limit` | which part set `aim_place`: 0 frame, 1 size, 2 angle, 3 roll (ties go to the earlier one); NaN with no face |

**How `iris_x`, `iris_y` are computed (front end, `features.extract` and `dms_frontend.c`):**

1. Take the weak3d cloud and the head rotation `R` (`head_rotation`, already computed for head
   pose).
2. Rotate every needed point into the head frame: `p_head = R^T (p - centroid)`, where the
   centroid is that of the Procrustes basis points.
3. For each eye: corners a, b (right 33/133, left 263/362) and the iris centre (468 / 473).
   Let `u` = the corners' axis (x, y in the head frame) and `w = |u|`. The offset along `u` and
   along its normal, divided by `w`, is measured from the corners' midpoint. The left eye's
   signs are flipped, so + is image right and down for both eyes (the same convention as
   `iris_x_in_eye`).
4. Average the readable eyes (`vis` ≥ 0.5). With no readable eye, both are NaN.

### Use in the calibration

The calibration samples (`samples` and the re-anchor `win`) gain `iris_x`, `iris_y`: 6 values
per sample become 8. A new function `road_mode(samples)` chooses the road centre in `_check`,
`_stable`, `_confirm` and `_recheck`.

The order is fixed. The phone/lap guard (`_candidates`) runs exactly as today: on today's plain
`histogram_mode` of all the samples, choosing the candidate set (all the samples, or the upper
cluster). `road_mode` then runs on the set the guard chose, and its result is the mode used from
there on: the pass tests, the centre, the head pose and EAR medians, and `_stable`'s comparison.
`_stable` compares the halves' `road_mode` results with that mode. So per check there is the
guard's plain histogram as today, plus at most two histograms per `road_mode` call (weighted
and eyes-only), for the full set and each half.

`road_mode`:

1. **Eyes-centred samples.** Among samples with finite `iris_x` / `iris_y` (at least
   `eyes_min_samples` = 10 of them), take the medians `mx`, `my`. A sample is eyes-centred
   when `|iris_x - mx| <= eyes_centred_x` (0.06) and `|iris_y - my| <= eyes_centred_y` (0.05).
   The driver's own median absorbs model bias and anatomy. Since most frames look at the road,
   it is the eyes' road position.
2. **Weighted mode.** The same 2-D histogram mode as today, except an eyes-centred sample adds
   `eyes_weight` (2.0) to its bin and to the refinement mean, and every other sample adds 1.
   The `fraction` and `radius` stay sample counts (unweighted), so the readiness thresholds
   keep their meaning.
3. **Eyes-only mode.** When the eyes-centred samples number at least
   `max(eyes_min_samples, eyes_min_share × n)` (share 0.25), take their own unweighted mode.
   If that mode's own fraction is ≥ `confidence_fraction` (0.7), and it lies more than
   `eyes_agree_deg` (4°) from the weighted mode, the eyes-only mode wins. The centre moves
   there, `fraction` / `radius` are recomputed around it over all samples, and the result is
   marked `eyes_override`.
4. **Readiness.** `_check` refuses the early pass (`min_collect_s` path, not deadline-driven)
   while `eyes_override` is set. The standard 60 s pass, the deadline pass and the forced
   tentative pass behave as today on the chosen centre.

Without iris data (old CSVs, eyes unreadable), every sample weighs 1 and nothing overrides.
The result is then bit-for-bit today's calibration, which parity tests can pin.

New `calibration.*` settings: `eyes_weight`, `eyes_centred_x`, `eyes_centred_y`,
`eyes_min_samples`, `eyes_min_share`, `eyes_agree_deg`. They go through `gen_config_header.py`
like every setting. `eyes_weight` 1 turns the feature off.

Memory: the two sample rings grow by 2 doubles × 1800 × 2 ≈ 58 KB in PSRAM. CPU: up to five
more histograms per calibration check (once a second while calibrating, every 15 s after).
Measure on the board.

## Part B: re-aim detection (engine)

### Placement score per frame (`aim_place`)

The front end computes `dms_aim_score` / `aim_score` on every face frame (it already has the
landmarks, the IOD and the head pose). `aim_place` is the minimum of its frame, size, angle and
roll parts. Light is excluded: a dark cabin is not fixed by moving the camera. It is NaN with
no face. The thresholds are the existing `aim.*` settings.

### The aim watch (`dms/aim_watch.py`, C in the engine)

It runs every engine step after calibration and alerts. Inputs per frame:

- **Observed good / bad frame:** a face in view (quality not LOST), not another face, and
  learning allowed (`calib_ok`: ≥ 20 km/h with a known speed, any speed without). The head
  must also lie within `aim.watch_head_deg` (15°) of the resting head pose, when one is known.
  With no resting pose yet, this head check is skipped and the frame still counts. Such a frame
  is **bad** when `aim_place` < `aim.watch_bad_score` (0.50), **good** when `aim_place` ≥
  `aim.watch_ok_score` (0.60), and **neutral** in between. These thresholds are the user's
  choice: `docs/AIM_LIMITS.md` shows reliable off-axis mounts (the camera ~40° to the side)
  scoring 0.55–0.65 while the driver looks ahead, and no unreliable placement reaching 0.60.
  Only a clearly bad view raises the flag, and an acceptable off-axis mount can clear it.
- **No face while moving:** the engine's armed no-face state (absence ≥ 4 s) while the phone
  reports the car moving counts as a **bad** frame ("face not visible").
- Anything else is not observed: no change.

Two leaky buckets, in seconds:

- `bad_s`: + dt on a bad frame, − dt on a good or neutral observed frame, clamped to
  [0, `aim.watch_raise_s`] (120 s).
- `good_s`: + dt on a good frame, − dt on a bad frame, no change on neutral, clamped to
  [0, `aim.watch_clear_s`] (120 s).

State `aim_state`: 0 undecided, 1 placement good, 2 needs re-aim. It becomes 2 when `bad_s`
reaches `watch_raise_s`, and 1 when `good_s` reaches `watch_clear_s`. It changes only on those
crossings. On the step it becomes 2, the engine emits `CAMERA_AIM`.

The watch restarts (buckets 0, state 0) on trip reset, driver change and any recalibration:
BOOT hold, `calib`, the app, and the end of an aiming stream.

### The event `CAMERA_AIM`

- Appended event id 32, tier 1 advisory, sound "chime". The value is the bucket at the raise.
  The detail is the part (`aim_limit`) that limited the most bad seconds while the bucket
  filled: `frame`, `size`, `angle`, `roll` or `no_face`. The detail stays in the logs; over
  Bluetooth the EVENT detail byte is 0, as for every detail text without a code.
- The alert manager treats it like any advisory: the 10-min advisory repeat limit, silent
  under a critical alert, mute and shadow mode honoured. Two exceptions:
  - It joins `PRE_READY_AUDIBLE` and `WARMUP_AUDIBLE`, since it needs no gaze calibration.
    A camera so badly aimed that calibration never passes must still be able to say so.
  - It is exempt from the "no tier-1/2 alert starts while the face is out of view" rule, like
    `FACE_LOST`. A camera aimed away never sees the face.
- On the board it is a `SOUND_CHIME` one-shot, and to the phone ALERT sound 5 (chime). Both
  come from the existing mapping: no firmware sound change.
- `EngineOutput` / `dms_output_t` gain `aim_state`.

Message line (`MESSAGE`): "DashPal's camera needs adjusting. Re-aim it when you stop."

## Part C: firmware glue and Bluetooth (link v3, additive)

### The flag, kept across power cycles

- The firmware holds `aim_needed` in NVS (namespace of its own, one u8). It is read at boot,
  set when the engine's `aim_state` turns 2, and cleared when it turns 1 or when an aiming
  stream that was on stops (below). It is written only on a change. This is about the
  camera, not the driver, so it is the one thing that persists between drives.
- STATUS `flags` bit 7 = `aim_needed`. It is sent on change like the other flags, so the
  phone sees it at once and on every STATUS.
- The `status` console line (USB) reports `aim_needed` and the watch (`aim_state`, `bad_s`,
  `good_s`).

### Aiming from a paired phone (re-aim stream)

COMMAND 10 arg 1 (start) is now also accepted from a **paired** phone: an authenticated link
that is not a setup hold's provisional phone, while no setup hold is live. The stream records
its kind (setup / re-aim) at its start.

| gate | setup stream (unchanged) | re-aim stream |
|---|---|---|
| not_allowed | not the hold's link, or a command-window hold | the link is provisional, or a setup hold is live (one starting stops a re-aim stream with this reason) |
| hold_ended | the hold ended | never |
| mtu, no_state, drive, moving, budget, busy, camera, memory | as today | the same, in the same order |

- `left_s` for a re-aim stream = the aiming budget left (no hold limit).
- The 10-minute aiming budget per power-on is shared by both kinds, and the same presses and
  `ble pair` give time back.
- The LED's dash-dot pattern and the privacy rules are unchanged (zeroed buffers, nothing
  logged).
- VIEW notifications go to the streaming connection whatever its kind.

**Privacy cue (the user's choice):** every time a re-aim stream starts, the dashcam plays a
short system sound, "camera view" (two short pips, both buzzer variants), as well as its
dash-dot LED pattern. Nobody can watch the cabin from a paired phone unnoticed. Like the
identify and paired sounds, it plays even when muted or in shadow mode, and it is never routed
to a phone. Setup streams start right after the paired chime, at the dashcam, and get no extra
sound.

**When any aiming stream stops** (any reason, setup or re-aim, once it was on), the firmware:

1. Recalibrates through the same path as COMMAND 2 (`serial_io_inject(CMD_CALIB)`), since the
   camera may have moved.
2. Clears `aim_needed` (NVS and STATUS). The driver has looked at the view. If the placement
   is still clearly bad, the watch, restarted by the recalibration, raises it again after its
   2 minutes.

Old app versions never send start outside setup, so nothing changes for them. A new app
facing firmware older than 3.6 (DIS revision below "dms-core 3.6") falls back: Recalibrate
just sends COMMAND 2, and the reminder never appears (bit 7 is 0 there).

### Version

Firmware 3.6, engine dms-core 3.6: INFO `fw_minor` 6, DIS "dms-core 3.6", and every place
that names 3.5. Link version 3 stays.

### Bluetooth simulator

`firmware/host/ble_sim.c`: its `STATE` line accepts bit 7, and the re-aim gates run there
through the shared `ble_view.c` / `ble_link.c`, so the app's e2e tests can drive them.

## Part D: RoadWise app (`RoadWise-V2`, branch `V2`)

### Protocol and link

- `protocol.ts`: `STATUS_FLAG.REAIM = 1 << 7`; `EVENT_NAMES[32] = 'CAMERA_AIM'`. It is stored,
  never scored, through the existing path.
- `PROTOCOL.md` (the app's copy): the same additions as BLE_PROTOCOL.md.
- Transport: the paired connection subscribes to `VIEW` too. VIEW notifications are opened
  with the paired session's `openView` and handed to a paired-view listener, mirroring the
  setup path's privacy shape (no logging, no reporting).
- Link: AIM and VIEW_STATE frames on the paired link go to listeners the re-aim flow
  registers. They are ignored when none is registered.

### The "needs adjusting" flag in the app

- Runtime state gains `reaim: boolean`, mirrored from STATUS bit 7 on every STATUS of the
  paired dashcam. It is persisted in the app's settings store per dashcam, so Home still shows
  the reminder when the dashcam is off. It is cleared when the dashcam is forgotten or another
  one is paired.

### Driving screen

- The DashPal chip's dot is yellow (`palette.minor`) whenever `reaim` is set and the dot would
  otherwise be green (connected) or grey (not connected). Red (needs the driver to act on the
  link) still wins. It is display only. The user asked for yellow; DESIGN.md / PRODUCT.md
  currently reserve yellow on the HUD for the minor tier and the weather banner, and they and
  the HUD test that asserts it are updated to allow this one use.

### Home

- A new DashPal action card in Home's DashPal slot (`HomeDashpal`, next to the new-phone and
  pair cards), shown when paired and `reaim` is set. It is hidden while a drive records (the
  slot already is).
  - Copy: "Adjust DashPal's camera". Subline: "It can't see you well. Tap to re-aim it."
  - Tap → `router.push({ pathname: '/settings/dashcam', params: { aim: '1' } })`.
  - No dismiss: it goes away when the flag clears.

### Settings › DashPal

- The Recalibrate row opens the **re-aim sheet**. When `reaim` is set, it carries a yellow dot
  and the caption "Camera needs adjusting".
- The screen opens the sheet by itself when reached with `aim=1`.
- With firmware older than 3.6, Recalibrate keeps today's behaviour (COMMAND 2 only).

### The re-aim sheet (`ReaimSheet`, flow `reaim.ts`)

- A modal sheet with the same live picture as setup (`AimView`: the mirror, the border, the
  "Good position" pill, the hint line), a status line, and "Done". Screen capture is blocked
  while it shows, as in setup.
- **Flow:** subscribe to the paired VIEW and send COMMAND 10 arg 1. While open, the app keeps
  STATE going at least every 900 ms (the `no_state` gate), as setup does. Starting, stall
  (4 s / 3 s), retry and give-up (15 s) follow the setup's constants.
- **Refusals** show plain text from the VIEW_STATE reason:
  - drive / moving: "Stop the car to adjust the camera."
  - budget: "Camera view time is used up. Press DashPal's button 5 times for 10 more
    minutes."
  - busy: "Another phone or the USB viewer is using the camera view."
  - camera: "DashPal's camera isn't ready."
  - not_allowed: "Another phone is setting up DashPal."
  - not connected: "Connect to DashPal first: turn the car on and keep RoadWise open."
  
  Retryable reasons offer "Try again".
- **Done / close:** COMMAND 10 arg 0, unsubscribe, buffers wiped. The firmware then
  recalibrates and clears the flag. If no stream ever started (refused, not connected), Done
  sends COMMAND 2, so "Recalibrate" still recalibrates.
- Leaving the app's foreground stops the stream; coming back restarts it, as in setup.

### Tests

- Unit: protocol (bit 7, event 32), link routing of AIM/VIEW_STATE, transport paired VIEW,
  the reaim flow (start, refusals, stall, done/close, COMMAND 2 fallback, old firmware), the
  runtime flag mirroring and persistence, the HUD dot, the Home card and navigation, the
  Settings row, and the privacy checks extended to the new files.
- e2e against `ble_sim`: a paired phone streams outside setup; it is refused while a drive is
  active; a setup hold stops it; bit 7 reaches the phone.

## Part E: verification

- **Eye-centred calibration evidence (the user's bar):** replay the 75 Look Both Ways
  sessions (28 drivers, `tools/lbw_replay_eval.py`, which has real iris landmarks and labelled
  gaze) before and after. Tune `eyes_*` on them, keeping 0.06 / 0.05 / 2.0 / 0.25 / 4° as the
  starting points. Report time to ready, centre error at session end, tracking error and
  nuisance alerts. `eyes_weight` ships at 2 (on) only if none of these is worse than today.
  Otherwise the code ships with `eyes_weight` 1 (off, identical to today) and the numbers are
  reported. Before tuning, check the head-frame pupil offsets themselves on LBW: their spread
  on road-labelled frames, and their swing on off-road glances.
- Python: the full `pytest` suite, including C↔Python parity (core, front end, aim), with new
  parity streams that carry iris and placement inputs. New tests cover `road_mode`, the aim
  watch, the CAMERA_AIM gating and BLE view kinds.
- Firmware: build (WSL ESP-IDF), flash to the board on COM3, then live checks with the user in
  front of the camera:
  - The pupil offsets are steady when looking ahead and swing on eye-only glances (logged over
    USB). This confirms or tunes `eyes_centred_x/y`.
  - Calibration still becomes ready.
  - The frame rate is unchanged within noise.
  - Shrinking or covering the face view raises the flag (shortened `aim.watch_*` settings for
    the test), and the STATUS bit and NVS persistence survive a reboot.
- App: `npm test`, `npm run typecheck`, `npm run lint`, and the e2e suite against the rebuilt
  simulator.

## Documentation

- Firmware repo:
  - `PROD_SPEC.md` (calibration, detection table, outputs, Bluetooth, settings, limits,
    version). It is a local, untracked file and stays out of git (the user's choice). Then copy
    it to the brain's `raw/dashpal/features.md` and ingest it.
  - `docs/BLE_PROTOCOL.md` §1's privacy promise is rewritten. The picture goes to the phone
    mid-setup, or to a paired phone while no phone reports a drive or motion, always with the
    LED pattern and, for a paired phone, the "camera view" sound. The "Not covered" list gains
    this: a phone paired unseen in an open window can open the view while the car is stopped,
    or while it drives if it is the only phone and reports no speed. The sound and the LED show
    it, and 10 presses forget every phone.
  - `docs/BLE_PROTOCOL.md`, `docs/DESIGN.md`, `docs/AIM_LIMITS.md` (the watch's use of the
    score), the board README (console, version), and `docs/HARDWARE_VALIDATION.md` (re-aim
    and eye-centred checks).
- App repo: `PRODUCT.md` (local, never committed). Then copy it to the brain's
  `raw/app/product-spec.md` and ingest it. Also `DESIGN.md` (local) and
  `src/dashcam/PROTOCOL.md` (tracked).

## Left to the builder

- Internal naming, file split inside each repo, and exact copy wording, within the meaning
  above.
- Whether the re-aim flow shares helpers with `setup.ts`. `setup.ts` itself is not refactored,
  to keep first-time setup untouched.
- Exact parity-stream construction and test layout.
