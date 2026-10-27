# Fatigue alert verification

How to prove, end to end, that a fatigue alert does what PROD_SPEC.md section 4 says: the automated
tests that run without hardware, then the board-and-phone checklist for what only hardware can show.
A missed alert (no sound where one is due, or no log entry) is a bug: record it in the result table at
the end with the clip / trip directory and the console lines.

## What should happen

| fatigue score | event | tier | sound | events.jsonl | summary.json | clip | phone |
|---|---|---|---|---|---|---|---|
| 40–59 | `FATIGUE_EARLY` (once per 20 min) | 1 | none, on purpose | yes, `audible` false | `events` | no | EVENT ev 8, tier 1, not audible; never an ALERT |
| 60–79, or a microsleep in the last 15 min | `FATIGUE_DROWSY` (on entry, then every 5 min) | 2 | drowsy sound for 3 s | yes, `audible` true, `clip` true | `events` and `audible` | yes | EVENT ev 6, `tier_aud` 0x82; ALERT sound 2 (drowsy) |
| ≥ 80, or two microsleeps within 10 min | `FATIGUE_SEVERE` (on entry, then every 2 min) | 2 | drowsy sound for 3 s | yes, `audible` true, `clip` true | `events` and `audible` | yes | EVENT ev 7, `tier_aud` 0x82; ALERT sound 2 |

- **40–59 is silent by design.** `FATIGUE_EARLY` is in the engine's log-only set (`dms/alerts.py`
  `LOG_ONLY`, `dms/alert_manager.py`, C `dms_core_alerts.c`), and `alert_sounds_chimes()` refuses it
  (`main/alert_sounds.c`). PROD_SPEC.md section 4 and Limits say the same. Hearing nothing at 40–59 is
  a pass, not a miss.
- **Where the sound plays:** with a connected phone that can play (sound allowed, not on a call, the
  media volume at least a quarter, no headphones; RoadWise in front, in the background or the screen
  locked), the phone plays `dp_drowsy` and the buzzer stays silent. With no phone connected, or one
  that cannot play, the buzzer plays the drowsy staccato (`device.alert_sounds` 1, the default) or the
  warning double beep (`alert_sounds` 0). With "Also beep on DashPal", both play.
- **When it may sound:** like every advisory and warning, only while alerts may sound at the current
  speed: always with no speed source (no phone, or a phone with no recording drive / no good GPS
  fix), and from 20 km/h with the phone's speed. At a known speed under 20 km/h (for example parked
  with a drive recording) the event is logged with `audible` false and nothing sounds: that is not a
  miss.
- **The score is computed once a minute** and is active once detection is ready (calibrated). Until a
  personal baseline is learned (10 min of driving) it is measured against population baselines.

## Automated tests (no board)

Run from WSL (`.venv/bin/python -m pytest -q -p no:cacheprovider <files>`):

| claim | test |
|---|---|
| 5a: score ≥ 60 → audible tier-2 EVENT, the drowsy sound on the phone for 3 s (buzzer gated, never joined, ALERT_STOP at 3 s); a phone that cannot play: the buzzer plays it | `tests/test_link_engine.py` `FatigueToPhone.test_drowsy_warning_goes_to_the_phone`, `test_drowsy_warning_when_the_phone_cannot_play_plays_on_the_buzzer` |
| 5a: 40–59 → silent tier-1 EVENT, never an ALERT or the buzzer | `FatigueToPhone.test_early_fatigue_is_logged_and_silent`; `tests/test_engine.py` `test_drowsy_blinking_reaches_the_drowsy_warning_at_every_frame_rate`; `tests/test_fw_pure.py` (FATIGUE_EARLY never chimes) |
| 5a: the score and the alerts are the same in Python and C | `tests/test_c_core_parity.py` (fatigue_rise, fatigue_early, drowsy_blinking streams) |
| 5b: the events.jsonl line (type, tier, audible, clip, t, t_start, value, unix) and the summary.json counts, from the firmware's own `trip_log.c` | `tests/test_fw_trip_log.py` |
| 5b: Drowsy and Severe ask for a clip, Early does not | `FatigueToPhone.test_clip_flags`; `tests/test_fw_trip_log.py` |
| 5c: every EVENT has a seq; RESUME re-sends the fatigue EVENT once with the same seq | `FatigueToPhone.test_resume_replays_the_fatigue_event_once_with_its_seq`; `tests/test_ble_link.py` `test_replay_exactly_once_across_reconnects` |
| 5c: the phone stores each event once | app: `src/dashcam/__tests__/store.test.ts`, `src/dashcam/__e2e__/events.e2e.ts` (`DASHPAL_E2E_REQUIRED=1 npm run e2e:dashpal`) |
| 5d: drowsiness deductions (MICROSLEEP / SLEEP / UNRESPONSIVE eyes_closed only; fatigue events are stored, never scored) | app: `src/core/engine/__tests__/finalizeDashcam.test.ts`, `src/dashcam/__tests__/facts.test.ts`, `packages/scoring/__tests__/drive.test.ts` |
| 5e: the covered-yawn rule (head back ≥ 10°, openness 0.2–0.6, mouth not open, 2 s → YAWN 0.5 `covered`; 1.9 s or talking → nothing) | `tests/test_engine.py` `test_covered_yawn`; C parity streams `covered_yawn*` |
| 5e: real faces (100-Driver, seconds-long clips) | `python tools/d100_fatigue_eval.py` → `artifacts/d100_fatigue_eval.json` |

## Board and phone checklist

### Setup

1. Board: XIAO ESP32S3 Sense with firmware 3.6, KY-012 buzzer wired, USB to a laptop with this
   repository. Check: `python tools/dms_device.py stats` (buzzer pin, storage mounted, not muted) and
   `python tools/dms_device.py beep` (every rhythm plays; note the "drowsy" staccato).
2. Settings at their defaults for these checks: `python tools/dms_device.py config` shows no
   `alerts.*`, `fatigue.*` or `device.clips` overrides (`unset` them, then `reboot`).
3. Phone: a RoadWise development build paired with this DashPal (Settings › DashPal shows it
   connected). Sound on, not on a call, "Also beep on DashPal" off unless a step says otherwise.
4. Clear old data you do not need: `python tools/dms_device.py ls dms`, then `rm dms/trip_NNNN` for old
   trips (the current trip is protected). Note the current trip directory: it is where this session's
   files land.
5. In a second terminal, keep `python tools/dms_device.py monitor --events` running. Each event line
   reads `{"event":"FATIGUE_DROWSY","t":..,"tier":2,"audible":1,"clip":1,...}`.
6. Mount the camera on the tester's face as in a car, good light, and let it calibrate (the LED / the
   app's chip show monitoring; a `CALIBRATED` event line).

**Safety:** the eye closures below are staged on a bench or parked. Never ask a driver to close their
eyes or act drowsy while driving. Where a step needs a moving car (5d), the DashPal is aimed at the
front passenger, who stages the closures, while someone else drives.

### 5a. Sound tiers

Two ways to raise the level; use both.

- **A. The score (pure fatigue).** After `CALIBRATED`, close the eyes fully for about 0.6 s every
  2.4 s (a metronome at 25 bpm helps), for 3–4 minutes. This is the `drowsy_blinking` stream of the
  automated tests: there the score passes 40–59 about 40 s in and ≥ 60 about 100 s in. Watch the
  per-frame `fatigue` field (`python tools/dms_device.py monitor` without `--events`) climb once a
  minute.
- **B. A microsleep.** Close the eyes for 1.5 s once: `MICROSLEEP` (critical: the wake alarm) and, at
  the same moment, `FATIGUE_DROWSY` (a microsleep holds the level at Drowsy for 15 min). A second
  1.5-s closure within 10 min gives `REPEAT_MICROSLEEP` and `FATIGUE_SEVERE`. The critical alarm
  sounds over the 3-s drowsy sound; the event lines are what this step checks.

Run each with three set-ups:

| # | set-up | expected | pass / fail |
|---|---|---|---|
| a1 | no phone (Bluetooth off on the phone) | 40–59: `FATIGUE_EARLY` line, `audible` 0, no sound. ≥ 60: `FATIGUE_DROWSY` line, `audible` 1, `clip` 1, the buzzer plays the drowsy staccato for about 3 s, then silence until the 5-min repeat | |
| a2 | phone connected, RoadWise in the foreground, no drive recording (speed unknown: alerts may sound) | 40–59: nothing on the phone or the buzzer. ≥ 60: the phone plays the DashPal drowsy tone with a banner for about 3 s; the buzzer stays silent. In `python tools/dms_device.py ble`, `alerts_confirmed` went up by one and no `fallback_*` counter moved | |
| a3 | as a2 during a phone call (the phone cannot play) | ≥ 60: the buzzer plays the drowsy sound at once; the phone shows the alert without sound | |
| a4 | as a2 with "Also beep on DashPal" on | ≥ 60: phone and buzzer both play | |
| a5 | phone recording a drive, parked with a GPS fix (speed 0 known) | ≥ 60: `FATIGUE_DROWSY` line with `audible` 0, no sound anywhere (below 20 km/h): expected | |

Also listen at the end of each phone-played warning in a2: the buzzer must stay silent as the 3-s
warning ends (the buzzer never joins an alert the phone plays).

### 5b. Trip log, summary and clip

1. Wait at least a minute after the last event (summary.json is rewritten every minute), then
   `python tools/dms_device.py pull dms/trip_NNNN --dest fatigue_check` (the files land under
   `fatigue_check/dms/trip_NNNN/`, the device path below `--dest`).
2. events.jsonl: every event line from the monitor is there, once, with `type`, `t`, `t_start`,
   `value`, `detail`, `tier`, `audible`, `clip` (only when set) and `unix` (the wall time when a phone
   had synced the time this boot, else -1):

       python -c "import json,sys; [print(r) for r in map(json.loads, open(sys.argv[1])) if r['type'].startswith('FATIGUE')]" fatigue_check/dms/trip_NNNN/events.jsonl

   Expected: `FATIGUE_EARLY` with `"tier":1,"audible":false` and no `clip`; `FATIGUE_DROWSY` /
   `FATIGUE_SEVERE` with `"tier":2,"audible":true,"clip":true` (`audible` false in a5).
3. summary.json: `events` counts every fatigue line of events.jsonl; `audible` counts the audible
   ones (`FATIGUE_EARLY` never appears under `audible`). `python tools/dms_device.py summary` shows
   the same counts live as `[count, audible]`.
4. Clips: the board records one clip at a time (`device.clip_pre_s` before to `device.clip_post_s`
   after the event, 10 s and 5 s by default, at 1 frame/s), so a fatigue event's clip is one of:
   - its own clip, `clip_NNNN_FATIGUE_DROWSY.mjpg` / `clip_NNNN_FATIGUE_SEVERE.mjpg` and its `.json`
     sidecar. Method A gives this.
   - another clip that was already recording when the event fired. The event is added to that clip
     instead of starting a new one: the clip keeps its first event's name, and its `.json` sidecar lists
     the fatigue event under `events` as `{"tag":"FATIGUE_DROWSY","t":..}`, with `t` equal to the
     events.jsonl line's `t`. Method B gives this: the microsleep fires first in the same frame, so the
     file is `clip_NNNN_MICROSLEEP.mjpg` with `FATIGUE_DROWSY` as its second tag (and `FATIGUE_SEVERE`
     rides on the second microsleep's clip the same way).
   - no clip, when the last clip started for an event less than 20 s before (the clip rate limit; its
     sidecar's first `events` entry has that `t`) or that clip was still being written.

   Find the event's clip with

       python -c "import json,glob,sys; [print(p, e) for p in glob.glob(sys.argv[1] + '/clip_*.json') for e in json.load(open(p))['events'] if e['tag'].startswith('FATIGUE')]" fatigue_check/dms/trip_NNNN

   Open the `.mjpg` with `ffplay -f mjpeg` or VLC. There is no clip for `FATIGUE_EARLY`. With
   `device.clips` on and free space (`stats`), it is a bug when no clip's sidecar lists the event's tag
   at its `t` and no clip's first `events` entry lies in the 20 s before it.
   With the flash full, the oldest clips are deleted first.

### 5c. Bluetooth delivery and store-once

1. With the phone connected (a2), raise a `FATIGUE_DROWSY`. The app stores it (the drive's DashPal
   events, or the local database below).
2. Turn the phone's Bluetooth off, raise more events (B: a microsleep gives `MICROSLEEP` and
   `FATIGUE_DROWSY`), wait 30 s, turn Bluetooth back on. The phone reconnects and the dashcam replays
   from where the phone left off.
3. Repeat step 2 with the app force-closed instead of Bluetooth off.
4. Check, on Android with the development build (debuggable):

       adb exec-out run-as com.lurp.safedrive cat files/SQLite/roadwise.db > roadwise.db
       adb exec-out run-as com.lurp.safedrive cat files/SQLite/roadwise.db-wal > roadwise.db-wal
       sqlite3 roadwise.db "SELECT boot_id, seq, name, tier, audible, t_ms FROM dashcam_events ORDER BY boot_id, seq"

   The table's key is `(dashcam_id, boot_id, seq)` and the app inserts with `INSERT OR IGNORE`, so a
   row can never appear twice; the check is that nothing is missing or changed. Expected, for this
   boot: the seqs run from the first one stored without a gap across the reconnects (every engine
   event has a seq, so the gap check is over all rows, not only the fatigue ones), and the fatigue rows
   match the fatigue lines of this boot's events.jsonl one for one, in order, with the same name, tier
   and audible flag and `t_ms` / 1000 equal to the line's `t` (within 1 ms). In
   `python tools/dms_device.py ble` the phone's link shows `unacked` 0 (it acknowledged everything).

### 5d. App deduction (moving car, passenger-staged)

The app deducts drowsiness (−50, ×1.25 for the second in a drive) only for `MICROSLEEP`, `SLEEP` or
`UNRESPONSIVE` eyes_closed that sounded, at 10 mph or more on a good GPS fix, not in the drive's first
30 s, and at most one per 10 min. `FATIGUE_*` events are stored and never scored.

1. DashPal aimed at the front passenger; another person drives. Start the drive in RoadWise.
2. After 1 min at 25 mph or more, the passenger closes the eyes for 1.5 s once (a microsleep, and a
   `FATIGUE_DROWSY`). Expected: the wake alarm (buzzer and phone).
3. End the drive. The drive summary itemizes one "Drowsy · DashPal" deduction; the fatigue warning adds
   none. A second microsleep within 10 min adds nothing more.

### 5e. Replays: weights, ramps and the covered yawn

- **On hand (host, no board):** `python tools/d100_fatigue_eval.py` replays the 100-Driver Cam3
  sleep, yawning, talking, smoking and eating clips (`artifacts/d100_fatigue_eval.json`). The clips last
  seconds, so they check the closure, yawn and covered-yawn rules on real faces but never reach the
  fatigue score.
- **The fatigue weights and ramps cannot be checked with the data on disk:** they need minutes-long
  video of drowsy driving with drowsiness labels. Candidates: UTA-RLDD (60 drivers, ~10 min each of
  alert, low-vigilance and drowsy), NTHU-DDD (staged drowsy driving with yawning and nodding), DMD
  (its drowsiness set). Replay a video on the host twin first, then on the board:

       python tools/hil_replay.py /data/uta-rldd/01/10.mov --host --stride 2 --out artifacts/hil/rldd_01_10_host     (WSL)
       python tools/hil_replay.py /data/uta-rldd/01/10.mov --port COM3 --stride 2 --out artifacts/hil/rldd_01_10_device
       python tools/hil_replay.py --compare artifacts/hil/rldd_01_10_device artifacts/hil/rldd_01_10_host

  (`--stride 2` on 30-fps video gives 15 fps, about the board's rate.) The fatigue score is in each
  result line of `results.jsonl` as `"fat": [score, level, active]` and the events are in the run's
  `events.jsonl`. Expected: the drowsy (label 10) videos reach `FATIGUE_DROWSY` and the alert (label 0)
  ones stay under 40. A HIL replay writes no trip log, no clips and nothing to the phone (the board's
  `main.cpp` keeps replays out of them), so 5b and 5c need the live camera.
- **Covered yawn on the board:** after calibration, tip the head back about 15°, squint, and hold a hand
  over the mouth for 3 s. Expected: a `YAWN` line with `"value":0.5,"detail":"covered"` and no sound.
  Held under 2 s, or with the eyes wide open, there is none.

## Results

| check | date | firmware | board / phone | result | notes (trip dir, clip, console lines) |
|---|---|---|---|---|---|
| a1 | | | | | |
| a2 | | | | | |
| a3 | | | | | |
| a4 | | | | | |
| a5 | | | | | |
| 5b | | | | | |
| 5c | | | | | |
| 5d | | | | | |
| 5e covered yawn | | | | | |
| 5e drowsy video | | | | | |
