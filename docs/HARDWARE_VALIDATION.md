# Bluetooth and phone checks

Use this checklist to test the assembled dashcam with real phones. It covers what the PC tests can't show: pairing,
the aiming picture, the re-aim flag, the button, reconnects, the alerts on the buzzer while a phone is connected, how the
sounds are told apart, and the memory that Bluetooth uses. Each section gives the steps, what to record, and what passes.
Run the commands from the repository root. For the frame rate, temperature, and current checks, see
[`BRINGUP.md`](BRINGUP.md).

**Warning:** Never look away from the road on purpose or provoke an alert while you drive. Provoke alerts at a desk or in a
parked car. For the checks that need a moving car, someone else drives and a passenger is the tester.

## 0. Setup

| item | what to use |
|---|---|
| device | the assembled dashcam: the vision board (Seeed Grove Vision AI V2) with its camera, the control board (Seeed XIAO ESP32-S3), and a passive buzzer (or a KY-012 active buzzer with `device.buzzer_type active`) |
| firmware | both boards flashed from the commit under test |
| computer | this repository, Python with `pyserial`, and a USB-C data cable to the control board |
| phones | one iPhone and one Android phone, each with a RoadWise development build (EAS dev client). Section 1 needs two of each. |
| other | a stopwatch (or the phone's screen recording), a metal box that blocks radio (a biscuit tin with a lid, or an **unplugged** microwave oven) |

1. Flash the vision board ([README](../firmware/we2/README.md)), and then flash the control board
   ([README](../firmware/xiao_esp32s3_sense/README.md#build-release-and-flash)). The merged image forgets every paired phone.
   To reflash the control board and keep the phones, flash only the app: `idf.py -B build -p <port> app-flash`.
2. Find the control board: `python tools/dms_device.py ports` must list one port marked `<- ESP32-S3`.
   Every later command finds it on its own (or pass `--port COM7` / `--port /dev/ttyACM0`).
3. Check it: `python tools/dms_device.py stats` (storage mounted, buzzer pin, `"muted":0`, `"dev_silent":0`,
   `"buzzer_drive"` `tones` for a passive buzzer or `on-off` for a KY-012) and
   `python tools/dms_device.py beep` (every alert sound plays).
4. Check the settings: `python tools/dms_device.py config` must show no overrides of `device.ble`,
   `device.ble_idle_drop_s`, `device.overheat_c`, `device.overheat_clear_c`, `aim.*`, `track.*` or `alerts.*` (`unset` any,
   then `reboot`).
5. Record the run:

| field | value |
|---|---|
| date, tester | |
| device name (`ble` `name`), buzzer (passive / KY-012 active) | |
| firmware commit (`git log -1 --oneline`) | |
| iPhone model, iOS version | |
| Android model, Android version | |
| RoadWise app commit, build | |

Useful readings, used throughout:

- `python tools/dms_device.py ble`: the Bluetooth status as JSON. `state` (`running`, or `failed`
  with `reason`), `phones` (paired and stored), `window_open`, `adv` (the advertised service: `0001`,
  `00f0`, `00f1`, `00f2`), `claim` (the conn holding the setup claim, -1 none), `hold` (the setup
  hold: `live`, `link`, `src`, `left_s`), `primary` (the primary link's slot, -1 none), `heap_internal_before` /
  `heap_internal_after`, `nimble_stack_free` (the NimBLE host task's stack high-water mark in bytes,
  -1 while it is not running), per link `auth` (`none`, `pair_computing`, `pair_wait_fin`, `session_wait`,
  `up`, `up_rekey`), `authorized`, `synced`, `interval_ms`, `latency`, `timeout_ms`, `mtu`,
  `state_flags`, `state_age_ms`, `primary`, and the `counters` (`rx_ack_ignored`, `terminated`,
  `setup_busy`, `hold_commit`, `hold_undo`, `auth_ok`, `auth_fail`, `pair_ok`, `seal_fail`,
  `rx_replay`, `rekey_ok`, ...).
- `python tools/dms_device.py monitor > run.log`: the progress log since power-up, then every
  console line live. Lines carry the milliseconds since boot:
  `I (48211) ble: phone connected (conn 1)`. Only one program can hold the serial port at a time:
  stop `monitor` (Ctrl+C) before running another command.
- A console line `dms_device.py` has no subcommand for (`status`, `calib`, `mute`, `sound`,
  `ble selftest`, `we2 reset`, `sleep`): type it
  in a serial terminal at 115200 baud (`idf.py -p <port> monitor`, PuTTY), then close the terminal.
- `python tools/dms_device.py log`: the progress log since power-up (boot steps, the heap lines,
  the status lines).
- `python tools/dms_device.py stats`: `heap_internal`, `heap_psram`, `temp_we2` and a `ble` summary.
- The `status` console line: the monitoring state, `calibrated`, `reaim` (the camera needs re-aiming), `aim_level` (how
  badly, 0-3), `muted`, and `track` (`on`, and `why` the dashcam monitors or stands by).

## 1. Pairing (go / no-go gate)

Every row must pass before release. Phones: two iPhones
(one with Face ID, one with Touch ID), a Pixel and a Samsung (Android 12-15). Keep `python
tools/dms_device.py monitor > pair_<phone>.log` running, stopping it only to run another command.

### 1a. The board

| # | check | how | pass |
|---|---|---|---|
| H2 | the cryptography and its timing | `ble selftest` 20 times, with a phone connected in a drive while the dashcam monitors | `ok` every time; `x25519_ms` <= 200; `pair_resp_ms` <= 1000 in 20 of 20 |
| H3 | memory | the boot log after `Bluetooth started`; `ble` `heap_internal_after`; `idf.py size`; 100 sessions (connect, session, disconnect), a pairing with its commit (PAIR_OPEN, PAIR_FIN, COMMAND 8 with the record stored) and a minute of sealed RX writes, then `ble` `nimble_stack_free` | internal RAM above `APP_BLE_INTERNAL_FLOOR`; app < 1.5 MB; `nimble_stack_free` >= 512 (bytes left on the NimBLE host task's stack at its deepest) |
| H12 | AUTH answers on Android | in nRF Connect write `12 01` (a malformed write) and a well-formed PAIR_OPEN whose `A` is a low-order point to AUTH | the malformed write gets ATT error 0x80 and its callback fires (status 128); the PAIR_OPEN is answered ATT 0 and the AUTH read gives `e0020a`; the GATT queue never stalls |

### 1b. Setup and the 10-s target

The timed window runs from the Pair tap to the check mark ("Connected"), with Bluetooth allowed, the
driver signed in and the pairing window open. Start each try with the board forgetting the phone
(a 10-s button hold).

| # | check | how | pass |
|---|---|---|---|
| H6 | tap to check mark | 20 tries per phone from the Home card | every try <= 10 s on each of the four phones; median <= 3.5 s. Any try over 10 s blocks release until its cause is fixed |
| H5 | Android | Pixel and Samsung | `requestMTU(247)` gives 185 or more; no system dialog at any point; a missing AUTH or VIEW after an update is recovered by the cache refresh; a LowLatency setup scan hears the 20-ms advert within 1.5 s |
| H8 | the phone's X25519 | a low-end Android | <= 300 ms per operation |
| H16 | detection | the board powered on 1 m away, then 15 m away through a wall (about -85 dBm); a phone with Bluetooth not yet allowed | the Home card appears within one scan (<= 8 s after Home opens) at 1 m on all four phones; never at 15 m; never without Bluetooth allowed, and no prompt |
| H4 | phones with a Bluetooth bond | an iPhone and an Android phone that still hold a system Bluetooth bond with the DashPal | iOS shows CBError 14 and the app's "Forget This Device" copy; after Forget This Device setup works; the AUTH and VIEW characteristics are found (no stale cache) on both; Android setup removes the old bond without a dialog |

In each log: `phone connected (conn N)`, `conn N AUTH 0x12 ...: answered, link pair_computing`,
`conn N AUTH 0x11 ...: answered, link none` with the paired sound, four bright LED blinks and
`a phone paired, held until its setup finishes`, then `conn N AUTH 0x21 ...: answered, link up`, then
at the end of setup `its setup finished, the phone stored` and `pairing window closed`. `ble` during
the setup: `hold` `live` 1 with that link, `adv` `00f1`, `window_open` 1; right after it: `phones` +1,
the link `auth` `up`, `authorized` 1, `synced` 1, `mtu` 185 or more, `interval_ms` 15-30,
`timeout_ms` 6000, `window_open` 0, `claim` -1, `hold` `live` 0, `adv` `0001`.

| phone | tap → check mark (s) | attempts | mtu / interval / timeout | prompts seen | pass |
|---|---|---|---|---|---|
| iPhone (Face ID) | | | | | |
| iPhone (Touch ID) | | | | | |
| Pixel (Android version) | | | | | |
| Samsung (Android version) | | | | | |
| second phone ("Add another phone" on the first) | | | | | |

### 1c. Pairing security and the setup hold

Phone A is paired unless a row says otherwise; B and C are not. nRF Connect on C is a stranger.

| # | check | how | expected |
|---|---|---|---|
| | one phone per window | `ble pair` (it beeps); set B up to the end; then start setup on C | B pairs with one paired chime; `pairing window closed` when B's setup finishes; `phones` +1; C finds no DashPal in pairing mode |
| | another phone is setting up | `ble pair`; start setup on B and on C at once | one of them pairs; the other waits ("Another phone is setting up this DashPal"); `setup_busy` grows; it pairs only after the first one's setup ends |
| | a refused key | nRF Connect on C: write a PAIR_OPEN (82 bytes, `12 02` first) whose `A` is all zero | AUTH reads `e0020a`; C is disconnected 1 s later (`refused key`); nothing is paired, no chime |
| | the claim is bounded | `ble pair`; on B stop the app right after its PAIR_OPEN (airplane mode) | `claim` returns to -1 within 15 s (`setup claim ended`); C can then pair |
| | the window times out during a setup | `ble pair`; start B's setup at about 1:58 | B pairs; `window_open` stays 1 while `hold` is live and goes 0 when B's setup finishes |
| H17 | cancel and undo | Stop setup on B at each step (before Pair, while connecting, on each later screen); once more with B switched off right after its pairing | within 2 s of each stop the board advertises `00f0` or `00f2` again (`setup undone (cancelled)`); with B off, within 65 s (`its phone away 60 s`); `phones` unchanged; a third phone can then pair |
| | 10 minutes | set B up and leave it on the last screen | at 10 minutes B shows "Setup took too long. Try again."; the log shows `setup undone (10 minutes passed)`; `phones` unchanged |
| | the boot window and a driver | a board with no phone paired: power on, press the button five times (test mode, so that it keeps monitoring at a desk), sit in front of it as when driving for 5 minutes, do not set it up | `pairing window closed` after 5 minutes of a tracked face (not at 10 minutes); a double press opens it again |
| | forget, then pair again | A alone paired and connected: Settings › DashPal › Forget (COMMAND 4), then at once set A up again; once more after the board has monitored a face for 5 minutes since boot | A is disconnected within 1 s; `phones` 0, `window_open` 1 (`adv` `00f0`) for up to 10 minutes; the new setup pairs on a new connection both times (the face count starts again with the new window) |
| | forget during another phone's setup | A paired and connected, `ble pair`, B in its setup hold; A forgets itself; then switch B off | B's setup goes on; after B's undo (`its phone away 60 s`) `window_open` stays 1 until 10 minutes after A's forget |
| H10 | an impostor board set to the same name nearby | power both boards; A connects | A shows "Can't verify DashPal" for the impostor, never sends it STATE, and connects to the real one |
| H11 | an iPhone setting up again while connected | Settings › DashPal › Set up again on a connected iPhone (a double press first) | pairing completes on the kept connection (the log may show its session dropped first) or on a new one, never refused as not now; the record count is unchanged after the commit |
| H18 | an iOS reinstall | delete RoadWise from a paired iPhone, install it again, double press, set it up | the first launch connects to nothing; the setup adds a phone (`phones` +1: the old record stays until evicted or a 10-s button hold) |
| | the record store full | 4 phones paired, A connected; set B up | at B's commit the oldest phone not connected is dropped; A still works; that dropped phone later shows it needs setting up again |
| | phone count | after A and B are paired | `ble`: `phones` 2; every STATUS carries `bond_count` 2; during a third phone's setup INFO counts 3 |
| | the console | `ble unpair` | it beeps, every phone shows it needs setting up again, `window_open` is 1 with the pairing tick for 120 s, then silently (`src` boot) until 10 minutes after the unpair |

Pass: every row as expected, and no phone is stored unless its setup finished.

### 1d. The aiming picture

Phone A sets the dashcam up (a 10-s button hold first) and stays on the aiming screen unless a row says otherwise. `ble`
shows the stream in `view` (`on`, `link`, `unacked`, `left_s` and the counters), and `view.run` describes the current or last
stream.

| # | check | how | pass |
|---|---|---|---|
| H13 | the picture | Start on each of the four phones; move the dashcam by hand | the first picture within 1.5 s of Start; 3 pictures a second or more on both iPhones and 2 or more on both Androids (record `view.run` `fps_x10`; the dashcam offers up to 30 a second); the border's colour follows a move of the dashcam within 0.3 s; the LED blinks dash-dot the whole time and stops with the picture |
| H14 | the aim limits on real mounts | 3 drivers x 4 mounts (center, 25 deg to the side, 35 deg to the side, low on the dash); aim each until the border shows Good position or as near as it gets, then drive 5 minutes at 20 km/h or more with the phone recording | where the border was good, no `CAMERA_AIM` in `events.jsonl`. Record every `MONITORING_LIMITED` and where the border stayed orange-red ([`AIM_LIMITS.md`](AIM_LIMITS.md)) |
| H14a | the hints | place the face at the left, right, top and bottom edge of the picture as the phone shows it; then mount the dashcam about 40 deg to the driver's right, 40 deg to the left, and at the top of the windshield, each time with the whole face in the picture | the hint names the edge each time. The three mounts give no hint about the side or the height, because the aiming picture has no head angles ([`AIM_LIMITS.md`](AIM_LIMITS.md#score-while-a-phone-shows-the-aiming-picture)). Record the score of each mount. |
| H14b | the edges | with the phone's aiming picture on, move the face out of the picture at each edge and each corner, and note where the dashcam loses the face | the border turns orange-red before the dashcam loses the face, at every edge and corner |
| H15 | the refusals | a phone rolling at 6 km/h with no drive; a drive started on a second connected phone; a second phone added with "Add another phone"; 10 minutes of aiming after a power-on | the picture keeps running while rolling (no "Stop the car" message); it stops within 1 s when the drive starts; the added phone is never shown it (reason not_allowed); after 10 minutes it is refused until a double press |
| H3a | memory while aiming | 3 aiming sessions of 5 minutes, `ble` and `stats` before and after each | no PSRAM loss across the sessions; internal RAM above `APP_BLE_INTERNAL_FLOOR`; `nimble_stack_free` >= 512 |

Pass: every row as expected; nothing of the picture in `log` or the trip folders.

### 1d2. Re-aim and the camera's flag

Phone A paired and connected, RoadWise in front, the car parked unless a row says otherwise. The `status` console line shows
the flag as `reaim` and its level as `aim_level`.

| # | check | how | pass |
|---|---|---|---|
| R1 | re-aim from a paired phone | Settings › DashPal › Recalibrate | two short pips and the dash-dot LED at the start; the picture within 1.5 s; `ble` `view` on for phone A; Done stops it, with `{"ok":"recalibrating"}` on the console |
| R2 | refusals | as R1 with a drive recording; then rolling at 6 km/h with no drive; then with a second phone mid-setup | refused while the drive records; while rolling with no drive the picture keeps running (no "Stop the car" message); "Another phone is setting up DashPal."; Done recalibrates each time |
| R3 | the flag raised | aim the dashcam so that the picture's edge cuts off part of the face, then drive at 20 km/h or more for 2 minutes or longer with the phone recording | `CAMERA_AIM` in `events.jsonl` (tier 1, audible) and the camera-aim sound on the buzzer (none when muted); `reaim` 1; the app's DashPal dot yellow, Home's "Adjust DashPal's camera", Settings' "Camera needs adjusting" |
| R4 | kept across power | power the dashcam off and on | the boot log says `the camera needs re-aiming`; `reaim` 1; Home still shows the reminder before and after the phone reconnects |
| R5 | cleared | re-aim (R1) and Done; separately, drive at 20 km/h or more with a good aim for 2 minutes longer than the bad aim lasted | `reaim` 0 and the reminder gone in both cases |

### 1e. The button: forget every phone, pair, turn off and on

With A and B paired and A connected (the button on D1, or BOOT):

1. Hold the button 10 s. Expected: the power-off sound at 3 s (the LED dark), then the forget sound at
   10 s; the log shows `held 10 s -> every phone forgotten`, A disconnects; `ble`: `phones` 0,
   `window_open` 1 (the pairing tick for 120 s, then silent until 10 minutes after the hold; a single press
   ends it). Letting go after it does not turn the dashcam off. A and B each show they need
   setting up again when they next connect, and keep retrying.
2. Set A up again (Set up again in Settings › DashPal, or the Home card). The LED blinks four times
   with the paired sound.
3. Double press: the pairing-open sound, the LED fades dim-bright, `ble` `window_open` 1; a short
   two-pip tick every 3 s while it stays open. A single press: the exit sound, the fade and the ticks stop,
   `ble` `window_open` 0.
4. Never by accident: a single press, a 1.5-s press and a double press, each 5 times: `phones` never
   changes and the dashcam stays on.
5. With A reporting a speed of 6 km/h or more, hold 3 s and let go: the refused sound, it stays on, and
   A's timeline gets event 34 (POWER_OFF_REFUSED). Stopped, the same gesture turns it off: the
   power-off sound and the LED dark at the 3-s mark, nothing more at the release; `stats` over USB no
   longer answers. The log's `deep sleep` line before it turns off reads `the D1 button yes, the BOOT button yes`
   (both wake it). `sleep 20` over USB turns it off and it wakes by itself after 20 s, with no power-on sound
   (`stats` `wake` `timer`). A press of the D1 button turns it on: the power-on sound, the boot log shows the vision
   board's HELLO (it was paused, not reset), and A reconnects with the connected sound and four blinks.
6. The vision board's reset is not a press: with the pairing window open, `we2 reset` twice (and the vision
   board's own reset button once): no `button:` line in the log, `ble` `window_open` stays 1.

| check | tries / result | pass |
|---|---|---|
| a 10-s hold forgets every phone and opens the window | | |
| A and B show they need setting up again | | |
| A sets up again | | |
| a single press, a 1.5-s press, a double press never forget or turn off | | |
| the tick every 3 s while the window is open; a single press ends it with the exit sound | | |
| refused while moving (event 34 on the phone) | | |
| off and on again, both boards running | | |

### 1f. Background reconnect (H7)

iOS app suspended and the dashcam power-cycled; Android in the background during a drive; an iOS
state-restoration relaunch: authenticated and synced within 5 s of the dashcam advertising, and the
restore path re-keys on the kept connection (`AUTH ... 0x21 ...: answered, link up` after
`up_rekey`) with no disconnect.

### 1g. Tracking only in a drive, and every alert on the buzzer

Phone A paired and connected, RoadWise in front, the driver in view. `status` shows `"track":{...}`. The rows that need an
alert use closed eyes, because that alert sounds at any speed: keep your eyes open in view of the camera for 40 s of
monitoring, and then close them for 3 s until the critical sound plays. Do this only at a desk or in a parked car.

| # | Check | How | Pass |
|---|---|---|---|
| T1 | no drive, no tracking | A connected, no drive started in the app | `track` `on` 0 `why` `no_drive`; STATUS state 5 on A; the LED dim solid; no calibration (`calibrated` stays 0), no sound, no event on A or in `events.jsonl` |
| T2 | a drive starts | start a drive in RoadWise | within 1 s `tracking: on (drive), a new trip` in the log; calibration starts (`state: ... -> calibrating` in the log; the LED stays solid dim) |
| T3 | the drive ends mid-alert | close your eyes until the critical sound plays, keep them closed and have a helper end the drive | the sound stops at once; `track` `why` `no_drive` |
| T4 | the phone goes away in a drive | in a drive, switch A's Bluetooth off | within 10 s `tracking: on` with `moving` (or `always` on a vision board without motion) and alerts on the buzzer |
| T5 | pairing pauses tracking | in a drive, double press | `tracking: standing by (pairing)`; a single press: `tracking: on (drive), recalibrating after the pairing pause` |
| T6 | no phone: the scene decides | A off, the car parked, then driven | parked: `track` `why` `still` about 30 s after the scene stops moving; driving: `moving` within 2 s |
| T7 | every alert on the buzzer | in a drive, RoadWise in front, close your eyes; then the same during a call on A | the critical sound on the buzzer each time (a `sound:` line with `outcome=played`); A plays no alert sound |
| T8 | the phone in the background | the same with RoadWise in the background, the screen locked | the critical sound on the buzzer; A plays no alert sound |
| T9 | test mode | A connected, no drive (standing by, T1); press the button five times quickly; sit in front of it 30 s; then double press | five climbing pips; `button: five presses -> test mode` and `tracking: on (test)` in the log; `track` `why` `test`; after about 30 s of face time one rising 0.5-s sweep (`sound: START TEST_CALIB`); the double press opens the pairing window and tracking stays on; off and on again: standing by as in T1 |

## 2. Reconnect

Phone paired and connected, RoadWise in the foreground with no drive unless a row says otherwise.
Keep `python tools/dms_device.py monitor > reconnect_<phone>.log` running (except for the power
cycle). For each case, time from the moment the cause is removed to the moment the link is back:
the dashcam's `conn N AUTH 0x21 ...: answered, link up` line (authenticated) and the app's DashPal
chip / Settings › DashPal showing connected. Repeat each case 3 times.

| case | how | time from | expected |
|---|---|---|---|
| out of range | put the phone in the metal box until the log shows `phone disconnected (conn N, reason 0x208)` (supervision timeout, about 6 s after the link went quiet), wait 60 s, take it out | taking it out | reconnects on its own |
| dashcam power cycle | unplug the dashcam's power and the USB cable for 10 s, plug them back in; then `monitor` again (it replays the log since power-up) | plug-in; also note boot → `Bluetooth up` from the log | reconnects on its own |
| phone Bluetooth toggle | Bluetooth off in the phone's settings for 10 s, then on | Bluetooth back on | reconnects on its own |
| app killed | swipe RoadWise away from the app switcher, wait 30 s, (a) see whether the link comes back without opening the app, (b) open the app | (b) opening the app | iOS does not relaunch an app the user swiped away, so (a) may stay disconnected there; record what happens |
| app in the background, screen locked | lock the phone for 5 min | unlocking (it should never have dropped) | stays connected, or reconnects within the backoff (1–30 s) |

| phone | case | run 1 (s) | run 2 (s) | run 3 (s) | dashcam log disconnect reason | notes | pass |
|---|---|---|---|---|---|---|---|
| iOS | out of range | | | | | | |
| iOS | dashcam power cycle | | | | | | |
| iOS | phone Bluetooth toggle | | | | | | |
| iOS | app killed (a) / (b) | | | | | | |
| iOS | background, locked | | | | | | |
| Android | out of range | | | | | | |
| Android | dashcam power cycle | | | | | | |
| Android | phone Bluetooth toggle | | | | | | |
| Android | app killed (a) / (b) | | | | | | |
| Android | background, locked | | | | | | |

Pass: every case except "app killed (a)" reconnects with no user action, and the dashcam's
`counters.terminated`, `rx_unauthorized` and `auth_fail` did not grow (`ble` after the runs): a
reconnecting paired phone is never treated as a stranger.

## 3. Alerts on the buzzer with a phone connected

The dashcam plays every alert on its buzzer and sends the phone none ([`BLE_PROTOCOL.md`](BLE_PROTOCOL.md) section 5, "Alert
sounds"). The phone's STATE (`can_play`, `buzzer_too`) changes nothing. Do these checks at a desk in test mode: a connected
phone with no drive makes the dashcam stand by, and test mode keeps it monitoring with no speed, so every alert can sound.

1. Run `python tools/dms_device.py reboot`, wait for the phone to reconnect, and press the button five times (test mode; five
   climbing pips).
2. Sit in front of the dashcam until the rising sweep plays (calibrated, about 30 s of face time).
3. Run each row: **foreground** (RoadWise open on any screen, no drive, sound on) and **background** (RoadWise in the
   background, not force-quit, no drive, the screen locked; wait at least 1 minute on iOS, 5 minutes on Android).
4. In each row, provoke 10 distraction warnings and 5 critical alerts:
   - **Distraction:** look down at your lap until the warning sounds, about 1.5 to 2 s, and then look ahead at once. The
     critical alert follows about 2 s after the warning if you don't look back. Leave at least 20 s between warnings, because
     a warning within 15 s of the last one that sounded is logged without sound.
   - **Critical:** close your eyes until the critical sound plays, at 1.5 s.
5. In one foreground row, provoke a distraction warning during a call on the phone, with the media volume at zero, and with
   wired headphones connected.
6. Quickly drop your head forward out of view and stay out for 40 s. The distraction warning sounds after about 1.5 s and the
   critical alert about 2 s later. The critical alert stops 30 s after the face went, and `events.jsonl` has
   `CRITICAL_STAND_DOWN`.
7. Run `python tools/dms_device.py ble` and record `counters.rx_ack_ignored`.

Pass: every warning and critical alert sounds on the buzzer when the engine raises it (a `sound:` line with `outcome=played`
in the log), in every row and every case of step 5; the phone plays no alert sound; step 6 goes as described;
`rx_ack_ignored` is 0. If it grows, the RoadWise build still acknowledges alerts, which is a finding for the app.

| phone | app state | warnings on the buzzer (of 10) | criticals on the buzzer (of 5) | step 5 cases on the buzzer | phone silent | rx_ack_ignored | pass |
|---|---|---|---|---|---|---|---|
| iOS | foreground | | | | | | |
| iOS | background, locked, no drive | | | | | | |
| Android | foreground | | | | | | |
| Android | background, locked, no drive (Doze) | | | | | | |

### 3b. Face out of view at speed

The dashcam has no alert for a face that is only out of view. The aim watch counts the time, and raises `CAMERA_AIM` after
120 s ([`ENGINE.md`](ENGINE.md)). A face that disappears right after the head turned or dropped counts as a glance
off the road, and that does warn.

Setup: a car driven by someone else, the dashcam aimed at a passenger tester and calibrated, the phone recording a drive in
RoadWise and connected, and `python tools/dms_device.py monitor` running on a laptop. Check `events.jsonl` after the drive with
`python tools/dms_device.py pull`. "At speed" means 20 km/h or more, held for at least 6 s.

| Step | What to do | Expected | Phone | Seen | Pass |
|---|---|---|---|---|---|
| 1 | At speed, facing forward, the tester covers the lens for 30 s. | No sound, and no event for the absence | | | |
| 2 | At speed, the tester covers the lens for 3 minutes. | `CAMERA_AIM` after about 2 minutes: the camera-aim sound once on the buzzer, STATUS bit 7 set, the app's re-aim card on Home | | | |
| 3 | At 50 km/h or more, the tester drops the head forward quickly out of view and stays out for 10 s. | The distraction warning about 1.5 s after the face went, and the critical alert 2 s later | | | |
| 4 | Repeat step 3 at 20-50 km/h. | The distraction warning after about 2.5 s, and the critical alert 3 s later | | | |
| 5 | At speed, turn the phone's Bluetooth off, wait 10 s, and repeat step 3. | `track` `why` `moving` (or `always`), and the same sounds as in step 3 | | | |

## 4. Alert sounds told apart

The buzzer plays one rhythm for each kind of alert (`device.alert_sounds` 1, see
[Sounds](../firmware/xiao_esp32s3_sense/PERIPHERALS.md#sounds)): looking away (`distraction`), signs of drowsiness
(`drowsy_once`), the camera needs re-aiming (`camera_aim`), and eyes closed or no response (`drowsy_critical`). Each must be
recognisable alone, without the others to compare.

1. Listeners: at least 5 people who did not design the sounds. Teach them once: play each sound twice with its meaning
   (`sound <name>` in a serial terminal, section 0).
2. Place: a car on a road with the engine running and the radio at a normal level, parked and idling, or as a passenger while
   someone else drives, the dashcam mounted where it will be used. Note the noise source.
3. Blind test: a helper plays the four sounds in a random order, 10 plays of each (40 in all), at the volume set for driving.
   The listener, not seeing the laptop, names each one. Use a new random order for each listener:
   `python -c "import random; s=['distraction','drowsy_once','camera_aim','drowsy_critical']*10; random.shuffle(s); print('\n'.join(s))"`
4. Record each listener's confusion counts (played → named).

Pass: every listener names every sound correctly in at least 9 of its 10 plays. A pair confused more than once by any listener
is a finding for the sound design ([`SOUNDS.md`](SOUNDS.md)).

| listener | noise | distraction correct /10 | drowsy_once /10 | camera_aim /10 | drowsy_critical /10 | confusions (played → named, count) | pass |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | |
| 2 | | | | | | | |
| 3 | | | | | | | |
| 4 | | | | | | | |
| 5 | | | | | | | |

## 5. Bluetooth internal RAM

Bluetooth starts only with at least 48 KB (49,152 bytes, `APP_BLE_INTERNAL_BUDGET`) of internal RAM free. It shuts down again if
less than 24 KB (24,576 bytes, `APP_BLE_INTERNAL_FLOOR`) stays free after it starts. Both limits are in
`firmware/xiao_esp32s3_sense/main/app_config.h`.

1. Run `python tools/dms_device.py reboot`, and then `python tools/dms_device.py ble`. Record `heap_internal_before` and
   `heap_internal_after`.
2. Connect a phone, wait 2 minutes, and run `python tools/dms_device.py stats`. Record `heap_internal`.
3. Turn Bluetooth off with `python tools/dms_device.py ble off`, and then `reboot`. Wait 2 minutes, and record `heap_internal` from
   `stats` again.
4. Restore Bluetooth with `python tools/dms_device.py ble on`, and then `reboot`.

Pass: `state` is `running`, `heap_internal_before` is at least 49,152, and `heap_internal_after` is at least 24,576.

| reading | bytes |
|---|---|
| `heap_internal_before` | |
| `heap_internal_after` | |
| start-up cost (before − after) | |
| margin over the 48 KB start limit | |
| margin over the 24 KB floor | |
| `heap_internal` after 2 minutes, phone connected | |
| `heap_internal` after 2 minutes, Bluetooth off | |

## Recording the results

Fill in the tables in this file. Record the phone and its operating system version for every failure. Any setup over 10 s in
section 1b (H6), or any row of section 1 that fails, blocks a release until its cause is fixed.
