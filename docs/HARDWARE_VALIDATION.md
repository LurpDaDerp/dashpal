# DashPal hardware validation

DashPal 4.0 note: the Bluetooth, pairing, phone and buzzer checks below still apply to the XIAO (the Bluetooth link is unchanged). The camera, frame-rate, temperature and current sections were written for firmware 3.x, where the XIAO ran the camera and the models; on 4.0 those measurements belong to the bring-up of both boards (`docs/rewrite/ARCHITECTURE.md` sections 4 and 10). Documents named below that went with the old pipeline (`docs/DESIGN.md`, `docs/COMPACT_PIPELINE.md`) are in the git history.

The board-and-phone measurements that the host tests cannot make: pairing and reconnects on iOS and
Android, the pairing gate on real phones (the 10-s setup target, the Home card's detection, the setup
claim and hold, cancel and undo, one phone per window, the phone count, the 10-s hold recovery gesture), the alert confirm latency, the no-face alert gated by the phone's speed, whether the four DashPal tones can be told apart by ear,
Bluetooth's internal-RAM use against its guards, the frame rate with Bluetooth on and off, the chip
temperature over a long run with Bluetooth on, and the current draw. Each section names the exact
commands, what to write down and what passes. Fill in the result tables in this file, then carry the
numbers into the documents listed in [Recording the results](#recording-the-results).

Everything the link logic does is already tested on the host (`tests/test_ble_link.py`,
`tests/test_ble_sim.py`, `tests/test_ble_proto.py`, `tests/test_ble_gatt_auth.py`, and the RoadWise `npm run e2e:dashpal` against
`firmware/host/ble_sim.c`). The host tests cannot show radio timing, the phone operating systems'
Bluetooth behaviour, real RAM, the real frame rate, heat or sound in a car.

**Safety:** never look away from the road on purpose, or provoke any alert, while the car is moving.
Every alert in this checklist is provoked at a desk or in a parked car with the engine off or idling.

## 0. Setup

| item | what to use |
|---|---|
| board | Seeed XIAO ESP32S3 Sense with the Sense camera board, a passive buzzer wired (or a KY-012 active buzzer with `device.buzzer_type active`), a microSD card |
| firmware | dms-core 3.5 built from this repository at the commit under test (it must include the `ack_latency` block in `ble`): see below |
| laptop | this repository, Python with `pyserial` (`pip install pyserial`), USB-C cable to the board |
| phones | one iPhone and one Android phone, each with a RoadWise development build (EAS dev client) from the `V2` branch |
| other | a stopwatch (or the phone's screen recording), a USB power meter (USB-A or USB-C inline, 10 mA resolution or better), a metal box that blocks radio (a biscuit tin with a lid, or an **unplugged** microwave oven), a thermometer for the room or cabin |

1. Build and flash (WSL; see `firmware/xiao_esp32s3_sense/README.md`, "Build, release and flash"; on 4.0 flash the vision board first as `docs/BRINGUP.md` section 2 describes):
   ```
   . ~/esp/esp-idf/export.sh
   cd firmware/xiao_esp32s3_sense
   idf.py -B build build
   python ../../tools/release_firmware.py
   ```
   For a first bring-up flash the merged image (`./flash.sh <port>` or `flash.bat`). It clears NVS
   and with it every paired phone. To reflash later without
   losing the paired phones, flash only the app:
   `idf.py -B build -p <port> app-flash`. One build serves both buzzer types: it defaults to the
   passive buzzer; for a KY-012 run `python tools/dms_device.py set device.buzzer_type active`, then
   `reboot`.
2. Find the board: `python tools/dms_device.py ports` must list one port marked `<- ESP32-S3`.
   Every later command finds it on its own (or pass `--port COM7` / `--port /dev/ttyACM0`).
3. Check it: `python tools/dms_device.py stats` (storage mounted, buzzer pin, `"muted":0`,
   `"buzzer_drive"` `tones` for a passive buzzer or `on-off` for a KY-012) and
   `python tools/dms_device.py beep` (every sound plays).
4. Settings at their defaults: `python tools/dms_device.py config` shows no overrides of
   `device.ble`, `device.ble_ack_ms`, `device.overheat_c`, `device.overheat_clear_c`, `distraction.*`
   or `alerts.*` (`unset` any, then `reboot`).
5. Record the run:

| field | value |
|---|---|
| date, tester | |
| board (MAC from `ble` `addr`), buzzer (passive / KY-012 active) | |
| firmware commit (`git log -1 --oneline`) | |
| iPhone model, iOS version | |
| Android model, Android version | |
| RoadWise app commit, build | |
| room or cabin temperature (°C) | |

Useful readings, used throughout:

- `python tools/dms_device.py ble`: the Bluetooth status as JSON. `state` (`running`, or `failed`
  with `reason`), `phones` (paired and stored), `window_open`, `adv` (the advertised service: `0001`,
  `00f0`, `00f1`, `00f2`), `claim` (the conn holding the setup claim, -1 none), `hold` (the setup
  hold: `live`, `link`, `src`, `left_s`), `ack_ms`, `heap_internal_before` /
  `heap_internal_after`, `nimble_stack_free` (the NimBLE host task's stack high-water mark in bytes,
  -1 while it is not running), per link `auth` (`none`, `pair_computing`, `pair_wait_fin`, `session_wait`,
  `up`, `up_rekey`), `authorized`, `synced`, `interval_ms`, `latency`, `timeout_ms`, `mtu`,
  `state_flags`, `state_age_ms`, the top-level and per-link `target` (an alert would be routed to
  that phone now), the `counters` (`alerts_routed`, `alerts_confirmed`, `fallback_no_ack`,
  `fallback_cannot`, `fallback_lost`, `fallback_quiet`, `terminated`, `setup_busy`, `hold_commit`,
  `hold_undo`, `auth_ok`, `auth_fail`, `pair_ok`, `seal_fail`, `rx_replay`, `rekey_ok`, ...) and
  `ack_latency`.
- `python tools/dms_device.py monitor > run.log`: the progress log since power-up, then every
  console line live (frame lines left out). Lines carry the milliseconds since boot:
  `I (48211) ble: phone connected (conn 1)`. Only one program can hold the serial port at a time:
  stop `monitor` (Ctrl+C) before running another command.
- A console line `dms_device.py` has no subcommand for (`replay on`, `replay off`, `sleep`): type it
  in a serial terminal at 115200 baud (`idf.py -p <port> monitor`, PuTTY), then close the terminal.
- `python tools/dms_device.py log`: the progress log since power-up (boot steps, the heap lines,
  the status lines).
- `python tools/dms_device.py stats`: `heap_internal`, `heap_psram`, `temp` and a `ble` summary.

## 1. Pairing (go / no-go gate)

None of this has run on a board or a phone. Every row must pass before release. Phones: two iPhones
(one with Face ID, one with Touch ID), a Pixel and a Samsung (Android 12-15). Keep `python
tools/dms_device.py monitor > pair_<phone>.log` running, stopping it only to run another command.

### 1a. The board

| # | check | how | pass |
|---|---|---|---|
| H2 | the cryptography and its timing | `ble selftest` 20 times, the board running a drive (a phone connected and sending speed, both DMS cores loaded) | `ok` every time; `x25519_ms` <= 200; `pair_resp_ms` <= 1000 in 20 of 20 |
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
| H4 | phones bonded under 3.3 | **first**: an iPhone and an Android phone that were paired with firmware 3.3; flash 3.5 | iOS shows CBError 14 and the app's "Forget This Device" copy; after Forget This Device setup works; the AUTH and VIEW characteristics are found (no stale cache) on both; Android setup removes the old bond without a dialog |

In each log: `phone connected (conn N)`, `conn N AUTH 0x12 ...: answered, link pair_computing`,
`conn N AUTH 0x11 ...: answered, link none` with the paired sound and the identify LED pattern and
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
| | the boot window and a driver | a board with no phone paired: power on, sit in front of it as when driving for 5 minutes, do not set it up | `pairing window closed` after 5 minutes of a tracked face (not at 10 minutes); a double press opens it again |
| | forget, then pair again | A alone paired and connected: Settings › DashPal › Forget (COMMAND 4), then at once set A up again; once more after the board has watched a face for 5 minutes since boot | A is disconnected within 1 s; `phones` 0, `window_open` 1 (`adv` `00f0`) for up to 10 minutes; the new setup pairs on a new connection both times (the face count starts again with the new window) |
| | forget during another phone's setup | A paired and connected, `ble pair`, B in its setup hold; A forgets itself; then switch B off | B's setup goes on; after B's undo (`its phone away 60 s`) `window_open` stays 1 until 10 minutes after A's forget |
| H10 | an impostor board set to the same name nearby | power both boards; A connects | A shows "Can't verify DashPal" for the impostor, never sends it STATE, and connects to the real one |
| H11 | an iPhone setting up again while connected | Settings › DashPal › Set up again on a connected iPhone (a double press first) | pairing completes on the kept connection (the log may show its session dropped first) or on a new one, never refused as not now; the record count is unchanged after the commit |
| H18 | an iOS reinstall | delete RoadWise from a paired iPhone, install it again, double press, set it up | the first launch connects to nothing; the setup adds a phone (`phones` +1: the old record stays until evicted or a 10-s button hold) |
| | the record store full | 4 phones paired, A connected; set B up | at B's commit the oldest phone not connected is dropped; A still works; that dropped phone later shows it needs setting up again |
| | phone count | after A and B are paired | `ble`: `phones` 2; every STATUS carries `bond_count` 2; during a third phone's setup INFO counts 3 |
| | the console | `ble unpair` | it beeps, every phone shows it needs setting up again, `window_open` is 1 with the pairing tick for 120 s, then silently (`src` boot) until 10 minutes after the unpair |

Pass: every row as expected, and no phone is stored unless its setup finished.

### 1d. The aiming picture

Phone A sets the board up (a 10-s button hold first) and stays on the aiming screen unless a row says
otherwise. `ble` shows the stream in `view` (`on`, `link`, `unacked`, `left_s` and the counters).

| # | check | how | pass |
|---|---|---|---|
| H13 | the picture | Start on each of the four phones; move the board by hand | the first picture within 1.5 s of Start; 3 pictures a second or more on both iPhones and 2 or more on both Androids (`view` `images` over a minute); the border's colour follows a move of the board within 0.3 s; the LED blinks dash-dot the whole time and stops with the picture; the board's own frame rate drops by 2 fps or less while it streams |
| H14 | the aim limits on real mounts | 3 drivers x 4 mounts (centre, 25 deg to the side, 35 deg to the side, low on the dash); aim each until the border shows Good position or as near as it gets, then drive 5 minutes with the phone recording | where the border was good, TRACKING in 95 % or more of the face frames; where it stayed orange-red, under 80 %. A good mount under 95 % blocks release until the `aim.*` limits move (docs/AIM_LIMITS.md) |
| H14a | the sides of the hint | mount the board about 40 deg to the driver's right, look ahead; then 40 deg to the left; then at the top of the windshield | the hint reads "DashPal is too far to your right" / "... to your left" / "DashPal is mounted too high"; if right and left are swapped, the sign in `dms_aim.c` is wrong (fix before release). With `APP_CAM_VFLIP` 1, a face at the picture's top edge as the phone shows it reads the top hint |
| H14b | the edges | with the USB viewer before setup, place the face at each edge of the picture and note where tracking and the gaze break; then aim with the phone at the same spots | the border turns orange-red before tracking breaks at every edge, the corners included (the renders behind the limits have no lens distortion) |
| H15 | the refusals | a phone rolling at 6 km/h; a drive started on a second connected phone; a second phone added with "Add another phone"; 10 minutes of aiming after a power-on; `stream on` on the console during aiming | the picture stops within 1 s ("Stop the car to aim DashPal."); it stops when the drive starts; the added phone is never shown it (reason not_allowed); after 10 minutes it is refused until a double press; `stream on` is refused while the picture runs |
| H3a | memory while aiming | 3 aiming sessions of 5 minutes, `ble` and `stats` before and after each | no PSRAM loss across the sessions; internal RAM above `APP_BLE_INTERNAL_FLOOR`; `nimble_stack_free` >= 512 |

Pass: every row as expected; nothing of the picture in `log`, the trip folders or the clips.

### 1d2. Re-aim and the camera's flag (firmware 3.6)

Phone A paired and connected, RoadWise in front, the car parked. The per-frame console line's `aim`
is `[watch state, kept flag, placement]` and `iris` the pupils in the head's frame; the 10-s status line's
`aim watch` line gives the watch's bad and good seconds and the kept flag. To shorten the
2-minute raise for the bench, push a whole `config.json` with `aim.watch_raise_s` / `aim.watch_clear_s`
10 (the device checks one key at a time against the defaults, so `set` refuses a `watch_bad_score`
above the default `watch_ok_score`); restore the defaults after.

| # | check | how | pass |
|---|---|---|---|
| R1 | re-aim from a paired phone | Settings › DashPal › Recalibrate | two short pips and the dash-dot LED at the start; the picture within 1.5 s; `ble` `view` on for phone A; Done stops it, `{"ok":"recalibrating"}` on the console, no COMMAND 2 in `ble` counters |
| R2 | refusals | as R1 with a drive recording; then rolling at 6 km/h; then with a second phone mid-setup | "Stop the car to adjust the camera."; the picture stops within 1 s; "Another phone is setting up DashPal."; Done recalibrates each time |
| R3 | the flag raised | aim the board so the face sits at the picture's edge (or point it away and drive at 20 km/h or more with the phone recording), drive 2 minutes | `CAMERA_AIM` in `events.jsonl` (tier 1, audible) and the chime on the phone (or the buzzer with no phone; both with "Also beep on DashPal"; none when muted); `aim` [2,1,..]; the app's DashPal dot yellow, Home's "Adjust DashPal's camera", Settings' "Camera needs adjusting" |
| R4 | kept across power | power the board off and on | the boot log says the camera needs re-aiming; `aim` [0,1,..]; Home still shows the reminder before and after the phone reconnects |
| R5 | cleared | re-aim (R1) and Done; separately, drive 2 minutes with a good aim | `aim` [..,0,..] and the reminder gone in both cases |
| R6 | the pupils | sit as you drive and look ahead 30 s, then look at the mirrors and the cluster with the eyes only, the head still | `iris` steady within about 0.03 while looking ahead; it moves by 0.05 or more on each eyes-only glance |

### 1e. The button: recovery gesture, pairing, off and on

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
   longer answers. The log's last `power:` line before it turns off reads `the D1 button yes, the BOOT button yes`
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
| off and on again, both boards rebooted | | |

### 1f. Background reconnect (H7)

iOS app suspended and the dashcam power-cycled; Android in the background during a drive; an iOS
state-restoration relaunch: authenticated and routing within 5 s of the dashcam advertising, and the
restore path re-keys on the kept connection (`AUTH ... 0x21 ...: answered, link up` after
`up_rekey`) with no disconnect.

### 1g. Tracking only in a drive, and "Also beep on DashPal"

Phone A paired and connected, RoadWise in front, the driver in view. `status` shows `"track":{...}`.

| # | Check | How | Pass |
|---|---|---|---|
| T1 | no drive, no tracking | A connected, no drive started in the app | `track` `on` 0 `why` `no_drive`; STATUS state 5 on A; the LED dim solid; no calibration (`calibrated` stays 0), no sound, no event on A or in `events.jsonl` |
| T2 | a drive starts | start a drive in RoadWise | within 1 s `tracking: on (drive), a new trip` in the log; calibration starts (`state: ... -> calibrating` in the log; the LED stays solid dim) |
| T3 | the drive ends mid-alert | look away until the glance warning plays on A, then end the drive | the warning stops on A at once (ALERT_STOP 0) and nothing plays on the buzzer; `track` `why` `no_drive` |
| T4 | the phone goes away in a drive | in a drive, switch A's Bluetooth off | within 10 s `tracking: on` with `moving` (or `always` on a vision board without motion) and alerts on the buzzer |
| T5 | pairing pauses tracking | in a drive, double press | `tracking: standing by (pairing)`; a single press: `tracking: on (drive), recalibrating after the pairing pause` |
| T6 | no phone: the scene decides | A off, the car parked, then driven | parked: `track` `why` `still` about 30 s after the scene stops moving; driving: `moving` within 2 s |
| T7 | "Also beep on DashPal" off | the switch off in RoadWise, in a drive; take a call (A cannot play) and look away | A shows the warning; the buzzer stays silent (no `sound:` line with `outcome=played` for it) |
| T8 | "Also beep on DashPal" on | the switch on, the same | the warning on A and on the buzzer |

## 2. Reconnect

Phone paired and connected, RoadWise in the foreground with no drive unless a row says otherwise.
Keep `python tools/dms_device.py monitor > reconnect_<phone>.log` running (except for the power
cycle). For each case, time from the moment the cause is removed to the moment the link is back:
the dashcam's `conn N AUTH 0x21 ...: answered, link up` line (authenticated) and the app's DashPal
chip / Settings › DashPal showing connected. Repeat each case 3 times.

| case | how | time from | expected |
|---|---|---|---|
| out of range | put the phone in the metal box until the log shows `phone disconnected (conn N, reason 0x208)` (supervision timeout, about 6 s after the link went quiet), wait 60 s, take it out | taking it out | reconnects on its own |
| dashcam power cycle | unplug the board's USB for 10 s, plug it back in; then `monitor` again (it replays the log since power-up) | plug-in; also note boot → `Bluetooth up` from the log | reconnects on its own |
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

## 3. Alert confirm latency

The `ble` status's `ack_latency` block times each routed alert on the dashcam: from the moment
NimBLE takes the ALERT (its creation, if the acknowledgement somehow arrives first) to the phone's
first ALERT_ACK for it, confirm or "cannot play". `n`, `min_ms`, `max_ms`, `sum_ms` and `mean_ms`
cover the acknowledgements that arrived while the alert was still waiting. `no_ack` counts the
alerts that fell back to the buzzer because no acknowledgement came within `ack_ms` (750 ms by
default); `late` counts acknowledgements that arrived after that fallback (of the last 4 such
alerts), and `late_max_ms` is the longest of them. The values count from boot, so reboot before each
run.

1. `python tools/dms_device.py reboot`, wait for the phone to reconnect.
2. Every alert goes to the connected phone, with or without a drive, RoadWise in front or not. With
   no drive the dashcam has no speed, so alerts may sound:
   - **foreground:** RoadWise open on any screen, no drive, sound on.
   - **background:** RoadWise in the background (not force-quit), no drive, the screen locked; on
     Android the silent "DashPal" notification must show. Wait at least 1 minute before the first
     warning (iOS suspends the app), 5 minutes on Android (Doze).
3. Sit in front of the dashcam until it is calibrated, then provoke 20 glance warnings: look down at
   your lap until the warning sounds on the phone, then look back at the road. With no known speed
   the look-away budget is 3.5 s and a look at the lap drains it 1.25 times as fast, so the warning
   sounds after about 2.8 s. Leave at least 20 s between them (a glance warning within 15 s of the
   last one that sounded is logged without sound). In the background rows keep the screen locked for
   at least 10 minutes, with the 20 warnings spread across it (about one every 30 s).
4. `python tools/dms_device.py ble`: copy `ack_latency`, `counters.alerts_routed`,
   `counters.alerts_confirmed` and the `fallback_*` counters.

**Background routing.** The dashcam routes every alert to the connected primary phone whatever the
age of its last STATE (`route_target` in `main/ble_link.c`); only a STATE under its TTL (3 s) that
says the phone cannot play stops it. In the background with no drive the app sends a STATE only when
its flags change, so a growing `state_age_ms` is expected. The ALERT itself wakes a suspended iPhone;
on Android the DashPal link service keeps RoadWise from being frozen. While an alert is routed the
dashcam sends that phone STATUS every 500 ms, which wakes or ticks it for the repeats, and the phone
sends STATE every second while it plays (every 0.45 s during a critical alert). An alert the phone
does not answer in time counts in `fallback_no_ack` (`ack_latency.no_ack`); a confirmed alert whose
phone then sends nothing for more than 3 s (1.5 s for a critical) counts in `fallback_quiet`, and
`fallback_lost` counts every cause-3 fallback (that one, a primary change, a disconnect, a fresh STATE
that says it cannot play, a hello from the phone the alert is routed to). Between warnings run `python tools/dms_device.py ble` now and then and note
the top-level `target` (must be 1). Also time the first audible tone of each warning: film the phone
with the dashcam's USB log in frame (or log the player's first `playing` status against the ALERT's
arrival).

Pass: `max_ms` under 750 (the default `ack_ms`), `no_ack` 0 and `late` 0, `alerts_confirmed` equal to
`alerts_routed` minus the alerts the phone could not play (`fallback_cannot`), `fallback_lost` 0 and
`fallback_quiet` 0 in every row, every sampled `target` 1, and the first tone within 750 ms of the
ALERT in at least 19 of the 20 warnings. A non-zero `no_ack` in a background row means the phone did
not wake or answer in time (iOS: the ALERT did not wake RoadWise; Android: the DashPal notification
was missing or RoadWise was frozen): a finding for the app (`src/dashcam/link.ts`, the drive-sense
DashPal link service).

| phone | app state | run (min) | routed | confirmed | n | min (ms) | mean (ms) | max (ms) | no_ack | late / late_max (ms) | fallback_lost | fallback_quiet | target samples (n, all 1?) | tone ≤ 750 ms (of 20) | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iOS | foreground | | | | | | | | | | | | | | |
| iOS | background, locked, no drive (≥ 10 min) | | | | | | | | | | | | | | |
| Android | foreground | | | | | | | | | | | | | | |
| Android | background, locked, no drive (≥ 10 min, Doze) | | | | | | | | | | | | | | |

**Critical alerts on the phone.** In each background row, also provoke 20 critical alerts (close your
eyes until the wake alarm sounds, at least 20 s apart). Pass: the wake alarm on the phone and the
buzzer silent, `ack_latency` under 400 ms for at least 19 of 20 (note how often `no_ack` moved: each
one is the buzzer taking the critical at 400 ms). Then, with a critical sounding on the phone, turn the
phone's Bluetooth off: the buzzer takes the critical in rhythm within 1.5 s (`fallback_quiet` + 1)
or at once if the link drops first.

**A phone that cannot play.** With the phone connected and RoadWise in the background, provoke a
glance warning in each case: a cellular call, a VoIP call, the phone ringing, the alert style set to
vibration only, the media volume at a step under a quarter (and the next step up, which must play on
the phone), wired headphones, a USB-C headset and an LE-audio headset (Android 13 or later). Pass:
the buzzer plays each one at once and the phone vibrates and shows it. With car Bluetooth audio
(or CarPlay) or a hearing aid as the output, the phone plays it and the buzzer stays silent.

### 3b. No-face alert (the phone's speed)

The no-face alert (ALERT sound 6) sounds only while the phone reports the car moving at 10 km/h
(6 mph) or more during a recorded drive (held 3 s with three different readings, or 6 s), and only
through a live phone: with no phone, or one whose
STATEs stopped, the dashcam stays silent (`docs/BLE_PROTOCOL.md` §5, `docs/DESIGN.md` §4).  It cannot
be checked without a moving car.

Setup: a car driven by someone else, the dashcam aimed at a passenger tester, the phone recording a
drive in RoadWise, connected and able to play; `python tools/dms_device.py ble` and the USB log open
on a laptop.

1. The tester faces the camera 5 s or more, then leans out of view (or covers the lens) at 10 km/h
   or more (counted as moving about 3 s after the speed first reaches it). Expected: the phone's glance tone
   about 4 s later with "Driver not visible", then the
   tone every 5 s; no buzzer; no `fallback_*` counter moves.
2. During the absence, wave a hand through the view for a single moment. Expected: no stop, no new
   banner or voice line.
3. Slow below 10 km/h. Expected: silent within about 3-4 s of the phone's GPS reading (at most one
   more tone).
4. With the alert sounding, end the drive in the app. Expected: silent within about 4 s.
5. With the alert sounding, turn the phone's Bluetooth off. Expected: silent within the STATE's TTL
   (3 s), and never a beep on the buzzer, whatever supervision timeout the phone chose.
6. Repeat 1 with no phone connected. Expected: never a sound; `FACE_LOST` in `events.jsonl` with
   `audible` 0.
7. Repeat 1 with the phone unable to play (a call in progress). Expected: two short beeps every 5 s
   on the dashcam's buzzer (ALERT_FALLBACK cause 3).
8. Aim the camera away before the drive and drive at 10 km/h or more, in daylight. Expected: the
   alert from about 30 s after the car counts as moving.
9. The tester drops the head forward quickly out of view at speed. Expected: the no-face tone at
   about 4 s, the critical alarm on the phone at about 9 s (the buzzer silent while the phone plays it).
10. On each Android phone used, check that the location reports a speed accuracy (the alert depends
    on it: without one the phone never sends a speed); record the phones that do not.
11. At speed with the face in view, turn the phone's Bluetooth off, and about 2 s later the tester
    drops the head forward quickly out of view and stays out 15 s. Expected: never a sound on the
    buzzer (no no-face tone, no critical at ~9 s, although the dashcam still holds the phone's last
    speed for 10 s); `FACE_LOST` in `events.jsonl` with `audible` 0 and no `UNRESPONSIVE`.
12. At speed the tester looks down until the glance warning sounds, turns the phone's Bluetooth off,
    and within 1 s leans out of view for 40 s, then sits back looking down 3 s, then at the road.
    Expected: no critical on the buzzer when the face is back (the pending `UNRESPONSIVE` is dropped
    at 30 s of absence); `LONG_GLANCE` and a `FACE_LOST` with `audible` 0 in `events.jsonl`, no
    `UNRESPONSIVE`.
13. In daylight at speed, the tester faces the camera 5 s, then covers the lens with a palm for 20 s.
    Expected: the no-face tone about 4 s after covering, every 5 s, stopping about 1 s after
    uncovering; in `features.csv` `scene_luma` below 20 on the covered frames (if it stays at 20 or
    more, the cover counted as an ordinary absence: report the values).
14. A night drive in a dark cabin, the tester facing forward 5 min. Expected: no tone. Then, with the
    face tracked, the tester turns to the back seat for 10 s and faces forward again. Expected: the tone
    about 4 s after the turn, stopping about 1 s after facing forward. If it keeps sounding, record for
    how long (it stops at the latest 15 s after the face was lost, `quality.blind_turn_s`): the face was
    not found again in the dark. Record `scene_luma` from `features.csv` for frames with and without a face; if the face goes
    undetected while `scene_luma` is 20 or more, report the values (`quality.blind_luma_lo` is tuned
    from them).
15. Stopped at a light (or parked with the drive recording) for 2 min, the tester out of view. Expected:
    never a tone; `FACE_LOST` with `audible` 0 at most.
16. At speed, five quick shoulder checks of about 1.5 s with about 0.5 s back facing the road between
    them. Expected: record whether the tone sounds (each check passes the 1-s drain floor,
    `quality.face_drain_below_s`, so the checks add up and it can sound in the third; a figure for tuning
    the drain, no expected value).
17. A second person in the rear seat, visible to the camera. At speed the tester turns fully away for
    3 s and back. Expected: the status line shows "another face (re-detecting)" while away and the
    tester's face tracked within 0.5 s of turning back; no `FACE_LOST` for a turn under 4 s.
18. Drive toward a low sun (backlit). Record the `FACE_LOST` count with the tester facing forward (a
    figure for later exposure tuning; no expected value).
19. At night, drive from a continuously lit road onto an unlit one with the tester facing forward.
    Record whether the tone sounds on the unlit stretch and the `scene_luma` and face luma of the last
    face frames (a figure for the stated limit; no expected value).

| step | phone | expected | seen (latency, s) | pass |
|---|---|---|---|---|
| 1 start at speed | | tone at ~4 s, then every 5 s, no buzzer | | |
| 2 single-frame return | | no stop, no new voice | | |
| 3 slow below 10 km/h | | silent within ~3-4 s | | |
| 4 drive ended | | silent within ~4 s | | |
| 5 Bluetooth off | | silent within 3 s, buzzer never | | |
| 6 no phone | | silent, FACE_LOST audible 0 | | |
| 7 phone cannot play | | buzzer two beeps every 5 s | | |
| 8 camera aimed away | | alert from ~30 s after moving | | |
| 9 quick head drop | | tone ~4 s, critical ~9 s | | |
| 10 Android speed accuracy | | reported | | |
| 11 Bluetooth off, then a head drop | | buzzer never, FACE_LOST audible 0, no UNRESPONSIVE | | |
| 12 glance warning, Bluetooth off, 40 s out of view | | no critical on the return, no UNRESPONSIVE | | |
| 13 lens covered in daylight | | tone ~4 s, stops ~1 s after uncovering; scene_luma < 20 | | |
| 14 dark cabin | | no tone facing forward; tone ~4 s after a turn, stops ~1 s after facing forward (at the latest 15 s after the loss: record how long); scene_luma values | | |
| 15 stopped, out of view | | never a tone | | |
| 16 five shoulder checks | | record (no expected value) | | |
| 17 rear passenger visible | | "another face (re-detecting)", driver back within 0.5 s | | |
| 18 low sun | | FACE_LOST count (no expected value) | | |
| 19 lit road onto unlit | | record tone and luma (no expected value) | | |

## 4. Tone distinctiveness

The phone plays four DashPal tones (RoadWise `assets/sounds/`, generated by `scripts/make-tones.js`):
`dp_glance` (eyes on the road: `LONG_GLANCE`, `VATS`; also the no-face alert, every 5 s with its own
voice line), `dp_drowsy` (the fatigue
warnings), `dp_wake` (critical alerts) and `dp_phone` (`PHONE_PATTERN`, `PHONE_HANDHELD`). Each must
be recognisable alone, without the others to compare.

**How the tones are played.** The app has no control that plays these four tones on the phone:
Settings › DashPal › "Play test sound" sends the dashcam a test-sound command for the glance sound,
and the dashcam plays it on its own buzzer, not on the phone. A real routed alert also adds a
vibration, and a voice line on its first play, which would give the tone away. So the test plays the
WAV files themselves: copy `assets/sounds/dp_glance.wav`, `dp_drowsy.wav`, `dp_wake.wav` and
`dp_phone.wav` from the RoadWise repository (the files the app bundles,
`src/core/alerts/adapters.ts`) onto the test phone and play them from its files app or any audio
player. RoadWise plays its tones on the media stream, so a file
player uses the same volume control and the same output: the loudspeaker, or the car's Bluetooth
audio when the phone is connected to it.

1. Listeners: at least 5 people who did not design the tones. Teach them once: play each WAV twice
   with its meaning, through the output under test.
2. Place: a car on a road with the engine running and the radio at a normal level from the car
   itself, not from the test phone (a file player on the phone stops the phone's own music, where
   RoadWise only ducks it): parked and idling, or as a passenger while someone else drives. Note
   the noise source.
3. Blind test, run twice per listener, once per output:
   - **phone loudspeaker:** the phone not connected to the car's Bluetooth audio (disconnect it
     from the car in the phone's Bluetooth settings);
   - **car Bluetooth audio:** the phone connected to the car's Bluetooth media audio, the car's
     source set to Bluetooth, its volume at the level the driver uses.

   A helper plays the four WAV files in a random order, 10 plays of each (40 in all), at the
   phone's media volume as set for driving; the listener, not seeing the screen, names each one. A
   new random order for each run:
   `python -c "import random; s=['dp_glance','dp_drowsy','dp_wake','dp_phone']*10; random.shuffle(s); print('\n'.join(s))"`
4. Record each listener's confusion counts (played → named) per output.

Pass: every listener names every tone correctly in at least 9 of its 10 plays, on both outputs. A
tone pair that is confused more than once by any listener on either output is a finding for the app
(the tone design is in `scripts/make-tones.js`).

| listener | output | noise | dp_glance correct /10 | dp_drowsy /10 | dp_wake /10 | dp_phone /10 | confusions (played → named, count) | pass |
|---|---|---|---|---|---|---|---|---|
| 1 | phone loudspeaker | | | | | | | |
| 1 | car Bluetooth | | | | | | | |
| 2 | phone loudspeaker | | | | | | | |
| 2 | car Bluetooth | | | | | | | |
| 3 | phone loudspeaker | | | | | | | |
| 3 | car Bluetooth | | | | | | | |
| 4 | phone loudspeaker | | | | | | | |
| 4 | car Bluetooth | | | | | | | |
| 5 | phone loudspeaker | | | | | | | |
| 5 | car Bluetooth | | | | | | | |

## 5. Bluetooth internal RAM

The guards (`firmware/xiao_esp32s3_sense/main/app_config.h`): Bluetooth starts only with at least
`APP_BLE_INTERNAL_BUDGET` = 48 KB (49152 B) of internal RAM free, and is shut down again if less than
`APP_BLE_INTERNAL_FLOOR` = 24 KB (24576 B) stays free after its init. Both are estimates. With
`device.ble` 1 the model arenas leave the 48 KB free at boot as well (on top of the 40 KB
`APP_INTERNAL_RESERVE_BYTES`), and the arenas that then fit move back to internal RAM after
Bluetooth has started.

1. `python tools/dms_device.py reboot`, then `python tools/dms_device.py log > boot_ble_on.log`.
   Copy the lines `[before Bluetooth] free internal ...`, `Bluetooth started: N phone(s) paired,
   internal RAM A -> B B free`, `[after Bluetooth] ...`, each `tflm: <model>: arena ... in internal RAM /
   PSRAM` and `... now in internal RAM`, and `[after moving model arenas to internal RAM] ...`.
2. `python tools/dms_device.py ble`: `heap_internal_before`, `heap_internal_after` (they equal A and
   B; B is read right after NimBLE's init, before the NimBLE host task and the `ble_link` task, 4 KB
   stack, are created).
3. Steady state, after 2 minutes with a phone connected: `python tools/dms_device.py stats`
   (`heap_internal`), and the status line's `free RAM X KB internal (lowest since boot Y)` from
   `log`.
4. The same boot and steady readings with Bluetooth off: `python tools/dms_device.py ble off`,
   `reboot`, `log > boot_ble_off.log`, `stats` after 2 minutes; then `ble on` and `reboot` to
   restore. With Bluetooth off the arenas are placed without the 48 KB reserve, so their placement may
   differ: record it.

Derived: Bluetooth's init cost = `heap_internal_before - heap_internal_after`; its full steady cost =
steady `heap_internal` with Bluetooth off minus with it on (this includes the tasks and
connection buffers but also any arena placed differently: compare the placement lines).

Pass: `state` `running`, `heap_internal_before` ≥ 49152 and `heap_internal_after` ≥ 24576, each with
its margin recorded, and no boot step halts for internal RAM. Note whether the steady lowest-since-boot
internal RAM stays above `APP_STREAM_MIN_INTERNAL_BYTES` (24 KB), below which the USB viewer falls back
to its slower JPEG encoder.

| reading | Bluetooth on | Bluetooth off |
|---|---|---|
| `heap_internal_before` / `[before Bluetooth]` free internal (B) | | – |
| `heap_internal_after` / `Bluetooth started ... -> B` (B) | | – |
| init cost before − after (B) | | – |
| margin over the 48 KB start guard (B) | | – |
| margin over the 24 KB floor (B) | | – |
| arenas in internal RAM at boot (model: placement) | | |
| arenas moved to internal RAM after Bluetooth | | – |
| steady `stats` `heap_internal` (B), phone connected | | |
| status line lowest since boot (KB) | | |
| steady cost: off − on (B) | | |

## 6. Frame rate with Bluetooth on and off

Measured so far (firmware 3.5, 2026-10-18; the rows filled in below): 20.7–21.8 fps with a face
tracked (`replay on`, Bluetooth advertising, no phone), 18.1–18.5 fps with an empty view. The
status line every 10 s reads `status: up T s | N frames, F fps over 10 s | ...`.

1. For a repeatable face, send `replay on` (section 0: a serial terminal): the pipeline then
   processes the stored test frame instead of the camera image. Send `replay off` after the case.
   Repeat the cases marked live face with a person in front of the camera in steady light.
2. `python tools/dms_device.py monitor > fps_<case>.log`; wait 3 minutes after boot, then take 6
   consecutive status lines (60 s).
3. Cases: Bluetooth off (`ble off`, `reboot`); Bluetooth on with no phone (advertising); Bluetooth on
   with a phone connected and a drive recording (STATE every second). Restore with `ble on`,
   `reboot`.
4. From each block of status lines also copy the window averages line (`frame period ... (core 1)`,
   `core 0 back end ...`).

| case | face source | fps (6 windows: min / mean / max) | core 1 frame period (ms) | core 0 back end (ms) | arenas internal | notes |
|---|---|---|---|---|---|---|
| Bluetooth off | replay | | | | | |
| Bluetooth on, advertising | replay | 20.72 / 21.32 / 21.82 | 46.3–47.4 | 33.2–33.7 | eye; gaze working memory after Bluetooth | 2026-10-18, 12 min (71 windows); logs written, buzzer off (`device.buzzer_gpio` -1) |
| Bluetooth on, advertising | empty view (detector on every frame) | 18.12 / 18.35 / 18.47 | 54.1–54.2 | 17.8–17.9 | as above | 2026-10-18, 45 s |
| Bluetooth on, advertising (firmware 3.6) | replay | 20.92 / 21.20 / 21.61 | | | as above | 2026-10-27, 8 windows; firmware 3.5 on the same board just before: 21.02 / 21.25 / 21.71 (6 windows) |
| Bluetooth on, phone, drive recording | replay | | | | | |
| Bluetooth off | live face | | | | | |
| Bluetooth on, phone, drive recording | live face | | | | | |
| Bluetooth on, phone | empty seat (detector on every frame) | | | | | |

Pass: no fixed number; the measured rate replaces the estimate in PROD_SPEC.md. Report the
difference between Bluetooth off and on.

## 7. Chip temperature soak with Bluetooth on

Seeed rates the XIAO ESP32S3 Sense to 65 °C. Inference pauses at 80 °C chip temperature and resumes
below 70 °C (`device.overheat_c` / `device.overheat_clear_c`, defaults in `main/app_settings.c`).

1. Board mounted as in the car (or on the desk, room temperature noted), `device.ble` 1.
2. `python tools/dms_device.py reboot`, then `python tools/dms_device.py monitor > soak_<case>.log`
   for at least 30 minutes. Every 10 s the status block's `face ...` line carries the chip
   temperature (`... | 57.3 C | free RAM ...`).
3. Cases: a phone linked with a drive recording; no phone (advertising only); each once with a face
   in view and once with an empty seat (the detector on every frame).
4. From the log: the temperature at 1, 5, 10, 20 and 30 minutes, the steady value and the time to
   reach it (within 1 °C over 5 minutes). Any overheat pause is a finding: the log line
   `chip at T C (>= 80): OVERHEATED`, the LED's triple blink, and on the phone Settings › DashPal
   dropping from "Connected · Monitoring" to plain "Connected" (the dashcam reports itself paused).

| case | ambient (°C) | 1 min | 5 min | 10 min | 20 min | 30 min | steady (°C) | time to steady (min) | vs 65 °C rating | paused? |
|---|---|---|---|---|---|---|---|---|---|---|
| phone, drive, face | | | | | | | | | | |
| phone, drive, empty seat | | | | | | | | | | |
| no phone, face | | | | | | | | | | |
| no phone, empty seat | | | | | | | | | | |

Pass: the steady chip temperature stays below the 80 °C pause with margin; record how far it is above
or below the 65 °C rating.

## 8. Current draw

Put the USB power meter between the supply and the board's USB-C (a laptop port or a 5 V car
adapter). Read the voltage and the current; average over 1 minute for each case (most meters show
mAh: read it over a timed minute).

| case | V | mA (1 min mean) | W | notes |
|---|---|---|---|---|
| booting (first 30 s, peak) | | | | |
| monitoring, face, Bluetooth off | | | | |
| monitoring, face, Bluetooth on, advertising | | | | |
| monitoring, face, phone connected, drive recording | | | | |
| a continuous alert on the buzzer | | | | |
| deep sleep (the `sleep` console line, section 0; BOOT wakes) | | | | |

Derived: a live 12 V socket with the ignition off drains about W × 24 / (12 × converter efficiency)
Ah a day from the car battery (use 0.85 for the converter if it is unknown).

## Recording the results

1. Fill in the tables above and commit this file with the date of the run.
2. Carry the numbers into PROD_SPEC.md: the Performance section (frame rate), the Bluetooth start-up
   paragraph (internal RAM), the Limits section's "Not yet measured" items (remove each item that is
   now measured and state the measured value where the rule is described), and the overheat /
   temperature paragraph.
3. Firmware sources and docs: the `APP_BLE_INTERNAL_BUDGET` / `APP_BLE_INTERNAL_FLOOR` comment in
   `main/app_config.h` (say measured, with the numbers; change the guards themselves only as a
   separate decision), `docs/COMPACT_PIPELINE.md` (a measured-on-the-board table for firmware 3.5),
   `docs/DESIGN.md` (the heat and power paragraph).
4. The RoadWise app: `PRODUCT.md` (its "not yet measured on hardware" item and the DashPal testing
   line) and `product spec v3.md` (its open DashPal hardware item), with the pairing, reconnect,
   latency and tone results.
5. Any setup over 10 s in section 1b (H6), or any row of section 1 that fails, blocks release until its
   cause is fixed. Record the phone and version.
