# DashPal hardware validation

The board-and-phone measurements that the host tests cannot make: pairing and reconnects on iOS and
Android, the alert confirm latency, whether the four DashPal tones can be told apart by ear,
Bluetooth's internal-RAM use against its guards, the frame rate with Bluetooth on and off, the chip
temperature over a long run with Bluetooth on, and the current draw. Each section names the exact
commands, what to write down and what passes. Fill in the result tables in this file, then carry the
numbers into the documents listed in [Recording the results](#recording-the-results).

Everything the link logic does is already tested on the host (`tests/test_ble_link.py`,
`tests/test_ble_sim.py`, `tests/test_ble_proto.py`, and the RoadWise `npm run e2e:dashpal` against
`firmware/host/ble_sim.c`). The host tests cannot show radio timing, the phone operating systems'
Bluetooth behaviour, real RAM, the real frame rate, heat or sound in a car.

**Safety:** never look away from the road on purpose, or provoke any alert, while the car is moving.
Every alert in this checklist is provoked at a desk or in a parked car with the engine off or idling.

## 0. Setup

| item | what to use |
|---|---|
| board | Seeed XIAO ESP32S3 Sense with the Sense camera board, KY-012 active buzzer wired (or the passive variant), a microSD card |
| firmware | dms-core 3.3 built from this repository at the commit under test (it must include the `ack_latency` block in `ble`): see below |
| laptop | this repository, Python with `pyserial` (`pip install pyserial`), USB-C cable to the board |
| phones | one iPhone and one Android phone, each with a RoadWise development build (EAS dev client) from the `V2` branch |
| other | a stopwatch (or the phone's screen recording), a USB power meter (USB-A or USB-C inline, 10 mA resolution or better), a metal box that blocks radio (a biscuit tin with a lid, or an **unplugged** microwave oven), a thermometer for the room or cabin |

1. Build and flash (WSL; see `firmware/xiao_esp32s3_sense/README.md` section 11):
   ```
   . ~/esp/esp-idf/export.sh
   cd firmware/xiao_esp32s3_sense
   idf.py -B build build
   python ../../tools/build_models_partition.py
   python ../../tools/release_firmware.py
   ```
   For a first bring-up flash the merged image (`./flash.sh <port>` or `flash.bat`). It clears NVS
   and with it every pairing. To reflash later without losing the bonds, flash only the app:
   `idf.py -B build -p <port> app-flash`.
2. Find the board: `python tools/dms_device.py ports` must list one port marked `<- ESP32-S3`.
   Every later command finds it on its own (or pass `--port COM7` / `--port /dev/ttyACM0`).
3. Check it: `python tools/dms_device.py stats` (storage mounted, buzzer pin, `"muted":0`) and
   `python tools/dms_device.py beep` (every rhythm plays).
4. Settings at their defaults: `python tools/dms_device.py config` shows no overrides of
   `device.ble`, `device.ble_ack_ms`, `device.overheat_c`, `device.overheat_clear_c`, `distraction.*`
   or `alerts.*` (`unset` any, then `reboot`).
5. Record the run:

| field | value |
|---|---|
| date, tester | |
| board (MAC from `ble` `addr`), variant (active / passive) | |
| firmware commit (`git log -1 --oneline`) | |
| iPhone model, iOS version | |
| Android model, Android version | |
| RoadWise app commit, build | |
| room or cabin temperature (°C) | |

Useful readings, used throughout:

- `python tools/dms_device.py ble`: the Bluetooth status as JSON. `state` (`running`, or `failed`
  with `reason`), `bonds`, `window_open`, `ack_ms`, `heap_internal_before` / `heap_internal_after`,
  per link `authorized`, `synced`, `encrypted`, `bonded`, `interval_ms`, `latency`, `timeout_ms`,
  `mtu`, `state_flags`, the `counters` (`alerts_routed`, `alerts_confirmed`, `fallback_no_ack`,
  `fallback_cannot`, `fallback_lease`, `buzzer_joined`, `terminated`, ...) and `ack_latency`.
- `python tools/dms_device.py monitor > run.log`: the progress log since power-up, then every
  console line live (frame lines left out). Lines carry the milliseconds since boot:
  `I (48211) ble: phone connected (conn 1)`. Only one program can hold the serial port at a time:
  stop `monitor` (Ctrl+C) before running another command.
- A console line `dms_device.py` has no subcommand for (`replay on`, `replay off`, `sleep`): type it
  in a serial terminal at 115200 baud (`idf.py -p <port> monitor`, PuTTY), then close the terminal.
- `python tools/dms_device.py log`: the progress log since power-up (boot steps, the heap lines,
  the status lines).
- `python tools/dms_device.py stats`: `heap_internal`, `heap_psram`, `temp` and a `ble` summary.

## 1. Pairing

Do this once per phone, starting with no bonds (`python tools/dms_device.py ble unpair`, then
`reboot`; on iOS also Settings › Bluetooth › DashPal-XXXX › Forget This Device). With no bonds the
pairing window is open for the first 10 minutes after boot; later, `ble pair` opens it for 120 s.

1. Start `python tools/dms_device.py monitor > pair_<phone>.log`.
2. On the phone: RoadWise › Settings › DashPal › set up (or the onboarding step "Find my
   DashPal"). Start the stopwatch at the tap.
3. Answer "Is your DashPal beeping and flashing?" with yes as soon as the dashcam beeps and
   flashes. Accept the operating system's pairing prompt if one appears.
4. Stop the stopwatch when Settings › DashPal shows the DashPal connected.
5. Stop `monitor`, then `python tools/dms_device.py ble`: `bonds` 1 (2 after the second phone), the
   link with `authorized` 1, `synced` 1, `encrypted` 1, `bonded` 1, `mtu` 247, `interval_ms`
   15–30, `timeout_ms` 6000.
6. In `pair_<phone>.log`: the times of `phone connected (conn N)` and `conn N encrypted (new bond)`
   (the dashcam played its paired sound and the identify LED pattern).

Pass: the phone pairs on the first attempt with no step other than the yes and the operating
system's own prompt, and `ble` shows the link authorized and synced.

| phone | tap → connected (s) | log: connected → encrypted (ms) | attempts | mtu / interval / timeout | prompts seen | pass |
|---|---|---|---|---|---|---|
| iOS | | | | | | |
| Android | | | | | | |
| second phone ("Add another phone", window by `ble pair`) | | | | | | |

## 2. Reconnect

Phone paired and connected, RoadWise in the foreground with no drive unless a row says otherwise.
Keep `python tools/dms_device.py monitor > reconnect_<phone>.log` running (except for the power
cycle). For each case, time from the moment the cause is removed to the moment the link is back:
the dashcam's `conn N encrypted: ...` line (authorized) and the app's DashPal chip / Settings ›
DashPal showing connected. Repeat each case 3 times.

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
`counters.terminated` and `rx_unauthorized` did not grow (`ble` after the runs): a reconnecting
bonded phone is never treated as a stranger.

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
2. Routing needs the phone to hold the audio lease and the alert to be allowed to sound:
   - **foreground:** RoadWise open on any screen, no drive, sound on. With no drive the dashcam has
     no speed, so alerts sound as with no phone.
   - **background:** indoors (no GPS fix), start a drive in RoadWise (it starts while the phone has
     no speed reading), then lock the screen. `ble` must show the link's `state_flags` with
     drive-active (4) set and speed-valid (8) clear: no known speed, alerts may sound.
3. Sit in front of the dashcam until it is calibrated, then provoke 20 glance warnings: look down at
   your lap until the warning sounds on the phone (the look-away budget is 3.5 s), then look back at
   the road. Leave at least 20 s between them (a glance warning within 15 s of the last one is
   logged without sound).
4. `python tools/dms_device.py ble`: copy `ack_latency`, `counters.alerts_routed`,
   `counters.alerts_confirmed` and the `fallback_*` counters.

Pass: `max_ms` under 750 (the default `ack_ms`), `no_ack` 0 and `late` 0, `alerts_confirmed` equal to
`alerts_routed` minus the alerts the phone could not play (`fallback_cannot`).

| phone | app state | routed | confirmed | n | min (ms) | mean (ms) | max (ms) | no_ack | late / late_max (ms) | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| iOS | foreground | | | | | | | | | |
| iOS | background, locked, drive recording | | | | | | | | | |
| Android | foreground | | | | | | | | | |
| Android | background, locked, drive recording | | | | | | | | | |

## 4. Tone distinctiveness

The phone plays four DashPal tones (RoadWise `assets/sounds/`, generated by `scripts/make-tones.js`):
`dp_glance` (eyes on the road: `LONG_GLANCE`, `VATS`, `FACE_LOST`), `dp_drowsy` (the fatigue
warnings), `dp_wake` (critical alerts) and `dp_phone` (`PHONE_PATTERN`, `PHONE_HANDHELD`). Each must
be recognisable alone, without the others to compare.

1. Listeners: at least 5 people who did not design the tones. Teach them once: play each WAV twice
   with its meaning, through the test phone's loudspeaker.
2. Place: a car on a road with the engine running and the radio or music at a normal level
   (parked and idling, or as a passenger while someone else drives). Note the noise source.
3. Blind test: a helper plays the four WAV files from the phone in a random order, 10 plays of each
   (40 in all), at the phone's alert volume; the listener, not seeing the screen, names each one.
   A random order:
   `python -c "import random; s=['dp_glance','dp_drowsy','dp_wake','dp_phone']*10; random.shuffle(s); print('\n'.join(s))"`
4. Record each listener's confusion counts (played → named).

Pass: every listener names every tone correctly in at least 9 of its 10 plays. A tone pair that is
confused more than once by any listener is a finding for the app (the tone design is in
`scripts/make-tones.js`).

| listener | noise | dp_glance correct /10 | dp_drowsy /10 | dp_wake /10 | dp_phone /10 | confusions (played → named, count) | pass |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | |
| 2 | | | | | | | |
| 3 | | | | | | | |
| 4 | | | | | | | |
| 5 | | | | | | | |

## 5. Bluetooth internal RAM

The guards (`firmware/xiao_esp32s3_sense/main/app_config.h`): Bluetooth starts only with at least
`APP_BLE_INTERNAL_BUDGET` = 48 KB (49152 B) of internal RAM free, and is shut down again if less than
`APP_BLE_INTERNAL_FLOOR` = 24 KB (24576 B) stays free after its init. Both are estimates. With
`device.ble` 1 the model arenas leave the 48 KB free at boot as well (on top of the 40 KB
`APP_INTERNAL_RESERVE_BYTES`), and the arenas that then fit move back to internal RAM after
Bluetooth has started.

1. `python tools/dms_device.py reboot`, then `python tools/dms_device.py log > boot_ble_on.log`.
   Copy the lines `[before Bluetooth] free internal ...`, `Bluetooth started: N bond(s), internal
   RAM A -> B B free`, `[after Bluetooth] ...`, each `tflm: <model>: arena ... in internal RAM /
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

The current figure, about 20 fps with a face tracked, is a projection. The status line every 10 s
reads `status: up T s | N frames, F fps over 10 s | ...`.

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
| Bluetooth on, advertising | replay | | | | | |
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
   reach it (within 1 °C over 5 minutes). Any `overheat` pause (LED triple blink, the phone shows the
   dashcam paused) is a finding.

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
   separate decision), `docs/COMPACT_PIPELINE.md` (a measured-on-the-board table for firmware 3.3),
   `docs/DESIGN.md` (the heat and power paragraph).
4. The RoadWise app: `PRODUCT.md` (its "not yet measured on hardware" item and the DashPal testing
   line) and `product spec v3.md` (its open DashPal hardware item), with the pairing, reconnect,
   latency and tone results.
