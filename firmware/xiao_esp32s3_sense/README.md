# Driver-monitoring dashcam — Seeed XIAO ESP32S3 Sense

A self-contained, **camera-only** driver monitor with an audible alarm. The supplied camera captures
the face; the firmware infers gaze direction and uses face landmarks to flag prolonged looks away,
eye closures, and fatigue indicators, and sounds them on a **KY-012 active buzzer** soldered to the
header. No GPS, IMU, external illuminator, external LED, microphone input, or other sensor module is
used. Wi-Fi and Bluetooth are not used.

Per frame, **about 12 frames a second**: camera → compact int8 face model (478 landmarks) →
compact int8 eye model (lids and iris of both eyes) on core 1; compact gaze network → **dms-core** →
KY-012 buzzer + built-in LED, USB-serial events, flash logs and clips on core 0, one frame behind.
The int8 BlazeFace detector runs only to find a face.  Calibration, thresholds, storage layout and
retention policy are unchanged.  The models and measurements: [`docs/COMPACT_PIPELINE.md`](../../docs/COMPACT_PIPELINE.md).

**No microSD card needed.**  Everything lives in the board's own 8 MB flash (see "Memory map" below):
the firmware, the models, and a 1.44 MB file system for the settings, the trip logs and the
event clips.  Settings are changed and logs / clips downloaded
over the USB cable with `tools/dms_device.py` (or any serial terminal).

**Frame rate (firmware 3.2, measured on the board, section 9):** 16.9–17.9 fps with a face
tracked (every model on: the round-3 face and eye models with the eye-state head, the egaze gaze
ensemble R3, the phone-at-ear model; 17.2–17.7 with the round-2 gaze model C3 and the previous
landmark models, kept in `models/*_c3.*` / `models/*_lmold.tflite` for rollback),
16.1–17.9 fps while the USB viewer streams (`--half`; the viewer then gets core 0's little idle
time, a frame every ~10 s — `view --preview` stays fast); 9.6–13 fps while no face is
in view (the compact detector looks for one on every frame).  Firmware 2.x ran 0.07–0.1 fps.

---

## 1. Parts

* **Seeed Studio XIAO ESP32S3 Sense**, with the supplied camera expansion board seated and
  camera connected; 8 MB flash and 8 MB PSRAM.
* A **KY-012 active buzzer module** (3 pins: `S`, middle, `-`) and three short wires.
* A **USB-C data cable** and a computer for installation and log downloads.
* USB power during operation; in a car, use a suitable 12 V-to-5 V USB adapter.

Leave the microSD slot empty. The only soldering is the buzzer's three wires; no antenna, sensor
breakout, or camera modification is required. The microphone on the Sense board is unused.

Seeed currently ships an OV3660 camera instead of the earlier OV2640; the included camera driver
supports both. The existing optical defaults and model validation use the OV2640 setup and are
unchanged; camera orientation, frame timing and optical accuracy still need hardware verification.
[Seeed specifications](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/).

## 2. Hardware setup

With power disconnected, seat the Sense camera board and check its camera connection. Solder the
KY-012: `S` → **D0**, `-` → **GND** (the middle pin is unused on a standard KY-012). Connect USB-C to the computer. The firmware
uses the camera pins, native USB, the buzzer pin (D0 / GPIO1 by default), the on-board active-low
LED (GPIO21), and the on-board BOOT button (GPIO0). If the buzzer is on another header pin, set
`device.buzzer_gpio` (section 4). See [`PERIPHERALS.md`](PERIPHERALS.md) for the wiring, the pin
choices and every buzzer sound.

**Passive buzzer instead of the KY-012?** A passive buzzer (no oscillator of its own) needs the
**passive firmware variant**, which drives the pin with PWM tones: a piezo element goes directly on
D0 through 100–220 Ω, and a magnetic buzzer goes through a small NPN transistor
([wiring and tones](PERIPHERALS.md#passive-buzzer-optional-firmware-variant)). Flash that variant
with `flash.sh <port> passive` / `flash.bat COMx passive`, or build it as in section 11. The
standard firmware only clicks a passive buzzer.

## 3. Flash the firmware

The release is one merged image: bootloader, partition table, application and the models
partition (the int8 detector, the compact face, eye and gaze models).  It ends before the storage
partition, so **re-flashing a new release keeps your settings and logs**.
On the first boot the firmware formats the empty storage partition by itself (≈ 1 s, once).

**Option A — browser (Chrome or Edge, no install).**  From this repository's `firmware` folder run
`python -m http.server 8000`, open <http://localhost:8000/webflash/>, plug the board in, click
*Install* and pick its port.

**Option B — esptool.**
```
pip install esptool
cd firmware/xiao_esp32s3_sense    # from the repository root
./flash.sh /dev/ttyACM0          # Linux  (macOS: /dev/cu.usbmodem…)
flash.bat COM7                   # Windows
```
which runs
```
esptool.py --chip esp32s3 --port <PORT> --baud 921600 write_flash --flash_mode dio --flash_freq 80m \
    --flash_size 8MB 0x0 ../release/dms_xiao_esp32s3_sense_merged.bin
```
(esptool 5 spells it `write-flash --flash-mode dio --flash-freq 80m --flash-size 8MB`.)

If the board is not detected: hold **BOOT**, plug the cable in, release BOOT (bootloader mode), flash,
then press **RESET**.  On Windows, if no COM port appears, install Espressif's USB JTAG/serial driver.
The individual images and their offsets are in `../release/flash_args.txt`.
After reset, run `python tools/dms_device.py monitor` (or open the USB console at 115200 baud and
type `log`): the boot replays from power-up as numbered steps (`boot 1/10: USB console ...` to
`boot complete`) under the firmware banner `dms-core 3.3 (...)`, a
`{"ready":1,...}` line appears after the buzzer's boot blip, and `stats` reports `"sensor_mode":"camera_only"`, `"buzzer_gpio":1` and `"storage":1`.
Run `python tools/dms_device.py beep`: the buzzer plays tier 1, 2 and 3 in turn. Check that per-frame lines report `gaze`,
`head`, `q`, and the measured stage times in `ms`. Allow at least a full frame period for `stats`.
During an upgrade, leave the browser's erase option off to retain existing settings and logs.

To wipe everything (settings, logs, clips) run `esptool.py --chip esp32s3 erase_flash` before
flashing, or tick *Erase device* in the browser installer.

### Memory map

| 8 MB flash | offset | size | contents |
|---|---|---|---|
| bootloader + partition table | 0x0 | 36 KB | |
| nvs, phy_init | 0x9000 | 28 KB | ESP-IDF system data: the Bluetooth bonds and the radio calibration |
| factory | 0x10000 | 1.5 MB | the application (about 1.13 MiB with Bluetooth) |
| models | 0x190000 | 5 MB | int8 face detector 0.2 MB, compact int8 face model 0.3 MB, compact int8 eye model 0.09 MB, compact gaze network 0.3 MB, the phone-at-ear model 0.13 MB, the `replay` test frame 0.6 MB (1.42 MB used; the face, eye and gaze models are copied to PSRAM) |
| storage | 0x690000 | 1.44 MB | LittleFS at `/data`: `config.json`, trip logs, event clips |

| 8 MB PSRAM (at run time) | size |
|---|---|
| TFLM tensor arenas (detector 0.6 MB, face and eye models 0.13 MB) | 0.72 MB |
| model copies (face, eye, gaze weights: faster to read than the flash mapping) | 0.7 MB |
| camera frames (4 × VGA RGB565: two in the pipeline, two being filled) | 2.4 MB |
| dms-core engine + front end (the one live calibration) | 0.5 MB |
| clip ring (the last ≥ 15 s of 320x240 JPEGs) + encoder buffers | 0.6 MB |
| viewer stream buffers (while streaming), log rings, console buffers | 0.8 MB |
| **free** | **≈ 3 MB** |

The gaze network's 97 KB workspace is in internal RAM (reserved first thing at boot).  The storage
partition has been at 0x690000 since release 2.2, so flashing keeps settings and logs; 3.3 grew the
application partition for Bluetooth and moved the models partition to 0x190000 (hashes in
`../release/models_partition.json` and `../release/release_manifest.json`).  Flashing the merged
image (or erasing the flash) clears NVS and with it every Bluetooth pairing.

## 4. Settings (over USB — no card)

Run the PC commands below from the repository root. The defaults suit a left-hand-drive car
with the camera in front of the driver; most installs change nothing.  Settings live in `config.json` on the board and are edited over the USB cable, before the
board goes into the car (or any time later).  With a PC and this repository:

```
pip install pyserial
python tools/dms_device.py set driver_side RHD          # right-hand drive (mirrors every zone)
python tools/dms_device.py set shadow_mode true         # log alerts, keep the buzzer silent
python tools/dms_device.py config                       # show what is stored
python tools/dms_device.py reboot                       # apply (settings are read at boot)
```
Every `set` is checked by the board itself: an unknown name or a bad value is refused with the reason
and nothing is stored.  `unset <name>` returns one setting to its default, `defaults` all of them.
To keep a whole file on the PC instead, edit a copy of [`config.example.json`](config.example.json)
and `python tools/dms_device.py push-config my_config.json` (checked on the PC first).

**Without Python**: open the board's port in any serial terminal at 115200 baud (e.g. the browser
terminal at <https://espressif.github.io/esptool-js/>, PuTTY, `screen`) and type the same commands:
`set driver_side RHD`, `config`, `reboot`.

The install settings:

| setting | default | meaning |
|---|---|---|
| `driver_side` | `LHD` | `LHD` left-hand drive, `RHD` right-hand drive (mirrors every zone) |
| `sensitivity` | `normal` | `low` / `normal` / `high`: look-away budget x1.15 / x1 / x0.85 (low capped at ADDW's 3.5 / 6 s) |
| `shadow_mode` | false | true: compute and log every alert; buzzer silent, no LED alert indication |
| `vehicle.assumed_speed_kmh` | 50 | legacy policy parameter, not a measurement; 50 selects the unchanged 3-s budget and enables calibration/alerts |

**Any** engine threshold can be set by its name in `dms/config.py` — e.g.
`set distraction.buffer_highway_s 3.2` or `set drowsiness.microsleep_s 1.2`; an invalid combination is
refused. Device settings:

| `device.` setting | default | meaning |
|---|---|---|
| `gaze_every_n` | 2 | run the gaze network on every Nth frame, counted from the first after an engine reset (in between the front end reuses the last gaze with its age; the landmark rules — eyes, head, mouth — run on every frame) |
| `redetect_every_n` | 1 | face detector cadence: 1 = every frame (validated), N = landmark tracking with a re-detection every N frames |
| `overheat_c` / `overheat_clear_c` | 80 / 70 | pause processing when the chip is this hot (parked in the sun) |
| `clips`, `clip_pre_s`, `clip_post_s` | on, 10, 5 | dashcam clips around every warning / critical alert |
| `clip_fps`, `clip_quality` | 1, 60 | JPEGs per second in a clip and their quality (a 15 s clip ≈ 150 KB of flash) |
| `log_features`, `serial_frames` | on, 1 | the feature log; the per-frame JSON on USB (`serial_frames` 0 off, 1 while a USB host — a PC — is attached, 2 always) |
| `buzzer_gpio` | 1 | GPIO of the KY-012 `S` wire: D0–D5 = 1–6, D7 = 44, D8–D10 = 7–9 (D6 refused); -1 = no buzzer |
| `buzzer_active_low` | false | true for a low-trigger buzzer board (sounds while its pin is LOW) |
| `buzzer_type` | the firmware variant's | `active` (0): on/off rhythms for an active buzzer; `passive` (1): PWM tones, passive firmware variant only (on the active firmware a passive buzzer only gets 50 Hz clicks). Normally left unset ([table](PERIPHERALS.md#passive-buzzer-optional-firmware-variant)) |
| `alert_sounds` | 1 | 1: one rhythm per kind of alert (looking away, drowsy, no face, unsafe behaviour, detection ready); 0: one per tier |
| `behavior` | 1 | the phone-at-ear model (~1.25 Hz on core 0, only with a face): PHONE_HANDHELD, a tier-1 advisory with the "unsafe behaviour" rhythm; 0 = off |
| `behavior_margin_q` | 32 | its hit margin in int8 logit steps: 32 strict (no false alerts on 10.8 h of held-out video), 12 balanced (higher recall; only after a shadow-mode check on your own driving) |
| `ble` | 1 | the Bluetooth link to the RoadWise phone app (section 6); 0 = off, alerts on the buzzer only (`ble on` / `ble off` on the console) |
| `ble_ack_ms` | 750 | a phone playing an alert must acknowledge it within this (300-1500 ms), or the buzzer plays it |

### Upgrading from firmware 3.2

3.3 adds Bluetooth and moves the models partition (0x110000 -> 0x190000) to make room for a larger
application: **flash the merged image, or all four images of `../release/flash_args.txt`** (a 3.3
application alone does not find its models).  Settings, logs and clips are kept.  New: the `ble`
console commands and the `device.ble` / `device.ble_ack_ms` settings, the 5-press pairing gesture,
a one-blip boot sound.

### Upgrading from firmware 2.7

3.0 replaces the models: **flash the merged image** (or the models partition with the application;
a 3.0 application with a 2.x models partition halts at boot step 6: "the gaze network failed to load").
Settings carry over; `redetect_every_n` now defaults to 0 (the detector runs only to find a face).
The per-frame JSON's `ms` has `face` and `eye` where it had `mesh`.  The console adds `replay on|off`
(the stored test frame instead of the camera image: the frame rate with a face in view, with
nobody in front of the camera) and `bench`.

### Upgrading from firmware 2.6

2.7 adds `FACE_LOST`: a face that was in view for 5 s and is then gone for 3 s (turned around,
out of the camera's view) sounds the distraction warning until the gaze is back on the road, and
the critical alert 3 s later (`quality.face_lost_s`, `quality.face_lost_arm_s`).  Nothing to
configure.

### Upgrading from firmware 2.5

2.6 adds the live camera viewer (`python tools/dms_device.py view`, section 8), and the tiredness
alerts (FATIGUE_EARLY / DROWSY / SEVERE, from eye closure, yawns and nods) now sound during the
first minute's warm-up instead of being held silent with the gaze-based alerts.  Nothing to configure.

### Upgrading from firmware 2.4

2.5 adds the human-readable progress log on the USB console (section 8) and the slow-blink error
LED. Nothing to configure.  2.5.1 fixes two faults that halted 2.4 / 2.5 at boot step 6 (face
models): the face detector's TFLM arena was sized on the host and is too small on the chip (it is
now measured at boot), and the face-mesh file name was not found in the models partition.  Flash
the merged image.

### Upgrading from firmware 2.3 or earlier

2.4 adds the buzzer: solder it to D0 (or set `device.buzzer_gpio`). Existing settings load unchanged.

Normal flashing preserves `config.json`, logs and clips. Old `device.gps_baud`,
`device.speed_override_kmh`, `device.sleep_after_s`, `device.ir_mode`, `device.ir_on_below`, and
`device.ir_off_above` keys are ignored with a rejected-key warning at boot. Remove each with
`python tools/dms_device.py unset <key>`, then reboot. Other settings continue to load.
`tz_offset_min` and `units` remain accepted legacy engine settings but provide no camera-only
clock or speed measurement. Keep `vehicle.assumed_speed_kmh` at its default 50 for the documented
policy; a previously customized value remains in effect after an upgrade.

## 5. Install in the car

* **Camera position**: low and near the driver's line of sight — on top of the instrument cluster
  or the steering column — within about 20–30° of straight in front of the face, the whole face in
  view, not in direct sun.  The calibration removes the remaining offset; the device learns its own
  mount.
* **Power** from the 12 V socket through the USB adapter.  If the socket stays live with the
  ignition off, unplug the board when finished or send `sleep` over USB. There is no automatic
  parked sleep or motion wake. BOOT, RESET or a power cycle resumes operation.
* Keep the face well lit. The stock camera cannot provide reliable monitoring in darkness;
  poor light or unreadable eyes produces limited monitoring.

## 6. Using it

**First boot**: the built-in LED is solid while the models load
(a few seconds), then the buzzer blips once and:

| status LED | meaning |
|---|---|
| double blink every second | calibrating: learning where the road is (first minute of qualifying camera observations) |
| one short blink every 2 s | monitoring |
| fast blink (4 Hz) | no face in view |
| on 0.8 s / off 0.2 s | monitoring limited (eyes not readable: sunglasses, darkness, head turned away) |
| triple blink every 2 s | too hot: paused |
| solid | loading at boot, an active warning/critical alert, or a 1.5-s advisory/system acknowledgement |
| slow blink, 1 s on / 1 s off | **error**: boot halted, or the camera stopped delivering frames — read the reason with `python tools/dms_device.py log` |
| a quick flash every 250 ms | the Bluetooth pairing window is open (a new phone can pair) |
| flicker (10 Hz) | identify: the RoadWise app is asking "is this your DashPal?", or a phone has just paired |

Booting takes several seconds, and the first frame several more: a LED that stays solid for over a
minute means a boot step is stuck; the log names it (section 8).

Alerts sound on the KY-012 buzzer, one rhythm per tier: an advisory is one short beep; a warning
(a long look away, fatigue) is a double beep every second until it clears; a critical alert (eyes
closed, no reaction) is fast beeping that gets faster every 2 s until the eyes are open and on the
road. Calibration done is one long beep; a registered BOOT press two clicks
([full table](PERIPHERALS.md#ky-012-wiring)). The LED is solid while a warning or critical alert
sounds and for 1.5 s after an advisory or system sound. USB events include the exact type and tier;
`audible` counts what the buzzer sounded (or would have, in shadow mode). `mute` silences the buzzer
and the LED alert indication; `unmute` restores them. The configured `shadow_mode` also suppresses
engine alert requests while retaining logged detections.

**Just drive.**  There is nothing to set up per trip.  Every time the car (and so the board) is
switched on, the device calibrates afresh: it learns where "straight ahead" is for whoever is
driving in the first minute of qualifying camera observations.  During that warm-up the gaze-based
advisories and warnings wait (except the basic look-away budget); everything from the eyes and the
mouth does not: microsleep, sleep and unresponsive alerts, and the tiredness alerts, sound from the
first frame.  (The fatigue *score* still learns this driver's own blink / yawn baseline over the
first 10 minutes of driving; a microsleep raises the DROWSY tiredness warning during that time too.)  It keeps exactly one calibration — this driver's, in memory — and
stores none between drives, so a different driver, a moved seat or a re-mounted camera never
inherits a stale one.

The calibration then keeps adjusting itself for the whole drive:

* slow drift is followed continuously (at most 0.5° per minute);
* every 15 s the last 3 minutes of qualifying gaze are checked, and when the driver's "straight
  ahead" has moved by 2° or more (slumping, a steering-wheel or seat adjustment, changing light)
  the calibration jumps to the new position;
* when the driver's head clearly moves — sitting ~5 cm to the side, or closer / farther by 10 %,
  for more than 10 s — the device re-learns from the new posture alone, about 45 s later, and
  re-learns the eye-openness baseline too;
* a different face after at least 30 s without a face can start a fresh calibration for the new driver.

These updates are logged (`RECENTRED`, `POSTURE_CHANGE`) in `events.jsonl`.

**Button (BOOT)**:

* **short press while parked** — "that alert was wrong": tags the last alert in the log (for tuning;
  it never switches an alert off); it acts 0.7 s after the release, when no second press followed;
* **5 presses within 3 s** — open the Bluetooth pairing window for 120 s (to pair another phone);
* **hold 3 s** — recalibrate from scratch now (rarely needed: re-mounting the camera mid-drive is
  detected, and posture changes are followed by themselves).
* 2-4 presses, and a press released between 1 and 3 s, do nothing.

**Bluetooth: the RoadWise app** (`device.ble`, on by default; protocol in `../../docs/BLE_PROTOCOL.md`).
The board is a Bluetooth LE accessory named `DashPal-XXXX` (the last 4 hex digits of its Bluetooth
address).  Pairing: with no phone paired it is open for pairing for the first 10 minutes after each
boot; otherwise press BOOT 5 times (or `ble pair` on the console, or "Add another phone" in the app)
for 120 s.  During setup the app makes the board play its identify sound; every new pairing plays
the paired sound, so the owner hears any phone that pairs.  At most 4 phones stay paired (the
oldest one not connected is dropped for a new one), 2 can be connected at once; `ble unpair`
forgets them all.  While a paired phone records a drive with RoadWise and can play sound, it plays
the dashcam's alerts and the buzzer stays quiet, but only as long as the phone keeps confirming:
an alert the phone does not confirm within `ble_ack_ms` (750 ms), or a phone that stops checking
in, goes to the buzzer at once.  Critical alerts (eyes closed, no response) always sound on the
buzzer too, a warning still on after 3 s of phone playback is joined by the buzzer, and the app's
"Also beep on DashPal" makes every alert sound on both.  The phone also gets every event (kept
for replay after a reconnect), the dashcam's state, and sends its GPS speed and local time for the
engine.  Without a phone, or with Bluetooth off, everything works as before on the buzzer.  If
there is not enough internal RAM to start Bluetooth, the board runs without it and `ble` says why.

**What it flags by default** (the existing conservative camera-only policy): a glance at the centre
screen or passenger > 3 s, at the lap / phone > 2.4 s, far sideways > 2 s (3 s for a shoulder
check), at a mirror or the instruments > 4 s; 10 s of looking away within 30 s; a face that was
in view for 5 s then gone for 3 s (turned around, out of the camera's view: `FACE_LOST`, from 2.7,
the warning beep until the gaze is back on the road, critical 3 s later); three phone glances
in 30 s (advisory); a handheld phone at the ear in 5 of 10 runs of the phone-at-ear model, ~8 s
(`PHONE_HANDHELD`, advisory, firmware 3.2); eyes closed ≥ 1 s (microsleep) / ≥ 3 s (sleep; the eye
model's eye-state head tells closed eyes from eyes looking down); no return to the road within
3 s of a warning; a fatigue score from PERCLOS, blinks, yawns and nods (advisory at 40, warning at
60 / 80). These are rule durations, subject to the actual frame rate described below.

Without a phone, vehicle speed, turn rate and local time are unknown. With the RoadWise app
recording a drive, the phone sends its GPS speed (with a good fix; unknown again 10 s after the
last update) and the local time over Bluetooth, and the engine uses them; the turn rate is always
unknown. Without speed the engine uses its existing
`vehicle.assumed_speed_kmh=50` fallback to select the 3-s budget; this is a fixed policy parameter,
not a speed estimate. Calibration and alerting do not wait for movement. There is no low-speed
suppression, turn/curve road-zone expansion, sensor-derived lane-change grace or clock-based
night fatigue multiplier. `drive_s` counts monitoring time under that policy. Face loss keeps
monitoring active and can produce `MONITORING_LIMITED`; it never triggers sleep.

## 7. Logs and clips after a drive

The board keeps them in its flash:

```
config.json                     your settings (only what differs from the defaults)
dms/trip_0012/                  one folder per power-up / wake
    trip.json                   firmware, reset reason (BROWNOUT after a crank dip), settings applied / rejected
    events.jsonl                every event: type, time, tier, logical alert request; uptime, unix=-1 (no wall clock)
    features.csv, .csv.1, …     the per-frame features (≤ 5 Hz, log.feature_rate_hz), 64 KB segments, the newest 4 kept per trip
    summary.json                counts per event type, longest glance, eyes-off-road share,
                                mirror checks per minute, attention score (rewritten every minute)
    clip_0003_LONG_GLANCE.mjpg  10 s before + 5 s after a warning / critical alert (320x240 JPEGs at
    clip_0003_LONG_GLANCE.json  1 per second: play with VLC or `ffplay -f mjpeg`; the .json has the frame times)
```
Download them with the car parked (plug the board into a laptop, or bring it inside):
```
python tools/dms_device.py ls dms                    # trips, and how much space is free
python tools/dms_device.py pull                      # everything -> ./dms_download/  (finished clips are not fetched twice)
python tools/dms_device.py pull dms/trip_0012 --dest ~/drives
python tools/dms_device.py rm dms/trip_0003          # free space by hand (the running trip is protected)
```
The 1.44 MB hold several trips' events and summaries, the recent feature logs and about half a dozen
clips.  When space runs low the board deletes, oldest first: older trips' feature logs, then their
clips, then whole older trips, and finally the current trip's oldest finished clips — never the
settings.  Download the clips you want to keep.

Replay a drive on a PC with the exact same engine (Python) — e.g. to try other thresholds:
```
python tools/replay_csv.py dms_download/dms/trip_0012 --config dms_download/config.json
```

## 8. USB serial console

Open the board's port at 115200 baud (`python tools/dms_device.py monitor`, `idf.py -p PORT monitor`,
`python -m serial.tools.miniterm PORT 115200`, or any terminal).

**Progress log.**  The board says what it is doing in plain lines (`I (ms since power-up) tag: text`):

```
I (1633) status: boot 6/10: gaze network ...
I (1652) gaze: compact gaze network: 318768-byte blob (copied to PSRAM), face stream 32 x 1 on 98 tokens, eye stream 40 x 1, 3.67 M MACs; 98848-byte workspace in internal RAM
I (1653) status: boot 6/10: ok (20 ms)
I (1654) status: boot 7/10: face detector, face and eye models (TFLM) ...
...
I (2583) dms: pipeline running: camera -> face model -> eye model (core 1) | gaze network -> engine -> buzzer / LED / logs (core 0, on each frame while core 1 runs the next)
I (2829) dms: camera: first frame 640x480 received
I (4370) dms: face: TRACKING (face and eyes readable)
I (4371) dms: LED: double blink = calibrating (look at the road ahead)
I (154180) dms: status: up 154 s | 123 frames, 12.25 fps over 10 s | last frame: camera 0 + crop 14.6 + face 30.0 + eyes 22.9 ms (core 1) | gaze 64 ms (core 0) | engine 6.0 ms
I (154182) dms:         window averages: frame period 81.6 ms (core 1) = camera wait 0.1 + landmarks 69.7 + image quality 3.8 + waiting for core 0 6.5 + other 1.5 | core 0 back end 77.4 ms per frame = gaze 63.7 + engine 4.7 + outputs 9.0
I (154184) dms:         face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | gaze yaw -0.9 pitch 1.4, zone ROAD_CENTRE | calibration CALIBRATED 100% | sound none | LED short blink every 2 s = monitoring | 51.3 C | free RAM 24 KB internal (lowest 7), 2479 KB PSRAM, stack free 4020 B pipeline / 4172 B back end
```

The `window averages` line splits each core's frame time: core 1 runs the camera, the face and
eye models; core 0 the image statistics, the gaze network (every `gaze_every_n`-th frame), the
phone model, the engine and the outputs for the previous frame, plus the helper's left eye and the
lower half of the face crop (`crop rows on core 0` in the first line).  The slower of the two sets
the frame period; the camera delivers a frame every 48 ms (20.8 fps).

* every boot step is numbered with its time; a failed step **halts** with `HALTED at boot step n/10
  (...): reason`, repeated every 10 s, and the slow-blink LED;
* face found / lost, calibration progress, LED pattern, buzzer alerts, events, button presses and
  console commands each print one line when they happen;
* a status line after the first frame, then every 10 s;
* a boot step or pipeline stage still running after 15 s is reported (`pipeline: frame 12 still in
  'face landmarks' after 30 s`) every 15 s, so a hang names its stage;
* camera capture failures (`esp_camera_fb_get returned NULL`), and after 3 in a row an error line
  and the error LED.

The board does not wait for a terminal: lines printed before one is open — the whole boot, over
USB — are gone from the port.  It keeps them in RAM instead: the `log` command (or
`python tools/dms_device.py log`) replays the first 8 KB since power-up and the latest 16 KB, and
`dms_device.py monitor` starts with that replay.

**Live camera viewer.**  See what the board sees, on the computer the USB cable goes to (on this
machine: Windows, `.venv-win` - see the top-level README):

```
pip install pyserial opencv-python numpy
python tools/dms_device.py view              # the gaze demo's driver screen on every processed frame
python tools/dms_device.py view --engineering   # landmarks, face box and the pipeline's numbers instead
python tools/dms_device.py view --preview    # camera only, as fast as USB allows: aim the mount
python tools/dms_device.py view --record drive.mjpg   # keep the frames (--half: 320 x 240)
```

`view` shows the driver screen of the PC gaze demo (`gaze-demo/driver_monitor_demo/driver_view.py`,
drawn here by `tools/driver_screen.py`), mirrored like the demo (`--no-mirror` to turn that off):

* **Gaze arrow**: a 3-D arrow from between the eyes along the board's gaze: green on the road
  (ROAD_CENTRE / FORWARD_ROAD), amber off it, red once the road alert is critical; hidden while the
  eyes stay closed.  Cyan until the road centre is known.
* **Gaze target** (side panel): the dot is the gaze relative to the calibrated road centre on rings
  at 15°, 30° and 45°, the green area the on-road zones; while the board calibrates, the rim fills
  with its calibration progress ("look straight ahead").
* **Drowsiness indicator**: an eye that follows the eye openness, with `AWAKE`, red `EYES CLOSED`
  (longer than a 0.5-s blink, held 2 s), red `FREQUENT BLINKING` (6 blinks within 10 s, a display
  rule: only visible at a pipeline rate that resolves blinks), amber `YAWNING`, `DROWSY` from the
  engine's fatigue level, `NO FACE`, `EYES NOT VISIBLE`.
* **Text alert**: amber `PAY ATTENTION TO THE ROAD` while the buzzer voices a distraction event
  (`LONG_GLANCE`, `VATS`, `FACE_LOST`, `PHONE_PATTERN`, `LOOK_BACK`, `REPEATED_DISTRACTION`), red and pulsing
  when the engine escalates it to critical; red `WAKE UP` from `MICROSLEEP` / `SLEEP` /
  `UNRESPONSIVE` / `REPEAT_MICROSLEEP` until 2 s after the eyes reopen.  The board's engine is
  dms-core, not the demo's rule set: the screen shows what the buzzer sounds (an event the board
  only logs, `audible` 0, shows nothing).

The screen reads the per-frame JSON line below (`serial_frames`, on while a PC is attached by default) and the event lines;
with `serial_frames` 0 it falls back to the frame's own overlay and the gaze target has no dot.  The
zone table and the driver side come from the board's `config.json`.

**Demo settings.**  `demo_config.json` (next to this README) is a profile for showing the screen
off at a desk: the road centre is learned after 5 s of looking straight ahead and confirmed after
15 s (`calibration.provisional_min_s` / `collect_s`, deployed 15 / 60 s), a look away alerts after
2 s (`distraction.buffer_highway_s` / `buffer_city_s`, deployed 3 / 6 s), the visual time-sharing
rule after 6 s off the road within 30 s (deployed 10 s), a lost face after 2 s (`quality.face_lost_s`,
deployed 3 s), and the first-minute warm-up is 5 s.  On
the scenario drivers (`tests/test_demo_config.py`, speed unknown as on the board) it confirms the
centre in under 25 s and alerts within 2 s of a 3-s look away at 0.5-2 fps, with no alert while
watching the road; below 0.5 fps the frame period sets the reaction time (one off-road frame counts
at most 0.5 s, `timing.single_sample_s`).  It replaces the whole `config.json`:

```
python tools/dms_device.py push-config firmware/xiao_esp32s3_sense/demo_config.json
python tools/dms_device.py reboot
python tools/dms_device.py defaults && python tools/dms_device.py reboot   # back to the deployed values
```

`--engineering` (or `e` in the window) shows the earlier view instead: the 478 face landmarks, the
face box, the iris centres (red while the eyes count as closed), the gaze arrow (camera frame) and
a status band: face / quality, gaze and head angles, eye openness, zone, calibration progress,
buzzer state, the pipeline's own frame rate and the viewer's.  Keys: `q` quit, `e` driver screen /
engineering view, `c` recalibrate (the board's `calib`), `f` fullscreen, `p` switch preview /
overlay, `l` landmarks on / off (engineering view), `s` save a PNG.  The board's log lines and
events print in the terminal meanwhile.

* **overlay mode** (`stream on`) sends the frames monitoring already processes, so it updates at
  the pipeline's rate; monitoring and alerts carry on as normal.
* **preview** (`stream preview`) **pauses monitoring and alerts** and sends the bare camera
  (QVGA ~9 KB / frame); the log says `monitoring PAUSED` and `monitoring resumed`.
* The viewer repeats its command every 3 s; the board stops streaming 10 s after the last one, so
  closing (or crashing) the viewer always returns the board to normal monitoring.
* The board logs `stream: N frames ... encode X ms + USB Y ms (Z KB/s)` every 10 s: the USB rate.

Any terminal can drive it too: `stream on`, `stream preview`, `stream off`, plus `full` / `half`;
each frame is one line `{"frame":{...},"jpeg":"<base64>"}` (format in `main/stream.h`).

**Per-frame JSON.**  While a USB host (a PC) is attached, every frame also prints one JSON line
(`serial_frames`: 1 by default; 2 prints it with no host too, 0 never), e.g.

```
{"t":312.41,"q":"TRACKING","mode":"VALID","fps":12.372,"ms":{"cap":0,"det":0,"crop":15.1,"face":31.3,"eye":21.5,"gaze":63.6,"core":4.2},
 "gaze_ran":1,"gaze":[-4.2,-1.0],"head":[2.1,-3.5,0.4],"rel":[1.3,-0.8],"zone":"ROAD_CENTRE","cal":"CALIBRATED",
 "centre":[-5.5,-0.2],"r":9.1,"cal_progress":1.00,"warmup":0,"buf":[3.00,3.00],"glance":0.0,"vats":0.0,"open":0.94,
 "closed":0,"closure":0.0,"perclos":0.012,"fatigue":[0,"ALERT",0],"speed":[50.0,0],"sensor_mode":"camera_only",
 "sound":"none","crit":0,"temp":51.5}
```
and every event one line (`{"event":"LONG_GLANCE","t":…,"tier":2,"audible":1,"detail":"CENTRE_STACK",…}`).
`ms` are the **measured** stage times of that frame — the numbers to check first on a new board.

Commands (type and press Enter): `reset` (new trip), `calib` (recalibrate), `tag` (tag the last
alert), `summary`, `stats` (memory, flash storage, buzzer pin, mute state, temperature, reset reason),
`mute` / `unmute` (buzzer and LED alert indication), `beep` (play every buzzer tier once: a wiring
check), `log` (replay the progress log since power-up), `stream on|preview|off [full|half]` (the
live camera viewer's stream), `ble` (Bluetooth status: bonds, connected phones, lease, counters),
`ble pair` (open the pairing window, 120 s), `ble unpair` (forget every phone), `ble on|off`
(`device.ble`, after `reboot`), `sleep` (explicit BOOT-wake sleep), `reboot`,
`help`; and the settings / file commands `tools/dms_device.py` uses: `config`, `set <name> <value>`,
`unset <name>`, `defaults`, `ls [dir]`, `get <path> <offset> <length>`, `put …`, `rm <path>` (one JSON
reply line each — protocol in `main/console_fs.h`).  The engine commands are answered after the
current frame (up to a frame period); the settings and file commands at once, even while the
pipeline is busy or halted.

**Bench test without a car**: sit in good light, look at a point straight ahead until USB reports
`CALIBRATED` (at least 60 qualifying seconds; one long beep), then hold a look away long
enough to span multiple processed frames. Check for the double beep, `LONG_GLANCE` and `events.jsonl`.
An observed sustained eye closure should similarly produce `MICROSLEEP` / `SLEEP`. Check actual
`ms` stage times before testing short events. The `speed` command has been removed.

The `speed` JSON pair is `[policy_speed, speed_known]`, normally `[50.0,0]`. The feature CSV keeps
its historical columns for replay, with `speed_kmh`, `yaw_rate_dps`, `local_min` all `nan`.
Event timestamps use monotonic seconds since boot; `unix=-1` means no wall-clock timestamp.

## 9. Frame rate — what it can and cannot catch

Measured on the board (`replay on`: the stored test frame of a driver at the mount's size in place
of the camera image; details in [`docs/COMPACT_PIPELINE.md`](../../docs/COMPACT_PIPELINE.md)):

| condition (firmware 3.2, status-line 10-s windows) | fps |
|---|---|
| face tracked, every model on (round-3 landmark models + gaze ensemble R3; 3.5 min, 20 windows) | 16.9–17.9 (mean 17.5; with C3 17.2–17.7, with F2 17.4–18.0) |
| face tracked, USB viewer streaming 320 × 240 (`view --half`; R3 leaves core 0 no idle time for the viewer's encode: a frame every ~10 s, C3 ~1.9 fps) | 16.1–17.9 |
| no face in view: the compact detector (57 ms) on every frame | 13 on an empty scene; 9.6–12 when a face-like object makes the detector fire (the face model then runs and rejects it) |
| `camcheck 300 0x82` with a face tracked (R3): 300 of 300 live frames bit-exact (3.2 with F2: 650 of 650) | ~13 while it compares |

The camera captures continuously into an internal-RAM ring copied to PSRAM by the GDMA, so live
frames stay intact while both cores run their models (`docs/COMPACT_PIPELINE.md`).

A lost track (the head turned away, a hand over the face) costs one detector frame, ~0.1 s, to
find the face again.  The flash's free-space walk (seconds on a full flash, with the flash cache
off) now runs once after boot - when it makes room for the trip's feature log - and then only when
the writes could have used the remaining space, at most every 15 min; before 3.2 it ran every
minute and dropped that minute's 10-s window to 14–15 fps.  Everything is timed in seconds, so the frame rate changes what can be seen,
not correctness.  From the scenario battery (`python tools/scenario_battery.py`):

| frame rate | catches |
|---|---|
| ≥ 2 fps | every staged behaviour: 2–4.5-s glances, phone checks, microsleeps ≥ 1 s, sleep, yawns, no false alarms |
| 1 fps | all but 1-s microsleeps (a closure must span three frames) |
| 0.2–0.5 fps (firmware 2.x) | sustained looks away (≳ 2 frame periods), eyes closed for long, a missing driver, fatigue trends — **not** 1–3-s glances or microsleeps; no false alarms from normal driving |

At 17 fps every staged behaviour is caught (the scenario battery runs 5–30 fps).

## 10. Troubleshooting

Start with `python tools/dms_device.py log`: the last boot step or pipeline stage named there is
where it stopped.

* **LED solid and never blinks** — booting, or stuck in a boot step: `log` shows `boot n/10 (...) still
  running after N s`.  No reply at all on the port: the firmware is not running (re-flash the merged
  image) or another program holds the port.
* **LED slow blink (1 s on / 1 s off)** — halted or camera failing: `log` gives the `HALTED ...` or
  `camera: ... failed` line with the fix.
* **`HALTED at boot step 6/10 (face detector and face mesh models)`** on 2.4 / 2.5 — flash 2.5.1.
  On 2.5.1 the `tflm:` line above it names the model and the TFLM reason (`TFLM: Failed to
  allocate ... missing: N` = out of PSRAM; `Didn't find op` = a model / firmware mismatch).

* **Reboots when the camera starts / on engine start** — a weak USB supply; use a better adapter or
  cable; `trip.json` says `"brownout":true`.
* **`esp_camera_init` fails** — reseat the Sense expansion board.
* **"models partition missing"** — flash the merged image (not just the app).  An image from before
  the no-SD release has the models at another address: flash the new merged image, not only its app.
* **No sound** — run `python tools/dms_device.py beep`. `"buzzer_gpio":-1` or the wrong pin:
  `set device.buzzer_gpio <GPIO>` and reboot. Right pin but silent: check the solder joints and
  that `-` goes to GND; `stats` shows `"muted":1` when `mute` / `shadow_mode` is on.
* **Buzzer sounds all the time and goes quiet on alerts** — a low-trigger board:
  `set device.buzzer_active_low true`, reboot.
* **A passive buzzer only clicks or stays silent** — it needs the passive firmware variant:
  `stats` shows `"buzzer_fw":"active"` on the standard firmware. Flash
  `flash.sh <port> passive` (section 11 builds it). With `"buzzer_drive":"tones"` and still no sound,
  check the transistor stage (PERIPHERALS.md).
* **LED "monitoring limited" all the time** — the face is too dark (use adequate visible cabin light), the
  camera is too far off-axis (> 40° from the face), or dark sunglasses.
* **No logs / clips** — `stats` shows `"storage":0` when the storage partition could not be mounted
  (an old partition table: flash the merged image); `"storage_low":1` when the flash is full even
  after cleanup — `pull` and `rm` old trips.
* **`dms_device.py` gets no reply** — close any other program holding the port (serial monitor,
  Arduino IDE); engine commands (`stats`, `summary`) wait for the next frame, up to ~10 s.
* **Too many alerts** — check the mount (≤ 30° off the face), try `set sensitivity low`, tag the false
  ones with the button, and replay the drive with other thresholds (section 7).
* **Watchdog resets** — the pipeline runs alone on core 1; do not move it to core 0.

## 11. Build from source

In WSL (the repository is on the Windows drive: `cd /mnt/c/Users/lurpd/Documents/dev/deployment-stack`):

```
. ~/esp/esp-idf/export.sh                       # ESP-IDF v5.5 (esp-tflite-micro 1.4, esp32-camera 2.1 via the component manager)
cd firmware/xiao_esp32s3_sense
idf.py -B build build                           # app + bootloader + partition table
python ../../tools/build_models_partition.py    # models partition (int8 models + gazenet_weights_f16.bin)
python ../../tools/release_firmware.py          # -> firmware/release/: images, flash_args.txt, merged image (same shell: needs esptool)
```

**Two firmware variants, one per buzzer type** (`main/Kconfig.projbuild`, menuconfig "Driver monitor
(DMS)" → "Buzzer type"). The default, `CONFIG_DMS_BUZZER_ACTIVE`, is the KY-012 active-buzzer
firmware above. `CONFIG_DMS_BUZZER_PASSIVE` drives a passive buzzer with LEDC PWM tones. Build it into
its own directory with its own sdkconfig, so the default build is untouched:
```
idf.py -B build_passive -D SDKCONFIG=build_passive/sdkconfig \
       -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.buzzer_passive" build
python ../../tools/release_firmware.py --buzzer passive   # -> dms_xiao_esp32s3_sense_passive.bin, ..._passive_merged.bin,
                                                          #    flash_args_passive.txt, release_manifest_passive.json
```
`release_firmware.py` checks that the build directory was configured for the variant it is asked
for (default directories: `build/` active, `build_passive/` passive). Both variants share the
bootloader, partition table and models partition, so flashing either keeps settings and logs. The
fragments `sdkconfig.buzzer_active` / `sdkconfig.buzzer_passive` differ only in that one option. The
passive variant uses about 0.5 KB more internal RAM (the IDF LEDC driver's IRAM functions and
state). The active variant has no LEDC code, and its internal RAM is identical to before the variants
existed.
After changing any threshold's default in `dms/config.py`, the event vocabulary or the face
geometry: `python tools/gen_config_header.py`.  Verification on the host:
`python -m unittest discover -s tests` (rule edges, Python ↔ C engine parity, front-end parity, gaze
network vs ONNX, MediaPipe glue, camera-only regression cases, image-quality helpers, and the USB settings / file console: the
firmware's own `console_fs.c` / `config_edit.c` / `retention.c` driven by `tools/dms_device.py`).
The partition layout is `partitions.csv`; `build_models_partition.py` and `release_firmware.py`
read their offsets from it.
