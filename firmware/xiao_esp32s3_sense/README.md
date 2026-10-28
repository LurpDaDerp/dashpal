# Driver-monitoring dashcam — Seeed XIAO ESP32S3 Sense

A self-contained, **camera-only** driver monitor with an audible alarm. The supplied camera captures
the face; the firmware infers gaze direction and uses face landmarks to flag prolonged looks away,
eye closures, and fatigue indicators, and sounds them on a **KY-012 active buzzer** soldered to the
header. No GPS, IMU, external illuminator, external LED, microphone input, or other sensor module is
used. Wi-Fi is not used.  Bluetooth LE links the board to the RoadWise phone app (optional, section
6): a linked phone can play the alerts and sends its GPS speed and local time for the engine.

Per frame: camera → compact int8 face model (478 landmarks) → compact int8 eye model (lids, iris
and an eye-closed probability per eye) on core 1, with a core-0 helper taking the left eye and the
lower half of the crop; the compact gaze network (on every 2nd frame, `device.gaze_every_n`), the
phone-at-ear model (~1.25 Hz) → **dms-core** → KY-012 buzzer (or the
phone) + built-in LED, USB-serial events, flash logs and clips on core 0, one frame behind.  The
int8 detector runs only to find a face.  The models and measurements:
[`docs/COMPACT_PIPELINE.md`](../../docs/COMPACT_PIPELINE.md).

**No microSD card needed.**  Everything lives in the board's own 8 MB flash (see "Memory map" below):
the firmware, the models, and a 1.44 MB file system for the settings, the trip logs and the
event clips.  Settings are changed and logs / clips downloaded
over the USB cable with `tools/dms_device.py` (or any serial terminal).

**Frame rate (measured on the board, section 9):** firmware 3.5: 20.7–21.8 fps with a face
tracked (mean 21.3; every model on: the round-3 face and eye models with the eye-state head, the
egaze gaze ensemble R3 on every 2nd frame, the phone-at-ear model; Bluetooth on, every log written);
18.1–18.5 fps while no face is in view (the compact detector looks for one on every frame).  The
OV3660 runs at 22.2 fps; each flash erase drops the frame or two it interrupts, which the spare
frames make up for, except in a 10-s window with dozens of erases (an event clip being saved, the
low-space cleanup) ([`docs/COMPACT_PIPELINE.md`](../../docs/COMPACT_PIPELINE.md)).  Firmware 2.x
ran 0.07–0.1 fps.  Firmware 3.6 (this source) gives the same with the stored test frame: 20.9–21.6
fps (mean 21.2).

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
supports both. The optical defaults and the model validation use the OV2640 setup; camera orientation, frame timing and optical accuracy still need hardware verification.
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

**The images in `../release/` (and the browser installer) are firmware 3.3**, with the Bluetooth link
v1 and Bluetooth bonding, until 3.6 passes its hardware gate (`docs/HARDWARE_VALIDATION.md`
section 1); a RoadWise app that speaks link v3 cannot connect to them. To run 3.6, the firmware this
README describes, build and flash it from source (section 11).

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
`boot complete`) under the firmware banner (`dms-core 3.3 (...)` from the release images,
`dms-core 3.6 (...)` from a build of this source), a
`{"ready":1,...}` line appears after the buzzer's boot blip, and `stats` reports `"sensor_mode":"camera_only"`, `"buzzer_gpio":1` and `"storage":1`.
Run `python tools/dms_device.py beep`: the buzzer plays every alert sound in turn. Check that per-frame lines report `gaze`,
`head`, `q`, and the measured stage times in `ms`. Allow at least a full frame period for `stats`.
During an upgrade, leave the browser's erase option off to retain existing settings and logs.

To wipe everything (settings, logs, clips) run `esptool.py --chip esp32s3 erase_flash` before
flashing, or tick *Erase device* in the browser installer.

### Memory map

| 8 MB flash | offset | size | contents |
|---|---|---|---|
| bootloader + partition table | 0x0 | 36 KB | |
| nvs, phy_init | 0x9000 | 28 KB | ESP-IDF system data: the paired phones' keys and the radio calibration |
| factory | 0x10000 | 1.5 MB | the application (about 1.17 MiB with Bluetooth) |
| models | 0x190000 | 5 MB | int8 face detector 0.2 MB, compact int8 face model 0.3 MB, compact int8 eye model 0.09 MB, compact gaze network 0.3 MB, the phone-at-ear model 0.13 MB, the `replay` test frame 0.6 MB (1.42 MB used; the face, eye and gaze models are copied to PSRAM) |
| storage | 0x690000 | 1.44 MB | LittleFS at `/data`: `config.json`, trip logs, event clips |

| 8 MB PSRAM (at run time) | size |
|---|---|
| TFLM tensor arenas (detector 0.6 MB; face and eye models 0.13 MB while internal RAM has no room for them) | 0.6–0.72 MB |
| model copies (face, eye, gaze weights: faster to read than the flash mapping) | 0.7 MB |
| camera frames (4 × VGA RGB565: two in the pipeline, two being filled) | 2.4 MB |
| dms-core engine + front end (the one live calibration) | 0.5 MB |
| clip ring (the last ≥ 15 s of 320x240 JPEGs) + encoder buffers | 0.6 MB |
| viewer stream buffers (while streaming), log rings, console buffers | 0.8 MB |
| **free** | **≈ 3 MB** |

The gaze network's 97 KB workspace is in internal RAM (reserved first thing at boot); after
Bluetooth has started, the model arenas move back to internal RAM where what it took leaves room.
The merged image ends before the storage partition at 0x690000, so flashing keeps settings and
logs (hashes in `../release/models_partition.json` and `../release/release_manifest.json`).
Flashing the merged image (or erasing the flash) clears NVS and with it every paired phone.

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
| `sensitivity` | `normal` | `low` / `normal` / `high`: look-away budget x1.15 / x1 / x0.85 (low capped at 4 s without a speed and at ≥ 50 km/h, 6 s at 20–50 km/h) |
| `shadow_mode` | false | true: compute and log every alert; buzzer, LED alert indication and the phone's alerts silent |
| `vehicle.assumed_speed_kmh` | 50 | policy parameter, not a measurement: the speed the gates use while no phone sends one (50 keeps calibration and every alert tier on; the look-away budget is then `distraction.buffer_unknown_s`, 3.5 s) |
| `alerts.calib_done_beep` | false | true: the "detection ready" sound on `CALIBRATED` |

**Any** engine threshold can be set by its name in `dms/config.py` — e.g.
`set distraction.buffer_unknown_s 4.0` or `set drowsiness.microsleep_s 1.2`; an invalid combination is
refused. Device settings:

| `device.` setting | default | meaning |
|---|---|---|
| `gaze_every_n` | 2 | run the gaze network on every Nth frame, counted from the first after an engine reset (in between the front end reuses the last gaze with its age; the landmark rules — eyes, head, mouth — run on every frame) |
| `redetect_every_n` | 0 | face detector cadence: 0 = only to find a face (the face model's presence output says when the track is lost), N = also after every N tracked frames |
| `overheat_c` / `overheat_clear_c` | 80 / 70 | pause inference when the chip reaches `overheat_c` °C, resume below `overheat_clear_c` (camera, Bluetooth and the storage writer keep running; [heat](#5-install-in-the-car)) |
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

### Upgrading an earlier firmware

**Flash the merged image, or all four images of `../release/flash_args.txt`**: the application needs
the partition table and the models partition of the same release (models at 0x190000); an
application flashed alone over an older layout does not find its models and halts at boot.
Settings, logs and clips are kept; flashing the merged image forgets every paired phone (each sets up
again): the board is open for pairing for 10 minutes after the boot.

`config.json` holds only the settings that differ from the defaults, so the firmware's own defaults
apply to everything else.  Keys this firmware does not know (`device.gps_baud`,
`device.speed_override_kmh`, `device.sleep_after_s`, `device.ir_mode`, `device.ir_on_below`,
`device.ir_off_above`) are ignored with a rejected-key warning at boot; remove each with
`python tools/dms_device.py unset <key>`, then reboot.  `vehicle.tz_offset_min` and `vehicle.units`
are accepted engine settings with no effect on the board.  A customized
`vehicle.assumed_speed_kmh` stays in effect; the documented policy uses its default 50.

## 5. Install in the car

* **Camera position**: low and near the driver's line of sight — on top of the instrument cluster
  or the steering column — within about 20–30° of straight in front of the face, the whole face in
  view, not in direct sun.  The calibration removes the remaining offset; the device learns its own
  mount.
* **Power** from the 12 V socket through the USB adapter.  The board is always on at full load
  while powered, parked included: 240 MHz with no power management, the camera capturing
  continuously, the face detector on every frame while no face is in view, and, unless
  `device.ble` is 0, Bluetooth advertising the whole time (every 20 ms for 30 s after boot or a disconnect and while the pairing
  window is open, otherwise every 152.5 ms with no phone connected).  It monitors and logs to flash
  with or without a phone.  There is no automatic parked sleep or motion wake, so a socket that
  stays live with the ignition off drains the car battery until the board is unplugged or sent
  `sleep` over USB (its current draw has not been measured yet).  BOOT, RESET or a power cycle
  resumes operation.  Without a phone speed every powered second counts as driving time in the
  trip summary and the fatigue time on task, and each power-up is one trip folder.
* **Heat**: Seeed rates the XIAO ESP32S3 Sense to 65 °C; the firmware pauses inference at 80 °C
  chip temperature and resumes below 70 °C (`device.overheat_c` / `overheat_clear_c`).  The chip runs
  above the cabin temperature, a board parked in the sun takes on more, and during the pause the
  camera, Bluetooth and the storage writer keep running, so the chip keeps heating itself.  `stats`
  (`temp`) and the 10-s status line show the chip temperature.
* Keep the face well lit. The stock camera cannot provide reliable monitoring in darkness;
  poor light or unreadable eyes produces limited monitoring.

## 6. Using it

**First boot**: the built-in LED is solid while the models load
(a few seconds), then the buzzer blips once and:

| status LED | meaning |
|---|---|
| double blink every second | calibrating: learning where the road is (ready within 60 s of the face appearing) |
| one short blink every 2 s | monitoring |
| fast blink (4 Hz) | no face in view |
| on 0.8 s / off 0.2 s | monitoring limited (eyes not readable: sunglasses, darkness, head turned away) |
| triple blink every 2 s | too hot: paused |
| solid | loading at boot, an active warning/critical alert, or a 1.5-s advisory/system acknowledgement |
| slow blink, 1 s on / 1 s off | **error**: boot halted, or the camera stopped delivering frames — read the reason with `python tools/dms_device.py log` |
| a quick flash every 250 ms | the Bluetooth pairing window is open (a new phone can pair) |
| flicker (10 Hz) | identify: a paired phone asked the board to show itself, or a phone has just paired |
| dash-dot every second (on 0.6 s, off 0.15 s, on 0.1 s, off 0.15 s) | the camera picture is going to a phone (aiming: the phone setting the board up, or a paired phone re-aiming it); it overrides every other pattern while it lasts |

Booting takes several seconds, and the first frame several more: a LED that stays solid for over a
minute means a boot step is stuck; the log names it (section 8).

Alerts sound on the KY-012 buzzer (or on a linked phone, below), one rhythm per kind of alert
(`device.alert_sounds` 1): looking away, drowsy, eyes closed / no response, no face, unsafe
behaviour ([full table](PERIPHERALS.md#ky-012-wiring); `device.alert_sounds` 0: one rhythm per
tier).  An advisory plays once; a warning repeats until it clears (a distraction warning for at
most 10 s); a critical alert (eyes closed, no response) escalates every 2 s until the eyes are open
and on the road for 1 s.  `CALIBRATED` (detection ready) is silent unless `alerts.calib_done_beep`
is on; a registered BOOT press is two clicks.  The LED is solid while a warning or critical alert
sounds and for 1.5 s after an advisory or system sound.  USB events include the exact type and
tier; `audible` counts what the engine sounded (or would have, in shadow mode).  `mute` silences
the buzzer, the LED alert indication and the phone's alerts; `unmute` restores them.  The
configured `shadow_mode` also silences them while every detection is computed and logged.

**Just drive.**  There is nothing to set up per trip.  Every time the car (and so the board) is
switched on, the device calibrates afresh: it learns where "straight ahead" is for whoever is
driving, and detection is ready within 60 s of the face appearing (~25–35 s on steady driving; with
the phone's speed the calibration learns only at 20 km/h or more, so a parked start calibrates once
the car drives off).  Before detection is ready only the eye-closure alerts sound (microsleep,
sleep, unresponsive, and the drowsy warning a microsleep sets off), once the driver's open-eye
baseline is learned (~10–15 s); distraction alerts are logged but silent.  For the rest of the
first minute of driving only `LONG_GLANCE`, `FACE_LOST` and the fatigue warnings sound among the
advisories and warnings, with the on-road zones widened by 5°.  The fatigue *score* runs from
detection ready against population baselines until this driver's own baseline is learned over the
first 10 minutes of driving.  It keeps exactly one calibration — this driver's, in memory — and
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
* a different face after at least 30 s without a face (5 s when the phone's speed shows the car
  stopped) can start a fresh calibration for the new driver.

These updates are logged (`RECENTRED`, `POSTURE_CHANGE`) in `events.jsonl`.

**Button (BOOT)**:

* **short press while parked** — "that alert was wrong": tags the last alert in the log (for tuning;
  it never switches an alert off); it acts 0.7 s after the release, when no second press followed;
* **5 presses within 3 s** — open the Bluetooth pairing window for 120 s (to pair another phone; it
  also undoes a setup in progress);
* **10 presses within 6 s** — forget every paired phone, then open the pairing window (to remove a
  phone that is not yours; every phone then pairs again);
* **hold 3 s** — recalibrate from scratch now (rarely needed: re-mounting the camera mid-drive is
  detected, and posture changes are followed by themselves).
* 2-4 presses, and a press released between 1 and 3 s, do nothing.

**Bluetooth: the RoadWise app** (`device.ble`, on by default; protocol in `../../docs/BLE_PROTOCOL.md`).
The board is a Bluetooth LE accessory named `DashPal-XXXX` (the last 4 hex digits of its Bluetooth
address).  **Pairing:** a phone pairs with one tap in the RoadWise app while the pairing window is
open: the phone and the board each send a fresh X25519 key and confirm the key they agree; there is
no pairing code, no Bluetooth bonding and no system pairing dialog.  With no phone paired the window
is open for the first 10 minutes after each boot, closing sooner once the board has watched a driver's
face for 5 minutes; otherwise press BOOT 5 times (or `ble pair` on the console, which beeps) for
120 s, or use "Add another phone" in the app on a paired phone.  The board advertises which of these
it is in (closed, open with no phone paired, open with phones paired, being set up), so the app finds
a DashPal ready to pair without connecting.  The first phone to ask holds the setup for at most 15 s;
once it has paired it holds the setup hold: no other phone can pair, and the new phone is kept only
in memory until the app's setup finishes, when it is stored and the window closes, so one window
admits one phone.  Cancelling the setup, the phone being away for 60 s, 10 minutes passing, a reboot,
5 presses or 10 presses undo it, and the window opens again for at least 2 minutes.  Every pairing
plays the paired sound, so the owner hears any phone that pairs.  At most 4 phones stay paired (the
oldest one not connected is dropped for a new one), 2 can be connected at once; `ble unpair` (which
beeps, then opens the window) or 10 presses of BOOT forget them all.  Every connection proves the
phone's key on both sides and every message is encrypted, authenticated and numbered (AES-128-GCM,
keys new for each connection); a link that has not proven it is disconnected 5 s after it connected
(10 s after connecting once it asked for the proof, 10 s after it pairs, 30 s after connecting while
the pairing window it connected in stays open, whichever is latest; once that window closes the 5 s
or 10 s rule applies again, at once if its time has passed), 1 s after a wrong proof or a refused key
on it.  With no pairing code, anyone in range while the window is open can pair; the paired sound, the
phone count and the app's new-phone notice show it, and 10 presses forget every phone.
`ble selftest` checks the board's cryptography against published values and times one key exchange
and one pairing answer.  While a paired phone is connected, with or without a drive and
with RoadWise in front or in the background, it plays every alert, critical ones (eyes closed, no
response) included, and the buzzer stays quiet, but only as long as the phone keeps confirming: an
alert the phone does not confirm within `ble_ack_ms` (750 ms; 400 ms for a critical alert), a phone
that says it cannot play (a call, vibration only, the media volume under a quarter, headphones), a
phone that goes quiet for 3 s (1.5 s during a critical alert), or a phone whose app starts its link over
(it says hello again) hands the alert to the buzzer at once,
and the buzzer keeps it until that alert episode ends.  The buzzer never joins an alert the phone
plays; the app's "Also beep on DashPal" makes every alert the phone plays sound on the buzzer as well
(a warning or critical alert for as long as it lasts; an advisory at once, and never a second time if
the phone does not confirm it).  Only a phone that has completed the proof gets frames.  The phone also gets
every event (kept for replay after a reconnect), the dashcam's state, and sends its GPS speed and
local time for the engine.  While a phone sets the board up, or later when a paired phone opens
Settings › DashPal › Recalibrate (a re-aim: the board plays two short pips as it starts), it shows the
driver a small grey live picture from the camera (160 x 120, up to 4 a second, encrypted, never stored)
with a frame whose colour says how well the board can follow the driver's eyes from where it sits, to
aim the mount; the LED blinks dash-dot meanwhile, a phone reporting the car moving or a drive stops
it, and it runs at most 10 minutes per power-on (5 presses give it again).  The engine keeps running.
When the picture stops the board recalibrates.  **Camera needs adjusting:** when the camera's view of
the face stays clearly bad (the face near an edge, too small, at a steep angle, tilted, or out of view
at speed) for 2 minutes of driving, the board logs `CAMERA_AIM` (an advisory chime, on the phone or the
buzzer like any advisory) and keeps a re-aim flag across power cycles; the phone shows it on Home, on
the driving screen's DashPal dot and in Settings until the view is good again for 2 minutes or the
picture has been opened.
Without a phone, or with Bluetooth off, every alert sounds on the
buzzer, except that while the driver's face is out of view nothing new sounds (below).  If there
is not enough internal RAM to start Bluetooth, the board runs without it and `ble` says why.

**What it flags by default** (without a speed source; with the phone's speed see below):

* looking away (`LONG_GLANCE`, warning): a 3.5-s attention budget drained at 1x by the centre
  screen, the passenger side and anything else off the road, at 1.25x by the lap / phone and far
  sideways (2.8 s); mirrors and instruments after 1.5 s of grace (5 s), a far-sideways look that
  looks like a shoulder check (a head turn faster than 100°/s, or a mirror glance within 3 s) after
  1.5 s of grace too (4.3 s).  The budget refills at 1 s/s once the gaze has been back on the road
  for 0.1 s; the next alert waits until it is half full again, and one within 15 s of the last that
  sounded is logged without sound;
* 10 s of looking away within 30 s (`VATS`, warning; logged without sound within 30 s of a
  `LONG_GLANCE` that sounded);
* the driver's face out of view for 4 s (turned around, slumped, out of the seat, the camera
  covered), once the face has been in view for 5 s or the car has been moving for 30 s
  (`FACE_LOST`, warning, logged once per absence).  It sounds, two short beeps every 5 s for as
  long as the face stays away, only while a live phone recording a drive reports the car moving
  (a known 10 km/h or more held 3 s with three different readings, or 6 s, until below 10 km/h for
  3 s or no speed for 3 s): on the phone, or on the buzzer when that phone cannot play it.  With no
  phone it is logged silent, and it does not start the no-return `UNRESPONSIVE`.  Only a face facing
  the road counts as back (a face turned away, slumped or with closed eyes holds the count), and the
  absence ends after 1 s of it.  In a picture too dark or too bright to judge (the whole frame's mean
  brightness below 20 or above 235), a face lost without a sign of the driver leaving (a turn, a
  slump, closed eyes, a covered lens, another face found) holds the count instead of adding to it, and
  an absence started by a turn alone ends after 15 s in a row with no face found in such a picture
  (the driver may face the road again where the camera cannot find the face), so a dark cabin or the
  sun in the lens does not beep all drive.  A slump out of view (the face lost
  right after the eyes had been closed 0.3 s, or a head drop) escalates to `UNRESPONSIVE` (detail
  `no_return`, critical) at 9 s of absence while the car is moving.  While the face is out of view no other advisory or warning sounds
  (each is logged silent); a critical alert already sounding keeps sounding;
* a distraction warning sounds until the gaze is back on the road, for at most 10 s; no return to
  the road within 5 s of it (`UNRESPONSIVE`, critical; only a return of at least 2 s cancels it);
* three lap glances of ≥ 1 s within 30 s (`PHONE_PATTERN`, advisory); a handheld phone at the ear
  in 5 of 10 runs of the phone-at-ear model, ~8 s (`PHONE_HANDHELD`, advisory);
* eyes closed ≥ 1 s (`MICROSLEEP`), ≥ 3 s (`SLEEP`), ≥ 6 s or no on-road gaze 3 s after a
  critical alert (`UNRESPONSIVE`), all critical (the eye model's eye-state head tells closed eyes
  from eyes looking down);
* a fatigue score from PERCLOS, blinks, yawns, nods and scanning: warnings at 60 and 80
  (`FATIGUE_DROWSY`, `FATIGUE_SEVERE`); a single microsleep holds the drowsy level for 15 min;
* logged and sent to the phone, never sounded: `FATIGUE_EARLY` (score 40), `REPEATED_DISTRACTION`
  (three distraction warnings within 10 min), `MONITORING_LIMITED` (no usable face for 10 s);
* a critical alert stops (logged: `CRITICAL_STAND_DOWN`) once the face has been gone 30 s, unless
  the phone's speed showed 10 km/h or more during that absence.

These are rule durations, subject to the actual frame rate described below.

Without a phone, vehicle speed, turn rate and local time are unknown.  With the RoadWise app
recording a drive, the phone sends its GPS speed (with a good fix; unknown again 10 s after the
last update) and the local time over Bluetooth, and the engine uses them; the turn rate is always
unknown (no turn / curve road-zone expansion, no sensor-derived lane-change grace).  Without a
speed the engine uses the fixed policy `vehicle.assumed_speed_kmh` = 50 (a policy parameter, not a
speed estimate) with the look-away budget `distraction.buffer_unknown_s` = 3.5 s: calibration and
alerting do not wait for movement and there is no low-speed suppression.  With the phone's speed:
the budget is 3.5 s at 50 km/h or more and 6 s at 20–50 km/h; advisories and warnings sound from
20 km/h and keep sounding until the speed has stayed below 15 km/h for 2 s, and so do `MICROSLEEP` and the
no-face alert;
`SLEEP` and `UNRESPONSIVE` sound at any speed, stopped included; a known speed below 10 km/h for 3 s ends a running distraction warning and a pending
`UNRESPONSIVE`; the calibration, the driver baselines (after their first estimate), the posture reference
and zone learning learn at 20 km/h or more.  The phone's local time turns on the
fatigue night factor (x1.15 between 00:00 and 06:00).  Face loss keeps monitoring active and can
produce `MONITORING_LIMITED`; it never triggers sleep.

## 7. Logs and clips after a drive

The board keeps them in its flash:

```
config.json                     your settings (only what differs from the defaults)
dms/trip_0012/                  one folder per power-up / wake
    trip.json                   firmware, reset reason (BROWNOUT after a crank dip), settings applied / rejected
    events.jsonl, .jsonl.1, …   every event: type, time, tier, logical alert request; uptime, unix (-1 until a phone sends the time); 64 KB segments, all kept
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
I (…) status: boot 7/10: face detector, face and eye models (TFLM) ...
...
I (…) status: boot 8/10: gaze network ...
I (…) gaze: egaze: int8 eye CNN x 2 (...) + ... float head x ... on core 0
I (…) status: boot 8/10: ok (… ms)
...
I (…) dms: pipeline running: camera -> face model -> eye model (core 1) | gaze network -> engine -> buzzer / LED / logs (core 0, on each frame while core 1 runs the next)
I (…) dms: camera: first frame 640x480 received
I (…) dms: face: TRACKING (face and eyes readable)
I (…) dms: LED: double blink = calibrating (look at the road ahead)
I (…) dms: status: up <s> s | <n> frames, <fps> fps over 10 s | last frame: camera <ms> + crop <ms> + face <ms> + eyes <ms> ms (core 1; crop rows on core 0 <ms> ms) | gaze <ms, or skipped> ms (core 0) | engine <ms> ms
I (…) dms:         window averages: frame period <ms> ms (core 1) = camera wait <ms> + landmarks <ms> + waiting for core 0 <ms> + other <ms> | core 0 back end <ms> ms per frame = image quality <ms> + gaze <ms> + phone model <ms> + engine <ms> + outputs <ms> (stream, events / trip log, JSON, clip frame)
I (…) dms:         phone-at-ear model: <n> runs in the window, crop <ms> + model <ms> ms per run (longest <ms>), last margin <m> (fires at 5 of 10 runs >= 32), fired <n>
I (…) dms:         face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | gaze yaw -0.9 pitch 1.4, zone ROAD_CENTRE | calibration CALIBRATED 100% | sound none | LED short blink every 2 s = monitoring | <°C> C | free RAM <KB> KB internal (lowest since boot <KB>), <KB> KB PSRAM, stack free <B> B pipeline / <B> B back end
I (…) dms:         aim watch undecided: bad 0 of 120 s, good 37 of 120 s | re-aim flag clear
```

The `window averages` line splits each core's frame time: core 1 runs the camera, the face and
eye models; core 0 the image statistics, the gaze network (every `gaze_every_n`-th frame), the
phone model, the engine and the outputs for the previous frame, plus the helper's left eye and the
lower 36 of the face crop's 96 rows (`crop rows on core 0` in the first line).  The slower of the two sets
the frame period; the camera delivers a frame every 45 ms (22.2 fps).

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
2 s (`distraction.buffer_unknown_s` / `buffer_highway_s` / `buffer_city_s`, deployed 3.5 / 3.5 /
6 s), the visual time-sharing rule after 6 s off the road within 30 s (deployed 10 s), a lost face
after 2 s (`quality.face_lost_s`, deployed 4 s), and the first-minute warm-up is 5 s.  On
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
 "centre":[-5.5,-0.2],"r":9.1,"cal_progress":1.00,"warmup":0,"buf":[3.50,3.50],"glance":0.0,"vats":0.0,"open":0.94,
 "closed":0,"closure":0.0,"perclos":0.012,"fatigue":[0,"ALERT",0],"speed":[50.0,0],"sensor_mode":"camera_only",
 "sound":"none","crit":0,"iris":[0.012,-0.081],"aim":[0,0,1.00],"temp":51.5}
```
and every event one line (`{"event":"LONG_GLANCE","t":…,"tier":2,"audible":1,"detail":"CENTRE_STACK",…}`).
`ms` are the **measured** stage times of that frame — the numbers to check first on a new board.
`iris` is the pupils' place in the eyes in the head's own frame (eye widths, `null` when the eyes are
not read); `aim` is the aim watch's state (0 undecided, 1 placed well, 2 needs re-aiming), the kept
re-aim flag (STATUS bit 7) and this frame's placement score (`null` with no face).

Commands (type and press Enter): `reset` (new trip), `calib` (recalibrate), `tag` (tag the last
alert), `summary`, `stats` (memory, flash storage, buzzer pin, mute state, temperature, reset reason),
`mute` / `unmute` (buzzer, LED alert indication and the phone's alerts), `beep` (play every
buzzer sound once: a wiring check), `log` (replay the progress log since power-up), `stream
on|preview|off [full|half]` (the live camera viewer's stream), `replay on|off` (the stored test
frame instead of the camera image: the frame rate with a face in view, with nobody in front of the
camera), `camcheck [frames]` (a camera-frame integrity check on live frames), `bench` (model
timings, arena placement and landmark hashes), `ble` (Bluetooth status: the paired phones, the window, the advertised
state, the setup hold, connected phones and each one's proof state, routing target, counters), `ble pair` (open the pairing
window, 120 s; beeps), `ble unpair` (forget every phone, then open the window; beeps), `ble selftest` (the cryptography
check), `ble on|off`
(`device.ble`, after `reboot`), `sleep` (explicit BOOT-wake sleep), `reboot`,
`help`; and the settings / file commands `tools/dms_device.py` uses: `config`, `set <name> <value>`,
`unset <name>`, `defaults`, `ls [dir]`, `get <path> <offset> <length>`, `put …`, `rm <path>` (one JSON
reply line each — protocol in `main/console_fs.h`).  The engine commands are answered after the
current frame (up to a frame period); the settings and file commands at once, even while the
pipeline is busy or halted.

**Bench test without a car**: sit in good light, look at a point straight ahead until USB reports
`CALIBRATED` (within 60 s of the face appearing, ~25 s when you keep looking ahead; silent unless
`alerts.calib_done_beep` is on), then look away for longer than 3.5 s (with no phone sending a
speed). Check for the looking-away rhythm, `LONG_GLANCE` and `events.jsonl`. A sustained eye
closure should similarly produce `MICROSLEEP` / `SLEEP`.  For a desk demo use the demo settings
above.

The `speed` JSON pair is `[speed, speed_known]`: `[50.0,0]` without a speed source (the policy
speed), the phone's GPS speed and 1 while a linked phone sends it.  The feature CSV's `speed_kmh`
and `local_min` hold the phone's values (`nan` without them); `yaw_rate_dps` is always `nan`.
Event timestamps use monotonic seconds since boot; `unix` is the wall-clock time once a linked
phone has sent the time, else -1.

## 9. Frame rate — what it can and cannot catch

Measured on the board (`replay on`: the stored test frame of a driver at the mount's size in place
of the camera image; details in [`docs/COMPACT_PIPELINE.md`](../../docs/COMPACT_PIPELINE.md)):

| condition (firmware 3.5, status-line 10-s windows, Bluetooth advertising, logs written) | fps |
|---|---|
| face tracked, every model on (round-3 landmark models + gaze ensemble R3 on every 2nd frame; 12 min, 71 windows) | 20.7–21.8 (mean 21.3) |
| no face in view: the compact detector on every frame | 18.1–18.5 |
| `camcheck 400` with a face tracked: 400 of 400 live frames bit-exact | ~15 while it compares |
| firmware 3.6, face tracked, every model on (8 windows; firmware 3.5 the same day: 21.0–21.7, mean 21.25) | 20.9–21.6 (mean 21.2) |

The camera captures continuously into an internal-RAM ring copied to PSRAM by the GDMA, so live
frames stay intact while both cores run their models (`docs/COMPACT_PIPELINE.md`).  A flash erase
(35–65 ms with the flash cache off, a few every 10 s while the logs are written) stops both cores
and drops the frame or two it interrupts; the camera's 22.2 fps make up for them.

A lost track (the head turned away, a hand over the face) costs one detector frame, ~55 ms, to
find the face again.  The flash's free-space walk (reading the whole file system on a full flash,
through the flash's memory mapping) runs once after boot - when it makes room for the trip's
feature log - and then only when the writes could have used the remaining space, at most every
15 min.  Everything is timed in
seconds, so the frame rate changes what can be seen, not correctness.  From the scenario battery (`python tools/scenario_battery.py`):

| frame rate | catches |
|---|---|
| 5–30 fps | every staged behaviour (30 of 30): 2–4.5-s glances, phone checks, a 10-s stare and a train of 4-s looks escalating to `UNRESPONSIVE`, microsleeps ≥ 1 s, a nod with closed eyes, sleep, drowsy blinking, yawns, no false alarms |
| 2 fps | all but a nod with closed eyes and drowsy blinking (PERCLOS needs ≥ 4 fps) |
| 1 fps | also not a 3-s lap glance, a 1.5-s microsleep (a closure must span three frames), or the escalation of the 4-s look train |
| 0.2–0.5 fps | sustained looks away (≳ 2 frame periods), eyes closed for long, a missing driver — **not** 1–6-s glances or microsleeps; no false alarms from normal driving (at 0.5 fps glasses glare on 10 % of the frames raises false closure alerts) |

At the board's rates every staged behaviour is caught, also with the gaze network on every 2nd frame
(`python tools/scenario_battery.py --gaze-every-n 2`: the same 30 of 30 at 5–30 fps).

## 10. Troubleshooting

Start with `python tools/dms_device.py log`: the last boot step or pipeline stage named there is
where it stopped.

* **LED solid and never blinks** — booting, or stuck in a boot step: `log` shows `boot n/10 (...) still
  running after N s`.  No reply at all on the port: the firmware is not running (re-flash the merged
  image) or another program holds the port.
* **LED slow blink (1 s on / 1 s off)** — halted or camera failing: `log` gives the `HALTED ...` or
  `camera: ... failed` line with the fix.
* **`HALTED at boot step 7/10 (face detector, face and eye models (TFLM))`** — the `tflm:` line above it
  names the model and the TFLM reason (`TFLM: Failed to allocate ... missing: N` = out of memory;
  `Didn't find op` = a model / firmware mismatch: flash the merged image).
* **Reboots when the camera starts / on engine start** — a weak USB supply; use a better adapter or
  cable; `trip.json` says `"brownout":true`.
* **`esp_camera_init` fails** — reseat the Sense expansion board.
* **"models partition missing"** — flash the merged image (or all four images of
  `flash_args.txt`), not only the application: the application needs its release's partition table
  and models partition.
* **No sound** — run `python tools/dms_device.py beep`. `"buzzer_gpio":-1` or the wrong pin:
  `set device.buzzer_gpio <GPIO>` and reboot. Right pin but silent: check the solder joints and
  that `-` goes to GND; `stats` shows `"muted":1` when `mute` / `shadow_mode` is on.  While a
  linked phone is connected and can play, it plays the alerts instead (`ble` shows `"target":1`).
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
* **The phone does not find or pair with the board** — `ble` shows whether Bluetooth runs (and why
  not), the paired phones, the pairing window, what the board advertises (`adv`) and a setup in
  progress (`hold`).  With a phone already paired, open the window with 5 presses of BOOT or
  `ble pair` (5 presses also free the window from another phone stuck setting up); 10 presses forget
  every phone; flashing the merged image forgets every phone.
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
network vs ONNX, MediaPipe glue, camera-only regression cases, image-quality helpers, the Bluetooth
link logic and protocol codec, and the USB settings / file console: the
firmware's own `console_fs.c` / `config_edit.c` / `retention.c` driven by `tools/dms_device.py`).
The partition layout is `partitions.csv`; `build_models_partition.py` and `release_firmware.py`
read their offsets from it.
