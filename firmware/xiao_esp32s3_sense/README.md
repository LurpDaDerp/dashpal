# Driver-monitoring dashcam — Seeed XIAO ESP32S3 Sense

A fully isolated driver monitor: it watches the driver through the XIAO's camera, learns where
"straight ahead" is in the first minute of every drive, and beeps when the driver looks away too
long, closes their eyes, or shows fatigue — following the DMS design spec (thresholds from Euro
NCAP 2026 and the EU ADDW rule).  Nothing leaves the car: no Wi-Fi, no Bluetooth, no cloud.

What runs on the board, per frame: OV2640 camera → int8 BlazeFace face detector → int8 Face Mesh
V2 (478 landmarks) → the gaze network (C, float16 weights) → **dms-core** (the same engine as the PC
reference in `dms/`, proved identical by the parity test) → piezo sounds, status LED, logs and event
clips, USB-serial JSON.

**No microSD card needed.**  Everything lives in the board's own 8 MB flash (see "Memory map" below):
the firmware, the three models, and a 1.44 MB file system for the settings, the trip logs and the
event clips.  Settings are changed and logs / clips downloaded
over the USB cable with `tools/dms_device.py` (or any serial terminal).

**Read "Frame rate" (below) before relying on it** — no board was attached while this firmware was
developed, and the MCU runs the full 478-point mesh plus the gaze transformer at an estimated
5–10 s per frame, which limits what it can catch.

---

## 1. Parts

| part | notes |
|---|---|
| **Seeed Studio XIAO ESP32S3 Sense** | the Sense variant (the camera expansion board); ESP32-S3R8, 8 MB PSRAM, 8 MB flash.  **No microSD card** — the slot stays empty (a card is ignored) |
| automotive 12 V → 5 V USB adapter + USB-C cable | a quality adapter (≥ 1 A); engine cranking can dip the supply — the firmware survives it (brownout reset; the power-loss-safe file system loses at most the last 10 s of the feature log, 1 s of events) |
| a USB-C data cable to a PC | once, for flashing and setup; later to download logs and clips |
| GPS module, NMEA 0183, 3.3 V | u-blox NEO-6M / NEO-7M / NEO-M8N or any NMEA receiver (9600 baud default).  **Strongly recommended**: speed gates every rule (nothing sounds below 20 km/h, the look-away budget is 3 s at ≥ 50 km/h and 6 s below) and gives the clock for the night-time fatigue factor.  Without it the device assumes 50 km/h. |
| 6-axis IMU breakout, I2C | MPU-6050 (GY-521), MPU-6500, MPU-9250, or ST LSM6DS3 / LSM6DS3TR-C / LSM6DSL / LSM6DSO (e.g. Grove).  Recommended: yaw rate for turns and curves (the forward zone widens into a turn), straight-driving detection for calibration, and wake-on-motion so the board can sleep while parked.  Any mounting orientation works. |
| passive piezo buzzer + NPN transistor (2N2222 / S8050) or logic MOSFET (AO3400) + 1 kΩ | loud enough over road noise when driven from 5 V (a piezo straight on the GPIO is only audible in a quiet cabin) |
| LED + 330 Ω | status light (the on-board orange LED mirrors it, but is hidden once the board is in a case) |
| optional: 850 nm IR LEDs + logic-level MOSFET + resistors | night vision; also fit a NoIR lens or remove the OV2640's IR-cut filter (OV2640-class sensors respond poorly at 940 nm) |
| optional: 1–5 F / 5.5 V supercapacitor behind a diode on 5 V | rides through short supply sags |

## 2. Wiring

```
                 XIAO ESP32S3 Sense (top view, USB-C up)
        GPS TX ──► D7 (GPIO44)            D0 (GPIO1) ◄── IMU INT / INT1
     (opt) GPS RX ◄── D6 (GPIO43)         D1 (GPIO2) ──► buzzer driver (1 kΩ → transistor base / MOSFET gate)
                                          D2 (GPIO3) ──► status LED ─ 330 Ω ─ GND
                                          D3 (GPIO4) ──► IR LED MOSFET gate (100 kΩ pull-down to GND)
                                          D4 (GPIO5) ◄─► IMU SDA
                                          D5 (GPIO6) ──► IMU SCL
        3V3 ──► GPS VCC, IMU VCC           GND ──► all grounds
        5V  ──► buzzer +, IR LED anodes (through their resistors)
        BOOT button (on board)  = the user button          on-board flash = storage (no microSD)
```

| function | pin | GPIO | notes |
|---|---|---|---|
| GPS TX → board RX | D7 | 44 | UART1, 9600 8N1 |
| board TX → GPS RX | D6 | 43 | optional (nothing is sent to the GPS) |
| IMU SDA / SCL | D4 / D5 | 5 / 6 | I2C 400 kHz; the breakout's pull-ups |
| IMU interrupt | D0 | 1 | wakes the board from deep sleep on motion |
| piezo (via driver) | D1 | 2 | PWM |
| status LED | D2 | 3 | active high |
| IR illuminator gate | D3 | 4 | active high |
| button | BOOT | 0 | on the board; also wakes from sleep |

Never connect anything to GPIO19/20 (USB) or the camera pins (GPIO10–18, 38–40, 47, 48).  D8–D10
(GPIO7–9) are no longer used by the firmware (they stay wired to the empty microSD slot; cut J3 on
the Sense board before using them for something else).  Full peripheral notes:
[`PERIPHERALS.md`](PERIPHERALS.md).

**Buzzer driver** (recommended): D1 → 1 kΩ → base of an NPN (2N2222 / S8050); emitter to GND;
piezo between 5 V and the collector.  (With a logic-level N-MOSFET: gate to D1 through 100 Ω,
source to GND, piezo between 5 V and the drain.)

## 3. Flash the firmware

The release is one merged image (6.7 MB): bootloader, partition table, application and the models
partition (the int8 detector and mesh and the float16 gaze weights).  It stops where the storage
partition begins, so **re-flashing a new release keeps your settings and logs**.
On the first boot the firmware formats the empty storage partition by itself (≈ 1 s, once).

**Option A — browser (Chrome or Edge, no install).**  From this repository's `firmware` folder run
`python -m http.server 8000`, open <http://localhost:8000/webflash/>, plug the board in, click
*Install* and pick its port.

**Option B — esptool.**
```
pip install esptool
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

To wipe everything (settings, logs, clips) run `esptool.py --chip esp32s3 erase_flash` before
flashing, or tick *Erase device* in the browser installer.

### Memory map

| 8 MB flash | offset | size | contents |
|---|---|---|---|
| bootloader + partition table | 0x0 | 36 KB | |
| nvs, phy_init | 0x9000 | 28 KB | ESP-IDF system data |
| factory | 0x10000 | 1 MB | the application (0.72 MB) |
| models | 0x110000 | 5.5 MB | int8 face detector 0.2 MB, int8 face mesh 3.7 MB, float16 gaze network 1.7 MB (5.37 MB, memory-mapped: never copied into RAM) |
| storage | 0x690000 | 1.44 MB | LittleFS at `/data`: `config.json`, trip logs, event clips |

| 8 MB PSRAM (at run time) | size |
|---|---|
| TFLM tensor arenas (detector + mesh) | 1.63 MB |
| gaze network weights (a copy of the flash blob: faster to read) | 1.7 MB |
| gaze network workspace | 0.4 MB |
| camera frame (VGA RGB565) | 0.6 MB |
| dms-core engine + front end (the one live calibration) | 0.5 MB |
| clip ring (the last ≥ 15 s of 320x240 JPEGs) + encoder buffers | 0.6 MB |
| log rings, console buffers | < 0.1 MB |
| **free** | **≈ 2 MB** |

The models are the same bytes as in every earlier release (same sha256 in
`../release/models_partition.json`), so the accuracy is exactly the same; only their flash address
moved.

## 4. Settings (over USB — no card)

The defaults suit a left-hand-drive car with the camera in front of the driver; most installs change
nothing.  Settings live in `config.json` on the board and are edited over the USB cable, before the
board goes into the car (or any time later).  With a PC and this repository:

```
pip install pyserial
python tools/dms_device.py set driver_side RHD          # right-hand drive (mirrors every zone)
python tools/dms_device.py set tz_offset_min -300       # local time = GPS UTC + this (US Eastern)
python tools/dms_device.py set shadow_mode true         # a first test drive: log alerts, never sound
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
| `tz_offset_min` | 0 | local time = GPS UTC + this many minutes (e.g. -300 US Eastern, 60 CET) — for the night-time fatigue factor |
| `units` | `kmh` | |
| `shadow_mode` | false | true: compute and log every alert but never sound |
| `vehicle.assumed_speed_kmh` | 50 | the speed assumed without a GPS fix |

**Any** engine threshold can be set by its name in `dms/config.py` — e.g.
`set distraction.buffer_highway_s 3.2` or `set drowsiness.microsleep_s 1.2`; an invalid combination is
refused.  Device settings:

| `device.` setting | default | meaning |
|---|---|---|
| `gaze_every_n` | 1 | run the gaze network on every Nth frame (the landmark rules — eyes, head, mouth — run on every frame) |
| `redetect_every_n` | 1 | face detector cadence: 1 = every frame (validated), N = landmark tracking with a re-detection every N frames |
| `sleep_after_s` | 300 | deep sleep after this long at GPS speed 0 with nobody in the seat (0 = never); needs the GPS |
| `overheat_c` / `overheat_clear_c` | 80 / 70 | pause processing when the chip is this hot (parked in the sun) |
| `clips`, `clip_pre_s`, `clip_post_s` | on, 10, 5 | dashcam clips around every warning / critical alert |
| `clip_fps`, `clip_quality` | 1, 60 | JPEGs per second in a clip and their quality (a 15 s clip ≈ 150 KB of flash) |
| `ir_mode`, `ir_on_below`, `ir_off_above` | `auto`, 45, 80 | IR illuminator: `auto` by face brightness (0–255), `on`, `off` |
| `log_features`, `serial_frames` | on, on | the feature log; the per-frame JSON on USB |
| `speed_override_kmh` | off | bench testing without GPS: a fixed speed |
| `gps_baud` | 9600 | |

## 5. Install in the car

* **Camera position**: low and near the driver's line of sight — on top of the instrument cluster
  or the steering column — within about 20–30° of straight in front of the face, the whole face in
  view, not in direct sun.  The calibration removes the remaining offset; the device learns its own
  mount.
* **Power** from the 12 V socket through the USB adapter.  If the socket stays live with the
  ignition off, the board sleeps after 5 minutes parked with nobody in the seat (GPS + IMU needed)
  and wakes on motion.
* Mount the GPS antenna with a view of the sky (dashboard) and the IMU anywhere rigid.

## 6. Using it

**First boot**: an ascending three-note sound; the status LED is solid while the models load
(a few seconds), then:

| status LED | meaning |
|---|---|
| double blink every second | calibrating: learning where the road is (first minute of driving at ≥ 20 km/h) |
| one short blink every 2 s | monitoring |
| fast blink (4 Hz) | no face in view |
| on 0.8 s / off 0.2 s | monitoring limited (eyes not readable: sunglasses, darkness, head turned away) |
| triple blink every 2 s | too hot: paused |
| solid | an alert is sounding |

| sound | meaning |
|---|---|
| one soft two-note chime | advisory: signs of tiredness, phone-checking pattern, repeated long glances, monitoring blocked |
| two-tone beep every second | warning: eyes off the road too long / too much time looking away / drowsy — stops the moment you look back at the road |
| loud rising tone, getting louder every 2 s | critical: eyes closed (microsleep / sleep) or no reaction to a warning — stops after your eyes are open and on the road for 1 s |
| single low beep | calibration done |
| two quick clicks | button press registered |

**Just drive.**  There is nothing to set up per trip.  Every time the car (and so the board) is
switched on, the device calibrates afresh: it learns where "straight ahead" is for whoever is
driving in the first minute at ≥ 20 km/h (during that minute only eye-closure alerts and the basic
look-away budget are active).  It keeps exactly one calibration — this driver's, in memory — and
stores none between drives, so a different driver, a moved seat or a re-mounted camera never
inherits a stale one.

The calibration then keeps adjusting itself for the whole drive:
* slow drift is followed continuously (at most 0.5° per minute);
* every 15 s the last 3 minutes of straight driving are checked, and when the driver's "straight
  ahead" has moved by 2° or more (slumping, a steering-wheel or seat adjustment, changing light)
  the calibration jumps to the new position;
* when the driver's head clearly moves — sitting ~5 cm to the side, or closer / farther by 10 %,
  for more than 10 s — the device re-learns from the new posture alone, about 45 s later, and
  re-learns the eye-openness baseline too;
* a different face after a stop starts a fresh calibration for the new driver.
None of this makes a sound; it is logged (`RECENTRED`, `POSTURE_CHANGE`) in `events.jsonl`.

**Button (BOOT)**:
* **short press while parked** — "that alert was wrong": tags the last alert in the log (for tuning;
  it never switches an alert off);
* **hold 3 s** — recalibrate from scratch now (rarely needed: re-mounting the camera mid-drive is
  detected, and posture changes are followed by themselves).

**What it alerts on** (at ≥ 50 km/h; at 20–50 km/h the budgets are 6 s): a glance at the centre
screen or passenger > 3 s, at the lap / phone > 2.4 s, far sideways > 2 s (3 s for a shoulder
check), at a mirror or the instruments > 4 s; 10 s of looking away within 30 s; three phone glances
in 30 s (advisory); eyes closed ≥ 1 s (microsleep) / ≥ 3 s (sleep); no return to the road within
3 s of a warning; a fatigue score from PERCLOS, blinks, yawns and nods (advisory at 40, warning at
60 / 80).  Nothing sounds below 20 km/h (except critical eye-closure alerts above 10 km/h).

## 7. Logs and clips after a drive

The board keeps them in its flash:

```
config.json                     your settings (only what differs from the defaults)
dms/trip_0012/                  one folder per power-up / wake
    trip.json                   firmware, reset reason (BROWNOUT after a crank dip), settings applied / rejected
    events.jsonl                every event: type, time, tier, whether it sounded, GPS time
    features.csv, .csv.1, …     the per-frame features (≤ 10 Hz), 64 KB segments, the newest 4 kept per trip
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

Open the board's port at 115200 baud (`idf.py -p PORT monitor`, `python -m serial.tools.miniterm PORT
115200`, or any terminal).  Every frame prints one JSON line, e.g.

```
{"t":312.41,"q":"TRACKING","mode":"VALID","fps":0.142,"ms":{"cap":4,"det":270,"crop":40,"mesh":2100,"gaze":4300,"core":6.2},
 "gaze_ran":1,"gaze":[-4.2,-1.0],"head":[2.1,-3.5,0.4],"rel":[1.3,-0.8],"zone":"ROAD_CENTRE","cal":"CALIBRATED",
 "centre":[-5.5,-0.2],"r":9.1,"cal_progress":1.00,"warmup":0,"buf":[3.00,3.00],"glance":0.0,"vats":0.0,"open":0.94,
 "closed":0,"closure":0.0,"perclos":0.012,"fatigue":[0,"ALERT",0],"speed":[64.2,1],"yaw_rate":0.3,"gps":1,"imu":1,
 "sound":"none","crit":0,"ir":0,"temp":51.5}
```
and every event one line (`{"event":"LONG_GLANCE","t":…,"tier":2,"audible":1,"detail":"CENTRE_STACK",…}`).
`ms` are the **measured** stage times of that frame — the numbers to check first on a new board.

Commands (type and press Enter): `reset` (new trip), `calib` (recalibrate), `tag` (tag the last
alert), `summary`, `stats` (memory, flash storage, GPS, IMU, temperature, reset reason), `speed <km/h>`
(bench override; `speed -1` = back to GPS), `mute` / `unmute` (shadow mode), `sleep`, `reboot`,
`help`; and the settings / file commands `tools/dms_device.py` uses: `config`, `set <name> <value>`,
`unset <name>`, `defaults`, `ls [dir]`, `get <path> <offset> <length>`, `put …`, `rm <path>` (one JSON
reply line each — protocol in `main/console_fs.h`).  The engine commands are answered after the
current frame (up to a frame period); the settings and file commands at once, even while the
pipeline is busy or halted.

**Bench test without a car**: `speed 60`, sit in front of the camera for a minute looking at a
point straight ahead (calibration: single low beep), then look away at your lap for 3 s.

## 9. Frame rate — what it can and cannot catch today

The spec's own hardware note: "A full 478-point FaceMesh plus your gaze transformer is unlikely to
hold 10 fps; benchmark it rather than assume."  The estimate for this build from its cycle counts is
≈ 2.4 s for the detector + mesh and ≈ 3–6 s for the gaze network per frame (`docs/review_optimization.md`
§9); read the real numbers from the serial `ms` field.  Everything is timed in seconds, so a slow
frame rate reduces what can be seen, not correctness.  From the scenario battery
(`python tools/scenario_battery.py`):

| frame rate | catches |
|---|---|
| ≥ 2 fps | every staged behaviour: 2–4.5-s glances, phone checks, microsleeps ≥ 1 s, sleep, yawns, no false alarms |
| 1 fps | all but 1-s microsleeps (a closure must span three frames) |
| 0.2–0.5 fps (today's estimate) | sustained looks away (≳ 2 frame periods), eyes closed for long, a missing driver, fatigue trends — **not** 1–3-s glances or microsleeps; no false alarms from normal driving |

To reach the spec's 8–12 fps the plan is the spec's own: distil a 70–100-point landmark model and
retrain the gaze head on that subset (or move to the ESP32-P4).  Until then, `gaze_every_n` 2–3 runs
the gaze network less often (the eye-closure, head and mouth rules run on every mesh frame).

## 10. Troubleshooting

* **Reboots when the camera starts / on engine start** — a weak USB supply; use a better adapter or
  cable; `trip.json` says `"brownout":true`.
* **`esp_camera_init` fails** — reseat the Sense expansion board.
* **"models partition missing"** — flash the merged image (not just the app).  An image from before
  the no-SD release has the models at another address: flash the new merged image, not only its app.
* **No sound** — check the buzzer driver wiring (D1); `shadow_mode` or the `mute` command silence it;
  nothing sounds below 20 km/h — without GPS the device assumes 50 km/h.
* **LED "monitoring limited" all the time** — the face is too dark (fit IR LEDs / a NoIR lens), the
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

```
. ~/esp/esp-idf/export.sh                       # ESP-IDF v5.5 (esp-tflite-micro 1.4, esp32-camera 2.1 via the component manager)
cd firmware/xiao_esp32s3_sense
idf.py -B build build                           # app + bootloader + partition table
python ../../tools/build_models_partition.py    # models partition (int8 models + gazenet_weights_f16.bin)
python ../../tools/release_firmware.py          # -> firmware/release/: images, flash_args.txt, merged image (same shell: needs esptool)
```
After changing any threshold's default in `dms/config.py`, the event vocabulary or the face
geometry: `python tools/gen_config_header.py`.  Verification on the host:
`python -m unittest discover -s tests` (rule edges, Python ↔ C engine parity, front-end parity, gaze
network vs ONNX, MediaPipe glue, firmware helpers, and the USB settings / file console: the
firmware's own `console_fs.c` / `config_edit.c` / `retention.c` driven by `tools/dms_device.py`).
The partition layout is `partitions.csv`; `build_models_partition.py` and `release_firmware.py`
read their offsets from it.
