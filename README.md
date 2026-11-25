# Driver monitoring system (deployment stack)

A camera-only driver monitor for the **Seeed XIAO ESP32S3 Sense with its supplied camera** and a
**passive buzzer** wired to its header (D0; a KY-012 active buzzer works too). It infers gaze direction from 478 face
landmarks, flags prolonged looks away, eye closures, a handheld phone at the ear, and fatigue
indicators from blinks, yawns and head nods, and sounds them on the buzzer. No GPS, IMU, external light, external LED, microphone
input, or microSD card is needed or used.

The firmware runs compact face, eye (with an eye-closure head), gaze and phone-at-ear networks
distilled for the board ([`docs/COMPACT_PIPELINE.md`](docs/COMPACT_PIPELINE.md)), a per-drive
calibration, zone rules, fatigue scoring, event logs and clips.  Without a speed source it uses a
fixed camera-only policy: a **3.5-second look-away budget** (`distraction.buffer_unknown_s`), no
low-speed suppression, no vehicle-turn adjustment and no night weighting
(`vehicle.assumed_speed_kmh` = 50 selects that policy; it is neither a measured nor an inferred
speed).  Monitoring runs whenever the device is powered, including while parked; a missing face
does not put the device to sleep.

**Bluetooth: the RoadWise phone app (DashPal link, optional).**  A paired phone that is connected
plays every alert, critical ones included, while it confirms each one in time (750 ms, 400 ms for a
critical alert) and keeps in touch; otherwise, or when it cannot play, the buzzer plays it.  It
receives every event and sends its local time and, while it records a drive, its GPS speed (only from
a fix whose speed accuracy is 2 m/s or better): the engine then uses the
speed-dependent budgets (3.5 s at ≥ 50 km/h, 6 s at 20–50 km/h), the speed gates (warnings from
20 km/h until below 15 km/h for 2 s; critical alerts at any speed, stopped included, except a
microsleep, which sounds with the warnings) and the night factor.  The app scores DashPal events
only at 10 mph (16.09 km/h) or more, so an alarm below 16 km/h, at a stop included, costs no points.
A phone pairs with one tap while the board's pairing window is open (X25519 with key confirmation,
no code); the board keeps the new phone only in memory until the app's setup finishes, and a cancelled
setup leaves it pairable again.  Every connection proves the pairing on both sides and every message
is encrypted and authenticated (AES-128-GCM), with no Bluetooth bonding.  Protocol:
[`docs/BLE_PROTOCOL.md`](docs/BLE_PROTOCOL.md).

```
camera → face + 478 landmarks → gaze network + head / eye / mouth features
       → quality → calibration → zones → distraction / drowsiness / fatigue
       → buzzer (or the linked phone) + built-in LED + USB event output + on-board logs and clips
```

The buzzer sounds each kind of alert with its own rhythm (looking away, drowsy, eyes closed / no
response escalating every 2 s, no face, unsafe behaviour; or one rhythm per tier), and the built-in
LED is solid while an alert sounds. Wiring and sounds:
[`PERIPHERALS.md`](firmware/xiao_esp32s3_sense/PERIPHERALS.md).  The portable Python/C engine also
accepts yaw-rate context for research replays; the firmware never has a yaw rate, and its speed and
local time come only from a linked phone.

**→ Hardware installation and flashing: [`firmware/xiao_esp32s3_sense/README.md`](firmware/xiao_esp32s3_sense/README.md).**
Only the Sense board with its camera and USB power/data cable are needed. Models, settings, logs
and clips live in the board's 8 MB flash. The ready-to-flash merged image is in `firmware/release/`;
it is firmware 3.3 (Bluetooth link v1, with Bluetooth bonding) until 3.6 passes its hardware gate
([`docs/HARDWARE_VALIDATION.md`](docs/HARDWARE_VALIDATION.md) section 1), and a RoadWise app that
speaks link v3 cannot connect to it. To run 3.6 now, build and flash it from source (board README
section 11).
**→ Design, validation and limitations: [`docs/DESIGN.md`](docs/DESIGN.md).**

**Frame rate (firmware 3.5, measured on the board): 20.7–21.8 frames per second** (mean 21.3)
with a face tracked, every model running, Bluetooth on and every log written, in each 10-s window of
a 12-minute run (the camera runs at 22.2 fps; a window in which an event clip is saved to the flash
can fall below 20); 18.1–18.5 with no face in view (the detector on every frame); firmware 3.6 the same
with the stored test frame (20.9–21.6, mean 21.2); firmware 2.x ran
0.07–0.1 ([`docs/COMPACT_PIPELINE.md`](docs/COMPACT_PIPELINE.md)).  **Gaze accuracy: 5.11° mean angular error**
on every tracked frame of the 7 held-out Look Both Ways drivers (the 3.0 gaze network: 5.96° on the
standard 600-frame protocol), with the int8 two-member gaze ensemble R3 and the round-3 face / eye
models, which hold up when the camera is mounted off-axis: 8.94° mean over a synthetic grid of
camera placements (azimuth ±50°, elevation −20…+40°; round-2 C3 9.75°, round 1 21.3°), the face
lost on 1.8 % of those views instead of 20.3 %
([`docs/COMPACT_PIPELINE.md`](docs/COMPACT_PIPELINE.md)). While no face is in view the detector
looks for one at 10–13 frames per second. Camera-only monitoring also requires enough visible
light to read the face.

**Hardware in the loop:** dataset video replayed through the board itself
([`HIL_INTEGRATION.md`](firmware/xiao_esp32s3_sense/HIL_INTEGRATION.md)): on 3 held-out Look Both
Ways sessions (5,507 frames, 23 min of driving) the board (its config.json: the demo settings, `demo_config.json`) and its host twin raise the same audible
alerts at the same frames (3 LONG_GLANCE, all on labelled off-road gaze), detection is ready
28.8 / 29.4 / 60.4 s after the face appears (the last on the first frame after a 24-s recording
gap), and the gaze error against the labels is 4.8 / 4.8 / 6.0°
(device) vs 4.8 / 4.8 / 6.0° (host) with the round-1 gaze model.  With C3, Subject03_1 on the
board: 5.10° (host 5.10°), 3.86° after the road-centre calibration's offset (round 1: 3.92°), the
same readiness (29.4 s) and no audible alert, as the host twin.  With R3 and the round-3
landmark models, Subject03_1 / Subject11_1 on the board: 4.49 / 6.92° (host 4.50 / 6.91°), 3.74 /
4.94° after the offset, every event on the same frame as the host twin, ready after 32.2 / 29.2 s,
and every audible alert on labelled off-road gaze (including the Subject03_1 glance C3 missed).

## Layout

| path | what |
|---|---|
| `dms/` | the Python reference of dms-core (`engine.py` and its modules) + the PC front end (`monitor.py`), replay and logging |
| `firmware/components/dms_core/` | dms-core in portable C99 (`dms_core.h`), the C front end (`dms_frontend.h`), the gaze networks (`gazec.h`: the compact one the board runs; `gazenet.h`: the full one) |
| `firmware/xiao_esp32s3_sense/` | the ESP-IDF dashcam application; `firmware/release/` the flashable image; `firmware/webflash/` the browser flasher |
| `models/` | the ONNX gaze network, the MediaPipe models (PC) |
| `tools/` | `dms_device.py` (the dashcam over USB: settings, log / clip download, the live camera viewer with `driver_screen.py`), `lbw_replay_eval.py`, `scenario_battery.py`, `replay_csv.py`, `signature_eval.py`, `gen_config_header.py`, model / firmware tooling |
| `tests/` | rule edges (`test_engine.py`), front end, Python↔C parity, firmware helpers |
| `docs/` | `DESIGN.md`, `BLE_PROTOCOL.md` (the DashPal Bluetooth link), `COMPACT_PIPELINE.md` (the board's models and frame rate), `MCU_MODELS.md` (MediaPipe on the MCU), `review_optimization.md` (firmware speed), `research/` |

## Where it lives: WSL ext4, two Python environments

The repository is on the WSL Ubuntu ext4 filesystem: `/home/lurpd/dev/dashpal`
(`\\wsl$\Ubuntu\home\lurpd\dev\dashpal` from Windows).  Editing, git, the tests and the ESP-IDF
build run in WSL; the research repo `gaze-direct` and the datasets are in WSL too
(`/home/lurpd/DevelopmentWSL2/...`).  WSL cannot see the board's USB port, so everything that
talks to the board runs on Windows, reading the repository through `\\wsl$`.

**WSL** (`.venv`: tests, replay / evaluation tools, the firmware build):

```
cd ~/dev/dashpal
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" ai-edge-litert   (once)
.venv/bin/python -m pytest -q tests
. ~/esp/esp-idf/export.sh && cd firmware/xiao_esp32s3_sense && idf.py -B build_reaim build
```

**Windows** (a venv outside the repository: the board on USB - camera viewer, monitor, settings,
flashing):

```
py -3.13 -m venv %USERPROFILE%\.venvs\dashpal-win                                       (once)
%USERPROFILE%\.venvs\dashpal-win\Scripts\python -m pip install pyserial opencv-python numpy esptool   (once)
%USERPROFILE%\.venvs\dashpal-win\Scripts\activate
set REPO=\\wsl$\Ubuntu\home\lurpd\dev\dashpal
python %REPO%\tools\dms_device.py ports          # the board's port (COM3)
python %REPO%\tools\dms_device.py view           # live camera: the gaze demo's driver screen
python %REPO%\tools\dms_device.py monitor        # boot log replay, then the live lines
%REPO%\firmware\xiao_esp32s3_sense\flash.bat COM3                     # flash the release image
python -m esptool --chip esp32s3 --port COM3 write-flash 0x10000 %REPO%\firmware\xiao_esp32s3_sense\build_reaim\dms_xiao_esp32s3_sense.bin
                                                 # or just the app built in WSL (keeps settings, pairings, models)
```

If reading through `\\wsl$` fails, copy the `.bin` to a Windows folder first and flash that copy.

The WSL `.venv` also reads mediapipe / torch / opencv from another environment through
`.venv/lib/python3.12/site-packages/research_test_dependencies.pth`
(`/home/lurpd/DevelopmentWSL2/driver-gaze-detection-3d/.venv/lib/python3.12/site-packages`).

## Quick start (PC)

```
# Python >= 3.10 with numpy + onnxruntime (+ mediapipe + opencv for a camera)
python -m unittest discover -s tests          # rule edges, front end, parity (builds the host C library)
python tools/scenario_battery.py              # staged scenarios at 30 -> 0.2 fps
python tools/lbw_replay_eval.py               # the Look Both Ways replay table
python tools/replay_csv.py features.csv       # replay a dashcam / app feature log through the engine
```

In code:

```python
from dms.monitor import DriverMonitor          # landmarks -> gaze network -> dms-core
from dms.engine import DmsCore                 # or feed FrameInput records directly
from dms.config import DmsConfig

monitor = DriverMonitor(DmsConfig.from_json("config.json"))
out = monitor.process(landmark_frame)          # EngineOutput: zone, buffer, openness, fatigue, sound, events
```

## Reference measurements (details in docs/DESIGN.md §8)

| | |
|---|---|
| rule edges + edge cases (3.49 / 3.51-s glances, mirror grace, D4 through short returns, the speed context, blink hold-through, looking down vs closed, calibration edge cases, …) | 81 + 27 tests pass |
| Look Both Ways, 75 sessions / 28 attentive drivers / 7.55 h: detection ready | 75 / 75, median 46 s after the face appears, ≤ 60 s guaranteed (a tentative, conservatively used centre at 55 s; 73 / 75 by the clock, the other 2 are recording gaps over the deadline); centre 0.61° median from the oracle |
| … audible alerts per hour without a speed source / at a known 50 km/h / at a known 30 km/h (LBW records no speed: a constant stand-in) | 1.06 / 1.06 / 0.80; without a speed source 2 of the 8 are engine errors (the labelled gaze was on the road), 0.26 / h — the spec's nuisance target is < 0.5 |
| 100-Driver looking-down clips raising a closure alert | 3 %, texting 10-14 %, sleep clips 63 % with landmarks only; with esp-eyestate's eye-closure head (as on the board): 0 %, 0 %, sleep 80 % (held-out drivers 0 %, 0 %, 79 %) |
| staged scenarios (30 behaviours) | 30 / 30 at 5–30 fps (8, 15 and 20 included; also with the gaze network on every 2nd frame); long events only at ≤ 0.5 fps |
| face-shape signature (driver change after a stop) | AUC 0.976 on 28 LBW drivers |
| Python ↔ C engine parity | identical events at identical frames (`tests/test_c_core_parity.py`) |

## Conventions

Camera `+x` image right, `+y` down, `+z` away from the camera; stored gaze `s = diag(1, 1, −1) p`;
yaw `atan2(x, z)` (+ image right), pitch `atan2(−y, hypot)` (+ up).  Zones are driver-relative
degrees from the calibrated road centre with **yaw positive toward the passenger** (the spec's
convention); `vehicle.driver_side` (LHD / RHD) and `vehicle.camera_mirrored` map the camera read
into it.  Every threshold is in `dms/config.py` and can be overridden from JSON on the PC and from
`config.json` on the dashcam (edited over USB: `tools/dms_device.py set <key> <value>`);
`tools/gen_config_header.py` keeps the C engine in step.
