# Driver monitoring system (deployment stack)

The real-world driver monitoring system built on the promoted landmark-gaze pipeline, implementing
the **Driver Monitoring System (DMS) Design Spec** (2026-09-22): a road centre learned in the first
minute of every drive, a zone-aware, angle-weighted look-away budget (3 s at highway speed, 6 s
at 20–50 km/h, faster for lap and far-lateral glances, slower for mirrors), Euro NCAP's cumulative
rule, instant alerts on eye closures ≥ 1 s, a slower fatigue score from PERCLOS, blinks, yawns and
nods, and a four-tier alert policy built to stay quiet enough that drivers keep it switched on.

One decision engine (**dms-core**) runs in two products: a fully isolated **ESP32-S3 dashcam**
(Seeed XIAO ESP32S3 Sense, powered from the 12 V socket) and the phone app's optional DMS.  It
never sees pixels: per-frame features + vehicle context in, events + sounds out.  This repository
is separate from the research project: nothing here changes the research pipeline, its logs or
its papers.

```
camera ─► face + 478 landmarks ─► gaze network ─► per-frame features ─┐
GPS speed · IMU yaw rate · clock ────────────────────────────────────┤
                                                                      ▼
   dms-core: quality ─► calibration ─► zones ─► distraction D1-D4 ─► drowsiness F1-F4
             ─► fatigue score ─► alert manager ─► buzzer / speaker · LED · event log · clips
```

**→ Setting up the dashcam: [`firmware/xiao_esp32s3_sense/README.md`](firmware/xiao_esp32s3_sense/README.md)**
(parts, wiring, flashing, settings over USB, first drive, what the lights and sounds mean, logs and
clips).  No microSD card: models, settings, logs and clips all live in the board's 8 MB flash.
**→ How it works, deviations from the spec, measurements: [`docs/DESIGN.md`](docs/DESIGN.md).**

## Layout

| path | what |
|---|---|
| `dms/` | the Python reference of dms-core (`engine.py` and its modules) + the PC front end (`monitor.py`), replay and logging |
| `firmware/components/dms_core/` | dms-core in portable C99 (`dms_core.h`), the C front end (`dms_frontend.h`), the gaze network (`gazenet.h`) |
| `firmware/xiao_esp32s3_sense/` | the ESP-IDF dashcam application; `firmware/release/` the flashable image; `firmware/webflash/` the browser flasher |
| `models/` | the ONNX gaze network, the MediaPipe models (PC) |
| `tools/` | `dms_device.py` (the dashcam over USB: settings, log / clip download), `lbw_replay_eval.py`, `scenario_battery.py`, `replay_csv.py`, `signature_eval.py`, `gen_config_header.py`, model / firmware tooling |
| `tests/` | rule edges (`test_engine.py`), front end, Python↔C parity, firmware helpers |
| `docs/` | `DESIGN.md`, `MCU_MODELS.md` (MediaPipe on the MCU), `review_optimization.md` (firmware speed), `research/` |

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
monitor.set_vehicle_speed(62.0)                # GPS / CAN / simulator; None = no speed source
out = monitor.process(landmark_frame)          # EngineOutput: zone, buffer, openness, fatigue, sound, events
```

## Measured (details in docs/DESIGN.md §8)

| | |
|---|---|
| rule edges (2.99 / 3.01-s glances, mirror grace, blink hold-through, looking-down gate, …) | 51 tests pass |
| Look Both Ways, 75 sessions / 28 attentive drivers / 7.55 h: calibrated | 75 / 75, median 83 s; centre 0.66° median from the oracle |
| … audible alerts per hour at an assumed 50 km/h / 30 km/h (LBW records no speed) | 2.39 / 0.66, of which engine errors (labelled gaze on the road) 0.40 / 0.13 — the spec's nuisance target is < 0.5 |
| staged scenarios (17 behaviours) | 17 / 17 at 2–30 fps; no false alarm at any rate; long events only at ≤ 0.5 fps |
| face-shape signature (driver change / profile warm start) | AUC 0.976 on 28 LBW drivers |
| Python ↔ C engine parity | identical events at identical frames (`tests/test_c_core_parity.py`) |

## Conventions

Camera `+x` image right, `+y` down, `+z` away from the camera; stored gaze `s = diag(1, 1, −1) p`;
yaw `atan2(x, z)` (+ image right), pitch `atan2(−y, hypot)` (+ up).  Zones are driver-relative
degrees from the calibrated road centre with **yaw positive toward the passenger** (the spec's
convention); `vehicle.driver_side` (LHD / RHD) and `vehicle.camera_mirrored` map the camera read
into it.  Every threshold is in `dms/config.py` and can be overridden from JSON on the PC and from
`config.json` on the dashcam (edited over USB: `tools/dms_device.py set <key> <value>`);
`tools/gen_config_header.py` keeps the C engine in step.
