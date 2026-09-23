# Driver monitoring deployment stack

The real-world deployment of the promoted landmark-gaze pipeline: one MediaPipe Face
Landmarker pass per frame → the promoted gaze-direct network (`s38v18tw_474`, 867,069
parameters) → a label-free forward-gaze calibration → distraction and drowsiness rules →
alerts.  It runs on a PC (the Windows demo at `C:\Users\lurpd\Documents\dev\gaze-demo`, which
vendors this package) and on a Seeed XIAO ESP32S3 Sense (`firmware/`).  This repository is
separate from the research project: nothing here changes the research pipeline, its logs or
its papers.

```
frame ─► MediaPipe Face Landmarker (single pass) ─► 478 landmarks
      ─► weak3d cloud + camera context + validity + subject statistic ─► gaze network
      ─► camera-frame gaze + head rotation
      ─► forward-gaze calibration (rolling decayed 2-D histograms, stare-proof admission)
      ─► attention rules (far-off glances, long glances, VATS, AttenD buffer, head pose)
      ─► drowsiness rules (blinks, PERCLOS, microsleep / sleep, yawns, head nods)
      ─► alert arbiter (priority, cooldown, acknowledgement, speed gate) ─► sound / LED / buzzer / JSON
```

## Layout

| path | what |
|---|---|
| `dms/` | the Python reference implementation (config, front end, calibration, attention, drowsiness, monitor, replay) |
| `models/` | the ONNX bundle exported from the promoted checkpoint + `face_landmarker.task` |
| `tools/` | evaluation and generation tools (LBW replay evaluation, drift scenarios, config header, firmware weights, MediaPipe model extraction / quantization, demo sync) |
| `tests/` | unit, parity and replay tests (`python -m unittest discover -s tests`) |
| `firmware/components/dms_core/` | portable C99 twin: gaze network, front end, rule engine (built for the ESP32-S3 and for the host) |
| `firmware/xiao_esp32s3_sense/` | the ESP-IDF application; `firmware/release/` the flashable binaries; `firmware/webflash/` the browser flasher |
| `docs/` | `DESIGN.md` (the specification and measured results), `THRESHOLDS.md` (every value's provenance), `MCU_MODELS.md` (MediaPipe models on the MCU), `research/` (sourced memos) |

## Quick start (PC)

```
# from this directory, any Python >= 3.10 with numpy + onnxruntime (+ mediapipe + opencv for a camera)
python -m unittest discover -s tests                  # unit + parity tests
python tools/lbw_replay_eval.py                       # the Look Both Ways replay table
python tools/drift_scenarios.py                       # camera bump / driver change / stare / drift scenarios
```

The Windows demo (webcam + speaker) lives in the demo repository; `tools/sync_demo.py`
copies `dms/` and `models/` there.

## Measured behaviour (Look Both Ways, 75 sessions, 28 drivers, 7.5 h; the ROI-framed mirror-averaged extraction of gaze-direct log §46)

| quantity | value |
|---|---|
| gaze error as deployed (ROI-framed mesh pair, no network TTA) | **6.42°** (the pre-§46 single task-graph pass with this model: 6.65°; research protocol with mirror TTA: 6.2223°) |
| extraction cost per 800 px frame, one CPU thread | 5.9 ms (the task graph's single pass was 5.3 ms; its mirror pair 12.6 ms); the detector re-seeds 0.4 % of frames |
| calibration: median time to PROVISIONAL / CONFIRMED | 20 s / 105 s (98.7 % of sessions confirmed; the one exception is a 92-s session) |
| forward-reference error vs the oracle forward direction | 0.52° mean, 0.97° p90 |
| reference wander after confirmation | 1.1° mean maximum |
| re-calibrations inside a session | 1 in 7.5 h |
| voiced alerts on these attentive drivers (every labelled LBW frame is gaze on the road scene, so every alert is a false positive; `tools/behavior_eval.py`) | 0.13 per hour — one alert in 7.55 h, a 12-s side look with the head turned 36° at an unknown speed (the rules before the 2026-09-13 behaviour rework: 63.2 per hour; docs/DESIGN.md §12) |
| drowsiness alerts voiced on the same drivers | 0 |
| synthetic behaviour battery (`tools/behavior_eval.py`) | normal driving without an alert 33 / 33 (11 scenarios × 30 / 5 / 1 Hz); unsafe behaviour alerted in time 26 / 26 at 30 / 5 Hz, 10 / 13 at 1 Hz |

Synthetic scenarios (`tools/drift_scenarios.py`): an 8° camera bump is followed within 76 s,
a 15° bump replaced within 108 s, a driver change after a 90-s gap is re-validated from the new
driver's frames, three 90-s lap stares move the reference ≤ 0.45°, a 0.02°/s drift is tracked
within 2.6°.

## Conventions

Camera `+x` image right, `+y` down, `+z` away from the camera; stored gaze
`s = diag(1, 1, −1) p`; yaw `atan2(x, z)` (+ image right), pitch `atan2(−y, hypot)` (+ up).
Zones are written in driver terms (driver's left / up) relative to the calibrated forward
reference; `image_right_is_driver_left` and `driver_side` (LHD / RHD) map them to the camera.
