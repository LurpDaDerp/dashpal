# Comprehensiveness / deployment-context review

Reviewed 2026-09-13 against the owner's request, on deployment-stack HEAD `f4315ac` plus the
working tree (the C rule engine `firmware/components/dms_core/src/dms_*.c` is IN FLIGHT: another
fork is still porting the review fixes; two of its parity tests fail at the moment of review) and
the demo repo at `7e0d438`.  Test state at review time: 65 tests, 63 pass; the 2 failures are
`test_c_rules_parity.test_sessions` and `test_full_c_pipeline_matches_python_pipeline` (C port
behind the Python after the review fixes; the synthetic-scenario parity tests already pass).
All C sources cross-compile for the ESP32-S3 with `-Wall -Wextra` and no diagnostics.

## 1. Requirement-by-requirement

| # | Owner's clause | Implemented in | Verified by | Missing / partial |
|---|---|---|---|---|
| 1 | One MediaPipe extraction per frame, no mirror averaging | `dms/landmarks.py` (`SinglePassLandmarker`, `num_faces 1`, no flipped pass); demo `driver_monitor_demo/app.py` (LIVE_STREAM / VIDEO); ESP `main/pipeline.cc` (int8 BlazeFace + int8 mesh, one pass) | LBW dense streams: single pass 6.70° vs mirror-averaged 6.45° (`artifacts/lbw_replay_eval.json`, `docs/DESIGN.md` §9); network TTA measured < 0.02° and switched off (`tta` False in `dms/config.py`) | none |
| 2 | Landmarks → trained gaze model | `dms/gaze_inputs.py` + `dms/gaze_model.py` (ONNX from the promoted `s38` checkpoint, sha 79267675…); C twin `gazenet.c` | `tests/test_gaze_inputs.py` (matches the research loader on 200 frames, parity 2.2e-7); `tests/test_c_parity.py` (C vs ONNX 3e-7 f32, 0.02° f16) | none |
| 3 | Calibrate a "looking forward" direction from the gaze over time, very robust, rerun when camera / driver moves and stays moved, drift tested, rolling window | `dms/calibration.py` (`ForwardReference`: decayed long/short 2-D histograms τ 300 / 45 s, stare-proof admission, persistent-shift replacement ≥ 6° for 60 s, STALE + fast re-validation after a face gap, geometry-jump and statistic-jump paths, long-mode jump); C twin `dms_calibration.c` | `tools/lbw_replay_eval.py` on 75 sessions / 28 drivers / 7.5 h: provisional 20–22 s, confirmed 105–109 s (96–98.7 %), reference error 0.51° mean / 0.96° p90, wander 1.0°, 1 re-calibration in 7.5 h; `tools/drift_scenarios.py`: 8° bump followed in 77 s, 15° bump replaced in 108 s, driver change re-validated in 91 s, three 90-s lap stares move the reference ≤ 0.43°, 0.02°/s drift tracked within 2.6° — ALL OK after the review fixes; sweep of τ / concentration / iris gate in `artifacts/lbw_sweep.json` | No persistence of the reference across a reboot (every power cycle re-learns for ~20 s / 105 s). 0.05°/s drift only tracked to 4–7° (informational). Sessions shorter than ~130 s never reach CONFIRMED (by design). |
| 4 | Flag gaze only beyond per-axis thresholds that mean the driver is surely distracted; flag staring off-centre too long | `dms/attention.py`: hard per-axis limits (`hard_left_deg` 60°, `hard_down_deg` −30° = EU ADDW Area 3, `hard_up_deg` 30°) + far zones (LAP, PASSENGER, DRIVER_WINDOW, UP) → `OFF_ROAD_GLANCE` after 0.4 s, audible at 1 s; `LONG_GLANCE` 3 s (Euro NCAP / ADDW), 4 s for mirrors / cluster, `PROLONGED_STARE` 6 s; VATS 10 s / 30 s; provisional-calibration margin 5°; sources in `docs/THRESHOLDS.md` | LBW: long-glance precision 0.85, recall 0.32, false alarms 1.2/h (2 % of audible); `tests/test_attention.py` (zone mapping incl. RHD, gap tolerance, VATS, AttenD, phone pattern, head rules) | Recall is bounded by the model (relative-pitch gain ≈ 0.10 on LBW drivers): pitch-only glances rely on `HEAD_DOWN`. Far-zone rule untested on real data (2 true far glances in LBW). No vehicle-speed input in either deliverable: stationary shoulder checks / red-light phone glances alert (speed gate exists but is fed only by the serial `speed` command / `set_vehicle_speed`). |
| 5 | Quick glances at far-off targets | A1 rule (`far_glance_confirm_s` 0.4 s, `PHONE_PATTERN` = 3 lap / centre-stack glances in 30 s) | synthetic tests only (`test_far_glance_and_phone_pattern`) | needs ≥ 2 frames: at the ESP32's estimated rate (one gaze per 4–5 s) a 0.4–1 s glance is invisible — see gap G2 |
| 6 | Prolonged gaze at off-road targets | A2/A3 rules above | LBW numbers above | as row 4 |
| 7 | Drowsiness from landmarks only, rule-based: eye-closure frequency / duration, yawning frequency | `dms/features.py` (EAR right/left/near-eye, MAR, head angles), `dms/drowsiness.py` (personalised openness, blinks, PROLONGED_CLOSURE 0.5 s, MICROSLEEP 1.5 s, SLEEP 3 s, EYES_CLOSED 6 s, PERCLOS P80 60 s ≥ 0.15 / 0.30, yawns MAR ≥ 0.6 for 1.5 s, FREQUENT_YAWNING 3 / 10 min, head nods, 0–100 score); C twin `dms_drowsiness.c` | `tests/test_drowsiness.py`: synthetic 30 Hz streams (blink rate 10–20/min, drowsy → DROWSY ≤ 90 s, microsleep timings, sunglasses silent, 5-Hz stream no false closures) + all 75 awake LBW sessions: 0 microsleep / sleep / drowsy, 1 yawn, PERCLOS max 0.07 | No drowsy-driver recordings exist to measure sensitivity (only false-alarm rate is measured). Sunglasses / hidden iris: nothing detects "eyes unreadable"; the rules go silent rather than reporting degradation. |
| 8 | Other unsafe behaviours a landmark + gaze DMS can flag (researched online) | `docs/research/dms_standards_and_thresholds.md` (Euro NCAP 2026, EU ADDW / DDAW, NHTSA, PERCLOS, EAR / MAR, AttenD, PRC, vendor alert sets, sourced); implemented: VATS, phone pattern, head turned / head down (eyes-unreadable fallback), gaze concentration (info), no-mirror-check (info), driver not visible, acknowledge abuse guard, speed gate hook | thresholds table in `docs/THRESHOLDS.md` with a source per value | Not implementable from landmarks (stated): smoking, eating, hand-held phone at the ear, seat-belt. Body lean / posture not implemented. Second-face selection = highest detector score (no driver-side restriction). |
| 9 | Edge cases / real deployment scenarios | `docs/DESIGN.md` §10–11, `docs/review_edge_cases.md` (26 scenarios traced, P0/P1 fixed in commit `4c39f1a`) | synthetic probes in the review appendix; regression tests for acknowledge, speed gate, head-rule silence, low-rate closures | P1 items still open: eye-readability signal for sunglasses, presence-score gate for occlusion, driver-side face selection; P2: NVS persistence, blinded-camera detector, adaptive EAR floor |
| 10 | Something flashable onto the XIAO ESP32S3 Sense running the full pipeline | `firmware/xiao_esp32s3_sense/` (ESP-IDF v5.5.5 app: camera → int8 BlazeFace → ROI/crop → int8 mesh → `dms_monitor_process` (gaze net in C + rules) → LED / buzzer / BOOT-button acknowledge / USB-serial JSON), `firmware/release/dms_xiao_esp32s3_sense_merged.bin` (7,837,024 B: bootloader 0x0, table 0x8000, app 0x10000 (522 KB), models 0x210000 (5.67 MB)), `flash.sh` / `flash.bat`, `firmware/webflash/` | `idf.py build` clean; C glue vs numpy reference on 50 LBW frames (crops bit-identical, projection 2.4e-5 px, `tests/test_mcu_glue.py`); host TFLM with the firmware's resolver runs both int8 models bit-identically to LiteRT reference kernels (arenas 2.47 / 2.51 MB); int8 pipeline gaze 6.82° vs 6.65° float on 2,000 LBW frames (`docs/MCU_MODELS.md`) | **No board was attached: nothing ran on hardware** (camera, buzzer, PSRAM headroom, timing). Per-stage times are estimates (detector 0.1–0.2 s, mesh 0.4–0.8 s, float gaze net 3–4 s ⇒ one gaze update every ~4–5 s). The committed rule sources are newer than the release binary (built before the review fixes): the merged image must be rebuilt once the C port passes parity. `esp-tflite-micro` is pinned `"*"` and `dependencies.lock` is git-ignored → builds are not version-pinned. |
| 11 | Rework the demo to mirror the ESP deployment on the webcam with speaker sounds | demo repo `7e0d438`: `driver_monitor_demo/{app,hud,sounds}.py`, vendored `dms/` (sync tool, `VENDORED.md` with commit hash), README / MODEL_CARD rewritten, 11 tests | tests pass from WSL; headless run on a LBW driver clip (calibration provisional at 47 s, no false alerts); self-test replays the ONNX parity fixture | Windows camera path and `winsound` playback not runnable in WSL (stated in the README). No `--speed` flag (speed gate unreachable from the demo). Vendored copy must be re-synced after every deployment-stack change (tool exists; manual step). |

## 2. Cross-cutting checks

* **Same pipeline on PC and ESP32.**  Both: one landmark pass, `tta` off, `DmsConfig()` defaults
  (demo `--config`), thresholds from one file (`dms/config.py` → `dms_config_gen.h`, `--check`
  reports "up to date").  Differences that remain by design: `focal_scale` 0.75 (webcam) vs 0.770
  (OV2640, `app_config.h`); the ESP32 runs MediaPipe's models as int8 (6.82° vs 6.65°) and may
  skip the gaze network on some frames (`APP_GAZE_EVERY_N_FRAMES`, `skip_gaze`).  The guard that
  the C rules equal the Python rules is `tests/test_c_rules_parity.py` — currently failing on the
  LBW sessions until the C port catches up with the review fixes; until it passes, the demo and
  the firmware do NOT provably run the same rule code.
* **Research repositories untouched.**  `git status` is clean in `gaze-direct`, `gaze-pretrain`
  and `face-landmark-normalize`; the research logs, `PAPER_*` documents and `CLAUDE.md` have
  modification times before this work started; the only research-side use is read-only
  (checkpoint, archives, dataset).  The repo-root `methodsoutline.md` / `visuals/` are from the
  owner's earlier session, not this work.
* **Reproducibility chain.**  Checkpoint sha `79267675…` → `models/gaze_direct.meta.json` and
  `gazenet_weights.manifest.json` (same sha) → `gazenet_weights_f16.bin`; task bundle sha
  `64184e22…` → `tflite_manifest.json` → int8 models (`mcu_models_manifest.json` with sha256, op
  lists, quantization parameters, MACs and the validation rows); config → C header generator with
  `--check`.  Gaps: the QAT distillation is seeded but its calibration crops are cached outside git;
  the LBW replay fixture (`tests/data/lbw_single_pass_fixture.npz`) is regenerable through
  `dms/replay.py` (ONNX cache) but the original was made by a scratch script.
* **Documentation for a new user.**  `README.md` (layout, quick start, measured table),
  `docs/DESIGN.md` (spec + measured results + review changes), `docs/THRESHOLDS.md`,
  `docs/MCU_MODELS.md`, `firmware/xiao_esp32s3_sense/README.md` (hardware, Windows driver notes,
  esptool / web / idf.py flashing, serial format, LED codes, memory map, explicit estimate-vs-measured
  statement, troubleshooting), demo `README.md` + `MODEL_CARD.md`.  Missing: the top-level README
  has no one-line "flash it" pointer (only the layout table); no CHANGELOG.
* **Licensing / attribution.**  No LICENSE or NOTICE anywhere in deployment-stack or the demo.
  Vendored third-party material: MediaPipe `face_landmarker.task` and the two derived int8
  models (Google, Apache-2.0 — the model cards require attribution and the licence text),
  TensorFlow Lite Micro and ESP-NN (Apache-2.0, fetched at build time), esp32-camera
  (Apache-2.0), OpenCV / onnxruntime / numpy via pip.  The Look Both Ways dataset is used for
  calibration / validation only (research licence; no images are shipped).  Add a `NOTICE.md`
  stating this and the Apache-2.0 text for the shipped model files.

## 3. Gap list (most important first, smallest concrete action)

| rank | gap | smallest action |
|---|---|---|
| G1 | C rule engine not yet parity-clean after the review fixes; release binary built from the older rules | wait for the C port, run `tests/test_c_rules_parity.py` green, rebuild (`idf.py build`, `tools/release_firmware.py`), commit `firmware/release` (or attach as a release asset) |
| G2 | ESP32 frame rate: the float gaze network (~3–4 s) makes sub-second glance rules and blinks unobservable on the board; drowsiness needs ≥ 3 closed frames at low rates (= 10 s+ of closure at 0.2 fps) | ship with `APP_GAZE_EVERY_N_FRAMES` ≥ 4 so the mesh-only loop runs at ~1–2 fps for closures / head rules, state the resulting rule resolution in the firmware README, and list the int8 / PIE gaze-network port as the next optimisation |
| G3 | Nothing measured on hardware | flash one board, capture 5 min of serial JSON, fill the README's timing table and PSRAM headroom from `stats` |
| G4 | No vehicle-speed source in either deliverable (stationary false alarms) | demo: add `--speed` / a key to set it; firmware: document the serial `speed` command as the CAN/GPS hook and add an accelerometer-based "moving" heuristic as a later item |
| G5 | Eyes-unreadable state (sunglasses, hidden iris) neither detected nor reported | add an `EYES_UNREADABLE` info event from iris-offset variance + far-eye gate saturation over 60 s, switch to head-only rules while active |
| G6 | Third-party licensing not stated | add `NOTICE.md` (Apache-2.0 for MediaPipe models, TFLM, ESP-NN, esp32-camera) to both repos |
| G7 | Build reproducibility of the firmware | pin `espressif/esp-tflite-micro` to the resolved version and commit `dependencies.lock` |
| G8 | Second face / passenger leaning in | restrict detections to the driver-side half of the frame (`APP_CAM_HMIRROR`-aware) or prefer the face nearest the last tracked one |
| G9 | Reference lost at every power cycle | persist the last CONFIRMED reference + face geometry in NVS and reuse it as STALE at boot (the design already has the STALE path) |
| G10 | Drowsiness sensitivity unmeasured (only specificity) | record a few minutes of acted closures / yawns with the demo and add them as a regression clip |
