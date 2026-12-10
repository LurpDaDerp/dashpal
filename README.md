# DashPal 4.0: driver-monitoring dashcam (two boards)

A driver-facing dashcam that learns where the driver normally looks, warns when the gaze or head stays off the road too long, and raises critical alerts when the eyes close. DashPal 4.0 splits the work between two boards:

- **Grove Vision AI V2** (Himax HX6538, called WE2): the camera, the MediaPipe Face Landmarker graph (face detector, 478-point landmark model, ROI tracking, face geometry), the gaze model on the Ethos-U55 NPU, and every per-frame measurement. It sends one FRAME per camera frame to the XIAO.
- **Seeed XIAO ESP32-S3**: the driver-monitoring engine (calibration, attentive zone, distraction timers, drowsiness, alerts), the Bluetooth link to the RoadWise phone app (events, status, pairing and the aiming picture; every alert sounds on the buzzer, none goes to the phone), the buzzer, the LED, the button, settings and trip logs.

The device has not been assembled yet: nothing in this repository has run on the hardware. Every board time or size in the docs is an estimate until it is measured on the device.

The product spec is [`PROD_SPEC.md`](PROD_SPEC.md). The single source of truth for the design is [`docs/rewrite/ARCHITECTURE.md`](docs/rewrite/ARCHITECTURE.md). Each build track's report is in `docs/rewrite/tracks/`.

## Layout

| path | what |
|---|---|
| `firmware/we2/` | the vision board: `app/dashpal_vision/` (the scenario app), `mpgraph/` (pure-C MediaPipe graph and measurements, host-buildable), `models/` (the Vela-compiled models and their manifest), `tools/build.sh`; the Himax SDK is fetched into `third_party/` |
| `firmware/xiao_esp32s3_sense/` | the XIAO ESP-IDF app ([README](firmware/xiao_esp32s3_sense/README.md)); `firmware/release/` receives its flashable image from `tools/release_firmware.py`; `firmware/webflash/` the browser flasher |
| `firmware/components/dms_engine/` | the engine in C for the XIAO (the twin of `dms/`) |
| `firmware/components/dms_core/` | what 4.0 keeps of the 3.x C core: the frozen aim score and the 3.x settings struct |
| `firmware/common/dp_link/` | the WE2-XIAO link codec (C99, both boards and the host tests) |
| `firmware/host/` | host builds of the XIAO code for the tests: the Bluetooth simulator (`build_ble.sh`, used by RoadWise's end-to-end suite), the XIAO app simulation (`xiao_sim/`) |
| `dms/` | the Python reference engine ([`docs/ENGINE.md`](docs/ENGINE.md)) and the Python link codec (`dp_link.py`); `dms/legacy/` the 3.x definitions the firmware still has to match |
| `models/` | the stock MediaPipe models the model tools and the graph tests start from |
| `tools/` | `models/` (conversion, quantisation, Vela, fidelity), `we2/` (vision-board tools), `mpgraph/`, the engine replays (`engine_replay.py`, `engine_streams.py`, `engine_c_parity.py`, `xiao_sim_replay.py`), `gen_dms_engine_config.py`, `dms_device.py` (the XIAO over USB), `bringup_log.py` (captures and summarises both boards' console logs at bring-up), `release_firmware.py` |
| `tests/` | host tests (pytest and host C builds) |
| `docs/` | `rewrite/` (architecture, research notes, track reports), `ENGINE.md`, `LINK_PROTOCOL.md`, `BLE_PROTOCOL.md` (the RoadWise link), `AIM_LIMITS.md` (the aim score), `BRINGUP.md` (the hardware bring-up and audit plan), `HARDWARE_VALIDATION.md` (board-and-phone checks) |

## Where it lives: WSL ext4, two Python environments

The repository is on the WSL Ubuntu ext4 filesystem: `/home/lurpd/dev/dashpal` (`\\wsl$\Ubuntu\home\lurpd\dev\dashpal` from Windows). Editing, the tests and both firmware builds run in WSL. WSL cannot see the boards' USB ports, so flashing and the USB console run on Windows, reading the repository through `\\wsl$`.

**WSL**: `.venv` for the tests, the engine and the replays; `.venv-models` for the model tools.

```
cd ~/dev/dashpal
.venv/bin/python -m pytest -q tests                      # the whole host suite (about 8-17 min)
firmware/we2/tools/build.sh --no-image                   # vision board, a16w8 landmark model (the shipped variant)
DPV_LMK_VARIANT=qat8 DPV_ALLOW_FAILED_LMK=1 firmware/we2/tools/build.sh --no-image   # the qat8 memory plan (build check only)
. ~/esp/esp-idf/export.sh && cd firmware/xiao_esp32s3_sense && idf.py -B build set-target esp32s3 build
```

The vision board's flash image (`firmware/we2/build/output.img`) is made by the Himax SDK's image tool, a manual step (`firmware/we2/README.md`, "Flash image"); build the a16w8 variant last, because the image is made from `firmware/we2/build/dashpal_vision.elf`. The vision board is flashed over its own USB-C with `firmware/we2/tools/flash.sh` (image and models); the XIAO with `tools/release_firmware.py` and then `flash.sh` / `flash.bat` below. The order of the first power-up and every check on the assembled device is in [`docs/BRINGUP.md`](docs/BRINGUP.md).

The WSL `.venv` also reads mediapipe / torch / opencv from another environment through `.venv/lib/python3.12/site-packages/research_test_dependencies.pth`.

**Windows** (a venv outside the repository, for the XIAO on USB):

```
py -3.13 -m venv %USERPROFILE%\.venvs\dashpal-win                                       (once)
%USERPROFILE%\.venvs\dashpal-win\Scripts\python -m pip install pyserial esptool         (once)
%USERPROFILE%\.venvs\dashpal-win\Scripts\activate
set REPO=\\wsl$\Ubuntu\home\lurpd\dev\dashpal
python %REPO%\tools\dms_device.py ports          # the XIAO's port
python %REPO%\tools\dms_device.py monitor        # boot log replay, then the live lines
%REPO%\firmware\xiao_esp32s3_sense\flash.bat COM3   # flash firmware/release/ (after tools/release_firmware.py); erases NVS: phones pair again
```

If reading through `\\wsl$` fails, copy the `.bin` to a Windows folder first and flash that copy.

## Conventions

Camera `+x` image right, `+y` down, `+z` away from the camera. Engine thresholds are in `dms/config_default.json` (units in the key names, a source for every value); `tools/gen_dms_engine_config.py` generates the C engine's configuration from it, and the tests check that the two engines agree frame by frame.
