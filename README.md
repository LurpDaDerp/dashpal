# DashPal

DashPal is a driver-facing dashcam. It warns when the driver looks away from the road for too long using a custom angle-agnostic gaze estimation model, and when the driver displays drowsy behaviors. All processing runs on the device, which has two boards:

- **Vision board** (Seeed Grove Vision AI V2, called _WE2_ in the code): runs the camera, the face models, and the gaze model. It sends one set of measurements per camera frame to the control board.
- **Control board** (Seeed XIAO ESP32-S3): runs the driver-monitoring engine, the Bluetooth link to the RoadWise phone app, the buzzer, the LED, the button, the settings, and the trip logs.

## Repository layout

| Path | Contents |
|---|---|
| `dms/` | The driver-monitoring engine in Python. This is the reference that the C engine must match. |
| `firmware/we2/` | The vision board app, its models, and its build and flash scripts |
| `firmware/xiao_esp32s3_sense/` | The control board app ([README](firmware/xiao_esp32s3_sense/README.md)) |
| `firmware/components/dms_engine/` | The driver-monitoring engine in C |
| `firmware/components/dms_core/` | The aim score and the settings structure ([README](firmware/components/dms_core/README.md)) |
| `firmware/common/dp_link/` | The codec for the serial link between the two boards |
| `firmware/host/` | PC builds of the firmware code, including the Bluetooth simulator and the control board simulation |
| `firmware/webflash/` | The browser page that flashes the control board |
| `firmware/release/` | The flashable control board image that `tools/release_firmware.py` writes |
| `models/` | The original MediaPipe models |
| `tools/` | Scripts to convert models, replay recordings through the engine, talk to the control board over USB, and package releases |
| `tests/` | Tests that run on a PC |
| `artifacts/` | Saved evaluation results |
| `docs/` | Protocol, engine, aim score, and hardware check references |

## Set up the environments

Build and test in WSL or Linux. WSL can't see the boards' USB ports, so flash the boards and use the USB console from Windows.

| Environment | Use |
|---|---|
| `.venv` (WSL) | Tests, the engine, and the replays |
| `.venv-models` (WSL) | Model conversion tools |
| A Windows virtual environment | `tools/dms_device.py` and flashing. It needs `pyserial` and `esptool`. |

To create the Windows environment, run the following commands:

```
py -m venv %USERPROFILE%\.venvs\dashpal-win
%USERPROFILE%\.venvs\dashpal-win\Scripts\python -m pip install pyserial esptool
```

## Run the tests

From the repository root, fetch the vision board SDK and generate the vision board headers. You need to do this only once per clone:

```
firmware/we2/tools/fetch_sdk.sh
.venv/bin/python tools/we2/gen_models_info.py
```

Then run the tests:

```
.venv/bin/python -m pytest -q tests
```

## Build the firmware

From the repository root, build the vision board app:

```
firmware/we2/tools/build.sh --no-image
```

Build the control board app:

```
. ~/esp/esp-idf/export.sh
cd firmware/xiao_esp32s3_sense
idf.py -B build set-target esp32s3 build
```

To flash the control board, see its [README](firmware/xiao_esp32s3_sense/README.md#build-release-and-flash). To make the vision board's image and flash it, see `firmware/we2/README.md`.

## Conventions

- Camera axes: `+x` points right in the image, `+y` points down, and `+z` points away from the camera.
- The engine thresholds are in `dms/config_default.json`. Each key name includes its unit.
- After you change a threshold, run `tools/gen_dms_engine_config.py` to regenerate the C engine's configuration.
