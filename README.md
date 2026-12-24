# DashPal

DashPal is a driver-facing dashcam. It warns when the driver looks away from the road for too long using a custom angle-agnostic gaze estimation model, and when the driver displays drowsy behaviors. All processing runs on the device, which has two boards:

- **Vision board** (Seeed Grove Vision AI V2, called _WE2_ in the code): runs the camera, the face models, and the gaze model. It sends one set of measurements per camera frame to the control board.
- **Control board** (Seeed XIAO ESP32-S3): runs the driver-monitoring engine, the Bluetooth link to the RoadWise phone app, the buzzer, the LED, the button, the settings, and the trip logs.

## Repository layout

| Path | Contents |
|---|---|
| `dms/` | The driver-monitoring engine in Python. This is the reference that the C engine must match. |
| `firmware/we2/` | The vision board app, its models, and its build and flash scripts ([README](firmware/we2/README.md)) |
| `firmware/xiao_esp32s3_sense/` | The control board app ([README](firmware/xiao_esp32s3_sense/README.md)) |
| `firmware/components/dms_engine/` | The driver-monitoring engine in C |
| `firmware/components/dms_core/` | The aim score and the settings structure ([README](firmware/components/dms_core/README.md)) |
| `firmware/common/dp_link/` | The codec for the serial link between the two boards |
| `firmware/host/` | PC builds of the firmware code, including the Bluetooth simulator and the control board simulation |
| `firmware/webflash/` | The browser page that flashes the control board |
| `firmware/release/` | The flashable control board image that `tools/release_firmware.py` writes |
| `models/` | The original MediaPipe models |
| `build_models/` | The gaze weights, the 192-pixel face mesh, and the eye model that the production vision board image uses. The rest of this folder is local build output that Git ignores. |
| `tools/` | Scripts to convert and evaluate models, replay recordings through the engine, build the production vision board image, flash and talk to the boards over USB (`tools/hw/`), draw gaze on video clips (`tools/demo/`), and package releases |
| `tests/` | Tests that run on a PC |
| `artifacts/` | Saved evaluation results |
| `docs/` | Protocol, engine, threshold, sound, aim score, and hardware check references. `docs/rewrite/` holds dated design notes and build reports. |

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

[Build the control board app](#build-the-firmware) once too, because some tests read the `sdkconfig` file that the build generates. Then run the tests:

```
.venv/bin/python -m pytest -q tests
```

Most tests that need files outside the repository are skipped. The two `RecordedDrives` tests in `tests/test_xiao_sim.py` report an error instead, because they need recorded drives that the repository doesn't include.

## Build the firmware

From the repository root, fetch the vision board SDK and build the production vision board image:

```
firmware/we2/tools/fetch_sdk.sh
touch firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/.dashpal
mkdir -p build_orch
tools/we2/build_f4_candidate.sh --e1 V9_R192 build_models/gaze/rt3/W_ridge_v9r192.npz all bins_gate
```

The `touch` command adds a marker file to the SDK folder. The build script stops without an error message if the SDK folder has no local changes.

To check only that the vision board app compiles, run `firmware/we2/tools/build.sh --no-image` instead. That build uses the 256-pixel face mesh and the gaze graphs in `firmware/we2/models/`, not the production models.

Build the control board app:

```
. ~/esp/esp-idf/export.sh
cd firmware/xiao_esp32s3_sense
idf.py -B build set-target esp32s3 build
```

To flash the control board, see its [README](firmware/xiao_esp32s3_sense/README.md#build-release-and-flash). To flash the vision board, see its [README](firmware/we2/README.md).

## Conventions

- Camera axes: `+x` points right in the image, `+y` points down, and `+z` points away from the camera.
- The engine thresholds are in `dms/config_default.json`. Each key name includes its unit.
- After you change a threshold, run `tools/gen_dms_engine_config.py` to regenerate the C engine's configuration.
