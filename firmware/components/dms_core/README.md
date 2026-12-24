# dms_core

This component holds the C code that scores how well the camera is aimed, and the data structures that the control board firmware shares. The driver-monitoring engine is a separate component, [`firmware/components/dms_engine/`](../dms_engine/README.md).

| File | Contents | Used by |
|---|---|---|
| `src/dms_aim.c`, `include/dms_aim.h` | The aim score ([`docs/AIM_LIMITS.md`](../../../docs/AIM_LIMITS.md)) | `main/view_relay.c` scores each frame while a phone shows the aiming picture |
| `src/dms_config_gen.c`, `include/dms_config_gen.h` | The settings structure `dms_config_t`, its defaults, and `dms_config_set()`, which sets a value by its dotted key | `main/app_settings.c` reads `config.json` into it. `dms_aim.c` reads the `aim.*` limits from it. |
| `include/dms_core.h` | The output record `dms_output_t`, the event types, and the trip summary type | `main/app_engine_dms.c` fills the record. The sound selection, the Bluetooth events, and the trip log read it. |

The `main/` paths are in `firmware/xiao_esp32s3_sense/`.

The structure holds more settings than the firmware uses. The app reads only `aim.*`, `vehicle.camera_mirrored`, `alerts.shadow_mode`, `alerts.warning_beeps_s`, and `alerts.calib_done_beep` from it. The engine has its own configuration.

`dms_core.h` and `dms_engine.h` both define `dms_config_t` and `dms_event_t`, so don't include both headers in one source file.

## Build the component

The ESP-IDF build of `firmware/xiao_esp32s3_sense/` compiles this component. For the tests, `firmware/host/CMakeLists.txt` builds it as the `dms_core` library and adds `firmware/host/dms_core_sizes.c`.

## Keep the Python versions in step

`dms/legacy/aim.py` and `dms/legacy/config.py` are the Python versions of the score and the settings. `tests/test_aim.py` checks that the C and Python versions agree. Edit both when you change either one, because no script in this repository generates the C files.

The RoadWise app depends on the aim score. `tests/test_fw_frozen.py` pins the SHA-256 values of `dms_aim.c` and `dms_aim.h`, and fails when either file changes. If you change the score on purpose, check it with the app, then update the pinned values.
