# dms_core

This component holds the C code that scores how well the camera is aimed, and the data structures that the control board firmware shares. The driver-monitoring engine is a separate component, `firmware/components/dms_engine/`.

| File | Contents | Used by |
|---|---|---|
| `src/dms_aim.c`, `include/dms_aim.h` | The aim score ([`docs/AIM_LIMITS.md`](../../../docs/AIM_LIMITS.md)) | `main/view_relay.c` scores each frame while a phone shows the aiming picture |
| `src/dms_config_gen.c`, `include/dms_config_gen.h` | The settings structure `dms_config_t`, its defaults, and `dms_config_set()`, which sets a value by its dotted key | `main/app_settings.c` reads `config.json` into it. `dms_aim.c` reads the `aim.*` limits from it. |
| `include/dms_core.h` | The output record `dms_output_t`, the event types, and the trip summary type | `main/app_engine_dms.c` fills the record. The sound selection, the Bluetooth events, and the trip log read it. |

The `main/` paths are in `firmware/xiao_esp32s3_sense/`.

## Build the component

The ESP-IDF build of `firmware/xiao_esp32s3_sense/` compiles this component. For the tests, `firmware/host/CMakeLists.txt` builds it as the `dms_core` library.

## Keep the Python versions in step

`dms/legacy/aim.py` and `dms/legacy/config.py` are the Python versions of the score and the settings. `tests/test_aim.py` checks that the C and Python versions agree. Edit both when you change either one, because no script generates the C files.
