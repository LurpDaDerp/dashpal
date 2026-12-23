# dms_core: what firmware 4.0 keeps of the 3.x core

The DashPal 4.0 engine is `firmware/components/dms_engine/` (the C twin of the Python package `dms/`). This component keeps only the parts of the 3.x core that the 4.0 XIAO firmware still links:

| file | what | why it stays |
|---|---|---|
| `src/dms_aim.c`, `include/dms_aim.h` | the setup's aim score (docs/AIM_LIMITS.md) | frozen, byte-identical with firmware 3.6 (ARCHITECTURE section 8, `tests/test_fw_frozen.py`); `main/view_relay.c` scores the vision board's AIM inputs with it for the RoadWise app |
| `src/dms_config_gen.c`, `include/dms_config_gen.h` | the 3.x settings struct `dms_config_t`, its defaults and the dotted-key setter | `main/app_settings.c` still reads config.json into it (its `aim.*` keys and a few `alerts.*` keys act in 4.0; `docs/rewrite/tracks/T8b.md` open issue 3); `dms_aim.c` takes it |
| `include/dms_core.h` | the 3.x output record `dms_output_t`, events and trip summary types | the frozen paths (`alert_sounds.c`, `ble_link_make_event`) and the trip log read it; `main/app_engine_dms.c` fills it from the 4.0 engine |

The generated files are no longer regenerated: their generator and the 3.x Python engine went with the old pipeline. Their Python twins for the tests are `dms/legacy/config.py` and `dms/legacy/aim.py` (`tests/test_aim.py`). The ESP-IDF build compiles both sources; the host build (`firmware/host`, target `dms_core`) adds `firmware/host/dms_core_sizes.c` for the tests.
