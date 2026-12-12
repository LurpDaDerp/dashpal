# xiao_sim: the XIAO app on the host

`xiao_sim` runs the DashPal 4.0 XIAO application on a PC: `main/main.cpp` as it is (boot, engine task, sound order, STATUS, events, button, console commands, trip log), the engine wrapper (`main/app_engine.c`, `main/app_engine_dms.c`) with `firmware/components/dms_engine/`, the vision-board link core (`main/we2_link.c`, `main/link_clock.c`), the sound selection (`main/alert_sounds.c`), the settings (`main/app_settings.c`), the trip-log writer (`main/trip_log.c`) and the Bluetooth link cores (`ble_link.c`, `ble_auth.c`, `ble_proto.c`, `ble_view.c` over mbedTLS). Nothing in it has run on the device: the device is not assembled.

What it replaces: NimBLE (by `firmware/host/ble_sim.c` and its line protocol, `docs/BLE_PROTOCOL.md` section 9), the UART and the link task (the vision board's bytes come as `WE2` lines), FreeRTOS (the engine task runs on a host thread in lockstep with one simulation clock), the buzzer, LED and button (`BZ`, `BZ1`, `LED` lines and `BTN` input), flash storage (in memory), NVS (in memory) and the console (`CMD` input).

## Build

`firmware/host/xiao_sim/build.sh` (needs the mbedTLS tree of ESP-IDF, as `firmware/host/build_ble.sh`, which it runs first). It writes two programs to `firmware/host/build/`:

- `xiao_sim`: the engine in its parity arithmetic (`DMS_ENGINE_NP_ROUNDING=1`); its events match `dms` exactly.
- `xiao_sim_fast`: the engine in the device arithmetic of the ESP-IDF build (`DMS_ENGINE_FAST_GEOMETRY=1`).

## Running

`xiao_sim [--boot-id HEX] [--seed HEX] [--phone 16HEX:64HEX ...] [--trace]`. Options come in pairs as in `ble_sim`; put `--trace` last. Every `ble_sim` line works as there. Changed and added lines:

| Line | What it does |
|---|---|
| `T <ms>`, `TU <us>` | Moves the simulation clock (XIAO uptime) in 20 ms steps. Each step ticks the vision-board link and the Bluetooth link, runs the engine task when its wait is over, and sends what the Bluetooth link queued. |
| `WE2 <t_us> <hex>` | Moves the clock to `t_us`, then the vision board's bytes arrive (one dp_link packet, then a quiet line); the link task finishes its loop, then the engine task runs. |
| `CMD reset\|calib\|tag\|stats\|mute\|unmute\|sleep\|status` | A console command (served by the engine task at its next loop). |
| `BTN pair\|hold\|off\|wipe\|single\|test` | A button gesture as `button_seq` reports it: a double press, the 3-s mark, the release after it, the 10-s mark, a single press, five presses (test mode). |
| `LINKQ` | The vision-board link state (`LINKQ hello .. stall .. frames .. resets .. offset ..`). |
| `TRIPLOG` | `events.jsonl` as `JL` lines and `summary.json` as `JS` lines, then `TRIPLOG end`. |
| `SIMQ` | The clock (`SIM <us>`). |

Output added to `ble_sim`'s: `ENG ...` with `--trace` (one line per engine call: kind `f` frame, `k` tick, `r` recalibrate, `g` tag; frame id; engine time; clock; the context speed, phone live, paused, hello; then STATUS state, camera_ok, sound, chime, critical level, eyes_closed, aim state, calibrated and the events), `BZ <sound_t>` (the buzzer's continuous request before the Bluetooth gate; `ble_sim`'s `PLAY cont <code> 0` lines say what is audible after it, the level always 0: the link is told the alert sound code alone), `BZ1 <sound_t>` (a one-shot), `BZGATE`, `LED <mode>`, `W2X ctl <op> seq <n>` (a CONTROL to the vision board), `W2RESET`, `NVS <key> <value>`, and the JSON lines `main.cpp` prints for console commands. Logs go to stderr.

## Tests

`tests/test_xiao_sim.py` (with `tests/xiao_sim_harness.py`) builds both programs, turns recorded drives (the T4 replay streams, `build_engine/streams/lbw_tune.npz`) and a synthetic drive into dp_link streams, drives them with the Python phone of `tests/dp_phone.py`, and checks that the phone receives the EVENT and STATUS frames that `dms` gives for the same engine calls and no ALERT frame, and that the buzzer plays the alerts `dms` gives (`PLAY cont` codes, engine chimes as `BZ1 1`). `tools/xiao_sim_replay.py` does the same for all 47 LBW tune drives.

`tests/xiao_sim_harness.py` `input_mismatches` also checks the engine's inputs against the stream and the phone, not against the trace: each FRAME's engine time (capture time plus the clock offset and the smallest link delay), the speed and phone_live from the phone's STATEs, hello and paused.

`engine_carry_test.c` is a separate small program: `main/app_engine.c` linked against a stand-in bridge, checking that events past the 16 of one `dms_output_t` are carried to the next output. `tests/test_fw_engine_glue.py` builds it into `firmware/host/build/engine_carry_test` and runs it.
