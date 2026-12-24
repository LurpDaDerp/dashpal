# Control board app on a PC (xiao_sim)

This folder builds the control board app as a PC program. It runs the app's own `main.cpp`, engine wrapper, vision board link, sound selection, settings, trip log, and Bluetooth link, so you can test them together without a board.

| Path | Contents |
|---|---|
| `build.sh` | The build script |
| `xiao_sim_app.c`, `xiao_sim.h` | Stand-ins for the link task, the engine task's scheduling, the buzzer, the LED, the button, the console, and storage |
| `xiao_sim_ble.c` | The Bluetooth side, the clock, and the input lines |
| `shim/` | PC versions of the ESP-IDF and FreeRTOS headers that the app includes |
| `engine_carry_test.c` | A separate test of `main/app_engine.c`: events that don't fit in one output go out with the next one |

The simulation replaces these parts of the board:

| Part | Replacement |
|---|---|
| NimBLE | `firmware/host/ble_sim.c` and its line protocol ([`docs/BLE_PROTOCOL.md`](../../../docs/BLE_PROTOCOL.md) section 9) |
| UART and link task | `WE2` input lines with the vision board's bytes |
| FreeRTOS | One simulation clock. The engine task runs on its own thread, in lockstep with the clock. |
| Buzzer, LED, and button | Output lines and `BTN` input lines |
| Flash storage and NVS | Memory |
| USB console | `CMD` input lines |

## Build the simulation

You need the mbedTLS source in the ESP-IDF tree (`$IDF_PATH`, or `~/esp/esp-idf`). From the repository root, run the following command:

```
firmware/host/xiao_sim/build.sh
```

The script runs `firmware/host/build_ble.sh` first, and prints `BUILT` when it built something. To rebuild everything, add `--force`. It writes two programs to `firmware/host/build/`:

| Program | Engine arithmetic |
|---|---|
| `xiao_sim` | The parity build (`DMS_ENGINE_NP_ROUNDING=1`). Its events match the Python engine in `dms/` exactly. |
| `xiao_sim_fast` | The board's arithmetic (`DMS_ENGINE_FAST_GEOMETRY=1`) |

## Run the simulation

```
firmware/host/build/xiao_sim [--boot-id HEX] [--mac 12HEX] [--seed HEX] [--phone 16HEX:64HEX ...] [--trace]
```

The options are the same as for `ble_sim`, plus `--trace`. Put `--trace` last. The program reads one command per line from standard input. Every `ble_sim` line works. These lines are different or new:

| Line | What it does |
|---|---|
| `T <ms>`, `TU <us>` | Moves the clock (control board uptime) in 20 ms steps. Each step runs the vision board link, the Bluetooth link, and the engine task when its wait is over. |
| `WE2 <t_us> <hex>` | Moves the clock to `t_us`, then delivers one packet from the vision board |
| `CMD reset\|calib\|tag\|stats\|mute\|unmute\|sleep [seconds]\|status\|test\|blepair` | Runs a console command. `blepair` is the console's `ble pair`. |
| `BTN single\|pair\|test\|hold\|off\|wipe` | Sends a button gesture: one press, a double press, five presses, the 3 s mark, the release after it, or the 10 s mark |
| `LINKQ` | Prints the state of the vision board link |
| `TRIPLOG` | Prints `events.jsonl` as `JL` lines and `summary.json` as `JS` lines, then `TRIPLOG end` |
| `SIMQ` | Prints the clock as `SIM <us>` |

The program prints these lines in addition to the output of `ble_sim`. Logs go to standard error.

| Line | Meaning |
|---|---|
| `BZ <sound>` | The continuous sound that the app requests |
| `BZ1 <sound>` | A sound that plays once |
| `SND ...` | The sound log, as the board prints it |
| `LED <mode>`, `LEDBTN <mode>` | The LED pattern, and the pattern that the button sets |
| `W2X ctl <op> seq <n>` | A CONTROL packet to the vision board |
| `W2RESET <reason>` | A reset pulse to the vision board |
| `NVS <key> <value>` | The first time that the app stores a key |
| `ENG <kind> ...` | One engine call with its inputs and outputs, with `--trace` only. The kind is `f` for a frame, `k` for a tick, `r` for a recalibration, or `g` for a tag. |

## Test the app

From the repository root, run the simulation's tests:

```
.venv/bin/python -m pytest -q tests/test_xiao_sim.py tests/test_xiao_sim_audit.py tests/test_xiao_sim_track.py
```

| Test file in `tests/` | What it checks |
|---|---|
| `test_xiao_sim.py` | A simulated phone gets the events and STATUS frames that `dms/` gives for the same engine calls, and the buzzer plays the same alerts |
| `test_xiao_sim_audit.py` | Camera errors, the engine's time base, and changes of the camera orientation |
| `test_xiao_sim_track.py` | The tracking gate, test mode, and where alerts play |

`tests/xiao_sim_harness.py` builds the programs, creates the drives, and compares the results. It also checks the engine's inputs against the stream and the phone. The tests need the `cryptography` package and the mbedTLS source. Without the package, they're skipped. Without mbedTLS, the build fails, and so do the tests.

The `RecordedDrives` tests in `test_xiao_sim.py` and `tools/xiao_sim_replay.py`, which replays every recorded drive, read `build_engine/streams/lbw_tune.npz`. That file isn't in the repository, and without it they fail. The other tests use synthetic drives.
