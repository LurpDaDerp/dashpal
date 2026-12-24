# Driver-monitoring engine in C (dms_engine)

This component is the C version of the Python engine in `dms/`. The control board runs it on every frame from the vision board. For the rules, thresholds, and outputs, see [`docs/ENGINE.md`](../../../docs/ENGINE.md).

| Path | Contents |
|---|---|
| `include/dms_engine.h` | The API, the input and output structures, and the event, detail, and sound codes |
| `include/dms_engine_config.h`, `src/dms_engine_config.c` | The configuration structure, its defaults, and the buffer sizes, all generated |
| `src/dms_engine.c` | The per-frame sequence, the event queue, and STATUS |
| `src/dms_geom.c`, `src/dms_calib.c`, `src/dms_runtime.c` | Geometry, the calibration of the road center, and tracking of the gaze and head |
| `src/dms_decision.c`, `src/dms_drowsy.c`, `src/dms_alerts.c`, `src/dms_adapter.c` | On-road or off-road decisions, eye closure and drowsiness, alert states and the aim watch, and the output events and sounds |
| `src/dms_internal.h` | The engine state |
| `host/dms_engine_bench.c` | A timing program for a PC |
| `idf_check/` | A small ESP-IDF project that builds the component and times it on a board |

## Use the engine

Each call takes a frame (`dms_frame_t`, with its time in control board uptime seconds) and a context (`dms_ctx_t`: speed, live phone, mute, pause, and link state). It fills one `dms_out_t` with the events, the sounds, and the state.

| Function | When to call it |
|---|---|
| `dms_engine_init(e, &dms_config_default)` | Once. The caller provides `dms_engine_size()` bytes of memory, about 1.5 MB. Returns `DMS_ERR_CONFIG` or `DMS_ERR_CAPACITY` for a configuration that the engine can't hold. |
| `dms_engine_step(e, &frame, &ctx, &out)` | For every frame. Returns 1 when the engine dropped the frame because its time wasn't valid or wasn't later than the last one. |
| `dms_engine_tick(e, t, &ctx, &out)` | At least every 0.5 s while no frame arrives |
| `dms_engine_recalibrate(e, t)` | To learn the road center again |
| `dms_engine_tag_last_alert(e, t, &ev)` | To mark the last alert as wrong |
| `dms_engine_reset(e)` | To clear the state and keep the configuration |
| `dms_engine_probe(e, &p)` | To read the calibration progress and the aim state |
| `dms_engine_no_data(e, t, &ctx, &out)` | In replays only, for a time slot without an observation |

Three counters run from `dms_engine_init()`:

| Function | Counts |
|---|---|
| `dms_engine_overflows(e)` | Entries that a full buffer dropped |
| `dms_engine_events_lost(e)` | Events that didn't fit in an output or a queue |
| `dms_engine_dropped(e)` | Frames that the time rule dropped |

The engine has these limits:

- **Events.** One output holds 24 events (`DMS_CAP_EVENTS`). Recalibration and tag events wait in a queue of 16 until the next step. The Python engine keeps every event, so the two engines differ past these limits.
- **Frame rate.** The buffers are sized for 30 frames per second (`DMS_MAX_FPS`). Faster input drops the oldest entries, which shortens the PERCLOS and VATS windows.

The engine never allocates memory. Its state holds no pointers, so you can copy it with `memcpy()` to save a snapshot.

## Change the configuration

The configuration files are generated from `dms/config_default.json`. After you change the JSON file, run the generator from the repository root:

```
.venv/bin/python tools/gen_dms_engine_config.py
```

To check that the files are up to date, add `--check`. `tests/test_engine4_c_parity.py` checks that the C defaults match the JSON file byte for byte.

In the generated structure, text values become enums, `null` becomes NaN, and `"inf"` becomes infinity.

## Build the component

The ESP-IDF build of `firmware/xiao_esp32s3_sense/` compiles this component. To build it for a PC, run `make` in this folder. It writes these files to `build/`:

| File | Contents |
|---|---|
| `libdms_engine.so` | The engine in plain double precision |
| `libdms_engine_np.so` | The engine with the rounding of numpy, for the parity tests (`DMS_ENGINE_NP_ROUNDING=1`) |
| `libdms_engine_fast.so` | The engine with the float32 loops of the board build (`DMS_ENGINE_FAST_GEOMETRY=1`) |
| `dms_engine_bench` | The timing program |

`make count` builds two more libraries, which count operations for `tools/engine_c_cost.py`. To build a static library with CMake, run `cmake -S . -B build_cmake && cmake --build build_cmake`.

To time the engine on an ESP32-S3 by itself, build and flash the project in `idf_check/`:

```
. ~/esp/esp-idf/export.sh
cd firmware/components/dms_engine/idf_check
idf.py -B build set-target esp32s3 build
```

The program prints the mean and slowest step time, the state size, and the least free stack.

## Precision

| Part | Precision | Reason |
|---|---|---|
| Times, timers, and running sums | Double | Float32 would move the timer edges by whole frames after hours of uptime. |
| Per-frame geometry | Double | It costs little and keeps the results equal to `dms/`. |
| Histogram blur | Float32 | Bins within 1e-4 of the maximum are computed again in double precision, so the peak is the same as in `dms/`. |
| Three once-per-second loops over the stored samples | Float32 on the board, double on a PC | The ESP32-S3 has no double-precision hardware. In double precision, the slowest step would take about 0.4 s (estimate). |

## Parity with the Python engine

The parity build uses the multiply-add order of numpy and a port of CPython's `math.hypot`. With it, the C engine must match `dms/` on every output field of every frame. The board build differs only by rounding. For its limits, see [C engine](../../../docs/ENGINE.md#c-engine) in the engine reference.

`tools/engine_c_parity.py` compares the two engines on recorded streams. It needs the streams in `build_engine/streams/`, which aren't in the repository. `tools/numpy_rounding_probe.py` finds the rounding that numpy uses on your PC.

## Memory and processing time

The state takes 1,513,200 bytes (`sizeof`, the same with the PC and ESP32-S3 compilers). Put it in PSRAM. The largest parts are:

| Part | Size |
|---|---:|
| Five histograms of 120 x 120 bins in double precision | 576 KB |
| Two calibrators, with the samples of the last 600 s | 251 KB |
| Gaze, head, and eye samples of the last 300 s | 241 KB |
| PERCLOS frames of the last 180 s | 135 KB |
| Float32 blur buffers | 115 KB |

The compiled code and constants take about 104 KB of flash with the ESP32-S3 compiler. The component uses no static RAM.

The deepest call chain takes 6,784 bytes of stack, plus the C library calls (`tools/dms_engine_stack.py --xtensa`). Give the engine task at least 12 KB. The control board app gives it 16 KB. `tests/test_engine4_c_stack.py` fails when one function takes more than 8 KB or a chain takes more than 12 KB.

The following times are estimates from `tools/engine_c_cost.py`, not board measurements. The tool counts the operations on a synthetic drive at 15 frames per second and prices them at 240 MHz.

| Build | Mean step | Slowest step | Share of one core |
|---|---:|---:|---:|
| Float32 loops (the board build) | 2.7 ms | 41 ms | 4% |
| Float32 loops, with PSRAM access | 6.6 ms | 110 ms | 10% |
| Double loops | 19 ms | 418 ms | 29% |
| Double loops, with PSRAM access | 23 ms | 487 ms | 35% |

The slowest step is the once-per-second center update with full buffers. The PSRAM rows assume 40 MB/s and that every byte in these loops comes from PSRAM. The control board's data cache is 64 KB, and the loops read hundreds of KB. To see the real step time on the control board, run `dbg frames on` in the console and read `eng_us`.
