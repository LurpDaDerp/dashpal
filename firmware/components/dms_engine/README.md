# dms_engine: the DashPal 4.0 driver-monitoring engine in C

This component is the C twin of the Python reference engine `dms/` (design note: `docs/ENGINE.md`). It runs on the XIAO ESP32-S3 as an ESP-IDF component and on the host for tests. Nothing has run on the device: the device is not assembled. Every device figure below is an estimate; every host figure has its command.

## What it does

One FRAME from the vision board (architecture section 6, time already mapped to XIAO uptime seconds) and the XIAO context (phone speed, phone live, mute, pause, link up) go in. One `dms_out_t` comes out: the BLE events in the frozen vocabulary (id, tier, audible, detail and BLE detail code, time, start time, value), the continuous sound, the advisory chime, the critical level, `eyes_closed` for the LIVE bit, the aim state with its severity `aim_level` (0-3) and the frame's face-clipping band `clip_band`, the STATUS state and `camera_ok`, plus the engine's per-frame values (deviations, glance and VATS timers, PERCLOS, centre). It is `dms`'s product path, including the head-pose calibration fallback, and it also accepts `dms.config.reference_mode()`.

## API (`include/dms_engine.h`)

- `dms_engine_init(e, &dms_config_default)`: the caller provides the state, `dms_engine_size()` bytes (about 1.5 MB; on the XIAO allocate it once at boot in PSRAM). Returns `DMS_ERR_CONFIG` or `DMS_ERR_CAPACITY` for a configuration it cannot hold.
- `dms_engine_step(e, &frame, &ctx, &out)`: every FRAME. Returns 1 when the time rule dropped the frame.
- `dms_engine_tick(e, t, &ctx, &out)`: at least every 0.5 s when no FRAME arrived (camera stall after 1 s, pause).
- `dms_engine_recalibrate(e, t)`, `dms_engine_tag_last_alert(e, t, &ev)`, `dms_engine_no_data(...)` (replay only), `dms_engine_probe(...)`.
- Diagnostics since init: `dms_engine_overflows(e)`, `dms_engine_events_lost(e)`, `dms_engine_dropped(e)`. The glue should log the first two; both are 0 in every test.
- Recalibration and tag events wait in a queue until the next step. The queue holds 16 (the glue makes at most a few such calls per frame). Events beyond it, beyond `DMS_CAP_EVENTS` in one output, or beyond an internal per-step list are counted in the output's `events_lost` and in `dms_engine_events_lost()`. `dms` keeps them all, so past 16 queued calls the two engines differ.
- Frame rate: the rings are sized for 30 frames per second (`DMS_MAX_FPS`). Faster input drops the oldest ring entries, so the 180 s PERCLOS window and the VATS window span less and the output no longer matches `dms`. `dms_engine_overflows()` counts each dropped entry. The vision board sends about 15 frames per second.

The engine never allocates memory. Every buffer is a fixed array inside the state, sized by the generator from the configuration numbers and a bound of 30 frames per second (`DMS_CAP_*`). The state holds no pointers, so `memcpy` makes a full snapshot (the replays branch clips this way).

## Configuration

`include/dms_engine_config.h` and `src/dms_engine_config.c` are generated from `dms/config_default.json` by `tools/gen_dms_engine_config.py` (one struct per section, fields named as the JSON keys; texts become enums, `null` becomes NaN, `"inf"` becomes infinity). Run it after every change to the JSON; `--check` fails when the files are out of date, and `tests/test_engine4_c_parity.py` checks that the C default is byte for byte what the Python encoder builds from the JSON.

## Precision

- Double: times and every timer and running sum. Uptimes reach 1e5 s while the timer edges are tested with 1e-9 s tolerances, and the PERCLOS sums add and subtract for hours; float32 would move timer edges by whole frames.
- Double: the per-frame geometry (deviations, angles, the calibrator's histogram binning). It costs little per frame and keeps the host build equal to `dms`.
- Float32 with an exact re-check: the histogram blur (two 120 x 120 histograms a second). Bins within 1e-4 of the float maximum are re-evaluated in double in numpy's order, so the chosen peak is the reference's.
- Float32 on the device (`DMS_ENGINE_FAST_GEOMETRY=1`, set by the ESP-IDF `CMakeLists.txt`): the three once-a-second loops over the stored samples (spherical median of the head directions; weight and projection of each sample in the centre refinement). In double they would cost about 0.4 s per update on the ESP32-S3, which has no double-precision hardware (estimate below).

## Building

- Host: `make` in this folder builds `build/libdms_engine.so` (device arithmetic), `build/libdms_engine_np.so` (numpy's product order, the parity build), `build/libdms_engine_fast.so` (float32 centre loops) and `build/dms_engine_bench`; `make count` builds the operation-counting libraries. Plain CMake: `cmake -S . -B build_cmake && cmake --build build_cmake`.
- ESP32-S3: `idf_check/` is a minimal ESP-IDF project that builds the component and a timing probe: `. ~/esp/esp-idf/export.sh && cd idf_check && idf.py -B build set-target esp32s3 build`. Measured: builds without warnings (also with `-Wstack-usage=8192`); the component takes 66.7 KB of flash code and 1.7 KB of read-only data, and no static RAM (`idf.py -B build size-components`).

## Parity with dms (host)

`DMS_ENGINE_NP_ROUNDING=1` makes the 3-element products use the fused multiply-add order of numpy's OpenBLAS kernels on the parity host (found by `tools/numpy_rounding_probe.py`), and the calibrator uses a port of CPython's `math.hypot`. With it, the C engine matches `dms` on every output field of every frame (`tools/engine_c_parity.py`, results in `build_engine/replay/c_parity_<variant>.json`; numbers in `docs/rewrite/tracks/T7.md`). The device builds differ from `dms` only through rounding; T7.md lists the measured differences.

## CPU and memory on the ESP32-S3 (estimates)

`tools/engine_c_cost.py` counts the iterations of every buffer-sized loop on two synthetic drives and prices them with assumed cycle costs (software double add or multiply 60 cycles, divide 200, square root 400, a double transcendental 3000; float op 2, float transcendental 250; the histogram blur 4 cycles per tap, as multiply and add are not fused; 96,000 cycles for the rest of a step, including 20 double transcendentals, the measured host average of 19.4). With the float32 centre loops: about 2.7 ms per step on average, 4 % of one 240 MHz core at 15 frames per second, and about 41 ms for the worst step (the once-a-second centre update with full buffers). With double centre loops: about 19 ms per step on average and about 0.42 s for the worst step. These figures leave out memory. The state is in PSRAM behind a 32 KB data cache, and the once-a-second loops stream hundreds of KB; the tool's second table adds the bytes each loop touches at an assumed 40 MB/s effective PSRAM bandwidth: about 69 ms more in the worst step (about 110 ms in all) and about 10 % of one core on average. The board must confirm both. The worst step lands once a second; the glue may run the engine in its own task so the link receiver keeps up.

Memory (measured with `sizeof` on the host; the ESP32-S3 layout is the same, checked with the ESP32-S3 compiler): 1,496,392 bytes of state, of which 576 KB are five 120 x 120 double histogram slots (gaze calibrator long, short and fresh memory; head calibrator; scratch), 115 KB float blur buffers, about 125 KB per calibrator for its 600 s of samples, 240 KB of 300 s runtime sample rings, 130 KB of PERCLOS frame ring (180 s at 30 frames per second) and sort scratch. All of it belongs in PSRAM. The large work arrays live in the state, not on the stack.

Stack (measured from the compiler's call graph, `tools/dms_engine_stack.py --xtensa`, xtensa-esp32s3-elf-gcc with the ESP-IDF flags): the deepest chain is 6,448 bytes, from `dms_engine_step` through the frame logic (1,872), the runtime (400) and the face-lost slope fit (3,440). Init, reset and recalibration need under 200 bytes. C library calls (libm, qsort, memset) come on top. Give the engine task at least 12 KB of stack (16 KB leaves room for logging). Both builds pass `-Wstack-usage=8192`, and `tests/test_engine4_c_stack.py` fails if a frame passes 8 KB or a chain passes 12 KB. `idf_check` prints the least free stack of its 16 KB task once it runs on the board.
