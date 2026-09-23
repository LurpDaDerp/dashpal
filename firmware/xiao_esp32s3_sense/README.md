# Driver monitor firmware — Seeed XIAO ESP32S3 Sense

The whole deployment pipeline on the microcontroller: OV2640 camera → BlazeFace face detector
(int8, TensorFlow Lite Micro + ESP-NN) → eye-aligned crop → Face Mesh V2 (int8 body, float
head; 478 landmarks) → the gaze-direct network (float16 weights, C99) → the forward-gaze
calibration and the distraction / drowsiness rule engine (`dms_core`, the C twin of the Python
reference) → user LED, piezo buzzer, USB-serial JSON.  Every threshold comes from the generated
`dms_config_gen.h` (`tools/gen_config_header.py` from `dms/config.py`), so the board runs the
same rules as the PC demo.

**No board was attached while this firmware was developed.**  Everything that can be verified
without hardware was: the image builds and links for the ESP32-S3, the two int8 models load,
allocate and run under the firmware's exact op resolver in a host build of TensorFlow Lite
Micro (bit-identical to LiteRT's reference int8 kernels), the pure-C MediaPipe glue is
bit-identical to the numpy reference on real driver frames, and the C gaze network and rule
engine have host parity tests against the Python implementation.  The per-stage timings below
are ESTIMATES from published ESP32-S3 benchmarks; the firmware prints the measured ones in every
status line — read those first when you have the board.

## Hardware

| item | detail |
|---|---|
| board | Seeed Studio XIAO ESP32S3 **Sense** (ESP32-S3R8: 8 MB octal PSRAM, 8 MB flash, OV2640 camera on the expansion board) |
| buzzer (optional) | passive piezo or small buzzer between **D1 (GPIO2)** and **GND** (LEDC PWM tones); without it the LED alone signals alerts |
| LED | the on-board user LED (GPIO21, active low): slow heartbeat = tracking a face, fast blink = no face, solid 1.5 s = an audible alert |
| button | **BOOT** (GPIO0) = acknowledge the active alert (silences that alert type for `ack_suppress_s`, 30 s) |
| USB | the native USB-C port: flashing, console (115200 baud) and commands; on Windows it enumerates as *USB JTAG/serial debug unit* (+ *USB Serial Device COMx*); install Espressif's USB JTAG driver if no COM port appears |

Camera pins (Seeed `CAMERA_MODEL_XIAO_ESP32S3`): XCLK 10, SIOD 40, SIOC 39, D7..D0 = 48, 11, 12,
14, 16, 18, 17, 15, VSYNC 38, HREF 47, PCLK 13, 20 MHz XCLK, RGB565 VGA (640×480) with two frame
buffers in PSRAM (`main/app_config.h`; `-DAPP_USE_QVGA` halves the frame).

## Flashing

The release is one merged image covering the bootloader (0x0), the partition table (0x8000),
the application (0x10000, 2 MB partition) and the models partition (0x210000, 0x5E0000 bytes:
`face_detector_int8.tflite`, `face_landmarks_detector_int8.tflite`, `gazenet_weights_f16.bin`,
packed by `tools/build_models_partition.py`).

```
pip install esptool
./flash.sh /dev/ttyACM0            # Linux / macOS
flash.bat COM7                     # Windows
```

which runs

```
esptool.py --chip esp32s3 --port <PORT> --baud 921600 --before default_reset --after hard_reset \
    write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x0 firmware/release/dms_xiao_esp32s3_sense_merged.bin
```

(esptool 5 spells it `write-flash --flash-mode dio --flash-freq 80m --flash-size 8MB`.)  If the
board is not detected, hold **BOOT** while plugging the cable (bootloader mode); after a manual
bootloader entry press **RESET** to start the firmware.  Browser alternative: from the
`firmware` directory run `python -m http.server 8000` and open
`http://localhost:8000/webflash/` in Chrome / Edge (ESP Web Tools).  From a development
checkout: `. ~/esp/esp-idf/export.sh && idf.py -p <PORT> flash monitor` flashes the app and
partition table only — flash `release/models_partition.bin` at 0x210000 once with esptool.

Individual images and the exact esptool arguments are in `firmware/release/flash_args.txt`.

## What the board prints

One JSON line per processed frame on the USB console, for example

```
{"t":12.345,"face":1,"usable":1,"tracked":0,"presence":0.99,
 "ms":{"cap":3.1,"det":140.0,"crop":18.0,"mesh":650.0,"gaze":3400.0,"rules":0.0},"gaze_ran":1,
 "gaze":[-4.2,-1.0],"head":[2.1,-3.5,0.4],"ref":[-3.8,-0.6],"conf":"CONFIRMED","ref_s":95,"conc":0.61,
 "zone":"ROAD","rel":[0.4,-0.4],"glance_s":0.0,"buf":2.00,"offroad30":0.0,
 "class":"forward","exposure":1.8,"glances60":4,"road60":0.91,"hpd":-1.2,"eyes":1,
 "open":0.93,"perclos":0.012,"perclos180":-1.000,"blink_pm":14.0,"yawns":0,"score":4,"level":"ALERT","voiced":null}
```

`class` is the glance class of the current glance (`none` / `forward` / `driving_task` /
`lateral` / `cabin`), `exposure` the severity-weighted off-road seconds of the last 60 s,
`glances60` the off-road glances started in the last 60 s, `road60` the forward share of the
last 60 s (-1 until 30 s of calibrated reading time), `hpd` the head pitch relative to the
resting pose (null while unknown), `eyes` 0 while the face is tracked but no eye is
measurable, `perclos180` the 180-s PERCLOS (-1 until valid); `zone` may also read `OTHER`,
`LOOK_DOWN` or `LOOK_UP` (head-pitch override), `-` when unknown.

`ms` are the measured stage times of that frame (`gaze` is the time of `dms_monitor_process`
on frames where the gaze network ran, `rules` the same call on frames where it did not);
events come as `{"event":"LONG_GLANCE","t":...,"value":...,"detail":"...","audible":1,"msg":"..."}`;
`{"ready":1,...}` marks the end of initialisation.  Boot logs list the models partition
entries, the arena bytes used by each network and the free heap.

Commands (type a line into the serial monitor): `reset` (new journey: everything cleared),
`calib` (forget the forward reference only), `ack` (acknowledge the active alert), `stats`
(heap), `speed <km/h>` (vehicle speed for the alert speed gate; `speed -1` = unknown).

## Pipeline, memory and timing

| stage | what runs | memory | time per frame |
|---|---|---|---|
| capture | esp32-camera, RGB565 640×480, ONE buffer + `CAMERA_GRAB_WHEN_EMPTY` (the buffer is returned at the end of the iteration; no background copies into PSRAM while inference runs) | 614 KB PSRAM | a few ms |
| detector | BlazeFace short-range int8 (ESP-NN), 128×128 letterbox crop, 30.8 M MACs; anchors / decode / weighted NMS in C | arena 475,488 B used (576 KB allocated, PSRAM) | **estimate** 0.27 s |
| crops | rotated-square bilinear resample (OpenCV-exact fixed point; per-pixel one double add + `lrint`, interior fast path) | in the arenas | **estimate** 0.04 s |
| mesh | Face Mesh V2 int8 body (ESP-NN) + PReLU (TFLM reference kernel) + float 1434-wide head, 112.9 M MACs | arena 890,768 B used (1088 KB allocated, PSRAM) | **estimate** 2.1 s (of which PReLU ≈ 0.9 s, PSRAM-resident activations ≈ 0.4 s) |
| gaze network | 867,069 parameters, 229.6 M MACs, float32 arithmetic from float16 weights memory-mapped in flash, bf16 keys/values streamed once per 32-row block (`GAZENET_ATTN_BLOCKED`), inlined `wfr`/`rfr` bit casts, `GAZENET_TOKEN_BLOCK` 32 | 407 KB workspace (PSRAM: it does not fit the ~218 KB of free internal SRAM) | **estimate** 4–6 s single core |
| rules | calibration histograms + rules (`dms_core`) | `dms_monitor_sizeof()` ≈ 596 KB in PSRAM | ≈ 30 ms |

**These are cycle-count estimates, not measurements — no board was attached during development.**
They come from the optimization review (`docs/review_optimization.md`, §9: the instruction mix of
the linked ELF, ESP-NN's published int8 rates, 25–35 MB/s flash and 50–57 MB/s PSRAM line-fill
bandwidth).  History: the build BEFORE that review compiled every bf16 / f16 → float32 decode as a
real `memcpy` call on Xtensa (≈ 30 cycles per decoded element, ≈ 100 M decodes per frame) and
scanned the keys / values once per query row from PSRAM, which put the gaze network at ≈ 20 s and
the frame at ≈ 23 s (range 15–32 s).  This build (inlined casts, K/V-outer blocked attention, token
block 32, pruned arenas, single frame buffer, cheap crop coordinates — all bit-exact, parity
proven on the host) is estimated at **≈ 7–8 s per frame (range 5.5–10 s)**; splitting the gaze
network's token blocks over both cores (not done) would bring it to ≈ 5.5 s, the remaining float
items (PReLU lookup-table kernel ≈ −0.8 s, faster exp/erf, a 2×2 linear micro-kernel) to ≈ 3.6 s,
and an int16 PIE matmul path (not exact; needs the accuracy protocol in the review) to ≈ 2.2–2.5 s.
The serial JSON prints the measured per-stage milliseconds on every frame: compare the first
numbers the board prints with this table.

Expect roughly one gaze update every 7–8 s with `APP_GAZE_EVERY_N_FRAMES 1`; landmark-only frames
(`skip_gaze`, blinks / PERCLOS / yawns / head pose) take ≈ 2.5 s.  All rules are time-based (seconds
from the frame timestamps), so a low frame rate degrades the time resolution of the glance timers,
not the correctness of the calibration or the drowsiness statistics; blinks shorter than the frame
period are simply not observed (PERCLOS and prolonged closures still are; a closure needs three
consecutive closed frames when the period exceeds a blink).  `dt_gap_factor` (6, `dms/config.py`)
keeps an alternating short / long cadence (`APP_GAZE_EVERY_N_FRAMES` > 1) inside the monitor's
frame-period estimate so no accumulated time is lost on the gaze frames.

Future work, not exact or not done (numbers from the review): PReLU as a per-layer 256 × C
lookup-table kernel registered in place of `AddPrelu` (bit-exact by construction, −0.8 s); the
dual-core split of `run_blocks`; an int16 (w16a16) PIE matmul path for the linears and the
attention products (8 MACs per instruction; NOT exact — needs the five-gate accuracy protocol of
review §2.9 before it may ship).

Detector policy: the shipped default re-runs the detector on **every** frame
(`APP_REDETECT_EVERY_N_FRAMES 1`, MediaPipe IMAGE-mode behaviour).  Measured on 2,000 labelled
Look Both Ways frames with the shipped int8 models (docs/MCU_MODELS.md): 6.82° gaze error in
image mode versus 7.43° with landmark-tracking ROIs re-detected every 5 frames and 7.46° with
MediaPipe's never-re-detect VIDEO policy — the gaze network was trained on IMAGE-mode
landmarks and the detector costs only ~31 M MACs, so tracking is kept as the option
(`APP_REDETECT_EVERY_N_FRAMES N` > 1, or 0 = never).

Kernel equivalence: `tools/tflm_host_check.py` builds TensorFlow Lite Micro for the host from the
fetched component and runs both int8 models with the firmware's op resolver: the outputs are
bit-identical to LiteRT's **reference** int8 kernels (max difference 0.0 on regressors, scores
and all 1434 mesh outputs) and differ from LiteRT's optimized kernels by up to 2.1 crop px
(0.53 px mean).  `tools/mcu_kernel_variant_check.py` re-scores 500 labelled frames under both:
7.31° (reference = what the board computes) vs 7.34° (optimized), i.e. no penalty.  ESP-NN's
int8 kernels are bit-exact with the TFLM reference kernels by contract.

Memory map (PSRAM 8 MB): frame buffers 1.2 MB + arenas 5.0 MB + gaze workspace 0.3 MB (if not
internal) + monitor state; internal SRAM holds the stacks, the camera DMA buffers and the
gaze workspace when it fits.  Flash: bootloader 21.9 KB, application 522 KB (2 MB partition), models 5.67 MB; the merged image is 7,837,024 bytes.

## Build from source

```
. ~/esp/esp-idf/export.sh                     # ESP-IDF v5.5 (v5.4–v6.0 work; esp-tflite-micro 1.4.0, esp32-camera 2.x fetched by the component manager)
cd firmware/xiao_esp32s3_sense
idf.py set-target esp32s3 && idf.py build     # app + bootloader + partition table
python ../../tools/build_models_partition.py  # -> firmware/release/models_partition.bin (needs the int8 models + gazenet_weights_f16.bin)
python ../../tools/release_firmware.py        # -> firmware/release/*.bin, flash_args.txt and the merged image
```

`tools/gen_config_header.py` regenerates `dms_config_gen.h` after any change to `dms/config.py`;
`tools/gen_firmware_weights.py` regenerates the gaze weight blob from the research checkpoint;
`tools/prepare_tflite_models.py` + `tools/quantize_tflite.py` regenerate the int8 models.

Rule engine: the application links `firmware/components/dms_core/src/dms_monitor.c` (the C twin
of `dms/monitor.py`, parity-tested by `tests/test_c_rules_parity.py`).  If that file is absent
the build falls back to `main/dms_monitor_stub.c` (a zeroed monitor: the camera → landmarks →
gaze path can be timed but no calibration or rules run) and prints "RULE ENGINE STUB" at boot;
`-DDMS_RULES_STUB=ON` forces the stub.

## Verification without hardware

| check | tool | result |
|---|---|---|
| C glue (anchors, decode, NMS, ROI, crop, projection, tracking) vs numpy reference on 50 driver frames | `tools/mcu_glue_parity.py`, `tests/test_mcu_glue.py` | anchors exact; crops bit-identical (RGB565 and RGB888 paths); decode 7e-8, NMS 5e-8, ROI 6e-5 px, projection 2e-5 px, tracking ROI 5e-5 |
| int8 models under TFLM with the firmware's resolver | `tools/tflm_host_check.py` | both allocate; arenas 2,474,608 / 2,509,024 B; outputs = LiteRT reference kernels exactly |
| gaze accuracy with reference kernels | `tools/mcu_kernel_variant_check.py` | 7.31° vs 7.34° optimized (500 frames, training-mean statistic) |
| gaze network C vs ONNX | `tests/test_c_parity.py` | f16 blob within 0.02° |
| rule engine C vs Python | `tests/test_c_rules_parity.py` | see its report |
| cross-compilation | `idf.py build` (ESP-IDF v5.5.5, `-Werror=all`) | app 522,272 B, merged image 7,837,024 B; the real rule engine linked (no stub) |

## Troubleshooting

* **Brownout / reboots when the camera starts**: use a good USB cable and port (the camera + PSRAM draw peaks); a 100–220 µF capacitor on 3V3 helps on weak supplies.
* **`esp_camera_init` fails**: the Sense expansion board must be seated firmly; PSRAM must be enabled (it is in `sdkconfig.defaults`); XCLK 20 MHz is Seeed's default, 10 MHz is the fallback for "Failed to get the frame on time".
* **"models partition is empty"**: the models partition was not flashed — flash the merged image, or `esptool.py ... write_flash 0x210000 firmware/release/models_partition.bin`.
* **AllocateTensors failed**: the arena constants in `app_config.h` are the host-measured sizes plus margin; do not shrink them.
* **No COM port on Windows**: install Espressif's USB JTAG/serial driver, or hold BOOT while plugging in and flash in bootloader mode.
* **The console disappears**: GPIO19/20 are the USB pins; do not repurpose them.
* **Watchdog resets**: the pipeline task yields between stages and IDLE1 is not watched (`sdkconfig.defaults`); if you move the pipeline to core 0, disable `CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU0` as well.
