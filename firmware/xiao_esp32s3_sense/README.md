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
 "open":0.93,"perclos":0.012,"blink_pm":14.0,"yawns":0,"score":4,"level":"ALERT","voiced":null}
```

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
| capture | esp32-camera, RGB565 640×480, 2 buffers | 1.2 MB PSRAM | a few ms (frames are captured continuously on core 0) |
| detector | BlazeFace short-range int8 (ESP-NN), 128×128 letterbox crop, 30.8 M MACs; anchors / decode / weighted NMS in C | arena 2,474,608 B (PSRAM) | **estimate** 0.1–0.2 s (person_detection 96×96 int8 = 54 ms on the S3 with ESP-NN) |
| crop | rotated-square bilinear resample to 256×256, OpenCV-exact fixed point | in the mesh arena | **estimate** 20–40 ms |
| mesh | Face Mesh V2 int8 body + float 1434-wide head, 112.9 M MACs | arena 2,509,024 B (PSRAM) | **estimate** 0.4–0.8 s |
| gaze network | 867,069 parameters, 229.6 M MACs, float32 arithmetic from float16 weights memory-mapped in flash, bf16 keys/values | 305 KB workspace (internal RAM when free, else PSRAM) | **estimate** 3–4 s single core (the slow stage: `APP_GAZE_EVERY_N_FRAMES` in `app_config.h` runs it on every Nth mesh frame and the rules reuse the last gaze until it is 1 s old) |
| rules | calibration histograms + rules (`dms_core`) | `dms_monitor_sizeof()` in PSRAM | < 5 ms |

Sources for the estimates: Espressif's person_detection benchmark (54 ms with ESP-NN vs
2.3 s without), the XIAO Edge-Impulse MobileNetV2-0.35 96×96 numbers (135–219 ms) and the
FTerViT transformer measurement (docs/research/xiao_esp32s3_platform.md).  Expect roughly one
gaze update every 4–5 s with `APP_GAZE_EVERY_N_FRAMES 1`, or landmark-only rules (blinks,
PERCLOS, yawns, head pose) at ~1 frame/s with the gaze network on every 4th frame.  All rules are
time-based (seconds from the frame timestamps), so a low frame rate degrades the time resolution
of the glance timers, not the correctness of the calibration or the drowsiness statistics;
blinks shorter than the frame period are simply not observed (PERCLOS and prolonged closures
still are).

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
