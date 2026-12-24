# Vision board firmware (Grove Vision AI V2)

This folder holds the app for the DashPal vision board, called _WE2_ in the code. The app captures camera frames, runs the face and gaze models, and sends one set of measurements per frame to the control board ([`firmware/xiao_esp32s3_sense/`](../xiao_esp32s3_sense/README.md)). The folder also holds the models and the scripts that build and flash the board.

## Folder contents

| Path | Contents |
|---|---|
| `app/dashpal_vision/` | The app, in C and C++. The SDK builds it through a symlink that `tools/build.sh` makes. |
| `app/dashpal_vision/host/` | A PC build of the app for the tests |
| `mpgraph/` | The MediaPipe graph and the per-frame measurements in C ([README](mpgraph/README.md)) |
| `models/` | The face and gaze models that the plain build uses, and their manifests |
| `tools/fetch_sdk.sh` | Clones the Himax SDK at the pinned commit, or checks the clone |
| `tools/build.sh` | Builds the app and the flash image |
| `tools/flash.sh` | Flashes the image and the four base models over USB |
| `third_party/` | The Himax SDK clone. Git ignores it. Don't edit it. |
| `build/` | The build results. Git ignores them. |

The production models and gaze weights are in `build_models/` at the repository root. The script that builds the production image is `tools/we2/build_f4_candidate.sh`.

## Production and plain builds

The app has two front ends. Flash the production image on a device. Use the plain build to check that the app compiles.

| | Production image | Plain build |
|---|---|---|
| Command | `tools/we2/build_f4_candidate.sh --e1 ...` | `firmware/we2/tools/build.sh` |
| Face mesh | R192, 192 x 192 input, in three parts | 256 x 256 input |
| Eye model | E64m, 64 x 64 input for each eye | None |
| Gaze | Two heads in C: a ridge head on the mesh (V9_R192) and a per-eye head (bins_gate). The result is the mean direction of the two. | Two int8 model graphs, A and B |
| Face detector | Runs to find a face, when tracking looks unreliable, and every 3 seconds | Runs on every frame |
| Capture | The next capture overlaps the face mesh | The next capture starts after the face mesh |
| Sensor frame length | 1312 lines, exposure up to 1308 lines | 1968 lines |

If the per-eye head has no valid result, the production image uses the ridge head alone. If the ridge head has no valid result, the frame has no gaze.

Don't build the production image by passing its options to `build.sh`. The gaze weights in the source tree (`dpv_gaze_ridge_w.h`) aren't the production weights. `build_f4_candidate.sh` generates the production weights for the build and puts the original file back when it ends.

## Build the production image

Before you begin, install `arm-none-eabi-gcc` 13.2 in `/usr/bin`, and create the repository's `.venv`. You need an x86-64 Linux system with `systemd-run` and `flock`, because the SDK's image tool is a closed x86-64 program and the script runs each build under a memory limit.

Run the commands from the repository root.

1. Fetch the SDK:

   ```
   firmware/we2/tools/fetch_sdk.sh
   ```

2. Add a marker file to the SDK folder. The build script stops without an error message when the SDK folder has no local changes.

   ```
   touch firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/.dashpal
   ```

3. Create the folder for the build lock:

   ```
   mkdir -p build_orch
   ```

4. Build the image:

   ```
   tools/we2/build_f4_candidate.sh --e1 V9_R192 build_models/gaze/rt3/W_ridge_v9r192.npz all bins_gate
   ```

The script builds two images, compares the weights in both with the weight files, and runs the host tests of the gaze heads. It exits with an error at the first failure. The results are in `firmware/we2/build/`:

| File | Contents |
|---|---|
| `output_f4_prod_E1_V9_R192_bins_gate_ear2_<sha8>.img` | The production image |
| `output_c_x_f4_co_E1_V9_R192_bins_gate_ear2_<sha8>.img` | The console twin, for bench work. It adds a command console on USB, starts in the plain front end, and leaves out the scene-motion level and the clipped-face gate. |

`<sha8>` is the start of the file's SHA-256. The matching ELF files are next to the images. The script also writes the SHA-256 of every file to `build_models/f4/sha256_E1_V9_R192_bins_gate_ear2_<stamp>.txt`. Two builds of the same source give the same ELF, but not the same image, because the image tool signs each image with a new time stamp.

To change the number of parallel jobs, set `DPV_JOBS`. The default is 4 in this script and 8 in `build.sh`.

## Flash the board

A production device needs the image and eight models: four base models, and four production models that `tools/flash.sh` doesn't send.

Before you begin:

- Install `pyserial` 3.5 and `xmodem` 0.4.7 in a Python environment, and set `FLASH_PY` to the absolute path of its Python:

  ```
  pip install -r firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/requirements.txt
  ```

- Connect the vision board's USB-C port. It appears as a CH343 serial port with USB ID `1a86:55d3`. On WSL, attach it with `usbipd`.
- Stop the control board from resetting the vision board. The control board pulses the reset line 5 seconds after the last frame, and that pulse stops the transfer. Unstack the control board, or start it in its ROM bootloader: hold **B**, tap **R**, and release **B**.

### Flash on Linux

Replace `/dev/ttyACM0` with your port, and `<sha8>` with the value from your build. When the tool asks, press the vision board's reset button.

1. Send the four base models:

   ```
   firmware/we2/tools/flash.sh --port /dev/ttyACM0 --models-only
   ```

2. Copy the production models to the build folder, because the SDK tool writes an extra file next to each model that it sends. Then send them:

   ```
   cp -r build_models/f4/flash firmware/we2/build/f4_flash
   cd firmware/we2/build/f4_flash
   "$FLASH_PY" ../../third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/xmodem_send.py \
     --port=/dev/ttyACM0 --baudrate=921600 --protocol=xmodem \
     --model="R192_a16w8_a_vela.tflite 0x600000 0x00000" \
     --model="R192_a16w8_b_vela.tflite 0x660000 0x00000" \
     --model="R192_a16w8_h_vela.tflite 0x6b0000 0x00000" \
     --model="E64m_a16w8_vela.tflite 0x740000 0x00000"
   cd -
   ```

3. Send the production image:

   ```
   firmware/we2/tools/flash.sh --port /dev/ttyACM0 --no-models \
     --image firmware/we2/build/output_f4_prod_E1_V9_R192_bins_gate_ear2_<sha8>.img
   ```

`flash.sh --dry-run` prints the command and sends nothing. Without `--image`, `flash.sh` sends `build/output.img`, which is the plain build.

### Flash on Windows

`tools/hw/grove_flash.py` checks the port, the image size, and the hash of each model before it sends anything. It is a dry run unless you add `--go`. Pass your board's USB serial number with `--usb-serial`.

```
python tools\hw\grove_flash.py --usb-serial <serial> --mode models --go
python tools\hw\grove_flash.py --usb-serial <serial> --mode models --plan build_models\f4\flash_plan_f4.json --go
python tools\hw\grove_flash.py --usb-serial <serial> --mode image --image firmware\we2\build\output_f4_prod_E1_V9_R192_bins_gate_ear2_<sha8>.img --go
```

The tool looks for one specific control board, and refuses to send when it doesn't find it. If you unstacked your control board or turned it off, add `--no-xiao`. The paths can't contain spaces.

### Check the result

Open the vision board's USB port at 921,600 baud and press reset. The production image prints these lines:

- `dashpal_vision 4.0.0`
- Four `f4 part=...` lines with `load=0`, then `f4 ready=1 hash=1111`
- `f4 boot lm=192`

If the board prints `f4 boot lm=256`, a production model is missing or damaged, and the app runs the plain front end's 256-pixel face mesh. Flash the production models again. If a base model is missing or damaged, the board reports a model error and the control board shows a camera error.

## Flash layout

The board has 16 MiB of flash. Models run in place from the address 0x3A000000 plus their offset, unless the table says otherwise.

| Offset | Slot | Contents | Size |
|---|---|---|---|
| 0x000000 | 2 MiB | The firmware image. It can't be larger than 1 MiB. | 475,136 B for production, 421,888 B for the plain build |
| 0x200000 | 512 KiB | Face detector: `models/face_detector_dp_a16w8_vela.tflite` | 194,512 B |
| 0x280000 | 1.5 MiB | 256-pixel face mesh: `models/face_landmarks_v2_dp_a16w8_vela.tflite` | 1,406,096 B |
| 0x400000 | 1 MiB | Gaze graph A: `models/gaze_A_head_vela.tflite` | 489,824 B |
| 0x500000 | 1 MiB | Gaze graph B: `models/gaze_B_eye_vela.tflite` | 536,064 B |
| 0x600000 | 384 KiB | R192 part a: `R192_a16w8_a_vela.tflite` | 328,592 B |
| 0x660000 | 320 KiB | R192 part b: `R192_a16w8_b_vela.tflite`. The app copies it to SRAM2 at boot. | 315,936 B |
| 0x6B0000 | 576 KiB | R192 landmark heads: `R192_a16w8_h_vela.tflite` | 588,432 B |
| 0x740000 | 128 KiB | E64m eye model: `E64m_a16w8_vela.tflite`. The app copies it to the arena. | 106,384 B |

The four production models are in `build_models/f4/flash/`. The plain build reads only the first four models, and ignores everything from 0x600000. The production image loads all eight. It uses the face detector and the production models, and keeps the 256-pixel face mesh as its fallback.

The base offsets come from `app/dashpal_vision/common_config.h`. `tools/we2/gen_models_info.py` copies them and the model hashes to `dpv_models_info.h`, `dpv_build_cfg.h`, and `build/flash_plan.json`. The production offsets are in `build_models/f4/flash_plan_f4.json` and `app/dashpal_vision/dpv_f4_parts.h`, and `tools/we2/f4_plan.py` writes both. At boot, the app checks the SHA-256 of every model and doesn't load a model that differs.

## Build the app without the production models

To check that the app compiles, run:

```
firmware/we2/tools/build.sh --no-image
```

Without `--no-image`, the script also makes `build/output.img`. You need the SDK and the marker file from the production build steps.

The script does this work:

1. Writes the model headers and the flash plan with `gen_models_info.py`. This step fails if a model doesn't fit its slot or its memory, if slots overlap, or if a model needs a CPU operator that the app doesn't have.
2. Links the app into the SDK and runs the SDK's `make` with the SDK's prebuilt libraries.
3. Copies the ELF file to `build/`, and lists the compiler warnings in this repository's code in `build/warnings_ours.txt`.
4. Removes the symlink, the SDK's shared object folder, and the image tool's files. It fails if the SDK's `git status` changed.

The object folder `EPII_CM55M_APP_S/obj_epii_evb_icv30_bdv10/` is shared by every SDK app, so the script deletes the objects of other apps too.

To build against an unmodified copy of the SDK, export the pinned commit to an empty folder:

```
git -C firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2 archive d3265e20d75fe20faccbf185d24454ad08b2fda8 | tar -x -C <empty dir>
DPV_SDK_DIR=<empty dir> firmware/we2/tools/build.sh --no-image
```

### Environment variables

| Variable | Effect | Suffix |
|---|---|---|
| `DPV_LMK_VARIANT` | `a16w8` (default) or `qat8`: the 256-pixel face mesh and its memory plan | |
| `DPV_ALLOW_FAILED_LMK=1` | Allows a face mesh that fails its accuracy limits. `qat8` needs it. | |
| `DPV_F4_BOOT=1` | Starts in the production front end | `_f4b` |
| `DPV_F4=1` | Adds the production front end but starts in the plain one. Turns on the console. | `_f4` |
| `DPV_CONSOLE=1` | Adds a command console on USB. `dpv_console.h` lists the commands. | `_co` |
| `DPV_FAST_CROP=1` | Uses the faster crop code. The output is identical to the host build. | `_fc` |
| `DPV_GAZE_RIDGE=1` | Uses only the ridge gaze head, with the weights in the source tree | `_rg` |
| `DPV_FP_STRICT=1` | Turns off fused multiply-add, to match the host build | `_fp` |
| `DPV_FAST_FRAME=1` | Moves the Y plane to SRAM2 and runs the sensor at 32 fps | `_ff` |
| `DPV_AIM_LEAN=1` | Skips the gaze stage while the aiming picture runs | `_al` |
| `DPV_TIM_AGE=1` | Adds the frame age to the timing line | `_ta` |
| `DPV_CROP_PROF=1` | Logs the time and the code path of each crop | `_cp` |
| `DPV_L0_PROBE=1` | Builds the [L0 probe](#l0-probe) | `_l0` |
| `DPV_L0_CAND=1` | Builds the L0 probe with candidate models | `_l0c` |
| `DPV_OUT_TAG`, `DPV_OUT_DIR` | Set the suffix of the results, and their folder | |
| `DPV_JOBS` | Sets the number of parallel jobs | |
| `DPV_SDK_DIR` | Builds against another copy of the SDK | |
| `DPV_EXTRA_COPT` | Adds compiler options. See the next table. | |

Don't combine `DPV_CONSOLE` with `DPV_FAST_FRAME` or the L0 probe, because they use the same memory.

### Compiler options

Pass these options in `DPV_EXTRA_COPT`. The full list, with every default, is in `app/dashpal_vision/dpv_config.h`. "Production" is the value that `build_f4_candidate.sh --e1` sets.

| Option | Default | Production | Effect |
|---|---|---|---|
| `-DDPV_TRACK_ONLY` | 0 | 1 | 1 runs the detector only to find or check a face |
| `-DDPV_TRACK_REDETECT_MS` | 3000 | 3000 | Time between checks in that mode. 0 turns them off. |
| `-DDPV_DET_EVERY_FRAME` | 1 | 1 | 0 runs the detector once a second while tracking. `DPV_TRACK_ONLY` overrides it. |
| `-DDPV_TRACK_ASSOC_IOU` | 0.5 | 0.5 | The overlap above which a detection doesn't replace the tracked face region |
| `-DDPV_TRACK_ROI_MODE` | 0 | 0 | 1 sizes the tracked region like the detector's, with `DPV_TRACK_DEQ0` to `DPV_TRACK_DEQ3` |
| `-DDPV_GAZE_CHEAD` | 0 | 1 | 1 adds the ridge gaze head |
| `-DDPV_GAZE_EYE` | 0 | 1 | 1 adds the per-eye gaze head |
| `-DDPV_GAZE_HEAD_BOOT` | 0 | 3 | The gaze head at boot: 0 for graphs A and B, 1 for the ridge head, 2 for the per-eye head, 3 for both C heads |
| `-DDPV_GAZE_RATE_BOOT` | 0 | 1 | 1 runs the gaze on every face frame. 0 can skip every second frame. |
| `-DDPV_GAZE_FULL_RATE_US` | 66667 | 66667 | The frame time, in microseconds, above which the gaze can skip frames |
| `-DDPV_F4_EAR_SRC` | 0, or 2 with gaze head 3 | 2 | The landmarks behind the eye-opening values: 0 for the merged eye model points, 1 for the face mesh points, 2 for the mean of both |
| `-DDPV_SENSOR_VTS` | 0 | 1312 | The sensor frame length in lines. 0 keeps 1968. |
| `-DDPV_SENSOR_AEC` | VTS - 4 | 1308 | The longest automatic exposure in lines |
| `-DDPV_ACQ_ZOOM` | 1 | 1 | 0 searches for faces only in the full frame |
| `-DDPV_AIM_SIDE` | 128 | 128 | The side of the aiming picture in pixels, 128 or 192 |
| `-DDPV_ORIENT_ROLL_CORRECT` | 1 | 1 | 0 turns off the correction of the mount orientation from the face's roll |
| `-DDPV_ORIENT_SEARCH_LOCKED` | 0 | 0 | 1 searches the other orientations even while one is locked |
| `-DDPV_CLIP_GATE` | 1, or 0 with the console | 1 | 0 leaves out the [clipped-face gate](#clipped-faces) |
| `-DDPV_CLIP_HEAD_GATE` | 0 | 0 | 1 also withholds the head pose of a clipped face |
| `-DDPV_MOT_DISABLE` | 0, or 1 with the console | 0 | 1 leaves out the scene-motion level |
| `-DDPV_TWIN_CAM` | 0 | 0 | 1 adds the camera commands to the console. `tools/we2/build_twin_cam.sh` builds this version. |
| `-DDPV_UART1_RX_INT` | 0 | 0 | 1 receives on UART1 with interrupts instead of DMA |
| `-DDPV_OPS_LEGACY` | 0 | 0 | 1 adds CPU operators for models that need them. The models here don't. |

### Flash image

`build.sh` makes the image with the SDK's image tool and writes the tool's log to `build/image_gen.log`. To make an image by hand:

```
cp firmware/we2/build/dashpal_vision.elf firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/we2_image_gen_local/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf
cd firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/we2_image_gen_local
./we2_local_image_gen project_case1_blp_wlcsp.json
cp output_case1_sec_wlcsp/output.img ../../../build/output.img
rm -rf output_case1_sec_wlcsp input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf
```

The tool also rewrites four tracked files in `secureboot_tool/`. `build.sh` restores them. If you run the tool by hand, restore them with `git checkout`.

## How a frame is processed

The app runs one main loop on the Cortex-M55 at 400 MHz, without an operating system. The Ethos-U55 runs the models one at a time.

1. **Capture.** The OV5647 camera writes a 640 x 480 YUV420 frame to SRAM.
2. **Find the face.** The detector gives the face region, or the region comes from the previous frame's landmarks. For a small face, the detector runs on a window around the tracked face, and on the full frame once a second. If the full frame has no face, the app tries two smaller windows. It ignores a face in those windows that is much smaller than the driver tracked in the last 60 seconds. `dpv_acq.h` has the rules.
3. **Run the face mesh.** The app crops the face from the frame straight into the model's input and gets 478 landmarks.
4. **Run the eye model** (production only). The eye model refines the points around each eye.
5. **Measure.** The app calculates the head pose, the eye opening, the mouth opening, and the face size.
6. **Calculate the gaze.**
7. **Send.** The app sends one FRAME message over the link ([`docs/LINK_PROTOCOL.md`](../../docs/LINK_PROTOCOL.md)).

In the production image, the detector runs again when any of these happens:

- The face is lost.
- The face mesh is less than 0.9 confident for two frames in a row.
- The face region changes size by more than 1.25 times, or moves by more than a quarter of its side, between frames.
- The face region's size drifts by more than 1.3 times since the last detection.
- 3 seconds pass.

The app handles commands from the control board between frames, so an acknowledgment can take longer than a frame.

### Frame time

These times were measured on the board with the console twin, the production settings, and a still face in place of the camera picture:

| Stage | Time |
|---|---|
| Whole frame | 73.5 ms median (13.6 fps), 75.5 ms at the 95th percentile |
| Face detector, when it runs | 18 ms |
| Crop | 14 ms |
| Face mesh and both eye runs | 51 ms |
| Measurements | 8 ms |
| Gaze heads | About 1 ms |
| Wait for the camera | 2 ms |

The time with a live face hasn't been measured.

### Clipped faces

When part of the face is outside the picture, the app withholds the values that become unreliable. The overhang is the part of the landmark box past the frame edge, in box widths or heights. The limits come from [`docs/CLIP_BENCH.md`](../../docs/CLIP_BENCH.md).

| Value | Left or right | Top | Bottom |
|---|---|---|---|
| Gaze | 0.06 | 0.25 | 0.35 |
| Eye opening | 0.06 | 0.25 | 0.50 |
| Head pose, off by default | 0.125 | 0.25 | 0.30 |

The app also withholds the gaze when the whole outline of one eye is outside the frame, or when a box near an edge shrinks to less than 0.85 of its earlier size. A value comes back when the overhang is 0.02 below its limit. "Clipped face" in `docs/LINK_PROTOCOL.md` describes the resulting frames.

### Aiming picture

While the phone shows the aiming picture, the app runs only the face detector on each frame. It sends the picture as a 128 x 128 gray JPEG, up to 30 times a second. `docs/LINK_PROTOCOL.md` describes the picture under "0x04 VIEW" and the frames under "Aiming frames".

## Read the log

The board prints its log on USB at 921,600 baud. It also sends each line to the control board, which prints it in its own log. Every 10 seconds, the board prints a timing line:

```
tim n=136 fps=13.6 wait=2.0 det=18.0 crop=14.0 lmk=51.0 meas=8.0 gA=0.0 mm=0.0 gB=0.0 tx=0.0 jpg=0.0 per=73.5 pmax=97.7 gz=136 dw=3/0/0
```

The numbers in this example only show the format. Each time is in milliseconds, and is the mean over the frames in which the stage ran.

| Field | Meaning |
|---|---|
| `n`, `fps` | Frames in the last 10 seconds, and the frame rate |
| `wait` | Wait for the camera |
| `det`, `crop`, `lmk`, `meas` | Detector, crop, face mesh, and measurements |
| `gA`, `mm`, `gB` | Gaze graph A, its matrix products on the CPU, and gaze graph B |
| `tx`, `jpg` | Sending, and encoding the aiming picture |
| `per`, `pmax` | Mean and longest frame period |
| `gz` | Frames in which the gaze ran |
| `dw` | Detector runs on the full frame, the face window, and the search windows |
| `aim` | Frames in aiming mode. Only while the aiming picture runs. |

These lines can follow it:

| Line | When | Fields |
|---|---|---|
| `clip` | The clipped-face gate acted | Frames without gaze (`g`), eye opening (`l`), head pose (`h`), and eye model (`e`), then counts since boot |
| `mot` | The scene-motion level is in the build | Frames with a level (`ok`), and with a level of at least 1, 2, and 3 (`l1`, `l2`, `l3`), then values of the last frame |
| `pic` | The aiming picture runs | Sizes of the last picture in bytes, its compression table (`q`), and its side |

## Pins

| Vision board pin | Use |
|---|---|
| PB0, PB1 | UART0: the USB log at 921,600 baud |
| PB6 | UART1 receive, from control board D6 (GPIO43), 921,600 baud, 8N1 |
| PB7 | UART1 transmit, to control board D7 (GPIO44). This pin is the debugger's clock by default, so a debugger can't attach after the app starts. |
| PA0 | Input without a pull resistor. It shares a net with the control board's buzzer pin, D0. |
| PA1 | Camera power |
| PB8, PB11 | Not used. They share nets with the control board's LED pin (D2) and button pin (D1). |
| RESETN | Reset, from control board D3 (GPIO4) |

## Memory

Every SRAM buffer is a static array in the linker section `.dpv_sram`, so a build that doesn't fit fails at the link step.

| Region | Size | Production | Plain build |
|---|---|---|---|
| ITCM (code) | 262,144 B | 259,264 B | 212,824 B |
| DTCM (data, 40,960 B stack, 8 KiB heap) | 262,144 B | 238,932 B | 218,456 B |
| SRAM (`.dpv_sram`) | 1,970,176 B | 1,885,504 B | 1,869,120 B |
| SRAM2 | 384 KiB | R192 part b | Not used |

The console twin uses 262,016 B of ITCM, so there is no room to add code to it.

| SRAM block | Bytes | Notes |
|---|---|---|
| Model arena | 1,740,800 | Shared by all models, one at a time. The camera frame is its last 460,800 bytes. |
| Persistent arenas | 4,096 + 4,096 + 28,672 + 40,960 | Detector, 256-pixel face mesh, gaze graph A, gaze graph B |
| Production persistent arenas | 4 x 4,096 | Production image and console twin only |
| Aiming picture source | 24,576 | 128 x 128 gray, and neutral color planes for the JPEG encoder |
| JPEG buffer | 5,120 | |
| UART transmit queue | 16,640 | 16 messages |
| UART receive ring | 4,096 | |
| DMA buffers | 64 | |

The production front end divides the arena in this order:

| Part | Size |
|---|---|
| Models | 904 KiB |
| Eye band, the copied part of the gray picture around the eyes | 239,616 B |
| Copy of the eye model | 112 KiB |
| Camera frame | 460,800 B |

No production model writes to the camera frame, so the next capture can start before the face mesh runs. In the plain build, the 256-pixel face mesh needs the whole arena. The next capture waits until the app has read the model's outputs.

The `qat8` variant has its own frame buffer and an 848 KiB arena. Its model fails the accuracy limits, so use it only to check the memory plan.

## L0 probe

The L0 probe is a firmware build that measures the board before the normal app starts. To build `build/output_l0.img`, run:

```
DPV_L0_PROBE=1 firmware/we2/tools/build.sh
```

The probe prints one `l0 ...` line for each result on the USB log. To convert the lines to JSON, run `tools/hw/l0_parse.py <log file> [--check]`. The probe never writes to flash.

| Measurement | What it does |
|---|---|
| Model time from flash | Runs each of the four base models 20 times, and prints the median, minimum, and maximum in microseconds |
| Detector from SRAM2 | Copies the detector to SRAM2 and runs it 20 times. If this step hangs, the next boot skips it and prints `status=hung_last_boot`. |
| Camera frame rate | Times 60 frames with the normal sensor settings, about 30 fps, and about 58 fps, and then restores the settings |
| Capture to SRAM2 | Writes one gray frame to SRAM2 and checks that the picture is plausible |

`DPV_L0_CAND=1` also times the face mesh candidates in `app/dashpal_vision/dpv_l0_cand.h`. The probe reads them from flash at 0x600000 and up, where the production models are. Flash the production models again after you use it. To use another candidate table, set `DPV_L0_CAND_HDR` to the table and `DPV_L0_CAND_PLAN` to its flash plan. `tools/we2/check_l0_cand.py` checks one against the other.

## Run the tests

The tests run on the PC. Before you run them in a new clone, fetch the SDK and generate the model headers, which Git ignores:

```
firmware/we2/tools/fetch_sdk.sh
.venv/bin/python tools/we2/gen_models_info.py
```

Then run the tests:

```
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_we2_*.py
```

Some tests need datasets that aren't in Git, and skip without them. `tests/test_we2_build.py` checks the last build. To make it build first, set `DPV_RUN_BUILD=1`.

To build only the host library, a warnings check for the Cortex-M55, and the memory planner, run `make -C firmware/we2/app/dashpal_vision/host`.

| Tool | What it does |
|---|---|
| `tools/we2/e2e_host.py` | Runs a recorded face sequence through the host build and the reference code |
| `tools/we2/frame_time_estimate.py` | Prints the estimated frame time of the plain builds |
| `tools/hw/inject_face.py` | Sends a still face to the console twin and compares the result with the host build |
| `tools/hw/twin_rec.py` | Records from the camera version of the console twin |
