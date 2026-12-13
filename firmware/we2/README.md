# WE2 firmware (Grove Vision AI V2, HX6538)

This folder holds the vision-board side of DashPal 4.0: the `dashpal_vision` app, the MediaPipe graph library it uses, the models, and the scripts that build and flash it. The contract is `docs/rewrite/ARCHITECTURE.md`; the link is `docs/LINK_PROTOCOL.md`; the track reports are `docs/rewrite/tracks/T6.md` (the app) and `docs/rewrite/tracks/T10.md` (gaze stage, memory plans, timing, end-to-end test).

The device is not assembled. The app builds and its logic is tested on the host, but nothing here has run on the board. Every time and memory figure for the board is an estimate unless it says how it was measured.

## What is here

| Path | What |
|---|---|
| `app/dashpal_vision/` | The WE2 app (C and C++). The SDK builds it through a symlink that `tools/build.sh` makes. |
| `app/dashpal_vision/host/` | Host-only harness and tests helpers (never built for the board). |
| `mpgraph/` | Pure-C MediaPipe graph and measurement library (track T5). |
| `models/` | Vela-compiled models and their manifests (tracks T1 and T2). |
| `tools/fetch_sdk.sh` | Clones the Himax SDK at the pinned commit, or checks the existing clone. |
| `tools/build.sh` | Builds the app with the SDK's make and copies the results to `build/`. |
| `tools/flash.sh` | Flashes the image and the models over USB (wraps the SDK's xmodem tool). |
| `third_party/Seeed_Grove_Vision_AI_Module_V2/` | Himax SDK (MIT), commit `d3265e20d75fe20faccbf185d24454ad08b2fda8`. Not ours: never edit it. |
| `build/` | Build results: `dashpal_vision.elf`, `.map`, `size.txt`, `build.log`, `warnings_ours.txt`, `flash_plan.json`, `output.img` when made, and per landmark variant `dashpal_vision_<variant>.elf/.map` and `size_<variant>.txt`. |

## Build

You need `arm-none-eabi-gcc` 13.2 in `/usr/bin` and the dashpal venv (`/home/lurpd/dev/dashpal/.venv`).

1. `firmware/we2/tools/fetch_sdk.sh` (only the first time).
2. `firmware/we2/tools/build.sh` builds the app and tries to make the flash image. Add `--no-image` to build only.

What `build.sh` does: it writes `app/dashpal_vision/dpv_models_info.h`, `app/dashpal_vision/dpv_build_cfg.h` and `build/flash_plan.json` from the model manifests (`tools/we2/gen_models_info.py`), links the app folder into the SDK, runs `make APP_TYPE=dashpal_vision GNU_TOOLPATH=/usr/bin ADT_COPT=-D__int64_t_defined=1` with every SDK library taken prebuilt, copies the ELF to `build/`, lists any warning in our code in `build/warnings_ours.txt`, and removes the symlink, the SDK object folder and the image tool's files again. It fails if the SDK's `git status` differs before and after. Note that it deletes the SDK's shared object folder `EPII_CM55M_APP_S/obj_epii_evb_icv30_bdv10/` before and after the build; that folder holds only build output, but another SDK app's objects there are lost.

`gen_models_info.py` fails the build when the flash layout is wrong (a manifest offset or slot that differs from `common_config.h`, a model larger than its slot, a misaligned or overlapping slot), when a model's arena estimate does not fit (the landmark model against `DPV_ARENA_BYTES`; the detector and the gaze graphs against `DPV_ARENA_SHARED_LIMIT`), or when a manifest lists a CPU operator that the firmware's op resolver does not hold (by default only the gaze graphs' int16 `BATCH_MATMUL` besides the Vela command streams).

Build options (environment variables of `build.sh`):

- `DPV_LMK_VARIANT=a16w8` (default) or `qat8` picks the landmark model and the memory plan (see "Memory map"). `gen_models_info.py` takes the landmark entry of that variant from `models_manifest.json`. With `qat8` and no qat8 entry in the manifest (today), the build still makes the qat8 memory plan from track T1's estimate (768 KiB) and the firmware only checks that some landmark model is in flash.
- `DPV_EXTRA_COPT` adds compiler flags to every C and C++ file, for example:
  - `-DDPV_UART1_RX_INT=1` receives on UART1 in interrupt mode with the FIFO instead of the 1-byte DMA (the bring-up fallback).
  - `-DDPV_ORIENT_ROLL_CORRECT=0` turns roll correction off (on by default, ARCHITECTURE section 3); `-DDPV_ORIENT_SEARCH_LOCKED=1` lets the orientation search run while k is locked (not in the contract, off by default).
  - `-DDPV_DET_EVERY_FRAME=0` goes back to the tracker with a 1 s detector refresh (the default runs the detector on every frame).
  - `-DDPV_ACQ_ZOOM=0` goes back to track T10's full-frame detector only (no face window, no acquisition windows; `dpv_acq.h`).
  - `-DDPV_OPS_LEGACY=1` adds T6's CPU operator set and the DP_PRELU custom op to the resolver, for models that leave operators on the CPU (none of the shipped ones). It costs about 58 KB of ITCM (14 KB left).
  - `-DDPV_GAZE_FULL_RATE_US=<us>` changes the frame-time budget of the gaze rate (66,667 us = 15 fps).
  - `-DDPV_AIM_SIDE=192` builds the 192 x 192 aiming picture (3 x 3 means) instead of 128 x 128 (4 x 4 means).
  - `-DDPV_MOT_DISABLE=1` builds without the scene-motion level (`dpv_motion.h`): no FRAME bits 13-15, no HELLO bit 5, scene
    luma as before (the reference build of `tests/test_we2_motion.py`). Console builds on the WE2 default to it (the F4 console
    twin has no ITCM for the measure); `-DDPV_MOT_DISABLE=0` puts it back where ITCM allows.
- Every build logs, after each `tim` line, `mot ok=<frames with a valid level> l1= l2= l3=<of them at level >= 1, 2, 3>
  act=<active cells> cells=<counted cells> noise=<quartile DN> thr=<threshold DN>` (counts over the 10 s, the rest of the last
  frame), and while the aiming picture runs `pic hdr=<JPEG header bytes to the SOS end> len4=<4X file> body4=<4X entropy-coded
  bytes> len=<kept file> q=<0 4X, 1 10X> side=<128|192>` for the last picture; the `tim` line's `jpg=` is the encode time.
- Frame-rate options (track L), none in the default build:
  - `DPV_FAST_CROP=1` (`_fc`): the exact letterbox fill on the Helium warp path. `DPV_CROP_PROF=1` (`_cp`): `crp boot`/`crp mpu` lines at boot and `crp0`/`crp1` after each `tim` line (crop time and pixel paths per warp kind).
  - `DPV_FAST_FRAME=1` (`_ff`): Y plane in SRAM2 and U/V outside the arena (arena 1624 KiB), the newest frame without waiting, the sensor at 32 fps (VTS 0x3D8, exposure up to VTS - 4), gaze on every frame, lean aiming and the `tim` fields below. Boot lines `frame split ...` and `sensor 32fps ... ok=`.
  - `DPV_TIM_AGE=1` (`_ta`): `tim` adds `age=mean/max` (ms from frame end to the FRAME queued), `sk=` (frames the gaze rate skipped) and, while the aiming picture runs, `vp=sent/mean JPEG bytes/not sent/mean capture us` (UART time per picture = bytes x 10.85 us).
  - `DPV_AIM_LEAN=1` (`_al`): no gaze stage while the aiming picture runs (the picture and the aim score need the detector, landmarks, head pose and face luma only).
  - `DPV_CONSOLE=1` (`_co`): a UART0 command console (`app/dashpal_vision/dpv_console.h` lists the commands), with the flash clock experiment (`fclk`: armed for 10 s, then one `fclk set <src> <div> [spi_hz]` changes the QSPI source clock and divider, reopens the SPI master and XIP, re-hashes the landmark model over XIP and benches 20 Invokes; a wrong hash restores the boot clock; no flash write or erase; never at boot) and the injected face (`fl`/`fsum`/`fstill`/`frun`: a grey 640 x 480 still in SRAM2 replaces the camera frames; `tools/hw/inject_face.py` prepares stills with the host twin, sends them and compares). Not with `DPV_FAST_FRAME` or the L0 probe (all use SRAM2).
- Run-through 3 options (track F), none in the default build; each is switched at run time with the console's `x` command
  (`dpv_console.h`), and a reset boots the build's defaults:
  - `-DDPV_TRACK_ONLY=1`: tracker-only front end at boot (F1: no detector while the mesh tracks; re-detect rules in
    `mpgraph.h`; `x trk 0|1`, `x trk_ms <ms>`). `-DDPV_TRACK_ROI_MODE=1` with `-DDPV_TRACK_DEQ0..3=<f>`: the tracking ROI is
    the detector-equivalent box from the landmarks (`x roi 0|1`; the constants from `tools/gaze_eval/f1_track.py fitroi`).
  - `-DDPV_GAZE_CHEAD=1`: the C gaze head (`dpv_gaze_ridge.h` `dpv_gz_head`, weights `dpv_gaze_ridge_w.h` from
    `tools/we2/ridge_weights.py`) beside the graphs (F2; `x gz 0|1`; `-DDPV_GAZE_HEAD_BOOT=1` boots with it).
  - `-DDPV_FRAME_SPLIT=1` with `DPV_CONSOLE=1` (F3): the camera's Y plane in SRAM2, the injected face stored at 320 x 240 and
    upsampled over it (`inject_face.py timing --half`); `-DDPV_RELEASE_EARLY_BOOT=0` boots with the frame released after the
    landmark Invoke, `x fs 1` releases it before (the next capture overlaps the landmark model). `-DDPV_FRAME_Y_MAIN=1` places
    the whole split frame in main SRAM instead (SRAM2 left free, arena 1324 KiB); configuration C's 256 a16w8 landmark model
    (Vela estimate 1573407 B) does not fit that arena, so `gen_models_info.py` refuses the build until a smaller landmark model.
  - Every build: `x fit 0|1` (rigid mesh fit on every face frame, default on; `x` reports its time as fit=<on>:<mean>/<max>/<n>
    us) and `x hr 0|1` (the C gaze head's rotation from the mesh fit's R_fit instead of head_R).
- `DPV_L0_CAND=1` is the L0 probe build plus the landmark candidate timing (item 5 of "L0 probe"), products tagged `_l0c`.
- `DPV_L0_PROBE=1` makes the L0 probe build (section "L0 probe"): it adds `-DDPV_L0_PROBE=1` and tags the products `_l0` (`build/dashpal_vision_l0.elf`, `build/output_l0.img`, `build/build_l0.log`), so `build/output.img` is never overwritten. `DPV_OUT_TAG=<suffix>` tags the products of any build the same way.
- `DPV_JOBS=<n>` sets the make jobs (default 8).
- `DPV_SDK_DIR=<dir>` builds against another copy of the SDK. To check the build from the pinned commit's own files, export it and build against the export: `git -C firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2 archive d3265e20d75fe20faccbf185d24454ad08b2fda8 | tar -x -C <empty dir>`, then `DPV_SDK_DIR=<dir> firmware/we2/tools/build.sh --no-image`.

The SDK clone in `third_party/` has four prebuilt libraries that an earlier stock build of another app overwrote (`git status` shows ` M` for `prebuilt_libs/gnu/lib_cmsis_nn_7_0_0.a`, `libcommon.a`, `libtflmtag2412_u55tag2411_cmsisnn_gnu.a`, `libtrustzone_cfg.a`). The app builds with zero errors against both those files and the pinned originals (export above, 2026-11-29). To bring the clone back to the pinned files, run `git -C firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2 checkout -- EPII_CM55M_APP_S/prebuilt_libs/gnu` yourself (the build tracks may not run state-changing git commands).

### Flash image

`build.sh` runs the SDK's image tool (a closed x86-64 program, `we2_local_image_gen project_case1_blp_wlcsp.json`) and copies the result to `build/output.img` (log: `build/image_gen.log`). The tool takes the ELF's loadable sections only (`.table`, `.text`, `.rodata`, `.ARM.exidx` into ITCM, `.copy.table`, `.data`, `.zero.table` into DTCM); the NOLOAD `.dpv_sram` plan and `.bss` are not in the image. The tool rewrites four tracked files of its certificate step (`secureboot_tool/cert/ICVSBContent.crt`, `ICVSBContent_Cert.txt`, `Images.txt`, `secureboot_tool/sb_content_cert.log`) and leaves three listing files; `build.sh` puts them back. The certificate carries a time stamp, so two images of the same ELF differ in their bytes. To make the image by hand:

```
cp firmware/we2/build/dashpal_vision.elf firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/we2_image_gen_local/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf
cd firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/we2_image_gen_local
./we2_local_image_gen project_case1_blp_wlcsp.json
cp output_case1_sec_wlcsp/output.img ../../../build/output.img
rm -rf output_case1_sec_wlcsp input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf
```

`build.sh` runs the same steps.

## L0 probe

`DPV_L0_PROBE=1 firmware/we2/tools/build.sh` builds `build/output_l0.img`, the normal firmware with bring-up measurements before the pipeline starts (`app/dashpal_vision/dpv_l0_probe.c`). The default build compiles none of it. It prints on UART0 (the USB console, 921600 Bd) one `l0 ...` line per result; `tools/hw/l0_parse.py <console log> [--check]` turns them into JSON:

1. Each of the four models: 20 invokes from flash (XIP), median, min and max in microseconds (`l0 model=<name> src=flash n=20 med_us=.. min_us=.. max_us=.. fail=..`). The input tensors hold whatever the load left there.
2. The detector (194,512 B, the only model that fits SRAM2) copied to SRAM2 (0x36000000, 384 KiB), loaded and invoked 20 times, then loaded again from flash for the pipeline. It shows whether the Ethos-U55 reads a model from SRAM2 and how much faster the detector's own command stream and weights run from SRAM than from the XIP flash. It does not show the gain for the landmark model or the gaze graphs (they do not fit SRAM2), the pipeline's frame rate, the effect of the camera DMA or the CPU sharing the bus during an invoke, or the speed of SRAM0/1 (the arena). A watchdog reset during this step is marked in the AON register, and the next boot skips the step (`status=hung_last_boot`).
3. Frame cadence over 60 frames (after 5 warm-up frames), capture re-triggered at once after each frame: the shipped register table, then VTS (0x380E/0x380F) = 0x03D8 (about 30 fps), then VTS = 0x01F8 (about 58 fps) with the AEC maximum exposure (0x3A02/03, 0x3A14/15) capped at VTS - 4 lines and the night-mode frame extension (0x3A00 bit 2) off. The seven registers are read first and written back afterwards (`l0 cam restore ok=1`).
4. One frame with WDMA3 writing only the Y plane (HW5x5 in YUV400 mode) into SRAM2 over a 0xA5 fill: bytes written, bytes written past the plane, min, max, mean, histogram bins and a plausibility verdict. Then the normal datapath (YUV420 into the frame buffer) is installed again and the pipeline starts.

5. Only with `DPV_L0_CAND=1` (products `_l0c`, `build/output_l0c.img`): the landmark student candidates of `app/dashpal_vision/dpv_l0_cand.h`, written by `tools/we2/l2_candidates.py plan` from `build_l2/flash_plan_l2.json`. Each candidate is three Vela models: a (input to a backbone cut), b (cut to the head input, at most 384 KiB) and h (the two landmark heads). They are flashed at 0x600000 and up (`grove_flash.py --mode models --plan build_l2/flash_plan_l2.json`). Each part's SHA-256 is checked first. Then each candidate runs in three placements, 20 runs of a, b, h each: `flash` (all three from flash), `sram` (b copied to SRAM2, h to the top of the arena, a from flash) and `allsram` (a also in the arena, when it has room). Lines: `l0 model=<cand> cfg=<placement> n=20 med_us=..`, then `a=.. b=.. h=.. a_med_us=.. b_med_us=.. h_med_us=.. arena=.. copies_ok=..`. The parts run in the LMK and gaze slots, and the shipped models are loaded back afterwards. A watchdog reset during one run skips only that run on the next boot. Another candidate table: `DPV_L0_CAND=1 DPV_L0_CAND_HDR=<table.h> DPV_L0_CAND_PLAN=<plan.json> DPV_OUT_TAG=_l0m` checks the table against the plan and the part files (`tools/we2/check_l0_cand.py`) and builds with a build-time copy of it; the tree's `dpv_l0_cand.h` stays.

The probe never configures PA0 and never writes or erases flash.

## Flash

Attach the board's USB-C (WSL: attach the CH343 bridge, USB ID `1a86:55d3`, with usbipd). Install `pyserial 3.5` and `xmodem 0.4.7` in a venv (`pip install -r firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/requirements.txt`) and point `FLASH_PY` at its python. Then:

- `firmware/we2/tools/flash.sh --port /dev/ttyACM0` sends `build/output.img` and every model at its flash offset.
- `--no-models` sends only the image; `--models-only` only the models; `--dry-run` prints the command.

From Windows, `tools/hw/grove_flash.py` does the same with checks (port by USB ID and serial number, image at most 1 MiB, model hashes against `build/flash_plan.json`, dry run unless `--go`, a row in `build_orch/HARDWARE_LOG.md`).

The tool asks you to press the reset button. The command it runs is the SDK's `xmodem/xmodem_send.py --port=... --baudrate=921600 --protocol=xmodem --file=output.img --model="<file> <offset> 0x00000" ...`.

## Flash layout (16 MiB QSPI)

| Offset | Size of slot | Content | Now |
|---|---|---|---|
| 0x000000 | 2 MiB | firmware image: bootloaders + app (the app itself must stay under 1 MiB) | app ELF (a16w8) loads 189,608 B into ITCM and 32,476 B into DTCM |
| 0x200000 | 512 KiB | face detector (Vela) | `face_detector_dp_a16w8_vela.tflite`, 194,512 B |
| 0x280000 | 1.5 MiB | landmark model (Vela) | `face_landmarks_v2_dp_a16w8_vela.tflite`, 1,406,096 B |
| 0x400000 | 1 MiB | gaze graph A (Vela) | `gaze_A_head_vela.tflite`, 489,824 B |
| 0x500000 | 1 MiB | gaze graph B (Vela) | `gaze_B_eye_vela.tflite`, 536,064 B |
| 0x600000 | up to 10 MiB | free; the L0 candidate build reads timing candidates here (`build_l2/flash_plan_l2.json`) | nothing in the shipped build |

The offsets and slots are set in `app/dashpal_vision/common_config.h`, the one source. `gen_models_info.py` copies them into `app/dashpal_vision/dpv_models_info.h` (the firmware reads them there) and `build/flash_plan.json` (`flash.sh` reads them there). The model manifests carry the same values: track T1's `models_manifest.json` copies them, and the build fails if a manifest value differs. T2's `gaze_manifest.json` has no offsets. The fixed slots leave room for model updates. The models run in place through the XIP window at 0x3A000000.

## What runs where

- Cortex-M55 at 400 MHz (`-Daudvidpre_ret_pll400_timer1`), bare metal, one main loop. Interrupts: camera frame ready, UART1 DMA (or UART1 receive interrupt with `DPV_UART1_RX_INT=1`), NPU. CONTROLs are handled in the main loop between frames, so an ACK can take up to one frame plus the queued packets (estimate 250-420 ms in the worst case); the XIAO resends after 250 ms and accepts the ACK of any of its 3 sends.
- Ethos-U55: the detector, the landmark model and the gaze graphs A and B, one at a time, through TFLM (`tflmtag2412_u55tag2411`).
- Cortex-M55 work per frame: the MediaPipe front end (detector on every frame, its ROI whenever it finds a face, the tracking ROI only on a miss; for small faces the detector runs on a face window around the tracked face, with the full frame searched once a second, and a frame without a face tries two acquisition windows after the full frame, whose faces are ignored when much smaller than the driver tracked in the last 60 s, `dpv_acq.h`, track T11; crops from the YUV frame straight into the int8 input tensors, decode, NMS, orientation with roll correction), face geometry, measurements, the gaze stage's C side (`dpv_gaze.c`: features, int16 quantisation, rot6d, normalisations, ray_to_cam, validity rules a-d), the gaze graphs' int16 attention `BATCH_MATMUL`s (CMSIS-NN, the only CPU operators of the shipped models), and the link.
- Gaze rate: every frame while the measured frame time allows 15 fps, otherwise every second frame, but never skipped when the frame period is above 225 ms (`DPV_GAZE_SKIP_MAX_US`), because the XIAO engine reuses a held gaze for at most 0.25 s. A no-gain guard returns to every frame when skipping does not shorten the frame (capture-bound) and holds that for 300 frames, unless the frame stays longer by more than half the gaze time for 8 frames, which ends the hold early. FRAME bit 10 says whether the gaze model ran (`gaze_runner.h`).
- Face clipping gate (`dpv_clip.h`, cut-offs in `dpv_config.h` `DPV_CLIP_*` from `docs/CLIP_BENCH.md`): on every tracked face frame, before the eye network, the per-side overhang of the face mesh's box past the frame edge (plus a box-shrink check against the size held from unclipped frames, and "one eye's whole contour outside the frame") decides which outputs are withheld. Past the gaze cut-off (left / right 0.06, top 0.25, bottom 0.35 box sizes) the gaze stage does not run and the FRAME says "gaze decided: none" (bit 10 set, bits 1, 3, 4 clear); past the lid cut-off (0.06, 0.25, 0.50) lids and r_drowsy are cleared, and with both withheld the eye network does not run either. The head gate (0.125, 0.25, 0.30) is built off (`DPV_CLIP_HEAD_GATE`). Cost: one min / max pass over 468 points and a few divisions per face frame. LINK_PROTOCOL.md "Clipped face"; a `clip g= l= h= e= ...` LOG line follows the `tim` line in windows where the gate acted. Console builds on the WE2 compile the gate out by default (the F4 console twin overflowed ITCM by 2136 bytes with it); `DPV_EXTRA_COPT=-DDPV_CLIP_GATE=1` puts it back where ITCM allows, with console `x cg 0|1` and `x cgh 0|1`. The host library always has it (`dpvh_clip_cfg`).
- Camera datapath hardware: OV5647 over MIPI, INP, HW5x5 demosaic to YUV420, WDMA3 into SRAM. One capture per frame, started when the pipeline releases the frame buffer: after the landmark model on the a16w8 build, right after the crop on the qat8 build.
- JPEG hardware: the aiming picture (192 x 192 grey, the centred square of the upright image, 4X kept up to 3,072 B, else 10X, skipped over 6,144 B) through the memory-to-memory TPG path between two captures.
- Aim mode (while VIEW runs, `dpv_pipe_aim_frame`): the face detector alone on each frame, the frame released before the detector Invoke so the next capture overlaps it, one FRAME with bit 12 per frame (LINK_PROTOCOL.md "Aiming frames": at most one detector run per frame; roll 55 degrees for 200 ms, never back to the quarter-turn k last left; while a face is seen, a probe of another quarter-turn (the first 3 on every second frame after the view starts or k changes, then one frame in 8) that moves k when the detector score there is clearly higher, and sends no FRAME or picture when it does not; search after 200 ms without a face; lock at the view's end after 1 s of face). The `tim` line adds `aim=` (aim frames in the window).
- Timing: every stage (capture wait, detector with its decode and NMS, crop, landmarks, measurements, gaze A, CPU matmuls, gaze B, transmit, aiming-picture JPEG encode, frame period) is timed on the CPU clock. HEALTH carries the mean detector Invoke, landmark and gaze times of each second (the fields the link defines); a LOG line every 10 s carries every stage's mean, for example `tim n=63 fps=6.3 wait=37.0 det=16.0 crop=0.0 lmk=93.0 meas=0.0 gA=4.5 mm=4.0 gB=5.5 tx=0.0 jpg=0.0 per=160.0 pmax=160.0 gz=63 dw=60/3/0` (values in ms; each stage's mean is over the frames in which it ran; `n` frames, `gz` frames whose gaze model ran, `pmax` the longest period, `dw` detector Invokes on the full frame / the face window / acquisition windows).

## Pins

| WE2 pin | Use |
|---|---|
| PB0 / PB1 | UART0, USB console at 921600 (debug text only) |
| PB6 | UART1 RX from XIAO D6 (GPIO43), 921600 8N1 |
| PB7 | UART1 TX to XIAO D7 (GPIO44). It is the SWD clock by default, so a debugger cannot attach after boot. |
| PA0 | AON GPIO0, input only, no pull (shares the net with the XIAO buzzer pin D0) |
| PA1 | camera power enable (as the SDK app) |
| RESETN | driven by XIAO D3 (GPIO4) |

## Memory map

The build makes one of two memory plans, picked by the landmark variant (`DPV_LMK_VARIANT`, `dpv_config.h`). Every SRAM buffer is a static array in the NOLOAD output section `.dpv_sram` (`dashpal_vision.ld`), so the linker places it, the map file lists it and a plan that does not fit fails the link. Figures from `build/size_<variant>.txt` and the map files (2026-11-29, after the T10 review fixes).

| Region | a16w8 | qat8 |
|---|---|---|
| ITCM (256 KiB, code) | 190,024 B (72,120 B free) | 189,888 B |
| DTCM (256 KiB, data) | 194,792 B (`.bss` 113,160, stack 40,960, `.rodata` 31,128, heap 8,192, `.data` 1,352) | 194,724 B |
| SRAM `.dpv_sram` (1,970,176 B region) | 1,889,088 B (81,088 B free) | 1,477,440 B (492,736 B free) |

SRAM blocks:

| Block | a16w8 bytes | qat8 bytes | Notes |
|---|---|---|---|
| TFLM arena (shared, non-persistent) | 1,740,800 | 868,352 | detector, landmark model and gaze graphs one after the other |
| ... camera frame inside the arena, at its top | (460,800) | - | a16w8 only. I420: Y 640 x 480 stride 640 at +0, U 320 x 240 stride 320 at +307,200, V at +384,000 |
| ... landmark crop staging inside the arena, below the frame | (196,608) | - | a16w8 only; used only if the landmark input tensor overlaps the frame (decided at boot) |
| camera frame, own buffer | - | 460,800 | qat8 only |
| persistent arena, detector | 4,096 | 4,096 | TFLM needs 1,039 B (measured on the host, `build_we2app/tflm_plan`; 64-bit, an upper bound) |
| persistent arena, landmark model | 4,096 | 4,096 | 1,039 B measured |
| persistent arena, gaze graph A | 28,672 | 28,672 | 23,290 B measured (20,992 B of it the CMSIS-NN transposed-v copies) |
| persistent arena, gaze graph B | 40,960 | 40,960 | 35,175 B measured (32,768 B transposed v) |
| aiming picture source | 55,296 | 55,296 | 192 x 192 grey + neutral chroma planes for the TPG |
| JPEG buffer | 10,240 | 10,240 | SDK worst case for 192 x 192 grey with the 4X table is 10,080 B (17.5 B per 8 x 8 block) |
| UART transmit queue | 16,640 | 16,640 | 16 packet slots |
| UART receive ring | 4,096 | 4,096 | holds a whole XIAO boot-text burst |
| small DMA buffers | 64 | 64 | UART receive byte, datapath autofill word |

TFLM's non-persistent arena need, measured on the host the same way: detector 787,599 B, landmark model (a16w8) 1,573,504 B, gaze A 94,553 B, gaze B 132,495 B.

a16w8 (frame inside the arena, capture serialised): the landmark model needs about 1.57 MB of arena, so a separate 450 KB frame buffer does not fit. At boot the app looks where TFLM placed the landmark input tensor: if it does not overlap the frame (T1's model: the Vela offline plan puts it at arena offset 394,160), the crop is written straight into it and the staging area is free; otherwise the crop goes through the staging buffer. The detector runs while the frame is alive, and the gaze graphs while the next frame is captured, so both must stay below the frame: 1,280,000 B with a direct crop, 1,083,392 B with staging (checked at boot and at build time). The landmark model runs after its crop has left the frame and may use the whole arena, frame region included. Its outputs are dequantised out of the arena before the frame is released, because the release starts the next capture, whose DMA writes the frame region; so it does not matter where TFLM puts them (host test `test_landmark_outputs_are_read_before_the_frame_release`).

qat8 (own frame buffer, capture overlaps inference): the arena holds the largest model alone. The detector (787,599 B) is larger than T1's qat8 landmark estimate (768 KiB), so the arena is 848 KiB. The next capture starts right after the crop and runs during the landmark model, the measurements and the gaze stage.

## Tests (host)

`.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_we2_prelu.py tests/test_we2_control.py tests/test_we2_view.py tests/test_we2_pipeline.py tests/test_we2_build.py tests/test_we2_gaze.py tests/test_we2_e2e.py tests/test_we2_clip.py`

Set `DPV_RUN_BUILD=1` to make `test_we2_build.py` run the firmware build first; it checks both variants when `size_a16w8.txt` and `size_qat8.txt` exist (build each once with `DPV_LMK_VARIANT`). `make -C firmware/we2/app/dashpal_vision/host` builds the host library, the DP_PRELU reference test, a `-Werror` Cortex-M55 compile of every portable source, and `build_we2app/tflm_plan` (TFLM's memory plan of the Vela models, from the SDK's own TFLM and CMSIS-NN sources).

Other tools: `tools/we2/e2e_host.py` runs a recorded face sequence through the host build and both references (results in `tools/we2/results/e2e_host.json`); `tools/we2/frame_time_estimate.py` prints the frame-time estimate table of both variants (`tools/we2/results/frame_time_estimate.json`).
