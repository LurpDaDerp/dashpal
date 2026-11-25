# Hardware-in-the-loop dataset replay: firmware integration

The HIL replay runs the real firmware (compact face / eye models, gaze network, front end, engine,
buzzer logic, JSON output) on dataset video streamed from the PC over the USB-serial-JTAG console,
with the **dataset's timestamps as the engine's clock**. The PC side is `tools/hil_replay.py`
(frames shaped like this camera's: VGA RGB565, the face at the mount's size; see the tool's
docstring); the protocol is documented in `main/hil_proto.h`.

What is already in place (self-contained, builds and links today):

| file | role |
|---|---|
| `main/hil.h`, `main/hil.c` | console commands, binary frame receive (inside the console task), CRC check, decode (raw / zlib via the ROM's tinfl / JPEG via esp_new_jpeg) into a one-frame PSRAM slot, the hand-off to the pipeline, the result line writer |
| `main/hil_proto.h`, `main/hil_proto.c` | portable C: header parsing, the lossless codec's pixel filter, CRC, the result-line formatter (shared with the host twin `firmware/host/hil_host.c`, host-tested by `tests/test_hil.py`) |
| `main/serial_io.c` | 2 marked lines: `#include "hil.h"` and, first thing after a line is read, `if (hil_console_line(line)) continue;` |
| `main/CMakeLists.txt` | `hil.c`, `hil_proto.c` added to `SRCS` (esp_new_jpeg and esp_rom are already available to `main`) |

The hooks are in `main.cpp` (firmware 3.1+: the frame slots, the two-frame back-end queue and the
left-eye task on core 0); every line is marked `HIL:`.

## The hooks (firmware 3.1+)

### 1. The frame record

`frame_t` carries `is_hil` (a replayed dataset frame), `reset_engine` (the back end starts a fresh
trip before this frame) and `hil` (`hil_frame_info_t`: seq, dataset time, first flag, rx / decode
ms).  `s_hil_was_active` remembers whether the previous frame was a replay frame.

### 2. The pipeline task: the replay frame goes into the grabbed camera buffer

The pipeline task takes a free frame slot and grabs the newest camera frame as always; while
`hil_active()` it then calls `hil_take_frame(cam, &f->hil, 100)`, which copies the replay frame
(614,400 bytes RGB565, high byte first - the camera's format) **into that camera buffer**.  No extra
PSRAM is needed: the slot owns the buffer until the back end has finished the frame, exactly like a
camera frame (three PSRAM frame buffers of its own would not fit next to the replay's 1.25 MB of
receive buffers and the models).  No replay frame within 100 ms: the camera buffer and the slot go
back and the loop serves again (the PC may pause).  Frames are submitted right after their
landmarks, so nothing is left pending while the task waits.

* `reset_engine` = `info.first` for a replay frame, `s_hil_was_active` for a camera frame: a
  replay's first frame and the first camera frame after a replay set `s_pipeline_reset_req`
  (`pipeline_reset()` before that frame's landmarks: no tracking state crosses over).
* `f->t = info.t` (seconds, strictly increasing within a replay, from ~0): the front end, the
  engine, the phone-at-ear model's schedule, the status line and the stream overlay run in dataset
  time.  `replay on` (the stored bench frame) applies to camera frames only; `camcheck` sees only
  camera frames.

### 3. The back end: engine reset, and the result line

`handle_commands(f ? f->t : hil_clock(now))` (the dataset clock between frames).  On a frame with
`reset_engine`: `dms_core_reset`, `dms_frontend_reset`, the alert-sound state, the behaviour model's
rule and schedule, the summary timer and the status window restart.  After the per-frame JSON line,
`hil_report_frame(&f->hil, r, &out, cfg, gaze_ran, gaze, luma, sharp, gaze_ms, core_ms, bhv_ran,
bhv_margin, bhv_fired)` writes the result line.  It goes out in 1 KB pieces: the USB-serial-JTAG
driver queues a write as one ring-buffer item and returns 0 at once for one larger than its 4 KB TX
ring - a result line with landmarks is ~4.4 KB (the first integration lost every result line to
this).

### 4. Keep replays out of the device's own records

No trip-log events or feature rows, no event clips, no clip ring frames and no summary rewrites for
`is_hil` frames.  Alerts are computed as for the camera (`--mute` keeps the buzzer silent).

## What comes back over USB

Per replayed frame, in order of arrival:

* `{"hil":"ack","seq":N,"t_us":..,"rx_us":..,"dec_us":..,"wait_us":..,"img_crc":"%08x"}` - from the
  console task once the frame is decoded into the slot (`img_crc` = CRC-32 of the decoded RGB565
  frame: the PC checks it against its own; it must match exactly for raw / zlib).
* the unchanged per-frame engine line of `serial_io_print_frame` (`{"t":..,"q":..,...}`, `t` =
  dataset time) and `{"event":...}` lines (`serial_io_print_event`, `t` = dataset time);
* `{"hil":"r","seq":N,"t":..,...}` - the result line (`hil_format_result`, keys in `hil_proto.h`):
  face / presence / tracked / detector, the network gaze vector `gv` and the engine's smoothed gaze
  `g`, head pose, driver-relative gaze, zone, calibration status and progress, centre and radius,
  openness / eyes closed / closure / PERCLOS / fatigue, sound / chime / critical level, this frame's
  events (`ev`, and `evt` with t / t_start / tier / audible / detail), image-quality statistics,
  device timings (`det crop face eye gaze core rx dec` ms) and the 478 landmarks (`lm`: base64 int16
  x, y, z in 1/32 px). The PC joins everything by `seq`.

Refusals: `{"hil":"nak","seq":N,"why":"crc|timeout|decode|size|seq|time|inactive|busy|header",...}`,
always followed by `{"hil":"ready",...}` once the device has discarded the rest of the transfer.

## Resources and timing

* PSRAM: receive buffer 622,592 B + decoded slot 614,400 B (allocated by `hil start`, freed by
  `hil stop`), plus 11 KB tinfl state and an 8 KB line buffer kept after the first start.
* Internal RAM: ~150 B of `.bss`; three FreeRTOS semaphores (~270 B of heap) created at the first
  `hil start` (after boot - no effect on the boot's stack placement). No new task: the receive and
  decode run in the console task (priority 3, core 0; stack 8 KB, the decoders use < 1 KB of it).
* The USB-serial-JTAG driver drops input when its 4 KB ring is full (no flow control in the ISR), so
  the PC sends one frame, then waits for its ack (the receive loop drains the ring at memcpy speed);
  after two losses in a row it switches to stop-and-wait chunks of 3 KB (`hilf ... <chunk>`).
  A replay frame's payload is read straight from the driver (`usb_serial_jtag_read_bytes`) after its
  header line: stdin is unbuffered newlib in CR line-ending mode, so `fgets` never reads past the
  header's `\n` (the PC never sends `\r`).
* Codecs (`tools/hil_codec_study.py`, host twin, 600 held-out LBW frames): **zlib (default)** is
  lossless, ~72-90 KB a frame (vs 614 KB raw); ROM tinfl decodes it into PSRAM in ~80 ms (the ack's
  `dec_us`).  **Measured on the board: the USB-serial-JTAG receive runs at only ~110 KB/s** (rx
  540-750 ms a frame), so a replay goes at 1.1-1.5 frames per second - a 2,000-frame LBW session
  takes 22-30 min; the pipeline itself (17 fps) waits for the USB. JPEG q95 4:4:4 is ~57 KB
  but moves the landmarks by 0.32 px (eye region 0.14 px) and the network gaze by 0.43 deg per frame
  (p90 0.87 deg) against the exact frame, without changing the mean error against the label; it also
  needs ~10 KB of internal RAM while decoding (esp_new_jpeg, opened per frame). Use jpeg only when
  the transfer, not the pipeline, limits the rate.
* The engine sees the dataset's timeline regardless of how long a frame takes to arrive or to run
  (LBW is 5 Hz with gaps; `--stride` thins any source).

## Caveats

* Frames are dropped (no result line, the PC reports the missing seq) by: `stream preview`, `bench`,
  the overheat pause, a pipeline error. Do not run those during a replay. `stream on` (the PC viewer)
  works and shows the replay with its overlay, at the usual cost on core 0.
* The camera keeps capturing in the background (its buffers are simply not used).
* The status line's fps / window averages are in dataset time during a replay.
* Alerts sound during a replay unless muted: `tools/hil_replay.py --mute` (shadow mode for the run).
* The device's `config.json` engine settings apply to the replay; `front_end.focal_scale` must match
  the frames' geometry (the PC tool's default `focal` geometry is built for the device's 0.770).

## Running it (board on COM3, Windows `%USERPROFILE%\.venvs\dashpal-win` Python)

The Windows commands run from the repository through `\\wsl$`: `pushd \\wsl$\Ubuntu\home\lurpd\dev\dashpal`
first (it maps a drive letter, so the relative paths below work).

```
# 0. without the board: the PC side against the Python mock of the device (Windows or WSL)
%USERPROFILE%\.venvs\dashpal-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --dry-run --count 50

# 1. build in WSL, flash from Windows (the hooks are in main.cpp)
cd ~/dev/dashpal/firmware/xiao_esp32s3_sense && . ~/esp/esp-idf/export.sh && idf.py -B build_reaim build
%USERPROFILE%\.venvs\dashpal-win\Scripts\python -m esptool --chip esp32s3 -p COM3 -b 921600 write-flash 0x10000 firmware/xiao_esp32s3_sense/build_reaim/dms_xiao_esp32s3_sense.bin

# 2. smoke test (20 frames: acks, img_crc match, result lines), then a held-out session (1946 frames, 457 s of dataset time)
%USERPROFILE%\.venvs\dashpal-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --port COM3 --count 20 --mute --out artifacts\hil\smoke
%USERPROFILE%\.venvs\dashpal-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --port COM3 --mute --out artifacts\hil\Subject03_1_data_device
#    interrupted?  the same command with --resume continues at the device's next_seq

# 3. the same frames through the host twin (WSL, the repository's .venv with ai_edge_litert), then the parity report
.venv/bin/python tools/hil_replay.py lbw:Subject03_1_data --host --out artifacts/hil/Subject03_1_data_host
%USERPROFILE%\.venvs\dashpal-win\Scripts\python tools\hil_replay.py --compare artifacts\hil\Subject03_1_data_device artifacts\hil\Subject03_1_data_host
```

What to check in the smoke test's `summary.json`: `results == frames`, `decoded_frame_crc_mismatch`
0 (the device decoded exactly the PC's frame), `run.send.naks` empty or rare, `device_ms_mean.rx` /
`.dec` (the console task's receive / decode per frame), `run.frames_per_wall_s` (measured 1.1-1.5:
the USB receive limits it; LBW is 5 Hz, so a session takes ~3-4x its real time).

Measured with firmware 3.2 (`docs/COMPACT_PIPELINE.md` has the table): smoke test 20 / 20 results,
0 decoded-frame CRC mismatches, no naks; Subject03_1 / 07_1 / 11_1 complete (1946 / 1426 / 2135
results, 0 CRC mismatches); against the host twin run with the board's config.json the audible
alerts are identical (same type, same frame), landmarks differ by 0.70-0.90 px (eye region
0.20-0.24 px), the network gaze by 0.57-0.81 deg, P(closed) by 0.007-0.017, the behaviour model
runs on the same frames.  Run the twin with the device's settings
(`--config-set key=value` for each config.json key) or the engine-level events diverge.
