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

What the pipeline owner must add to `main.cpp` (or its successor): **four hooks**, below. Until
they exist, `hil start` works but frames are refused with `"why":"busy"` (nobody takes them from the
slot) and the PC tool says so.

## The hooks

### 1. The frame record

```cpp
#include "hil.h"

typedef struct {
    ...
    int is_hil;             /* a replayed dataset frame, not the camera's */
    int reset_engine;       /* the back end resets the engine before this frame (a replay starts / ends) */
    hil_frame_info_t hil;   /* seq, dataset time t, first flag, rx / decode ms */
} frame_t;
static bool s_hil_was_active = false;   /* the previous frame was a replay frame */
```

### 2. The pipeline task: the replay frame replaces the camera capture

At the point where the camera frame is captured (after waiting for the back end to be idle):

```cpp
int64_t t_cap = esp_timer_get_time();
int captured;
const bool hil = hil_active();
if (hil) {
    /* no camera DMA to protect: hand the pending frame to the back end first, then wait for the next replay frame */
    if (pending) { pending->wait_ms = wait_ms; backend_submit(pending); pending = nullptr; }
    status_log_stage("waiting for a replay frame (USB)");
    if (hil_take_frame(&frames[slot].img, &frames[slot].hil, 100) != 0) continue;   /* none yet: loop again */
    t_cap = esp_timer_get_time();
    captured = 0;
} else {
    /* the existing camera path, unchanged: camera_quiet_lock / camera_xiao_capture_into / unlock, then submit pending */
}
if (captured == 0) {
    frames[slot].is_hil = hil;
    /* tracking and engine restart on a replay's first frame, and on the first camera frame after a replay */
    frames[slot].reset_engine = hil ? frames[slot].hil.first : s_hil_was_active;
    if (frames[slot].reset_engine) s_pipeline_reset_req = true;   /* -> pipeline_reset() before this frame */
    s_hil_was_active = hil;
}
...
if (!f->is_hil && serial_io_replay()) { ... }                     /* "replay on" only for camera frames */
f->t = f->is_hil ? f->hil.t : (double)esp_timer_get_time() * 1e-6;   /* the engine runs on the dataset's clock */
```

Rules behind it, for a restructured pipeline:

* While `hil_active()`, never use the camera image; `hil_take_frame()` copies the replay frame
  (614,400 bytes RGB565, high byte first - the camera's format) into the pipeline's own frame buffer
  (~12 ms PSRAM copy) and frees the slot so the console task can decode the next one meanwhile.
* Call `hil_take_frame()` with a short timeout (100 ms) and loop: the PC may pause; the pending
  frame must reach the back end **before** waiting, or the last frame of a replay would never be
  finished.
* `info.first` (the first frame after `hil start`): `pipeline_reset()` (no tracking state from the
  camera) - done above through `s_pipeline_reset_req`, which the existing loop applies before the
  frame is processed.
* The frame's engine time is `info.t` (seconds, strictly increasing within a replay, from ~0).
  Everything the back end does with `f->t` (front end, engine, status line, stream overlay) is then
  in dataset time.

### 3. The back end: engine reset, and the result line

In the back-end task, before finishing the frame:

```cpp
handle_commands(f ? f->t : hil_clock((double)esp_timer_get_time() * 1e-6));   /* the dataset clock between frames */
if (!f) continue;
if (f->reset_engine) {   /* a replay starts (dataset time from ~0) or ends (the wall clock again): a fresh trip */
    dms_core_reset(s_core);
    dms_frontend_reset(s_fe);
    s_fin.last_summary_t = f->t;
    s_fin.status_t = -1e9;
}
finish_frame(f, &s_fin);
if (s_settings.device.clips && !f->is_hil) clips_push_frame(f->fb, f->t);
```

In `finish_frame`, after `dms_core_step` / the existing `serial_io_print_frame`:

```cpp
if (f->is_hil) hil_report_frame(&f->hil, r, &out, cfg, gaze_ran, gaze, f->luma, f->sharp,
                                gaze_ran ? gaze_ms : 0.0f, (float)(t2 - t1) * 1e-3f);
```

`r` is the frame's `pipeline_result_t` (landmarks, presence, tracked, detector, timings), `gaze` /
`gaze_ran` the network's unit vector (stored convention), `luma` / `sharp` the face-box statistics
fed to the engine, `t2 - t1` the engine step time.

### 4. Keep replays out of the device's own records

```cpp
if (e->clip && dev->clips && !f->is_hil) clips_request(...);        /* no event clips of replays */
if (!f->is_hil) trip_log_event(e, -1.0);
if (!f->is_hil) trip_log_frame(&in);
if (!f->is_hil && t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); ... }
```

The exact patch against firmware 3.0's `main.cpp` (e46b757), applied and built in the HIL branch,
then reverted so the pipeline restructuring is not disturbed, is at the end of this file.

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
  lossless, ~90 KB a frame (vs 614 KB raw) - ~10 fps at 0.9 MB/s, faster than the pipeline's ~5
  fps; ROM tinfl decodes it into PSRAM (device time: the ack's `dec_us`). JPEG q95 4:4:4 is ~57 KB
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

## Running it (board on COM3, Windows `.venv-win` Python)

```
# 0. without the board: the PC side against the Python mock of the device (Windows or WSL)
.venv-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --dry-run --count 50

# 1. integrate (git apply firmware/xiao_esp32s3_sense/hil_main_cpp.patch, or the hooks above on the
#    restructured main.cpp), build in WSL, flash from Windows
cd firmware/xiao_esp32s3_sense && . ~/esp/esp-idf/export.sh && idf.py build
.venv-win\Scripts\python -m esptool --chip esp32s3 -p COM3 -b 921600 write_flash 0x10000 firmware/xiao_esp32s3_sense/build/dms_xiao_esp32s3_sense.bin

# 2. smoke test (20 frames: acks, img_crc match, result lines), then a held-out session (1946 frames, 457 s of dataset time)
.venv-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --port COM3 --count 20 --mute --out artifacts\hil\smoke
.venv-win\Scripts\python tools\hil_replay.py lbw:Subject03_1_data --port COM3 --mute --out artifacts\hil\Subject03_1_data_device
#    interrupted?  the same command with --resume continues at the device's next_seq

# 3. the same frames through the host twin (WSL, the ML venv with ai_edge_litert), then the parity report
/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-pretrain/.venv/bin/python tools/hil_replay.py lbw:Subject03_1_data --host --out artifacts/hil/Subject03_1_data_host
.venv-win\Scripts\python tools\hil_replay.py --compare artifacts\hil\Subject03_1_data_device artifacts\hil\Subject03_1_data_host
```

What to check in the smoke test's `summary.json`: `results == frames`, `decoded_frame_crc_mismatch`
0 (the device decoded exactly the PC's frame), `run.send.naks` empty or rare, `device_ms_mean.rx` /
`.dec` (the console task's receive / decode per frame), `run.frames_per_wall_s` (expected ~4-5:
the pipeline's own rate; LBW is 5 Hz, so a session replays in about real time).

## The applied patch (firmware 3.0 main.cpp)

```diff
@@ includes
 #include "gaze_worker.h"
+#include "hil.h"   /* HIL: dataset replay over USB (HIL_INTEGRATION.md) */
 #include "image_quality.h"
@@ typedef struct { ... } frame_t;
     float period_ms;        /* from the previous frame's capture to this one's */
+    int is_hil;             /* HIL: a replayed dataset frame (hil), not the camera's */
+    int reset_engine;       /* HIL: the back end resets the engine before this frame (a replay starts / ends) */
+    hil_frame_info_t hil;   /* HIL: its seq, dataset time, first flag */
 } frame_t;
@@ finish_frame: events
         serial_io_print_event(e);
-        trip_log_event(e, -1.0);
-        if (e->clip && dev->clips) clips_request(DMS_EVENT_NAMES[e->type], e->t);
+        if (!f->is_hil) trip_log_event(e, -1.0);   /* HIL: replays stay out of the trip log */
+        if (e->clip && dev->clips && !f->is_hil) clips_request(DMS_EVENT_NAMES[e->type], e->t);   /* HIL: no clips of replays */
         if (e->type == DMS_EV_CALIBRATED) alerts_play_once(SOUND_SYSTEM);
     }
-    trip_log_frame(&in);
+    if (!f->is_hil) trip_log_frame(&in);   /* HIL: replays stay out of the trip log */
     if (dev->serial_frames) {
         ...
         serial_io_print_frame(&out, cfg, &x);
     }
+    /* HIL: the replay's result line (seq, landmarks, gaze, engine state, events, timings) */
+    if (f->is_hil) hil_report_frame(&f->hil, r, &out, cfg, gaze_ran, gaze, f->luma, f->sharp, gaze_ran ? gaze_ms : 0.0f, (float)(t2 - t1) * 1e-3f);
@@ finish_frame: periodic saves
-    if (t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); st->last_summary_t = t; }
+    if (!f->is_hil && t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); st->last_summary_t = t; }   /* HIL: not of replays */
@@ backend_task
-        handle_commands(f ? f->t : (double)esp_timer_get_time() * 1e-6);
+        handle_commands(f ? f->t : hil_clock((double)esp_timer_get_time() * 1e-6));   /* HIL: the dataset clock between frames */
         if (!f) continue;
         int64_t t0 = esp_timer_get_time();
+        if (f->reset_engine) {   /* HIL: a replay starts (dataset time from ~0) or ends (the wall clock again): a fresh trip */
+            dms_core_reset(s_core);
+            dms_frontend_reset(s_fe);
+            s_fin.last_summary_t = f->t;
+            s_fin.status_t = -1e9;
+        }
         finish_frame(f, &s_fin);
-        if (s_settings.device.clips) clips_push_frame(f->fb, f->t);
+        if (s_settings.device.clips && !f->is_hil) clips_push_frame(f->fb, f->t);
@@ the pipeline (core 1)
 static frame_t s_frames[2];
+static bool s_hil_was_active = false;   /* HIL: the previous frame was a replay frame */
@@ pipeline_task: the capture
         const float wait_ms = (float)(esp_timer_get_time() - t_wait) * 1e-3f;
-        status_log_stage("camera capture");
         int64_t t_cap = esp_timer_get_time();
-        camera_quiet_lock();   /* no flash write or JPEG encode while the DMA runs (camera_xiao.h) */
-        const int captured = camera_xiao_capture_into(&frames[slot].img, esp_timer_get_time());
-        camera_quiet_unlock();
-        if (pending) {
-            pending->wait_ms = wait_ms;
-            backend_submit(pending);
-            pending = nullptr;
+        int captured;
+        /* HIL: while a replay runs, its frames replace the camera's (hil.h) */
+        const bool hil = hil_active();
+        if (hil) {
+            /* no camera DMA to protect: the pending frame goes to the back end first, then the next replay frame */
+            if (pending) {
+                pending->wait_ms = wait_ms;
+                backend_submit(pending);
+                pending = nullptr;
+            }
+            status_log_stage("waiting for a replay frame (USB)");
+            if (hil_take_frame(&frames[slot].img, &frames[slot].hil, 100) != 0) continue;   /* none yet: serve the loop again */
+            t_cap = esp_timer_get_time();
+            captured = 0;
+        } else {
+            status_log_stage("camera capture");
+            camera_quiet_lock();   /* no flash write or JPEG encode while the DMA runs (camera_xiao.h) */
+            captured = camera_xiao_capture_into(&frames[slot].img, esp_timer_get_time());
+            camera_quiet_unlock();
+            if (pending) {
+                pending->wait_ms = wait_ms;
+                backend_submit(pending);
+                pending = nullptr;
+            }
+        }
+        if (captured == 0) {
+            frames[slot].is_hil = hil ? 1 : 0;
+            /* HIL: tracking and engine restart on a replay's first frame and on the first camera frame after one */
+            frames[slot].reset_engine = hil ? frames[slot].hil.first : (s_hil_was_active ? 1 : 0);
+            if (frames[slot].reset_engine) s_pipeline_reset_req = true;
+            s_hil_was_active = hil;
         }
         if (captured != 0) {
@@ pipeline_task: the frame's time
-        if (serial_io_replay()) {
+        if (!f->is_hil && serial_io_replay()) {
             ...
-        f->t = (double)esp_timer_get_time() * 1e-6;
+        f->t = f->is_hil ? f->hil.t : (double)esp_timer_get_time() * 1e-6;   /* HIL: the engine runs on the dataset's clock */
```

The same patch as a file: `firmware/xiao_esp32s3_sense/hil_main_cpp.patch` (`git apply` on e46b757's
`main.cpp`).
