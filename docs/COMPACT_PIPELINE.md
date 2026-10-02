# Compact on-device pipeline (firmware 3.0): 0.1 fps → 5 fps

Firmware 3.0 replaces the MediaPipe Face Mesh V2 + full gaze transformer pipeline with three
compact int8 / float networks distilled for this board, and spreads the work over both cores.
Everything below was **measured on the XIAO ESP32S3 Sense** (240 MHz, OV3660) unless marked
otherwise.

## 1. Why: the old pipeline was slow on the chip, not in the stream

Firmware 2.6 with a face in view, from its own status line:

```
0.07-0.11 fps | last frame 13.5 s = camera 338 + detect 666 + crop 274 + mesh 2961 + gaze 9192 + engine 17.5 ms
```

The viewer's "one frame every 10–20 s" was the pipeline itself: the 478-point Face Mesh V2 (3.7 MB
int8) took 3 s and the float16 gaze transformer 9 s per frame.

## 2. Result

`replay on` feeds the stored test frame (a held-out LBW driver at the mount's size, 640 × 480,
`tools/make_bench_frame.py`) through the whole pipeline in place of the camera image, so the speed
with a face in view can be measured without anyone in front of the camera. The camera keeps
capturing at its own rate.

| condition | frames per second |
|---|---|
| face tracked, USB viewer closed | **5.0** |
| face tracked, USB viewer streaming 640 × 480 (~2.3 viewer fps) | **2.5** |
| face tracked, USB viewer streaming 320 × 240 (`--half`, ~2.3 viewer fps) | 4.4 |
| USB viewer's camera preview (`p`: monitoring paused, camera only; 640 × 480) | ~3.3 viewer fps |
| no face in view (the BlazeFace detector runs on every frame to find one) | 1.0 |
| firmware 2.6, face in view | 0.07–0.11 |

**The camera capture cannot overlap the models.**  The first 3.0 measurements (12.1 fps tracked,
10.6 with the viewer, the status lines below) let the camera DMA fill buffers while the models
ran.  In PSRAM DMA mode the camera's DMA then loses bytes to the models' PSRAM traffic: rows
shifted, false colours, 9 of 10 live frames with the detector running (still 2 of 10 at the
driver's slow 5.5-fps clock).  `replay on` hid it, since the pipeline then never looks at the camera image.
Flash writes (they pause PSRAM) and JPEG encodes (the viewer's, the dashcam ring's) do the same.
Since 2026-10-01 the camera still captures continuously (2 buffers, `CAMERA_GRAB_LATEST`), but the
pipeline uses only a frame that began after both cores finished their models, with the storage
writer and the encoders held off by a lock (`camera_quiet_lock`, `camera_xiao.h`), and copies it
into its own buffer at once.  The copy matters: a capture restarted from idle (the driver had no
free buffer at a VSYNC) garbles its first DMA node, the top 3 rows, and now and then shifts the
whole frame by a byte; with the camera buffer handed straight back the driver never idles.  Core 1's
landmarks still overlap core 0's back end, but every frame period now includes the capture: ~30 ms
on average to the next frame start, 60 ms readout and a ~12 ms copy.  Measured: 89 of 90 live
frames without a shifted row or false colours (the 90th: a finger on the lens), against 9 of 10
corrupted before.

Once the flash is full (the steady state after enough driving), the storage task's once-a-minute
retention pass deletes the oldest logs; LittleFS's free-space walk takes ~0.8 s of core 0 per
step, so one 10-s window a minute drops by ~1 fps (to ~11 without the viewer, ~9 with it).

The status line (every 10 s) shows where the time goes, averaged over the window (this one from
before the capture change: the camera wait is now ~100 ms):

```
status: up 154 s | 123 frames, 12.25 fps over 10 s | last frame: camera 0 + crop 14.6 + face 30.0 + eyes 22.9 ms (core 1) | gaze 64 ms (core 0) | engine 6.0 ms
        window averages: frame period 81.6 ms (core 1) = camera wait 0.1 + landmarks 69.7 + image quality 3.8 + waiting for core 0 6.5 + other 1.5 | core 0 back end 77.4 ms per frame = gaze 63.7 + engine 4.7 + outputs 9.0
```

## 3. The pipeline

```
core 1 (pipeline task)                         core 0 (back end, one frame behind)
camera (OV3660 VGA RGB565, 4 buffers)
face crop 96 x 96 along the tracked ROI         compact gaze network (gazec)        64 ms
  -> face model, int8 (478 points + presence)   front end + dms-core                 4 ms
two eye crops 64 x 32 (right eye mirrored)      buzzer / LED, stream, logs, JSON     1-7 ms
  -> eye model, int8 (16 lid + 5 iris points)
image-quality statistics
       ~75 ms per frame                                   ~77 ms per frame
```

* The back end runs frame k on core 0 while core 1 captures and runs the models on frame k+1.
  Each core needs about 75 ms per frame, so the frame period is ~80 ms.
* The BlazeFace detector (633 ms) runs only to acquire a face: the face model's presence output
  says when tracking is lost (MediaPipe's VIDEO policy, `redetect_every_n` 0).
* The eye model's points replace the face model's lid and iris points (the gaze network's most
  important inputs); its crops are two eye widths wide along the face roll.
* The crops write the models' space-to-depth int8 input directly
  (`main/glue/mp_compact.c`; its Python twin `dms/compact_pipeline.py` is bit-identical,
  `tests/test_compact_crop.py`).

### Models

| model | input | MACs | file | device time |
|---|---|---|---|---|
| face (`face_landmarks_compact.tflite`) | 96 × 96 RGB → 24 × 24 × 48 (space-to-depth 4) | 4.94 M | 309 KB int8 | 31 ms |
| eye (`eye_landmarks_compact.tflite`) | 64 × 32 RGB → 8 × 16 × 48 | 1.76 M per eye | 85 KB int8 | 9.2 ms per eye |
| gaze (`gazec_weights.bin`, `dms_core/gazec.c`) | 98 eye-region landmark tokens + an eye stream | 3.67 M | 319 KB float32 | 63 ms |
| detector (`face_detector_int8.tflite`, unchanged) | 128 × 128 | — | 217 KB int8 | 633 ms (acquisition only) |

* Face and eye models: MobileOne-style convolution nets with re-parameterizable training branches
  (fused for deployment), distilled from the mirror-averaged MediaPipe mesh on Look Both Ways
  drivers (held-out drivers 03, 07, 11, 15, 19, 23, 27 never seen in training), quantization-aware
  trained with per-channel int8 weights, outputs normalized per coordinate (`.norm` files) and
  written as int8 TFLite by `tools/tflite_int8.py`. TFLM + ESP-NN run them; the model input shape
  sets the crop size and space-to-depth block (`tflm_face_size`, `tflm_face_s2d`).
* Gaze: the research DirectGazeNet two-stream recipe (`configs/promoted.json`) shrunk to a
  32-wide one-layer face stream on the 98 eye-region tokens and a 40-wide one-layer eye stream
  (79,517 parameters, seed chosen by the sweep's validation metric). `dms_core/gazec.c` runs it
  in float32 with an inline-assembly 4 × 2 multiply-accumulate kernel, a polynomial softmax
  exponential, a GELU table and blocked attention, with its 97 KB workspace in internal RAM.
  `tests/test_gazec_parity.py`: max 0.0003° from PyTorch over 200 LBW frames.

## 4. Accuracy (held-out LBW drivers, 600 frames)

`tools/student_eval.py`: each frame is shrunk so the face is the size the XIAO's VGA camera sees
at the mount, quantized to RGB565 like the OV3660 frame, and run through the firmware's
algorithms. Gaze = mean angular error against the LBW label with the device's gaze network
(gh_s474). "Tracked" = 15 runs of 40 consecutive frames with the ROI from the pipeline's own
previous landmarks, as on the device; otherwise the ROI comes from the teacher's landmarks. Head
pose and the eye aspect ratio are compared with the teacher's (the same landmarks →
`dms.features`); "after calibration" removes each session's median offset, which the engine's
road-centre calibration absorbs.

| landmarks | gaze | gaze, tracked | head yaw / pitch / roll after calibration, tracked | eye aspect ratio, tracked |
|---|---|---|---|---|
| **compact pipeline (firmware 3.0)** | **5.96°** | **5.96°** | 0.72° / 0.94° / 0.56° | 0.019 |
| shipped MCU pipeline (2.x: int8 BlazeFace + int8 Face Mesh V2) | 6.63° | 7.19° | 0.65° / 0.86° / 0.39° | 0.018 |
| MediaPipe task graph (PC release) | 6.02° | 6.00° | 0.44° / 0.60° / 0.28° | 0.014 |
| teacher (MediaPipe mesh, mirror-averaged) | 6.06° | 6.38° | — | — |

Landmarks against the teacher (px in the 800-px LBW frame, tracked): compact all 3.1, iris 1.2,
lids 1.4; Face Mesh V2 int8 2.0, 1.9, 1.7.

The gaze error is 0.7–1.2° lower than with the 2.x pipeline: the eye model places the iris and
lids better than the full mesh, and those are the gaze network's main inputs. The face model's
other landmarks are coarser (96-px crop), so head pose after calibration is 0.1–0.2° noisier;
eye openness is unchanged.

The face model was chosen among three 96-px candidates of the same architecture (same speed):
60 epochs (gaze 5.86° / 6.01° tracked, head after calibration 0.97° / 1.08° / 0.50° tracked),
200 epochs (5.92° / 6.04°, 0.85° / 0.98° / 0.45°) and 200 epochs with the deployment loss weights
(`--deploy-weights`: the lid and iris points the eye model replaces weigh less, the eye corners,
the gaze network's other eye-region tokens and the head-pose basis more) — the shipped one,
best on tracked gaze and head yaw / pitch.  A 128-px face model (13 M MACs) was no more
accurate end to end (6.01° tracked) and would not reach 10 fps.

## 5. Where the speed came from

| change | effect |
|---|---|
| compact face + eye models instead of Face Mesh V2 (int8) | mesh 2,961 ms → face 31 + eyes 19 ms |
| compact gaze network (gazec) instead of the float16 transformer | 9,192 ms → 63 ms |
| OV3660 PLL (`APP_OV3660_PLL_MULT` 12, `PCLK_DIV` 3) and PSRAM DMA | camera 5.5 → 16.7 fps; no copy per frame |
| back end on core 0, one frame behind | the gaze network and the engine leave core 1 |
| ~~4 camera buffers (was 3)~~ | ~~waiting for a complete frame: 13 → 0.1 ms on average~~ — withdrawn: the capture then overlapped the models and the frames were corrupted (section 2); now 2 buffers, a frame captured between the models and copied out, ~107 ms |
| landmark projection in float (affine coefficients in double once) | 8.7 → 0.5 ms (no double unit on the S3) |
| image-quality statistics: luma tables, 32-bit row sums (bit-identical) | 8.5 → 3.5 ms |
| per-frame JSON line: fixed-point formatting, a writer task, the USB driver directly | 5.3 ms on the back end + 5% of core 0 → 0.3 ms |
| viewer stream: `esp_new_jpeg` (S3 SIMD) instead of `fmt2jpg`, opened per frame (its buffers take internal RAM) | 61 → 32 ms per 320 × 240 JPEG |
| viewer stream above the back end on core 0, at most 3 fps (`APP_STREAM_MAX_FPS`) | the viewer gets ~2.3 fps, the pipeline keeps 2.5 of its 5.0 (4.4 with `--half`) (on core 1, time-sliced with the models, both ran ~2× slower) |
| back end below the service tasks (console, storage, clips) | they no longer starve (the stream used to stop: no keepalive read) |

## 6. Reproduce

The training data and runs live outside the repository (`dms-student-work`); the research gaze
recipe is in the `distracted-driving-research/gaze-direct` repository.

```
# face model (96 px) and eye model
python tools/student_train.py --data $W --out $W/runs/lm_e --size 96 --epochs 200 \
    --blocks 48:1,64:2,96:1,128:2,128:1,128:2 --head-rank 96 --deploy-weights
python tools/student_train_eye.py --data $W --out $W/runs/eye_c --s2d 4 --stem 48 \
    --blocks 48:1,64:1,96:2,96:1,96:2 --final 48
# gaze network (research repo): configs/promoted.json with
#   model.token_subset=eye98 model.depth=1 model.d_model=32 model.heads=4
#   model.eye_d_model=40 model.eye_depth=1 model.eye_heads=4 model.mlp_ratio=2 train.seed=474
# export, partition, firmware
python tools/export_compact_models.py --face $W/runs/lm_e --eye $W/runs/eye_c --gaze $W/gaze/gh_s474.pt
python tools/build_models_partition.py
idf.py build && python tools/release_firmware.py
# accuracy
python tools/student_eval.py --face $W/runs/lm_e --eye $W/runs/eye_c --gaze-checkpoint $W/gaze/gh_s474.pt --frames 600 --mcu
python tools/student_eval.py --face $W/runs/lm_e --eye $W/runs/eye_c --gaze-checkpoint $W/gaze/gh_s474.pt --runs 15 --mcu
```

On the board: `replay on` / `replay off` (the stored test frame instead of the camera image),
`bench` (camera timing, crops, a profiled invoke of each model, one gaze pass; one JSON line per
measurement), and the status line every 10 s.
