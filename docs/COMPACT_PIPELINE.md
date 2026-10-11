# Compact on-device pipeline (firmware 3.2 measured, 3.3 estimated): 0.1 fps → 17.5 fps (→ ~20 estimated)

Firmware 3.0 replaced the MediaPipe Face Mesh V2 + full gaze transformer pipeline with compact
networks distilled for this board and spread the work over both cores (5 fps).  Firmware 3.1 makes
the camera capture overlap the models without corrupting frames, replaces the float gaze network
with the int8 egaze model and the BlazeFace detector with a compact int8 one, and cuts the
per-frame work on both cores: 18.5 fps with a face tracked, 13 fps while searching for one.  Firmware
3.2 adds the eye model's eye-closure head, the phone-at-ear model on core 0 and the hardware-in-the-loop
dataset replay, at 17.4–18.0 fps tracked (section below); its gaze model became esp-gaze's round-2
C3 (better with turned heads and off-axis camera placements, 17.2–17.7 fps tracked; section "Gaze
model C3"), and now the round-3 landmark models (robust to the camera mount) with the two-member
gaze ensemble R3 trained on their crops (16.9–17.9 fps tracked; section "Round 3").
Everything below was **measured on the XIAO ESP32S3 Sense** (240 MHz, OV3660) unless marked
otherwise.

## Firmware 3.3: the 20-fps pass (host evidence and estimates; NOT measured on the board)

Goal: both cores within the camera's 48-ms frame period with Bluetooth running.  The last board
measurement (3.2 with R3, before Bluetooth; status line in "Round 3" below) was core 1 56.1 ms
(camera wait 0.1 + crop 9.1 + face 31.0 + eyes 12.0 + waiting for core 0 2.1 + other 1.0) and core 0
56.0 ms (image quality 6.8 + gaze 36.6 + phone model 5.1 + engine 5.9 + outputs 1.6), 17.5 fps.
Nothing in this pass changes a model input or output: the crop and the image statistics are bit for
bit the same, and the arenas only move between memories.  The one behaviour change is the gaze
cadence (validated on the engine, below).

| change | evidence without the board | estimated effect per frame |
|---|---|---|
| crop: per-column first sums, one interleaved sample array (bit-identical) | host: 0 of 1.15 G bytes differ from the previous crop (20,000 random rectangles); xtensa gcc 14.2 -O2: 113 -> 102 instructions per interior pixel | core 1 ~-0.5 ms |
| the core-0 helper crops the lower half of the face crop (and the detector's letterbox) while core 1 crops the upper half (`mp_crop_compact_rows`, `APP_CROP_ON_BOTH_CORES`) | `tests/test_compact_crop.py`: two row ranges = the whole crop byte for byte | core 1 ~-3 ms (face crop 6.8 ms measured), core 0 ~+3.4 ms; no-face path ~-7 ms on core 1 |
| `device.gaze_every_n` 1 -> 2 (the twin and the scenario battery with it) | battery: identical pass / miss at 2-30 fps; LBW (5 fps, a harsher 2.5-Hz gaze): the same alerts with no speed / known 50 km/h, 2 fewer (one false-alarm episode) at known 30 km/h, calibration median 46.2 -> 48.4 s | core 0 ~-13.5 ms (gaze CNN ~27 ms on every 2nd frame); less PSRAM / cache contention for core 1's face model on the frames without it |
| per-frame USB JSON only while a USB host is attached (`device.serial_frames` 1; 2 = always) | - | core 0 ~-0.6 ms + the writer task, in the car |
| `log.feature_rate_hz` 10 -> 5 (Python and C) | `gen_config_header.py --check`; the engine does not read it | core 0 ~-0.1 to -0.2 ms; half the feature-log flash writes |
| image quality at step 2: each neighbour luma read once (bit-identical) | host: 24,000 random boxes, 0 differences; 10 -> 6 frame bytes and 73 -> ~54 instructions per sample | core 0 ~-1.5 to -2.5 ms (6.8 ms measured in the back end) |
| model arenas back to internal RAM after Bluetooth has started (`tflm_models_promote`) | `tests/test_fw_boot_order.py` (the order on the source) | restores 3.2's placement where Bluetooth's real use allows; the boot reserve of 40 + 48 KB with ~32 KB more static DIRAM (idf.py size: 182,267 B used) likely left the face / eye / gaze arenas in PSRAM (3.2 measured: gaze arena in PSRAM -0.8 fps; face arena internal 28.4 -> 26.2 ms) |

Bluetooth: the NimBLE host and the controller are pinned to core 0 (sdkconfig
`CONFIG_BT_NIMBLE_PINNED_TO_CORE_0`, `CONFIG_BT_CTRL_PINNED_TO_CORE_0`, started from `app_main` on core
0), as are the esp_timer task and ISR, the camera driver and every application task but the pipeline
(alerts, console, serial_out, fs_writer, stream, clip_enc, watch, ble_link, the helper); of the
application's tasks only the pipeline runs on core 1.  Not changed: the clip frame's 2 x 2 average
(its loop is already a 47-instruction zero-overhead loop without spills; anything cheaper changes the
clip image), compiler flags (no gain provable on the host), the image-quality sampling step (it would
change the quality gates' inputs).

Projected (estimate): core 1 ~49-51 ms (the landmark loop: crop ~5 + face ~29-31 + eyes ~11-12 + ~1,
no wait for core 0), core 0 ~43-45 ms: about 20 fps, bound by core 1's landmark loop, with ~3-5 ms of
headroom on core 0 for the storage writer, the clip encoder and Bluetooth.

**Check on the board** (`replay on` and a live face, Bluetooth connected): the status line's
`fps over 10 s`, `crop X + face Y + eyes Z ms (core 1; crop rows on core 0 W ms)`, the window
averages (core 1 frame period, core 0 back end), and the boot log: `Bluetooth started ... internal
RAM A -> B B free`, `tflm: <model>: arena now in internal RAM` and `[after moving model arenas to
internal RAM] free internal ...`; `bench` prints each model's arena placement and the `lmcheck`
hashes (they must not change).

## Firmware 3.2: eye-state head, phone-at-ear model, HIL replay (measured 2026-10-03/04)

| | measured on the board |
|---|---|
| face tracked (`replay on`), every model on, 3 min after the boot | **17.42–18.02 fps** in all 18 status windows |
| same, USB viewer streaming 320 × 240 (~1.9 viewer fps) | 16.77–17.52 fps |
| no face in view (live camera) | 12–13 fps on an empty scene; 9.6–12.0 when a face-like object makes the detector fire (39 % of frames in the measured scene ran the face model, which rejected it) |
| `camcheck 650 0x82` with the face tracked | 650 / 650 live frames bit-exact |
| reboots (3) | boot 2.1–2.2 s; free internal 40.7–41.1 KB after init, 38–39 KB lowest at run time |

```
status: up 203 s | 177 frames, 17.66 fps over 10 s | last frame: camera 0 + crop 8.6 + face 30.6 + eyes 12.3 ms (core 1) | gaze 13 ms (core 0) | engine 5.2 ms
        window averages: frame period 56.6 ms (core 1) = camera wait 0.9 + landmarks 54.2 + waiting for core 0 0.5 + other 1.0 | core 0 back end 32.6 ms per frame = image quality 3.8 + gaze 14.0 + phone model 4.6 + engine 6.2 + outputs 4.1 (stream 0.0, events / trip log 1.0, JSON 0.7, clip frame 2.1)
        phone-at-ear model: 12 runs in the window, crop 15.5 + model 51.2 ms per run (longest 71.9), last margin 9 (fires at 5 of 10 runs >= 32), fired 0
        face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | ... | free RAM 55 KB internal (lowest since boot 39), 2147 KB PSRAM, stack free 3308 B pipeline / 4300 B back end
```

* **Eye-state head** (esp-eyestate `eye_landmarks_compact.tflite`, 43 outputs, `.norm` unchanged):
  both eye-model call sites (core 1's right eye, core 0's left-eye task) read output[42], P(closed)
  = sigmoid(2 × out), carried per eye in `pipeline_result_t.closed_p` (NaN = unknown) and set as
  `dms_input_t.closed_p_r / _l` after the front end, before `dms_core_step`.  Same invoke time
  (9.34 ms per eye); on the bench frame (eyes open) P = 0.006 / 0.005 at detection, 0.03 / 0.02
  tracked.  The face model's landmarks are unchanged; the iris points move ~0.2 px (new weights).
* **Phone-at-ear model** (esp-behavior `behavior_int8.tflite`, 5.5 M MACs, PSRAM arena 89 KB,
  weights copied to PSRAM): on the back end, at most once per 800 ms of engine time and only with a
  face, on that frame's buffer and its tracking ROI; strict margin 32 (`device.behavior_margin_q`)
  and esp-behavior's 5-of-10 rule give the engine's `phone_handheld` input -> `PHONE_HANDHELD`
  (tier 1, the "unsafe behaviour" rhythm).  Isolated (bench) 12.9 ms crop + 28.3 ms invoke; live
  ~16 + 51–55 ms per run (PSRAM / cache contention with core 1 and the left-eye task's preemption),
  4.6–5.0 ms per frame on average.  esp-behavior's reference crop took 25.9 ms and cost ~1 fps;
  `bhv_preproc_fast.c` (two 256-entry gray tables, no per-sample bounds test inside the frame) is
  bit-exact with it (host test on random frames / ROIs, and `bench`).  The bench frame's phone_ear
  margin is 12 (host LiteRT: 11): well below the strict 32, but at the balanced 12 - use balanced
  only after a shadow-mode check.
* **Free-space walk**: LittleFS's `lfs_fs_size` walk took 3.5–6.3 s on the board's nearly full
  flash with the flash cache off, once a minute: one 10-s window a minute fell to 14.0–15.4 fps.
  It now runs after a boot-time pass that makes room for the trip's feature ring, then only when the
  writes could have used the remaining headroom (at most every 15 min).
* **Internal RAM is on a knife edge**: 16 bytes of new internal `.bss` moved the egaze arena (29 KB)
  out of internal RAM at boot (egaze 13.8 -> 15.5 ms).  New statics go to PSRAM (`EXT_RAM_BSS_ATTR`).

### Gaze model C3 (esp-gaze round 2, measured 2026-10-04)

The gaze model is now esp-gaze's round-2 model **C3**: the same 858,880-MAC int8 eye CNN (new
weights, output quantization 0.019580 / −6, read from the tensor and checked against the head
blob at boot) and a **joint** float head (each eye's MLP sees both eyes' embeddings and
features: 2 × 5.3 k MACs, 21.5 KB, copied to PSRAM at boot — read in place from the flash it cost
~0.5 ms a frame and ~0.2 fps).  Only the two model files and `egaze.c` / `egaze.h` changed;
round 1's F2 is kept for rollback (`models/*_f2.*`).

Accuracy (esp-gaze REPORT_ROUND2.md, held-out LBW drivers, every tracked frame, device-exact crops):

| | F2 (3.1–3.2) | **C3** |
|---|---:|---:|
| all frames (n 35,246) | 5.21° | **5.15°** |
| standard 600-frame protocol (gazec 5.96°) | 5.33° | **5.22°** |
| \|head yaw\| 0–10 / 10–20 / 20–30 / > 30 | 4.68 / 6.33 / 8.10 / 12.80° | 4.69 / 6.12 / 7.81 / **11.44°** |
| label-valid, large eye-in-head (25–45°) | 8.96° | 8.30° |
| synthetic camera-placement grid (az ±50°, el −20…+40°): mean / worst cell | 21.3 / 45.0° | **9.75 / 18.8°** |
| Columbia real cameras P−30 / −15 / 0 / +15 / +30 (11 unseen subjects) | 14.70 / 7.37 / 3.06* / 4.53 / 12.17° | 8.65 / 7.12 / 5.92 / 5.19 / 6.11° |
| 100-Driver look-down AUC (guardrail) | 0.978 | 0.970 |

(*F2 trained on these subjects' frontal images.)  esp-gaze's hard target, < 7° on every LBW bin,
is not met: |head yaw| > 30° is 11.4° (11 % of those frames carry implausible labels, see the
report).  The gain is in turned heads and, above all, camera placement: F2's error grew with the
camera's elevation (43.9° at +40°), C3 stays at 8.2–10.8° on every elevation row.

On the board (`replay on`, every model on, after a reboot without `bench`):

| | F2 (3.2) | C3 |
|---|---|---|
| tracked fps, 15 status windows | 17.42–18.02 | **17.21–17.73** (mean 17.47; one window 16.91) |
| gaze on core 0, window average | 13.8–14.3 ms | 14.4–14.6 ms |
| `bench` gaze (both eye invokes + head) | 10.66 ms | 10.76 ms (eye CNN 4.52 ms per invoke, internal arena) |
| egaze arena | 29 KB internal | 29 KB internal (unchanged) |
| free internal RAM after init / lowest since boot | 40.7 KB / 39 KB | 40.7 KB / 39 KB |
| `camcheck 300 0x82` with the face tracked | — | 300 / 300 bit-exact, 0 corrupted |
| `bench` lmcheck hashes | 7b308ae1 a0d72c07 169f07dd | identical |
| replay-frame gaze vs host (LiteRT reference kernels + Python twin) | 8.5e-7° | 2.3e-6° |

```
status: up 73 s | 177 frames, 17.70 fps over 10 s | last frame: camera 0 + crop 8.9 + face 30.7 + eyes 12.5 ms (core 1) | gaze 13 ms (core 0) | engine 5.4 ms
        window averages: frame period 56.5 ms (core 1) = camera wait 0.4 + landmarks 54.9 + waiting for core 0 0.2 + other 1.0 | core 0 back end 33.4 ms per frame = image quality 4.0 + gaze 14.5 + phone model 4.8 + engine 5.8 + outputs 4.3 (stream 0.0, events / trip log 0.8, JSON 0.8, clip frame 2.3)
        face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | ... | free RAM 55 KB internal (lowest since boot 39), 2126 KB PSRAM, stack free 3308 B pipeline / 4220 B back end
gaze: egaze: int8 eye CNN (32-value embedding per eye, scale 0.0195804, zero point -6) + joint float head (8 features, 64 hidden) on core 0
```

HIL (board's demo config.json, host twin with the same settings), C3 vs F2:

| session | gaze error vs label, raw (after the centre offset) | device vs host | ready after the face | audible alerts |
|---|---|---|---|---|
| Subject03_1, board | **5.10° (3.86°)**; F2 4.82° (3.92°) | host 5.10° (3.87°); network gaze diff 0.83° (F2 0.62°), engine gaze 0.60°, zone agreement 99.2 %, 1946 / 1946 frames, 0 CRC mismatches | 29.4 s (host 30.4), as F2 | none (= host, = F2) |
| Subject07_1, host twin | 4.80° (4.48°); F2 4.77° (4.25°) | — | 60.4 s, as F2 | LONG_GLANCE at 342.47 s, as F2 |
| Subject11_1, host twin | 6.36° (4.85°); F2 6.00° (5.08°) | — | 29.2 s, as F2 | LONG_GLANCE at 97.0 and 408.2 s, both on labelled off-road gaze (F2: 408.2 and 444.47 s; it missed the labelled off-road glance at 95.4–97.4 s) |

On these three sessions C3's raw error is 0.03–0.36° higher than F2's, mostly a constant offset
(Subject03_1: yaw / pitch bias −0.9 / +3.1° vs F2 −0.4 / +2.7°) that the road-centre calibration
removes; after it C3 is 3.86 / 4.48 / 4.85° against F2's 3.92 / 4.25 / 5.08°.  The device / host
network-gaze difference grows from 0.62 to 0.83°: the landmarks (and so the eye crops) differ by
the same ~0.9 px as before (quantization steps, below), and the joint head feeds each eye's
difference into both eyes' outputs; on identical inputs the device matches the host to 2.3e-6°.

### Round 3: landmark models for any camera mount + gaze ensemble R3 (measured 2026-10-04)

Two drop-in model rounds, integrated together because R3 was trained on the new landmark models'
crops (it must ship with them; C3 learned the old face model's head-pitch bias).

**Landmark models** (repository `esp-landmarks`, REPORT.md / INTEGRATION.md there): face F_sc and
eye E_fin2 replace lm_e / es_g with the same architectures, MACs, tensor interfaces and
byte-identical `.norm` files, so no C changed.  They were trained with re-rendered views of the
LBW drivers at other camera mounts (azimuth ±55°, elevation −25…+40°) labelled by the MediaPipe
teacher, and with the ROI errors the device's own tracking produces; the face model now reports a
lost face when the tracked ROI has slid off it (the detector re-acquires instead of the tracker
drifting onto the cheek).  The eye-closed logit was re-calibrated (a −0.307 bias shift) so the
firmware's P(closed) thresholds keep their meaning.  Held-out, device-faithful, tracked, int8:

| | lm_e + es_g (3.2) | **F_sc + E_fin2** |
|---|---:|---:|
| LBW \|head yaw\| > 30° (881 frames): an eye rect off the eye, any / both eyes | 21.6 / 6.1 % | **12.6 / 1.1 %** |
| ... face lost / landmark error / head yaw error | 2.7 % / 6.81 px / 3.53° | **0.6 % / 4.24 px / 2.57°** |
| LBW \|head yaw\| 20–30°: an eye rect off the eye | 3.2 % | **0.4 %** |
| LBW \|head yaw\| 0–10° (28,750 frames): landmarks / eye corners px, head pitch error | 2.27 / 1.92 px, 2.20° | 2.34 / **1.87** px, **2.06°** |
| camera-placement grid (29,260 renders): face lost / a visible eye's rect off the eye | 20.3 / 25.8 % | **1.8 / 7.4 %** |
| ... head pitch error (worst elevation +40°: face lost / pitch error) | 10.2° (56 % / 27.0°) | **3.3° (3.2 % / 4.9°)** |
| eye state, 100-Driver held-out persons: closed vs looking-down AUC day / night | 0.9835 / 0.877 | 0.9837 / **0.904** |
| ... closed recall / looking-down false closure at P ≥ 0.40, day | 77.8 / 1.74 % | 76.5 / 1.32 % |

**Gaze model R3** (esp-gaze 96c7fd9, REPORT_ROUND3.md): two C3-recipe members (seeds 0 and 1)
retrained on the new front end's crops, exported as ONE int8 graph — both eye CNNs on the same
input, ending in a CONCATENATION: 64 int8 values per eye (scale 0.018220, zero point 1), 1.72 M
MACs per invoke — plus a version-3 head blob (two joint heads, 43 KB); `egaze.c` averages the
members' unit gazes.  `gaze_worker.c`, `main.cpp` and the resolver did not change.  Held-out LBW,
every tracked frame:

| | C3 (3.2, old landmarks) | C3 on the new landmarks | single member | **R3** |
|---|---:|---:|---:|---:|
| all frames (n 35,246 / 35,288) | 5.15° | 5.19° | 5.22° | **5.11°** |
| \|head yaw\| 0–10 / 10–20 / 20–30 / > 30 | 4.69 / 6.12 / 7.81 / 11.44° | 4.73 / 6.10 / 7.85 / 11.66° | 4.74 / 6.24 / 8.25 / 11.40° | 4.63 / 6.14 / 7.95 / **11.28°** |
| pre-registered label-quality protocol (c): all / \|yaw\| 20–30 / > 30 | 4.89 / 7.06 / 8.66° | 4.91 / 7.06 / 8.52° | 4.95 / 7.62 / 8.48° | **4.84** / 7.28 / **8.17°** |
| label-valid, total rotation large (25–45°) | 8.30° | 8.21° | 8.48° | **8.14°** |
| camera-placement grid: mean / worst cell | 9.75 / 18.8° | 10.40 / 22.2° | — | **8.94 / 15.4°** |
| Columbia real cameras P−30 / −15 / 0 / +15 / +30 (all) | 8.64 / 7.16 / 5.92 / 5.19 / 6.11 (6.64°) | (6.35°) | — | **7.23 / 5.40 / 5.36 / 4.90 / 5.70 (5.72°)** |
| 100-Driver look-down / texting AUC (unseen drivers) | 0.970 / 0.824 | 0.971 / 0.842 | — | **0.979 / 0.856** |

esp-gaze's hard target (< 7° in every bin) is still not met: |head yaw| 20–30° (7.95°, protocol
(c) 7.28°) and > 30° (11.28°, (c) 8.17°) stay above it; the report attributes what remains to
labels that disagree systematically with the visible eye at turned heads, censored driver-left
labels, a ~50-ms label lag at 20–40°/s head motion, and seed variance.  The gain is in turned heads,
camera placement and unseen cameras; the single member (fallback, C3's cost) is worse than the
ensemble at |yaw| 20–30° (8.25 vs 7.95°) and overall.

**On the board** (`replay on`, every model on, after a reboot, 3.5 min; status lines below):

| | C3 (3.2) | R3, gaze arena all in PSRAM | **R3 as shipped (split arena)** |
|---|---|---|---|
| tracked fps, 10-s status windows | 17.21–17.73 (mean 17.47) | 15.84–16.99 (mean 16.69) | **16.87–17.91 (mean 17.47, 20 windows)** |
| `bench` gaze (both eye invokes + heads) | 10.76 ms | 23.32 ms (10.60 per invoke) | 22.03 ms (10.01 per invoke) |
| gaze on core 0 in the running pipeline, without / with the left-eye job's preemption | ~14 ms | ~29 ms | ~27 / ~41 ms (mean 36.3) |
| core 0 back end per frame (incl. the left-eye job) | 33.4 ms (idle ~40 %) | 58–59 ms (saturated) | 55.4–56.4 ms (saturated) |
| core 1: frame period / landmarks (face model) | 56.5 / 54.9 ms (30.7) | 58.9–62.7 / 53.4–55.1 ms (32.0) | 55.8–59.3 / 52.8–55.1 ms (32.3) |
| gaze CNN arena | 29 KB internal | 43 KB PSRAM | 24 KB activations + scratch internal + 17 KB persistent PSRAM |
| free internal RAM after init / lowest since boot | 40.7 / 39 KB | 71 / 68 KB | 46.4 / 44 KB |
| `camcheck 300 0x82` with the face tracked | 300 / 300 bit-exact | — | **300 / 300 bit-exact, 0 corrupted** |
| USB viewer streaming `--half`: pipeline / viewer fps | 16.8–17.5 / ~1.9 | — | 16.07–17.92 / **0.09** |
| no face in view (live camera, empty scene) | 9.6–13 | — | 12.96–13.15 |

```
status: up 83 s | 179 frames, 17.83 fps over 10 s | last frame: camera 0 + crop 9.1 + face 31.0 + eyes 12.0 ms (core 1) | gaze 41 ms (core 0) | engine 5.0 ms
        window averages: frame period 56.1 ms (core 1) = camera wait 0.1 + landmarks 52.9 + waiting for core 0 2.1 + other 1.0 | core 0 back end 56.0 ms per frame = image quality 6.8 + gaze 36.6 + phone model 5.1 + engine 5.9 + outputs 1.6 (stream 0.0, events / trip log 0.7, JSON 0.6, clip frame 0.0)
        face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | gaze yaw 0.3 pitch 1.8, zone ROAD_CENTRE | calibration CALIBRATED 100% | ... | free RAM 61 KB internal (lowest since boot 44), 2039 KB PSRAM, stack free 3548 B pipeline / 4236 B back end
tflm: egaze_eye_int8.tflite: split arena, activations + scratch 24 KB in internal RAM (24176 bytes used) + persistent 17 KB in PSRAM (16412 used), input 8 x 16 x 48 int8
gaze: egaze: int8 eye CNN x 2 (64-value embedding per eye, scale 0.0182205, zero point 1) + joint float head x 2 (8 features, 64 hidden) on core 0
```

* **Core 0 is now the bottleneck**, level with core 1: the gaze costs ~27 ms a frame (twice C3's
  MACs, a PSRAM-resident 85 KB of weights and the 43 KB head) and the back end has no idle time.
  The first R3 build (whole arena in PSRAM: R3's 43 KB arena no longer fits the internal block C3's
  29 KB used) ran 15.8–17.0 fps.  **Split arena** (`tflm_models.cc` `build_split`): when a model's
  arena does not fit in internal RAM, its non-persistent part (activations + ESP-NN scratch, the
  per-invoke working set) goes to internal RAM and the persistent part (tensor structs,
  quantization parameters) to PSRAM; only the gaze model opts in.  `bench` gains 0.6 ms per invoke,
  the running back end ~3 ms a frame (less PSRAM traffic for everything else on core 0), and the
  frame rate returns to C3's (A/B on the same models, same day).
* Predicted gaze cost (esp-gaze) was 18–20 ms a frame; measured 22 ms isolated (`bench`), ~27 ms
  in the pipeline.
* **Viewer**: the stream encodes only in core 0's idle time, which R3 leaves none of: while
  monitoring, the `view` window updates about once every 10 s (the pipeline keeps ≥ 16 fps).
  `view --preview` (monitoring paused) is unaffected (10.2 viewer fps at 320 × 240, monitoring back
  at 17.5 fps once it stops) and remains the way to aim the mount.  A
  priority boost for a starved encode was tried and dropped (0.17 viewer fps, the encode is
  fmt2jpg: esp_new_jpeg needs ~64 KB of free internal RAM, which neither 3.2 nor R3 leave).  The
  single-member fallback would give core 0 back ~10 ms a frame (C3's cost) at the accuracy above.
* **Parity on the replay frame**: the landmarks are new (`lmcheck` hashes 3b93b0a9 / f46c7116 /
  dc0d3ab1, were 7b308ae1 / a0d72c07 / 169f07dd); P(closed) 0.009 / 0.012 at detection, 0.012–0.025
  tracked (eyes open); the device gaze equals the host reference (LiteRT reference int8 kernels on
  the device's crops + esp-gaze's Python twin with the v3 head) to **1.5e-6°** (the two members
  differ by 0.25° on this frame).
* Rollback: C3 = `models/egaze_eye_int8_c3.tflite` + `egaze_head_c3.bin` together with the old
  landmark models `models/*_lmold.tflite` (copy them over the partition names, rebuild the models
  partition; `egaze.c` reads head versions 1–3).  The single-member fallback is
  `dms-student-work/esp_gaze/r3/fin_lm3_s0` (same interface as C3, new landmark models).

HIL (board's demo config.json, host twin with the same settings), R3 + new landmarks vs C3:

| session | gaze error vs label, raw (after the centre offset) | device vs host | ready after the face | audible alerts |
|---|---|---|---|---|
| Subject03_1, board | **4.49° (3.74°)**; C3 5.10° (3.86°) | host 4.50° (3.75°); network gaze diff 0.66° (C3 0.83°), engine gaze 0.47°, landmarks 0.98 / 0.27 px (all / eye region), zone agreement 99.1 %, every event on the same frame (14), 1946 / 1946 frames | 32.2 s (= host; C3 29.4 s) | LONG_GLANCE at 48.6 s on the labelled off-road glance at 45.6–48.0 s that C3 missed (= host) |
| Subject07_1, host twin | 4.92° (4.36°); C3 4.80° (4.48°) | — | 60.4 s, as C3 | LONG_GLANCE at 342.27 s (labelled off-road), C3 at 342.47 s |
| Subject11_1, board | 6.92° (4.94°); C3 (host) 6.36° (4.85°) | host 6.91° (4.93°); network gaze diff 0.71°, engine gaze 0.52°, landmarks 0.79 / 0.22 px, zone agreement 99.2 %, every event on the same frame (17), 2135 / 2135 frames | 29.2 s (= host, = C3) | LONG_GLANCE at 97.0, 408.4 and 444.47 s, all on labelled off-road gaze, + REPEATED_DISTRACTION (= host; C3: 97.0 and 408.2 s) |

On Subject03_1 R3 removes most of C3's constant pitch offset (yaw / pitch bias −0.9 / +2.3° vs
−0.9 / +3.1°): raw 5.10 → 4.49°, after the road-centre offset 3.86 → 3.74°.  Subject07_1 (host
twin) / 11_1 (board) read 4.92 / 6.92° raw (C3 4.80 / 6.36°) and 4.36 / 4.94° after the offset (C3
4.48 / 4.85°); Subject11_1's larger raw error is a bigger pitch bias (−4.6 vs −3.8°) the calibration
removes.  Every audible alert on the three sessions falls on labelled off-road gaze, and R3 alerts
on each of the 4 labelled off-road glances of ≥ 2 s (C3: 3 of 4, it missed Subject03_1's); the extra
Subject11_1 alerts are a third LONG_GLANCE (444.47 s, labelled off-road) and the REPEATED_DISTRACTION
it completes.  Readiness is unchanged
on 07 / 11, 2.8 s later on 03.  The device / host network-gaze difference falls from 0.83 to 0.66°
(the landmarks still differ by single int8 output steps, ~1 px, as before).

### HIL dataset replay on the board (3 held-out LBW sessions, firmware 3.2 with F2)

The board replays dataset video through its own pipeline (`HIL_INTEGRATION.md`); the host twin
(`tools/hil_twin.py`: LiteRT models + the device's own C) runs the same frames with the board's
config.json (the demo settings: collect 15 s, 2-s buffer, 5-s warm-up).

| session | frames | device = host frames decoded | landmarks device vs host (all / eye region) | network gaze diff | P(closed) diff | zone / cal / closed agreement | gaze error vs label, device / host (after the centre offset) | ready after the face | audible alerts (device = host) |
|---|---|---|---|---|---|---|---|---|---|
| Subject03_1 | 1946 | 1946 / 0 CRC mismatches | 0.90 / 0.24 px | 0.62° | 0.007 | 98.6 / 99.7 / 100 % | 4.82 / 4.81° (3.92 / 3.92) | 29.4 s (host 30.4) | none |
| Subject07_1 | 1426 | 1426 / 0 | 0.70 / 0.20 px | 0.81° | 0.007 | 98.6 / 100 / 99.9 % | 4.80 / 4.77° (4.25 / 4.25) | 60.4 s, first frame after a 24-s recording gap (host 60.4) | LONG_GLANCE at 342.47 s (labelled gaze off the road) |
| Subject11_1 | 2135 | 2135 / 0 | 0.75 / 0.22 px | 0.57° | 0.017 | 99.0 / 99.9 / 99.8 % | 6.00 / 6.00° (5.07 / 5.08) | 28.8 s (host 29.2) | LONG_GLANCE at 408.20 s and 444.47 s (both labelled off-road) |

The landmarks agree exactly on a detection frame and drift apart by ~0.5 px per point under
tracking: one output step of the face model is ~0.76 crop px (~2.6 frame px on some points), and
LiteRT and ESP-NN round some outputs one step apart; the tracked ROI then carries it on.  The
phone model ran on the same frames on both (425 / 317 / 460 runs, margins within 2–4 steps on
average) and never fired.  The final firmware reproduced the earlier device run bit for bit on its
first 300 frames (landmarks, gaze, P(closed), behaviour runs, events).  The replay itself is
limited by the USB-serial-JTAG receive rate (~110 KB/s): 1.1–1.5 frames per second.

## 1. Why: the old pipeline was slow on the chip, not in the stream

Firmware 2.6 with a face in view, from its own status line:

```
0.07-0.11 fps | last frame 13.5 s = camera 338 + detect 666 + crop 274 + mesh 2961 + gaze 9192 + engine 17.5 ms
```

The viewer's "one frame every 10–20 s" was the pipeline itself: the 478-point Face Mesh V2 (3.7 MB
int8) took 3 s and the float16 gaze transformer 9 s per frame.

## 2. Result (firmware 3.1)

`replay on` feeds the stored test frame (a held-out LBW driver at the mount's size, 640 × 480,
`tools/make_bench_frame.py`) through the whole pipeline in place of the camera image, so the speed
with a face in view can be measured without anyone in front of the camera.  The camera keeps
capturing at full rate meanwhile (its DMA, copies and buffers load the chip exactly as with live
frames); `camcheck` (below) checks the live frames' integrity under that load.

| condition (status-line 10-s windows) | frames per second |
|---|---|
| face tracked, egaze gaze every frame, viewer closed | **18.5–18.7** |
| face tracked, USB viewer streaming 320 × 240 (~2.5 viewer fps) | 17.4–17.9 |
| face tracked, USB viewer streaming 640 × 480 (~0.5–1 viewer fps) | 16.4–18.1 |
| no face in view (the compact detector runs on every frame) | 13.1 |
| firmware 3.0: tracked / no face | 5.0 / 1.2 (with ~37 % corrupted live frames, below) |

```
status: up 42 s | 187 frames, 18.69 fps over 10 s | last frame: camera 0 + crop 8.7 + face 29.3 + eyes 11.3 ms (core 1) | gaze 14 ms (core 0) | engine 4.9 ms
        window averages: frame period 53.5 ms (core 1) = camera wait 0.4 + landmarks 52.2 + waiting for core 0 0.0 + other 0.9 | core 0 back end 26.3 ms per frame = image quality 3.8 + gaze 14.1 + engine 5.0 + outputs 3.4 (stream 0.0, events / trip log 0.6, JSON 0.6, clip frame 2.0)
        camera frames dropped since boot: 33 copy task stalled, 0 copy overtaken, 2 wrong size; 0 captures waited for a free buffer
        face yes, tracked (presence 1.00) | TRACKING (face and eyes readable) | gaze yaw -0.5 pitch 2.7, zone ROAD_CENTRE | calibration CALIBRATED 100% | sound none | LED short blink every 2 s = monitoring | 57.3 C | free RAM 54 KB internal (lowest since boot 38), 2459 KB PSRAM, stack free 3468 B pipeline / 4364 B back end
```

Core 1 is the bottleneck at ~53 ms per frame (face crop 7 + face model 26–30 + eye crop 1.3 +
right-eye model 8.4 + waiting for the left eye ~1 + projections); core 0 needs ~27 ms (image
quality 3.8, egaze 14, engine 5, outputs 3.5) plus the left-eye job (~10 ms, its own task) and the
camera copies' interrupts, so it has ~40 % idle time (the storage writer, the clip encoder and the
viewer stream use it).  The sensor delivers a frame every 48 ms, so the pipeline always finds a
fresh one.  Once a minute, when the flash is full, the storage task's LittleFS space walk shares
core 0 for ~1 s; it now runs below the back end.

### Camera integrity

`camcheck N [pattern]` (camcheck.h) switches the OV3660 to a digital test pattern and compares
each of the next N live frames the pipeline gets with a reference, pixel by pixel, while all models
run.  Default pattern 0x82, a coloured checkerboard that varies along x and y and repeats bit for
bit (any lost byte, shifted row or substituted ring half shows).

| firmware / mode | frames | corrupted |
|---|---|---|
| 3.0 (PSRAM DMA, quiet-window capture), `replay on` | 200 | **74** (rows shifted from some row on, false colours) |
| 3.0, live (detector running) | 38 | 5 |
| 3.1, 0x88 / 0x8C / 0x82 patterns, `replay on`, viewer on / off, egaze / gaze stand-in | 400 + 500 + 400 + 400 + 400 | **0** (0x82: 400 of 400 bit-exact) |
| 3.1, live with the detector and the 640 × 480 viewer streaming | 120 | **0** |

(One 0x88 run flagged 2 of 400 frames with up to 56 levels of difference spread over all rows:
that pattern's colour gradient carries ±32 of ISP noise; a byte loss differs by ~250, and the
bit-exact 0x82 pattern under the same load showed nothing.)

### How the capture works now

* `CONFIG_CAMERA_PSRAM_DMA` is off: the LCD_CAM DMA writes a 30 KB ring in internal RAM (two
  12-line halves), and the driver's copy task (core 0, priority 23) moves each half into the PSRAM
  frame buffer **with the GDMA** (async memcpy, 64-byte bursts): the CPU stays free and the 600 KB
  a frame no longer streams through the 64 KB data cache both cores share (a CPU memcpy slowed the
  face model by ~15 %).  The frame buffer's cache lines are invalidated when it is handed out.
* The project carries a patched copy of esp32-camera 2.1.7 (`firmware/xiao_esp32s3_sense/
  components/esp32-camera`, changes marked `DMS patch`): GRAB_LATEST keeps **one** completed
  frame waiting (a newer one replaces it and frees its buffer at once), so with 5 buffers the
  pipeline (1) and the back end (up to 2) hold frames and the driver always has one to capture
  into; a copy the DMA overtook (the camera ISR, now in IRAM, flags an EOF that finds the copy
  still running) or that stalled (a flash write keeps the cache off) drops the frame instead of
  delivering a garbled one; drop counters on the status line.  The ROM printf in the ISR's
  overflow path was removed (it tripped the interrupt watchdog).
* No more `camera_quiet_lock`: flash writes and JPEG encodes run whenever they like.
* OV3660 PLL ×15 / PCLK ÷3: 48 ms per VGA frame (20.8 fps); ×15 dropped frames with the old PSRAM
  DMA, it is clean with the internal ring.

## 3. The pipeline

```
camera (OV3660 VGA RGB565, 20.8 fps, 5 buffers, the newest frame waits)
core 1 (pipeline task, prio 5)                       core 0
face crop 96 x 96 along the tracked ROI  7 ms
  -> face model, int8, arena internal   26-30 ms
two eye crops 64 x 32 (right mirrored)              left eye: crop + eye model (2nd
  -> right eye model, int8, internal     ~10 ms  ||  interpreter, task prio 6)   ~10 ms
(frame k+1)                                         back end on frame k (prio 2, queue of 2):
                                                    image quality 4, egaze gaze 14 (int8 CNN on
                                                    both crops + head), front end + engine 5,
                                                    buzzer / LED, stream, logs, JSON   ~27 ms
```

* The back end runs frame k while core 1 runs frame k+1; up to two frames queue for it, so a slow
  back-end frame (a flash space walk) does not hold core 1 up.
* The two eye models overlap: core 1 runs the right eye, a task on core 0 the left one with a
  second interpreter of the same model.  ESP-NN keeps its kernels' scratch pointers in globals; the
  project's copy (`components/esp-nn`, `DMS patch`) makes them per task (TLS), which any TFLM
  model running on core 0 while core 1 runs another needs (the egaze CNN does).  Results are bit
  for bit the same as one after the other (`bench` lmcheck hashes).
* The compact detector (`face_detector_compact.tflite`, fully int8, 55 ms) runs only to acquire a
  face: the face model's presence output says when tracking is lost (MediaPipe's VIDEO policy,
  `redetect_every_n` 0).  With the old BlazeFace int8 detector in the partition instead, the
  firmware uses that (633 ms).
* The eye model's points replace the face model's lid and iris points; its crops are two eye
  widths wide along the face roll.  The same two int8 crops feed egaze.
* The crops write the models' space-to-depth int8 input directly
  (`main/glue/mp_compact.c`; its Python twin `dms/compact_pipeline.py` is bit-identical,
  `tests/test_compact_crop.py`).  3.1 evaluates the bilinear sum with two 16-bit lanes per word
  (the top and bottom row of a column packed) and skips the bounds test for rows inside the frame:
  face crop 10.3 → 6.8 ms, eye crop 2.07 → 1.3 ms, identical output.

### Models

| model | input | MACs | file | device time |
|---|---|---|---|---|
| face (`face_landmarks_compact.tflite`, round 3: esp-landmarks F_sc) | 96 × 96 RGB → 24 × 24 × 48 (space-to-depth 4) | 4.94 M | 309 KB int8 | 26.2 ms (arena internal; 28.4 in PSRAM) |
| eye (`eye_landmarks_compact.tflite`, round 3: E_fin2, 21 points + the eye-closed logit) | 64 × 32 RGB → 8 × 16 × 48 | 1.76 M per eye | 85 KB int8 | 9.3 ms per eye (arena in PSRAM: the 37 KB arena does not fit beside the face arena; 8.4 internal) |
| gaze: egaze eye CNNs (`egaze_eye_int8.tflite`, two members in one graph) + two joint heads (`egaze_head.bin` v3, `main/egaze.c`), round-3 model R3 | the two eye crops (as the eye model) + eye rays + head rotation from non-eye landmarks | 1.72 M per eye + 4 × 5.3 k float | 131 KB int8 + 43 KB float32 (head copied to PSRAM) | 10.0 ms per eye (split arena); 22.0 ms for both eyes + heads (`bench`), ~27 ms per frame on core 0 in the running pipeline (C3: 0.86 M, 4.5 ms per eye, 14.5 ms per frame) |
| detector (`face_detector_compact.tflite` + `.norm`, `main/glue/det_compact.c`) | 128 × 128 letterbox → 32 × 32 × 48 (space-to-depth 4) | 9.73 M | 99 KB int8 | 55.1 ms + crop 14.5 ms (acquisition only) |
| (3.0) gaze `gazec_weights.bin`, `dms_core/gazec.c` | 98 eye-region landmark tokens + an eye stream | 3.67 M | 319 KB float32 | 63 ms (internal workspace), 92 ms (PSRAM) — removed in 3.1 |
| (3.0) detector `face_detector_int8.tflite` | 128 × 128 | — | 217 KB int8 | 633 ms — still used when the compact one is absent |

* egaze (repository `esp-gaze`, INTEGRATION.md / REPORT.md / REPORT_ROUND2.md / REPORT_ROUND3.md
  there): the round-3 ensemble R3 scores 5.11° on every tracked frame of the held-out LBW drivers
  (35,288 frames; C3 5.15°, round 1's F2 5.21°); C3 scored 5.22° on the standard 600-frame protocol
  (F2 5.33°, gazec 5.96°); see the C3 and Round 3 sections above for the turned-head bins and camera
  placement.  Device parity: on the replay frame the firmware's gaze (TFLM + ESP-NN eye CNN,
  `egaze.c` heads and geometry) equals the host reference (LiteRT reference int8 kernels + the
  Python twin) to 1.5e-6° (C3 2.3e-6°, F2 8.5e-7°; `bench` prints the gaze and its inputs).
  `APP_FOCAL_SCALE` 0.770 is still the OV2640 66° lens value; egaze's output rotates with the eye
  ray, so the OV3660 module's real fx / W should be measured (fx = x_px · Z / w).
* The compact detector (repository `esp-eyestate`): same anchors, score threshold, NMS and
  un-letterbox as BlazeFace; its letterbox goes through `mp_crop_compact` (the sampling it was
  trained on).
* Face and eye models: MobileOne-style convolution nets with re-parameterizable training branches
  (fused for deployment), distilled from the mirror-averaged MediaPipe mesh on Look Both Ways
  drivers (held-out drivers 03, 07, 11, 15, 19, 23, 27 never seen in training), quantization-aware
  trained with per-channel int8 weights, outputs normalized per coordinate (`.norm` files) and
  written as int8 TFLite by `tools/tflite_int8.py`. TFLM + ESP-NN run them; the model input shape
  sets the crop size and space-to-depth block (`tflm_face_size`, `tflm_face_s2d`).
* (3.0) gazec: the research DirectGazeNet two-stream recipe shrunk to 79,517 parameters, run in
  float32 by `dms_core/gazec.c` with a 97 KB workspace in internal RAM; replaced by egaze in 3.1
  (it cost core 0 63–92 ms per frame and the internal RAM the face model's arena now uses).

## 4. Accuracy (held-out LBW drivers, 600 frames)

(Firmware 3.0's models; the face and eye models are now esp-landmarks' round 3 (REPORT.md there)
and the gaze model egaze R3, 5.11° on every tracked held-out frame (C3: 5.15°, and 5.22° on this
600-frame protocol), see the esp-gaze REPORT_ROUND3.md; the compact detector's end-to-end acquisition rate equals BlazeFace's,
see the esp-eyestate REPORT.md.)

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
| **3.1**: camera DMA into an internal ring, GDMA copy to PSRAM, patched GRAB_LATEST (5 buffers), capture overlapping the models | frame period no longer includes capture (~30 ms wait + 60 ms readout + 12 ms copy); live frames clean (0 corrupted in 2,220 checked, section 2; 3.0: 37 %) |
| GDMA instead of the copy task's memcpy | face model 33 → 28.4 ms, detector 679 → 635 ms (the CPU copy evicted the shared data cache) |
| OV3660 PLL ×15 | sensor 16.7 → 20.8 fps (48 ms per frame) |
| crop: two 16-bit lanes per word, no bounds test inside the frame (bit-identical) | face 10.3 → 6.8 ms, eye 2.07 → 1.3 ms |
| detector letterbox: axis-aligned path, one lrint per row / column (bit-identical) | 56.5 → 20.7 ms (the compact detector's crop: 14.5 ms) |
| left eye model on core 0 at the same time (second interpreter; per-task ESP-NN scratch) | core 1's eye stage 19 → 11 ms |
| image-quality statistics moved to the back end | −3.3 ms on core 1 |
| face arena (90 KB) and eye arena (37 KB) in internal RAM (freed: gazec workspace, .bss to PSRAM via `EXT_RAM_BSS_ATTR`, JPEG tables, unused sensor drivers, static task stacks) | face 28.4 → 26.2 ms alone, more under load |
| egaze int8 gaze instead of gazec | core 0: 63–92 → 14 ms per frame |
| compact int8 detector | acquisition 633 → 55 ms: no-face path 1.2 → 13 fps |
| back end queue of 2 frames; back end above the storage writer, viewer stream and clip encoder (idle priority, fmt2jpg with PSRAM buffers) | a flash space walk or a JPEG encode no longer stalls the frame path; the viewer costs the pipeline ~1 fps |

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
`bench` (camera timing, crops, a profiled invoke of each model, the replay frame's landmarks
through the pipeline with a hash of the floats (`lmcheck`: 3.1 left them bit for bit unchanged
until the detector model changed), the gaze and its inputs for a host parity check; one JSON line
per measurement; `bench 0x2MP` sets the OV3660 PLL first), `camcheck N [pattern]` (live-frame
integrity, section 2), and the status line every 10 s (per-core window averages, camera drop
counters, free internal RAM and its lowest since the boot finished).

The esp-gaze egaze models come from `/home/lurpd/DevelopmentWSL2/esp-gaze` (models/, c/egaze.c;
R3 = commit 96c7fd9, C3 = de53177; C3 and round 1's F2 stay in `firmware/xiao_esp32s3_sense/models/`
as `egaze_eye_int8_c3.tflite` / `egaze_head_c3.bin` and `*_f2.*` for rollback: copy them over the two
partition names and rebuild the models partition, `egaze.c` reads head versions 1–3; C3 and F2 go
with the old landmark models `face_landmarks_compact_lmold.tflite` / `eye_landmarks_compact_lmold.tflite`),
the round-3 face and eye models from `esp-landmarks` (`dms-student-work/esp_landmarks/release/firmware/`),
the compact detector from `esp-eyestate` (models/face_detector_compact.*, c/det_compact.c).
