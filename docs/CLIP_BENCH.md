# Face clipping benchmark

How far the driver's face can leave the 640 × 480 frame before the vision board's gaze, head pose and eyelid outputs stop being
accurate, and how the device can tell from its own outputs. This is a host measurement on the shipped pipeline's host twin. It
has not been run on the board, and the faces are re-rendered stills, not drives.

Harness: `tools/we2/clip_bench.py`. Results: `tools/we2/results/clip_bench.json` (summaries per mode, size, direction and clip
amount, plus the analysis that sets the numbers below).

```
systemd-run --user --scope -p MemoryMax=8G -- .venv/bin/python -B tools/we2/clip_bench.py --procs 12 --raw <scratch>/raw.pkl
systemd-run --user --scope -p MemoryMax=8G -- .venv/bin/python -B tools/we2/clip_bench.py --quick        # 4 faces, about 30 s
.venv/bin/python -B tools/we2/clip_bench.py --from-raw <scratch>/raw.pkl                                 # analysis only
```

The full run has 560 jobs and takes about 8 minutes with 12 processes on this PC. The analysis is deterministic given the raw
file, and the face selection and background are seeded.

## Method

### Pipeline

The harness uses the pinned F4 E1 host twin, `build_we2app_f4e1/libdpv_host.so` (sha256 `a2d6b1a4…`; the copy
`tools/gaze_eval/sealed_e1.py` pins under `build_models/gaze/devpath/sealed2_lib/`). It is the shipped vision-board C code:
`dpv_core`, `dpv_pipe`, mpgraph, the measurements, and gaze head 3 (E1 = V9_R192 landmark ridge + bins_gate eye head). The
networks run in LiteRT: the BlazeFace a16w8 detector, the R192 face-mesh parts a/b/h and the E64m eye model. The product
switches are `x lm 192`, `x gz 3`, `x trk 1` and `x roi 0`, and gaze runs on every frame. The set-up is
`tools/gaze_eval/devpath.py`'s worker (`tests/we2app_lib.Sim`, no rebuild). The harness decodes FRAMEs with `dms/dp_link.py`
and reads three more values from the host library:

- the merged landmarks from `dpvh_landmarks`;
- the eye model's ok flags from `dpvh_eye_last`;
- the eye crop clip counter, also from `dpvh_eye_last`.

**Iris points.** The 192 px face mesh has 468 points and no iris. Points 468–477 of the merged landmark array come from the eye
model: 468–472 are the subject's right eye (image left) and 473–477 the left eye. The FRAME does not carry them, so the harness
reads them from the host library (`dpvh_landmarks`), as the WE2 holds them just before `gaze_runner_run`.

**`lm_box` and `face_box`.** `mpg_measure` computes `lm_box` as the min / max of all 478 merged points, normalised to the frame,
and **not clamped**: in the runs it reaches −0.23 and 1.23. `face_box` is the same over the 468 mesh points, in pixels. The iris
points never extend the box, so the overhang from `face_box` equals the one from `lm_box` on every frame.

**`eye_ok`.** `eye_ok` (FRAME bits 3/4) is computed in `mpg_measure.c` `measure_eyes`. It needs three things:

- the eye is visible: the iris centre is on its side of the nose bridge and the eye polygon is not folded;
- the eye is at least 10 px wide;
- the lid separation is at least −0.05.

The eye model's own ok flag is a separate output. **Neither reacts to clipping.** At a clip of 0.40 from the left, every iris is
truly out of frame, yet both flags are set on 77–90 % of frames (they drop only where the face is lost).

### Faces

There are 40 stills from three gaze sets with ground truth, loaded with `tools/gaze_eval/adapters.py`. No subject is from a
sealed split. That makes 12 subjects:

| set | subjects | stills |
|---|---|---|
| LBW (driving simulator) | 10, 16, 22, 24, 26 | 16 |
| MPIIFaceGaze (laptop webcam) | p05, p10, p13 | 12 |
| Columbia (studio, head poses ±30°) | 0011, 0012, 0019, 0024 (tune identities, not the shipped model's training identities) | 12 |

Per subject, the stills are spread over the gaze labels by farthest-point sampling on yaw / pitch (seeded). Ground-truth gaze
spans yaw −52° to +23° and pitch −48° to +23° (label convention). Two face renders failed: LBW 26 (id 15) was never found at IOD 60, and LBW 16 (id 4) was
never found at IOD 40. Their jobs are listed as `failed` and left out, which leaves 544 of 560 jobs.

### Frames

Each still is undistorted and scaled about its face by one similarity transform, so that the outer-eye-corner distance (IOD) is
60 px, the main size. With the firmware's default 62° lens that is about 1.0 m, near the aim score's "good" size of 58 px. The
canvas is 1480 × 1140. Outside the source image it is a neutral background: grey 118 with faint blurred noise and no face
content.

A frame is a 640 × 480 window of the canvas, so the part of the face outside the window is simply absent. The lens follows the
window: the principal point moves with the window offset, sent with SET_LENS, which only sets the lens. Every frame is then the
same camera viewing the same scene with a shifted sensor. Frames differ only by the truncation, so gaze, head rotation and
ground truth can be compared directly in the camera frame. `--fixed-lens` keeps one lens instead, as a fixed device lens would.
A face pasted off-axis then lacks the oblique view that a real off-axis face shows, and the comparison has to move to the ray
frame.

**Clip amount f.** The window edge cuts f of the face's landmark box off the frame. The box is `lm_box` of the unclipped centred
frame. The cut is along x (left, right), along y (top, bottom), or both by f (the four corners). f < 0 means the face is inside
with a margin of −f box sizes. The amounts are 0, 0.01 … 0.30 (step 0.01), then 0.325 … 1.00 (step 0.025). The tables report
0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 30, 40, 50, 60, 75, 90 and 100 %.

### Modes

- **Tracking (primary; the device mostly sees this).** The harness resets the tracker and feeds the centred frame until the face
  is found (3 to 8 feeds, as devpath does). The window then slides to f = −0.15 at ≤ 10 px per frame, and then one frame per
  step to f = 1.0: 1.5 px per frame up to f = 0.30 and 3.75 px after. The clock advances 66.7 ms per frame, so the face mesh
  stays in tracker mode, with the detector re-runs the track asks for. This covers all 40 faces × 8 directions.
- **Cold.** Each f is run on its own: tracker reset, the same frame fed 3 to 8 times, and the last FRAME kept (the detector
  path). This covers all 40 faces × the 4 sides.
- **Face size check.** Tracking for 10 faces × 4 sides at IOD 40 px (about 1.5 m) and IOD 90 px (about 0.67 m), compared with
  the same faces at 60 px.

### Errors

Each error is measured against the same face unclipped:

- **Gaze:** the angle between FRAME gaze vectors (camera frame).
- **Head:** the rotation angle between the `head_R` matrices.
- **Lids:** the larger of the two |EAR − EAR_ref| values.

**The reference** is the median of the same sweep's frames at f ∈ [−0.15, −0.05]: the face fully inside, near the same edge,
reached the same way. For cold runs it is the cold result at f = −0.10. The harness does not use the centred frame as the
reference, because the pipeline's output depends on its ROI history. The centred frame (detector ROI after a reset) differs from
the tracked near-edge frames by 3.8° p50 and 8.2° p90 in gaze, with the face pixels identical.

**Ground-truth error** (the label against the FRAME gaze) is also recorded. It is 5.1° p50 and 9.0° p90 on the centred frames,
and the per-direction tables include it in the JSON (`err_gt`).

### Baseline noise

This is the pipeline's own frame-to-frame noise: tracking frames at f ∈ [−0.15, −0.05] against their sweep reference (3,402
frames).

| output | p50 | p90 | p95 |
|---|---|---|---|
| gaze | 0.75° | 4.33° | 7.62° |
| head rotation | 1.43° | 5.58° | – |
| lids (EAR) | 0.0036 | 0.0135 | – |

Per set, the gaze p90 is LBW 3.9°, MPIIFaceGaze 6.7° and Columbia 3.1°. The distribution is heavy-tailed: a few stills flip
between two gaze solutions as the ROI moves by a pixel.

### Accuracy criterion

An output is **accurate** while its p90 error against the unclipped reference stays within a bound. The bound is
max(the global baseline p90, the direction group's own unclipped p90) + an allowance:

- 2.0° for gaze;
- 2.0° for head;
- 0.02 EAR for lids.

The allowance is a design choice. 2° is under half the pipeline's own ground-truth error (5.1° p50). 0.02 EAR is about 7 % of
an open eye's EAR, and a closure starts at 45 %. The group term matters only for left / right: those sweeps already show a
5.7° gaze p90 before any clipping (the face moves horizontally), and that noise is not clipping damage. The bounds are:

| group | gaze | head | lid |
|---|---|---|---|
| left / right | 7.69° | 9.06° | 0.034 |
| top | 6.33° | 7.58° | 0.033 |
| bottom | 6.33° | 7.58° | 0.033 |
| corners | 6.80° | 8.30° | 0.035 |

## Results

### Curves against the nominal clip (tracking, IOD 60)

Gaze error against the unclipped reference, p50 / p90 in degrees, with the face-found rate in brackets. Rows are f, the
fraction of the unclipped landmark box outside the frame.

| f | left | right | top | bottom | top_left | top_right | bottom_left | bottom_right |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 1.1 / 3.8 (1.00) | 0.9 / 2.6 (1.00) | 0.9 / 1.9 (0.97) | 1.0 / 2.7 (1.00) | 1.3 / 2.7 (1.00) | 1.1 / 3.4 (0.97) | 1.3 / 2.5 (0.97) | 0.9 / 2.4 (0.97) |
| 0.02 | 1.5 / 4.2 (0.97) | 1.2 / 2.8 (0.95) | 1.0 / 2.2 (0.97) | 1.2 / 2.6 (0.97) | 1.5 / 3.7 (0.97) | 1.2 / 3.4 (0.87) | 1.8 / 3.8 (0.95) | 1.3 / 3.1 (0.95) |
| 0.05 | 2.7 / 5.7 (0.97) | 1.5 / 3.9 (0.97) | 0.8 / 1.5 (0.97) | 1.2 / 2.9 (0.97) | 1.6 / 4.1 (0.95) | 1.9 / 3.9 (0.95) | 2.1 / 5.0 (0.95) | 1.9 / 4.1 (0.95) |
| 0.07 | 2.7 / 4.9 (0.97) | 1.8 / 4.3 (0.97) | 0.9 / 2.2 (1.00) | 1.1 / 3.0 (0.97) | 1.9 / 4.1 (0.97) | 2.6 / 5.0 (0.95) | 2.4 / 5.3 (0.97) | 2.0 / 4.8 (0.95) |
| 0.10 | 3.1 / 4.9 (0.92) | 2.2 / 6.4 (0.97) | 0.8 / 2.5 (1.00) | 1.2 / 3.8 (1.00) | 2.7 / 4.4 (0.95) | 3.3 / 7.0 (0.95) | 2.6 / 6.0 (0.95) | 2.8 / 6.0 (0.95) |
| 0.13 | 3.9 / 6.6 (0.92) | 3.2 / 9.0 (0.97) | 0.9 / 3.4 (1.00) | 1.6 / 3.3 (1.00) | 3.5 / 8.1 (0.95) | 4.1 / 10.1 (0.95) | 3.4 / 6.9 (0.95) | 2.7 / 7.6 (0.95) |
| 0.16 | 3.7 / 9.5 (0.92) | 4.2 / 10.7 (0.95) | 0.9 / 3.0 (0.97) | 1.6 / 3.6 (1.00) | 3.6 / 9.5 (0.95) | 5.6 / 13.4 (0.95) | 4.6 / 10.4 (0.95) | 3.2 / 13.4 (0.95) |
| 0.20 | 5.7 / 13.0 (0.92) | 6.1 / 13.2 (0.92) | 1.6 / 3.7 (0.95) | 1.5 / 3.4 (1.00) | 5.4 / 12.6 (0.92) | 9.2 / 17.5 (0.90) | 6.2 / 13.9 (0.92) | 6.1 / 14.4 (0.92) |
| 0.25 | 8.2 / 19.2 (0.95) | 7.9 / 16.2 (0.95) | 2.4 / 5.3 (0.95) | 1.8 / 3.1 (1.00) | 6.4 / 14.8 (0.92) | 10.3 / 19.9 (0.90) | 8.0 / 17.7 (0.92) | 9.4 / 17.5 (0.92) |
| 0.30 | 7.2 / 22.1 (0.95) | 9.1 / 18.0 (0.92) | 3.7 / 9.5 (0.95) | 2.1 / 3.8 (1.00) | 10.1 / 24.6 (0.90) | 9.1 / 14.7 (0.87) | 8.9 / 26.8 (0.90) | 10.2 / 20.8 (0.90) |
| 0.40 | 8.6 / 17.6 (0.90) | 10.4 / 18.5 (0.92) | 8.0 / 15.8 (0.90) | 2.8 / 5.9 (1.00) | 11.6 / 20.2 (0.64) | 11.0 / 21.6 (0.69) | 8.5 / 19.5 (0.67) | 11.0 / 17.8 (0.77) |
| 0.50 | 11.9 / 17.9 (0.77) | 11.9 / 19.1 (0.92) | 10.6 / 17.2 (0.90) | 3.5 / 8.4 (1.00) | 15.4 / 24.7 (0.36) | 16.5 / 25.8 (0.41) | 9.1 / 22.1 (0.31) | 16.4 / 21.5 (0.28) |
| 0.60 | 12.0 / 29.9 (0.59) | 13.0 / 22.8 (0.79) | 12.7 / 26.9 (0.67) | 6.2 / 11.2 (0.97) | 17.3 / 19.6 (0.05) | 12.8 / 26.4 (0.13) | 10.7 / 12.2 (0.10) | 14.7 / 25.3 (0.08) |
| 0.75 | 15.0 / 15.0 (0.03) | 19.3 / 26.4 (0.05) | 8.8 / 20.6 (0.10) | 17.8 / 24.5 (0.41) | – / – (0.00) | – / – (0.00) | – / – (0.00) | – / – (0.00) |

Head rotation error p90 (degrees):

| f | left | right | top | bottom | top_left | top_right | bottom_left | bottom_right |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 3.9 | 3.8 | 2.8 | 2.7 | 3.9 | 4.6 | 4.1 | 4.0 |
| 0.02 | 4.5 | 4.0 | 3.0 | 2.7 | 4.8 | 5.0 | 4.9 | 4.6 |
| 0.05 | 5.3 | 5.1 | 2.2 | 3.2 | 4.7 | 5.2 | 5.1 | 4.4 |
| 0.07 | 5.6 | 5.2 | 2.6 | 3.6 | 5.5 | 5.8 | 5.8 | 6.1 |
| 0.10 | 6.5 | 6.4 | 2.9 | 4.5 | 5.5 | 8.0 | 6.7 | 7.0 |
| 0.13 | 7.6 | 7.2 | 3.8 | 4.9 | 7.6 | 8.9 | 7.6 | 9.1 |
| 0.16 | 8.0 | 8.9 | 4.2 | 4.8 | 8.2 | 11.8 | 9.0 | 10.1 |
| 0.20 | 9.6 | 11.8 | 3.0 | 4.3 | 10.2 | 16.5 | 10.3 | 16.0 |
| 0.25 | 18.9 | 16.5 | 5.4 | 5.3 | 14.8 | 19.4 | 16.5 | 20.2 |
| 0.30 | 17.2 | 16.6 | 9.3 | 6.1 | 20.3 | 18.9 | 19.3 | 19.6 |
| 0.40 | 20.6 | 18.2 | 10.4 | 7.8 | 28.3 | 28.4 | 24.4 | 23.1 |
| 0.50 | 30.8 | 24.2 | 15.0 | 16.7 | 28.6 | 27.1 | 29.8 | 26.9 |
| 0.60 | 35.5 | 29.7 | 21.5 | 19.1 | 40.1 | 45.7 | 18.3 | 24.0 |
| 0.75 | 39.9 | 32.6 | 20.8 | 26.3 | – | – | – | – |

Eyelid error p90 (EAR):

| f | left | right | top | bottom | top_left | top_right | bottom_left | bottom_right |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.012 | 0.008 | 0.007 | 0.012 | 0.009 | 0.011 | 0.013 | 0.011 |
| 0.02 | 0.013 | 0.013 | 0.009 | 0.011 | 0.015 | 0.011 | 0.011 | 0.013 |
| 0.05 | 0.018 | 0.015 | 0.009 | 0.012 | 0.017 | 0.012 | 0.021 | 0.017 |
| 0.07 | 0.018 | 0.018 | 0.009 | 0.010 | 0.018 | 0.013 | 0.019 | 0.015 |
| 0.10 | 0.020 | 0.035 | 0.012 | 0.013 | 0.021 | 0.031 | 0.023 | 0.031 |
| 0.13 | 0.050 | 0.041 | 0.014 | 0.015 | 0.038 | 0.053 | 0.036 | 0.032 |
| 0.16 | 0.068 | 0.057 | 0.015 | 0.014 | 0.069 | 0.081 | 0.087 | 0.044 |
| 0.20 | 0.080 | 0.093 | 0.017 | 0.018 | 0.076 | 0.097 | 0.096 | 0.098 |
| 0.25 | 0.100 | 0.115 | 0.024 | 0.016 | 0.109 | 0.099 | 0.110 | 0.110 |
| 0.30 | 0.117 | 0.141 | 0.045 | 0.022 | 0.134 | 0.105 | 0.131 | 0.126 |
| 0.40 | 0.120 | 0.136 | 0.097 | 0.025 | 0.123 | 0.102 | 0.104 | 0.106 |
| 0.50 | 0.135 | 0.120 | 0.104 | 0.023 | 0.112 | 0.080 | 0.108 | 0.135 |
| 0.60 | 0.144 | 0.136 | 0.119 | 0.032 | 0.074 | 0.120 | 0.071 | 0.100 |
| 0.75 | 0.065 | 0.079 | 0.131 | 0.119 | – | – | – | – |

In these curves:

- **The pipeline never declares gaze invalid while the face is tracked.** The gaze-valid rate equals the face-found rate at
  every clip, so the device must gate clipped frames itself.
- **The sides degrade first.** Left and right lose gaze accuracy at about 10 % of the box: the median goes from 1.0° to 3°, and
  the p90 passes the bound between f = 0.10 and 0.13. Top holds to about 25 %, because only forehead is cut until the brows go.
  Bottom holds to about 35–40 %, because the chin and mouth carry little gaze information. Corners follow their x axis.
- **Head pose follows gaze**, and is a little more tolerant on the sides (≈ 0.13).
- **Lids stay accurate from the bottom up to 0.5–0.6.** Left / right lids fail with gaze (≈ 0.10); top lids fail at ≈ 0.25.
- **Tracking keeps the face far past usefulness.** The face is found on half of the frames up to f = 0.625 (left), 0.675
  (right), 0.70 (top) and 0.725 (bottom), and only 0.45–0.475 for the corners. Beyond the cutoff, the outputs are confidently
  wrong (gaze p50 8–12°, p90 15–25°).

### Cold (detector path)

Gaze p50 / p90 and face rate per clip:

| f | left | right | top | bottom |
|---|---|---|---|---|
| 0.00 | 1.4 / 2.9 (0.92) | 1.3 / 3.0 (0.95) | 1.0 / 4.0 (1.00) | 1.1 / 2.0 (0.97) |
| 0.02 | 1.6 / 3.3 (0.92) | 1.6 / 4.2 (0.95) | 1.2 / 2.7 (0.95) | 1.3 / 2.0 (0.97) |
| 0.05 | 2.1 / 4.9 (0.92) | 1.7 / 3.9 (0.87) | 1.3 / 2.8 (0.97) | 1.3 / 3.4 (0.95) |
| 0.07 | 2.9 / 6.3 (0.95) | 1.9 / 4.7 (0.90) | 0.9 / 2.7 (0.97) | 1.5 / 2.8 (0.95) |
| 0.10 | 2.7 / 7.8 (0.92) | 3.1 / 5.4 (0.92) | 0.9 / 2.4 (0.97) | 1.3 / 2.4 (0.95) |
| 0.13 | 3.1 / 8.5 (0.90) | 3.2 / 7.2 (0.95) | 1.3 / 2.5 (0.97) | 1.3 / 2.8 (0.95) |
| 0.16 | 4.6 / 9.7 (0.90) | 3.2 / 9.7 (0.92) | 1.3 / 3.1 (0.97) | 1.5 / 2.8 (0.95) |
| 0.20 | 6.9 / 14.1 (0.90) | 5.1 / 9.7 (0.90) | 1.9 / 3.2 (0.97) | 1.3 / 3.4 (0.95) |
| 0.25 | 7.9 / 12.1 (0.79) | 5.6 / 10.5 (0.85) | 2.4 / 6.7 (0.95) | 1.6 / 3.7 (0.95) |
| 0.30 | 6.4 / 15.7 (0.72) | 5.9 / 12.3 (0.64) | 4.2 / 9.3 (0.92) | 2.3 / 4.9 (0.95) |
| 0.40 | 7.5 / 13.3 (0.23) | 10.1 / 15.1 (0.21) | 9.1 / 15.8 (0.79) | 2.1 / 4.8 (0.87) |
| 0.50 | 9.5 / 9.5 (0.03) | – / – (0.00) | 15.4 / 26.0 (0.31) | 4.0 / 8.0 (0.56) |
| 0.60 | – / – (0.00) | – / – (0.00) | 11.3 / 11.3 (0.05) | – / – (0.00) |
| 0.75 | – / – (0.00) | – / – (0.00) | 39.3 / 39.3 (0.03) | – / – (0.00) |

From scratch, the detector finds a clipped face less often than the tracker keeps one. It finds the face on half of the frames
up to nominal f = 0.34 (left), 0.33 (right), 0.46 (top) and 0.51 (bottom); in the frame's own overhang that is 0.29, 0.26,
0.39 and 0.48. When it does find the face, the accuracy is close to tracking: left / right p90 passes the bound at about
f = 0.10, top at 0.25 to 0.30, and bottom stays within the bound up to 0.50.

### Face size

Gaze p50 / p90 by nominal f, on the same 9 faces at each size (tracking):

| f | L/R 40 px | L/R 60 px | L/R 90 px | top 40 | top 60 | top 90 | bottom 40 | bottom 60 | bottom 90 |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.9 / 2.8 | 1.0 / 2.8 | 0.9 / 1.7 | 1.3 / 1.9 | 1.2 / 1.9 | 0.9 / 1.6 | 1.7 / 3.0 | 1.0 / 2.0 | 0.9 / 2.4 |
| 0.02 | 1.2 / 3.5 | 1.4 / 4.3 | 1.8 / 3.5 | 1.3 / 2.4 | 1.3 / 2.4 | 0.5 / 1.5 | 1.0 / 2.4 | 1.2 / 2.0 | 0.9 / 2.4 |
| 0.05 | 2.3 / 3.7 | 2.6 / 4.2 | 2.2 / 4.7 | 1.1 / 1.8 | 0.9 / 1.3 | 0.8 / 1.3 | 1.2 / 2.5 | 0.7 / 1.8 | 1.1 / 2.1 |
| 0.07 | 2.2 / 4.1 | 3.4 / 4.9 | 2.5 / 3.9 | 1.1 / 2.5 | 1.0 / 1.2 | 0.8 / 1.2 | 1.1 / 3.0 | 0.8 / 2.0 | 1.1 / 2.6 |
| 0.10 | 2.8 / 5.3 | 3.1 / 6.4 | 2.8 / 5.2 | 0.9 / 2.4 | 1.0 / 1.3 | 0.6 / 1.5 | 1.4 / 2.3 | 1.7 / 3.3 | 1.6 / 2.6 |
| 0.13 | 3.7 / 7.3 | 3.7 / 7.9 | 3.5 / 6.5 | 0.6 / 2.6 | 1.0 / 1.6 | 0.9 / 1.5 | 1.2 / 2.8 | 1.6 / 3.7 | 1.1 / 3.4 |
| 0.16 | 5.2 / 8.9 | 5.3 / 9.3 | 4.0 / 8.0 | 0.9 / 2.0 | 1.0 / 2.0 | 0.6 / 2.3 | 1.5 / 4.1 | 1.7 / 2.4 | 1.9 / 2.4 |
| 0.20 | 8.9 / 13.1 | 7.2 / 13.7 | 6.4 / 13.2 | 2.3 / 2.9 | 1.6 / 2.3 | 1.1 / 2.0 | 2.4 / 3.7 | 2.1 / 2.6 | 2.4 / 3.4 |
| 0.25 | 11.4 / 18.9 | 8.6 / 20.9 | 6.8 / 17.8 | 1.5 / 3.5 | 1.9 / 6.1 | 1.9 / 6.8 | 2.9 / 3.5 | 1.8 / 3.1 | 2.2 / 4.3 |
| 0.30 | 9.8 / 18.3 | 7.7 / 17.9 | 6.8 / 20.5 | 2.9 / 6.9 | 3.0 / 6.6 | 5.1 / 7.5 | 3.2 / 4.8 | 2.7 / 4.1 | 1.5 / 3.8 |

The curves are the same within noise at 40, 60 and 90 px. Left / right starts to degrade near f = 0.10, top near 0.25 and bottom
past 0.30, and detection is lost at the same f. Expressed in box sizes, the thresholds do not shift materially with face size.
The baseline p90 does fall with face size (7.0°, 4.8° and 2.1° at 40, 60 and 90 px), so a larger face has a stricter absolute
bound. The binned cutoffs on 9 faces are too noisy to set per-size values, which are in the JSON (`face_size_check`).

### Which measure

The candidate measures, all computed from each frame's own outputs, were compared on tracking frames at IOD 60 with a face
found, against "gaze error over the bound":

| measure | where | Spearman with gaze error | AUC gaze | AUC head | AUC lid |
|---|---|---|---|---|---|
| largest per-side overhang of `lm_box` (`ovh`) | XIAO (FRAME) or WE2 | 0.644 | 0.845 | 0.845 | 0.881 |
| the same from `face_box` | XIAO or WE2 | 0.644 | 0.845 | 0.845 | 0.881 |
| fraction of `lm_box` area outside the image | XIAO or WE2 | 0.660 | 0.855 | 0.851 | 0.888 |
| mesh + iris points outside the image (of 478) | WE2 only | 0.668 | 0.859 | 0.859 | 0.901 |
| iris points outside the image (of 10) | WE2 only | 0.485 | 0.820 | 0.794 | 0.899 |
| (nominal f, the truth) | – | 0.661 | 0.851 | – | – |

All box and point measures predict about as well as the true clip, and each other, within 0.015 AUC. The point count is
slightly better, but it exists only on the WE2. The area fraction mixes directions that behave very differently.

**The choice is the per-side overhang**, because the directions differ by a factor of 4–6 (left / right 0.06, bottom 0.35), and
only a per-side measure can carry per-side thresholds. It reads the same on the XIAO from the FRAME as on the WE2. Iris points
alone are a weak predictor: they leave the frame only after the damage is done.

**Does the frame see its clip?** The own overhang follows the nominal clip with a lag of about 0.03 on the sides. For left at
f = 0.05 / 0.10 / 0.20 the own overhang p50 is 0.01 / 0.06 / 0.20: the mesh pulls its edge points slightly inward when they fall
outside the image. On truly-inside faces near an edge (f ∈ (−0.05, 0]) the own overhang has p95 0.005, p99 0.015 and a maximum
of 0.036. From frame to frame while the face slides, the own overhang moves with |Δ(ovh − f)| p50 0.004, p90 0.014 and
p99 0.043.

### Overhang bins (tracking, IOD 60)

Gaze p50 / p90 and frame count, binned by the frame's own overhang (the largest side), per group of nominal directions:

| own overhang | sides_lr | top | bottom | corners |
|---|---|---|---|---|
| (-1.000, 0.000] | 0.9 / 5.7 (n 1538) | 0.6 / 1.9 (n 598) | 0.9 / 2.9 (n 665) | 0.9 / 4.8 (n 2505) |
| (0.000, 0.020] | 2.1 / 5.0 (n 191) | 0.8 / 2.1 (n 75) | 1.1 / 2.7 (n 77) | 1.4 / 3.7 (n 324) |
| (0.020, 0.040] | 2.6 / 5.3 (n 151) | 0.7 / 2.0 (n 79) | 1.2 / 2.7 (n 76) | 1.6 / 4.0 (n 284) |
| (0.040, 0.060] | 2.5 / 6.3 (n 157) | 0.8 / 1.7 (n 74) | 1.0 / 2.9 (n 75) | 2.0 / 3.9 (n 294) |
| (0.060, 0.080] | 2.6 / 8.0 (n 128) | 0.9 / 1.9 (n 71) | 1.2 / 2.6 (n 64) | 2.2 / 5.3 (n 292) |
| (0.080, 0.100] | 2.7 / 7.5 (n 121) | 0.8 / 2.6 (n 78) | 1.2 / 4.0 (n 72) | 2.5 / 5.8 (n 287) |
| (0.100, 0.125] | 3.1 / 8.0 (n 172) | 0.9 / 3.5 (n 105) | 1.3 / 4.3 (n 84) | 2.8 / 6.5 (n 324) |
| (0.125, 0.150] | 3.8 / 9.5 (n 148) | 1.0 / 4.1 (n 104) | 1.6 / 4.2 (n 80) | 3.6 / 8.9 (n 314) |
| (0.150, 0.175] | 4.5 / 11.1 (n 146) | 0.9 / 3.6 (n 113) | 1.3 / 2.9 (n 97) | 4.5 / 10.4 (n 334) |
| (0.175, 0.200] | 5.4 / 11.6 (n 154) | 1.3 / 3.5 (n 122) | 1.8 / 3.4 (n 113) | 5.1 / 10.8 (n 346) |
| (0.200, 0.250] | 7.1 / 15.5 (n 250) | 2.4 / 5.5 (n 243) | 1.7 / 3.8 (n 246) | 6.5 / 13.0 (n 648) |
| (0.250, 0.300] | 8.9 / 15.0 (n 256) | 3.6 / 9.5 (n 142) | 2.1 / 3.7 (n 192) | 8.6 / 16.3 (n 549) |
| (0.300, 0.350] | 9.6 / 18.5 (n 251) | 7.9 / 13.5 (n 88) | 2.4 / 4.6 (n 71) | 9.5 / 18.3 (n 394) |
| (0.350, 0.400] | 10.7 / 19.2 (n 241) | 9.2 / 15.9 (n 62) | 2.3 / 6.7 (n 70) | 12.1 / 21.2 (n 335) |
| (0.400, 0.500] | 12.0 / 21.0 (n 298) | 10.7 / 18.1 (n 110) | 3.6 / 8.7 (n 129) | 13.1 / 24.5 (n 287) |
| (0.500, 0.600] | 11.9 / 22.7 (n 140) | 12.5 / 23.3 (n 120) | 5.3 / 14.6 (n 165) | 14.2 / 24.7 (n 122) |
| (0.600, 0.800] | 11.5 / 21.9 (n 28) | 14.0 / 21.8 (n 98) | 10.5 / 20.2 (n 150) | 18.3 / 28.5 (n 71) |
| (0.800, 2.000] | 10.4 / 10.4 (n 1) | – / – (n 0) | – / – (n 0) | 22.2 / 30.5 (n 7) |

The cutoff is the upper edge of the last bin from 0 up whose p90 stays within the group's bound. It comes out as:

| group | gaze | head | lid |
|---|---|---|---|
| left / right | 0.06 | 0.125 | 0.06 |
| top | 0.25 | 0.25 | 0.25 |
| bottom | 0.35 | 0.30 | 0.50 |
| corners (largest side) | 0.125 | 0.125 | 0.125 |

The corners need no rule of their own. With the per-side rule below, a corner is caught by its x overhang at 0.06 on half of
its frames by nominal f = 0.10–0.13, which is earlier than the corners' own cutoff.

## The measure, as device code

Inputs on the XIAO are the FRAME's `lm_box` (normalised x0, y0, x1, y1; or `face_box` / 640, 480: the same overhang). On the WE2
they are `p->meas.lm_box`, which `mpg_measure` has already computed before `gaze_runner_run` (`dpv_pipe.c` ≈ line 797), so
nothing extra is scanned.

```c
/* per-side overhang of the face's landmark box, in box widths (left, right) or heights (top, bottom); <= 0 means inside */
static inline void clip_overhang(const float b[4], float o[4])
{
    const float w = b[2] - b[0], h = b[3] - b[1];      /* no face: lm_box is NaN, so every o is NaN (treat as "no face") */
    o[0] = -b[0] / w;            /* left   */
    o[1] = (b[2] - 1.0f) / w;    /* right  */
    o[2] = -b[1] / h;            /* top    */
    o[3] = (b[3] - 1.0f) / h;    /* bottom */
}
/* gaze beyond the cutoff */
static inline int gaze_clipped(const float o[4])
{
    return o[0] > 0.06f || o[1] > 0.06f || o[2] > 0.25f || o[3] > 0.35f;
}
```

This is 2 subtractions, 4 divisions and 4 comparisons. **Overhead** (host, gcc -O2, `TIMING_C` in the harness): 2.3 ns per
frame from `lm_box`, and 284 ns if the box is recomputed from the 478 landmarks. Both are negligible next to the networks:
the face mesh and the eye model alone take 51 ms per frame on the board.

## Thresholds

### Inference cutoff (per frame)

| output | left / right | top | bottom | at the cutoff (tracking, p90 within the bound) |
|---|---|---|---|---|
| gaze | o > 0.06 | o > 0.25 | o > 0.35 | gaze p90 6.35° (L/R bin 0.04–0.06), 5.46° (top 0.20–0.25), 4.63° (bottom 0.30–0.35) |
| head pose | o > 0.125 | o > 0.25 | o > 0.30 | head p90 8.62°, 6.63°, 5.95° |
| lids | o > 0.06 | o > 0.25 | o > 0.50 | EAR p90 0.03, 0.03, 0.03 |

Past the cutoff the output is not used:

- gaze not used: no glance or zone input;
- head not used: no head-down or yaw input;
- lids not used: no closure sample; the drowsiness clock simply gets no sample for that frame.

**Check of the rule** (tracking, IOD 60, frames with some overhang that the rule accepts):

- **Gaze p90 inside the gray band:** left 6.1°, right 4.8°, top 3.8°, bottom 3.6°, corners 4.8–9.7°. Between 0.6 % (bottom) and
  11.6 % (bottom-right) of accepted clipped frames exceed the bound.
- **Rejected frames** have a gaze p50 of 5.3–9.3°.
- **First rejection:** the rule rejects half of a direction's frames first at nominal f = 0.10 (left, right, three corners),
  0.13 (bottom-left), 0.30 (top) and 0.40 (bottom).

### Box-shrink backstop (mesh collapse)

Some sweeps lose the face mesh: it pulls itself inside the frame, so its box no longer shows the clip. These frames have an iris
truly cut, yet the overhang rule accepts them (161 frames, against 11,490 tracked frames with some overhang; gaze error p50 17.7°, p90 35.8°;
mostly three Columbia stills). The box size gives them away.

**The rule:** treat the frame as beyond the cutoff when √(box w × h) < 0.85 × the same size held from the last frames with every
o ≤ 0. In the benchmark, the size reference is the centred frame's box.

The effect at 0.85:

- 81 % of those frames are caught;
- 0.6 % of unclipped frames are flagged, where the unclipped size ratio has p1 0.885;
- the gaze p90 of the remaining accepted frames drops from 4.1° to 4.0°.

The firmware tracker's own size-drift re-detect (1.3 ×) is too loose to catch them.

### Iris rule

**Confirmed: gaze is not accurate with one iris cut.** With one iris truly out of frame, the face is still found and gaze is
still reported, but the error is 9.9° p50 and 20.3° p90. Head error is 23° p90 and lids 0.13 EAR p90. With both irises out,
gaze is 12.0° p50 and 22.7° p90.

**But the iris rule is never the binding rule.** The first iris leaves the frame only when the own overhang is already at
p10 0.17 on the sides and about 0.3 at the top, well past the overhang cutoffs. The rule is also not sufficient on its own:
frames with both irises inside but beyond the per-side cutoff have gaze p90 10.5°.

On the WE2, "any of the 10 iris points outside the image" costs 10 comparisons and could be kept as a backstop. It caught only
10 % of the mesh-collapse frames, so the box-shrink check is the better backstop. On the XIAO the iris points are not in the
FRAME. The overhang rule covers both cases.

**Closure is not clipping.** Both measures are geometric: they come from where the landmark box and the iris points lie
relative to the image, not from lid state. A closed eye keeps its predicted points inside the frame, so it passes, and its EAR
is still measured for drowsiness. The eye flags (`eye_ok`, the eye model's ok) do not react to clipping, so they cannot replace
the rule, and the rule does not touch them. The faces here are open-eyed stills, so the benchmark has no closed-eye clipped
frames. That case rests on the geometry, not on a measurement.

**Occlusion** (a hand or a visor over part of the face) cannot be measured this way. The mesh predicts occluded points as if
visible, so the box does not change. The cheap signals the FRAME already has are the presence score and the eye model's ok flag
per eye. Neither was evaluated here, so occlusion stays undetected by this rule.

### Severity bands for the re-aim notification

The bands use the four per-side values o (left, right, top, bottom) of each frame.

| band | condition | meaning |
|---|---|---|
| none | face found and every o ≤ 0.02 | face in frame, even if off-centre |
| gray | face found, some o > 0.02, but every o within the gaze cutoff (L/R ≤ 0.06, top ≤ 0.25, bottom ≤ 0.35) and no box shrink | slightly clipped, outputs still accurate |
| yellow | face found, some o beyond its gaze cutoff (or box shrink), but below red | clipped beyond inference; the face is still tracked |
| red | no face, or o > 0.25 (left / right), > 0.40 (top), > 0.50 (bottom) | face mostly off: if the track is lost, the detector will not find it again |

**None tolerance, 0.02.** Truly-inside faces near the edge show p99 0.015 (maximum 0.036), so about 1 % of in-frame edge frames
read gray, which is harmless. On the sides the gray band is narrow (0.02 to 0.06) because the sides lose accuracy almost at once.

**Red levels.** These are the cold detector's 50 % face-found points, expressed in own overhang (0.26 / 0.29, 0.39 and 0.48,
rounded). The tracker keeps the face further (f ≈ 0.6–0.7), but at those clips gaze is 10–15° off.

**Hysteresis.** The own overhang jitters by p90 0.014 and p99 0.043 per frame, with a spread of 0.05 p90 about its trend.

- **Margin:** leave a band only when every relevant o is below its threshold − 0.03. For gray → none: all o ≤ 0.00.
- **Dwell:** move to a worse band after 3 consecutive frames (≈ 0.2 s at 13.6 fps), and to a better band after 1 s below the
  lowered threshold.
- **Red on face loss:** show red after the face has been missing for 0.5 s, so that single-frame misses do not flash red.
- **Inference gate:** this is per frame and needs no dwell. Re-enable an output when every o is at least 0.02 below its cutoff
  (gaze L/R ≤ 0.04), to stop gaze toggling at the edge.

## Per-direction differences

| direction | gaze cutoff (own o) | nominal f where accuracy ends | face found < 50 % (tracking / cold, nominal f) |
|---|---|---|---|
| left | 0.06 | ≈ 0.10 | 0.625 / 0.34 |
| right | 0.06 | ≈ 0.07–0.10 | 0.675 / 0.33 |
| top | 0.25 | ≈ 0.25 | 0.70 / 0.46 |
| bottom | 0.35 | ≈ 0.40 | 0.725 / 0.51 |
| corners | by the x side (0.06) | ≈ 0.10 | 0.45–0.475 / – |

Left and right behave alike within noise: right loses a little earlier in the p90 and left a little earlier in the median.
Losing the forehead costs little until the brows go. Losing the chin and mouth costs almost nothing for gaze and lids; head pose
goes first, at 0.30.

## Limitations

- **Host twin, stills:** the outputs come from the pinned E1 host twin with LiteRT, not the board. The faces are 40 re-rendered
  stills, not real off-axis faces. A face at the real frame edge is seen obliquely (about 25° off-axis with the 62° lens), and
  that extra effect is not in these numbers. These numbers isolate truncation.
- **Background:** the background is neutral. A cluttered car interior could make the detector's re-acquisition (cold) worse.
- **No sensor effects:** there is no sensor noise, blur or exposure change, and the face drifts slowly (1.5 px per frame through
  the clip). Faster motion moves the tracker ROI more and may raise the baseline noise.
- **Sample size:** about 39 sweeps per direction. The p90 at one f is noisy (±1–2°), so the cutoffs are bin edges with that
  uncertainty. The left / right gaze cutoff sits where the 0.04–0.06 bin's p90 (6.35°) is near the bound (7.69°), and the next
  bin is over it.
- **Baseline noise:** the baseline is heavy-tailed and differs by set (MPIIFaceGaze 6.7° p90). A stricter bound would move the
  side cutoffs toward 0.02–0.04.
- **Face sizes:** the 40 / 90 px check uses 9 faces × 4 sides and supports "no material shift", not separate values.
- **Box-shrink reference:** the benchmark uses the centred frame's box. On the device, the held size must come from the last
  unclipped frames, and it changes when the driver moves toward or away from the camera.
- **Closed eyes and occlusion:** clipped closed-eye frames and occlusion were not measured.
