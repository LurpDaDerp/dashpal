# Face clipping benchmark

This benchmark measures how far the driver's face can leave the 640 x 480 frame before the vision board's gaze, head pose, and
eye opening stop being accurate. Its results set the limits of the clipped-face gate on the vision board and the re-aim levels
on the control board.

The benchmark runs the firmware's code on a PC, with still faces. It hasn't been repeated on the board or in a car.

| Path | Contents |
|---|---|
| `tools/we2/clip_bench.py` | The benchmark |
| `tools/we2/results/clip_bench.json` | The results for each mode, face size, direction, and clip amount |
| `firmware/we2/app/dashpal_vision/dpv_clip.h`, `dpv_config.h` (`DPV_CLIP_*`) | The gate on the vision board |
| `dms/aim.py` (`ClipBand`), `dms/config_default.json` (`aim.clip_*`) | The bands on the control board |

## Units

- **f**: the nominal clip, which is the part of the unclipped face box that is outside the frame. A negative f means that the
  face is inside, with a margin of -f box sizes.
- **Overhang**: the same value measured from the frame's own landmark box, which is all that the device has.
- **IOD**: the distance between the outer corners of the eyes, in pixels.
- **p50 and p90**: the median and the 90th percentile.

## Run the benchmark

You need the models in `build_models/`, the host library that `LIB_PIN` in the script names, and the three gaze datasets. The
library and the datasets aren't in Git. The full run has 560 jobs and takes about 8 minutes with 12 processes.

```
systemd-run --user --scope -p MemoryMax=8G -- .venv/bin/python -B tools/we2/clip_bench.py --procs 12 --raw <scratch>/raw.pkl
```

To test 4 faces in about 30 seconds, use `--quick`. To repeat only the analysis, use `--from-raw <scratch>/raw.pkl`. The choice
of faces and the background use fixed seeds.

## Method

### Pipeline

The benchmark runs the vision board's C code in the production configuration: the 192-pixel face mesh, the E64m eye model, both
C gaze heads, tracking without a detector run on every frame, and gaze on every frame. The models run in LiteRT.

Three properties of the pipeline affect the results:

- **Box:** `lm_box` covers all 478 landmarks and isn't limited to the frame, so it can go below 0 and above 1. `face_box`
  covers the first 468, in pixels. The iris points never extend the box, so both boxes give the same overhang.
- **Iris points:** landmarks 468 to 477 come from the eye model. The FRAME message doesn't carry them.
- **Eye flags:** the readable-eye flags and the eye model's own flag don't react to clipping. With 0.40 of the face cut off on
  the left, every face has an iris outside the frame, but both flags are set on 77% to 90% of frames.

### Faces

The benchmark uses 40 stills of 12 people from three datasets with known gaze directions:

| Dataset | People | Stills |
|---|---|---|
| LBW (driving simulator) | 5 | 16 |
| MPIIFaceGaze (laptop webcam) | 3 | 12 |
| Columbia (studio, head turned up to 30 degrees) | 4 | 12 |

The stills cover gaze yaw from -52 to +23 degrees, and pitch from -48 to +23 degrees. The pipeline didn't find two of the
faces at one size, so 544 of the 560 jobs have results.

### Frames

Each still is scaled to an IOD of 60 px, which is a distance of about 1.0 m with the default lens. It sits on a larger gray
background. Each test frame is a 640 x 480 window of that picture, so the part of the face outside the window is missing. The
lens center moves with the window. Two frames of the same face then differ only by the part that is cut off.

The window cuts the face from the left, right, top, bottom, and the four corners. A corner cuts by f in both directions.

### Modes

- **Tracking** is the main mode, because the device tracks the face most of the time. The face starts in the center, and the
  window slides past it at 1.5 px per frame up to f = 0.30, and then at 3.75 px per frame. All 40 faces run in 8 directions.
- **Cold** resets the tracker before each clip amount, so the detector must find the clipped face. All 40 faces run on 4 sides.
- **Face size** repeats the tracking mode for 10 faces on 4 sides, with IODs of 40 px and 90 px.

### Errors

The benchmark compares each frame with the same face just inside the same edge, at f from -0.15 to -0.05:

- **Gaze**: the angle between the gaze vectors.
- **Head**: the rotation angle between the head poses.
- **Lids**: the larger difference in eye opening (EAR) of the two eyes.

The pipeline has noise of its own, even when no part of the face is cut off:

| Output | p50 | p90 | p95 |
|---|---|---|---|
| Gaze | 0.75° | 4.33° | 7.62° |
| Head | 1.43° | 5.58° | – |
| Lids (EAR) | 0.0036 | 0.0135 | – |

Against the true gaze direction, the error of the centered faces is 5.1° p50 and 9.0° p90.

### Accuracy limit

An output is accurate while its p90 error stays within the p90 noise plus an allowance: 2° for gaze and head, and 0.02 EAR for
lids. The allowance is a design choice. The noise is the larger of the noise in the table and the noise of the same direction
group. The limits are:

| group | gaze | head | lid |
|---|---|---|---|
| left / right | 7.69° | 9.06° | 0.034 |
| top | 6.33° | 7.58° | 0.033 |
| bottom | 6.33° | 7.58° | 0.033 |
| corners | 6.80° | 8.30° | 0.035 |

## Results

### Tracking

This table gives the gaze error as p50 / p90 in degrees, with the share of frames that have a face in brackets:

| f | left | right | top | bottom | top left | top right | bottom left | bottom right |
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

Head error, p90 in degrees:

| f | left | right | top | bottom | top left | top right | bottom left | bottom right |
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

Lid error, p90 in EAR:

| f | left | right | top | bottom | top left | top right | bottom left | bottom right |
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

- The pipeline reports a valid gaze on every frame with a face, at every clip amount. The device must reject clipped frames
  itself.
- The gaze gets worse first on the left and right, at about f = 0.10. The top holds to about 0.25, and the bottom to between
  0.35 and 0.40. A corner behaves like its left or right side.
- Head pose follows the gaze. On the left and right, it holds slightly longer, to about 0.13.
- Lids stay accurate to about 0.10 on the left and right, 0.25 at the top, and 0.50 at the bottom.
- The tracker keeps the face on half of the frames up to f = 0.625 on the left, 0.675 on the right, 0.70 at the top, 0.725 at
  the bottom, and 0.45 to 0.475 at the corners. By then, the gaze is wrong by 8° to 12° p50.

### Cold

Gaze error, p50 / p90 in degrees, with the share of frames that have a face:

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

The detector finds half of the clipped faces up to these amounts:

| Side | f | Overhang |
|---|---|---|
| Left | 0.34 | 0.29 |
| Right | 0.33 | 0.26 |
| Top | 0.46 | 0.39 |
| Bottom | 0.51 | 0.48 |

When the detector finds the face, the errors are close to those of the tracking mode.

### Face size

Gaze error, p50 / p90 in degrees, on the same 9 faces at each IOD:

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

The curves are the same within the noise, so the limits don't depend on the face size.

### Choice of the measure

This table compares the values that could tell the device that a face is clipped. AUC says how well a value separates accurate
frames from inaccurate ones, where 1 is perfect and 0.5 is chance.

| Value | Available on | AUC gaze | AUC head | AUC lids |
|---|---|---|---|---|
| Largest overhang of one side | Both boards | 0.845 | 0.845 | 0.881 |
| Share of the box area outside the frame | Both boards | 0.855 | 0.851 | 0.888 |
| Landmarks outside the frame, of 478 | Vision board | 0.859 | 0.859 | 0.901 |
| Iris points outside the frame, of 10 | Vision board | 0.820 | 0.794 | 0.899 |

The device uses the overhang of each side. The sides differ by up to 6 times in how much clipping they allow, and only a value
for each side can have a limit for each side. Both boards can calculate it from the landmark box.

The overhang is about 0.03 below f on the left and right, because the face mesh pulls its points toward the frame. For faces
that are fully inside but close to an edge, the overhang is 0.015 at the 99th percentile. Between frames, it jitters by 0.014
p90 and 0.043 at the 99th percentile.

### Errors by overhang

Gaze error, p50 / p90 in degrees, with the number of frames. Each column is a group of directions, and each row is a range of
the largest overhang:

| Overhang | left / right | top | bottom | corners |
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

The limit for a group is the upper end of the last range whose p90 error is still accurate:

| group | gaze | head | lid |
|---|---|---|---|
| left / right | 0.06 | 0.125 | 0.06 |
| top | 0.25 | 0.25 | 0.25 |
| bottom | 0.35 | 0.30 | 0.50 |
| corners (largest side) | 0.125 | 0.125 | 0.125 |

The device has no rule for the corners. A corner's left or right side reaches its own limit first.

## Thresholds

### Limits for each output

Calculate the overhang of each side from the normalized landmark box `x0, y0, x1, y1`:

```c
/* overhang of each side in box widths (left, right) or heights (top, bottom); 0 or less means inside */
static inline void clip_overhang(const float b[4], float o[4])
{
    const float w = b[2] - b[0], h = b[3] - b[1];   /* without a face, the box and every overhang are NaN */
    o[0] = -b[0] / w;            /* left   */
    o[1] = (b[2] - 1.0f) / w;    /* right  */
    o[2] = -b[1] / h;            /* top    */
    o[3] = (b[3] - 1.0f) / h;    /* bottom */
}
```

The device doesn't use an output when any side is above its limit:

| Output | Left or right | Top | Bottom |
|---|---|---|---|
| Gaze | 0.06 | 0.25 | 0.35 |
| Head pose | 0.125 | 0.25 | 0.30 |
| Lids | 0.06 | 0.25 | 0.50 |

The production image applies the gaze and lid limits. The head pose limit is off (`DPV_CLIP_HEAD_GATE`). An output comes back
when every side is 0.02 below its limit.

Between 0.6% and 11.6% of the clipped frames that these limits accept have a gaze error above the accuracy limit. The frames
that they reject have a gaze error of 5.3° to 9.3° p50.

### Shrunken face mesh

In some sweeps, the face mesh pulls itself inside the frame, so the overhang no longer shows the clip. These 161 frames have a
gaze error of 17.7° p50. The size of the box, `sqrt(w h)`, shows them.

The device rejects the gaze when the size is below 0.85 of the size held from earlier unclipped frames. In the benchmark, this
rule finds 81% of these frames, and rejects 0.6% of the unclipped frames.

### Eye outside the frame

With one iris outside the frame, the gaze error is 9.9° p50 and 20.3° p90. With both outside, it is 12.0° p50 and 22.7° p90.
The iris leaves the frame only at an overhang of about 0.17 on the left and right, and 0.3 at the top, so the overhang limits
reject these frames first. As an extra check, the vision board also rejects a frame when the whole outline of one eye is
outside.

A closed eye keeps its points inside the frame, so these rules don't hide a closure.

### Bands for the re-aim level

The control board sorts each frame into a band:

| Band | Condition | Meaning |
|---|---|---|
| None | Every overhang is 0.02 or less | The face is in the frame. |
| Gray | Above 0.02, but within the gaze limits | The face is slightly clipped, and the outputs are accurate. |
| Yellow | Above a gaze limit, or the face mesh shrank | The gaze isn't accurate, but the tracker still has the face. |
| Red | Above 0.25 on the left or right, 0.40 at the top, or 0.50 at the bottom | If the tracker loses the face, the detector probably doesn't find it again. |

- The limit of 0.02 is just above the overhang of faces that are fully inside.
- The red limits are close to the overhang where the detector finds half of the faces in the cold mode.
- A worse band starts after 3 frames. A better band starts after 1 second with every side at least 0.03 below the limit.

[`THRESHOLDS.md`](THRESHOLDS.md) lists these settings.

## Limitations

- **Still faces on a PC:** the models run in LiteRT, not on the board. A real face at the edge of the frame is also seen at an
  angle, about 25 degrees with the 62-degree lens. The benchmark doesn't include that effect.
- **Plain background:** a car interior could make it harder for the detector to find the face again.
- **No camera effects:** the frames have no sensor noise, blur, or exposure change, and the face moves slowly.
- **Sample size:** each direction has about 39 sweeps, so a p90 value is uncertain by 1 to 2 degrees.
- **Noise:** the noise differs between datasets. For MPIIFaceGaze, the gaze noise is 6.7° p90. A stricter accuracy limit would
  move the left and right limits to between 0.02 and 0.04.
- **Closed eyes and covered faces:** the benchmark has neither. The face mesh also predicts the points that a hand or a visor
  covers, so the overhang doesn't show a covered face.
