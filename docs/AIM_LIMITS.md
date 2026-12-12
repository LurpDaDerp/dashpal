# Aim limits: where the deployed models follow the driver's gaze, and the aim score

DashPal 4.0 note: the aim score itself is frozen and still live (`dms_aim.c`, byte-identical with firmware 3.6; the XIAO scores the vision board's AIM inputs with it). Its Python twin is now `dms/legacy/aim.py`. The measurements below were made with firmware 3.x's models and 66 degree lens; the tools named below (`tools/aim_eval.py`, `tools/hil_twin.py`) went with the old pipeline and are in the git history. The limits have not been re-measured for the OV5647 module of the vision board.

The setup's aiming picture (docs/BLE_PROTOCOL.md section 3.5) comes with a score from the dashcam: how well it can follow
the driver's gaze from where it sits. This file holds the measurements behind that score's limits (the `aim.*` settings,
`dms/legacy/aim.py` and its C twin `dms_aim.c`) and how the score rates the measured placements. `tools/aim_eval.py` reproduces
every number; `tests/data/aim_cells.json` holds one row per measured placement and `tests/test_aim.py` checks the score
against it.

## 1. Summary

- **Where the face sits in the picture does not matter while the whole face stays inside with room to move.** The eye
  midpoint can sit from 0.11 to 0.89 frame widths across and from 0.08 to 0.59 (aspect-corrected, the frame height is
  0.75) up and down at 650 mm with the gaze error and tracking of the centre. Gaze breaks down only when landmarks leave
  the picture; the chin can sit 0.1 IOD below the bottom edge without loss. The room the driver's normal movement needs
  (real drives, 99th percentile of each landmark-box side's outward movement): 0.55 IOD at the sides, 0.40 at the top,
  0.10 at the bottom.
- **Size:** acquisition (the 128-px detector) sets the floor, not gaze accuracy. A face found from scratch is reliable at
  an outer-eye-corner distance (IOD) of 0.090 frame widths or more (about 750 mm with the 0.77 lens); below 0.072 (about
  950 mm) acquisition fails 15-35 % of the time.
- **Camera angle to the face** (head yaw and pitch while the driver looks at the road): reliable within yaw +-30 deg and
  pitch -20 to +20 deg, marginal at yaw +-40 deg and pitch -28 deg, poor at yaw +-50 deg and pitch -40 deg.
- **Roll** has no measurable effect up to +-35 deg.

## 2. What "reliable" means here, and how it was measured

The engine judges eyes-off from the gaze (TRACKING quality) or, failing that, from the head (HEAD_ONLY).
Calibration removes a constant gaze offset. A placement is therefore reliable for eyes-off detection when:

| metric | definition | reliable | unreliable |
|---|---|---|---|
| tracked | share of frames 3–12 of a chain with a tracked face (face model presence ≥ 0.5, re-detection included) | ≥ 98 % | < 95 % |
| centred error (cerr) | angular error of the device's network gaze against the label, after removing each chain's median yaw/pitch offset (what calibration absorbs), median | ≤ 3.3° (1.4 × the best placement's 2.37°) | > 4.0° |
| c90 | 90th percentile of the centred error | ≤ 9.6° | > 11° |
| raw error | median error before centring (it catches landmark failure at the frame edge, where the offset is not constant) | ≤ 9° | > 12° |
| missed looks (R3 grid only, section 3.4) | frames > 15° off the road centre by the label but not by the prediction | trend only | trend only |

A placement in neither column is "marginal".

**Measurement.** `tools/aim_eval.py sweep` takes the 7
held-out Look Both Ways drivers (19 sessions, never used to train or select any deployed model). They re-render
every frame for a chosen camera placement with the esp-gaze-synth renderer v3, the one the deployed models'
placement grid was built with. The placement sets camera azimuth and elevation relative to the driver's resting
head, roll, distance, and where the face lands in the frame (`off_x` / `off_y`: the camera turned about its own
centre, so the face moves in the picture but is seen from the same angle). Each render runs through the
**deployment-stack host twin of the board** (`tools/hil_twin.py` `TwinPipeline` + `HostBackend`): the deployed
compact detector, face and eye models, the R3 gaze ensemble, the device's own C glue, front end and dms-core, on
640 × 480 RGB565 frames with the 0.77 focal constant. The gaze label turns with the camera (`s' = M R M s`). Every
placement gets 2 chains × 12 consecutive frames per session = 456 frames. Each chain starts from the detector
(acquisition) and tracks after that, as on the board. The engine quality state, the landmarks, the landmark box,
the head pose and the face luma are logged per frame. 988 placements and 450 k frames were rendered in total.

Existing evidence, re-read and partly re-analysed:

- the R3 gaze placement-grid predictions (`dms-student-work/esp_gaze/r3/R3/bench/preds_grid.npz`, 23,445
  frames, az −50…+50 × el −20…+40, face centred, 650 mm);
- esp-landmarks REPORT.md section 4.2 (per-cell face-lost and eye-rect failure rates of the deployed landmark models);
- the real-drive LBW replay cache (`tests/data/lbw_inputs_257d2f3aa1.npz`) and teacher landmarks
  (`lbw_dense_mesh15_track.npz`, 121,805 frames, 75 sessions), used for the head-movement envelope;
- `docs/COMPACT_PIPELINE.md` and PROD_SPEC section 3: gaze error by head yaw on real held-out frames
  (4.63 / 6.14 / 7.95 / 11.28° for |yaw| 0–10 / 10–20 / 20–30 / > 30°).

Two sources say nothing about aiming: the 100-Driver landmarks (`d100_inputs.npz`) and `tools/noface_eval.py`.

## 3. Evidence

All rows are medians over the 19 held-out sessions. "acq" = the face found on the chain's first frame;
"tracked" = frames 3–12; m l/r/t/b = the device's landmark-box margin to the left / right / top / bottom edge,
in IOD units.

### 3.1 Position in the frame (650 mm, camera straight ahead, 10° below the eyes)

Horizontal (`off_y` 0). bx is the eye midpoint in frame widths:

| off_x | bx | right margin (IOD) | true share of landmarks in frame | tracked | TRACKING | raw err | cerr | c90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.500 | 3.92 | 1.000 | 100 % | 88.7 % | 5.12 | 2.37 | 7.46 |
| +15 | 0.708 | 1.77 | 1.000 | 100 % | 88.7 % | 5.16 | 2.62 | 7.12 |
| +21 | 0.798 | 0.86 | 1.000 | 100 % | 88.4 % | 5.03 | 2.64 | 7.30 |
| +24 | 0.845 | 0.41 | 1.000 | 100 % | 88.7 % | 5.14 | 2.83 | 7.31 |
| +25.5 | 0.870 | 0.19 | 1.000 | 100 % | 88.4 % | 5.32 | 2.74 | 7.47 |
| +27 | 0.895 | −0.01 | 0.990 | 100 % | 88.2 % | 5.64 | 2.75 | 8.10 |
| +28.5 | 0.92 | −0.06 | 0.923 | 100 % | 86.6 % | **10.28** | 3.55 | 10.35 |
| +30 | 0.948 | −0.07 | 0.831 | 95.8 % | 80.0 % | **20.80** | 4.18 | 10.24 |
| +33 | 1.00 | −0.08 | 0.480 | 19.2 % | 12.4 % | 40.58 | 4.75 | 14.16 |

The left side mirrors this: at −27 / −28.5 / −30 the raw error is 5.51 / 9.68 / 20.0°.
The same holds at 450 mm (IOD 0.15): fine at margin 0.17 IOD, raw error 6.13° at −0.05 and 18.7° at −0.07.

Vertical (`off_x` 0). by is aspect-corrected (frame height 0.75):

| off_y | by | top / bottom margin (IOD) | true share in frame | tracked | TRACKING | raw err | cerr | c90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −27 | −0.01 | −0.43 / – | 0.630 | 85.5 % | 23.2 % | 20.5 | 5.19 | 14.6 |
| −24 | 0.04 | −0.19 / – | 0.950 | 100 % | 91.6 % | 14.4 | 2.88 | 8.86 |
| −22.5 | 0.06 | −0.03 / – | 0.990 | 100 % | 89.5 % | 12.2 | 2.96 | 8.51 |
| −21 | 0.08 | 0.13 / – | 1.000 | 100 % | 88.4 % | 10.1 | 2.79 | 8.09 |
| −15 | 0.17 | 0.97 / – | 1.000 | 100 % | 88.4 % | 7.27 | 2.74 | 7.60 |
| 0 | 0.375 | 2.99 / 2.26 | 1.000 | 100 % | 88.7 % | 5.12 | 2.37 | 7.46 |
| +12 | 0.54 | – / 0.60 | 1.000 | 100 % | 88.7 % | 5.09 | 2.91 | 7.55 |
| +15 | 0.585 | – / 0.17 | 1.000 | 100 % | 88.4 % | 5.06 | 3.08 | 7.72 |
| +16.5 | 0.61 | – / −0.05 | 0.983 | 100 % | 88.2 % | 5.17 | 2.99 | 7.77 |
| +18 | 0.63 | – / −0.16 | 0.941 | 94.5 % | 82.9 % | 5.50 | 3.16 | 7.83 |
| +19.5 | 0.65 | – / −0.23 | 0.879 | 75.3 % | 63.2 % | 4.65 | 3.15 | 7.69 |
| +21 | 0.67 | – / −0.29 | 0.692 | 69.7 % | 40.3 % | 6.89 | 3.50 | 9.50 |

Reading:

- The sides and the top fail at margin ≈ 0, which means a landmark outside the frame.
- The bottom tolerates the chin out by about 0.1 IOD and fails from about −0.2 IOD.
- Above the centre the raw error rises steadily (5.1 → 7.3 → 10.1° as the eyes move to the top fifth of the frame)
  while the centred error barely moves (2.4 → 2.8°). This is a constant vertical bias that calibration removes. It
  does not limit placement, but uncalibrated behaviour is slightly worse for a very high face.
- 99 corner placements at 450 mm agree: every placement with all four margins ≥ 0 has cerr ≤ 3.3° and c90 ≤ 9.5°.
- Position barely changes the board's head yaw (−0.1° per degree of camera turn). The head pose read from
  the weak-perspective landmark cloud is the angle the camera sees. No ray correction is needed.

### 3.2 Size (distance), camera straight ahead

Face found from scratch at that distance:

| distance (mm) | IOD (frame widths) | IOD px | acq | tracked | TRACKING | cerr | c90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.267 | 171 | 100 % | 100 % | 86.6 % | 2.53 | 7.76 |
| 400 | 0.170 | 109 | 100 % | 100 % | 88.2 % | 2.52 | 7.28 |
| 650 | 0.105 | 67 | 100 % | 100 % | 88.7 % | 2.37 | 7.46 |
| 725 | 0.095 | 61 | 100 % | 100 % | 88.2 % | 2.48 | 7.34 |
| 750 | 0.092 | 59 | 97.4 % | 97.9 % | 86.1 % | 2.51 | 7.51 |
| 775 | 0.089 | 57 | 97.4 % | 98.4 % | 86.8 % | 2.39 | 7.33 |
| 800 | 0.086 | 55 | 94.7 % | 97.4 % | 85.8 % | 2.38 | 7.37 |
| 850 | 0.081 | 52 | 89.5 % | 94.7 % | 83.2 % | 2.50 | 7.87 |
| 900 | 0.077 | 49 | 89.5 % | 91.3 % | 79.7 % | 2.52 | 7.33 |
| 950 | 0.073 | 47 | 76.3 % | 93.7 % | 82.4 % | 2.41 | 7.62 |
| 1000 | 0.069 | 44 | 65.8 % | 71.3 % | 60.0 % | 2.43 | 7.70 |
| 1100 | 0.063 | 40 | 23.7 % | 35.8 % | 24.2 % | 2.53 | 9.13 |
| 1400 | 0.049 | 31 | 0 % | 0 % | 0 % | – | – |

Face found at 650 mm, then moved back (the tracker alone):

| distance (mm) | IOD | tracked | cerr | c90 |
|---:|---:|---:|---:|---:|
| 1000 | 0.069 | 100 % | 2.53 | 7.44 |
| 1100 | 0.063 | 100 % | 2.67 | 7.83 |
| 1200 | 0.058 | 94.7 % | 2.72 | 9.18 |
| 1300 | 0.054 | 86.8 % | 2.73 | 11.20 |
| 1400 | 0.050 | 81.6 % | 2.65 | 11.28 |

Gaze accuracy does not depend on size. Acquisition (the 128 × 128 letterbox detector) sets the floor, and the
tracker holds to about 0.063. A driver leans back from the aimed posture: the IOD ratio is 0.92 at the 5th
percentile and 0.79 at the 1st (LBW). Aiming at IOD ≥ 0.090 therefore keeps re-acquisition ≥ 95 % in the usual
lean-back and tracking at 100 % in the deepest one (0.79 × 0.090 = 0.071 > 0.063). No upper size limit was found
up to 0.267 (25 cm). A larger face is limited only by the frame margins.

### 3.3 Camera angle to the face (650 mm, face centred)

The board's head yaw / pitch while the driver looks ahead tracks the camera placement. The camera's azimuth to the
driver's right gives head yaw ≈ +0.95 × az. Its elevation above the eyes gives head pitch ≈ −0.9 × el − 3.

Device-twin sweep, tracked % / TRACKING % / cerr / c90 (rows: elevation, + = camera above the eyes looking
down; columns: azimuth, + = camera to the driver's right):

| el \ az | −50 | −40 | −30 | −20 | 0 | +20 | +30 | +40 | +50 |
|---|---|---|---|---|---|---|---|---|---|
| −20 (pitch ≈ +14) | 99.7/86.6/3.47/11.7 | 100/86.3/2.97/10.0 | 100/88.4/3.00/8.6 | 100/87.4/2.70/7.9 | 100/88.9/2.77/7.4 | 100/84.2/3.17/8.0 | 100/83.4/3.37/8.4 | 100/80.5/3.69/10.6 | 97.1/65.0/4.16/10.8 |
| −10 (+5.6) | 98.7/85.5/3.40/11.9 | 100/86.8/3.05/9.6 | 100/88.2/2.82/8.1 | 100/87.6/2.67/7.0 | 100/88.7/2.37/7.5 | 99.5/83.9/2.89/7.9 | 100/82.4/3.08/8.6 | 98.9/79.7/4.01/9.4 | 87.4/58.7/4.17/11.0 |
| 0 (−3) | 100/86.3/3.43/11.6 | 100/87.6/3.08/8.8 | 100/88.4/2.81/8.2 | 100/87.6/2.88/7.2 | 100/88.2/2.57/7.3 | 100/84.7/3.12/7.8 | 100/82.1/3.09/8.9 | 100/81.3/3.37/9.8 | 91.3/69.2/4.29/10.3 |
| +10 (−12) | 96.1/83.4/3.93/11.9 | 100/87.4/3.67/9.6 | 100/88.7/3.04/8.5 | 100/87.4/3.15/8.3 | 100/87.4/3.18/8.7 | 97.4/82.4/3.49/8.7 | 99.7/82.9/3.57/9.2 | 94.7/74.2/4.04/10.3 | 91.1/67.6/4.47/10.7 |
| +20 (−22) | 92.1/77.1/4.16/13.5 | 97.1/85.5/3.93/10.1 | 99.7/88.9/3.33/10.0 | 100/87.9/3.26/8.8 | 100/87.6/3.35/9.1 | 100/84.7/3.45/9.6 | 100/82.1/3.65/9.7 | 92.9/69.7/3.75/9.8 | 75.8/47.9/4.04/11.2 |
| +30 (−30) | 72.1/60.0/4.43/13.3 | 87.6/76.1/3.96/12.3 | 97.1/85.5/3.73/10.3 | 97.6/85.3/3.65/9.9 | 100/87.4/3.72/9.6 | 98.7/82.4/3.59/10.5 | 94.7/73.7/3.63/10.6 | 88.9/63.9/4.08/11.8 | 44.5/21.3/4.48/11.9 |
| +40 (−40) | 53.7/30.8/5.52/14.7 | 72.6/64.5/4.80/15.7 | 82.1/69.7/4.18/12.3 | 93.9/81.1/4.37/14.0 | 92.9/79.5/4.08/12.7 | 96.8/77.6/3.83/12.9 | 81.8/57.9/4.02/12.6 | 66.1/45.3/4.44/15.8 | 34.7/16.1/4.37/17.4 |

R3 gaze grid (esp-gaze bench, every frame the front end kept), mean raw error in degrees, for comparison:

| el \ az | −50 | −40 | −30 | −20 | −10 | 0 | +10 | +20 | +30 | +40 | +50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +40 | 15.43 | 13.07 | 9.56 | 8.68 | 8.83 | 9.45 | 9.13 | 9.00 | 9.59 | 13.20 | 16.85 |
| +30 | 9.82 | 9.63 | 9.29 | 8.50 | 7.56 | 7.95 | 8.42 | 8.74 | 9.31 | 10.29 | 13.03 |
| +20 | 11.49 | 8.87 | 8.06 | 7.65 | 8.13 | 8.29 | 8.46 | 8.58 | 8.74 | 8.27 | 9.63 |
| +10 | 10.93 | 10.11 | 9.77 | 8.64 | 9.92 | 9.90 | 8.93 | 9.20 | 9.21 | 8.87 | 10.67 |
| 0 | 10.42 | 8.85 | 8.53 | 8.56 | 9.09 | 10.75 | 9.56 | 10.04 | 8.91 | 9.08 | 9.32 |
| −10 | 10.12 | 8.56 | 7.29 | 7.18 | 7.40 | 7.31 | 7.79 | 8.50 | 8.70 | 8.60 | 10.66 |
| −20 | 11.24 | 8.39 | 7.67 | 7.48 | 7.59 | 8.27 | 9.22 | 7.80 | 7.98 | 8.48 | 15.02 |

### 3.4 Look-aways caught, by camera angle (R3 grid, re-analysed)

The R3 grid predictions were re-analysed per (session, cell). The road centre is the median direction, for labels and
predictions separately (as calibration does). A frame counts as a look-away when it is more than 15° from that centre.

| camera | false looks (% of on-road frames) | missed looks (% of off-road frames) | off-road frames |
|---|---:|---:|---:|
| \|az\| 0–10 | 5.0 | 42 | 898 |
| \|az\| 20 | 4.1 | 47 | 537 |
| \|az\| 30 | 3.7 | 55 | 469 |
| \|az\| 40 | 2.9 | 69 | 410 |
| \|az\| 50 | 2.8 | 76 | 272 |
| el −20 … +30 | 3.5–5.6 | 42–51 | 334–427 per row |
| el +40 | 3.4 | 63 | 253 |

The absolute miss rate is high because a fixed 15° frame threshold hits a network that under-reads large gaze
angles (vertical slope 0.3–0.6). The engine works on zones and durations instead. Read the column only as a trend:
flat to ±20°, mild loss at ±30°, heavy from ±40°.

### 3.5 Roll (650 mm, centred)

Camera roll −35 … +35° in 5° steps: tracked 97.1–100 %, cerr 2.27–2.51°, c90 6.9–8.0°, TRACKING 82.4–88.7 %
(lowest at |roll| ≥ 25). No limit was found inside the measured range.

### 3.6 The driver's movement after aiming (the margins the aim must leave)

Real drives (LBW, 75 sessions, 121 k frames, teacher landmarks). This is the outward excursion of each side of the 478-landmark
box from its session median, in IOD units:

| side | p95 | p99 | p99.5 | p99.9 |
|---|---:|---:|---:|---:|
| left | 0.26 | 0.56 | 0.69 | 0.99 |
| right | 0.25 | 0.54 | 0.69 | 0.98 |
| top | 0.14 | 0.37 | 0.53 | 0.97 |
| bottom | 0.14 | 0.23 | 0.28 | 0.38 |

The head yaw moves from its resting value by −39 / +35° (p0.5 / p99.5). The IOD ratio to the session median is
0.74 / 0.79 / 0.92 at p0.5 / p1 / p5. The share of real frames past the engine's 40° TRACKING limit is 0.7 % for a
camera the resting head faces head-on, 2.0–2.1 % at a resting yaw of ±20° and 2.1–4.5 % at ±30° (the off-axis rule
helps from 30°). That 2–4.5 % falls back to HEAD_ONLY, which still detects eyes-off from the head; it is already
inside the TRACKING column above.

---

## 4. The score

`dms/aim.py` (the definition), `dms_aim.c` (the board's), the `aim.*` settings in `dms/config.py` (defaults below):

```
ramp(v, bad, good) = clamp((v - bad) / (good - bad), 0, 1)       # bad may be above good; NaN -> 0
no face, IOD not > 0, or a NaN box, yaw or pitch:  score 0, hint NO_FACE
frame = min(ramp(x0 / iod, 0, 0.55), ramp((1 - x1) / iod, 0, 0.55), ramp(y0 / iod, 0, 0.40), ramp((aspect - y1) / iod, -0.20, 0.10))
size  = ramp(iod, 0.072, 0.090)
angle = ramp(|yaw|, 50, 30) x (1 within -20..+20 deg of pitch, else ramp(pitch, 30, 20) above, ramp(pitch, -35, -20) below)
roll  = ramp(|roll|, 55, 35)        (1 with no roll)
light = ramp(face luma, 20, 30)     (1 with no luma)
score = min(light, frame, size, angle, roll); a good aim from aim.good_score 0.90
```

The hint names the smallest part (ties: light, frame, size, angle, roll): too dark; for the frame too close (no aim
leaves the room) or the nearest edge; too far; for the angle the camera too far to the driver's right or left (the
yaw's sign, swapped when `vehicle.camera_mirrored`) or too high or too low (the pitch's); tilted.

The limits with their evidence:

| key | value | evidence |
|---|---:|---|
| `aim.side_bad_iod` / `aim.side_good_iod` | 0.00 / 0.55 | 3.1: raw error 5.6 deg at -0.01, 10.3 at -0.06; 3.6: p99 of the sides' movement 0.54-0.56 |
| `aim.top_bad_iod` / `aim.top_good_iod` | 0.00 / 0.40 | 3.1: -0.03 still tracked, raw 12 deg; 3.6: p99 0.37 |
| `aim.bottom_bad_iod` / `aim.bottom_good_iod` | -0.20 / 0.10 | 3.1: -0.16 tracked 94.5 %, -0.23 75 %; 3.6: p99 0.23 minus the 0.1-0.15 the chin may be out |
| `aim.iod_bad` / `aim.iod_good` | 0.072 / 0.090 | 3.2: acquisition 76 % at 0.073, >= 97 % from 0.089 |
| `aim.yaw_good_deg` / `aim.yaw_bad_deg` | 30 / 50 | 3.3: reliable to +-30 in every row from el -20 to +10; +-50 tracked 87-97 %, c90 over 10.7 |
| `aim.pitch_up_good_deg` / `aim.pitch_up_bad_deg` | 20 / 30 | 3.3: +14 reliable; 30 extrapolated (no data beyond +14) |
| `aim.pitch_down_good_deg` / `aim.pitch_down_bad_deg` | -20 / -35 | 3.3: -12 reliable, -22 reliable to marginal, -40 unreliable |
| `aim.roll_good_deg` / `aim.roll_bad_deg` | 35 / 55 | 3.5: no loss to +-35; 55 extrapolated |
| `aim.luma_bad` / `aim.luma_good` | 20 / 30 | the engine's `quality.min_brightness`; 30 is a guess (every LBW light level of 33 and more tracked) |
| `aim.good_score` | 0.90 | the good colour and the hint GOOD from here |

### The aim watch's placement

The engine's aim watch (`dms/aim.py`, docs/ENGINE.md "Aim watch and STATUS") scores every face frame with the same ramps
without the light part (a dark cabin is not fixed by moving the camera) and without the frame part, while the driver faces
the road. Where the face sits in the picture is judged by the face-clipping band instead (docs/CLIP_BENCH.md): a face fully
in the frame, even at an edge or off-centre, is never bad placement, and a face clipped even slightly (an overhang of the
landmark box over 0.02 of its size) is bad on every frame at 20 km/h or more, or with no speed, without the head-pose gate.
Its good mark `aim.watch_ok_score` 0.60 lies above every unreliable placement of section 5 (the highest scores 0.58), and its
bad mark `aim.watch_bad_score` 0.50 under the off-axis mounts at the edge of the reliable range (0.55-0.65 at rest, the
camera about 40° to the side): those neither raise the flag nor keep it from clearing. What scores under 0.50 at rest (a face
found only from closer, a steep angle, a strong roll) or is clipped raises it after `aim.watch_raise_s` (2 minutes) of such
frames. The face out of view while the car moves counts as bad too (part `no_face`, `dms/adapter.py` `face_out_moving`): the
runtime's face-lost condition while a live phone reports the car moving, the speed gate open and the engine calibrated. It
raises no alert of its own; only the aim watch counts it.

The re-aim flag carries a severity, the engine's `aim_level` (STATUS `aim_level`): 1 gray when the bad time is a slight clip
(within the gaze cut-offs: left / right 0.06, top 0.25, bottom 0.35), 2 yellow when half of it or more is clipped past a gaze
cut-off, or the placement is bad for size, angle or roll, 3 red when half of it or more is the face mostly off the frame
(left / right 0.25, top 0.40, bottom 0.50) or out of view at speed.

## 5. Validation against the measured placements

Each placement scored at its resting pose: the median of the board-measured inputs over each chain's frames 3-12, the
driver sitting still and looking ahead as the aiming step tells them to (`tools/aim_eval.py report`):

| measured class | placements | score min / median / max | >= 0.9 | <= 0.3 |
|---|---:|---|---:|---:|
| reliable | 204 | 0.00 / 1.00 / 1.00 | 76 % | 11 % |
| marginal | 37 | 0.00 / 0.70 / 1.00 | 32 % | 24 % |
| unreliable | 123 | 0.00 / 0.00 / 0.58 | 0 % | 93 % |

Score at the resting pose by camera angle (650 mm, centred; m marginal, u unreliable):

| el \ az | -50 | -40 | -30 | -20 | -10 | +0 | +10 | +20 | +30 | +40 | +50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -20 | 0.26 u | 0.65 m | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 m | 0.51 m | 0.10 u |
| -10 | 0.04 u | 0.60 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.58 u | 0.15 u |
| +0 | 0.00 u | 0.55 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.58 m | 0.09 u |
| +10 | 0.00 u | 0.60 m | 1.00 | 1.00 | 1.00 m | 1.00 | 1.00 | 1.00 m | 1.00 m | 0.53 u | 0.18 u |
| +20 | 0.11 u | 0.70 m | 1.00 m | 0.93 | 0.80 m | 0.74 m | 0.76 m | 0.89 m | 0.96 m | 0.52 u | 0.10 u |
| +30 | 0.21 u | 0.57 u | 0.63 m | 0.38 m | 0.21 m | 0.18 m | 0.23 m | 0.39 m | 0.51 u | 0.38 u | 0.00 u |
| +40 | 0.00 u | 0.22 u | 0.18 u | 0.00 u | 0.00 u | 0.00 u | 0.00 u | 0.00 u | 0.17 u | 0.17 u | 0.00 u |

No unreliable placement reaches 0.6. The reliable placements under 0.9 are, by design, those reliable only while the
driver keeps still:

- **A face within the movement margin of an edge** (the eye midpoint at 0.85-0.87 frame widths: 0.34-0.76; the 450-mm
  corners with margins of 0.0-0.03 IOD: about 0). The first ordinary head turn (p99 0.55 IOD) puts landmarks outside the
  picture.
- **A face tracked only because it was found closer** (moved back to 800-1100 mm after being found at 650 mm). Each look
  over the shoulder needs a fresh detection, which fails 10-35 % of the time at that size.
- **The camera 40 deg to the driver's left** (0.55-0.65): the gaze error is fine there, but look-aways are missed 69 %
  against 42 % of the time (3.4). The middle colour is the honest answer.

`tests/test_aim.py` holds the fixture to this: every unreliable placement under 0.60, every core placement (|az| <= 30 at
el -20 to +10; 300-725 mm; the edge placements with every margin at its good end; roll +-35) at 0.90 or more, and at least
70 % of the reliable ones at 0.90 or more.

## 6. Where the data is thin

| gap | effect | what to do |
|---|---|---|
| All position, size and angle evidence is **synthetic re-renders** of 7 drivers (19 sessions, 456 frames and 38 acquisitions per placement, so acquisition moves in 2.6 % steps). The renderer models no **lens distortion, vignetting or edge blur** of the OV3660's lens. | The edge limits (margin 0) may be optimistic at the real picture's corners. | HARDWARE_VALIDATION: aim at each edge with the USB viewer and log the score, in_frame and gaze against a target sheet. |
| The OV3660 focal constant has not been measured (PROD_SPEC 15). | Changes the mapping from angle to the picture, not the IOD-unit limits. The size floor is in frame widths and does not depend on focal. | Measure the focal. No aim constant changes. |
| Camera **below** the eyes beyond el −20 (pitch > +14) was not measured. `pitch_up_bad_deg` 30 is extrapolated. | A very low column mount may score too well. | Extend the sweep to el −30/−40 once the renderer supports it. |
| Roll beyond ±35° was not measured. `roll_bad_deg` 55 is extrapolated. | Only matters for a grossly tilted mount. | – |
| **Low light, IR, sunglasses, glare and backlight** are not in any set. `luma_good` 30 is a guess above the engine's 20. | TOO_DARK may fire late or early. | Night aiming in a car is the hardware check. |
| The **movement envelope** comes from LBW (one car layout, 28 drivers). | The margins (p99) may differ for teens or other cabins. | Re-measure from DashPal `features.csv` logs (box columns would have to be logged). |
| The yaw sign → "driver's right" mapping comes from the renderer's convention. | CAM_LEFT and CAM_RIGHT could be swapped on the board. | Board check: mount the DashPal about 40° to the driver's right, look ahead, and expect CAM_RIGHT ("DashPal is too far to your right"). Flip the sign in `dms_aim.c` if it reads CAM_LEFT. |
| Missed-look rates (3.4) have about 50 off-road frames per cell. | Trend only. | – |
| Eye closure / drowsiness against placement was not measured, only gaze and landmarks (the eye model was trained with the same placement renders). | Unknown. | – |
| The QVGA build (`APP_FRAME_SIZE` QVGA) was not measured. | The detector floor is the same in frame widths. The eye crops have half the pixels. | Treat the aim limits as VGA-only until measured. |
| The centred error removes each 12-frame chain's offset, which is optimistic in absolute terms. | Used only to compare placements. | – |

---

## 7. Reproduction

```
python tools/aim_eval.py sweep --out runs/aim       # ~40 min on 15 WSL workers; esp-gaze-synth, LBW, the teacher archive
python tools/aim_eval.py derive runs/aim            # runs/aim_derived.npz
python tools/aim_eval.py cells runs/aim_derived.npz # tests/data/aim_cells.json
python tools/aim_eval.py report                     # the tables of section 5
```

The fixture in the repository comes from two runs of the same sweep code: the angle, position, distance and mix sets
first (logged without the landmark box, so only their centred placements, the angle and distance sets, enter it, with a
frontal face's own extent around the measured eye midpoint: 0.8 / 0.8 / 0.6 / 1.3 IOD), then the far-limit, tracking,
roll, corner and edge sets with the box. The movement envelope (3.6) and the look-away table (3.4) come from the LBW
teacher landmarks and the R3 grid predictions named in section 2.
