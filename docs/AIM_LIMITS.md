# Aim score and its limits

The aim score rates how well the camera is placed to follow the driver's gaze. The dashcam sends it to the phone with the
aiming picture ([`BLE_PROTOCOL.md`](BLE_PROTOCOL.md) section 3.5). This reference defines the score, lists its limits, and
gives the evidence for them.

The code is `firmware/components/dms_core/src/dms_aim.c`. Its Python version is `dms/legacy/aim.py`. The limits are the
`aim.*` settings.

## Units

- **IOD**: the distance between the outer corners of the eyes. Margins are in IODs, and the IOD itself is in frame widths.
- **Yaw, pitch, and roll**: the head's angles against the camera while the driver looks at the road, in degrees. Positive
  pitch means that the camera is below the driver's eyes.
- **Aspect**: the frame height in frame widths, which is 0.75.

## How the score is calculated

Each part is a ramp from 0 at its bad limit to 1 at its good limit. The score is the lowest part. With the default limits:

```
ramp(v, bad, good) = clamp((v - bad) / (good - bad), 0, 1)       # bad may be above good; NaN -> 0

frame = min(ramp(x0 / iod, 0, 0.55), ramp((1 - x1) / iod, 0, 0.55), ramp(y0 / iod, 0, 0.40), ramp((aspect - y1) / iod, -0.20, 0.10))
size  = ramp(iod, 0.072, 0.090)
angle = ramp(|yaw|, 50, 30) x (1 within -20..+20 deg of pitch, else ramp(pitch, 30, 20) above, ramp(pitch, -35, -20) below)
roll  = ramp(|roll|, 55, 35)        # 1 with no roll
light = ramp(face luma, 20, 30)     # 1 with no luma
score = min(light, frame, size, angle, roll)
```

`x0`, `x1`, `y0`, and `y1` are the sides of the box around the 478 face landmarks. The score is 0, with the hint for no
face, when there is no face, the IOD isn't positive, or the box, yaw, or pitch is NaN. A score of `aim.good_score` (0.90) or
more is a good aim.

The hint names the lowest part. If parts tie, the order is light, frame, size, angle, and roll:

| Lowest part | Hint |
|---|---|
| light | Too dark |
| frame | The nearest edge, or too close when no aim leaves enough room |
| size | Too far |
| angle | The camera is too far to the driver's right or left, or too high or too low. `vehicle.camera_mirrored` swaps right and left. |
| roll | Tilted |

## Limits

| Setting | Value | Evidence |
|---|---:|---|
| `aim.side_bad_iod` / `aim.side_good_iod` | 0.00 / 0.55 | Gaze breaks down when landmarks leave the picture. While driving, the face moves up to 0.54-0.56 IOD sideways (99th percentile). |
| `aim.top_bad_iod` / `aim.top_good_iod` | 0.00 / 0.40 | The face moves up to 0.37 IOD upward (99th percentile). |
| `aim.bottom_bad_iod` / `aim.bottom_good_iod` | -0.20 / 0.10 | The chin can be 0.1 IOD below the edge without loss. Tracking drops to 94.5% at 0.16 IOD below and 75% at 0.23. The face moves down up to 0.23 IOD (99th percentile). |
| `aim.iod_bad` / `aim.iod_good` | 0.072 / 0.090 | The detector finds 97% or more of faces from an IOD of 0.089, and 76% at 0.073. Gaze accuracy doesn't depend on size. |
| `aim.yaw_good_deg` / `aim.yaw_bad_deg` | 30 / 50 | Tracking and gaze are reliable to 30 degrees. At 50 degrees, tracking drops to 87-97% in some placements, and gaze errors grow. |
| `aim.pitch_up_good_deg` / `aim.pitch_up_bad_deg` | 20 / 30 | Reliable at +14 degrees, the highest angle measured. Both limits are extrapolated. |
| `aim.pitch_down_good_deg` / `aim.pitch_down_bad_deg` | -20 / -35 | Reliable at -12 degrees, borderline at -22, and unreliable at -40. |
| `aim.roll_good_deg` / `aim.roll_bad_deg` | 35 / 55 | No loss up to 35 degrees, the highest angle measured. The bad limit is extrapolated. |
| `aim.luma_bad` / `aim.luma_good` | 20 / 30 | Estimates, not measured. |
| `aim.good_score` | 0.90 | The score at which the phone shows a good position. |

## Aim watch

While the driver faces the road, the engine's aim watch (`dms/aim.py`) scores each frame with the same parts except
light, because moving the camera doesn't fix a dark cabin. A score below `aim.watch_bad_score` (0.50) is bad, and a score of
`aim.watch_ok_score` (0.60) or more is good. When the bad time, less the other time, reaches `aim.watch_raise_s` (120
seconds), the watch reports that the camera needs re-aiming. The same amount of good time, less the bad time, clears it
(`aim.watch_clear_s`).

## How the limits were measured

The evidence comes from recordings of seven drivers, re-rendered for each camera placement and run through a PC copy of
the face and gaze pipeline. The movement figures come from 75 recorded drives. `tests/data/aim_cells.json` holds one row
for each measured placement, classed as follows:

| Class | Tracked frames | Median gaze error, offset removed | 90th percentile, offset removed | Median gaze error |
|---|---|---|---|---|
| Reliable (all of these) | 98% or more | 3.3 degrees or less | 9.6 degrees or less | 9 degrees or less |
| Unreliable (any of these) | Under 95% | Over 4.0 degrees | Over 11 degrees | Over 12 degrees |
| Marginal | Neither | Neither | Neither | Neither |

`tests/test_aim.py` checks the score against these placements:

- Every unreliable placement scores under 0.60.
- Every core placement scores 0.90 or more. These are the placements near the center of the reliable range.
- At least 70% of the reliable placements score 0.90 or more.

Some reliable placements score lower on purpose, because they work only while the driver sits still. Examples are a face close
to an edge, and a face that the camera tracks only because it was closer before.

## Known gaps

- The measurements use a 66-degree lens and different face and gaze models from the ones on the vision board. The limits aren't
  confirmed for the vision board's OV5647 camera.
- The renders don't model lens distortion or edge blur, so the edge limits might be too loose in the picture's corners.
- Low light, infrared light, sunglasses, glare, and backlight aren't measured.
- The movement figures come from one car layout and 28 drivers.
- The right and left hints aren't confirmed on a mounted device. [`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md)
  section 1d has the check.
