# Aim score and its limits

The aim score rates how well the camera is placed to follow the driver's gaze. The dashcam sends it to the phone with the
aiming picture ([`BLE_PROTOCOL.md`](BLE_PROTOCOL.md) section 3.5). This reference defines the score, lists its limits, and
gives the evidence for them. It also says how the engine's aim watch uses the same limits while you drive.

The code is `firmware/components/dms_core/src/dms_aim.c`. Its Python version is `dms/legacy/aim.py`. The limits are the
`aim.*` settings.

## Units

- **IOD**: the distance between the outer corners of the eyes. Margins are in IODs, and the IOD itself is in frame widths.
- **Yaw, pitch, and roll**: the head's angles against the camera while the driver looks at the road, in degrees. Positive
  pitch means that the camera is below the driver's eyes.
- **Aspect**: the frame height in frame widths, which is 0.75 for a full frame.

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

`x0`, `x1`, `y0`, and `y1` are the sides of the box around the face. The score is 0, with the hint for no face, when there
is no face, the IOD isn't positive, or the box, yaw, or pitch is NaN. A score of `aim.good_score` (0.90) or more is a good
aim.

The hint names the lowest part. If parts tie, the order is light, frame, size, angle, and roll:

| Lowest part | Hint |
|---|---|
| light | Too dark |
| frame | The nearest edge, or too close when no aim leaves enough room |
| size | Too far |
| angle | The camera is too far to the driver's right or left, or too high or too low. A mirrored picture swaps right and left (`vehicle.camera_mirrored`, or the vision board's own report). |
| roll | Tilted |

### Score while a phone shows the aiming picture

While the aiming picture runs, the vision board runs only the face detector ([`LINK_PROTOCOL.md`](LINK_PROTOCOL.md),
"Aiming frames"). `firmware/xiao_esp32s3_sense/main/view_relay.c` scores these frames as follows:

- The box is the detector's face box instead of the box around the 478 face landmarks. The IOD is an estimate from the two
  eye points that the detector finds.
- The margins are measured to the sides of the centered square that the phone shows, so the aspect is 1. The size limits
  are scaled so that a face at a given distance gets the same size score as on a full frame.
- The detector gives no yaw or pitch. Both count as 0, so the angle part is 1 and the phone gets no angle hint.

### Worked values

These cases use the default limits and a full frame. `tests/test_aim.py` checks them in C and Python. The box around the
face follows from the eye position and the IOD. Unless the case says otherwise, the eye midpoint is 0.50 frame
widths across and 0.375 down.

| Case | IOD | Score | Hint |
|---|---:|---:|---|
| Centered, 650 mm away, facing the camera | 0.105 | 1.00 | Good |
| Eye midpoint at 0.80 across | 0.120 | 1.00 | Good |
| Eye midpoint at 0.86 across | 0.125 | 0.51 | Right edge |
| Box touches the right edge | 0.132 | 0.00 | Right edge |
| Chin 0.10 IOD below the bottom edge | 0.110 | 0.33 | Bottom edge |
| Very close, but the face fits | 0.260 | 1.00 | Good |
| Too close for any aim | 0.330 | 0.09 | Too close |
| Far away | 0.081 | 0.50 | Too far |
| Yaw 30 degrees | 0.095 | 1.00 | Good |
| Yaw 40 degrees | 0.086 | 0.50 | Camera too far to the driver's right |
| Pitch -27.5 degrees | 0.105 | 0.50 | Camera too high |
| Pitch 25 degrees | 0.105 | 0.50 | Camera too low |
| Yaw 40 and pitch -27.5 degrees | 0.105 | 0.25 | Camera too far to the driver's right |
| Roll 45 degrees | 0.105 | 0.50 | Tilted |
| Face luma 25 | 0.105 | 0.50 | Too dark |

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

While you drive, the engine's aim watch (`dms/aim.py`, and `firmware/components/dms_engine/src/dms_alerts.c` on the board)
checks whether the camera still sees the driver. It judges the face with two measures:

- **Placement:** the lowest of the size, angle, and roll parts. It leaves out the light part, because moving the camera
  doesn't fix a dark cabin, and the frame part, because the clip band covers the face's position.
- **Clip band:** how far the box around the face landmarks reaches past a side of the picture, in box widths or heights. A
  face that is fully in the picture is never bad for its position, even at an edge.

The watch uses the values in the `aim` section of `dms/config_default.json`, which are built into the engine. Changing
`aim.*` in the control board's `config.json` changes only the aim score.

| Key in `aim` | Value | Meaning |
|---|---:|---|
| `watch_bad_score` | 0.50 | A placement below this is bad. |
| `watch_ok_score` | 0.60 | A placement of this or more is good. In between, it's neutral. |
| `watch_head_deg` | 15 | The placement counts only while the head is within this many degrees of its resting pose. |
| `observe_min_kmh` | 20 | The placement and the clip band count at this speed or more, or when the speed is unknown. |
| `watch_raise_s` | 120 | Bad seconds, less the good and neutral ones, that raise the re-aim flag. |
| `watch_clear_s` | 120 | Good seconds, less the bad ones, that clear it. |
| `clip_none_box` | 0.02 | Past this on any side, the band is 1. |
| `clip_gaze_side_box`, `clip_gaze_top_box`, `clip_gaze_bottom_box` | 0.06, 0.25, 0.35 | Past any of these, the band is 2. |
| `clip_off_side_box`, `clip_off_top_box`, `clip_off_bottom_box` | 0.25, 0.40, 0.50 | Past any of these, the band is 3. |
| `level_share`, `level_margin` | 0.5, 0.05 | The share of the bad time that sets the flag's level, and its hysteresis. |

A face that stays out of view while a connected phone reports that the car is moving also counts as bad time. When the watch raises the flag, the engine sends
the `CAMERA_AIM` event and one of these levels:

| Level | Color | Most of the bad time was |
|---:|---|---|
| 1 | Gray | A slightly clipped face |
| 2 | Yellow | A face clipped past the point where the gaze is accurate, or a bad size, angle, or roll |
| 3 | Red | A face mostly out of the picture, or out of view while the car moves |

No unreliable placement in the measurements scores 0.60 or more, so none of them clears the flag. A camera
40 degrees to the driver's side, and at most 20 degrees above or below the eyes, scores 0.51-0.70, so its placement doesn't
raise the flag.

For the order of the rules, the box-shrink test, and the hysteresis, see
[Aim watch and STATUS](ENGINE.md#aim-watch-and-status). For the evidence behind the clip band, see
[`CLIP_BENCH.md`](CLIP_BENCH.md).

## How the limits were measured

The evidence comes from recordings of seven drivers, re-rendered for each camera placement and run through a PC copy of a
face and gaze pipeline. The models in that pipeline aren't the ones on the vision board. `tests/data/aim_cells.json` holds
one row for each measured placement, classed as follows:

| Class | Tracked frames | Median gaze error, offset removed | 90th percentile, offset removed | Median gaze error |
|---|---|---|---|---|
| Reliable (all of these) | 98% or more | 3.3 degrees or less | 9.6 degrees or less | 9 degrees or less |
| Unreliable (any of these) | Under 95% | Over 4.0 degrees | Over 11 degrees | Over 12 degrees |
| Marginal | Neither | Neither | Neither | Neither |

The placements score as follows with the default limits:

| Class | Placements | Lowest score | Median score | Highest score | Share at 0.90 or more |
|---|---:|---:|---:|---:|---:|
| Reliable | 204 | 0.00 | 1.00 | 1.00 | 76% |
| Marginal | 37 | 0.00 | 0.70 | 1.00 | 32% |
| Unreliable | 123 | 0.00 | 0.00 | 0.58 | 0% |

`tests/test_aim.py` checks the score against these placements:

- Every unreliable placement scores under 0.60.
- Every core placement scores 0.90 or more. These are the placements near the center of the reliable range.
- At least 70% of the reliable placements score 0.90 or more.

Some reliable placements score lower on purpose, because they work only while the driver sits still. Examples are a face close
to an edge, and a face that the camera tracks only because it was closer before.

The margins come from 75 recorded drives. This table shows how far each side of the face box moves outward from its median
position, in IODs:

| Side | 95th percentile | 99th percentile | 99.5th percentile | 99.9th percentile |
|---|---:|---:|---:|---:|
| Left | 0.26 | 0.56 | 0.69 | 0.99 |
| Right | 0.25 | 0.54 | 0.69 | 0.98 |
| Top | 0.14 | 0.37 | 0.53 | 0.97 |
| Bottom | 0.14 | 0.23 | 0.28 | 0.38 |

## Known gaps

- The measurements use a 66-degree lens and different face and gaze models from the ones on the vision board. The limits aren't
  confirmed for the vision board's OV5647 camera.
- The renders don't model lens distortion or edge blur, so the edge limits might be too loose in the picture's corners.
- Low light, infrared light, sunglasses, glare, and backlight aren't measured.
- The movement figures come from one car layout and 28 drivers.
- The aiming picture gives no angle hint, so a camera that is far to the side, too high, or too low can still get a good
  score during setup. The aim watch checks the angle later, while you drive.
- The hints aren't confirmed on a mounted device. [`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md) section 1d has the
  checks.
