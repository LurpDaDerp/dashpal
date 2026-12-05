"""The setup's aim score: how well the camera is placed to follow the driver's gaze (docs/AIM_LIMITS.md).

The dashcam computes it on every frame while the phone's aiming picture runs (firmware: dms_aim.c, the C twin of this
file, held to it by tests/test_aim.py) and sends it in the AIM frame (docs/BLE_PROTOCOL.md section 3.1).  The score
itself never feeds the engine; its placement part (``aim_placement``: every part but the light) does, through the front
end's ``aim_place`` / ``aim_limit`` inputs to the aim watch.

The score is the lowest of five linear ramps, each 0 at its bad end and 1 at its good end (``aim.*`` in dms/config.py):

- frame: the room between the 478-landmark box and each side of the picture, in IODs (the outer-eye-corner distance);
- size: the IOD itself (the detector's acquisition floor);
- angle: head yaw times head pitch against the camera while the driver looks ahead;
- roll: the head's roll (the camera's roll);
- light: the face's mean luma.

With no face it is 0.  The hint names what limits it (``HINT_*``).  Where the face sits in the picture does not matter
as long as the whole face stays inside with room for the driver's normal movement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import AimConfig

# hint codes (the AIM frame's hint byte)
HINT_GOOD = 0
HINT_NO_FACE = 1
HINT_EDGE_LEFT = 2      # sides of the image as the board sends it
HINT_EDGE_RIGHT = 3
HINT_EDGE_TOP = 4
HINT_EDGE_BOTTOM = 5
HINT_TOO_CLOSE = 6
HINT_TOO_FAR = 7
HINT_CAM_RIGHT = 8      # the camera too far to the driver's right
HINT_CAM_LEFT = 9
HINT_CAM_HIGH = 10
HINT_CAM_LOW = 11
HINT_TILTED = 12
HINT_TOO_DARK = 13
AIM_HINTS = ("GOOD", "NO_FACE", "EDGE_LEFT", "EDGE_RIGHT", "EDGE_TOP", "EDGE_BOTTOM", "TOO_CLOSE", "TOO_FAR", "CAM_RIGHT",
             "CAM_LEFT", "CAM_HIGH", "CAM_LOW", "TILTED", "TOO_DARK")


@dataclass
class AimInput:
    face: bool
    x0: float = math.nan       # landmark box, frame widths (0 = the image's left edge)
    x1: float = math.nan
    y0: float = math.nan       # aspect-corrected frame-width units (0 = top, aspect = bottom)
    y1: float = math.nan
    aspect: float = 0.75       # H / W
    iod: float = math.nan      # outer eye corners, frame widths
    yaw: float = math.nan      # head pose against the camera, deg (+ yaw = face toward image right, + pitch = up)
    pitch: float = math.nan
    roll: float = math.nan
    luma: float = math.nan     # mean face luma 0-255 (NaN = unknown)
    mirrored: bool = False     # vehicle.camera_mirrored


@dataclass
class AimResult:
    score: float
    hint: int
    s_frame: float = 0.0
    s_size: float = 0.0
    s_angle: float = 0.0
    s_roll: float = 0.0
    s_light: float = 0.0
    fully_in_frame: bool = False


def ramp(v: float, bad: float, good: float) -> float:
    """0 at bad, 1 at good, linear between and clamped (bad may lie above good); NaN gives 0."""

    if not math.isfinite(v):
        return 0.0
    r = (v - bad) / (good - bad)
    return 0.0 if r < 0.0 else 1.0 if r > 1.0 else r


def aim_box(landmarks: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    """The landmark box (x0, x1, y0, y1) of 478 x 3 MediaPipe-normalized landmarks (x/W, y/H, z/W): x in frame widths, y
    times H / W.  All NaN when a coordinate is not finite."""

    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 3)
    xs, ys = lm[:, 0], lm[:, 1]
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        return math.nan, math.nan, math.nan, math.nan
    k = float(height) / float(width)
    return float(xs.min()), float(xs.max()), float(ys.min()) * k, float(ys.max()) * k


def aim_input(landmarks: np.ndarray | None, width: int, height: int, x, mirrored: bool) -> AimInput:
    """The score's input from one frame: the landmarks (None without a face) and the front end's record ``x``
    (dms.features.FrameInput: iod, head_yaw / head_pitch / head_roll, brightness)."""

    aspect = float(height) / float(width)
    if landmarks is None or not getattr(x, "face", False):
        return AimInput(face=False, aspect=aspect, mirrored=mirrored)
    x0, x1, y0, y1 = aim_box(landmarks, width, height)
    return AimInput(face=True, x0=x0, x1=x1, y0=y0, y1=y1, aspect=aspect, iod=x.iod, yaw=x.head_yaw, pitch=x.head_pitch,
                    roll=x.head_roll, luma=x.brightness, mirrored=mirrored)


def aim_placement(inp: AimInput, cfg: AimConfig) -> tuple[float, int]:
    """``(place, limit)``: the aim score without the light part - the lowest of frame, size, angle and roll, the camera's
    placement alone (a dark cabin is not fixed by moving the camera) - and which of them it is (0 frame, 1 size, 2 angle,
    3 roll; the earlier on a tie).  ``(nan, -1)`` with no face.  It feeds the engine's aim watch (FrameInput.aim_place /
    aim_limit, dms/aim_watch.py), exactly as dms_aim_placement."""

    r = aim_score(inp, cfg)
    if r.hint == HINT_NO_FACE:
        return math.nan, -1
    parts = (r.s_frame, r.s_size, r.s_angle, r.s_roll)
    limit = 0
    for i in range(1, 4):
        if parts[i] < parts[limit]:
            limit = i
    return parts[limit], limit


def aim_score(inp: AimInput, cfg: AimConfig) -> AimResult:
    """The score (0-1) and its hint, exactly as dms_aim_score."""

    if (not inp.face or not inp.iod > 0.0
            or not all(math.isfinite(v) for v in (inp.x0, inp.x1, inp.y0, inp.y1, inp.yaw, inp.pitch))):
        return AimResult(0.0, HINT_NO_FACE)
    iod = inp.iod
    s_left = ramp(inp.x0 / iod, cfg.side_bad_iod, cfg.side_good_iod)
    s_right = ramp((1.0 - inp.x1) / iod, cfg.side_bad_iod, cfg.side_good_iod)
    s_top = ramp(inp.y0 / iod, cfg.top_bad_iod, cfg.top_good_iod)
    s_bottom = ramp((inp.aspect - inp.y1) / iod, cfg.bottom_bad_iod, cfg.bottom_good_iod)
    s_frame = min(s_left, s_right, s_top, s_bottom)
    s_size = ramp(iod, cfg.iod_bad, cfg.iod_good)
    s_yaw = ramp(abs(inp.yaw), cfg.yaw_bad_deg, cfg.yaw_good_deg)
    if inp.pitch > cfg.pitch_up_good_deg:
        s_pitch = ramp(inp.pitch, cfg.pitch_up_bad_deg, cfg.pitch_up_good_deg)
    elif inp.pitch < cfg.pitch_down_good_deg:
        s_pitch = ramp(inp.pitch, cfg.pitch_down_bad_deg, cfg.pitch_down_good_deg)
    else:
        s_pitch = 1.0
    s_angle = s_yaw * s_pitch
    s_roll = ramp(abs(inp.roll), cfg.roll_bad_deg, cfg.roll_good_deg) if math.isfinite(inp.roll) else 1.0
    s_light = ramp(inp.luma, cfg.luma_bad, cfg.luma_good) if math.isfinite(inp.luma) else 1.0
    score = min(s_light, s_frame, s_size, s_angle, s_roll)
    res = AimResult(score, HINT_GOOD, s_frame, s_size, s_angle, s_roll, s_light, s_frame > 0.0)
    if score >= cfg.good_score:
        return res
    # the limiting part; on a tie the earlier of light, frame, size, angle, roll
    parts = (s_light, s_frame, s_size, s_angle, s_roll)
    weakest = 0
    for i in range(1, 5):
        if parts[i] < parts[weakest]:
            weakest = i
    if weakest == 0:
        res.hint = HINT_TOO_DARK
    elif weakest == 1:
        too_wide = (inp.x1 - inp.x0) + 2.0 * cfg.side_good_iod * iod > 1.0
        too_tall = (inp.y1 - inp.y0) + (cfg.top_good_iod + cfg.bottom_good_iod) * iod > inp.aspect
        if too_wide or too_tall:
            res.hint = HINT_TOO_CLOSE
        else:
            sides = (s_left, s_right, s_top, s_bottom)
            side = 0
            for i in range(1, 4):
                if sides[i] < sides[side]:
                    side = i
            res.hint = HINT_EDGE_LEFT + side
    elif weakest == 2:
        res.hint = HINT_TOO_FAR
    elif weakest == 3:
        if s_yaw <= s_pitch:
            res.hint = HINT_CAM_RIGHT if (inp.yaw > 0.0) != bool(inp.mirrored) else HINT_CAM_LEFT
        else:
            res.hint = HINT_CAM_HIGH if inp.pitch < 0.0 else HINT_CAM_LOW
    else:
        res.hint = HINT_TILTED
    return res
