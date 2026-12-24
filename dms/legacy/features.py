"""The per-frame feature record: what the engine (dms-core) consumes, and how it is computed
from one frame's landmarks (spec "Per-frame features").

The engine never sees pixels: a ``FrameInput`` holds the gaze (camera frame, from the gaze
network), the head pose (landmark Procrustes, ``face_geometry``), both eyes' aspect ratios and
projected widths, the mouth opening and width, the face position and size, optional image
quality numbers, the face-shape signature and the vehicle context.  The same record is the CSV
row of the feature log (``FIELDS``), so logged or synthetic streams replay through the engine
exactly (``dms/replay.py``).  The C twin is ``dms_features.c`` / ``dms_frame_input_t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

from .aim import aim_input, aim_placement
from .config import AimConfig
from .face_geometry import SIGNATURE_LEN, head_rotation, signature
from .gaze_inputs import eye_aspect_ratios, eye_center_and_iod, eye_visibility, iris_in_head, landmark_validity, weak3d_cloud
from .util import head_direction, vector_to_angles

NAN = math.nan
MOUTH_INNER = (13, 14)
MOUTH_CORNERS = (61, 291)


@dataclass
class FrameInput:
    t: float
    face: bool = False
    det_score: float = NAN        # face-presence confidence (0-1)
    in_frame: float = NAN         # share of the 478 landmarks inside the image
    gaze_yaw: float = NAN         # camera frame, degrees (+ image right)
    gaze_pitch: float = NAN       # (+ up); NaN = no gaze this frame
    gaze_age: float = 0.0         # seconds since the gaze network produced this gaze (ESP32 skip frames)
    head_yaw: float = NAN         # camera frame (+ face toward image right)
    head_pitch: float = NAN
    head_roll: float = NAN
    ear_r: float = NAN            # 6-point eye aspect ratios on the weak3d cloud (subject's right / left eye)
    ear_l: float = NAN
    eye_w_r: float = NAN          # projected eye widths (the nearer eye is the wider one)
    eye_w_l: float = NAN
    vis_r: float = NAN            # far-eye gate visibility (1 readable, 0 hidden)
    vis_l: float = NAN
    mar: float = NAN              # inner-lip gap (13-14) / mouth width (61-291)
    mouth_w: float = NAN          # mouth width / outer-eye-corner distance (3-D): the smile cue
    iod: float = NAN              # projected interocular distance, frame widths
    box_x: float = NAN            # eye midpoint, aspect-corrected frame-width units
    box_y: float = NAN
    brightness: float = NAN       # mean face luma 0-255 (NaN = unknown)
    sharpness: float = NAN        # Laplacian variance of the face region (NaN = unknown)
    sig: list = field(default_factory=lambda: [NAN] * SIGNATURE_LEN)
    speed_kmh: float = NAN        # NaN = no speed source
    yaw_rate_dps: float = NAN     # + = turning left; NaN = unknown
    local_min: float = NAN        # local minutes since midnight; NaN = unknown
    lower_lid_r: float = NAN      # lower-lid offset from the eye-corner line, eye widths, + = down (looking down drops it,
    lower_lid_l: float = NAN      # closing the eyes raises it: dms/drowsiness.py look-down evidence)
    closed_p_r: float = NAN       # eye-closure probability 0..1 of an eye model head (closed vs looking down); NaN = absent
    closed_p_l: float = NAN
    phone_handheld: float = NAN   # 1 on the frame the device's behaviour model + temporal rule saw a handheld phone at the
                                  # ear, 0 otherwise; NaN = no behaviour model (PHONE_HANDHELD never fires)
    phone_live: float = NAN       # 1 while a linked phone is live (its last state update within its TTL), 0 with none;
                                  # NaN = no phone link known (the no-face rules then go by the speed alone)
    scene_luma: float = NAN       # mean luma 0-255 of the whole frame (step 8) on every frame, with or without a face; NaN =
                                  # unknown (the no-face rule's too-dark / too-bright test is then off)
    iris_x: float = NAN           # the pupils' place in the eyes in the head's own frame (gaze_inputs.iris_in_head), eye widths,
    iris_y: float = NAN           # + toward image right / down; NaN = no readable eye (the calibration's eye-centred cue)
    aim_place: float = NAN        # the camera's placement score 0..1 (aim.aim_placement: the aim score without its light part)
    aim_limit: float = NAN        # which part set it: 0 frame, 1 size, 2 angle, 3 roll; -1 no face (the aim watch); NaN = not
                                  # measured (a recording from before the placement existed: the watch then counts nothing)


SCALAR_FIELDS = [f.name for f in fields(FrameInput) if f.name != "sig"]
FIELDS = SCALAR_FIELDS[:SCALAR_FIELDS.index("sharpness") + 1] + [f"sig{k}" for k in range(SIGNATURE_LEN)] + SCALAR_FIELDS[SCALAR_FIELDS.index("sharpness") + 1:]


def to_row(x: FrameInput) -> list[float]:
    out: list[float] = []
    for name in FIELDS:
        if name.startswith("sig") and name[3:].isdigit():
            out.append(float(x.sig[int(name[3:])]))
        else:
            v = getattr(x, name)
            out.append(float(v))
    return out


def from_row(row) -> FrameInput:
    x = FrameInput(t=float(row[0]))
    sig = [NAN] * SIGNATURE_LEN
    for name, v in zip(FIELDS, row):
        v = float(v)
        if name.startswith("sig") and name[3:].isdigit():
            sig[int(name[3:])] = v
        elif name == "face":
            x.face = bool(v >= 0.5)
        else:
            setattr(x, name, v)
    x.sig = sig
    return x


def head_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) of a head rotation ``R`` (column-vector, head-to-camera): yaw / pitch of
    the face-forward direction ``diag(1,1,-1) R diag(1,1,-1) e_z`` (+ = image right / up), roll =
    ``atan2(-R01, R11)`` (+ = the top of the head leaning toward image right)."""

    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    yaw, pitch = vector_to_angles(head_direction(r))
    roll = math.degrees(math.atan2(-r[0, 1], r[1, 1]))
    return yaw, pitch, roll


def extract(t: float, landmarks: np.ndarray | None, width: int, height: int, gaze_vec=None, det_score: float = 1.0,
            gaze_age: float = 0.0, brightness: float = NAN, sharpness: float = NAN, speed_kmh: float = NAN,
            yaw_rate_dps: float = NAN, local_min: float = NAN, eye_gate: tuple[float, float] = (0.45, 0.65),
            cloud: np.ndarray | None = None, aim_cfg: AimConfig | None = None) -> FrameInput:
    """One frame's record.  ``landmarks`` MediaPipe-normalized (478, 3) or None (no face);
    ``gaze_vec`` the network's stored-convention unit gaze (None = no gaze this frame); ``aim_cfg`` the aim.* limits
    of the placement score (None: the defaults)."""

    x = FrameInput(t=float(t), speed_kmh=speed_kmh, yaw_rate_dps=yaw_rate_dps, local_min=local_min,
                   brightness=brightness, sharpness=sharpness, aim_limit=-1.0)     # placement measured: no face until one
    if landmarks is None:
        return x
    lm = np.asarray(landmarks, dtype=np.float64)
    try:
        c = weak3d_cloud(lm, width, height) if cloud is None else np.asarray(cloud, dtype=np.float64)
    except ValueError:
        return x
    x.face = True
    x.det_score = float(det_score)
    x.in_frame = float(np.mean(landmark_validity(lm)))
    if gaze_vec is not None:
        x.gaze_yaw, x.gaze_pitch = vector_to_angles(np.asarray(gaze_vec, dtype=np.float64))
        x.gaze_age = float(gaze_age)
    rotation = head_rotation(c)
    x.head_yaw, x.head_pitch, x.head_roll = head_angles(rotation)
    x.ear_r, x.ear_l = (float(v) for v in eye_aspect_ratios(c))
    x.eye_w_r = math.hypot(c[33, 0] - c[133, 0], c[33, 1] - c[133, 1])
    x.eye_w_l = math.hypot(c[263, 0] - c[362, 0], c[263, 1] - c[362, 1])
    vis = eye_visibility(c, eye_gate[0], eye_gate[1])
    x.vis_r, x.vis_l = float(vis[0]), float(vis[1])
    width3 = math.sqrt(sum((c[MOUTH_CORNERS[0], k] - c[MOUTH_CORNERS[1], k]) ** 2 for k in range(3)))
    gap = math.sqrt(sum((c[MOUTH_INNER[0], k] - c[MOUTH_INNER[1], k]) ** 2 for k in range(3)))
    eyes3 = math.sqrt(sum((c[33, k] - c[263, k]) ** 2 for k in range(3)))
    x.mar = gap / width3 if width3 > 1e-9 else NAN
    x.mouth_w = width3 / eyes3 if eyes3 > 1e-9 else NAN
    centre, iod = eye_center_and_iod(lm, width, height)
    x.iod, x.box_x, x.box_y = float(iod), float(centre[0]), float(centre[1])
    x.sig = [float(v) for v in signature(c)]
    x.lower_lid_r, x.lower_lid_l = lower_lid_offsets(c)
    x.iris_x, x.iris_y = iris_in_head(c, rotation, x.vis_r, x.vis_l)
    place, limit = aim_placement(aim_input(lm, width, height, x, False), aim_cfg if aim_cfg is not None else AimConfig())
    if limit >= 0:
        x.aim_place, x.aim_limit = place, float(limit)
    return x


def lower_lid_offsets(c: np.ndarray) -> tuple[float, float]:
    """(right, left) lower-lid offset (landmarks 145 / 374) from the midpoint of the eye's corners,
    along the eye's normal, in eye widths, + = down in the face.  Looking down drops the lower lid
    with the eyeball; closing the eyes raises it (100-Driver Cam3: +0.027 vs -0.040 eye widths from
    the driver's own drive-safe median on low-openness frames, tools/d100_lookdown_eval.py)."""

    out = []
    for (a, b), lower, sign in (((33, 133), 145, 1.0), ((263, 362), 374, -1.0)):
        ux, uy = c[b, 0] - c[a, 0], c[b, 1] - c[a, 1]
        w = math.sqrt(ux * ux + uy * uy)
        if not w > 1e-9:
            out.append(NAN)
            continue
        mx, my = 0.5 * (c[a, 0] + c[b, 0]), 0.5 * (c[a, 1] + c[b, 1])
        # normal v = (-uy, ux) / w: + = image down for the right eye (outer -> inner points to image right)
        out.append(sign * ((c[lower, 0] - mx) * (-uy) + (c[lower, 1] - my) * ux) / (w * w))
    return out[0], out[1]


def empty(t: float, **context) -> FrameInput:
    return FrameInput(t=float(t), **context)
