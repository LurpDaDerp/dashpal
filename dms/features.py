"""Per-frame landmark features for the rule engines (docs/DESIGN.md §4).

Everything eye-related is computed on the weak3d cloud (aspect-corrected, unit interocular
distance) so it is camera-distance invariant; the eye midpoint and the interocular distance
are reported in frame-width units for the geometry-shift detector.  The C twin lives in
``firmware/components/dms_core/src/gaze_inputs.c``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .gaze_inputs import (
    eye_aspect_ratios,
    eye_center_and_iod,
    eye_visibility,
    iris_x_in_eye,
    mouth_aspect_ratio,
    row_statistics,
)
from .util import angular_distance_deg, head_direction, vector_to_angles

NAN = float("nan")


@dataclass
class FrameFeatures:
    """Landmark-derived measurements of one frame (all angles in degrees).

    ``ear`` is the mean eye aspect ratio over the eyes the far-eye gate still reads
    (visibility >= 0.5); NaN when neither eye is readable.  ``ear_near`` is the closure read
    used by the drowsiness rules: the same mean while the head is near frontal, but the
    NEAR eye alone once the far eye's projected corner width falls below ``near_ratio`` of
    the near eye's (a hallucinated far eye reads EAR up to 0.75 during shoulder checks).  ``head_roll`` is the tilt of the
    head's up axis in the image plane, positive when the top of the head leans toward image
    right (see ``head_angles``).  NaN marks a quantity that could not be computed."""

    t: float
    face_present: bool
    ear_right: float = NAN
    ear_left: float = NAN
    ear: float = NAN
    ear_near: float = NAN
    mar: float = NAN
    iris_x_in_eye: float = NAN
    iris_y_in_aperture: float = NAN
    aperture: float = NAN
    stats: np.ndarray = field(default_factory=lambda: np.full(4, NAN))
    eye_visibility: tuple[float, float] = (0.0, 0.0)
    in_frame_fraction: float = 0.0
    eye_center: np.ndarray = field(default_factory=lambda: np.full(2, NAN))
    iod: float = NAN
    head_dir: np.ndarray | None = None
    head_yaw: float = NAN
    head_pitch: float = NAN
    head_roll: float = NAN


def head_angles(rotation: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """``(head_dir, yaw, pitch, roll)`` of the auxiliary head rotation ``R`` (column-vector,
    source-to-camera, OpenCV axes).

    Yaw / pitch come from the face-forward direction ``diag(1,1,-1) R diag(1,1,-1) e_z``
    (stored convention, ``util.head_direction``): yaw + = the face turned toward image right,
    pitch + = the face turned up.  Roll: the head's physical up axis is ``(0, -1, 0)`` in the
    source frame (image y points down), so ``up = R @ (0, -1, 0) = -R[:, 1]``; its image-plane
    tilt is ``roll = atan2(up_x, -up_y) = atan2(-R[0, 1], R[1, 1])`` — a rotation about the
    camera axis by +θ gives roll +θ, i.e. the top of the head leaning toward image right."""

    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    direction = head_direction(r)
    yaw, pitch = vector_to_angles(direction)
    roll = math.degrees(math.atan2(-r[0, 1], r[1, 1]))
    return direction, yaw, pitch, roll


def compute_features(
    t: float,
    landmarks: np.ndarray,
    width: int,
    height: int,
    cloud: np.ndarray,
    validity: np.ndarray,
    rotation: np.ndarray | None = None,
    eye_gate: tuple[float, float] = (0.45, 0.65),
    near_ratio: float = 0.85,
) -> FrameFeatures:
    """Features of a frame with a detected face.  ``landmarks`` are MediaPipe normalized
    ``(478, 3)``, ``cloud`` the weak3d cloud of the same frame, ``validity`` the ``(478,)``
    in-frame flags, ``rotation`` the network's auxiliary head rotation (optional)."""

    ear_r, ear_l = eye_aspect_ratios(cloud)
    vis = eye_visibility(cloud, eye_gate[0], eye_gate[1])
    readable = [e for e, v in ((ear_r, vis[0]), (ear_l, vis[1])) if v >= 0.5 and math.isfinite(e)]
    ear = float(np.mean(readable)) if readable else NAN
    c = np.asarray(cloud, dtype=np.float64)
    wr = float(np.linalg.norm(c[33, :2] - c[133, :2]))
    wl = float(np.linalg.norm(c[263, :2] - c[362, :2]))
    ear_near = ear
    if wr > 1e-8 and wl > 1e-8 and min(wr, wl) / max(wr, wl) < near_ratio:
        near = ear_r if wr >= wl else ear_l
        ear_near = float(near) if math.isfinite(near) else NAN
    stats = row_statistics(cloud)
    center, iod = eye_center_and_iod(landmarks, width, height)
    feat = FrameFeatures(
        t=float(t),
        face_present=True,
        ear_right=float(ear_r),
        ear_left=float(ear_l),
        ear=ear,
        ear_near=ear_near,
        mar=float(mouth_aspect_ratio(cloud)),
        iris_x_in_eye=float(iris_x_in_eye(cloud)),
        iris_y_in_aperture=float(stats[1]),
        aperture=float(stats[0]),
        stats=np.asarray(stats, dtype=np.float64),
        eye_visibility=(float(vis[0]), float(vis[1])),
        in_frame_fraction=float(np.mean(np.asarray(validity, dtype=np.float64))),
        eye_center=np.asarray(center, dtype=np.float64),
        iod=float(iod),
    )
    if rotation is not None:
        feat.head_dir, feat.head_yaw, feat.head_pitch, feat.head_roll = head_angles(rotation)
    return feat


def empty_features(t: float) -> FrameFeatures:
    """The features of a frame without a face (everything NaN, ``face_present`` False)."""

    return FrameFeatures(t=float(t), face_present=False)


def head_turn_deg(feat: FrameFeatures, head_mode_dir: np.ndarray | None) -> float | None:
    """Angle between the frame's head direction and a reference direction (the driver's
    resting head pose); ``None`` when either is unknown."""

    if feat.head_dir is None or head_mode_dir is None:
        return None
    return angular_distance_deg(feat.head_dir, head_mode_dir)
