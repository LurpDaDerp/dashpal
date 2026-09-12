"""Fallback per-frame landmark features, used only when ``dms.features`` (the sibling
module) is not importable.  Same field names as the real ``FrameFeatures``."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .gaze_inputs import (
    eye_aspect_ratios, eye_center_and_iod, eye_visibility, iris_x_in_eye, landmark_validity,
    mouth_aspect_ratio, row_statistics,
)
from .util import head_direction, vector_to_angles


@dataclass
class FrameFeatures:
    t: float
    face_present: bool
    ear_right: float = math.nan
    ear_left: float = math.nan
    ear: float = math.nan
    mar: float = math.nan
    iris_x_in_eye: float = math.nan
    iris_y_in_aperture: float = math.nan
    aperture: float = math.nan
    stats: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))
    eye_visibility: tuple[float, float] = (1.0, 1.0)
    in_frame_fraction: float = 0.0
    eye_center: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    iod: float = math.nan
    head_dir: np.ndarray | None = None
    head_yaw: float = math.nan
    head_pitch: float = math.nan
    head_roll: float = math.nan


def compute_features(t: float, landmarks, width: int, height: int, cloud, validity=None,
                     rotation=None, eye_gate=(0.45, 0.65)) -> FrameFeatures:
    if landmarks is None or cloud is None:
        return FrameFeatures(t=float(t), face_present=False)
    valid = landmark_validity(landmarks) if validity is None else np.asarray(validity, dtype=np.float32)
    stats = row_statistics(cloud)
    vis = eye_visibility(cloud, *eye_gate)
    er, el = eye_aspect_ratios(cloud)
    ears = [e for e, v in ((er, vis[0]), (el, vis[1])) if v >= 0.5 and math.isfinite(e)]
    ear = float(np.mean(ears)) if ears else (float(np.nanmean([er, el])) if math.isfinite(er) or math.isfinite(el) else math.nan)
    center, iod = eye_center_and_iod(landmarks, width, height)
    feat = FrameFeatures(
        t=float(t), face_present=True, ear_right=er, ear_left=el, ear=ear, mar=mouth_aspect_ratio(cloud),
        iris_x_in_eye=iris_x_in_eye(cloud), iris_y_in_aperture=float(stats[1]), aperture=float(stats[0]),
        stats=np.asarray(stats, dtype=np.float64), eye_visibility=(float(vis[0]), float(vis[1])),
        in_frame_fraction=float(valid.mean()), eye_center=np.asarray(center, dtype=np.float64), iod=float(iod),
    )
    if rotation is not None:
        r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        d = head_direction(r)
        feat.head_dir = d
        feat.head_yaw, feat.head_pitch = vector_to_angles(d)
        # roll: the head's x axis in stored convention, angle in the image plane
        m = np.diag([1.0, 1.0, -1.0]) @ r @ np.diag([1.0, 1.0, -1.0])
        ex = m @ np.asarray([1.0, 0.0, 0.0])
        feat.head_roll = math.degrees(math.atan2(-ex[1], ex[0]))
    return feat
