"""Synthetic driver streams for the rule-engine tests (no camera, no network)."""

from __future__ import annotations

import math

import numpy as np

from dms.monitor import FrameFeatures, GazeQuality
from dms.util import angles_to_vector, vector_to_angles


class SyntheticDriver:
    """Frames at ``fps`` of a driver whose road-attending gaze sits at ``(yaw0, pitch0)`` in
    the camera frame with Gaussian scanning noise; ``glance(left, up)`` makes the next
    frames look at a driver-relative target (eyes moving accordingly).  Produces the
    ``(t, gaze_vec, rotation, FrameFeatures)`` tuples ``DriverMonitor.process_prediction``
    expects.  ``image_right_is_driver_left`` is assumed, so driver-left = +yaw."""

    def __init__(self, yaw0: float = 5.0, pitch0: float = -3.0, fps: float = 30.0, noise_deg: float = 2.0, seed: int = 0,
                 head_yaw: float = 4.0, head_pitch: float = -2.0, iris_x0: float = -0.02, iris_y0: float = -0.01, ear_open: float = 0.32):
        self.yaw0, self.pitch0, self.fps, self.noise = yaw0, pitch0, fps, noise_deg
        self.rng = np.random.default_rng(seed)
        self.head_yaw0, self.head_pitch0 = head_yaw, head_pitch
        self.iris_x0, self.iris_y0, self.ear_open = iris_x0, iris_y0, ear_open
        self.k = 0
        self.t0 = 0.0

    @property
    def t(self) -> float:
        return self.t0 + self.k / self.fps

    def frame(self, left: float = 0.0, up: float = 0.0, *, head_follow: float = 0.5, eyes_open: bool = True,
              ear: float | None = None, mar: float = 0.2, face: bool = True, noise: float | None = None,
              in_frame: float = 1.0, iod: float = 0.12, center=(0.5, 0.4),
              head_left: float | None = None, head_up: float | None = None):
        """``head_left`` / ``head_up``: head deviation (deg) from the resting pose, overriding
        ``head_follow`` x the glance (e.g. a head dropped toward the lap while the gaze reads the road)."""
        t = self.t
        self.k += 1
        if not face:
            return t, None, None, FrameFeatures(t=t, face_present=False)
        n = self.noise if noise is None else noise
        gy = self.yaw0 + left + self.rng.normal(0, n)
        gp = self.pitch0 + up + self.rng.normal(0, n)
        gaze = angles_to_vector(gy, gp)
        hy = self.head_yaw0 + (head_follow * left if head_left is None else head_left) + self.rng.normal(0, 0.5)
        hp = self.head_pitch0 + (head_follow * up if head_up is None else head_up) + self.rng.normal(0, 0.5)
        head_dir = angles_to_vector(hy, hp)
        eye_left = (1.0 - head_follow) * left if head_left is None else left - head_left
        eye_up = (1.0 - head_follow) * up if head_up is None else up - head_up
        ix = self.iris_x0 + 0.008 * eye_left + self.rng.normal(0, 0.003)
        iy = self.iris_y0 + 0.005 * eye_up + self.rng.normal(0, 0.003)
        e = (self.ear_open if eyes_open else 0.06) if ear is None else ear
        aperture = e * 1.0
        stats = np.asarray([aperture, iy, -0.21, -0.9])
        feat = FrameFeatures(t=t, face_present=True, ear_right=e, ear_left=e, ear=e, mar=mar, iris_x_in_eye=ix, iris_y_in_aperture=iy,
                             aperture=aperture, stats=stats, eye_visibility=(1.0, 1.0), in_frame_fraction=in_frame,
                             eye_center=np.asarray(center, dtype=np.float64), iod=iod, head_dir=head_dir, head_yaw=hy, head_pitch=hp, head_roll=0.0)
        return t, gaze, np.eye(3), feat

    def run(self, monitor, seconds: float, **kw):
        outs = []
        n = int(round(seconds * self.fps))
        for _ in range(n):
            t, g, r, f = self.frame(**kw)
            outs.append(monitor.process_prediction(t, g, r, f))
        return outs


def quality_for(feat: FrameFeatures, eyes_open: bool = True) -> GazeQuality:
    return GazeQuality(face_present=feat.face_present, in_frame_fraction=feat.in_frame_fraction if feat.face_present else 0.0,
                       eyes_open=eyes_open and feat.face_present, eye_visibility=(1.0, 1.0), head_speed_deg_s=0.0,
                       usable=feat.face_present and eyes_open)
