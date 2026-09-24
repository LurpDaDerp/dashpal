"""Synthetic feature streams for the rule tests and the C parity test (spec "Validation plan"
stage 1: "dms-core reads logged or synthetic feature streams and must reproduce exact event
times").

``Driver`` produces ``FrameInput`` records directly - no landmarks - so every rule edge can be
placed to the millisecond: a gaze target is given in the spec's driver-relative terms (yaw
positive toward the passenger, pitch up, degrees from the road centre) and converted into the
camera-frame gaze a mount with an arbitrary offset would read.
"""

from __future__ import annotations

import math
import random

from dms.config import DmsConfig
from dms.face_geometry import SIGNATURE_LEN
from dms.features import FrameInput
from dms.util import angles_to_vector, reference_rotation, vector_to_angles
from dms.zones import driver_frame_sign

BASE_SIGNATURE = [49.2, 91.5, 107.4, 56.9, 47.1, 94.3, 101.6, 66.5, 93.9, 95.1]


class Driver:
    def __init__(self, cfg: DmsConfig | None = None, fps: float = 30.0, centre=(8.0, -6.0), head_base=(12.0, -4.0),
                 ear_open: float = 0.30, closed_frac: float = 0.25, mar_neutral: float = 0.03, mouth_w: float = 0.95,
                 speed: float = 60.0, yaw_rate: float = 0.0, seed: int = 1, noise: float = 0.6, blinks: bool = True,
                 signature=None, t0: float = 0.0):
        self.cfg = cfg or DmsConfig()
        self.sign = driver_frame_sign(self.cfg)
        self.fps = fps
        self.centre = centre
        self.rot = reference_rotation(angles_to_vector(*centre))
        self.head_base = head_base
        self.ear_open, self.closed_frac = ear_open, closed_frac
        self.mar_neutral, self.mouth_w = mar_neutral, mouth_w
        self.speed, self.yaw_rate = speed, yaw_rate
        self.rng = random.Random(seed)
        self.noise = noise
        self.blinks = blinks
        self.signature = list(signature or BASE_SIGNATURE)
        self.t = t0
        self.frames: list[FrameInput] = []
        self.next_blink = self.t + self.rng.uniform(2.5, 4.5)
        self.box = (0.5, 0.45)
        self.iod = 0.12
        self.local_min = math.nan

    # ------------------------------------------------------------------ one frame
    def frame(self, yaw_p: float = 0.0, pitch: float = 0.0, head=None, openness: float = 1.0, mar=None, mouth_w=None,
              face: bool = True, gaze: bool = True, speed=None, yaw_rate=None, noise=None, head_offset=(0.0, 0.0)) -> FrameInput:
        n = self.noise if noise is None else noise
        x = FrameInput(t=round(self.t, 9), speed_kmh=self.speed if speed is None else speed,
                       yaw_rate_dps=self.yaw_rate if yaw_rate is None else yaw_rate, local_min=self.local_min)
        if face:
            gy = yaw_p + self.rng.gauss(0.0, n)
            gp = pitch + self.rng.gauss(0.0, n)
            v = self.rot @ angles_to_vector(gy / self.sign, gp)
            if gaze:
                x.gaze_yaw, x.gaze_pitch = vector_to_angles(v)
            hy, hp = head if head is not None else (0.5 * yaw_p, 0.4 * pitch)
            x.face, x.det_score, x.in_frame = True, 1.0, 1.0
            x.head_yaw = self.head_base[0] + hy / self.sign + head_offset[0] + self.rng.gauss(0.0, 0.3)
            x.head_pitch = self.head_base[1] + hp + head_offset[1] + self.rng.gauss(0.0, 0.3)
            x.head_roll = self.rng.gauss(0.0, 0.3)
            closed = self.closed_frac * self.ear_open
            ear = closed + openness * (self.ear_open - closed)
            x.ear_r = ear + self.rng.gauss(0.0, 0.004)
            x.ear_l = ear + self.rng.gauss(0.0, 0.004)
            x.eye_w_r = x.eye_w_l = 0.36
            x.vis_r = x.vis_l = 1.0
            x.mar = (self.mar_neutral if mar is None else mar) + abs(self.rng.gauss(0.0, 0.003))
            x.mouth_w = (self.mouth_w if mouth_w is None else mouth_w) + self.rng.gauss(0.0, 0.005)
            x.iod = self.iod + self.rng.gauss(0.0, 0.0005)
            x.box_x = self.box[0] + self.rng.gauss(0.0, 0.002)
            x.box_y = self.box[1] + self.rng.gauss(0.0, 0.002)
            x.brightness = 120.0
            x.sig = [s + self.rng.gauss(0.0, 0.4) for s in self.signature]
        self.frames.append(x)
        self.t += 1.0 / self.fps
        return x

    def shift_posture(self, dyaw: float = 0.0, dpitch: float = 0.0, box=(0.0, 0.0), iod_ratio: float = 1.0, head=(0.0, 0.0)) -> "Driver":
        """The driver sits differently from now on: the road-centre gaze (camera frame), the face box,
        the head distance (IOD) and the resting head pose all move."""

        self.centre = (self.centre[0] + dyaw, self.centre[1] + dpitch)
        self.rot = reference_rotation(angles_to_vector(*self.centre))
        self.head_base = (self.head_base[0] + head[0], self.head_base[1] + head[1])
        self.box = (self.box[0] + box[0], self.box[1] + box[1])
        self.iod *= iod_ratio
        return self

    def _n(self, seconds: float) -> int:
        return int(round(seconds * self.fps))

    # ------------------------------------------------------------------ segments
    def road(self, seconds: float, scan: float = 2.5, **kw) -> "Driver":
        """Normal driving: the gaze wanders around the road centre, blinks every 3-5 s."""

        # the gaze wanders around the road centre: an AR(1) process with a 1-s correlation time and
        # a standard deviation of ``scan`` deg (yaw) / 0.6 x scan (pitch), independent of the frame rate
        phi = math.exp(-1.0 / (self.fps * 1.0))
        k = math.sqrt(1.0 - phi * phi)
        wy = self.rng.gauss(0.0, scan)
        wp = self.rng.gauss(0.0, 0.6 * scan)
        for _ in range(self._n(seconds)):
            wy = phi * wy + k * self.rng.gauss(0.0, scan)
            wp = phi * wp + k * self.rng.gauss(0.0, 0.6 * scan)
            # blinks are 0.2-s intervals every 3-5 s: a slow camera samples them only now and then
            while self.blinks and self.t >= self.next_blink + 0.2:
                self.next_blink += self.rng.uniform(3.0, 5.0)
            openness = 0.05 if self.blinks and self.next_blink <= self.t < self.next_blink + 0.2 else 1.0
            self.frame(wy, wp, openness=openness, **kw)
        return self

    def glance(self, yaw_p: float, pitch: float, seconds: float, head_share: float = 0.5, **kw) -> "Driver":
        for _ in range(self._n(seconds)):
            self.frame(yaw_p, pitch, head=(head_share * yaw_p, head_share * pitch), **kw)
        return self

    def hold(self, seconds: float, **kw) -> "Driver":
        for _ in range(self._n(seconds)):
            self.frame(**kw)
        return self

    def closure(self, seconds: float, openness: float = 0.02, **kw) -> "Driver":
        return self.hold(seconds, openness=openness, **kw)

    def lost(self, seconds: float, **kw) -> "Driver":
        return self.hold(seconds, face=False, **kw)

    def yawn(self, high_s: float = 3.0, ramp_s: float = 0.6, peak: float = 0.7, **kw) -> "Driver":
        n_r, n_h = self._n(ramp_s), self._n(high_s)
        for k in range(n_r):
            self.frame(mar=self.mar_neutral + (peak - self.mar_neutral) * (k + 1) / n_r, openness=0.7, **kw)
        for _ in range(n_h):
            self.frame(mar=peak, openness=0.6, **kw)
        for k in range(n_r):
            self.frame(mar=peak - (peak - self.mar_neutral) * (k + 1) / n_r, openness=0.8, **kw)
        return self

    def talk(self, seconds: float, rate_hz: float = 5.0, peak: float = 0.65, **kw) -> "Driver":
        for k in range(self._n(seconds)):
            ph = 0.5 - 0.5 * math.cos(2 * math.pi * rate_hz * k / self.fps)
            self.frame(mar=self.mar_neutral + (peak - self.mar_neutral) * ph, **kw)
        return self

    def laugh(self, seconds: float = 3.0, peak: float = 0.7, width: float = 1.25, **kw) -> "Driver":
        n = self._n(0.6)
        for k in range(n):
            f = (k + 1) / n
            self.frame(mar=self.mar_neutral + (peak - self.mar_neutral) * f, mouth_w=self.mouth_w * (1 + (width - 1) * f), **kw)
        self.hold(seconds, mar=peak, mouth_w=self.mouth_w * width, **kw)
        for k in range(n):
            f = 1 - (k + 1) / n
            self.frame(mar=self.mar_neutral + (peak - self.mar_neutral) * f, mouth_w=self.mouth_w * (1 + (width - 1) * f), **kw)
        return self

    def nod(self, depth: float = 22.0, drop_s: float = 0.5, low_s: float = 0.6, rise_s: float = 0.3, openness: float = 0.1) -> "Driver":
        for k in range(self._n(drop_s)):
            f = (k + 1) / self._n(drop_s)
            self.frame(0.0, -depth * f, head=(0.0, -depth * f), openness=openness)
        self.hold(low_s, pitch=-depth, head=(0.0, -depth), openness=openness)
        for k in range(self._n(rise_s)):
            f = 1 - (k + 1) / self._n(rise_s)
            self.frame(0.0, -depth * f, head=(0.0, -depth * f), openness=0.9)
        return self

    def look_down(self, seconds: float, openness: float, head_pitch: float = -22.0, gaze_pitch: float = -30.0,
                  ramp_s: float = 1.5, **kw) -> "Driver":
        """A slow look down (not a nod: the head moves < 15 deg per second), a hold with the given
        lid openness, and a slow return."""

        n = self._n(ramp_s)
        for k in range(n):
            f = (k + 1) / n
            self.frame(0.0, gaze_pitch * f, head=(0.0, head_pitch * f), **kw)
        self.hold(seconds, pitch=gaze_pitch, head=(0.0, head_pitch), openness=openness, **kw)
        for k in range(n):
            f = 1 - (k + 1) / n
            self.frame(0.0, gaze_pitch * f, head=(0.0, head_pitch * f), **kw)
        return self

    def calibrated(self, seconds: float = 75.0) -> "Driver":
        """Straight driving long enough for Stage 1 (and past the 60-s warm-up)."""

        return self.road(seconds)


def run(frames, cfg: DmsConfig | None = None, core=None):
    from dms.engine import DmsCore

    core = core or DmsCore(cfg)
    outs = [core.step(x) for x in frames]
    return core, outs


def events(outs, name: str | None = None, audible: bool | None = None):
    out = []
    for o in outs:
        for e in o.events:
            if (name is None or e.type.value == name) and (audible is None or e.audible == audible):
                out.append(e)
    return out
