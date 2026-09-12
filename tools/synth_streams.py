"""Synthetic ``FrameFeatures`` streams for the drowsiness tests (no camera, no model).

Each generator returns a list of ``FrameFeatures`` at ``fps`` for ``duration_s`` seconds.
Eye closures follow a raised-cosine EAR dip, yawns a trapezoidal MAR bump, nods a quick
pitch drop with a slower recovery.  The values mimic what MediaPipe landmarks give on real
drivers (open EAR ~0.32, closed ~0.08, MAR ~0.2 at rest, > 0.6 during a yawn).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dms.features import FrameFeatures  # noqa: E402
from dms.util import angles_to_vector  # noqa: E402

EAR_OPEN = 0.32
EAR_CLOSED = 0.08
MAR_REST = 0.20


def make_features(t: float, ear: float, mar: float, head_yaw: float = 0.0, head_pitch: float = 0.0,
                  head_roll: float = 0.0) -> FrameFeatures:
    f = FrameFeatures(t=float(t), face_present=True, ear_right=ear, ear_left=ear, ear=ear, ear_near=ear, mar=mar,
                      iris_x_in_eye=0.0, iris_y_in_aperture=0.0, aperture=0.3,
                      stats=np.asarray([0.3, 0.0, -0.2, -0.9]), eye_visibility=(1.0, 1.0),
                      in_frame_fraction=1.0, eye_center=np.asarray([0.5, 0.4]), iod=0.12)
    if math.isfinite(head_yaw) and math.isfinite(head_pitch):
        f.head_dir = angles_to_vector(head_yaw, head_pitch)
        f.head_yaw, f.head_pitch, f.head_roll = float(head_yaw), float(head_pitch), float(head_roll)
    return f


def _dip(u: float) -> float:
    """Raised-cosine profile in [0, 1] for u in [0, 1] (0 at the ends, 1 in the middle)."""

    return 0.5 * (1.0 - math.cos(2.0 * math.pi * u)) if 0.0 <= u <= 1.0 else 0.0


def _closure_profile(t: float, start: float, duration: float, ramp: float) -> float:
    """1 while closed, with linear ramps of ``ramp`` seconds at both ends."""

    if t < start or t > start + duration:
        return 0.0
    if t < start + ramp:
        return (t - start) / ramp
    if t > start + duration - ramp:
        return (start + duration - t) / ramp
    return 1.0


def _poisson_times(rate_per_min: float, duration_s: float, rng: np.random.Generator, refractory_s: float = 1.0) -> list[float]:
    times, t = [], 0.0
    if rate_per_min <= 0.0:
        return times
    while True:
        t += rng.exponential(60.0 / rate_per_min) + refractory_s
        if t >= duration_s:
            return times
        times.append(t)


def normal_driving(fps: float, duration_s: float, seed: int = 0, *, blink_rate_per_min: float = 15.0,
                   blink_duration_s: float = 0.15, ear_noise: float = 0.01, talking: bool = True,
                   ear_open: float = EAR_OPEN) -> list[FrameFeatures]:
    rng = np.random.default_rng(seed)
    blinks = _poisson_times(blink_rate_per_min, duration_s, rng)
    talk_bursts = [(s, s + rng.uniform(5.0, 10.0)) for s in np.arange(20.0, duration_s, 40.0)] if talking else []
    out = []
    n = int(round(duration_s * fps))
    for k in range(n):
        t = k / fps
        closed = 0.0
        for b in blinks:
            if b <= t <= b + blink_duration_s:
                closed = max(closed, _dip((t - b) / blink_duration_s))
        ear = ear_open - (ear_open - EAR_CLOSED) * closed + rng.normal(0.0, ear_noise)
        mar = MAR_REST + rng.normal(0.0, 0.01)
        for s, e in talk_bursts:
            if s <= t <= e:
                mar = 0.2 + 0.15 * (1.0 + math.sin(2.0 * math.pi * 4.0 * t)) + rng.normal(0.0, 0.02)
        out.append(make_features(t, ear, mar, head_yaw=rng.normal(0.0, 2.0), head_pitch=rng.normal(0.0, 1.0)))
    return out


def drowsy(fps: float, duration_s: float, seed: int = 1, *, droop_period_s: float = 8.0, droop_s: float = 2.0,
           yawn_period_s: float = 90.0, nod_period_s: float = 120.0, long_blink_s: float = 0.5) -> list[FrameFeatures]:
    """PERCLOS ~ droop_s / droop_period_s (0.25), long blinks, a yawn every 90 s, a nod every 120 s."""

    rng = np.random.default_rng(seed)
    blinks = _poisson_times(10.0, duration_s, rng)
    droops = list(np.arange(5.0, duration_s, droop_period_s))
    yawns = list(np.arange(30.0, duration_s, yawn_period_s))
    nods = list(np.arange(60.0, duration_s, nod_period_s))
    out = []
    n = int(round(duration_s * fps))
    for k in range(n):
        t = k / fps
        closed = 0.0
        for b in blinks:
            if b <= t <= b + long_blink_s:
                closed = max(closed, _dip((t - b) / long_blink_s))
        for s in droops:
            closed = max(closed, _closure_profile(t, s, droop_s, 0.3))
        ear = EAR_OPEN - (EAR_OPEN - EAR_CLOSED) * closed + rng.normal(0.0, 0.01)
        mar = MAR_REST + rng.normal(0.0, 0.01)
        for y in yawns:
            mar += 0.55 * _closure_profile(t, y, 5.0, 1.0)
        pitch = rng.normal(0.0, 1.0)
        for nd in nods:
            if nd <= t <= nd + 0.5:
                pitch -= 20.0 * (t - nd) / 0.5
            elif nd + 0.5 < t <= nd + 1.0:
                pitch -= 20.0
            elif nd + 1.0 < t <= nd + 2.0:
                pitch -= 20.0 * (1.0 - (t - nd - 1.0) / 1.0)
        out.append(make_features(t, ear, mar, head_yaw=rng.normal(0.0, 2.0), head_pitch=pitch))
    return out


def microsleep(fps: float, closure_s: float = 4.0, pre_s: float = 20.0, post_s: float = 10.0, seed: int = 2) -> list[FrameFeatures]:
    rng = np.random.default_rng(seed)
    out = []
    duration = pre_s + closure_s + post_s
    n = int(round(duration * fps))
    for k in range(n):
        t = k / fps
        closed = _closure_profile(t, pre_s, closure_s, 0.15)
        ear = EAR_OPEN - (EAR_OPEN - EAR_CLOSED) * closed + rng.normal(0.0, 0.005)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01)))
    return out


def sunglasses(fps: float, duration_s: float, seed: int = 3) -> list[FrameFeatures]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(int(round(duration_s * fps))):
        t = k / fps
        f = make_features(t, float("nan"), MAR_REST + rng.normal(0.0, 0.01))
        f.eye_visibility = (0.0, 0.0)
        out.append(f)
    return out


def head_turn_closure(fps: float, turn_deg: float = 60.0, pre_s: float = 10.0, turn_s: float = 3.0, post_s: float = 10.0,
                      seed: int = 4) -> list[FrameFeatures]:
    """Eyes 'closed' (the far eye hidden / lids misread) while the head is turned ``turn_deg``."""

    rng = np.random.default_rng(seed)
    out = []
    for k in range(int(round((pre_s + turn_s + post_s) * fps))):
        t = k / fps
        turned = pre_s <= t <= pre_s + turn_s
        ear = EAR_CLOSED if turned else EAR_OPEN + rng.normal(0.0, 0.01)
        out.append(make_features(t, ear, MAR_REST, head_yaw=turn_deg if turned else rng.normal(0.0, 2.0)))
    return out
