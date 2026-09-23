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


# --- behaviour-rework scenarios (head pitch 0 = the resting pose, so head_pitch is the pitch deviation) ---
def _blink_depth(t: float, blinks: list[float], duration_s: float) -> float:
    closed = 0.0
    for b in blinks:
        if b <= t <= b + duration_s:
            closed = max(closed, _dip((t - b) / duration_s))
    return closed


def _episodes(rng: np.random.Generator, duration_s: float, first_s: float, length_s, gap_s) -> list[tuple[float, float]]:
    """(start, length) pairs; ``length_s`` / ``gap_s`` are (lo, hi) ranges drawn uniformly."""

    out, t = [], first_s
    while True:
        length = rng.uniform(*length_s)
        if t + length >= duration_s:
            return out
        out.append((t, length))
        t += length + rng.uniform(*gap_s)


def look_down_lowered_lids(fps: float, duration_s: float = 300.0, seed: int = 10, *, lid_fraction=(0.55, 0.75),
                           pitch_deg: float = -18.0, episode_s=(3.0, 8.0), gap_s=(12.0, 20.0), first_s: float = 30.0,
                           ramp_s: float = 0.3, blink_rate_per_min: float = 15.0) -> list[FrameFeatures]:
    """Repeated looks down (phone, cluster): the head pitches to ``pitch_deg`` and the lids lower
    with it to ``lid_fraction`` of the open EAR (a (lo, hi) range drawn per episode, or a fixed
    value, e.g. 0.35 for a strongly lowered lid).  The lids follow the head's progress."""

    rng = np.random.default_rng(seed)
    blinks = _poisson_times(blink_rate_per_min, duration_s, rng)
    lo, hi = lid_fraction if isinstance(lid_fraction, tuple) else (lid_fraction, lid_fraction)
    eps = [(s, length, rng.uniform(lo, hi)) for s, length in _episodes(rng, duration_s, first_s, episode_s, gap_s)]
    out = []
    for k in range(int(round(duration_s * fps))):
        t = k / fps
        down, lid = 0.0, 1.0
        for s, length, frac in eps:
            p = _closure_profile(t, s, length, ramp_s)
            if p > 0.0:
                down, lid = p, 1.0 - (1.0 - frac) * p
        ear_lid = EAR_OPEN * lid
        ear = ear_lid - (ear_lid - EAR_CLOSED) * _blink_depth(t, blinks, 0.15) + rng.normal(0.0, 0.01)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01), head_yaw=rng.normal(0.0, 2.0),
                                 head_pitch=pitch_deg * down + rng.normal(0.0, 1.0)))
    return out


def nodding_off(fps: float, pre_s: float = 30.0, head_lag_s: float = 0.7, down_s: float = 4.0, drop_deg: float = 20.0,
                post_s: float = 20.0, seed: int = 11) -> list[FrameFeatures]:
    """The eyes close at the resting head pose, the head drops ``drop_deg`` ``head_lag_s`` later
    (over 0.4 s), stays down ``down_s``, comes back over 0.5 s and the eyes reopen with it."""

    rng = np.random.default_rng(seed)
    blinks = _poisson_times(15.0, pre_s - 1.0, rng)
    t_drop = pre_s + head_lag_s
    t_up = t_drop + 0.4 + down_s
    t_open = t_up + 0.5
    out = []
    for k in range(int(round((t_open + post_s) * fps))):
        t = k / fps
        closed = max(_closure_profile(t, pre_s, t_open - pre_s, 0.15), _blink_depth(t, blinks, 0.15))
        if t < t_drop:
            down = 0.0
        elif t < t_drop + 0.4:
            down = (t - t_drop) / 0.4
        elif t < t_up:
            down = 1.0
        elif t < t_open:
            down = 1.0 - (t - t_up) / 0.5
        else:
            down = 0.0
        ear = EAR_OPEN - (EAR_OPEN - EAR_CLOSED) * closed + rng.normal(0.0, 0.005)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01), head_yaw=rng.normal(0.0, 2.0),
                                 head_pitch=-drop_deg * down + rng.normal(0.0, 1.0)))
    return out


def open_eye_head_dips(fps: float, duration_s: float = 240.0, seed: int = 12, *, dip_deg: float = 18.0,
                       period_s: float = 10.0, down_s: float = 0.3, hold_s: float = 0.6, up_s: float = 0.4,
                       lid_fraction: float = 0.85, blink_rate_per_min: float = 15.0) -> list[FrameFeatures]:
    """Quick head dips with open eyes (a look at the cluster): pitch -``dip_deg`` every ``period_s``,
    the lids only slightly lowered; normal blinks throughout."""

    rng = np.random.default_rng(seed)
    blinks = _poisson_times(blink_rate_per_min, duration_s, rng)
    dips = [s + rng.uniform(-2.0, 2.0) for s in np.arange(20.0, duration_s - 5.0, period_s)]
    out = []
    for k in range(int(round(duration_s * fps))):
        t = k / fps
        down = 0.0
        for s in dips:
            if s <= t < s + down_s:
                down = (t - s) / down_s
            elif s + down_s <= t < s + down_s + hold_s:
                down = 1.0
            elif s + down_s + hold_s <= t < s + down_s + hold_s + up_s:
                down = 1.0 - (t - s - down_s - hold_s) / up_s
        ear_lid = EAR_OPEN * (1.0 - (1.0 - lid_fraction) * down)
        ear = ear_lid - (ear_lid - EAR_CLOSED) * _blink_depth(t, blinks, 0.15) + rng.normal(0.0, 0.01)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01), head_yaw=rng.normal(0.0, 2.0),
                                 head_pitch=-dip_deg * down + rng.normal(0.0, 1.0)))
    return out


def drowsy_then_recover(fps: float, drowsy_s: float = 240.0, alert_s: float = 300.0, seed: int = 13, *,
                        severe: bool = False) -> list[FrameFeatures]:
    """``drowsy_s`` of drowsy eyes then ``alert_s`` of normal driving.  Droops of 1.3 s every 4.5 s
    (PERCLOS ~0.2 -> DROWSY) or, ``severe``, 1.4 s every 3 s (PERCLOS ~0.33 -> SEVERE), plus long
    blinks; the closures stay below the microsleep time and there are no yawns / nods, so only
    PERCLOS and the long-blink share drive the level (a microsleep holds the score for 600 s)."""

    rng = np.random.default_rng(seed)
    droop_s, period_s = (1.4, 3.0) if severe else (1.3, 4.5)
    blinks = _poisson_times(10.0, drowsy_s, rng)
    droops = list(np.arange(5.0, drowsy_s - droop_s, period_s))
    out = []
    for k in range(int(round(drowsy_s * fps))):
        t = k / fps
        closed = _blink_depth(t, blinks, 0.5)
        for s in droops:
            closed = max(closed, _closure_profile(t, s, droop_s, 0.3))
        ear = EAR_OPEN - (EAR_OPEN - EAR_CLOSED) * closed + rng.normal(0.0, 0.01)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01), head_yaw=rng.normal(0.0, 2.0),
                                 head_pitch=rng.normal(0.0, 1.0)))
    for f in normal_driving(fps, alert_s, seed + 1):
        f.t += drowsy_s
        out.append(f)
    return out


def single_bad_minute(fps: float, pre_s: float = 240.0, bad_s: float = 60.0, post_s: float = 120.0, seed: int = 14, *,
                      closure_period_s: float = 4.0, closure_s: float = 1.0) -> list[FrameFeatures]:
    """Alert driving with one minute of frequent 1-s closures: the 60-s PERCLOS reaches ~0.2 while
    the 180-s PERCLOS stays below 0.10."""

    rng = np.random.default_rng(seed)
    duration = pre_s + bad_s + post_s
    blinks = _poisson_times(15.0, duration, rng)
    closures = list(np.arange(pre_s, pre_s + bad_s - closure_s, closure_period_s))
    out = []
    for k in range(int(round(duration * fps))):
        t = k / fps
        closed = _blink_depth(t, blinks, 0.15)
        for s in closures:
            closed = max(closed, _closure_profile(t, s, closure_s, 0.15))
        ear = EAR_OPEN - (EAR_OPEN - EAR_CLOSED) * closed + rng.normal(0.0, 0.01)
        out.append(make_features(t, ear, MAR_REST + rng.normal(0.0, 0.01), head_yaw=rng.normal(0.0, 2.0),
                                 head_pitch=rng.normal(0.0, 1.0)))
    return out
