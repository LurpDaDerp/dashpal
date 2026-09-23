"""Zone map around the calibrated road centre (spec "The zones built from the road centre",
"Smoothing and debouncing" hysteresis, "Context adjustments" widening, and zone learning).

Coordinates are driver-relative: ``yaw`` positive toward the passenger, ``pitch`` positive up,
both in degrees from the road centre.  ``driver_frame_yaw`` maps a camera-frame relative yaw
into this convention from the install settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import (DRAIN_NONE, DRIVING, NON_DRIVING, ON_ROAD, SHAPE_CIRCLE, SHAPE_ELLIPSE, SHAPE_RECT, UNBOUNDED,
                     DmsConfig, Zone)

OTHER_NAME = "OTHER"


def driver_frame_sign(cfg: DmsConfig) -> float:
    """Factor taking a camera-frame relative yaw (+ = image right) to passenger-positive yaw.

    A camera facing the driver sees the driver's LEFT on its image right, so a gaze toward
    image right is toward the vehicle's left: the passenger in a right-hand-drive car, the
    driver's side in a left-hand-drive car.  A mirrored capture flips it."""

    sign = -1.0 if cfg.vehicle.driver_side == "LHD" else 1.0
    return -sign if cfg.vehicle.camera_mirrored else sign


def vehicle_left_sign(cfg: DmsConfig) -> float:
    """Sign of the passenger-positive yaw that points to the vehicle's left."""

    return -1.0 if cfg.vehicle.driver_side == "LHD" else 1.0


@dataclass
class ZoneInfo:
    index: int          # index into the zone table; len(table) = OTHER
    name: str
    category: str
    drain: str


class ZoneMap:
    """Classification with priority order, widening, turn extension and hysteresis."""

    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.base = [Zone(**vars(z)) for z in cfg.zones]
        self.reset_learned()

    def reset_learned(self) -> None:
        self.zones = [Zone(**vars(z)) for z in self.base]

    @property
    def other_index(self) -> int:
        return len(self.zones)

    def info(self, index: int) -> ZoneInfo:
        if 0 <= index < len(self.zones):
            z = self.zones[index]
            return ZoneInfo(index, z.name, z.category, z.drain)
        return ZoneInfo(len(self.zones), OTHER_NAME, NON_DRIVING, "standard")

    def index_of(self, name: str) -> int:
        for i, z in enumerate(self.zones):
            if z.name == name:
                return i
        return len(self.zones)

    def set_learned(self, index: int, yaw_c: float, pitch_c: float, yaw_r: float, pitch_r: float) -> None:
        z = self.zones[index]
        z.shape, z.yaw_c, z.pitch_c, z.yaw_r, z.pitch_r = SHAPE_ELLIPSE, yaw_c, pitch_c, yaw_r, pitch_r

    def contains(self, index: int, yaw: float, pitch: float, radius: float, widen: float, ext_pos: float,
                 ext_neg: float, margin: float) -> bool:
        z = self.zones[index]
        w = widen if z.widen else 0.0
        if z.shape == SHAPE_CIRCLE:
            r = radius + w + margin
            return yaw * yaw + pitch * pitch <= r * r
        if z.shape == SHAPE_ELLIPSE:
            a = z.yaw_r + w + margin
            b = z.pitch_r + w + margin
            dy = (yaw - z.yaw_c) / a
            dp = (pitch - z.pitch_c) / b
            return dy * dy + dp * dp <= 1.0
        ylo = z.yaw_lo if z.yaw_lo <= -UNBOUNDED else z.yaw_lo - w - margin - (ext_neg if z.widen else 0.0)
        yhi = z.yaw_hi if z.yaw_hi >= UNBOUNDED else z.yaw_hi + w + margin + (ext_pos if z.widen else 0.0)
        plo = z.pitch_lo if z.pitch_lo <= -UNBOUNDED else z.pitch_lo - w - margin
        phi = z.pitch_hi if z.pitch_hi >= UNBOUNDED else z.pitch_hi + w + margin
        return ylo <= yaw <= yhi and plo <= pitch <= phi

    def classify(self, yaw: float, pitch: float, radius: float, widen: float, ext_pos: float, ext_neg: float,
                 current: int) -> int:
        """Zone index of a driver-relative direction.  The first matching zone in priority order
        wins, except that the current zone is only left for a LOWER-priority zone (or OTHER)
        once the direction is ``zone_hysteresis_deg`` beyond the current zone's boundary: a
        zone is entered at its boundary and left only 2-3 deg outside it."""

        n = len(self.zones)
        raw = n
        if ext_pos > 0.0 or ext_neg > 0.0:
            # in a turn / curve the extended forward road wins over mirrors and the rest: the
            # driver must look into the turn (spec "Context adjustments")
            for i in range(n):
                z = self.zones[i]
                if z.widen and z.shape == SHAPE_RECT and self.contains(i, yaw, pitch, radius, widen, ext_pos, ext_neg, 0.0):
                    raw = i
                    break
        if raw == n:
            for i in range(n):
                if self.contains(i, yaw, pitch, radius, widen, ext_pos, ext_neg, 0.0):
                    raw = i
                    break
        if 0 <= current < n and raw != current and raw > current:
            if self.contains(current, yaw, pitch, radius, widen, ext_pos, ext_neg, self.cfg.smoothing.zone_hysteresis_deg):
                return current
        return raw

    def anchor(self, index: int) -> tuple[float, float]:
        """Where a learned cluster for this zone must fall near: the default box centre."""

        z = self.base[index]
        if z.shape == SHAPE_RECT:
            return 0.5 * (z.yaw_lo + z.yaw_hi), 0.5 * (z.pitch_lo + z.pitch_hi)
        return z.yaw_c, z.pitch_c


def is_on_road(category: str) -> bool:
    return category == ON_ROAD


def is_driving(category: str) -> bool:
    return category == DRIVING


