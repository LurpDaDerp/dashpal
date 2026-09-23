"""Vehicle context (spec "Vehicle context" and "Context adjustments").

Speed gates every audible rule and sets the look-away budget; yaw rate marks straight driving
(when the calibration may learn), junction turns and curves (the forward road is extended toward
the turn) and lane-change pulses (shoulder-check grace).  Every input is optional: an unknown
speed is replaced by ``vehicle.assumed_speed_kmh`` (the PC demo and a dashcam without GPS keep
alerting as if at 50 km/h), an unknown yaw rate counts as straight with no turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import DmsConfig


@dataclass
class ContextState:
    speed_kmh: float = 0.0          # the speed the rules use (measured, else assumed; never NaN)
    speed_known: bool = False
    yaw_rate_dps: float = math.nan  # + = turning left (counter-clockwise seen from above); NaN unknown
    alert_ok: bool = False          # >= alert_min_speed_kmh: Tier 1 / 2 may sound
    critical_ok: bool = False       # >= critical_min_speed_kmh: Tier 3 may sound
    highway: bool = False           # >= highway_speed_kmh
    stationary: bool = True         # < stationary_kmh
    calib_ok: bool = False          # Stage 1 may learn: >= calibration.min_speed_kmh and steady yaw
    straight: bool = False          # straight-driving flag (>= 30 km/h, |yaw rate| < 2 deg/s for 3 s)
    ext_left_deg: float = 0.0       # forward-road extension toward the vehicle's left ...
    ext_right_deg: float = 0.0      # ... and right (turns / curves)
    last_pulse_t: float = -1e9      # last lane-change-like yaw pulse
    drive_s: float = 0.0            # seconds at >= alert_min_speed_kmh this trip
    trip_s: float = 0.0
    local_min: float = math.nan     # local minutes since midnight
    night: bool = False


class VehicleContext:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.state = ContextState()
        self.steady_s = 0.0          # |yaw rate| below the straight limit for this long
        self.curve_s = 0.0           # |yaw rate| above the curve limit for this long
        self.turn_until = -1e9
        self.turn_dir = 0.0          # +1 left, -1 right
        self.turn_ext = 0.0

    def update(self, t: float, dt: float, speed_kmh: float, yaw_rate_dps: float, local_min: float) -> ContextState:
        c = self.cfg.context
        s = self.state
        s.speed_known = math.isfinite(speed_kmh)
        if s.speed_known:
            s.speed_kmh = max(0.0, speed_kmh)
        else:
            assumed = self.cfg.vehicle.assumed_speed_kmh
            s.speed_kmh = assumed if assumed >= 0.0 else 0.0
        v = s.speed_kmh
        s.alert_ok = v >= c.alert_min_speed_kmh
        s.critical_ok = v >= c.critical_min_speed_kmh
        s.highway = v >= c.highway_speed_kmh
        s.stationary = v < c.stationary_kmh
        s.trip_s += dt
        if s.alert_ok:
            s.drive_s += dt
        s.local_min = local_min
        f = self.cfg.fatigue
        if math.isfinite(local_min):
            if f.night_start_min <= f.night_end_min:
                s.night = f.night_start_min <= local_min < f.night_end_min
            else:
                s.night = local_min >= f.night_start_min or local_min < f.night_end_min
        else:
            s.night = False

        s.yaw_rate_dps = yaw_rate_dps
        ext = 0.0
        direction = 0.0
        if math.isfinite(yaw_rate_dps):
            r = abs(yaw_rate_dps)
            self.steady_s = self.steady_s + dt if r < c.straight_max_yaw_rate_dps else 0.0
            yaw_steady = self.steady_s >= c.straight_hold_s
            # junction turn (slow) / curve (sustained, at speed)
            if v < c.turn_max_speed_kmh and r > c.turn_yaw_rate_dps:
                self.turn_until = t + c.turn_hold_s
                self.turn_dir = 1.0 if yaw_rate_dps > 0.0 else -1.0
                self.turn_ext = c.turn_extend_deg
            if v >= c.turn_max_speed_kmh and r > c.curve_yaw_rate_dps:
                self.curve_s += dt
                if self.curve_s >= c.curve_hold_s:
                    self.turn_until = t + c.turn_hold_s
                    self.turn_dir = 1.0 if yaw_rate_dps > 0.0 else -1.0
                    self.turn_ext = min(c.curve_max_extend_deg, c.curve_extend_deg_per_dps * r)
            else:
                self.curve_s = 0.0
            if v >= c.lane_change_min_speed_kmh and c.lane_change_min_dps <= r <= c.lane_change_max_dps:
                s.last_pulse_t = t
        else:
            self.steady_s = 0.0
            self.curve_s = 0.0
            yaw_steady = True
        if t <= self.turn_until:
            ext, direction = self.turn_ext, self.turn_dir
        s.ext_left_deg = ext if direction > 0.0 else 0.0
        s.ext_right_deg = ext if direction < 0.0 else 0.0
        s.straight = v >= c.straight_min_speed_kmh and yaw_steady
        s.calib_ok = v >= self.cfg.calibration.min_speed_kmh and yaw_steady
        return s
