"""Distraction rules (spec "Distraction detection rules").

D1: an AttenD-style attention buffer of B seconds (3.5 s at >= 50 km/h, 6 s at 20-50, logging only
below 20, 3.5 s while no speed source reports; x1.15 / x0.85 for Low / High sensitivity, Low capped
at 4.0 / 6 s).  It drains while the gaze is off the road at the zone's rate (mirrors / cluster 1.0x
after 1.5 s of grace, centre stack / passenger / other 1.0x, lap 1.25x, far lateral 1.25x - 1.5 s
of grace when it looks like a shoulder check) and refills at 1 s/s once the gaze has been back on
the road for 100 ms.  LONG_GLANCE fires when it empties while the gaze is still off the road; the
next one only after the buffer refilled to 50 % (anti-annoyance 2) - and the alert manager keeps a
repeat within 15 s of the last one that sounded quiet.
D2 (Euro NCAP VATS): non-driving gaze time within the last 30 s reaches 10 s -> VATS.
D3: three lap glances of >= 1 s within 30 s at >= 20 km/h -> PHONE_PATTERN (advisory, 10 min).
D4 (unresponsive after a warning) lives in the alert manager: it needs to know what sounded.
Logged only: single glances > 2 s (per zone), eyes-off-road time, mirror checks, cognitive
indicators (percent road centre + gaze SD, no scanning for 15 s).

Time attribution: a frame's state holds over the interval ENDING at the frame (``dt``), so a
glance of N off-road frames at period P lasts N x P.  NONE frames (eyes closed beyond the blink
hold, face lost without a look back, no centre yet) freeze every clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alerts import Event, EventType
from .config import DRAIN_DRIVING, DRAIN_FAR, DRAIN_LAP, DRAIN_NONE, DRAIN_STANDARD, NON_DRIVING, ON_ROAD, DmsConfig
from .context import ContextState
from .windows import CAP_SHORT, BucketWindow, SampleRing, SegmentWindow, capped_append, prune_before

VALID, HEAD, LOOK_BACK, NONE = "VALID", "HEAD", "LOOK_BACK", "NONE"


@dataclass
class GazeView:
    t: float
    dt: float
    mode: str                      # VALID (gaze, or held through a blink) / HEAD (head-pose proxy) / LOOK_BACK / NONE
    zone: int = -1
    name: str = ""
    category: str = ""
    drain: str = DRAIN_NONE
    yaw: float = math.nan          # driver-relative (passenger +), from the road centre
    pitch: float = math.nan
    head_speed: float = 0.0        # max head angular speed over the last 0.5 s, deg/s
    calibrated: bool = False
    gap_reset: bool = False
    budget_scale: float = 1.0      # > 1 while the calibration is tentative (conservative detection)
    confident: bool = True         # False while tentative: the cumulative rules (VATS, phone pattern) stay silent


@dataclass
class DistractionState:
    buffer_s: float = 0.0
    buffer_max_s: float = 0.0
    glance_active: bool = False
    glance_s: float = 0.0
    glance_zone: str = ""
    vats_s: float = 0.0
    shoulder: bool = False
    prc: float = math.nan
    on_road: bool = False


@dataclass
class DistractionStats:
    valid_s: float = 0.0
    offroad_s: float = 0.0
    nondriving_s: float = 0.0
    glances_over_2s: int = 0
    longest_glance_s: float = 0.0
    longest_glance_zone: str = ""
    mirror_checks: int = 0
    zone_s: dict = field(default_factory=dict)


class Distraction:
    def __init__(self, cfg: DmsConfig, zone_names: list[str]) -> None:
        self.cfg = cfg
        self.zone_names = list(zone_names) + ["OTHER"]
        self.mirror_zones = {i for i, n in enumerate(self.zone_names) if "MIRROR" in n}
        self.road_centre = 0
        for i, z in enumerate(cfg.zones):
            if z.shape == "circle":
                self.road_centre = i
        self.stats = DistractionStats()
        self.reset()

    def reset(self) -> None:
        d = self.cfg.distraction
        self.state = DistractionState(buffer_s=d.buffer_highway_s, buffer_max_s=d.buffer_highway_s)
        self.initialised = False
        self.armed = True
        self.vats = SegmentWindow(d.vats_window_s)
        self.vats_armed = True
        self.onroad_run = 0.0
        self.prev_offroad = False
        self.zone = -1
        self.zone_time = 0.0
        self.shoulder = False
        self.glance_start = 0.0
        self.glance_zone_s = [0.0] * len(self.zone_names)
        self.lap_time = 0.0
        self.lap_counted = False
        self.lap_times: list[float] = []
        self.last_phone_t = -1e9
        self.last_mirror_end = -1e9
        self.prc = BucketWindow(int(round(d.prc_window_s)), 1.0)
        self.road_w = BucketWindow(int(round(d.tentative_share_window_s)), 1.0)   # on-road share (tentative D1 gate)
        self.disp = SampleRing(int(d.prc_window_s * 2.0) + 2, 0.5)
        self.last_concentration_t = -1e9
        self.last_scan_t = math.nan
        self.no_scan_emitted = False

    def budget(self, ctx: ContextState) -> float:
        d = self.cfg.distraction
        scale = self.cfg.budget_scale()
        if not ctx.speed_known:
            b = d.buffer_unknown_s * scale
            return min(b, d.low_cap_highway_s) if self.cfg.vehicle.sensitivity == "low" else b
        if ctx.highway:
            b = d.buffer_highway_s * scale
            return min(b, d.low_cap_highway_s) if self.cfg.vehicle.sensitivity == "low" else b
        b = d.buffer_city_s * scale
        return min(b, d.low_cap_city_s) if self.cfg.vehicle.sensitivity == "low" else b

    def _rate(self, drain: str) -> float:
        d = self.cfg.distraction
        return {DRAIN_DRIVING: d.drain_driving, DRAIN_STANDARD: d.drain_standard, DRAIN_LAP: d.drain_lap,
                DRAIN_FAR: d.drain_far}.get(drain, 0.0)

    def _grace(self, drain: str) -> float:
        d = self.cfg.distraction
        if drain == DRAIN_DRIVING:
            return d.grace_driving_s
        if drain == DRAIN_FAR and self.shoulder:
            return d.grace_shoulder_s
        return 0.0

    def _end_glance(self, t_end: float, events: list[Event]) -> None:
        dur = t_end - self.glance_start
        best, best_s = len(self.zone_names) - 1, -1.0
        for i, s in enumerate(self.glance_zone_s):
            if s > best_s:
                best, best_s = i, s
        name = self.zone_names[best]
        if dur > self.stats.longest_glance_s:
            self.stats.longest_glance_s, self.stats.longest_glance_zone = dur, name
        if dur > self.cfg.distraction.log_glance_s:
            self.stats.glances_over_2s += 1
            events.append(Event(EventType.GLANCE, t_end, self.glance_start, value=dur, detail=name))
        self.state.glance_active = False
        self.glance_zone_s = [0.0] * len(self.zone_names)
        self.lap_time = 0.0
        self.lap_counted = False

    def _leave_zone(self, t: float, ctx: ContextState) -> None:
        if self.zone in self.mirror_zones and self.zone_time >= self.cfg.distraction.mirror_check_min_s:
            self.last_mirror_end = t
            if ctx.alert_ok:
                self.stats.mirror_checks += 1

    def update(self, g: GazeView, ctx: ContextState) -> tuple[list[Event], DistractionState]:
        d = self.cfg.distraction
        s = self.state
        events: list[Event] = []
        t, dt = g.t, g.dt
        b = self.budget(ctx) * g.budget_scale
        if not self.initialised:
            s.buffer_s = b
            self.initialised = True
        s.buffer_max_s = b
        if s.buffer_s > b:
            s.buffer_s = b
        if g.gap_reset and s.glance_active:
            self._end_glance(t - dt, events)
            self.onroad_run = 0.0
        known = g.mode in (VALID, HEAD, LOOK_BACK)
        s.on_road = known and g.category == ON_ROAD
        if known:
            self.stats.valid_s += dt
            if g.category == ON_ROAD:
                if self.zone != g.zone:
                    self._leave_zone(t, ctx)
                    self.zone, self.zone_time = g.zone, 0.0
                before = self.onroad_run
                self.onroad_run += dt
                refill = self.onroad_run - max(before, d.refill_delay_s)
                if refill > 0.0:
                    s.buffer_s = min(b, s.buffer_s + refill * d.refill_rate)
                if s.glance_active and self.onroad_run >= self.cfg.smoothing.glance_end_s:
                    self._end_glance(t - self.onroad_run, events)
                self.shoulder = False
            else:
                # low frame rates: an off-road sample that follows an on-road / unknown one proves only a
                # short look; the full interval counts once two consecutive samples are off the road
                if not self.prev_offroad:
                    dt = min(dt, self.cfg.timing.single_sample_s)
                self.stats.offroad_s += dt
                if g.category == NON_DRIVING:
                    self.stats.nondriving_s += dt
                if not s.glance_active:
                    s.glance_active = True
                    self.glance_start = t - dt
                if self.zone != g.zone:
                    self._leave_zone(t, ctx)
                    self.zone, self.zone_time = g.zone, 0.0
                    if g.drain == DRAIN_FAR:
                        self.shoulder = (g.head_speed >= d.shoulder_head_speed_dps
                                         or t - self.last_mirror_end <= d.shoulder_after_mirror_s
                                         or t - ctx.last_pulse_t <= self.cfg.context.lane_change_window_s)
                    else:
                        self.shoulder = False
                elif g.drain == DRAIN_FAR and not self.shoulder and self.zone_time < d.grace_shoulder_s:
                    self.shoulder = t - ctx.last_pulse_t <= self.cfg.context.lane_change_window_s
                self.onroad_run = 0.0
                z0 = self.zone_time
                self.zone_time += dt
                drain_t = self.zone_time - max(z0, self._grace(g.drain))
                if drain_t > 0.0:
                    s.buffer_s -= drain_t * self._rate(g.drain)
                if 0 <= g.zone < len(self.glance_zone_s):
                    self.glance_zone_s[g.zone] += dt
                if g.category == NON_DRIVING:
                    self.vats.add(t - dt, t)
                if g.drain == DRAIN_LAP:
                    self.lap_time += dt
                    if self.lap_time >= d.phone_glance_s and not self.lap_counted:
                        self.lap_counted = True
                        capped_append(self.lap_times, t, CAP_SHORT)
            z = self.stats.zone_s
            z[g.name] = z.get(g.name, 0.0) + dt
            self.road_w.add(t, dt if s.on_road else 0.0, dt)
        self.prev_offroad = known and g.category != ON_ROAD
        s.shoulder = self.shoulder
        s.glance_s = (t - self.glance_start) if s.glance_active else 0.0
        if s.glance_active:
            best, best_s = len(self.zone_names) - 1, -1.0
            for i, x in enumerate(self.glance_zone_s):
                if x > best_s:
                    best, best_s = i, x
            s.glance_zone = self.zone_names[best]
        else:
            s.glance_zone = ""

        # D1
        if s.buffer_s <= 0.0:
            s.buffer_s = 0.0
            if self.armed and known and not s.on_road:
                self.armed = False
                trusted = g.confident
                if not trusted:
                    ra, rb = self.road_w.sums(t)
                    trusted = rb > 0.0 and ra >= d.tentative_onroad_share * rb
                events.append(Event(EventType.LONG_GLANCE, t, self.glance_start, value=s.glance_s,
                                    detail=g.name, audible=ctx.alert_ok and not ctx.stationary and trusted))
        if not self.armed and s.buffer_s >= d.rearm_fraction * b:
            self.armed = True

        # D2
        s.vats_s = self.vats.total(t)
        if self.vats_armed and s.vats_s >= d.vats_threshold_s and g.calibrated and g.confident:
            self.vats_armed = False
            events.append(Event(EventType.VATS, t, t - d.vats_window_s, value=s.vats_s,
                                audible=ctx.alert_ok and not ctx.stationary))
        if not self.vats_armed and s.vats_s <= d.vats_rearm_fraction * d.vats_threshold_s:
            self.vats_armed = True

        # D3
        prune_before(self.lap_times, t - d.phone_window_s)
        if (len(self.lap_times) >= d.phone_count and ctx.alert_ok and g.calibrated and g.confident
                and t - self.last_phone_t >= d.phone_repeat_s):
            self.last_phone_t = t
            events.append(Event(EventType.PHONE_PATTERN, t, self.lap_times[0], value=float(len(self.lap_times)), audible=True))
            self.lap_times = []

        # logged-only cognitive indicators
        if g.mode == VALID and g.calibrated and math.isfinite(g.yaw):
            in_cone = g.yaw * g.yaw + g.pitch * g.pitch <= d.prc_radius_deg * d.prc_radius_deg
            self.prc.add(t, dt if in_cone else 0.0, dt)
            self.disp.push(t, g.yaw, g.pitch)
            if g.zone != self.road_centre or not math.isfinite(self.last_scan_t):
                self.last_scan_t = t
                self.no_scan_emitted = False
            if ctx.alert_ok and not self.no_scan_emitted and t - self.last_scan_t >= d.no_scan_s:
                self.no_scan_emitted = True
                events.append(Event(EventType.NO_SCANNING, t, self.last_scan_t, value=t - self.last_scan_t))
        a, v = self.prc.sums(t)
        s.prc = a / v if v >= 0.9 * d.prc_window_s else math.nan
        if math.isfinite(s.prc) and s.prc >= d.prc_high and ctx.alert_ok and t - self.last_concentration_t >= d.prc_window_s:
            sd = self.disp.dispersion(t, d.prc_window_s)
            if math.isfinite(sd) and sd < d.prc_max_sd_deg:
                self.last_concentration_t = t
                events.append(Event(EventType.GAZE_CONCENTRATION, t, t - d.prc_window_s, value=s.prc, extra={"sd": round(sd, 2)}))
        return events, s
