"""Attention rules on the gaze relative to the forward reference (docs/DESIGN.md §5).

Inputs per frame: the driver-relative gaze ``(left_deg, up_deg)`` when the gaze is usable,
the head deviation (turn, pitch) from the resting head pose, the calibration confidence and
the vehicle speed when known.  Every calibrated frame gets a zone and a GLANCE CLASS
(forward / driving_task / lateral / cabin); a glance's limits follow the most severe class it
visited.  Every rule is a small time-based state machine; nothing here assumes a frame rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from .alerts import Event, EventType
from .config import AttentionConfig, DmsConfig, Zone
from .util import EventCounter, TimeWindowSum

OTHER = Zone("OTHER", "other")
# head-pitch override zones (the gaze reads relative pitch at gain ~0.1): not in config.zones
LOOK_DOWN = Zone("LOOK_DOWN", "far")
LOOK_UP = Zone("LOOK_UP", "far")
ON_ROAD_KINDS = ("road", "road_wide")          # the windshield: forward at every confidence level
DELAY_KINDS = ("mirror", "instrument")         # AttenD delay; never "beyond" the hard limits
LATERAL_ZONES = ("OTHER", "PASSENGER")         # outside-world gaze through the side glass while within the hard limits
PHONE_ZONES = ("LAP", "LOOK_DOWN")
PITCH_FILTER_MAX = 64                          # ring size of the look-down pitch median (a 1-s window up to 64 fps)

# glance classes, in increasing severity (a glance takes the most severe class it visited)
FORWARD, DRIVING_TASK, LATERAL, CABIN = 0, 1, 2, 3
CLASS_NAMES = ("forward", "driving_task", "lateral", "cabin")


def driver_relative(dyaw: float, dpitch: float, cfg: AttentionConfig) -> tuple[float, float]:
    """Camera-relative deviation angles -> driver terms ``(left_deg, up_deg)``."""

    left = dyaw if cfg.image_right_is_driver_left else -dyaw
    if cfg.driver_side == "right":
        left = -left
    return left * cfg.rel_yaw_gain, dpitch * cfg.rel_pitch_gain


def _in_range(v: float, lo: float | None, hi: float | None) -> bool:
    return (lo is None or v >= lo) and (hi is None or v <= hi)


def _widen_far(zone: Zone, margin: float) -> Zone:
    """Move a far zone's bound nearest the reference away from it by ``margin`` degrees."""

    if margin <= 0.0 or zone.kind != "far":
        return zone

    def push(rng):
        lo, hi = rng
        if lo is not None and hi is not None:
            # the bound nearest zero moves away from zero
            if abs(lo) <= abs(hi):
                return (lo + margin if lo >= 0 else lo - margin, hi) if lo * hi >= 0 else (lo, hi)
            return (lo, hi - margin if hi <= 0 else hi + margin)
        if lo is not None:
            return (lo + margin if lo >= 0 else lo - margin, hi)
        if hi is not None:
            return (lo, hi - margin if hi <= 0 else hi + margin)
        return rng

    return Zone(zone.name, zone.kind, push(zone.left), push(zone.up), zone.ellipse, zone.center_up)


def classify(left_deg: float, up_deg: float, zones: list[Zone], provisional_margin: float = 0.0) -> Zone:
    """First matching zone in order; ``OTHER`` when none matches."""

    for zone in zones:
        z = _widen_far(zone, provisional_margin)
        if z.ellipse:
            a, b = float(z.left[0] or 1e-6), float(z.up[0] or 1e-6)
            if (left_deg / a) ** 2 + ((up_deg - z.center_up) / b) ** 2 <= 1.0:
                return z
        elif _in_range(left_deg, *z.left) and _in_range(up_deg, *z.up):
            return z
    return OTHER


class TimeMedian:
    """Causal median of the samples of the last ``window_s`` seconds (bounded ring of ``cap``
    samples; the C twin insertion-sorts a copy).  Fewer than 3 samples -> the raw value: a
    1-2 sample "median" cannot reject a spike and only delays (at 1 Hz a look-down would enter a
    frame late and a lowered-lid look would be held instead of timed)."""

    def __init__(self, window_s: float, cap: int = PITCH_FILTER_MAX) -> None:
        self.window = float(window_s)
        self.items: deque[tuple[float, float]] = deque(maxlen=max(1, int(cap)))

    def reset(self) -> None:
        self.items.clear()

    def push(self, t: float, v: float) -> float:
        self.items.append((float(t), float(v)))
        while self.items and self.items[0][0] < t - self.window:
            self.items.popleft()
        n = len(self.items)
        if n < 3:
            return float(v)
        s = sorted(x[1] for x in self.items)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


@dataclass
class AttentionState:
    zone: str = "UNKNOWN"
    zone_kind: str = "unknown"
    left_deg: float = math.nan
    up_deg: float = math.nan
    buffer_s: float = 2.0
    offroad_30s: float = 0.0
    glance_s: float = 0.0
    far_glance_s: float = 0.0
    prc: float | None = None
    gaze_sd_deg: float | None = None
    head_turned_s: float = 0.0
    head_down_s: float = 0.0
    enabled: bool = False
    glance_class: str = "none"         # forward / driving_task / lateral / cabin; "none" without a calibrated reading
    exposure_60s: float = 0.0          # severity-weighted off-road seconds over exposure_window_s (display)
    offroad_glances_60s: int = 0       # non-forward glances >= glance_count_min_s started within the window
    road_share_60s: float | None = None  # forward share of the calibrated reading time (None until half the window)
    look_down: bool = False            # head-pitch LOOK_DOWN override active
    events: list[Event] = field(default_factory=list)


class AttentionRules:
    UNUSABLE_RESET_S = 2.0   # a glance whose gaze was unusable this long starts over

    def __init__(self, config: DmsConfig) -> None:
        self.cfg = config.attention
        self.zones = list(config.zones)
        self.max_dt = config.front_end.max_dt_s
        self._usable = False
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self.t_last: float | None = None
        # head-pitch override (median-filtered pitch, hysteresis)
        self.pitch_median = TimeMedian(c.look_filter_s)
        self.look_down = False
        self.look_up = False
        # A1
        self.far_since: float | None = None
        self.far_zone = ""
        self.far_confirmed = False
        self.phone_glances = EventCounter(c.phone_pattern_window_s)
        self.phone_since: float | None = None
        self.phone_counted_this_glance = False
        self.phone_last_emit: float | None = None
        # A2
        self.glance_since: float | None = None
        self.glance_rank = FORWARD
        self.glance_counted = False
        self.glance_head_sum = 0.0     # lateral eye-head coupling guard: head deviation over the glance
        self.glance_head_n = 0
        self.road_since: float | None = None
        self.glance_last_emit: float | None = None
        self.glance_stare_emitted = False
        self.unusable_since: float | None = None
        # A3
        self.offroad = TimeWindowSum(c.vats_window_s)
        self.mirror_dwell_since: float | None = None
        self.vats_last_emit: float | None = None
        # A4
        self.buffer = c.attend_buffer_s
        self.onroad_since: float | None = None
        self.offroad_since: float | None = None
        self.buffer_last_emit: float | None = None
        self.delay_zone_since: float | None = None
        # A5
        self.prc_inside = TimeWindowSum(c.prc_window_s)
        self.prc_usable = TimeWindowSum(c.prc_window_s)
        self.sum_l = TimeWindowSum(c.prc_window_s)
        self.sum_u = TimeWindowSum(c.prc_window_s)
        self.sum_l2 = TimeWindowSum(c.prc_window_s)
        self.sum_u2 = TimeWindowSum(c.prc_window_s)
        self.prc_last_emit: float | None = None
        self.last_mirror_t: float | None = None
        self.mirror_check_last_emit: float | None = None
        self.enabled_since: float | None = None
        # A6
        self.head_turn_since: float | None = None
        self.head_down_since: float | None = None
        self.head_turn_last_emit: float | None = None
        self.head_down_last_emit: float | None = None
        # display outputs
        self.exposure = TimeWindowSum(c.exposure_window_s)
        self.share_forward = TimeWindowSum(c.exposure_window_s)
        self.share_total = TimeWindowSum(c.exposure_window_s)
        self.glance_starts = EventCounter(c.exposure_window_s)

    # ------------------------------------------------------------------ update
    def update(self, t: float, rel_angles: tuple[float, float] | None, usable: bool, head_dev_deg: float | None,
               head_pitch_dev: float | None, confidence: str, speed_kmh: float | None = None) -> AttentionState:
        c = self.cfg
        events: list[Event] = []
        dt = 0.0 if self.t_last is None else min(max(0.0, t - self.t_last), self.max_dt)
        gap_hold = 0.0 if self.t_last is None else max(0.0, t - self.t_last - self.max_dt)
        self.t_last = t
        st = AttentionState(buffer_s=self.buffer)
        # stream gap (LBW sessions drop frames for seconds): the time beyond max_dt since the last frame is
        # unknown, a hold like an unreadable gaze - running dwell clocks move forward by it (unless a hold
        # already runs: its span includes the gap), a gap of UNUSABLE_RESET_S or more starts glances over
        if gap_hold >= self.UNUSABLE_RESET_S:
            self._reset_glances()
        elif gap_hold > 0.0 and self.unusable_since is None:
            for attr in ("far_since", "glance_since", "road_since", "mirror_dwell_since", "delay_zone_since", "phone_since"):
                if getattr(self, attr, None) is not None:
                    setattr(self, attr, getattr(self, attr) + gap_hold)
        calibrated = confidence in ("PROVISIONAL", "CONFIRMED", "STALE")
        full = confidence == "CONFIRMED"
        margin = 0.0 if full else c.provisional_margin_deg
        moving = speed_kmh is not None and math.isfinite(speed_kmh) and speed_kmh >= c.lateral_speed_kmh
        st.enabled = calibrated
        if calibrated and self.enabled_since is None:
            self.enabled_since = t
        if not calibrated:
            self.enabled_since = None

        # ---- A6 head rules (independent of the gaze; the raw pitch) -----------------------
        self._usable = bool(usable)
        self._head_rules(t, dt, head_dev_deg, head_pitch_dev, events, st)

        # ---- head-pitch override: LOOK_DOWN / LOOK_UP on the median-filtered pitch ----------
        # (the aux head pitch can jump 5-28 deg frame to frame: single-frame dips must not enter)
        pitch_f = None
        if head_pitch_dev is not None and math.isfinite(head_pitch_dev):
            pitch_f = self.pitch_median.push(t, head_pitch_dev)
        self._pitch_override(calibrated and pitch_f is not None, pitch_f)
        st.look_down = self.look_down
        override = LOOK_DOWN if self.look_down else (LOOK_UP if self.look_up else None)

        gaze_ok = calibrated and usable and rel_angles is not None and all(math.isfinite(v) for v in rel_angles)
        if not gaze_ok and override is None:
            if self.unusable_since is None:
                self.unusable_since = t
            elif t - self.unusable_since >= self.UNUSABLE_RESET_S:
                self._reset_glances()
            if not calibrated:
                self._reset_glances()
            self._display(t, st)
            st.events = events
            return st
        if self.unusable_since is not None:
            # the gaze was unreadable for a while: that time is neither on-road nor off-road (the
            # spec's "hold"), so every running dwell clock is moved forward by it
            shift = t - self.unusable_since
            for attr in ("far_since", "glance_since", "road_since", "mirror_dwell_since", "delay_zone_since", "phone_since"):
                if getattr(self, attr, None) is not None:
                    setattr(self, attr, getattr(self, attr) + shift)
        self.unusable_since = None

        # ---- zone and glance class ------------------------------------------------------------
        left, up = math.nan, math.nan
        zone = OTHER
        beyond_axis = False
        if gaze_ok:
            left, up = driver_relative(rel_angles[0], rel_angles[1], c)
            zone = classify(left, up, self.zones, margin)
            beyond_axis = zone.kind not in DELAY_KINDS and (
                abs(left) > c.hard_left_deg + margin or up < c.hard_down_deg - margin or up > c.hard_up_deg + margin)
        if override is not None:
            # the head pitch overrides the gaze (a lowered-lid look down has no gaze at all);
            # a gaze far zone keeps its own name, the class is cabin either way
            if zone.kind != "far":
                zone = override
            rank = CABIN
        elif zone.kind in ON_ROAD_KINDS:
            rank = FORWARD
        elif zone.kind == "instrument":
            rank = DRIVING_TASK
        elif zone.kind == "mirror":
            # the gaze pitch reads at gain ~0.1: the mirror boxes also hold level side gaze at the road scene
            rank = LATERAL
        elif beyond_axis:
            rank = CABIN
        elif zone.name in LATERAL_ZONES:
            rank = LATERAL
        else:
            rank = CABIN
        st.zone, st.zone_kind, st.left_deg, st.up_deg = zone.name, zone.kind, left, up
        forward = rank == FORWARD
        far = rank == CABIN and (zone.kind == "far" or beyond_axis)

        # ---- A1 far-off glances (info: statistics) ----------------------------------------
        if far:
            if self.far_since is None:
                self.far_since, self.far_zone, self.far_confirmed = t, zone.name, False
            dwell = t - self.far_since
            st.far_glance_s = dwell
            if dwell >= c.far_glance_confirm_s and not self.far_confirmed:
                self.far_confirmed = True
                events.append(Event(EventType.OFF_ROAD_GLANCE, t, self.far_since, value=dwell, detail=zone.name, extra={"audible": False}))
        else:
            self.far_since = None

        # ---- A2 long glance / stare per glance class ----------------------------------------
        # runs on a PROVISIONAL / STALE reference too (a driver whose reference never confirms
        # must still hear a long glance); ROAD_WIDE is the windshield and never starts a glance
        if forward:
            if self.road_since is None:
                self.road_since = t
            if self.glance_since is not None and t - self.road_since >= c.glance_gap_tolerance_s:
                self._end_glance()
        else:
            self.road_since = None
            if self.glance_since is None:
                self._end_glance()
                self.glance_since = t
            self.glance_rank = max(self.glance_rank, rank)
            if head_dev_deg is not None and math.isfinite(head_dev_deg):
                self.glance_head_sum += head_dev_deg
                self.glance_head_n += 1
        if self.glance_since is not None and not forward:   # a brief return never fires an alert
            dur = t - self.glance_since
            st.glance_s = dur
            if not self.glance_counted and dur >= c.glance_count_min_s:
                self.glance_counted = True
                self.glance_starts.push(self.glance_since)
            # phone pattern: a LAP / LOOK_DOWN dwell of phone_glance_min_s, counted once per glance
            if zone.name in PHONE_ZONES:
                if self.phone_since is None:
                    self.phone_since = t
                if not self.phone_counted_this_glance and t - self.phone_since >= c.phone_glance_min_s:
                    self.phone_counted_this_glance = True
                    self.phone_glances.push(t)
                    self._phone_pattern(t, events)
            else:
                self.phone_since = None
            limit = self._glance_limit(self.glance_rank, moving)
            cls = CLASS_NAMES[self.glance_rank]
            # eye-head coupling guard: a sustained lateral look turns the head; a lateral "glance" with the
            # head at rest is a reference offset (mean head deviation over the glance; unknown -> no guard)
            coupled = self.glance_rank != LATERAL or self.glance_head_n == 0 or \
                self.glance_head_sum >= c.lateral_head_min_deg * self.glance_head_n
            if not coupled:
                pass
            elif dur >= limit + c.stare_after_s:
                if not self.glance_stare_emitted or (self.glance_last_emit is not None and t - self.glance_last_emit >= c.escalation_s):
                    self.glance_stare_emitted = True
                    self.glance_last_emit = t
                    events.append(Event(EventType.PROLONGED_STARE, t, self.glance_since, value=dur, detail=zone.name, extra={"class": cls}))
            elif dur >= limit:
                if self.glance_last_emit is None or t - self.glance_last_emit >= c.escalation_s:
                    self.glance_last_emit = t
                    events.append(Event(EventType.LONG_GLANCE, t, self.glance_since, value=dur, detail=zone.name, extra={"class": cls}))
        st.glance_class = "forward" if forward else CLASS_NAMES[self.glance_rank]
        if not full:
            # A3 / A4 need a confirmed reference: their clocks start over meanwhile
            self.onroad_since = self.offroad_since = self.mirror_dwell_since = self.delay_zone_since = None

        # ---- A3 accumulated eyes-off-road (VATS) ------------------------------------------
        # lateral frames count only while moving (without speed, side gaze is ambiguous: intersections);
        # mirror dwells shorter than vats_mirror_ignore_s never count
        if full:
            mirror_ok = False
            if zone.kind == "mirror":
                if self.mirror_dwell_since is None:
                    self.mirror_dwell_since = t
                mirror_ok = t - self.mirror_dwell_since >= c.vats_mirror_ignore_s
            else:
                self.mirror_dwell_since = None
            if forward or (rank == LATERAL and not moving):
                counted = 0.0
            elif zone.kind == "mirror":
                counted = 1.0 if mirror_ok else 0.0
            else:
                counted = 1.0
            self.offroad.push(t, counted, dt)
            total = self.offroad.total(t)
            st.offroad_30s = total
            if total >= c.vats_offroad_s and (self.vats_last_emit is None or t - self.vats_last_emit >= 5.0):
                self.vats_last_emit = t
                events.append(Event(EventType.VATS_DISTRACTION, t, t - c.vats_window_s, value=total, detail=zone.name))
            if total < c.vats_offroad_s:
                self.vats_last_emit = None

        # ---- A4 AttenD attention buffer ------------------------------------------------------
        if full:
            if forward:
                self.offroad_since = None
                if self.onroad_since is None:
                    self.onroad_since = t
                if t - self.onroad_since >= c.attend_refill_latency_s:
                    self.buffer = min(c.attend_buffer_s, self.buffer + dt)
            else:
                self.onroad_since = None
                if self.offroad_since is None:
                    self.offroad_since = t
                if zone.kind in DELAY_KINDS:
                    # AttenD: a mirror / instrument glance starts depleting only after the delay
                    if self.delay_zone_since is None:
                        self.delay_zone_since = t
                    if t - self.delay_zone_since >= c.attend_mirror_delay_s:
                        self.buffer = max(0.0, self.buffer - dt)
                else:
                    self.delay_zone_since = None
                    self.buffer = max(0.0, self.buffer - dt)
            if forward:
                self.delay_zone_since = None
            st.buffer_s = self.buffer
            if self.buffer <= 1e-4:   # "empty" up to float accumulation error (float32 timestamps: ESP32 and webcam clocks)
                if self.buffer_last_emit is None or t - self.buffer_last_emit >= c.escalation_s:
                    self.buffer_last_emit = t
                    # displayed, not voiced: LONG_GLANCE / VATS voice the same situations
                    events.append(Event(EventType.ATTENTION_BUFFER_EMPTY, t, self.offroad_since or t, value=0.0, detail=zone.name, extra={"audible": False}))
            else:
                self.buffer_last_emit = None

        # ---- A5 gaze concentration (gaze frames only) / mirror checks ----------------------
        if full and gaze_ok:
            inside = 1.0 if math.hypot(left, up) <= c.prc_cone_deg else 0.0
            self.prc_inside.push(t, inside, dt)
            self.prc_usable.push(t, 1.0, dt)
            self.sum_l.push(t, left, dt)
            self.sum_u.push(t, up, dt)
            self.sum_l2.push(t, left * left, dt)
            self.sum_u2.push(t, up * up, dt)
            usable_s = self.prc_usable.total(t)
            if usable_s >= 0.5 * c.prc_window_s:
                prc = self.prc_inside.total(t) / usable_s
                # the mean gaze is signed: a clamped mean turned a steady off-centre gaze into a large SD
                ml, mu = self.sum_l.total(t, clamp=False) / usable_s, self.sum_u.total(t, clamp=False) / usable_s
                var = max(0.0, self.sum_l2.total(t) / usable_s - ml * ml) + max(0.0, self.sum_u2.total(t) / usable_s - mu * mu)
                sd = math.sqrt(var)
                st.prc, st.gaze_sd_deg = prc, sd
                if prc >= c.prc_concentration and sd < c.prc_max_sd_deg:
                    if self.prc_last_emit is None or t - self.prc_last_emit >= 30.0:
                        self.prc_last_emit = t
                        events.append(Event(EventType.GAZE_CONCENTRATION, t, t - c.prc_window_s, value=prc, extra={"gaze_sd_deg": round(sd, 2)}))
        if full:
            if zone.kind == "mirror":
                self.last_mirror_t = t
            since = self.last_mirror_t if self.last_mirror_t is not None else self.enabled_since
            if since is not None and t - since >= c.mirror_check_s:
                if self.mirror_check_last_emit is None or t - self.mirror_check_last_emit >= c.mirror_check_s:
                    self.mirror_check_last_emit = t
                    events.append(Event(EventType.NO_MIRROR_CHECK, t, since, value=t - since))

        # ---- display: exposure (severity-weighted off-road time) and road share ---------------
        if rank == DRIVING_TASK:
            w = c.exposure_w_driving_task
        elif rank == LATERAL:
            w = c.exposure_w_lateral
        elif rank == CABIN:
            w = c.exposure_w_cabin
        else:
            w = 0.0
        if w > 0.0 and self.glance_since is not None and t - self.glance_since > c.exposure_long_after_s:
            w *= c.exposure_long_factor
        self.exposure.push(t, w, dt)
        self.share_forward.push(t, 1.0 if forward else 0.0, dt)
        self.share_total.push(t, 1.0, dt)
        self._display(t, st)

        st.events = events
        return st

    # ------------------------------------------------------------------ pieces
    def _glance_limit(self, rank: int, moving: bool) -> float:
        c = self.cfg
        if rank == DRIVING_TASK:
            return c.long_glance_mirror_s
        if rank == LATERAL:
            return c.lateral_glance_moving_s if moving else c.lateral_glance_s
        return c.long_glance_s

    def _pitch_override(self, ok: bool, pitch_dev: float | None) -> None:
        c = self.cfg
        if not ok:
            self.look_down = self.look_up = False
            return
        if self.look_down:
            self.look_down = pitch_dev <= -c.look_down_exit_deg
        else:
            self.look_down = pitch_dev <= -c.look_down_deg
        if self.look_up:
            self.look_up = pitch_dev >= c.look_up_exit_deg
        else:
            self.look_up = pitch_dev >= c.look_up_deg

    def _display(self, t: float, st: AttentionState) -> None:
        c = self.cfg
        st.exposure_60s = self.exposure.total(t)
        st.offroad_glances_60s = self.glance_starts.count(t)
        total = self.share_total.total(t)
        if total >= 0.5 * c.exposure_window_s:
            st.road_share_60s = min(1.0, self.share_forward.total(t) / total)

    def _phone_pattern(self, t: float, events: list[Event]) -> None:
        c = self.cfg
        n = self.phone_glances.count(t)
        if n >= c.phone_pattern_count and (self.phone_last_emit is None or t - self.phone_last_emit >= c.escalation_s):
            self.phone_last_emit = t
            events.append(Event(EventType.PHONE_PATTERN, t, self.phone_glances.times[0], value=float(n)))

    def _end_glance(self) -> None:
        self.glance_since = None
        self.glance_last_emit = None
        self.glance_stare_emitted = False
        self.glance_rank = FORWARD
        self.glance_counted = False
        self.glance_head_sum = 0.0
        self.glance_head_n = 0
        self.phone_since = None
        self.phone_counted_this_glance = False

    def _reset_glances(self, keep_far: bool = False) -> None:
        self._end_glance()
        self.road_since = None
        if not keep_far:
            self.far_since = None
        self.onroad_since = None
        self.offroad_since = None
        self.mirror_dwell_since = None
        self.delay_zone_since = None

    def _head_rules(self, t: float, dt: float, head_dev: float | None, pitch_dev: float | None, events: list[Event], st: AttentionState) -> None:
        c = self.cfg
        if head_dev is None or not math.isfinite(head_dev):
            self.head_turn_since = self.head_down_since = None
            return
        if head_dev >= c.head_turn_deg:
            if self.head_turn_since is None:
                self.head_turn_since = t
            dur = t - self.head_turn_since
            st.head_turned_s = dur
            need = c.head_rule_s if self._usable else max(c.head_rule_s, c.head_rule_audible_s)
            if dur >= need and (self.head_turn_last_emit is None or t - self.head_turn_last_emit >= c.escalation_s):
                self.head_turn_last_emit = t
                # audible only as the eyes-unreadable fallback: with a readable gaze the gaze rules decide
                events.append(Event(EventType.HEAD_TURNED, t, self.head_turn_since, value=dur, extra={"audible": not self._usable}))
        else:
            self.head_turn_since, self.head_turn_last_emit = None, None
        if pitch_dev is not None and math.isfinite(pitch_dev) and pitch_dev <= -c.head_down_deg:
            if self.head_down_since is None:
                self.head_down_since = t
            dur = t - self.head_down_since
            st.head_down_s = dur
            need = c.head_rule_s if self._usable else max(c.head_rule_s, c.head_rule_audible_s)
            if dur >= need and (self.head_down_last_emit is None or t - self.head_down_last_emit >= c.escalation_s):
                self.head_down_last_emit = t
                events.append(Event(EventType.HEAD_DOWN, t, self.head_down_since, value=dur, extra={"audible": not self._usable}))
        else:
            self.head_down_since, self.head_down_last_emit = None, None
