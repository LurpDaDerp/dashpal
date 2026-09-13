"""Attention rules on the gaze relative to the forward reference (docs/DESIGN.md §5).

Inputs per frame: the driver-relative gaze ``(left_deg, up_deg)`` when the gaze is usable,
the head deviation from the resting head pose, the calibration confidence.  Every rule is
a small time-based state machine; nothing here assumes a frame rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .alerts import Event, EventType
from .config import AttentionConfig, DmsConfig, Zone
from .util import EventCounter, TimeWindowSum

OTHER = Zone("OTHER", "other")
ON_ROAD_KINDS = ("road", "road_wide")
FAR_ZONES_FOR_PHONE = ("LAP", "CENTER_STACK")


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
        # A1
        self.far_since: float | None = None
        self.far_zone = ""
        self.far_confirmed = False
        self.far_audible = False
        self.phone_glances = EventCounter(c.phone_pattern_window_s)
        self.phone_counted_this_glance = False
        self.phone_last_emit: float | None = None
        # A2
        self.glance_since: float | None = None
        self.glance_mirror_only = True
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

    # ------------------------------------------------------------------ update
    def update(self, t: float, rel_angles: tuple[float, float] | None, usable: bool, head_dev_deg: float | None,
               head_pitch_dev: float | None, confidence: str) -> AttentionState:
        c = self.cfg
        events: list[Event] = []
        dt = 0.0 if self.t_last is None else min(max(0.0, t - self.t_last), self.max_dt)
        self.t_last = t
        st = AttentionState(buffer_s=self.buffer)
        calibrated = confidence in ("PROVISIONAL", "CONFIRMED", "STALE")
        full = confidence == "CONFIRMED"
        margin = 0.0 if full else c.provisional_margin_deg
        st.enabled = calibrated
        if calibrated and self.enabled_since is None:
            self.enabled_since = t
        if not calibrated:
            self.enabled_since = None

        # ---- A6 head rules (independent of the gaze) -----------------------------------
        self._usable = bool(usable)
        self._head_rules(t, dt, head_dev_deg, head_pitch_dev, events, st)

        gaze_ok = calibrated and usable and rel_angles is not None and all(math.isfinite(v) for v in rel_angles)
        if not gaze_ok:
            if self.unusable_since is None:
                self.unusable_since = t
            elif t - self.unusable_since >= self.UNUSABLE_RESET_S:
                self._reset_glances()
            if not calibrated:
                self._reset_glances()
            st.events = events
            return st
        if self.unusable_since is not None:
            # the gaze was unreadable for a while: that time is neither on-road nor off-road (the
            # spec's "hold"), so every running dwell clock is moved forward by it
            shift = t - self.unusable_since
            for attr in ("far_since", "glance_since", "road_since", "mirror_dwell_since", "delay_zone_since"):
                if getattr(self, attr, None) is not None:
                    setattr(self, attr, getattr(self, attr) + shift)
        self.unusable_since = None

        left, up = driver_relative(rel_angles[0], rel_angles[1], c)
        zone = classify(left, up, self.zones, margin)
        st.zone, st.zone_kind, st.left_deg, st.up_deg = zone.name, zone.kind, left, up
        on_road = zone.kind == "road"
        on_road_wide = zone.kind in ON_ROAD_KINDS
        beyond_axis = zone.kind not in ("mirror", "instrument") and (
            abs(left) > c.hard_left_deg + margin or up < c.hard_down_deg - margin or up > c.hard_up_deg + margin)
        far = zone.kind == "far" or beyond_axis

        # ---- A1 far-off glances ---------------------------------------------------------
        if far:
            if self.far_since is None:
                self.far_since, self.far_zone, self.far_confirmed, self.far_audible = t, zone.name, False, False
                self.phone_counted_this_glance = False
            dwell = t - self.far_since
            st.far_glance_s = dwell
            if dwell >= c.far_glance_confirm_s and not self.far_confirmed:
                self.far_confirmed = True
                events.append(Event(EventType.OFF_ROAD_GLANCE, t, self.far_since, value=dwell, detail=zone.name, extra={"audible": False}))
                if zone.name in FAR_ZONES_FOR_PHONE or self.far_zone in FAR_ZONES_FOR_PHONE:
                    self.phone_glances.push(t)
                    self.phone_counted_this_glance = True
                    self._phone_pattern(t, events)
            if dwell >= c.far_glance_alert_s and not self.far_audible:
                self.far_audible = True
                events.append(Event(EventType.OFF_ROAD_GLANCE, t, self.far_since, value=dwell, detail=zone.name, extra={"audible": True}))
        else:
            self.far_since = None
            # a quick glance to the centre stack (secondary) counts toward the phone pattern too
            if zone.name in FAR_ZONES_FOR_PHONE and self.glance_since is not None and not self.phone_counted_this_glance \
                    and t - self.glance_since >= c.far_glance_confirm_s:
                self.phone_glances.push(t)
                self.phone_counted_this_glance = True
                self._phone_pattern(t, events)

        # ---- A2 long glance / stare -------------------------------------------------------
        if full:
            if on_road:
                if self.road_since is None:
                    self.road_since = t
                if self.glance_since is not None and t - self.road_since >= c.glance_gap_tolerance_s:
                    self._end_glance()
            else:
                self.road_since = None
                if self.glance_since is None:
                    self.glance_since, self.glance_mirror_only, self.glance_stare_emitted = t, True, False
                    self.glance_last_emit = None
                    self.phone_counted_this_glance = False
                if zone.kind not in ("mirror", "instrument"):
                    self.glance_mirror_only = False
            if self.glance_since is not None and not on_road:   # a brief return never fires an alert
                dur = t - self.glance_since
                st.glance_s = dur
                limit = c.long_glance_mirror_s if self.glance_mirror_only else c.long_glance_s
                if dur >= c.stare_s:
                    if not self.glance_stare_emitted or (self.glance_last_emit is not None and t - self.glance_last_emit >= c.escalation_s):
                        self.glance_stare_emitted = True
                        self.glance_last_emit = t
                        events.append(Event(EventType.PROLONGED_STARE, t, self.glance_since, value=dur, detail=zone.name))
                elif dur >= limit:
                    if self.glance_last_emit is None or t - self.glance_last_emit >= c.escalation_s:
                        self.glance_last_emit = t
                        events.append(Event(EventType.LONG_GLANCE, t, self.glance_since, value=dur, detail=zone.name))
        else:
            self._reset_glances(keep_far=True)

        # ---- A3 accumulated eyes-off-road (VATS) ------------------------------------------
        if full:
            counted = 0.0
            if not on_road_wide:
                if zone.kind == "mirror":
                    if self.mirror_dwell_since is None:
                        self.mirror_dwell_since = t
                    if t - self.mirror_dwell_since >= c.vats_mirror_ignore_s:
                        counted = 1.0
                else:
                    counted = 1.0
            if zone.kind != "mirror":
                self.mirror_dwell_since = None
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
            if on_road_wide:
                self.offroad_since = None
                if self.onroad_since is None:
                    self.onroad_since = t
                if t - self.onroad_since >= c.attend_refill_latency_s:
                    self.buffer = min(c.attend_buffer_s, self.buffer + dt)
            else:
                self.onroad_since = None
                if self.offroad_since is None:
                    self.offroad_since = t
                if zone.kind in ("mirror", "instrument"):
                    # AttenD: a mirror / instrument glance starts depleting only after the delay
                    if self.delay_zone_since is None:
                        self.delay_zone_since = t
                    if t - self.delay_zone_since >= c.attend_mirror_delay_s:
                        self.buffer = max(0.0, self.buffer - dt)
                else:
                    self.delay_zone_since = None
                    self.buffer = max(0.0, self.buffer - dt)
            if on_road_wide:
                self.delay_zone_since = None
            st.buffer_s = self.buffer
            if self.buffer <= 1e-4:   # "empty" up to float accumulation error (float32 timestamps: ESP32 and webcam clocks)
                if self.buffer_last_emit is None or t - self.buffer_last_emit >= c.escalation_s:
                    self.buffer_last_emit = t
                    # displayed, not voiced: LONG_GLANCE / VATS voice the same situations
                    events.append(Event(EventType.ATTENTION_BUFFER_EMPTY, t, self.offroad_since or t, value=0.0, detail=zone.name, extra={"audible": False}))
            else:
                self.buffer_last_emit = None

        # ---- A5 gaze concentration / mirror checks ------------------------------------------
        if full:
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
                ml, mu = self.sum_l.total(t) / usable_s, self.sum_u.total(t) / usable_s
                var = max(0.0, self.sum_l2.total(t) / usable_s - ml * ml) + max(0.0, self.sum_u2.total(t) / usable_s - mu * mu)
                sd = math.sqrt(var)
                st.prc, st.gaze_sd_deg = prc, sd
                if prc >= c.prc_concentration and sd < c.prc_max_sd_deg:
                    if self.prc_last_emit is None or t - self.prc_last_emit >= 30.0:
                        self.prc_last_emit = t
                        events.append(Event(EventType.GAZE_CONCENTRATION, t, t - c.prc_window_s, value=prc, extra={"gaze_sd_deg": round(sd, 2)}))
            if zone.kind == "mirror":
                self.last_mirror_t = t
            since = self.last_mirror_t if self.last_mirror_t is not None else self.enabled_since
            if since is not None and t - since >= c.mirror_check_s:
                if self.mirror_check_last_emit is None or t - self.mirror_check_last_emit >= c.mirror_check_s:
                    self.mirror_check_last_emit = t
                    events.append(Event(EventType.NO_MIRROR_CHECK, t, since, value=t - since))

        st.events = events
        return st

    # ------------------------------------------------------------------ pieces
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
        self.glance_mirror_only = True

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
