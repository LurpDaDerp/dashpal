"""Inattention decision layer: elliptical per-direction boundary, zones, single long glance and VATS timers.

Ported from the reference decision layer (gaze-deploy dms/decision.py; 'true' and 'fixed' boundaries, no attention buffer, no
spread boundary). Timers count seconds from timestamps. An off-road stretch starts half-way between the last on-road and the
first off-road frame and ends half-way to the first on-road frame. 'none' slots are transparent; frames with a face but an
unknown state hold every timer; a gap longer than gap_reset_s ends the glance; on-road blips shorter than tolerance_s keep a
glance open.

DashPal adaptations (config 'decision'):
- deviation-dependent single-glance limit (glance_curve, on by default): the glance integrator adds seg / T per frame and
  warns at 1, with T the frame's own limit. For a channel (gaze: bounds true_deg; head: head_deg) off the road with
  normalised radius r and components u (left / right), v (up / down): E_lr = r x B_lr (B_lr the true-degree bound of the
  frame's horizontal side), E_dn = r x B_down; T_lr(E) is curve_lr_near_s up to curve_lr_near_deg, then falls linearly
  through (curve_lr_far_deg, curve_lr_far_s) and on with the same slope to curve_min_s; T_down(E) likewise with the
  curve_down_* points; the vertical weight w = v^2 / r^2 goes to T_down(E_dn) below the centre and to the flat curve_up_s
  above it: T = (1 - w) T_lr(E_lr) + w T_vert. Both channels off the road: the smaller limit. force_down frames:
  curve_down_far_s; lost_off frames: curve_lost_s. A known speed below speed_tier_high_kmh adds curve_low_speed_add_s to
  every limit. glance_curve false = the speed tiers below.
- speed tiers (single_glance_by_speed, used with glance_curve false): the single-glance limit is single_glance_speed_ge50_s (2.5 s) at a known speed of
  speed_tier_high_kmh (50) or more, single_glance_speed_20to50_s (3.5 s) below that, single_glance_speed_unknown_s (2.5 s)
  without a known speed, for every zone. Off: the reference's single_mirror_s / single_cabin_s by zone category.
- speed gate (speed_gate 'hysteresis'): with a known speed, warnings are allowed from speed_gate_on_kmh (20) and stay allowed
  until the speed has stayed below speed_gate_off_kmh (15) for speed_gate_off_hold_s (2 s). While the gate is closed the
  off-road state and glance logging keep running, but no warning starts, a running warning ends, the single-glance timer
  is held at zero and the VATS window is emptied. 'simple' = the reference (below speed_gate_on_kmh everything resets and
  the frame is not judged). Unknown speed: the gate is open.
- VATS clear margin (vats_clear_margin_s): the clear test is acc < vats_limit_s - margin. The reference starts VATS at
  acc >= limit - 1e-9 but clears it at acc < limit, so a window holding exactly 10.0 s of off-road time (common at 5 Hz,
  where intervals are multiples of 0.2 s) flips start / clear on every frame through floating-point rounding. 0 = the
  reference.
- VATS radius (vats_min_r): an off-road frame adds its time to the VATS window only when its gaze radius r is at least
  vats_min_r, its zone is 'down', its head channel is off the road, or it is a force_down or lost_off frame; the stretch
  that counts starts and ends half-way between frames, as a glance does. Glances between the boundary and vats_min_r still
  run the single-glance timer and the glance log. null or <= 1 = every off-road frame counts (the reference).
- glance logging: every off-road glance that lasted glance_log_min_s (2.0 s) or more gives a 'glance' event when it ends.
- look-down closure (FrameIn.force_down): a calibrated face frame inside a closure episode that began right after a
  downward look (the drowsiness monitor suspends its microsleep / sleep timers there) is off-road, zone 'down': the eyes
  are not on the road, whichever the cause. Never set in reference mode.
- no on-road credit without a gaze (FrameIn.no_credit): on a frame the engine marks (a clipped face with no gaze reading,
  dms/engine.py) a head channel that reads on the road gives an unknown state instead (timers held, nothing ended); a head
  channel that reads off the road still counts. Never set in reference mode (no landmark box there).
- a glance that runs while the speed gate is closed is not timed; once the gate opens, the single-glance timer and the
  LONG_GLANCE onset and value start from the last gated frame, not from the glance's start (the GLANCE log keeps the
  glance's real start and length).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

EPS_T = 1e-9


class FrameIn(NamedTuple):
    t: float
    data: str
    calibrated: bool
    level: str = "both"
    dy: float = math.nan
    dp: float = math.nan
    hy: float = math.nan
    hp: float = math.nan
    lost_off: bool = False
    speed_kmh: float = math.nan
    force_down: bool = False
    no_credit: bool = False
    down_deg: float = math.nan       # fused degrees below the resting pose (decision.down_fused): head pitch + lid term


class DEvent(NamedTuple):
    kind: str            # 'distraction_start', 'distraction_end', 'glance'
    cause: str           # 'long_glance', 'vats', '' (glance: the zone)
    t: float
    t_onset: float
    detail: float        # glance duration / VATS seconds


@dataclass
class DecisionOut:
    t: float
    offroad: bool | None
    zone: str = ""
    category: str = ""
    r_gaze: float = math.nan
    r_head: float = math.nan
    glance_s: float = 0.0
    single_I: float = 0.0
    single_limit_s: float = math.nan
    vats_s: float = 0.0
    gate_open: bool = True
    active: tuple = ()
    events: list = field(default_factory=list)


class DecisionLayer:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        c = self.cfg
        if c["boundary"] not in ("fixed", "true"):
            raise ValueError(f"decision boundary {c['boundary']!r} is not ported")
        if c["drive_side"] not in ("symmetric", "left", "right"):
            raise ValueError(c["drive_side"])
        if c["speed_gate"] not in ("simple", "hysteresis"):
            raise ValueError(c["speed_gate"])
        self.tan_sector = math.tan(math.radians(c["sector_deg"]))
        self.reset()

    def reset(self):
        self.t_prev = None
        self.prev_off = False
        self.prev_vats = False             # the previous frame was off-road and counted towards VATS (vats_min_r)
        self.t_data = None
        self.off = False
        self.glance_on = None
        self.glance_count_from = None      # last gated frame time inside the running glance (None: timed from glance_on)
        self.glance_I = 0.0
        self.glance_alert = False
        self.glance_zone = ""
        self.on_since = None
        self.last_zone = ""
        self.last_dir = ""
        self.last_face_off = False
        self.vats_iv = deque()
        self.vats_alert = False
        self.vats_on = None
        self.t_unk = None
        self.last_u = 0.0
        self.prev_cat = ""
        self.gate_open = False
        self.gate_low_s = 0.0
        self.t_gate = None
        self.frame_T = math.nan            # the current off-road frame's single-glance limit (NaN: not an off-road frame)
        self.away = False                  # the running glance holds a face loss attributed to a turn away (away_latch)
        self.away_on = 0.0                 # on-road time gathered inside the latch (leaky)
        self.t_any = None

    # ---- boundaries
    def gaze_bounds(self):
        c = self.cfg
        if c["boundary"] == "true":
            ny, np_ = c["noise_z"] * c["noise_deg"][0], c["noise_z"] * c["noise_deg"][1]
            g, b = c["gain"], c["true_deg"]
            return (max(g[0] * b[0], ny), max(g[1] * b[1], ny), max(g[2] * b[2], np_), max(g[3] * b[3], np_))
        return tuple(c["fixed_deg"])

    @staticmethod
    def _norm(y, p, b):
        u = y / (b[0] if y > 0 else b[1])
        v = p / (b[2] if p > 0 else b[3])
        return math.hypot(u, v), u, v

    def _zone(self, u, v):
        if abs(v) <= abs(u) * self.tan_sector:
            return "left" if u > 0 else "right"
        return "up" if v > 0 else "down"

    def category(self, zone, u=0.0):
        c = self.cfg
        if zone in ("left", "right"):
            return "mirror"
        if zone == "down":
            return "cabin"
        if zone == "up":
            if c["drive_side"] == "symmetric" or not c["up_driver_side_cabin"]:
                return "mirror"
            if u == 0:
                return "mirror"
            towards_left = u > 0
            passenger_left = c["drive_side"] == "right"
            return "mirror" if towards_left == passenger_left else "cabin"
        return "cabin"

    def limit_s(self, cat, speed_kmh):
        c = self.cfg
        if c["single_glance_by_speed"]:
            if not math.isfinite(speed_kmh):
                return c["single_glance_speed_unknown_s"]
            return c["single_glance_speed_ge50_s"] if speed_kmh >= c["speed_tier_high_kmh"] else c["single_glance_speed_20to50_s"]
        return c["single_mirror_s"] if cat == "mirror" else c["single_cabin_s"]

    # ---- the deviation-dependent limit (glance_curve)
    def _curve(self, e, near_deg, near_s, far_deg, far_s):
        """near_s up to near_deg, then linear through (far_deg, far_s) and on with the same slope, never below curve_min_s."""
        x = near_s if e <= near_deg else near_s + (e - near_deg) * (far_s - near_s) / (far_deg - near_deg)
        return max(x, self.cfg["curve_min_s"])

    def channel_limit_s(self, r, u, v, b_true):
        """One channel's limit (before the speed term) from its normalised radius r, components u, v and its true-degree
        bounds (left, right, up, down)."""
        c = self.cfg
        t_lr = self._curve(r * (b_true[0] if u > 0 else b_true[1]), c["curve_lr_near_deg"], c["curve_lr_near_s"],
                           c["curve_lr_far_deg"], c["curve_lr_far_s"])
        if v == 0.0 or not r > 0.0:
            return t_lr
        w = min(1.0, (v * v) / (r * r))
        if v < 0.0:
            t_v = self._curve(r * b_true[3], c["curve_down_near_deg"], c["curve_down_near_s"], c["curve_down_far_deg"],
                              c["curve_down_far_s"])
        else:
            t_v = c["curve_up_s"]
        return (1.0 - w) * t_lr + w * t_v

    def _speed_add(self, speed_kmh):
        c = self.cfg
        return c["curve_low_speed_add_s"] if (math.isfinite(speed_kmh) and speed_kmh < c["speed_tier_high_kmh"]) else 0.0

    def _vats_min_r(self):
        m = self.cfg.get("vats_min_r")
        return m if (m is not None and math.isfinite(m) and m > 1.0) else None

    def _update_gate(self, t, v):
        """Hysteresis speed gate (known speeds only; unknown = open)."""
        c = self.cfg
        dt = 0.0 if self.t_gate is None else max(0.0, t - self.t_gate)
        self.t_gate = t
        if not math.isfinite(v):
            self.gate_open = True
            self.gate_low_s = 0.0
            return
        if v >= c["speed_gate_on_kmh"]:
            self.gate_open = True
            self.gate_low_s = 0.0
        elif self.gate_open:
            self.gate_low_s = self.gate_low_s + dt if v < c["speed_gate_off_kmh"] else 0.0
            if self.gate_low_s >= c["speed_gate_off_hold_s"] - EPS_T:
                self.gate_open = False
                self.gate_low_s = 0.0

    # ---- one frame
    def step(self, f: FrameIn) -> DecisionOut:
        c, ev = self.cfg, []
        t = float(f.t)
        out = DecisionOut(t, None)
        if self.t_data is not None and t - self.t_data > c["gap_reset_s"] + EPS_T:
            self._end_glance(self.t_data, ev)
            self.t_prev = None
        if f.data != "none":
            self.t_data = t
        gated = False
        if c["speed_gate"] == "simple":
            if math.isfinite(f.speed_kmh) and f.speed_kmh < c["speed_gate_on_kmh"]:
                self._end_glance(t, ev)
                self._clear_all(t, ev)
                self.t_prev = None
                self.gate_open = False
                out.events = ev
                return self._fill(out, f.speed_kmh)
            self.gate_open = True
        else:
            self._update_gate(t, f.speed_kmh)
            gated = not self.gate_open
        if f.data == "none":
            out.events = ev
            return self._fill(out, f.speed_kmh)
        state, zone, u_dir = None, "", 0.0
        curve = c.get("glance_curve", False)
        t_lim, vats_ok = math.nan, True
        vmin = self._vats_min_r()
        latch = c.get("away_latch", False)
        if f.calibrated and f.data == "face" and f.force_down:
            state, zone, u_dir = True, "down", 0.0
            self.last_zone, self.last_dir, self.last_face_off, self.last_u = "down", "down", True, 0.0
            t_lim = c["curve_down_far_s"]
        elif f.calibrated and f.data == "face":
            lv = 1.0 - c["hyst_frac"] if self.off else 1.0
            rg = rh = -1.0
            ug = vg = uh = vh = 0.0
            if f.level in ("both", "one") and math.isfinite(f.dy) and math.isfinite(f.dp):
                rg, ug, vg = self._norm(f.dy, f.dp, self.gaze_bounds())
                out.r_gaze = rg
            if math.isfinite(f.hy) and math.isfinite(f.hp) and math.isfinite(min(c["head_deg"])):
                rh, uh, vh = self._norm(f.hy, f.hp, c["head_deg"])
                out.r_head = rh
            rd = -1.0
            if c.get("down_fused", False) and math.isfinite(f.down_deg):
                rd = max(f.down_deg, 0.0) / c["down_fused_deg"]
            if (rg >= 0 or rh >= 0) and f.no_credit and not (rg > lv or rh > lv or rd > lv):
                pass                    # on the road by the head alone on a clipped, gaze-less frame: unknown (no credit)
            elif rg >= 0 or rh >= 0:
                state = rg > lv or rh > lv or rd > lv
                u, v = (ug, vg) if rg >= rh else (uh, vh)
                if rd > lv and rd >= max(rg, rh):
                    u, v = 0.0, -rd     # the fused down channel leads: straight down
                if u or v:
                    self.last_dir = self._zone(u, v)
                u_dir = u
                if state:
                    zone = self._zone(u, v)
                    self.last_zone = zone
                    if curve:
                        t_lim = math.inf
                        if rg > lv:
                            t_lim = min(t_lim, self.channel_limit_s(rg, ug, vg, c["true_deg"]))
                        if rh > lv:
                            t_lim = min(t_lim, self.channel_limit_s(rh, uh, vh, c["head_deg"]))
                        if rd > lv:
                            t_lim = min(t_lim, self._curve(f.down_deg, c["curve_down_near_deg"], c["curve_down_near_s"],
                                                           c["curve_down_far_deg"], c["curve_down_far_s"]))
                    if vmin is not None:
                        vats_ok = rg >= vmin or rh > lv or rd > lv or zone == "down"
                self.last_face_off = state
                self.last_u = u
        elif f.calibrated and f.data == "face_lost" and (f.lost_off or (latch and self.away)):
            # a face loss attributed to a turn away; with the away latch every face_lost frame of that glance stays off the
            # road (the runtime's lost_max_s cap and a blip no longer end it)
            state = True
            if f.lost_off and latch and not self.away:
                self.away, self.away_on = True, 0.0
            zone = (self.last_zone if self.last_face_off and self.last_zone else self.last_dir) or "down"
            u_dir = self.last_u
            t_lim = c["curve_lost_s"]
        dt_any = 0.0 if self.t_any is None else min(max(0.0, t - self.t_any), c["gap_reset_s"])
        self.t_any = t
        if latch and self.away:
            # the latch ends on on-road evidence gathered across blips: a face read on the road on about every other frame is
            # a driver facing forward with a flickering detection, not a head turned away
            if state is False:
                self.away_on += dt_any
            else:
                self.away_on = max(0.0, self.away_on - c["away_leak"] * dt_any)
            if self.away_on >= c["tolerance_s"] - EPS_T:
                if gated:
                    self.away = False
                else:
                    self._end_glance(self.on_since if (self.on_since is not None and not self.prev_off) else t, ev)
        if state is None and latch and self.away and f.calibrated and f.data == "face":
            # a face frame with no usable state inside a turn-away glance is still away
            state = True
            zone = (self.last_zone if self.last_zone else self.last_dir) or "down"
            u_dir = self.last_u
            t_lim = c["curve_lost_s"]
        out.offroad = state
        if state:
            self.frame_T = (t_lim + self._speed_add(f.speed_kmh)) if curve else self.limit_s(self.category(zone, u_dir), f.speed_kmh)
        else:
            self.frame_T = math.nan
        if state is None:
            if self.t_prev is not None:
                self.t_unk = t
            if gated:
                self._gate_clear(t, ev)
            out.events = ev
            return self._fill(out, f.speed_kmh)
        cat = self.category(zone, u_dir) if state else ""
        out.zone, out.category = zone, cat
        self.off = state
        tp = self.t_prev
        cont = tp is not None and self.t_unk is None
        t_ref = self.t_unk if self.t_unk is not None else tp
        t_lo = t if t_ref is None else 0.5 * (t_ref + t)
        self.t_unk = None
        if state:
            seg0 = tp if (cont and self.prev_off) else t_lo
            seg = t - seg0
            if self.glance_on is None:
                self.glance_on = seg0
                self.glance_count_from = None
                self.glance_I = 0.0
                self.glance_zone = zone
            self.glance_I += seg / self.frame_T
            self.on_since = None
            vats_cat = c["vats"] and (c["vats_include_mirror"] or cat == "cabin")
            if vats_ok:
                # a VATS stretch that begins inside a running glance starts half-way after its last non-counting frame
                v0 = (0.5 * (tp + t)) if (cont and self.prev_off and not self.prev_vats) else seg0
                if vats_cat and t > v0:
                    self.vats_iv.append((v0, t))
            elif cont and self.prev_off and self.prev_vats and c["vats"] and (c["vats_include_mirror"] or self.prev_cat == "cabin"):
                self.vats_iv.append((tp, 0.5 * (tp + t)))        # the counting stretch ends half-way
        else:
            if cont and self.prev_off and self.prev_vats and self.glance_on is not None and t_lo > tp:
                if c["vats"] and (c["vats_include_mirror"] or self.prev_cat == "cabin"):
                    self.vats_iv.append((tp, t_lo))
            if self.prev_off or self.on_since is None:
                self.on_since = t_lo
            if self.glance_on is not None and t - self.on_since >= c["tolerance_s"] - EPS_T:
                self._end_glance(self.on_since, ev)
        if gated:
            self._gate_clear(t, ev)
        else:
            if c["single"] and self.glance_on is not None and not self.glance_alert and self.glance_I >= 1.0 - 1e-9:
                self.glance_alert = True
                g0 = self.glance_on if self.glance_count_from is None else max(self.glance_on, self.glance_count_from)
                ev.append(DEvent("distraction_start", "long_glance", t, g0, t - g0))
            if c["vats"]:
                while self.vats_iv and self.vats_iv[0][1] <= t - c["vats_window_s"]:
                    self.vats_iv.popleft()
                acc = sum(b - max(a, t - c["vats_window_s"]) for a, b in self.vats_iv)
                out.vats_s = acc
                if not self.vats_alert and acc >= c["vats_limit_s"] - 1e-9:
                    self.vats_alert, self.vats_on = True, t
                    ev.append(DEvent("distraction_start", "vats", t, t - c["vats_window_s"], acc))
                elif (self.vats_alert and acc < c["vats_limit_s"] - c["vats_clear_margin_s"] and not state and self.on_since is not None
                      and t - self.on_since >= c["vats_clear_onroad_s"] - EPS_T):
                    self.vats_alert = False
                    ev.append(DEvent("distraction_end", "vats", t, self.vats_on, acc))
        self.t_prev, self.prev_off, self.prev_cat = t, state, cat
        self.prev_vats = bool(state and vats_ok)
        out.events = ev
        return self._fill(out, f.speed_kmh)

    def _gate_clear(self, t, ev):
        """Speed gate closed: no warning may run or start; the single-glance timer and the VATS window restart."""
        if self.glance_alert and self.glance_on is not None:
            ev.append(DEvent("distraction_end", "long_glance", t, self.glance_on, t - self.glance_on))
        self.glance_alert = False
        self.glance_I = 0.0
        if self.glance_on is not None:
            self.glance_count_from = t
        if self.vats_alert:
            ev.append(DEvent("distraction_end", "vats", t, self.vats_on, 0.0))
        self.vats_alert = False
        self.vats_iv.clear()

    def _fill(self, out, speed_kmh=math.nan):
        out.glance_s = (out.t - self.glance_on) if self.glance_on is not None else 0.0
        out.single_I = self.glance_I if self.glance_on is not None else 0.0
        if out.offroad and math.isfinite(self.frame_T):
            out.single_limit_s = self.frame_T
        elif self.cfg.get("glance_curve", False):
            out.single_limit_s = self.cfg["curve_lr_near_s"] + self._speed_add(speed_kmh)   # a glance starting at the boundary
        else:
            out.single_limit_s = self.limit_s(out.category or "mirror", speed_kmh)
        out.gate_open = self.gate_open
        out.active = tuple(k for k, a in (("long_glance", self.glance_alert), ("vats", self.vats_alert)) if a)
        return out

    def _end_glance(self, t_end, ev):
        if self.glance_on is not None:
            if self.glance_alert:
                ev.append(DEvent("distraction_end", "long_glance", t_end, self.glance_on, t_end - self.glance_on))
            d = t_end - self.glance_on
            if self.cfg["glance_log_min_s"] is not None and d >= self.cfg["glance_log_min_s"] - 1e-9:
                ev.append(DEvent("glance", self.glance_zone, t_end, self.glance_on, d))
        self.glance_on, self.glance_I, self.glance_alert = None, 0.0, False
        self.glance_count_from = None
        self.prev_off = False
        self.away = False
        self.prev_vats = False

    def _clear_all(self, t, ev):
        if self.vats_alert:
            ev.append(DEvent("distraction_end", "vats", t, self.vats_on, 0.0))
        self.vats_iv.clear()
        self.vats_alert = False
        self.off = False
