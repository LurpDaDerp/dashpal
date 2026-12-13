"""Alert state machine: one state per frame from the decision layer, the drowsiness monitor and the runtime's face-lost
output. Ported from the reference (gaze-deploy dms/alerts.py AlertMachine); the only change is the return timing below.

States by priority (urgency): unresponsive (3), sleep (3), microsleep (3), distracted (2), drowsy (2), face_lost (1),
startup (0), ok (0). 'unresponsive' also comes from a distraction warning whose gaze did not return to the road within
unresponsive_after_s (DashPal: 'returned' needs return_min_s of continuous on-road frames, so a blink's head-only
frame during an eyes-only glance is not a return; 0 = the reference: any on-road frame; the on-road run is timed only
inside the current distraction). Every state is held min_state_s after its cause ends. 'degraded' = level 'head' for degraded_s.

Distance-dependent no-return (DashPal, no_return_ref_s): the no-return timer advances at the rate
min(1, max(unresponsive_after_s / unresponsive_after_max_s, no_return_ref_s / T)), with T the frame's single-glance limit
(the decision layer's single_limit_s on an off-road frame), so the escalation comes clamp(unresponsive_after_s x T /
no_return_ref_s, unresponsive_after_s, unresponsive_after_max_s) after the warning for a steady glance. A frame with no
off-road limit of its own (on the road, unknown, held) advances at the last off-road frame's rate (1 before any). The
timer is piecewise linear in time (a new piece whenever the rate changes), so a rate of 1 throughout is exactly
t - (distraction start). no_return_ref_s null = rate 1 (the reference).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

STATES = ("ok", "startup", "face_lost", "drowsy", "distracted", "microsleep", "sleep", "unresponsive")
URGENCY = {"ok": 0, "startup": 0, "face_lost": 1, "drowsy": 2, "distracted": 2, "microsleep": 3, "sleep": 3, "unresponsive": 3}
PRIORITY = {s: i for i, s in enumerate(STATES)}


@dataclass
class AlertOut:
    t: float
    state: str
    urgency: int
    causes: tuple = ()
    degraded: bool = False
    events: list = field(default_factory=list)
    distraction_unresponsive: bool = False


class AlertMachine:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.state = "startup"
        self.until = {}
        self.closure_stage = None
        self.face_lost = False
        self.dist_on = None
        self.returned = False
        self.head_since = None
        self.on_since = None
        self.t_last = None            # previous step's time, and whether it was off-road (the half-way return start)
        self.off_last = False
        self.rate_last = 1.0          # the no-return rate of the last off-road frame with a limit (no_return_ref_s)
        self.nr_acc = 0.0             # the no-return timer: nr_acc + (t - nr_t0) x nr_rate
        self.nr_t0 = 0.0
        self.nr_rate = 1.0
        self.long_last = False        # the long-glance cause was active on the previous step (no_return_restart)

    def step(self, t, calibrated, distraction_active=(), offroad=None, drowsy_events=(), closed=False, face_events=(), level="both",
             perclos=math.nan, limit_s=math.nan) -> AlertOut:
        """limit_s: the frame's own single-glance limit when it is off-road (the decision layer's single_limit_s), else NaN."""
        c = self.cfg
        t = float(t)
        ref = c.get("no_return_ref_s")
        if ref is not None and math.isfinite(ref) and math.isfinite(limit_s) and limit_s > 0.0:
            lo = 0.0
            mx = c.get("unresponsive_after_max_s")
            if mx is not None and math.isfinite(mx) and mx > 0.0:
                lo = c["unresponsive_after_s"] / mx
            self.rate_last = min(1.0, max(lo, ref / limit_s))
        rate = self.rate_last
        for e in drowsy_events:
            k = e.kind
            if k in ("microsleep", "sleep", "unresponsive"):
                if self.closure_stage is None or PRIORITY[k] > PRIORITY[self.closure_stage]:
                    self.closure_stage = k
        if not closed and self.closure_stage is not None:
            self.until[self.closure_stage] = max(self.until.get(self.closure_stage, -math.inf), t + c["min_state_s"])
            self.closure_stage = None
        for kind in face_events:
            if kind == "face_lost_start":
                self.face_lost = True
            elif kind == "face_lost_end":
                self.face_lost = False
                self.until["face_lost"] = t + c["min_state_s"]
        active = set()
        if self.closure_stage is not None:
            active.add(self.closure_stage)
        dist_unresp = False
        long_now = "long_glance" in distraction_active
        if distraction_active:
            if self.dist_on is None:
                self.dist_on, self.returned = t, False
                self.on_since = None          # a return is timed from inside this distraction only
                self.nr_acc, self.nr_t0, self.nr_rate = 0.0, t, rate
            elif long_now and not self.long_last and self.returned and c.get("no_return_restart", False):
                # a new long glance while another cause (VATS) keeps the distraction on, after the driver had returned:
                # its no-return timing starts afresh, as for a new distraction (a running timer keeps its start)
                self.dist_on, self.returned = t, False
                self.on_since = None
                self.nr_acc, self.nr_t0, self.nr_rate = 0.0, t, rate
            elif rate != self.nr_rate:
                # a new piece of the no-return timer from the previous step (the current frame's rate covers (t_last, t])
                self.nr_acc += (self.t_last - self.nr_t0) * self.nr_rate
                self.nr_t0, self.nr_rate = self.t_last, rate
            if offroad is False:
                if self.on_since is None:
                    # the return starts half-way between the last off-road frame and this one, never before the distraction
                    half = 0.5 * (self.t_last + t) if (self.off_last and self.t_last is not None) else t
                    self.on_since = max(self.dist_on, half)
                if t - self.on_since >= c.get("return_min_s", 0.0) - 1e-9:
                    self.returned = True
            elif offroad is True:
                self.on_since = None
            active.add("distracted")
            if not self.returned and self.nr_acc + (t - self.nr_t0) * self.nr_rate >= c["unresponsive_after_s"] - 1e-9:
                active.add("unresponsive")
                dist_unresp = True
        else:
            if self.dist_on is not None:
                self.until["distracted"] = t + c["min_state_s"]
            self.dist_on = None
            self.on_since = None
        self.long_last = long_now
        if c["perclos_alert"] and math.isfinite(perclos) and perclos >= c["perclos_limit"]:
            active.add("drowsy")
        if self.face_lost:
            active.add("face_lost")
        for s, u in list(self.until.items()):
            if t <= u + 1e-9:
                active.add(s)
            else:
                del self.until[s]
        if not calibrated:
            active.add("startup")
        new = max(active, key=PRIORITY.get) if active else "ok"
        if "startup" in active and len(active) > 1:
            new = max(active - {"startup"}, key=PRIORITY.get)
        ev = []
        if new != self.state:
            ev.append(("leave", t, self.state))
            ev.append(("enter", t, new))
            self.state = new
        if level == "head":
            self.head_since = t if self.head_since is None else self.head_since
        elif level in ("both", "one") or (level == "lost" and c.get("degraded_reset_on_lost", False)):
            self.head_since = None          # (degraded_reset_on_lost) a lost face is no head-only view
        degraded = self.head_since is not None and t - self.head_since >= c["degraded_s"] - 1e-9
        self.t_last, self.off_last = t, offroad is True
        return AlertOut(t, new, URGENCY[new], tuple(sorted(active, key=PRIORITY.get, reverse=True)), degraded, ev, dist_unresp)
