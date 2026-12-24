"""Drowsiness advisory from PERCLOS, and yawn logging (DashPal additions; no counterpart in the reference runtime).

PERCLOS advisory: when the drowsiness monitor's PERCLOS over perclos_advisory_window_s (60 s) reaches perclos_advisory_limit
(0.15), one 'advisory' is raised; it re-arms once PERCLOS has fallen below the limit. With yawn support, the limit is
perclos_advisory_limit_yawn (0.12) while at least yawn_support_count (3) yawns fell in the last yawn_support_window_s
(900 s). Never a critical alert.

Yawn: mouth aspect ratio (inner-lip height over mouth-corner width, measured on the vision board) above yawn_mar (0.6)
continuously for yawn_min_s (3 s) or more. Like the closure episodes, a yawn starts half-way between the last frame at or
below the limit and the first frame above it, and ends half-way between the last frame above and the first frame below, so
the frame rate does not lengthen it. Logged when it ends (or at yawn_max_s, whichever is first); a gap without a MAR longer
than yawn_gap_s ends it without an event.
"""
from __future__ import annotations

import math
from collections import deque


class PerclosAdvisory:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.armed = True

    def step(self, t, perclos, n_yawns_recent=0):
        c = self.cfg
        lim = c["perclos_advisory_limit"]
        if c["yawn_support_count"] > 0 and n_yawns_recent >= c["yawn_support_count"]:
            lim = min(lim, c["perclos_advisory_limit_yawn"])
        if not math.isfinite(perclos):
            return None
        if self.armed and perclos >= lim - 1e-12:
            self.armed = False
            return ("advisory", t, perclos, lim)
        if not self.armed and perclos < lim:
            self.armed = True
        return None


class YawnDetector:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.on = None
        self.t_last = None
        self.t_above = None
        self.logged = False
        self.times = deque()

    def recent(self, t):
        w = self.cfg["yawn_support_window_s"]
        while self.times and self.times[0] < t - w:
            self.times.popleft()
        return len(self.times)

    def step(self, t, mar):
        c = self.cfg
        out = None
        ok = mar is not None and math.isfinite(mar)
        if self.on is not None and self.t_last is not None and t - self.t_last > c["yawn_gap_s"]:
            self.on, self.logged = None, False
        if ok:
            if mar > c["yawn_mar"]:
                if self.on is None:
                    near = self.t_last is not None and t - self.t_last <= c["yawn_gap_s"]
                    self.on, self.logged = (0.5 * (self.t_last + t) if near else t), False
                elif not self.logged and t - self.on >= c["yawn_max_s"] - 1e-9:
                    out = ("yawn", t, self.on, t - self.on)
                    self.logged = True
                self.t_above = t
            else:
                if self.on is not None and not self.logged:
                    t_end = 0.5 * (self.t_above + t)
                    if t_end - self.on >= c["yawn_min_s"] - 1e-9:
                        out = ("yawn", t, self.on, t_end - self.on)
                self.on, self.logged = None, False
            self.t_last = t
        if out is not None:
            self.times.append(t)
        return out
