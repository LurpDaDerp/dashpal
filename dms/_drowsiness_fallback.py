"""Minimal drowsiness state used only when ``dms.drowsiness`` (the sibling module) is not
importable: openness from a running EAR baseline with fixed thresholds, closure timing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .alerts import Event, EventType
from .util import DecayingHistogram1D


@dataclass
class DrowsinessState:
    openness: float = 1.0
    eyes_open: bool = True
    ear_open_baseline: float | None = None
    closure_active: bool = False
    closure_duration_s: float = 0.0
    blink_rate_per_min: float = 0.0
    blink_mean_duration_s: float = 0.0
    long_blink_count: int = 0
    perclos: float | None = None
    perclos_valid: bool = False
    yawn_active: bool = False
    yawn_count_window: int = 0
    nod_count_window: int = 0
    score: float = 0.0
    level: str = "ALERT"
    events: list = field(default_factory=list)


class DrowsinessTracker:
    def __init__(self, config) -> None:
        self.cfg = config.drowsiness
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self.ear_hist = DecayingHistogram1D(c.ear_hist_lo, c.ear_hist_hi, c.ear_hist_bin, c.ear_window_s)
        self.closed = False
        self.closed_since = None
        self.last_t = None

    def update(self, t: float, feat, head_turn_deg: float | None = None, head_pitch_dev: float | None = None) -> DrowsinessState:
        c = self.cfg
        st = DrowsinessState()
        ear = getattr(feat, "ear", math.nan)
        if not getattr(feat, "face_present", False) or not math.isfinite(ear):
            st.openness = 1.0 if not self.closed else 0.0
            st.eyes_open = not self.closed
            return st
        self.ear_hist.add(ear, t)
        base = self.ear_hist.quantile(c.ear_open_percentile / 100.0) if self.ear_hist.mass() > 0 else None
        if base is None or base <= 1e-6:
            base = max(ear, 1e-6)
        closed_level = c.ear_closed_ratio * base
        openness = (ear - closed_level) / max(base - closed_level, 1e-6)
        openness = min(max(openness, 0.0), 1.0)
        if not self.closed and openness < c.close_enter:
            self.closed, self.closed_since = True, t
        elif self.closed and openness > c.close_exit:
            self.closed, self.closed_since = False, None
        st.openness = openness
        st.ear_open_baseline = base
        st.eyes_open = openness >= c.eyes_open_threshold
        st.closure_active = self.closed
        st.closure_duration_s = (t - self.closed_since) if self.closed else 0.0
        return st
