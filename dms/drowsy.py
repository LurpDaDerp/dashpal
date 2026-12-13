"""Drowsiness from eye openness: closure episodes with microsleep / sleep / unresponsive timers, blinks, blink rate, PERCLOS.

Ported from the reference drowsiness monitor (gaze-deploy dms/drowsy.py, 'mean' eye combine, one episode, the EAR source
'drowsy_no_blend' because the device runs no blendshape model). Raw openness r per frame (mean EAR; NaN = no eye data). The
driver's own open level is the running q-quantile (0.7) of r over window_s (120 s), one sample per sample_dt_s. Relative
closure z = 1 - r / level. An episode starts at z >= close_on and ends at z < close_off; onset and end are placed half-way
between frames. A gap without eye data longer than gap_reset_s ends the episode ('closure_reset'). PERCLOS = share of usable
time with z >= perclos_z per window, each frame weighted until the next (capped max_frame_dt_s).

DashPal adaptation (config 'drowsy'): the MICROSLEEP and SLEEP timers are suspended
- for the whole episode when the last readable gaze before the episode was below the down boundary (look_down_at_onset; the
  engine takes that gaze only from frames read with open eyes, 'look_down_open_z');
- for the whole episode when it is a head-drop closure (HeadDrop, 'head_drop_*'; no calibration needed): it begins inside a
  head-drop run, or a run starts while it is at most head_drop_young_s old (the head dropped with the lids). A head that drops
  later is a nod and changes nothing; a closure longer than head_drop_young_s that was no look-down clears the head samples;
- on every frame where the head is pitched down past the head down boundary (head_down), when the head was already down
  at the episode's onset (a look at the lap; 'head_down_onset_only'). A head that drops during a closure that began with
  the head up is a nod, the classic sign of falling asleep, and does not suspend anything. head_down_onset_only false =
  every head-down frame suspends;
- on every frame where the face is not frontal enough to read both eyes (non_frontal: head yaw against the camera, decided
  by the caller; never the eye-readable flags, which also drop when the lids cross during a real closure).
A suspended frame interval does not count toward the microsleep / sleep timers. The 6 s eyes-closed UNRESPONSIVE timer
counts the whole closure and is never suspended (unresponsive_suspended false): six seconds of closed eyes are unresponsive
whatever the head does, so a look-down or a slumped head can never hide a long closure. The engine also treats a closure
that began right after a downward look as eyes off the road ('down') for the distraction timers (state.lookdown_closure).
Frames whose closure would be suspended (head down, non-frontal, or inside a look-down episode) are left out of PERCLOS:
their low EAR comes from the pose, not from the lids. With the suspension switches off the monitor is the reference, event
for event.

Arming (DashPal, config 'drowsy.arm_level_s'): the closure alerts (MICROSLEEP, SLEEP and the eyes-closed UNRESPONSIVE, all
measured against the open level) are armed only while the open level rests on at least arm_level_s of usable EAR samples,
that is while its window holds samples spanning arm_level_s: ceil(arm_level_s / sample_dt_s) + 1 samples (151 for 30 s at
one sample per 0.2 s). With the grid sampler (config 'drowsy.sample_grid') the samples are due every 0.2 s on a fixed grid,
so this is 30 s of usable eye data at any frame rate (within one frame). While not armed the timers emit nothing, so the
alert machine never enters a closure state; a closure that is still open when the monitor becomes armed alerts on that
frame with its whole counted length. Closure episodes, blinks, the eyes_closed flag and PERCLOS keep running (PERCLOS and
the advisory keep their own data rule: 30 s of usable data in the 60 s window). Null = always armed (the reference).

Gap bridge (DashPal, config 'drowsy.gap_bridge_s'): the reference's 0.5 s gap_reset_s was set at 15 fps, where it takes 7
lost frames; at the device's estimated 5 fps two lost frames (a missed face, two FRAMEs lost on the link) exceed it, and
every closure timer would restart. A gap without eye data longer than gap_reset_s but no longer than gap_bridge_s (1.0 s)
keeps the episode open when the next frame with eye data is still closed (z >= close_off); the gap then counts as closed
time for every timer. If that frame is open, or the gap is longer than gap_bridge_s, the episode ends with
'closure_reset' at its last closed frame, as in the reference. Null = the reference (no bridge).

Re-learning (config 'drowsy.relearn_gap_s'): when a face comes back after at least relearn_gap_s with no face (a driver or
seat change), the open level is learned again from nothing, and with it the arming: an open episode is first closed with
'closure_reset'. relearn() does the same on demand (the engine calls it on a forced recalibration when
'drowsy.relearn_on_recalibration' is set). Null / false = never (the reference).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DEvent:
    kind: str          # blink, microsleep, sleep, unresponsive, closure_end, closure_reset
    t: float
    onset: float
    duration: float    # counted (unsuspended) closure seconds for timer events; wall duration for blink / end / reset


@dataclass
class DState:
    z: float = math.nan
    k: float = 1.0           # the low-camera compensation of this frame (drowsy.pitch_comp_*): thresholds x k, z_of() = z / k
    closed: bool = False
    level: float = math.nan
    blink_rate_per_min: float = math.nan
    perclos: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    counted_s: float = 0.0
    suspended: bool = False
    lookdown_closure: bool = False    # inside a closure episode that began right after a downward look
    armed: bool = True                # closure alerts armed (the open level rests on enough samples)


class RunningQuantile:
    """grid true: samples are due on a sample_dt_s grid (next due = last due + sample_dt_s; after a gap of a whole period or
    more the grid restarts at the frame), so the mean spacing is sample_dt_s at any frame rate. grid false (the reference):
    a sample when at least sample_dt_s has passed since the last one, so the spacing rounds up to whole frames."""
    def __init__(self, window_s, sample_dt_s, q, min_samples, grid=False):
        self.window_s, self.sample_dt_s, self.q, self.min_samples, self.grid = window_s, sample_dt_s, q, min_samples, grid
        self.t, self.v = deque(), deque()
        self.t_last = -math.inf
        self.t_due = -math.inf

    def add(self, t, v):
        due = (t >= self.t_due - 1e-9) if self.grid else (t - self.t_last >= self.sample_dt_s - 1e-9)
        if math.isfinite(v) and due:
            self.t.append(t)
            self.v.append(v)
            self.t_last = t
            nxt = self.t_due + self.sample_dt_s
            self.t_due = nxt if nxt > t + 1e-9 else t + self.sample_dt_s
        while self.t and self.t[0] < t - self.window_s:
            self.t.popleft()
            self.v.popleft()

    def clear(self):
        self.t.clear()
        self.v.clear()
        self.t_last = -math.inf
        self.t_due = -math.inf

    def value(self):
        if len(self.v) < self.min_samples:
            return math.nan
        return float(np.quantile(np.fromiter(self.v, float), self.q))


class HeadDrop:
    """The calibration-free head-drop cue (config 'drowsy.head_drop_*'; head_drop_deg null = off).

    Input: the raw head pitch of each face frame (degrees, camera frame, + = up; NaN without a head rotation). Samples are
    kept on a sample_s grid (as the open level's sampler) for hist_s. The reference at time t is the median of the samples
    taken in [t - hist_s, t - lag_s] (at least min_samples of them, else none). A run starts on a frame whose head pitch is
    drop_deg or more below the reference, when the caller says the frame is eligible (no closure episode open, or one at most
    young_s old); the run keeps that reference and ends when the head is back within exit_deg of it, after max_s, or when no
    head pitch has come for hist_s. clear() forgets the samples (not a run in progress); reset() forgets everything."""

    def __init__(self, c):
        x = c.get("head_drop_deg")
        self.on = x is not None and math.isfinite(x)
        self.drop = x if self.on else math.nan
        self.hist_s, self.lag_s = c.get("head_drop_hist_s", 2.5), c.get("head_drop_lag_s", 0.5)
        self.dt = c.get("head_drop_sample_s", 0.1)
        self.min_n = int(c.get("head_drop_min_samples", 5))
        ex, mx = c.get("head_drop_exit_deg"), c.get("head_drop_max_s")
        self.exit = ex if ex is not None else math.nan              # null: the run never ends on the head's return
        self.max_s = mx if mx is not None and math.isfinite(mx) else math.inf   # null: no time limit
        self.t, self.v = deque(), deque()
        self.reset()

    def clear(self):
        self.t.clear()
        self.v.clear()
        self.t_due = -math.inf

    def reset(self):
        self.clear()
        self.run = False
        self.ref = math.nan
        self.t_run = math.nan
        self.t_last = math.nan

    def reference(self, t):
        v = [x for ts, x in zip(self.t, self.v) if t - self.hist_s - 1e-9 <= ts <= t - self.lag_s + 1e-9]
        if len(v) < self.min_n:
            return math.nan
        v.sort()
        n = len(v)
        return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

    def step(self, t, hp, eligible):
        """One frame. Returns True when a run is in progress after this frame."""
        if not self.on:
            return False
        while self.t and self.t[0] < t - self.hist_s - 1e-9:
            self.t.popleft()
            self.v.popleft()
        if self.run and ((math.isfinite(self.t_last) and t - self.t_last > self.hist_s + 1e-9) or t - self.t_run >= self.max_s - 1e-9):
            self.run = False
        if math.isfinite(hp):
            if self.run and hp >= self.ref - self.exit:
                self.run = False
            if not self.run and eligible:
                ref = self.reference(t)
                if math.isfinite(ref) and ref - hp >= self.drop - 1e-9:
                    self.run, self.ref, self.t_run = True, ref, t
            if t >= self.t_due - 1e-9:
                self.t.append(t)
                self.v.append(hp)
                nxt = self.t_due + self.dt
                self.t_due = nxt if nxt > t + 1e-9 else t + self.dt
            self.t_last = t
        return self.run


TIMERS = ("microsleep", "sleep", "unresponsive")


class DrowsyMonitor:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        c = self.cfg
        self.thr = {"microsleep": c["microsleep_s"], "sleep": c["sleep_s"], "unresponsive": c["unresponsive_s"]}
        self.level = RunningQuantile(c["window_s"], c["sample_dt_s"], c["q"], c["min_samples"], bool(c.get("sample_grid", False)))
        # the median raw head pitch against the camera (+ = camera below the face) over the open level's window and grid, on
        # frames with eye data: a camera below the face compresses a closure's relative depth (drowsy.pitch_comp_*)
        self.pq = RunningQuantile(c["window_s"], c["sample_dt_s"], 0.5, c["min_samples"], bool(c.get("sample_grid", False)))
        self.k = 1.0
        self.closed = False
        self.onset = math.nan
        self.t_prev = math.nan
        self.prev_closed_t = math.nan
        self.flags = set()
        self.blinks = deque()
        self.pending = None
        self.win = {w: [deque(), 0.0, 0.0] for w in c["perclos_windows_s"]}
        self.t_first = math.nan
        self.susp_s = 0.0             # suspended seconds inside the open episode
        self.ep_lookdown = False      # the episode started right after a downward look
        self.ep_headdown = False      # the head was pitched down past the down boundary at the episode's onset
        self.last_t_ep = math.nan     # last frame time accounted in the episode's suspension sum
        self.t_face = math.nan        # last frame with a face (the re-learning gap)
        br = c.get("gap_bridge_s")
        self.bridge_s = max(c["gap_reset_s"], br) if br is not None and math.isfinite(br) else c["gap_reset_s"]
        self.hd = HeadDrop(c)              # the calibration-free head-drop cue (head_drop_deg null = off)
        self.young_s = c.get("head_drop_young_s", 0.0)
        arm = c.get("arm_level_s")
        # samples spanning arm_level_s: ceil(arm_level_s / sample_dt_s) intervals, one more sample than intervals
        self.arm_n = None if arm is None or not math.isfinite(arm) else int(math.ceil(arm / c["sample_dt_s"] - 1e-9)) + 1

    def z_of(self, r):
        """Relative closure of openness r against the open level so far (before this frame's sample); NaN if either is
        unknown."""
        r = float(r) if r is not None else math.nan
        lev = self.level.value()
        z = 1.0 - r / lev if (math.isfinite(r) and math.isfinite(lev) and lev > 0) else math.nan
        return z / self.k if math.isfinite(z) else z

    def _k(self):
        """k = clamp(1 - slope x max(0, median pitch - p0), kmin, 1); 1 without a median or with slope 0."""
        c = self.cfg
        slope = c.get("pitch_comp_slope", 0.0) or 0.0
        p = self.pq.value()
        if slope == 0.0 or not math.isfinite(p):
            return 1.0
        return min(1.0, max(c["pitch_comp_kmin"], 1.0 - slope * max(0.0, p - c["pitch_comp_p0_deg"])))

    def armed(self):
        """Closure alerts armed: the open level's window holds enough samples (always, when arming is off)."""
        return self.arm_n is None or len(self.level.v) >= self.arm_n

    def relearn(self, ev=None):
        """Forget the open level (new driver or seat): an open episode ends with 'closure_reset' at its last closed frame."""
        ev = ev if ev is not None else []
        if self.closed and math.isfinite(self.prev_closed_t):
            self._end_episode(self.prev_closed_t, ev, "closure_reset")
        self.level.clear()
        self.pq.clear()
        self.k = 1.0
        self.hd.reset()
        return ev

    def reset_head(self):
        """Forget the head-drop cue's samples and run (the mount quarter-turn changed the camera frame)."""
        self.hd.reset()

    def _counted(self, t):
        return (t - self.onset) - self.susp_s

    def _timer_s(self, k, wall, counted):
        return wall if (k == "unresponsive" and not self.cfg.get("unresponsive_suspended", True)) else counted

    def _end_episode(self, t_end, ev, kind="closure_end"):
        dur = t_end - self.onset
        cnt = dur - self.susp_s
        if kind == "closure_end" and cnt < self.cfg["microsleep_s"] and dur < self.cfg["microsleep_s"]:
            ev.append(DEvent("blink", t_end, self.onset, dur))
            self.blinks.append(t_end)
        elif kind == "closure_end" and self.armed():
            for k in TIMERS:
                d = self._timer_s(k, dur, cnt)
                if d >= self.thr[k] and k not in self.flags:
                    self.flags.add(k)
                    ev.append(DEvent(k, t_end, self.onset, d))
        ev.append(DEvent(kind, t_end, self.onset, dur))
        if self.hd.on and not self.ep_lookdown and dur > self.young_s + 1e-9:
            # a closure that was no look-down: the head pitch taken during it (a nod) is no reference for the next one
            self.hd.clear()
        self.closed = False
        self.onset = math.nan
        self.flags = set()
        self.susp_s = 0.0
        self.ep_lookdown = False
        self.ep_headdown = False
        self.last_t_ep = math.nan

    def _frame(self, t, use, clo):
        if self.pending is not None:
            tf, u0, c0 = self.pending
            dt = min(max(t - tf, 0.0), self.cfg["max_frame_dt_s"])
            for w, W in self.win.items():
                W[0].append((tf, dt, u0, c0))
                if u0:
                    W[1] += dt
                    W[2] += dt * c0
        for w, W in self.win.items():
            while W[0] and W[0][0][0] < t - w:
                tf, dt, u0, c0 = W[0].popleft()
                if u0:
                    W[1] -= dt
                    W[2] -= dt * c0
        self.pending = (t, use, clo)

    def _perclos(self, t):
        return {w: (W[2] / W[1] if W[1] >= self.cfg["min_usable_frac"] * w else math.nan) for w, W in self.win.items()}

    def step(self, t, r, look_down_at_onset=False, head_down=False, non_frontal=False, face=True, head_pitch=math.nan) -> DState:
        """One frame. r: raw openness (None / NaN = no eye data). look_down_at_onset: the last readable gaze before now was below
        the down boundary (used when an episode starts on this frame). head_down / non_frontal: suspension cues of this frame.
        face: this frame has a face (a face after relearn_gap_s without one re-learns the open level). head_pitch: the raw head
        pitch of this frame (deg, camera frame, + = up; NaN = none), for the head-drop cue."""
        c = self.cfg
        ev = []
        r = float(r) if r is not None else math.nan
        usable = math.isfinite(r)
        if face:
            gap = c.get("relearn_gap_s")
            if gap is not None and math.isfinite(gap) and math.isfinite(self.t_face) and t - self.t_face >= gap - 1e-9:
                self.relearn(ev)
            self.t_face = t
        hp = float(head_pitch) if head_pitch is not None else math.nan
        self.pq.add(t, hp if (math.isfinite(r) and math.isfinite(hp)) else math.nan)
        self.k = kc = self._k()
        while self.blinks and self.blinks[0] < t - c["rate_window_s"]:
            self.blinks.popleft()
        if not math.isfinite(self.t_first):
            self.t_first = t
        st = DState()
        st.k = kc
        # the head-drop cue: a run may start with no episode open or inside a young one (a later drop is a nod)
        young = self.closed and t - self.onset <= self.young_s + 1e-9
        hd_run = self.hd.step(t, float(head_pitch) if head_pitch is not None else math.nan, (not self.closed) or young)
        if hd_run and young and not self.ep_lookdown and c["suspend_look_down"]:
            # the head dropped with the lids: the young episode becomes a look-down closure, suspended from its onset
            self.ep_lookdown = True
            self.susp_s = max(self.susp_s, self.last_t_ep - self.onset)
        hd_ok = not c.get("head_down_onset_only", False) or not self.closed or self.ep_headdown
        susp_now = (c["suspend_head_down"] and head_down and hd_ok) or (c["suspend_non_frontal"] and non_frontal)
        if not usable:
            if self.closed and math.isfinite(self.prev_closed_t) and t - self.prev_closed_t > self.bridge_s:
                self._end_episode(self.prev_closed_t, ev, "closure_reset")
            self._frame(t, False, 0.0)
            self.level.add(t, math.nan)        # ages the window only (the level's value is unchanged), so 'armed' is current
            st.armed = self.armed()
            st.lookdown_closure = bool(self.closed and self.ep_lookdown)
            st.closed, st.events = self.closed, ev
            st.perclos = self._perclos(t)
            return st
        self.level.add(t, r)
        lev = self.level.value()
        armed = self.armed()
        z = 1.0 - r / lev if (math.isfinite(lev) and lev > 0) else math.nan
        on, off = c["close_on"] * kc, c["close_off"] * kc
        if math.isfinite(z):
            if self.closed and math.isfinite(self.prev_closed_t) and t - self.prev_closed_t > c["gap_reset_s"]:
                # a gap without eye data inside the episode: bridged only up to bridge_s and only when the eyes are still closed
                if t - self.prev_closed_t > self.bridge_s or z < off:
                    self._end_episode(self.prev_closed_t, ev, "closure_reset")
            if not self.closed and z >= on:
                tp = self.t_prev if (math.isfinite(self.t_prev) and t - self.t_prev <= c["gap_reset_s"]) else t
                self.closed, self.onset = True, 0.5 * (tp + t)
                self.susp_s = 0.0
                self.last_t_ep = self.onset
                self.ep_lookdown = bool(c["suspend_look_down"] and (look_down_at_onset or hd_run))
                self.ep_headdown = bool(head_down)
            elif self.closed and z < off:
                self._end_episode(0.5 * (self.prev_closed_t + t), ev)
            if self.closed:
                # suspension: the interval since the last accounted instant counts as suspended when this frame is
                if self.ep_lookdown or susp_now:
                    self.susp_s += max(0.0, t - self.last_t_ep)
                self.last_t_ep = t
                self.prev_closed_t = t
                cnt, wall = self._counted(t), t - self.onset
                for k in TIMERS:
                    d = self._timer_s(k, wall, cnt)
                    if armed and d >= self.thr[k] and k not in self.flags:
                        self.flags.add(k)
                        ev.append(DEvent(k, t, self.onset, d))
            self.t_prev = t
        pose_excluded = c.get("perclos_skip_suspended", False) and (susp_now or (self.closed and self.ep_lookdown))
        self._frame(t, math.isfinite(z) and not pose_excluded, float(math.isfinite(z) and z >= c["perclos_z"] * kc))
        st.z, st.closed, st.level, st.events = z, self.closed, lev, ev
        st.armed = armed
        st.lookdown_closure = bool(self.closed and self.ep_lookdown)
        st.counted_s = self._counted(t) if self.closed else 0.0
        st.suspended = bool(self.closed and (self.ep_lookdown or susp_now))
        span = min(c["rate_window_s"], t - self.t_first)
        st.blink_rate_per_min = len(self.blinks) / span * 60.0 if span >= c["min_usable_frac"] * c["rate_window_s"] else math.nan
        st.perclos = self._perclos(t)
        return st
